// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! User and motor command handlers (GoTo, manual slew, tracking, zero/homing, abort).

use std::io::Result as IoResult;
use std::time::Instant;

use log::{info, warn};

use super::super::handle::ZeroAction;
use super::super::{MountNotice, MountUiState, StartTrackingOutcome, TrackingRate};
use super::calibration::CalPostAction;
use super::{ControllerState, MountController};

impl MountController {
    /// Adopts `incoming_seq` onto preserved active GoTo / auto-centering state whenever a newer
    /// command is rejected or ignored without disturbing the ongoing operation.
    pub(super) fn preserve_active_seq(&mut self, incoming_seq: u64) {
        if !self
            .handle
            .sync_ui_target(incoming_seq, None, self.target_lock.ui_target)
        {
            return;
        }
        match &mut self.state {
            ControllerState::Slewing { seq, .. }
            | ControllerState::WaitingPostStopSolve { seq, .. } => *seq = incoming_seq,
            ControllerState::Calibrating {
                post_action: CalPostAction::GoTo(_, _, seq),
                ..
            } => *seq = incoming_seq,
            _ => {}
        }
        if let Some((_, seq)) = self.target_lock.target.as_mut() {
            *seq = incoming_seq;
        }
        self.update_wants_solve();
    }

    /// Stops Class A hardware tracking on non-resuming aborts/stops so firmware cannot
    /// revert to pre-slew tracking. Returns `false` if I/O error triggered disconnect.
    fn stop_class_a_tracking_if_needed(&mut self) -> bool {
        let needs_explicit_stop = self
            .driver
            .as_ref()
            .is_some_and(|d| !d.requires_host_tracking());
        if !needs_explicit_stop {
            return true;
        }
        if let Some(driver) = self.driver.as_mut()
            && let Err(e) = driver.stop_tracking()
        {
            self.log_io_error("Mount stop tracking failed", &e);
            self.disconnect_on_io_error();
            return false;
        }
        if let Some(st) = self.last_status.as_mut() {
            st.is_tracking = false;
        }
        true
    }

    fn finish_idle_core(
        &mut self,
        clear_fence: bool,
        record_stop: bool,
        keep_lock: bool,
        ui_state: MountUiState,
        notice: Option<MountNotice>,
    ) {
        if !keep_lock {
            self.clear_target_lock();
        }
        self.handle.set_goto_active(false);
        if clear_fence {
            self.handle.clear_slewing(record_stop);
        }
        self.hc_slewing = false;
        self.state = ControllerState::Idle;
        self.next_poll_at = Instant::now() + self.timings.poll_interval_idle;
        self.update_wants_solve();
        self.handle.set_state_and_notice(ui_state, notice);
    }

    pub(super) fn finish_goto_idle(
        &mut self,
        clear_fence: bool,
        record_stop: bool,
        ui_state: MountUiState,
        notice: Option<MountNotice>,
    ) {
        self.finish_idle_core(clear_fence, record_stop, false, ui_state, notice);
    }

    pub(super) fn finish_goto_tracking(&mut self, notice: Option<MountNotice>) {
        self.finish_goto_tracking_settled(notice, false);
    }

    pub(super) fn ensure_tracking_or_finish_idle(
        &mut self,
        clear_fence: bool,
        record_stop: bool,
    ) -> bool {
        match self.ensure_tracking() {
            Ok(StartTrackingOutcome::Started) => true,
            Ok(StartTrackingOutcome::Refused) => {
                warn!("Mount refused to start tracking");
                let fallback = self.ready_idle_ui_state();
                self.finish_goto_idle(
                    clear_fence,
                    record_stop,
                    fallback,
                    Some(MountNotice::CommandRejected),
                );
                false
            }
            Ok(StartTrackingOutcome::SafetyHalt(notice)) => {
                let fallback = self.ready_idle_ui_state();
                self.finish_goto_idle(clear_fence, record_stop, fallback, Some(notice));
                false
            }
            Err(e) => {
                self.log_io_error("Start tracking after GoTo failed", &e);
                self.disconnect_on_io_error();
                false
            }
        }
    }

    pub(super) fn finish_goto_tracking_settled(
        &mut self,
        notice: Option<MountNotice>,
        record_stop: bool,
    ) {
        let clear_fence = record_stop || self.handle.is_physically_slewing();
        if self.ensure_tracking_or_finish_idle(clear_fence, record_stop) {
            self.finish_idle_core(
                clear_fence,
                record_stop,
                true,
                MountUiState::Tracking,
                notice,
            );
        }
    }

    /// Settles into sidereal tracking (when `resume_tracking && calibrated`) or stopped idle,
    /// keeping `frame_fence` raised until tracking/stop I/O (including Class B `wait_until_stopped()`) completes.
    fn settle_tracking_or_paused_idle(
        &mut self,
        resume_tracking: bool,
        record_stop: bool,
        notice: Option<MountNotice>,
    ) {
        if resume_tracking && self.is_driver_calibrated() {
            self.tracking_paused = false;
            self.finish_goto_tracking_settled(notice, record_stop);
        } else {
            if !self.stop_class_a_tracking_if_needed() {
                return;
            }
            self.tracking_paused = true;
            let idle_state = self.ready_idle_ui_state();
            self.finish_goto_idle(true, record_stop, idle_state, notice);
        }
    }

    fn abort_motion_and_settle(
        &mut self,
        resume_tracking: bool,
        notice: Option<MountNotice>,
        err_context: &str,
    ) {
        let Some(motors_moving) = self.abort_driver_motion(err_context) else {
            return;
        };
        self.rearm_bg_sync();
        self.handle.set_goto_ready(self.is_driver_goto_ready());
        self.settle_tracking_or_paused_idle(resume_tracking, motors_moving, notice);
    }

    pub(super) fn ensure_connected_or_notify(&mut self) -> bool {
        if self.driver.is_some() {
            return true;
        }
        let tel = self.handle.telemetry();
        let state = if tel.state == MountUiState::Connecting {
            MountUiState::Connecting
        } else {
            MountUiState::Reconnecting
        };
        self.clear_target_lock();
        self.handle.set_goto_active(false);
        self.handle.clear_slewing(false);
        self.handle.update_idle_state(state, false);
        false
    }

    fn unpark_if_needed(&mut self, aborted_prior_motion: bool) -> bool {
        if !self.last_status.is_some_and(|s| s.is_parked) {
            return true;
        }
        let Some(driver) = self.driver.as_mut() else {
            return false;
        };
        match driver.unpark() {
            Ok(true) => {
                if let Some(st) = self.last_status.as_mut() {
                    st.is_parked = false;
                }
                true
            }
            Ok(false) => {
                warn!("Mount refused to unpark");
                self.finish_goto_idle(
                    true,
                    aborted_prior_motion,
                    MountUiState::Parked,
                    Some(MountNotice::CommandRejected),
                );
                false
            }
            Err(e) => {
                self.log_io_error("Mount unpark failed", &e);
                self.disconnect_on_io_error();
                false
            }
        }
    }

    /// Aborts active driver motion and clears local motion flags.
    /// Returns `Some(was_motor_slewing)` on success, or `None` after disconnecting on I/O error.
    pub(super) fn abort_driver_motion(&mut self, err_context: &str) -> Option<bool> {
        let was_slewing = self.is_motor_slewing();
        let driver = self.driver.as_mut()?;
        if let Err(e) = driver.abort() {
            self.log_io_error(err_context, &e);
            self.disconnect_on_io_error();
            return None;
        }
        if let Some(st) = self.last_status.as_mut() {
            st.is_slewing = false;
            st.is_tracking = false;
        }
        self.hc_slewing = false;
        Some(was_slewing)
    }

    /// Aborts any active motion/wait sequence and unparks the mount if needed,
    /// returning `Some(aborted_motor_slew)` on success.
    fn abort_active_and_unpark(&mut self, abort_err_ctx: &str) -> Option<bool> {
        let mut aborted_prior_motion = false;
        if self.is_actively_moving() {
            aborted_prior_motion = self.abort_driver_motion(abort_err_ctx)?;
        }
        self.unpark_if_needed(aborted_prior_motion)
            .then_some(aborted_prior_motion)
    }

    /// Reconciles optimistic `physically_slewing` / `goto_active` flags (e.g. from a superseded
    /// queued `GoTo`) with actual controller state so wait states never starve `frame_fence`.
    pub(super) fn reconcile_fence_with_state(&mut self) {
        if !self.is_motor_slewing() && self.handle.is_physically_slewing() {
            match self.state {
                ControllerState::Calibrating { .. } => self.refresh_cal_wait_fence(None),
                ControllerState::WaitingPostStopSolve { ref mut epoch, .. } => {
                    *epoch = self.handle.clear_slewing(false);
                }
                ControllerState::Idle | ControllerState::Disconnected => {
                    self.handle.clear_slewing(false);
                }
                ControllerState::Slewing { .. }
                | ControllerState::Homing { .. }
                | ControllerState::ManualSlewing { .. } => {
                    unreachable!()
                }
            }
        }
        let goto_active = match self.state {
            ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => true,
            ControllerState::Calibrating { post_action, .. } => post_action.is_goto_active(),
            ControllerState::Idle
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. }
            | ControllerState::Disconnected => false,
        };
        self.handle.set_goto_active(goto_active);
    }

    /// Clears `MountHandle::goto()`'s optimistic fence and resyncs wait epochs so active motion/solves aren't disrupted.
    fn reject_goto_preserving_active_motion(
        &mut self,
        incoming_seq: u64,
        idle_state: MountUiState,
        notice: MountNotice,
    ) {
        self.preserve_active_seq(incoming_seq);
        match self.state {
            ControllerState::Calibrating { post_action, .. } => {
                self.handle.set_goto_active(post_action.is_goto_active());
                self.refresh_cal_wait_fence(None);
                self.handle
                    .set_state_and_notice(MountUiState::Calibrating, Some(notice));
            }
            ControllerState::Homing { .. } => {
                self.handle.set_goto_active(false);
                self.handle
                    .set_state_and_notice(MountUiState::Slewing, Some(notice));
            }
            ControllerState::Slewing { .. } => {
                self.handle.set_goto_active(true);
                self.handle
                    .set_state_and_notice(MountUiState::Slewing, Some(notice));
            }
            ControllerState::WaitingPostStopSolve { ref mut epoch, .. } => {
                *epoch = self.handle.clear_slewing(false);
                self.handle.set_goto_active(true);
                self.handle
                    .set_state_and_notice(MountUiState::Slewing, Some(notice));
            }
            ControllerState::ManualSlewing { .. }
            | ControllerState::Idle
            | ControllerState::Disconnected => {
                if self.is_motor_slewing() {
                    self.handle.set_goto_active(false);
                    self.handle
                        .set_state_and_notice(MountUiState::Slewing, Some(notice));
                } else {
                    self.finish_idle_core(true, false, true, idle_state, Some(notice));
                }
            }
        }
    }

    pub(super) fn enter_slewing_state(
        &mut self,
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
    ) {
        self.state = ControllerState::Slewing {
            target_j2000,
            seq,
            fine_passes_done,
            prev_err_deg,
            started_at: Instant::now(),
            slew_seen: false,
        };
        self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
        self.update_wants_solve();
        self.handle
            .set_state_and_notice(MountUiState::Slewing, None);
    }

    pub(super) fn start_coarse_goto(
        &mut self,
        ra_j2000: f64,
        dec_j2000: f64,
        seq: u64,
        aborted_prior_motion: bool,
        rejected_state: MountUiState,
    ) {
        let (ra_jnow, dec_jnow) = self.eyepiece_to_center_jnow((ra_j2000, dec_j2000));
        // Re-assert fence and active flags right before commanding motors so a concurrent
        // `tick()` slew-stop transition cannot clear them between `MountHandle::goto()` and here.
        self.sync_rejected = false;
        self.tracking_paused = false;
        self.handle.mark_slew_started();
        self.handle.set_goto_active(true);
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        if let Err(e) = driver.set_tracking_rate(self.tracking_rate) {
            self.log_io_error("Mount set tracking rate I/O error", &e);
            self.disconnect_on_io_error();
            return;
        }
        match driver.goto_jnow(ra_jnow, dec_jnow, false) {
            Ok(true) => {
                info!(
                    "Mount coarse GoTo started -> J2000 ({:.4}, {:.4}) / JNow ({:.4}, {:.4})",
                    ra_j2000, dec_j2000, ra_jnow, dec_jnow
                );
                self.enter_slewing_state((ra_j2000, dec_j2000), seq, 0, None);
            }
            Ok(false) => {
                warn!("Mount rejected GoTo command");
                let mut final_state = rejected_state;
                let mut notice = MountNotice::CommandRejected;
                if matches!(
                    rejected_state,
                    MountUiState::Tracking | MountUiState::AutoCentering
                ) {
                    match self.ensure_tracking() {
                        Ok(StartTrackingOutcome::Started) => {}
                        Ok(StartTrackingOutcome::Refused) => {
                            final_state = self.ready_idle_ui_state();
                        }
                        Ok(StartTrackingOutcome::SafetyHalt(halt)) => {
                            final_state = self.ready_idle_ui_state();
                            notice = halt;
                        }
                        Err(e) => {
                            self.log_io_error("Resume tracking after rejected GoTo failed", &e);
                            self.disconnect_on_io_error();
                            return;
                        }
                    }
                }
                self.finish_goto_idle(true, aborted_prior_motion, final_state, Some(notice));
            }
            Err(e) => {
                self.log_io_error("Mount GoTo I/O error", &e);
                self.disconnect_on_io_error();
            }
        }
    }

    pub(super) fn sync_manual_slew(&mut self) {
        let (goal, expired, pending_start_seq) = self.handle.poll_manual_slew_slot(Instant::now());
        if expired {
            warn!("Manual slew dead-man timeout reached; stopping motors");
        }

        if goal.is_active() {
            if self.driver.is_none() {
                self.handle.clear_manual_slew_slot();
                self.reconcile_fence_with_state();
                return;
            }

            if let ControllerState::ManualSlewing {
                ref mut applied, ..
            } = self.state
            {
                if *applied == goal {
                    return;
                }
                let Some(driver) = self.driver.as_mut() else {
                    return;
                };
                if let Err(e) = driver.manual_slew(goal.axis1_dir, goal.axis2_dir, goal.speed) {
                    self.log_io_error("Mount manual slew update failed", &e);
                    self.disconnect_on_io_error();
                    return;
                }
                *applied = goal;
                return;
            }

            let was_tracking = match self.state {
                ControllerState::Idle => self.last_status.is_some_and(|s| {
                    (s.is_tracking || self.is_target_lock_active()) && !s.is_parked && !s.at_zero
                }),
                ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => {
                    true
                }
                _ => false,
            };
            if matches!(self.state, ControllerState::Idle)
                && was_tracking
                && self.is_target_lock_active()
            {
                let seq = pending_start_seq.unwrap_or_else(|| self.handle.cmd_seq());
                self.adopt_target_seq(seq, self.tracking_rate == TrackingRate::Sidereal);
            } else {
                self.clear_target_lock();
            }
            if self
                .abort_active_and_unpark("Abort before manual slew failed")
                .is_none()
            {
                self.handle.clear_manual_slew_slot();
                return;
            }

            if !self.handle.is_physically_slewing() {
                self.handle.mark_slew_started();
            }
            self.handle.set_goto_active(false);

            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            if let Err(e) = driver.manual_slew(goal.axis1_dir, goal.axis2_dir, goal.speed) {
                self.log_io_error("Mount manual slew start failed", &e);
                self.state = ControllerState::ManualSlewing {
                    applied: goal,
                    was_tracking,
                };
                self.disconnect_on_io_error();
                return;
            }
            if let Some(st) = self.last_status.as_mut() {
                st.is_slewing = true;
                st.is_tracking = false;
                st.at_zero = false;
            }
            self.state = ControllerState::ManualSlewing {
                applied: goal,
                was_tracking,
            };
            self.update_wants_solve();
            self.handle
                .set_state_and_notice(MountUiState::Slewing, None);
            return;
        }

        if let ControllerState::ManualSlewing { was_tracking, .. } = self.state {
            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            if let Err(e) = driver.manual_slew(0, 0, 0) {
                self.log_io_error("Mount manual slew stop failed", &e);
                self.disconnect_on_io_error();
                return;
            }
            if let Some(st) = self.last_status.as_mut() {
                st.is_slewing = false;
                st.is_tracking = false;
                st.at_zero = false;
            }
            self.rearm_bg_sync();
            self.settle_tracking_or_paused_idle(was_tracking, true, None);
        } else {
            // Clear any orphaned optimistic fence/seq from a tap-and-release or deadman expiry
            // that completed before `sync_manual_slew()` entered `ManualSlewing`.
            if let Some(orphan_seq) = pending_start_seq {
                self.preserve_active_seq(orphan_seq);
            }
            self.reconcile_fence_with_state();
        }
    }

    pub(super) fn handle_goto(
        &mut self,
        ra_j2000: f64,
        dec_j2000: f64,
        rate: TrackingRate,
        cmd_seq: u64,
    ) {
        if self.handle.is_stale_cmd(cmd_seq) || !self.ensure_connected_or_notify() {
            self.handle.sync_ui_target(cmd_seq, None, None);
            return;
        }

        if !self.is_driver_goto_ready() {
            warn!("Rejected GoTo: initial plate solve required before moving Class B mount");
            self.reject_goto_preserving_active_motion(
                cmd_seq,
                MountUiState::NeedsCalibration,
                MountNotice::CommandRejected,
            );
            return;
        }

        let (ra_jnow, dec_jnow) = self.to_jnow(ra_j2000, dec_j2000);
        let idle_state = self.current_idle_ui_state();

        if let Some((alt, _)) = self.alt_az_now(ra_jnow, dec_jnow) {
            let (min_alt, max_alt) = self.handle.slew_limits();
            if !(min_alt..=max_alt).contains(&alt) {
                warn!(
                    "Rejected GoTo to ({:.3}, {:.3}): target altitude {:.1}° outside {:.1}°..={:.1}°",
                    ra_j2000, dec_j2000, alt, min_alt, max_alt
                );
                self.reject_goto_preserving_active_motion(
                    cmd_seq,
                    idle_state,
                    MountNotice::TargetAltitudeLimit,
                );
                return;
            }
        }

        // Uncalibrated Class B mount with >= 1 plate solve: automatically probe Alt-Az vs EQ
        // and build the sky model, then chain straight into slewing to `(ra_j2000, dec_j2000)`.
        if self.driver_needs_calibration() {
            self.set_locked_target((ra_j2000, dec_j2000), cmd_seq, rate);
            if let ControllerState::Calibrating {
                ref mut post_action,
                ..
            } = self.state
            {
                self.handle.clear_manual_slew_slot();
                *post_action = CalPostAction::GoTo(ra_j2000, dec_j2000, cmd_seq);
                let new_deadline = Instant::now() + self.compute_solve_timeout();
                self.refresh_cal_wait_fence(Some(new_deadline));
                self.handle.set_goto_active(true);
            } else {
                self.start_calibration(CalPostAction::GoTo(ra_j2000, dec_j2000, cmd_seq));
            }
            return;
        }

        let was_tracking_or_goto = matches!(
            self.state,
            ControllerState::Slewing { .. }
                | ControllerState::WaitingPostStopSolve { .. }
                | ControllerState::ManualSlewing {
                    was_tracking: true,
                    ..
                }
        );
        self.handle.clear_manual_slew_slot();
        let Some(aborted_prior_motion) =
            self.abort_active_and_unpark("Abort before new GoTo failed")
        else {
            self.clear_target_lock();
            self.handle.sync_ui_target(cmd_seq, None, None);
            return;
        };

        // Recompute post-abort/post-unpark state so a rejected GoTo never reports Slewing/Parked.
        let rejected_state = if was_tracking_or_goto {
            MountUiState::Tracking
        } else {
            self.current_idle_ui_state()
        };
        self.set_locked_target((ra_j2000, dec_j2000), cmd_seq, rate);
        self.start_coarse_goto(
            ra_j2000,
            dec_j2000,
            cmd_seq,
            aborted_prior_motion,
            rejected_state,
        );
    }

    pub(super) fn handle_clear_target(&mut self, cmd_seq: u64) {
        if self
            .target_lock
            .target
            .is_some_and(|(_, lseq)| lseq <= cmd_seq)
        {
            info!("Disarming auto-centering: target cleared");
            self.clear_target_lock();
        }
        if self.handle.is_stale_cmd(cmd_seq) {
            return;
        }

        match self.state {
            ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => {
                self.abort_motion_and_settle(true, None, "Mount abort on clear target failed");
            }
            ControllerState::Calibrating { post_action, .. } if post_action.is_goto_active() => {
                self.abort_motion_and_settle(
                    false,
                    None,
                    "Mount calibration abort on clear target failed",
                );
            }
            ControllerState::Idle if !self.hc_slewing => {
                self.reconcile_fence_with_state();
                let ui_state = self.current_idle_ui_state();
                self.handle.set_state_and_notice(ui_state, None);
            }
            ControllerState::Idle
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. }
            | ControllerState::Calibrating { .. }
            | ControllerState::Disconnected => {
                self.reconcile_fence_with_state();
            }
        }
    }

    pub(super) fn handle_set_tracking(&mut self, enabled: bool, cmd_seq: u64) {
        if self.handle.is_stale_cmd(cmd_seq) || !self.ensure_connected_or_notify() {
            return;
        }
        self.reconcile_fence_with_state();
        if self.is_actively_moving() {
            self.preserve_active_seq(cmd_seq);
            return;
        }

        if !enabled {
            self.clear_target_lock();
            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            match driver.stop_tracking() {
                Ok(true) => {
                    if let Some(st) = self.last_status.as_mut() {
                        st.is_tracking = false;
                    }
                    self.tracking_paused = true;
                    self.update_wants_solve();
                    let ui_state = self.ready_idle_ui_state();
                    self.handle.set_state_and_notice(ui_state, None);
                }
                Ok(false) => {
                    warn!("Mount refused to stop tracking");
                    let cur = self.handle.telemetry().state;
                    self.handle
                        .set_state_and_notice(cur, Some(MountNotice::CommandRejected));
                }
                Err(e) => {
                    self.log_io_error("Mount stop tracking failed", &e);
                    self.disconnect_on_io_error();
                }
            }
            return;
        }

        self.tracking_paused = false;
        self.update_wants_solve();

        if !self.unpark_if_needed(false) {
            return;
        }

        if !self.is_driver_calibrated() {
            if !self.is_driver_goto_ready() {
                warn!("Rejected tracking: initial plate solve required before tracking");
                self.clear_target_lock();
                self.handle.set_state_and_notice(
                    MountUiState::NeedsCalibration,
                    Some(MountNotice::CommandRejected),
                );
                return;
            }
            self.start_calibration(CalPostAction::ReturnToInitialAndTrack);
            return;
        }

        if self.last_status.is_some_and(|s| s.is_tracking) {
            self.preserve_active_seq(cmd_seq);
        } else {
            self.clear_target_lock();
        }
        self.finish_goto_tracking(None);
    }

    pub(super) fn handle_set_zero_position(&mut self, cmd_seq: u64) {
        if self.handle.is_stale_cmd(cmd_seq) || !self.ensure_connected_or_notify() {
            return;
        }
        self.reconcile_fence_with_state();
        let rejection = if !self.driver.as_ref().is_some_and(|d| d.can_set_zero()) {
            Some((
                self.handle.telemetry().state,
                "Mount does not support Set Zero Position",
            ))
        } else if self.is_actively_moving() {
            Some((
                self.handle.telemetry().state,
                "Stop slewing before setting zero position",
            ))
        } else if self.last_status.is_some_and(|s| s.is_parked) {
            Some((
                MountUiState::Parked,
                "Unpark mount before setting zero position",
            ))
        } else {
            None
        };
        if let Some((state, msg)) = rejection {
            warn!("{}", msg);
            self.preserve_active_seq(cmd_seq);
            self.handle
                .set_state_and_notice(state, Some(MountNotice::CommandRejected));
            return;
        }

        self.tracking_rate = TrackingRate::Sidereal;
        self.clear_target_lock();
        if !self.stop_class_a_tracking_if_needed() {
            return;
        }
        // Pause tracking unconditionally so stationary background solves never restart tracking off Zero.
        self.tracking_paused = true;
        self.update_wants_solve();

        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.set_zero_position() {
            Ok(true) => {
                let mut raw = match driver.poll() {
                    Ok(s) => s,
                    Err(e) => {
                        self.log_io_error("Mount poll after Set Zero Position failed", &e);
                        self.disconnect_on_io_error();
                        return;
                    }
                };
                if !raw.is_slewing && !raw.is_parked {
                    raw.is_tracking = false;
                    raw.at_zero = true;
                }
                self.last_status = Some(raw);
                self.reset_sky_alignment(&raw);
                self.update_wants_solve();
                self.handle.set_state_and_notice(MountUiState::AtZero, None);
            }
            Ok(false) => {
                warn!("Mount refused to set zero position");
                let ui_state = self.current_idle_ui_state();
                self.handle
                    .set_state_and_notice(ui_state, Some(MountNotice::CommandRejected));
            }
            Err(e) => {
                self.log_io_error("Mount Set Zero Position I/O error", &e);
                self.disconnect_on_io_error();
            }
        }
    }

    pub(super) fn handle_homing_command(&mut self, cmd_seq: u64, action: ZeroAction) {
        if self.handle.is_stale_cmd(cmd_seq) || !self.ensure_connected_or_notify() {
            return;
        }
        let supported = self.driver.as_ref().is_some_and(|d| match action {
            ZeroAction::Goto => d.can_goto_zero(),
            ZeroAction::Search => d.can_search_zero(),
        });
        let idle_state = self.current_idle_ui_state();
        if !supported {
            warn!("Mount does not support {}", action.label());
            self.reject_goto_preserving_active_motion(
                cmd_seq,
                idle_state,
                MountNotice::CommandRejected,
            );
            return;
        }

        self.tracking_rate = TrackingRate::Sidereal;
        self.clear_target_lock();
        self.handle.clear_manual_slew_slot();
        let aborted_active = self.is_actively_moving();
        let Some(aborted_prior_motion) =
            self.abort_active_and_unpark("Abort before zero-position slew failed")
        else {
            return;
        };

        self.handle.mark_slew_started();
        self.handle.set_goto_active(false);
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        let res = match action {
            ZeroAction::Goto => driver.goto_zero_position(),
            ZeroAction::Search => driver.search_zero_position(),
        };
        match res {
            Ok(true) => {
                info!("Mount {} started", action.label());
                self.tracking_paused = true;
                self.state = ControllerState::Homing {
                    started_at: Instant::now(),
                    slew_seen: false,
                    stop_confirm_polls: 0,
                    action,
                };
                self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
                self.update_wants_solve();
                self.handle
                    .set_state_and_notice(MountUiState::Slewing, None);
            }
            Ok(false) => {
                if aborted_active {
                    if !self.stop_class_a_tracking_if_needed() {
                        return;
                    }
                    self.tracking_paused = true;
                }
                warn!("Mount refused {}", action.label());
                let fallback = self.current_idle_ui_state();
                self.finish_goto_idle(
                    true,
                    aborted_prior_motion,
                    fallback,
                    Some(MountNotice::CommandRejected),
                );
            }
            Err(e) => {
                self.log_io_error("Mount zero-position slew I/O error", &e);
                self.disconnect_on_io_error();
            }
        }
    }

    pub(super) fn handle_abort(&mut self) {
        let abort_seq = self.handle.cmd_seq();
        match self.state {
            ControllerState::ManualSlewing {
                was_tracking: true, ..
            } if self.is_target_lock_active() => {
                self.adopt_target_seq(abort_seq, self.tracking_rate == TrackingRate::Sidereal)
            }
            ControllerState::Idle if !self.hc_slewing && self.is_target_lock_active() => {
                self.adopt_target_seq(abort_seq, false);
            }
            _ => self.clear_target_lock(),
        }
        if !self.is_actively_moving() {
            self.handle.set_goto_active(false);
            // Clear optimistic fence if a queued GoTo or manual slew was superseded before running.
            if self.handle.is_physically_slewing() {
                self.handle.clear_slewing(false);
            }
            return;
        }

        info!("Aborting active mount motion");
        let resume_tracking = match self.state {
            ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => true,
            ControllerState::ManualSlewing { was_tracking, .. } => was_tracking,
            ControllerState::Calibrating { .. }
            | ControllerState::Homing { .. }
            | ControllerState::Idle
            | ControllerState::Disconnected => false,
        };

        self.abort_motion_and_settle(resume_tracking, None, "Mount abort I/O error");
    }

    pub(super) fn ensure_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
        if self.last_status.is_some_and(|s| s.is_tracking) {
            if self.tracking_paused {
                self.tracking_paused = false;
                self.update_wants_solve();
            }
            return Ok(StartTrackingOutcome::Started);
        }
        let Some(driver) = self.driver.as_mut() else {
            return Ok(StartTrackingOutcome::Refused);
        };
        let outcome = driver.start_tracking()?;
        match outcome {
            StartTrackingOutcome::Started => {
                if let Some(st) = self.last_status.as_mut() {
                    st.is_tracking = true;
                }
                if self.tracking_paused {
                    self.tracking_paused = false;
                    self.update_wants_solve();
                }
            }
            StartTrackingOutcome::SafetyHalt(_) => {
                if let Some(st) = self.last_status.as_mut() {
                    st.is_tracking = false;
                }
                self.tracking_paused = true;
                self.update_wants_solve();
            }
            StartTrackingOutcome::Refused => {}
        }
        Ok(outcome)
    }
}
