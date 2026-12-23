// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Closed-loop astrometric centering, Class A syncless offset, auto-centering, and background sync.

use std::time::{Duration, Instant};

use log::{debug, info, warn};

use super::super::sky_model::{rotation_between_unit_vecs, sph_to_unit_vec, unit_vec_to_sph_deg};
use super::super::{
    MountNotice, MountRawStatus, MountUiState, StartTrackingOutcome, TrackingRate,
    angular_separation_deg, jnow_to_j2000, transport_sky_coord,
};
use super::calibration::CalPostAction;
use super::{ControllerState, MountController, TargetLockState};

pub(super) const GOTO_CENTERING_TOLERANCE_DEG: f64 = 1.0 / 60.0;
const BG_SYNC_TOLERANCE_DEG: f64 = 3.0 / 60.0;
const TARGET_LOCK_DRIFT_THRESHOLD_DEG: f64 = 3.0 / 60.0;
const TARGET_LOCK_MAX_DRIFT_DEG: f64 = 2.0; // Disarm auto-centering on >2° manual clutch move
pub(super) const TARGET_LOCK_CONFIRM_SOLVES: u8 = 3;
pub(super) const TARGET_LOCK_MIN_RECENTER_INTERVAL: Duration = Duration::from_secs(10);
pub(super) const MAX_CENTERING_PASSES: u8 = 5;
const CENTERING_STALL_GUARD_MIN_PASS: u8 = 2;
const CENTERING_MIN_PROGRESS_RATIO: f64 = 0.85;
const CLASS_A_MAX_OFFSET_CENTER_DEG: f64 = 30.0;
const PASSIVE_CAL_MIN_INTERVAL: Duration = Duration::from_secs(1);
const PASSIVE_CAL_MIN_SKY_SEP_DEG: f64 = 2.0;
const POLE_SINGULARITY_SKIP_DEG: f64 = 88.0;

impl MountController {
    pub(super) fn is_target_lock_active(&self) -> bool {
        self.target_lock.target.is_some() && !self.tracking_paused
    }

    pub(super) fn is_auto_centering_active(&self) -> bool {
        self.is_target_lock_active() && self.tracking_rate == TrackingRate::Sidereal
    }

    pub(super) fn can_hold_target_lock_in_idle(&self, raw: &MountRawStatus) -> bool {
        !self.tracking_paused && !raw.is_parked && !raw.at_zero
    }

    pub(super) fn set_locked_target(
        &mut self,
        target_j2000: (f64, f64),
        seq: u64,
        rate: TrackingRate,
    ) {
        self.tracking_rate = rate;
        self.target_lock = TargetLockState {
            target: Some((target_j2000, seq)),
            ui_target: Some(target_j2000),
            ..Default::default()
        };
    }

    pub(super) fn adopt_target_seq(&mut self, seq: u64, relock: bool) {
        let ui_target = self.target_lock.ui_target;
        if let Some((_, ref mut tseq)) = self.target_lock.target
            && self.handle.sync_ui_target(seq, Some(*tseq), ui_target)
        {
            *tseq = seq;
            if relock {
                self.target_lock.relock_on_sync = true;
            }
            self.update_wants_solve();
        } else {
            self.clear_target_lock();
        }
    }

    pub(super) fn clear_target_lock(&mut self) {
        if let Some((_, seq)) = self.target_lock.target {
            self.handle.sync_ui_target(seq, None, None);
        }
        self.target_lock = TargetLockState::default();
        self.update_wants_solve();
    }

    /// Disarms active auto-centering with a log entry and user-facing [`MountNotice`].
    pub(super) fn disarm_target_lock(&mut self, notice: MountNotice, reason: &str) {
        if self.target_lock.target.is_none() {
            return;
        }
        info!("Disarming auto-centering: {}", reason);
        self.clear_target_lock();
        let tel = self.handle.telemetry();
        if self.driver.is_some() && (!self.tracking_paused || tel.notice.is_none()) {
            self.handle.set_state_and_notice(tel.state, Some(notice));
        }
    }

    fn finish_post_stop_tracking(&mut self, err_deg: f64, notice: Option<MountNotice>) {
        let will_disarm = self.target_lock.target.is_some()
            && (notice.is_some()
                || (self.tracking_rate == TrackingRate::Sidereal
                    && err_deg > TARGET_LOCK_MAX_DRIFT_DEG));
        self.finish_goto_tracking(if will_disarm { None } else { notice });
        if self.target_lock.target.is_some() {
            if !will_disarm {
                self.target_lock.last_recenter_at = Some(Instant::now());
                self.target_lock.reset_confirmations();
            } else {
                self.disarm_target_lock(
                    notice.unwrap_or(MountNotice::CenteringFailed),
                    &format!("centering ended at {:.2}° off target", err_deg),
                );
            }
        }
    }

    pub(super) fn record_boresight(&mut self, ep_j2000: (f64, f64), center_j2000: (f64, f64)) {
        if self.boresight.replace((ep_j2000, center_j2000)).is_none() {
            self.update_wants_solve();
        }
    }

    pub(super) fn eyepiece_to_center_jnow(&self, target_j2000: (f64, f64)) -> (f64, f64) {
        let (ra, dec) = self.boresight.map_or(target_j2000, |(ep, ctr)| {
            transport_sky_coord(ep.0, ep.1, target_j2000.0, target_j2000.1, ctr.0, ctr.1)
        });
        self.to_jnow(ra, dec)
    }

    pub(super) fn rearm_bg_sync(&mut self) {
        self.needs_bg_sync = true;
        self.sync_rejected = false;
    }

    pub(super) fn reset_sky_alignment(&mut self, raw: &MountRawStatus) {
        self.rearm_bg_sync();
        self.sky_offset = None;
        self.publish_estimated_j2000(raw);
    }

    fn record_class_a_sky_offset(
        &mut self,
        solved_ra_jnow: f64,
        solved_dec_jnow: f64,
        rb_ra_jnow: f64,
        rb_dec_jnow: f64,
        offset_deg: f64,
    ) {
        self.sky_offset = (offset_deg <= CLASS_A_MAX_OFFSET_CENTER_DEG).then(|| {
            let u_rb = sph_to_unit_vec(rb_ra_jnow.to_radians(), rb_dec_jnow.to_radians());
            let u_solved =
                sph_to_unit_vec(solved_ra_jnow.to_radians(), solved_dec_jnow.to_radians());
            rotation_between_unit_vecs(u_rb, u_solved)
        });
    }

    pub(super) fn publish_estimated_j2000(&self, raw: &MountRawStatus) {
        if !self.is_driver_calibrated() {
            self.handle.set_estimated_j2000(None);
            return;
        }
        let (ra_jnow, dec_jnow) = match self.sky_offset {
            Some(rot) => {
                let u_rb =
                    sph_to_unit_vec(raw.ra_jnow_deg.to_radians(), raw.dec_jnow_deg.to_radians());
                unit_vec_to_sph_deg(rot * u_rb)
            }
            None => (raw.ra_jnow_deg, raw.dec_jnow_deg),
        };
        let pos = jnow_to_j2000(ra_jnow, dec_jnow, &self.timescale);
        let pos = self.boresight.map_or(pos, |(ep, ctr)| {
            transport_sky_coord(ctr.0, ctr.1, pos.0, pos.1, ep.0, ep.1)
        });
        self.handle.set_estimated_j2000(Some(pos));
    }

    fn is_near_axis_pole(&self, is_alt_az: bool, ra_jnow: f64, dec_jnow: f64) -> bool {
        if is_alt_az {
            self.alt_az_now(ra_jnow, dec_jnow)
                .is_some_and(|(alt, _)| alt > POLE_SINGULARITY_SKIP_DEG)
        } else {
            dec_jnow.abs() > POLE_SINGULARITY_SKIP_DEG
        }
    }

    fn finish_class_b_model_reset_idle(&mut self, solved_jnow: (f64, f64)) {
        self.tracking_paused = true;
        if let Some(st) = self.last_status.as_mut() {
            st.is_tracking = false;
        }
        self.needs_bg_sync = false;
        self.sync_rejected = false;
        self.last_passive_sample = Some((Instant::now(), solved_jnow.0, solved_jnow.1));
        self.handle.set_goto_ready(self.is_driver_goto_ready());
        let idle_state = self.ready_idle_ui_state();
        self.finish_goto_idle(true, false, idle_state, Some(MountNotice::MovedOffTarget));
    }

    pub(super) fn handle_solved(
        &mut self,
        ep_j2000: (f64, f64),
        center_j2000: (f64, f64),
        solve_epoch: u64,
    ) {
        match self.state {
            ControllerState::WaitingPostStopSolve {
                target_j2000,
                seq,
                fine_passes_done,
                prev_err_deg,
                epoch,
            } => {
                if solve_epoch != epoch {
                    debug!(
                        "Ignoring stale solve (epoch={}, expected={})",
                        solve_epoch, epoch
                    );
                    return;
                }
                self.record_boresight(ep_j2000, center_j2000);
                self.handle_post_stop_solve(
                    ep_j2000,
                    center_j2000,
                    target_j2000,
                    seq,
                    fine_passes_done,
                    prev_err_deg,
                );
            }
            ControllerState::Calibrating { .. } => {
                self.handle_calibration_solve(ep_j2000, center_j2000, solve_epoch);
            }
            ControllerState::Idle => {
                if solve_epoch != self.handle.slew_epoch()
                    || self.last_status.is_some_and(|s| s.is_slewing)
                {
                    return;
                }
                self.record_boresight(ep_j2000, center_j2000);
                let run_bg_sync = self.driver_needs_calibration()
                    || (!self.tracking_paused && self.needs_bg_sync && !self.sync_rejected);
                if run_bg_sync {
                    self.handle_background_sync(center_j2000.0, center_j2000.1);
                    if self.driver.is_none() {
                        return;
                    }
                }
                if run_bg_sync || self.target_lock.relock_on_sync {
                    if let Some((target, seq)) = self.target_lock.target {
                        let sync_ok = !self.sync_rejected || self.sky_offset.is_some();
                        let active = sync_ok
                            && self.is_driver_calibrated()
                            && self
                                .last_status
                                .is_some_and(|s| self.can_hold_target_lock_in_idle(&s));
                        let err_deg =
                            angular_separation_deg(ep_j2000.0, ep_j2000.1, target.0, target.1);
                        if !active {
                            self.clear_target_lock();
                        } else if self.tracking_rate == TrackingRate::Sidereal
                            && !self.target_lock.relock_on_sync
                            && err_deg > TARGET_LOCK_MAX_DRIFT_DEG
                        {
                            self.disarm_target_lock(
                                MountNotice::MovedOffTarget,
                                &format!(
                                    "mount moved > {:.0}° off target",
                                    TARGET_LOCK_MAX_DRIFT_DEG
                                ),
                            );
                        } else {
                            if self.target_lock.relock_on_sync {
                                self.target_lock.target = Some((ep_j2000, seq));
                                self.target_lock.relock_on_sync = false;
                                self.target_lock.reset_confirmations();
                                info!("Auto-centering re-armed at updated position");
                            }
                            self.target_lock.last_recenter_at = Some(Instant::now());
                            self.update_wants_solve();
                        }
                    } else {
                        self.target_lock.relock_on_sync = false;
                    }
                    return;
                }
                if self.is_auto_centering_active() {
                    self.handle_target_lock_solve(ep_j2000, center_j2000);
                }
            }
            ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. }
            | ControllerState::Disconnected => {}
        }
    }

    fn handle_post_stop_solve(
        &mut self,
        ep_j2000: (f64, f64),
        center_j2000: (f64, f64),
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
    ) {
        if self.handle.is_stale_cmd(seq) {
            return;
        }
        let Some(is_class_b) = self.driver.as_ref().map(|d| d.requires_host_tracking()) else {
            return;
        };
        let err_deg =
            angular_separation_deg(ep_j2000.0, ep_j2000.1, target_j2000.0, target_j2000.1);
        let (center_ra_jnow, center_dec_jnow) = self.to_jnow(center_j2000.0, center_j2000.1);

        let converged = err_deg <= GOTO_CENTERING_TOLERANCE_DEG;
        // Gate stall check on fine_passes_done >= 2 so Pass 1 can absorb spur/worm backlash deadband.
        let stalled = fine_passes_done >= CENTERING_STALL_GUARD_MIN_PASS
            && prev_err_deg.is_some_and(|prev| err_deg >= prev * CENTERING_MIN_PROGRESS_RATIO);
        if converged || fine_passes_done >= MAX_CENTERING_PASSES || stalled {
            if converged {
                info!(
                    "Mount centered within {:.3}° after {} fine pass(es); GoTo complete",
                    err_deg, fine_passes_done
                );
            } else if stalled {
                info!(
                    "Mount centering stalled at {:.3}° (prev {:.3}° on pass {}); finishing GoTo",
                    err_deg,
                    prev_err_deg.unwrap_or(err_deg),
                    fine_passes_done
                );
            } else {
                info!(
                    "Mount centering reached max {} fine passes (residual {:.3}°); finishing GoTo",
                    MAX_CENTERING_PASSES, err_deg
                );
            }
            // On Class B, sync the sky model to the verified landing solve so refresh_tracking
            // starts with zero residual trim (or resets calibration cleanly if the mount moved).
            if is_class_b && let Some(driver) = self.driver.as_mut() {
                if let Err(e) = driver.sync_jnow(center_ra_jnow, center_dec_jnow) {
                    self.log_io_error("Post-centering Class B sync I/O error", &e);
                    self.disconnect_on_io_error();
                    return;
                }
                if !driver.is_calibrated() {
                    self.finish_class_b_model_reset_idle((center_ra_jnow, center_dec_jnow));
                    return;
                }
            }
            self.needs_bg_sync = false;
            self.finish_post_stop_tracking(err_deg, None);
            return;
        }

        info!(
            "Post-slew pass {} error {:.3}° > {:.3}°; syncing mount and issuing fine re-GoTo",
            fine_passes_done, err_deg, GOTO_CENTERING_TOLERANCE_DEG
        );
        self.issue_fine_recenter(
            (center_ra_jnow, center_dec_jnow),
            target_j2000,
            seq,
            fine_passes_done,
            err_deg,
            false,
        );
    }

    fn issue_fine_recenter(
        &mut self,
        solved_jnow: (f64, f64),
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        err_deg: f64,
        from_target_lock: bool,
    ) {
        let (solved_ra_jnow, solved_dec_jnow) = solved_jnow;
        let Some(is_class_b) = self.driver.as_ref().map(|d| d.requires_host_tracking()) else {
            return;
        };

        // Class A mounts require tracking active before accepting hardware sync; Class B mounts
        // update their internal sky model directly without moving motors.
        if !is_class_b && !self.sync_rejected {
            match self.ensure_tracking() {
                Ok(StartTrackingOutcome::Started) => {}
                Ok(StartTrackingOutcome::Refused) => {
                    warn!("Mount rejected start tracking before post-slew sync; skipping re-GoTo");
                    let fallback = self.ready_idle_ui_state();
                    self.finish_goto_idle(
                        false,
                        false,
                        fallback,
                        Some(MountNotice::CommandRejected),
                    );
                    return;
                }
                Ok(StartTrackingOutcome::SafetyHalt(notice)) => {
                    warn!("Mount safety halt before post-slew sync: {:?}", notice);
                    let fallback = self.ready_idle_ui_state();
                    self.finish_goto_idle(false, false, fallback, Some(notice));
                    return;
                }
                Err(e) => {
                    self.log_io_error("Mount start tracking before sync failed", &e);
                    self.disconnect_on_io_error();
                    return;
                }
            }
        }

        let mut sync_rejection = None;
        if is_class_b || !self.sync_rejected {
            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            match driver.sync_jnow(solved_ra_jnow, solved_dec_jnow) {
                Ok(Ok(())) => {
                    if is_class_b && !driver.is_calibrated() {
                        let goto_ready = driver.is_goto_ready();
                        if !self.handle.with_current_seq(seq, || {}) {
                            return;
                        }
                        if from_target_lock {
                            self.finish_class_b_model_reset_idle(solved_jnow);
                        } else {
                            self.handle.set_goto_ready(goto_ready);
                            self.last_passive_sample =
                                Some((Instant::now(), solved_ra_jnow, solved_dec_jnow));
                            self.start_calibration(CalPostAction::GoTo(
                                target_j2000.0,
                                target_j2000.1,
                                seq,
                            ));
                        }
                        return;
                    }
                    self.needs_bg_sync = false;
                    self.sky_offset = None;
                }
                Ok(Err(rej)) => {
                    self.sync_rejected = true;
                    if is_class_b {
                        warn!(
                            "Mount rejected sync (readback offset {:.2}°); skipping fine re-GoTo",
                            rej.offset_deg
                        );
                        self.finish_post_stop_tracking(err_deg, Some(MountNotice::CommandRejected));
                        return;
                    }
                    sync_rejection = Some(rej);
                }
                Err(e) => {
                    self.log_io_error("Mount sync I/O error", &e);
                    self.disconnect_on_io_error();
                    return;
                }
            }
        }

        let (target_ra_jnow, target_dec_jnow) = self.eyepiece_to_center_jnow(target_j2000);
        let cmd_jnow = if !is_class_b && self.sync_rejected {
            let (rb_ra, rb_dec, rb_sep) = if let Some(rej) = sync_rejection {
                (rej.readback_jnow.0, rej.readback_jnow.1, rej.offset_deg)
            } else {
                let Some(driver) = self.driver.as_mut() else {
                    return;
                };
                let status = match driver.poll() {
                    Ok(s) => s,
                    Err(e) => {
                        self.log_io_error(
                            "Mount readback poll before syncless offset GoTo failed",
                            &e,
                        );
                        self.disconnect_on_io_error();
                        return;
                    }
                };
                self.last_status = Some(status);
                let sep = angular_separation_deg(
                    solved_ra_jnow,
                    solved_dec_jnow,
                    status.ra_jnow_deg,
                    status.dec_jnow_deg,
                );
                (status.ra_jnow_deg, status.dec_jnow_deg, sep)
            };
            self.record_class_a_sky_offset(solved_ra_jnow, solved_dec_jnow, rb_ra, rb_dec, rb_sep);
            if let Some(status) = self.last_status {
                self.publish_estimated_j2000(&status);
            }
            if rb_sep > CLASS_A_MAX_OFFSET_CENTER_DEG {
                warn!(
                    "Mount rejected sync (offset {:.2}° > {:.0}°); skipping syncless re-GoTo",
                    rb_sep, CLASS_A_MAX_OFFSET_CENTER_DEG
                );
                self.finish_post_stop_tracking(err_deg, Some(MountNotice::CommandRejected));
                return;
            }
            info!(
                "Mount sync rejected (offset {:.2}°); issuing syncless offset re-GoTo (pass {})",
                rb_sep,
                fine_passes_done + 1
            );
            transport_sky_coord(
                solved_ra_jnow,
                solved_dec_jnow,
                rb_ra,
                rb_dec,
                target_ra_jnow,
                target_dec_jnow,
            )
        } else {
            (target_ra_jnow, target_dec_jnow)
        };

        // Atomically verify `seq` has not been superseded while blocking on sync/poll I/O;
        // if stale, return without reconciling so a newly queued command keeps its fence.
        if !self.handle.with_current_seq(seq, || {
            self.handle.set_wants_solve(false);
            self.handle.set_goto_active(true);
            self.handle.mark_slew_started();
        }) {
            return;
        }
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.goto_jnow(cmd_jnow.0, cmd_jnow.1, true) {
            Ok(true) => {
                self.enter_slewing_state(target_j2000, seq, fine_passes_done + 1, Some(err_deg));
            }
            Ok(false) => {
                warn!("Mount rejected fine re-GoTo command");
                self.finish_post_stop_tracking(err_deg, Some(MountNotice::CommandRejected));
            }
            Err(e) => {
                self.log_io_error("Mount fine re-GoTo I/O error", &e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn handle_target_lock_solve(&mut self, ep_j2000: (f64, f64), center_j2000: (f64, f64)) {
        let Some((target, seq)) = self.target_lock.target else {
            return;
        };
        if self.handle.is_stale_cmd(seq) || !self.is_auto_centering_active() || self.hc_slewing {
            return;
        }
        let Some(status) = self.last_status else {
            return;
        };
        if status.is_slewing || status.is_parked || status.at_zero {
            return;
        }

        let err_deg = angular_separation_deg(ep_j2000.0, ep_j2000.1, target.0, target.1);
        if err_deg <= TARGET_LOCK_DRIFT_THRESHOLD_DEG {
            self.target_lock.reset_confirmations();
            return;
        }

        if err_deg > TARGET_LOCK_MAX_DRIFT_DEG {
            self.target_lock.drift_confirmations = 0;
            self.target_lock.jump_confirmations =
                self.target_lock.jump_confirmations.saturating_add(1);
            if self.target_lock.jump_confirmations >= TARGET_LOCK_CONFIRM_SOLVES {
                self.rearm_bg_sync();
                if status.is_tracking {
                    self.handle_background_sync(center_j2000.0, center_j2000.1);
                }
                self.disarm_target_lock(
                    MountNotice::MovedOffTarget,
                    &format!("mount moved > {:.0}° off target", TARGET_LOCK_MAX_DRIFT_DEG),
                );
            }
            return;
        }

        if !status.is_tracking {
            return;
        }

        self.target_lock.jump_confirmations = 0;
        if self
            .target_lock
            .last_recenter_at
            .is_some_and(|t| t.elapsed() < self.timings.target_lock_cooldown)
        {
            return;
        }

        self.target_lock.drift_confirmations =
            self.target_lock.drift_confirmations.saturating_add(1);
        if self.target_lock.drift_confirmations < TARGET_LOCK_CONFIRM_SOLVES {
            return;
        }

        let (target_ra_jnow, target_dec_jnow) = self.to_jnow(target.0, target.1);
        if let Some((alt, _)) = self.alt_az_now(target_ra_jnow, target_dec_jnow) {
            let (min_alt, max_alt) = self.handle.slew_limits();
            if alt < min_alt || alt > max_alt {
                self.disarm_target_lock(
                    MountNotice::TargetAltitudeLimit,
                    &format!("target altitude {:.1}° outside limits", alt),
                );
                return;
            }
        }

        let (center_ra_jnow, center_dec_jnow) = self.to_jnow(center_j2000.0, center_j2000.1);
        let (center_tgt_ra_jnow, center_tgt_dec_jnow) = self.eyepiece_to_center_jnow(target);
        let Some(is_alt_az) = self.driver.as_ref().map(|d| d.is_alt_az()) else {
            return;
        };
        if self.is_near_axis_pole(is_alt_az, center_ra_jnow, center_dec_jnow)
            || self.is_near_axis_pole(is_alt_az, center_tgt_ra_jnow, center_tgt_dec_jnow)
        {
            return;
        }

        // Overlap `goto_active = true` before clearing `target_lock_armed` so `abort_if_active()`
        // never observes a gap across blocking sync I/O.
        if !self.handle.with_current_seq(seq, || {
            self.handle.set_goto_active(true);
            self.handle.set_target_lock_armed(false);
        }) {
            return;
        }
        self.target_lock.last_recenter_at = Some(Instant::now());
        self.target_lock.reset_confirmations();

        info!(
            "Auto-centering drift {:.3}° > {:.3}°; syncing and issuing fine recenter",
            err_deg, TARGET_LOCK_DRIFT_THRESHOLD_DEG
        );
        self.issue_fine_recenter(
            (center_ra_jnow, center_dec_jnow),
            target,
            seq,
            0,
            err_deg,
            true,
        );
    }

    fn handle_background_sync(&mut self, solved_ra_j2000: f64, solved_dec_j2000: f64) {
        let Some(status) = self.last_status else {
            return;
        };
        if status.is_slewing || status.is_parked || status.at_zero {
            return;
        }
        let Some((is_alt_az, was_calibrated, is_class_b)) = self
            .driver
            .as_ref()
            .map(|d| (d.is_alt_az(), d.is_calibrated(), d.requires_host_tracking()))
        else {
            return;
        };

        let (solved_ra_jnow, solved_dec_jnow) = self.to_jnow(solved_ra_j2000, solved_dec_j2000);

        // Throttled passive Class B sky-model collection: accept the first solve immediately
        // (unlocking GoTo), then only sample when time >= 1s AND sky has moved >= 2°.
        if !was_calibrated {
            let now = Instant::now();
            if let Some((prev_at, prev_ra, prev_dec)) = self.last_passive_sample {
                let sky_sep =
                    angular_separation_deg(solved_ra_jnow, solved_dec_jnow, prev_ra, prev_dec);
                if now.duration_since(prev_at) < PASSIVE_CAL_MIN_INTERVAL
                    || sky_sep < PASSIVE_CAL_MIN_SKY_SEP_DEG
                {
                    return;
                }
            }
            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            self.last_passive_sample = Some((now, solved_ra_jnow, solved_dec_jnow));
            match driver.sync_jnow(solved_ra_jnow, solved_dec_jnow) {
                Ok(_) => {
                    let goto_ready = driver.is_goto_ready();
                    let calibrated = driver.is_calibrated();
                    self.handle.set_goto_ready(goto_ready);
                    if calibrated {
                        self.needs_bg_sync = false;
                        self.update_wants_solve();
                        if !self.tracking_paused {
                            match self.ensure_tracking() {
                                Ok(StartTrackingOutcome::Started) => {
                                    self.handle
                                        .set_state_and_notice(MountUiState::Tracking, None);
                                }
                                Ok(StartTrackingOutcome::Refused) => {
                                    self.handle
                                        .set_state_and_notice(MountUiState::Connected, None);
                                }
                                Ok(StartTrackingOutcome::SafetyHalt(notice)) => {
                                    self.handle.set_state_and_notice(
                                        MountUiState::Connected,
                                        Some(notice),
                                    );
                                }
                                Err(e) => {
                                    self.log_io_error(
                                        "Start tracking after passive calibration failed",
                                        &e,
                                    );
                                    self.disconnect_on_io_error();
                                    return;
                                }
                            }
                        } else {
                            self.handle
                                .set_state_and_notice(MountUiState::Connected, None);
                        }
                    } else if goto_ready {
                        self.handle
                            .set_state_and_notice(MountUiState::Connected, None);
                    }
                }
                Err(e) => {
                    self.log_io_error("Passive Class B calibration sample I/O error", &e);
                    self.disconnect_on_io_error();
                }
            }
            return;
        }

        // Silent exact-axis-pole singularity guard (no user-facing banner).
        if self.is_near_axis_pole(is_alt_az, solved_ra_jnow, solved_dec_jnow) {
            return;
        }

        let mount_err = angular_separation_deg(
            solved_ra_jnow,
            solved_dec_jnow,
            status.ra_jnow_deg,
            status.dec_jnow_deg,
        );
        if mount_err < BG_SYNC_TOLERANCE_DEG {
            self.needs_bg_sync = false;
            self.sky_offset = None;
            self.update_wants_solve();
            return;
        }

        if !is_class_b {
            match self.ensure_tracking() {
                Ok(StartTrackingOutcome::Started) => {}
                Ok(StartTrackingOutcome::Refused) => {
                    if !self.is_target_lock_active() {
                        self.sync_rejected = true;
                        self.update_wants_solve();
                    }
                    return;
                }
                Ok(StartTrackingOutcome::SafetyHalt(notice)) => {
                    let ui_state = self.ready_idle_ui_state();
                    self.handle.set_state_and_notice(ui_state, Some(notice));
                    return;
                }
                Err(e) => {
                    self.log_io_error("Mount start tracking before background sync failed", &e);
                    self.disconnect_on_io_error();
                    return;
                }
            }
        }

        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.sync_jnow(solved_ra_jnow, solved_dec_jnow) {
            Ok(Ok(())) => {
                if is_class_b && !driver.is_calibrated() {
                    self.finish_class_b_model_reset_idle((solved_ra_jnow, solved_dec_jnow));
                    return;
                }
                info!(
                    "Background mount sync succeeded (corrected {:.3}° offset)",
                    mount_err
                );
                self.needs_bg_sync = false;
                self.sky_offset = None;
                self.update_wants_solve();
                if is_class_b {
                    self.finish_goto_tracking(None);
                } else {
                    self.handle
                        .set_state_and_notice(MountUiState::Tracking, None);
                }
            }
            Ok(Err(rej)) => {
                warn!(
                    "Background mount sync rejected (readback offset {:.2}°)",
                    rej.offset_deg
                );
                self.sync_rejected = true;
                if !is_class_b {
                    self.record_class_a_sky_offset(
                        solved_ra_jnow,
                        solved_dec_jnow,
                        rej.readback_jnow.0,
                        rej.readback_jnow.1,
                        rej.offset_deg,
                    );
                }
                if !self.is_target_lock_active() || self.sky_offset.is_none() {
                    let cur_state = self.handle.telemetry().state;
                    self.handle
                        .set_state_and_notice(cur_state, Some(MountNotice::CommandRejected));
                }
                self.update_wants_solve();
            }
            Err(e) => {
                self.log_io_error("Background mount sync I/O error", &e);
                self.disconnect_on_io_error();
            }
        }
    }
}
