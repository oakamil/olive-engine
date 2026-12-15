// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Class B 2-step auto-calibration probe state machine and pole/horizon adaptive step sizing.

use std::time::Instant;

use log::warn;

use super::super::{MountRawStatus, MountUiState};
use super::{ControllerState, MountController};

const CALIBRATION_HARD_MIN_ALT_DEG: f64 = 3.0;
const CALIBRATION_HARD_MAX_ALT_DEG: f64 = 87.0;
const CALIBRATION_SOFT_MIN_ALT_DEG: f64 = 10.0;
const CALIBRATION_SOFT_MAX_ALT_DEG: f64 = 78.0;
const CALIBRATION_STEP_DEG: f64 = 5.0;
const CALIBRATION_SMALL_STEP_DEG: f64 = 2.5;
const CALIBRATION_RETREAT_STEP_DEG: f64 = -7.5;
const CALIBRATION_POLE_EXTRA_STEP_DEG: f64 = 6.5;
const CALIBRATION_MIN_POLE_CLEARANCE_DEG: f64 = 3.0;
const CALIBRATION_POLE_NEAR_DEG: f64 = 6.0;
const CALIBRATION_POLE_MID_DEG: f64 = 9.0;
const CALIBRATION_POLE_NEAR_AX2_STEP_DEG: f64 = 9.0;
const CALIBRATION_POLE_MID_AX2_STEP_DEG: f64 = 3.0;
const CALIBRATION_MAX_AX1_STEP_DEG: f64 = 20.0;

#[derive(Clone, Copy, Debug)]
pub(super) enum CalStep {
    WaitInitialSolve {
        epoch: u64,
        deadline: Instant,
    },
    SlewAx1 {
        started_at: Instant,
        slew_seen: bool,
    },
    WaitAx1Solve {
        epoch: u64,
        deadline: Instant,
    },
    SlewAx2 {
        started_at: Instant,
        slew_seen: bool,
        retreat_from_alt0: Option<f64>,
    },
    WaitAx2Solve {
        epoch: u64,
        deadline: Instant,
        retreat_from_alt0: Option<f64>,
    },
}

impl CalStep {
    pub(super) fn is_slewing(&self) -> bool {
        matches!(self, Self::SlewAx1 { .. } | Self::SlewAx2 { .. })
    }

    pub(super) fn wait_deadline(&self) -> Option<Instant> {
        match *self {
            Self::WaitInitialSolve { deadline, .. }
            | Self::WaitAx1Solve { deadline, .. }
            | Self::WaitAx2Solve { deadline, .. } => Some(deadline),
            Self::SlewAx1 { .. } | Self::SlewAx2 { .. } => None,
        }
    }

    fn update_wait_fence(&mut self, new_epoch: u64, new_deadline: Option<Instant>) {
        match self {
            Self::WaitInitialSolve { epoch, deadline }
            | Self::WaitAx1Solve { epoch, deadline }
            | Self::WaitAx2Solve {
                epoch, deadline, ..
            } => {
                *epoch = new_epoch;
                if let Some(d) = new_deadline {
                    *deadline = d;
                }
            }
            Self::SlewAx1 { .. } | Self::SlewAx2 { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum CalPostAction {
    TrackInPlace,
    ReturnToInitialAndTrack,
    GoTo(f64, f64, u64),
}

impl CalPostAction {
    pub(super) fn is_goto_active(self) -> bool {
        !matches!(self, CalPostAction::TrackInPlace)
    }
}

/// Chooses the Axis-2 calibration jog step so that regardless of Axis-2 sign, the
/// post-jog declination always lands at least 3° away from the celestial pole.
fn calibration_ax2_step_deg(dec_jnow_deg: f64) -> f64 {
    let d_pole = 90.0 - dec_jnow_deg.abs();
    if d_pole < CALIBRATION_POLE_NEAR_DEG {
        CALIBRATION_POLE_NEAR_AX2_STEP_DEG
    } else if d_pole < CALIBRATION_POLE_MID_DEG {
        CALIBRATION_POLE_MID_AX2_STEP_DEG
    } else {
        CALIBRATION_STEP_DEG
    }
}

/// Scales the Axis-1 calibration jog step by `1 / min(|cos dec|, |cos alt|)` (capped at 20°)
/// so both EQ mounts near a celestial pole and Alt-Az mounts near zenith trace a clean sky arc.
fn calibration_ax1_step_deg(dec_jnow_deg: f64, alt_deg: Option<f64>) -> f64 {
    let cos_dec = dec_jnow_deg.to_radians().cos().abs();
    let cos_min = alt_deg
        .map_or(cos_dec, |a| cos_dec.min(a.to_radians().cos().abs()))
        .max(CALIBRATION_STEP_DEG / CALIBRATION_MAX_AX1_STEP_DEG);
    (CALIBRATION_STEP_DEG / cos_min).clamp(CALIBRATION_STEP_DEG, CALIBRATION_MAX_AX1_STEP_DEG)
}

impl MountController {
    pub(super) fn refresh_cal_wait_fence(&mut self, new_deadline: Option<Instant>) {
        if self.is_motor_slewing() {
            return;
        }
        let new_epoch = self.handle.clear_slewing(false);
        if let ControllerState::Calibrating { ref mut step, .. } = self.state {
            step.update_wait_fence(new_epoch, new_deadline);
        }
    }

    pub(super) fn start_calibration(&mut self, post_action: CalPostAction) {
        if !matches!(post_action, CalPostAction::GoTo(..)) {
            self.clear_target_lock();
        }
        self.handle.clear_manual_slew_slot();
        self.tracking_paused = false;
        if self.is_actively_moving() {
            let Some(motors_moving) = self.abort_driver_motion("Abort before calibration failed")
            else {
                return;
            };
            self.handle.clear_slewing(motors_moving);
        } else if self.handle.is_physically_slewing() {
            self.handle.clear_slewing(false);
        }

        self.handle.set_goto_active(post_action.is_goto_active());
        let epoch = self.handle.slew_epoch();
        let deadline = Instant::now() + self.compute_solve_timeout();
        self.state = ControllerState::Calibrating {
            step: CalStep::WaitInitialSolve { epoch, deadline },
            post_action,
        };
        self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
        self.update_wants_solve();
        let notice = if post_action.is_goto_active() {
            "Detecting mount alignment..."
        } else {
            "Calibrating mount: waiting for initial plate solve..."
        };
        self.handle
            .set_state_and_notice(MountUiState::Calibrating, Some(notice.to_string()));
    }

    pub(super) fn poll_calibrating(&mut self, now: Instant, raw: &MountRawStatus) {
        match self.state {
            ControllerState::Calibrating {
                step: ref mut step @ (CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. }),
                post_action,
            } => {
                let (is_ax1, started_at, slew_seen, retreat_from_alt0) = match step {
                    CalStep::SlewAx1 {
                        started_at,
                        slew_seen,
                    } => (true, *started_at, slew_seen, None),
                    CalStep::SlewAx2 {
                        started_at,
                        slew_seen,
                        retreat_from_alt0,
                    } => (false, *started_at, slew_seen, *retreat_from_alt0),
                    _ => unreachable!(),
                };
                if raw.is_slewing {
                    *slew_seen = true;
                } else if *slew_seen
                    || now.saturating_duration_since(started_at) >= self.timings.coarse_start_grace
                {
                    if is_ax1 {
                        self.advance_cal_slew_to_wait(post_action, |epoch, deadline| {
                            CalStep::WaitAx1Solve { epoch, deadline }
                        });
                    } else {
                        self.advance_cal_slew_to_wait(post_action, |epoch, deadline| {
                            CalStep::WaitAx2Solve {
                                epoch,
                                deadline,
                                retreat_from_alt0,
                            }
                        });
                    }
                }
            }
            ControllerState::Calibrating { .. } => {
                if raw.is_slewing {
                    self.handle_external_slew_interrupt(
                        "Manual/external slew detected during calibration; cancelling calibration",
                    );
                }
            }
            _ => {}
        }
    }

    fn advance_cal_slew_to_wait(
        &mut self,
        post_action: CalPostAction,
        make_wait: impl FnOnce(u64, Instant) -> CalStep,
    ) {
        let post_stop_epoch = self.handle.clear_slewing(true);
        let deadline = Instant::now() + self.compute_solve_timeout();
        self.state = ControllerState::Calibrating {
            step: make_wait(post_stop_epoch, deadline),
            post_action,
        };
        self.update_wants_solve();
    }

    fn record_cal_sample_and_jog(
        &mut self,
        ra_jnow: f64,
        dec_jnow: f64,
        d1: f64,
        d2: f64,
        post_action: CalPostAction,
        make_slew: impl FnOnce(Instant) -> CalStep,
        step_notice: &str,
    ) {
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.sync_jnow(ra_jnow, dec_jnow) {
            Ok(Ok(())) => {}
            Ok(Err(rej)) => {
                warn!(
                    "Calibration sample rejected (offset {:.2}°)",
                    rej.offset_deg
                );
                let ui_state = self.ready_idle_ui_state();
                self.finish_goto_idle(
                    false,
                    false,
                    ui_state,
                    Some(format!(
                        "Calibration sample rejected (offset {:.2}°)",
                        rej.offset_deg
                    )),
                );
                return;
            }
            Err(e) => {
                self.log_io_error("Calibration sample failed", &e);
                self.disconnect_on_io_error();
                return;
            }
        }
        self.handle.mark_slew_started();
        match driver.jog_axes_rad(d1, d2) {
            Ok(true) => {
                self.state = ControllerState::Calibrating {
                    step: make_slew(Instant::now()),
                    post_action,
                };
                self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
                self.update_wants_solve();
                self.handle
                    .set_state_and_notice(MountUiState::Calibrating, Some(step_notice.to_string()));
            }
            Ok(false) => {
                self.finish_goto_idle(
                    true,
                    false,
                    MountUiState::NeedsCalibration,
                    Some("Mount does not support calibration jog".to_string()),
                );
            }
            Err(e) => {
                self.log_io_error("Calibration jog failed", &e);
                self.disconnect_on_io_error();
            }
        }
    }

    pub(super) fn handle_calibrate(&mut self, cmd_seq: u64) {
        if self.handle.is_stale_cmd(cmd_seq) || !self.ensure_connected_or_notify() {
            return;
        }
        self.reconcile_fence_with_state();
        if self.is_driver_calibrated() || matches!(self.state, ControllerState::Calibrating { .. })
        {
            self.preserve_active_seq(cmd_seq);
            return;
        }
        self.start_calibration(CalPostAction::TrackInPlace);
    }

    pub(super) fn handle_calibration_solve(
        &mut self,
        ra_j2000: f64,
        dec_j2000: f64,
        solve_epoch: u64,
    ) {
        let ControllerState::Calibrating { step, post_action } = self.state else {
            return;
        };
        let (ra_jnow, dec_jnow) = self.to_jnow(ra_j2000, dec_j2000);

        match step {
            CalStep::WaitInitialSolve { epoch, .. } => {
                if solve_epoch != epoch {
                    return;
                }
                let alt0_opt = self.alt_az_now(ra_jnow, dec_jnow).map(|(alt, _)| alt);
                if let Some(alt) = alt0_opt
                    && !(CALIBRATION_HARD_MIN_ALT_DEG..=CALIBRATION_HARD_MAX_ALT_DEG).contains(&alt)
                {
                    warn!(
                        "Rejected calibration probe at altitude {:.1}° (outside {:.0}°–{:.0}°)",
                        alt, CALIBRATION_HARD_MIN_ALT_DEG, CALIBRATION_HARD_MAX_ALT_DEG
                    );
                    let ui_state = self.ready_idle_ui_state();
                    self.finish_goto_idle(
                        false,
                        false,
                        ui_state,
                        Some(format!(
                            "Aim between {:.0}°–{:.0}° altitude before calibrating (current {:.1}°)",
                            CALIBRATION_HARD_MIN_ALT_DEG, CALIBRATION_HARD_MAX_ALT_DEG, alt
                        )),
                    );
                    return;
                }
                let next_action = match post_action {
                    CalPostAction::ReturnToInitialAndTrack => {
                        CalPostAction::GoTo(ra_j2000, dec_j2000, self.handle.cmd_seq())
                    }
                    other => other,
                };
                self.handle.set_goto_active(next_action.is_goto_active());
                if let Some(driver) = self.driver.as_mut() {
                    driver.reset_calibration();
                }
                self.last_passive_sample = None;
                // Near horizon/zenith edges, probe +2.5° first so we learn Axis-2 sign safely
                // before committing to a full step; otherwise jog normal Axis-2 step.
                let (ax2_step_deg, retreat_from_alt0) = match alt0_opt {
                    Some(alt)
                        if !(CALIBRATION_SOFT_MIN_ALT_DEG..=CALIBRATION_SOFT_MAX_ALT_DEG)
                            .contains(&alt) =>
                    {
                        (CALIBRATION_SMALL_STEP_DEG, Some(alt))
                    }
                    _ => (calibration_ax2_step_deg(dec_jnow), None),
                };
                self.record_cal_sample_and_jog(
                    ra_jnow,
                    dec_jnow,
                    0.0,
                    ax2_step_deg.to_radians(),
                    next_action,
                    |started_at| CalStep::SlewAx2 {
                        started_at,
                        slew_seen: false,
                        retreat_from_alt0,
                    },
                    "Calibrating mount (step 1/2)...",
                );
            }
            CalStep::WaitAx2Solve {
                epoch,
                retreat_from_alt0,
                ..
            } => {
                if solve_epoch != epoch {
                    return;
                }
                let alt1_opt = self.alt_az_now(ra_jnow, dec_jnow).map(|(alt, _)| alt);
                if let Some(alt0) = retreat_from_alt0 {
                    let moved_toward_edge = alt1_opt.is_some_and(|alt1| {
                        (alt0 > CALIBRATION_SOFT_MAX_ALT_DEG && alt1 >= alt0)
                            || (alt0 < CALIBRATION_SOFT_MIN_ALT_DEG && alt1 <= alt0)
                    });
                    // Retreat inward if +2.5° moved toward the edge, or step clear of a celestial pole.
                    let extra_ax2_step = if moved_toward_edge {
                        Some(CALIBRATION_RETREAT_STEP_DEG)
                    } else if 90.0 - dec_jnow.abs() < CALIBRATION_MIN_POLE_CLEARANCE_DEG {
                        Some(CALIBRATION_POLE_EXTRA_STEP_DEG)
                    } else {
                        None
                    };
                    if let Some(step_deg) = extra_ax2_step {
                        self.record_cal_sample_and_jog(
                            ra_jnow,
                            dec_jnow,
                            0.0,
                            step_deg.to_radians(),
                            post_action,
                            |started_at| CalStep::SlewAx2 {
                                started_at,
                                slew_seen: false,
                                retreat_from_alt0: None,
                            },
                            "Calibrating mount (step 1/2)...",
                        );
                        return;
                    }
                }
                let ax1_step_rad = calibration_ax1_step_deg(dec_jnow, alt1_opt).to_radians();
                self.record_cal_sample_and_jog(
                    ra_jnow,
                    dec_jnow,
                    ax1_step_rad,
                    0.0,
                    post_action,
                    |started_at| CalStep::SlewAx1 {
                        started_at,
                        slew_seen: false,
                    },
                    "Calibrating mount (step 2/2)...",
                );
            }
            CalStep::WaitAx1Solve { epoch, .. } => {
                if solve_epoch != epoch {
                    return;
                }
                let Some(driver) = self.driver.as_mut() else {
                    return;
                };
                let sync_ok = match driver.sync_jnow(ra_jnow, dec_jnow) {
                    Ok(Ok(())) => true,
                    Ok(Err(rej)) => {
                        warn!(
                            "Calibration final sample rejected (offset {:.2}°)",
                            rej.offset_deg
                        );
                        false
                    }
                    Err(e) => {
                        self.log_io_error("Calibration final sample failed", &e);
                        self.disconnect_on_io_error();
                        return;
                    }
                };
                if sync_ok && driver.is_calibrated() {
                    self.handle.set_goto_ready(driver.is_goto_ready());
                    self.needs_bg_sync = false;
                    match post_action {
                        CalPostAction::GoTo(tgt_ra, tgt_dec, seq) => {
                            self.start_coarse_goto(
                                tgt_ra,
                                tgt_dec,
                                seq,
                                false,
                                MountUiState::Tracking,
                            );
                        }
                        CalPostAction::TrackInPlace | CalPostAction::ReturnToInitialAndTrack => {
                            self.finish_goto_tracking(None);
                        }
                    }
                } else {
                    warn!("Class B auto-calibration failed to converge; resetting sky model");
                    driver.reset_calibration();
                    self.last_passive_sample = None;
                    self.handle.set_goto_ready(false);
                    self.finish_goto_idle(
                        false,
                        false,
                        MountUiState::NeedsCalibration,
                        Some("Calibration failed — try another sky region".to_string()),
                    );
                }
            }
            CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. } => {}
        }
    }
}
