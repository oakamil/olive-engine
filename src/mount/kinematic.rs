// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Generic Class B kinematic wrapper (`KinematicMount<M: RawAxisMount>`).
//!
//! Bridges raw two-axis motor-controller mounts (Sky-Watcher SynScan UDP,
//! Celestron AUX TCP) onto [`MountDriver`] by owning the `SO(3)`
//! [`GimbalSkyModel`] and refreshing dual-axis tracking velocities inside `poll()`.

use std::f64::consts::PI;
use std::io::Result as IoResult;
use std::mem::take;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use log::{debug, info, warn};
use starfield::time::Timescale;

use super::sky_model::{GimbalSkyModel, TrackingHaltReason, wrap_pi};
use super::{
    MountDriver, MountNotice, MountRawStatus, SafetyEvent, StartTrackingOutcome, SyncRejection,
    TrackingRate, angular_separation_deg,
};

/// Sidereal angular rate (rad/s). Shared with `SkyWatcherMount`.
pub(super) const SIDEREAL_RAD_PER_SEC: f64 = 7.292_115_855_3e-5;
/// Eastward mean lunar RA drift relative to sidereal (`15.041"/s - 14.492"/s` ≈ `0.549"/s`).
const LUNAR_RA_DRIFT_DEG_PER_SEC: f64 = 0.549_014_9 / 3_600.0;
/// Minimum non-zero tracking velocity below which axes are commanded to halt (rad/s).
pub(super) const MIN_RATE_RAD_PER_SEC: f64 = 1e-7;
/// Bitmask for 24-bit unsigned motor encoder counts and step offsets (`0..2^24`).
pub(super) const ENCODER_24BIT_MASK: u32 = 0x00FF_FFFF;
/// Modulus (`2^24`) for single-turn 24-bit motor encoder positions.
pub(super) const ENCODER_24BIT_MOD: i64 = 1 << 24;
const ENCODER_24BIT_SIGN_SHIFT: u32 = 8;
/// Maximum residual sky error allowed after a single-point Class B local sync before re-calibrating.
const MAX_LOCAL_SYNC_ERROR_DEG: f64 = 0.25;
/// Combined tracking + trim shaft ceiling (`100x` sidereal, below Sky-Watcher's `128x` `:G1` cap).
const MAX_TRACK_RATE_RAD_PER_SEC: f64 = 100.0 * SIDEREAL_RAD_PER_SEC;
/// Minimum `|cos(phi2)|` denominator so Axis-1 sky trim saturates smoothly at `MAX_TRACK_RATE_RAD_PER_SEC`.
const TRACK_TRIM_COS_FLOOR: f64 = SIDEREAL_RAD_PER_SEC / MAX_TRACK_RATE_RAD_PER_SEC;
const TRACK_TRIM_GAIN: f64 = 0.2;
const RECONNECT_VERIFY_MAX_ERR_DEG: f64 = 2.0;
const MAX_SKY_ERROR_DEG: f64 = 180.0;
const SLEW_START_GRACE: Duration = Duration::from_millis(350);
/// Reject cross-axis encoder baselines when Wi-Fi jitter or a retry skewed the two axis reads.
const MAX_CLEAN_AXIS_READ: Duration = Duration::from_millis(200);
const MAX_GOTO_CONTINUATION_LEGS: u8 = 4;
const MIN_GOTO_LEG_PROGRESS_RAD: f64 = PI / 180.0;
const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3_600.0);
/// Skip redundant tracking rate updates when direction matches within `0.15"/s` (`< 0.75"` max lag).
const TRACK_RATE_DEADBAND_RAD_S: f64 = 0.15 * ARCSEC_TO_RAD;
const EXT_SLEW_RATE_MARGIN: f64 = 0.15;
const EXT_SLEW_START_BASE_RAD: f64 = 12.0 * ARCSEC_TO_RAD;
const EXT_SLEW_START_RATE_RAD_S: f64 = 2.0 * SIDEREAL_RAD_PER_SEC;
const EXT_SLEW_STOP_BASE_RAD: f64 = 5.0 * ARCSEC_TO_RAD;
/// Exceeds 1x sidereal so hardware that resumes sidereal tracking on HC release still settles.
const EXT_SLEW_STOP_RATE_RAD_S: f64 = 1.5 * SIDEREAL_RAD_PER_SEC;
const EXT_SLEW_MIN_DT_SECS: f64 = 0.05;

fn axis_exceeded_expected(delta: f64, dt: f64, cmd_rate: f64) -> bool {
    let expected = cmd_rate * dt;
    // Distance outside [0, expected] so worm backlash or lag toward 0 never false-triggers.
    let excess = (delta - 0.5 * expected).abs() - 0.5 * expected.abs();
    let rate_tol = (EXT_SLEW_START_RATE_RAD_S * dt).max(cmd_rate.abs() * EXT_SLEW_RATE_MARGIN * dt);
    excess > EXT_SLEW_START_BASE_RAD + rate_tol
}

/// Computes the shortest signed 24-bit step delta (`-2^23..2^23`) from `from_raw` to `to_raw`.
pub(super) fn signed_delta_24bit(from_raw: u32, to_raw: u32) -> i32 {
    let d = (to_raw & ENCODER_24BIT_MASK).wrapping_sub(from_raw & ENCODER_24BIT_MASK);
    ((d << ENCODER_24BIT_SIGN_SHIFT) as i32) >> ENCODER_24BIT_SIGN_SHIFT
}

/// Unwraps 24-bit unsigned motor encoder counts (`0..2^24`) into continuous signed steps.
pub(super) struct AxisUnwrapper {
    last_raw: u32,
    unwrapped: i64,
}

impl AxisUnwrapper {
    pub(super) fn new(initial_raw: u32, origin: i64) -> Self {
        let r = initial_raw & ENCODER_24BIT_MASK;
        Self {
            last_raw: r,
            unwrapped: r as i64 - origin,
        }
    }

    pub(super) fn update(&mut self, raw: u32) -> i64 {
        let r = raw & ENCODER_24BIT_MASK;
        let delta = signed_delta_24bit(self.last_raw, r);
        self.last_raw = r;
        self.unwrapped += delta as i64;
        self.unwrapped
    }

    pub(super) fn current(&self) -> i64 {
        self.unwrapped
    }
}

/// Minimal synchronous two-axis raw motor controller interface.
pub(super) trait RawAxisMount: Send {
    /// Human-readable motor-controller model name identified during handshake.
    fn model_name(&self) -> &str;
    /// Protocol-level Alt-Az fallback prior used before [`GimbalSkyModel`] infers physical mount geometry.
    fn is_alt_az(&self) -> bool;
    /// Returns unwrapped encoder shaft angles `(axis1_rad, axis2_rad)`.
    fn read_axes_rad(&mut self) -> IoResult<(f64, f64)>;
    /// Returns `true` if either axis is currently executing a GoTo or high-speed slew.
    fn is_slewing(&mut self) -> IoResult<bool>;
    /// Commands both axes to slew to unwrapped target angles `(axis1_rad, axis2_rad)`.
    fn goto_axes_rad(&mut self, ax1_rad: f64, ax2_rad: f64) -> IoResult<()>;
    /// Optional maximum single-command GoTo arc (radians, `< π`) for mounts whose hardware GoTo
    /// takes modulo-2π absolute targets and would otherwise wrap `> π` meridian flips backward.
    fn max_goto_step_rad(&self) -> Option<f64> {
        None
    }
    /// Optional `(min_step_rad, slow_threshold_rad)` per axis for physical slew-time lead estimation.
    fn axis_goto_timing(&self, _idx: usize) -> Option<(f64, f64)> {
        None
    }
    /// Sets continuous tracking velocities `(rad/sec, rad/sec)` on both axes.
    fn set_rates_rad_per_sec(&mut self, rate1: f64, rate2: f64) -> IoResult<()>;
    /// Clears any cached tracking velocity state after external motion may have altered hardware rates.
    fn invalidate_rate_cache(&mut self) {}
    /// Commands continuous manual slewing (`axis*_dir` in `-1..=1`, `speed` in `1..=9`),
    /// or stops and waits for deceleration settle when `(0, 0, _)` or `speed == 0`.
    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()>;
    /// Bounded, non-cancellable emergency halt of all motion on both axes.
    fn abort(&mut self) -> IoResult<()>;
    /// Normal live-link halt of active axis motion (defaults to [`Self::abort`]).
    fn stop_axes(&mut self) -> IoResult<()> {
        self.abort()
    }
    /// Waits (bounded) for any decelerating axes to come to rest before sampling encoders.
    fn wait_until_stopped(&mut self) -> IoResult<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingGoto {
    final_t1: f64,
    final_t2: f64,
    remaining_legs: u8,
    prev_max_err: f64,
}

/// Class B mount driver owning the `SO(3)` sky model and dual-axis tracking loop.
pub(super) struct KinematicMount<M: RawAxisMount> {
    raw: M,
    timescale: Arc<Timescale>,
    model: GimbalSkyModel,
    restored_unverified: bool,
    tracking: bool,
    tracking_rate: TrackingRate,
    manual_moving: bool,
    pending_goto: Option<PendingGoto>,
    in_continuation_leg: bool,
    our_slew_started_at: Option<Instant>,
    our_slew_seen: bool,
    track_target_jnow: Option<(f64, f64)>,
    track_anchor_at: Option<DateTime<Utc>>,
    cmd_rates: Option<(f64, f64)>,
    last_axes_sample: Option<(f64, f64, Instant)>,
    /// `Some(was_tracking)` while an external/hand-controller slew is in progress.
    ext_slew_was_tracking: Option<bool>,
}

impl<M: RawAxisMount> KinematicMount<M> {
    pub(super) fn new(raw: M, timescale: Arc<Timescale>, gem_meridian_flip: bool) -> Self {
        let mut model = GimbalSkyModel::default();
        model.set_gem_meridian_flip(gem_meridian_flip);
        Self {
            raw,
            timescale,
            model,
            restored_unverified: false,
            tracking: false,
            tracking_rate: TrackingRate::Sidereal,
            manual_moving: false,
            pending_goto: None,
            in_continuation_leg: false,
            our_slew_started_at: None,
            our_slew_seen: false,
            track_target_jnow: None,
            track_anchor_at: None,
            cmd_rates: None,
            last_axes_sample: None,
            ext_slew_was_tracking: None,
        }
    }

    fn estimate_lead_ms(&self, d1_rad: f64, d2_rad: f64) -> i64 {
        const SLOW_GOTO_SPEED_DEG_PER_SEC: f64 = 0.5;
        const SLOW_GOTO_OVERHEAD_SECS: f64 = 0.15;
        const FAST_GOTO_SPEED_DEG_PER_SEC: f64 = 3.0;
        const FAST_GOTO_OVERHEAD_SECS: f64 = 1.0;
        const MAX_GOTO_LEAD_SECS: f64 = 60.0;

        let axis_secs = |idx: usize, d_rad: f64| -> f64 {
            let Some((min_step, slow_thresh)) = self.raw.axis_goto_timing(idx) else {
                return 0.0;
            };
            let abs_rad = d_rad.abs();
            if abs_rad < 0.5 * min_step {
                0.0
            } else if abs_rad <= slow_thresh {
                abs_rad.to_degrees() / SLOW_GOTO_SPEED_DEG_PER_SEC + SLOW_GOTO_OVERHEAD_SECS
            } else {
                abs_rad.to_degrees() / FAST_GOTO_SPEED_DEG_PER_SEC + FAST_GOTO_OVERHEAD_SECS
            }
        };
        let secs = axis_secs(0, d1_rad)
            .max(axis_secs(1, d2_rad))
            .clamp(0.0, MAX_GOTO_LEAD_SECS);
        (secs * 1000.0).round() as i64
    }

    fn reset_slew_and_rate_state(&mut self) {
        self.pending_goto = None;
        self.in_continuation_leg = false;
        self.our_slew_started_at = None;
        self.our_slew_seen = false;
        self.cmd_rates = None;
        self.last_axes_sample = None;
        self.ext_slew_was_tracking = None;
    }

    fn clear_motion_state(&mut self) {
        self.tracking = false;
        self.manual_moving = false;
        self.track_target_jnow = None;
        self.track_anchor_at = None;
        self.reset_slew_and_rate_state();
    }

    fn finish_local_sync(&mut self, ra_deg: f64, dec_deg: f64, now: DateTime<Utc>) {
        if self.tracking {
            self.track_target_jnow = Some((ra_deg, dec_deg));
            self.track_anchor_at = Some(now);
        }
        self.last_axes_sample = None;
    }

    fn ra_drift_deg_per_sec(&self) -> f64 {
        match self.tracking_rate {
            TrackingRate::Sidereal => 0.0,
            TrackingRate::Lunar => LUNAR_RA_DRIFT_DEG_PER_SEC,
        }
    }

    fn effective_track_target_jnow(&self, now: DateTime<Utc>) -> Option<(f64, f64)> {
        let (ra0, dec0) = self.track_target_jnow?;
        let drift = self.ra_drift_deg_per_sec();
        if drift == 0.0 {
            return Some((ra0, dec0));
        }
        let dt_s = self
            .track_anchor_at
            .map_or(0.0, |t0| (now - t0).num_milliseconds() as f64 / 1000.0)
            .max(0.0);
        Some(((ra0 + drift * dt_s).rem_euclid(360.0), dec0))
    }

    fn model_sky_error_deg(
        &self,
        ax1: f64,
        ax2: f64,
        ra_deg: f64,
        dec_deg: f64,
        now: DateTime<Utc>,
    ) -> f64 {
        self.model
            .axes_to_jnow(ax1, ax2, now, &self.timescale)
            .map_or(MAX_SKY_ERROR_DEG, |(pred_ra, pred_dec)| {
                angular_separation_deg(ra_deg, dec_deg, pred_ra, pred_dec)
            })
    }

    fn reset_and_seed_observation(
        &mut self,
        ax1: f64,
        ax2: f64,
        ra_deg: f64,
        dec_deg: f64,
        now: DateTime<Utc>,
    ) -> IoResult<()> {
        if self.tracking {
            self.stop_tracking()?;
        }
        self.reset_calibration();
        self.model
            .add_observation(ax1, ax2, ra_deg, dec_deg, now, &self.timescale);
        Ok(())
    }

    fn command_goto_leg(
        &mut self,
        cur_ax1: f64,
        cur_ax2: f64,
        final_t1: f64,
        final_t2: f64,
        remaining_legs: u8,
        is_continuation: bool,
    ) -> IoResult<()> {
        let err1 = final_t1 - cur_ax1;
        let err2 = final_t2 - cur_ax2;
        let max_err = err1.abs().max(err2.abs());
        let (leg_t1, leg_t2, next_pending) = match self.raw.max_goto_step_rad() {
            Some(max_step) if max_err > max_step => {
                let d1 = err1.clamp(-max_step, max_step);
                let d2 = err2.clamp(-max_step, max_step);
                (
                    cur_ax1 + d1,
                    cur_ax2 + d2,
                    Some(PendingGoto {
                        final_t1,
                        final_t2,
                        remaining_legs,
                        prev_max_err: max_err,
                    }),
                )
            }
            _ => (final_t1, final_t2, None),
        };
        self.raw.goto_axes_rad(leg_t1, leg_t2)?;
        self.reset_slew_and_rate_state();
        self.pending_goto = next_pending;
        self.in_continuation_leg = is_continuation;
        self.our_slew_started_at = Some(Instant::now());
        Ok(())
    }

    /// Refreshes dual-axis tracking rates, returning `Ok(Some(notice))` if a safety limit halted tracking.
    fn refresh_tracking(
        &mut self,
        cur_ax1: f64,
        cur_ax2: f64,
        now: DateTime<Utc>,
    ) -> IoResult<Option<MountNotice>> {
        let Some((ra_jnow, dec_jnow)) = self.effective_track_target_jnow(now) else {
            return Ok(None);
        };
        let ((t1, t2), (v1, v2)) = match self.model.tracking_target_and_rates(
            ra_jnow,
            dec_jnow,
            cur_ax1,
            cur_ax2,
            now,
            &self.timescale,
            self.ra_drift_deg_per_sec(),
        ) {
            Ok(res) => res,
            Err(reason) => {
                let notice = match reason {
                    TrackingHaltReason::InvalidState => {
                        warn!("Tracking state invalid or uncalibrated; halting tracking");
                        MountNotice::TrackingStopped
                    }
                    TrackingHaltReason::MeridianLimit => {
                        warn!(
                            "EQ mount reached 10° past meridian limit; halting tracking for safety"
                        );
                        MountNotice::MeridianLimit
                    }
                };
                self.abort()?;
                return Ok(Some(notice));
            }
        };

        // Clamp trim in sky space (~15"/s) so centering exposures never streak, while Axis-1
        // shaft trim opens to 100x sidereal inside the >89° zenith keyhole where cos(phi2) is tiny.
        let cos_elev = self
            .model
            .cos_elevation(cur_ax2)
            .unwrap_or(1.0)
            .max(TRACK_TRIM_COS_FLOOR);
        let max_trim1 = SIDEREAL_RAD_PER_SEC / cos_elev;
        let trim1 = (wrap_pi(t1 - cur_ax1) * TRACK_TRIM_GAIN).clamp(-max_trim1, max_trim1);
        let trim2 = (wrap_pi(t2 - cur_ax2) * TRACK_TRIM_GAIN)
            .clamp(-SIDEREAL_RAD_PER_SEC, SIDEREAL_RAD_PER_SEC);
        let rate1 = (v1 + trim1).clamp(-MAX_TRACK_RATE_RAD_PER_SEC, MAX_TRACK_RATE_RAD_PER_SEC);
        let rate2 = (v2 + trim2).clamp(-MAX_TRACK_RATE_RAD_PER_SEC, MAX_TRACK_RATE_RAD_PER_SEC);
        let eff = |r: f64| {
            if !r.is_finite() || r.abs() < MIN_RATE_RAD_PER_SEC {
                0.0
            } else {
                r
            }
        };
        let (r1, r2) = (eff(rate1), eff(rate2));
        let same_band = |cur: f64, prev: f64| {
            if cur == 0.0 || prev == 0.0 {
                cur == prev
            } else {
                cur.signum() == prev.signum() && (cur - prev).abs() < TRACK_RATE_DEADBAND_RAD_S
            }
        };
        if !self
            .cmd_rates
            .is_some_and(|(p1, p2)| same_band(r1, p1) && same_band(r2, p2))
        {
            let reset_baseline = self
                .cmd_rates
                .is_none_or(|(p1, p2)| p1 * r1 < 0.0 || p2 * r2 < 0.0);
            self.raw.set_rates_rad_per_sec(r1, r2)?;
            self.cmd_rates = Some((r1, r2));
            if reset_baseline {
                self.last_axes_sample = None;
            }
        }
        Ok(None)
    }

    fn poll_at(
        &mut self,
        raw_slewing: bool,
        ax1: f64,
        ax2: f64,
        clean_read: bool,
        now_inst: Instant,
        now: DateTime<Utc>,
    ) -> IoResult<MountRawStatus> {
        let mut is_slewing = true;
        let mut in_start_grace = false;
        let mut safety_notice = None;

        // Low-speed rate-mode and AUX manual slews report false from raw.is_slewing() and must bypass host tracking.
        if !self.manual_moving {
            is_slewing = raw_slewing;

            if let Some(started_at) = self.our_slew_started_at {
                self.last_axes_sample = None;
                if raw_slewing {
                    self.our_slew_seen = true;
                    self.in_continuation_leg = false;
                } else {
                    in_start_grace = !self.our_slew_seen
                        && now_inst.saturating_duration_since(started_at) < SLEW_START_GRACE;
                    if in_start_grace && self.in_continuation_leg {
                        // Keep reporting slewing during a continuation leg's start grace so the controller
                        // (which already observed `slew_seen == true` on leg 1) never exits Slewing early.
                        is_slewing = true;
                    } else if !in_start_grace {
                        self.in_continuation_leg = false;
                        if let Some(pending) = self.pending_goto {
                            let cur_err = (pending.final_t1 - ax1)
                                .abs()
                                .max((pending.final_t2 - ax2).abs());
                            let stalled = pending.remaining_legs == 0
                                || (pending.prev_max_err - cur_err) < MIN_GOTO_LEG_PROGRESS_RAD;
                            if stalled {
                                warn!(
                                    "Multi-leg GoTo stalled ({:.1}° remaining); aborting remaining legs",
                                    cur_err.to_degrees()
                                );
                                self.abort()?;
                                safety_notice =
                                    Some(SafetyEvent::Slew(MountNotice::CenteringFailed));
                            } else {
                                self.command_goto_leg(
                                    ax1,
                                    ax2,
                                    pending.final_t1,
                                    pending.final_t2,
                                    pending.remaining_legs - 1,
                                    true,
                                )?;
                                is_slewing = true;
                            }
                        } else {
                            self.our_slew_started_at = None;
                            self.our_slew_seen = false;
                        }
                    }
                }
            }

            if self.our_slew_started_at.is_none()
                && safety_notice.is_none()
                && ax1.is_finite()
                && ax2.is_finite()
            {
                let (r1, r2) = self.cmd_rates.unwrap_or((0.0, 0.0));
                let (unexpected_delta, settled_delta) = if !clean_read {
                    self.last_axes_sample = None;
                    (false, false)
                } else if let Some((p1, p2, prev_at)) = self.last_axes_sample {
                    let dt = now_inst.saturating_duration_since(prev_at).as_secs_f64();
                    if dt < EXT_SLEW_MIN_DT_SECS {
                        (false, false)
                    } else {
                        self.last_axes_sample = Some((ax1, ax2, now_inst));
                        let (d1, d2) = (ax1 - p1, ax2 - p2);
                        let unexpected = self.is_calibrated()
                            && (axis_exceeded_expected(d1, dt, r1)
                                || axis_exceeded_expected(d2, dt, r2));
                        let stop_tol = EXT_SLEW_STOP_BASE_RAD + EXT_SLEW_STOP_RATE_RAD_S * dt;
                        (unexpected, d1.abs() <= stop_tol && d2.abs() <= stop_tol)
                    }
                } else {
                    self.last_axes_sample = Some((ax1, ax2, now_inst));
                    (false, false)
                };

                if raw_slewing
                    || unexpected_delta
                    || (self.ext_slew_was_tracking.is_some() && !settled_delta)
                {
                    // External/hand-controller slew (or Freedom Find push): yield tracking until settled.
                    if self.ext_slew_was_tracking.is_none() {
                        self.ext_slew_was_tracking = Some(self.tracking);
                        self.raw.invalidate_rate_cache();
                    }
                    self.tracking = false;
                    self.track_target_jnow = None;
                    self.track_anchor_at = None;
                    self.cmd_rates = None;
                    is_slewing = true;
                } else {
                    if self.ext_slew_was_tracking.take() == Some(true) && self.is_calibrated() {
                        self.track_target_jnow =
                            self.model.axes_to_jnow(ax1, ax2, now, &self.timescale);
                        self.track_anchor_at = self.track_target_jnow.map(|_| now);
                        self.tracking = self.track_target_jnow.is_some();
                    }
                    if self.tracking && self.is_calibrated() {
                        safety_notice = self
                            .refresh_tracking(ax1, ax2, now)?
                            .map(SafetyEvent::Tracking);
                    }
                }
            }
        }

        let (ra_jnow_deg, dec_jnow_deg) = self
            .model
            .axes_to_jnow(ax1, ax2, now, &self.timescale)
            .unwrap_or((0.0, 0.0));

        Ok(MountRawStatus {
            is_slewing,
            is_tracking: self.tracking && !is_slewing && !in_start_grace,
            is_parked: false,
            at_zero: false,
            gps_locked: self.model.has_site(),
            ra_jnow_deg,
            dec_jnow_deg,
            safety_notice,
        })
    }
}

impl<M: RawAxisMount> MountDriver for KinematicMount<M> {
    fn model_name(&self) -> &str {
        self.raw.model_name()
    }

    fn is_alt_az(&self) -> bool {
        self.model
            .detected_alt_az()
            .unwrap_or_else(|| self.raw.is_alt_az())
    }

    fn is_calibrated(&self) -> bool {
        !self.restored_unverified && self.model.is_calibrated()
    }

    fn is_goto_ready(&self) -> bool {
        !self.restored_unverified && (self.model.is_calibrated() || self.model.sample_count() > 0)
    }

    fn requires_host_tracking(&self) -> bool {
        true
    }

    fn set_gem_meridian_flip(&mut self, enabled: bool) {
        self.model.set_gem_meridian_flip(enabled);
    }

    fn reset_calibration(&mut self) {
        self.restored_unverified = false;
        self.model.reset();
        self.clear_motion_state();
    }

    fn take_saved_sky_model(&mut self) -> Option<GimbalSkyModel> {
        // Check `self.model.is_calibrated()` directly so a second Wi-Fi drop before the first
        // verification solve still preserves the restored sky model.
        self.model.is_calibrated().then(|| take(&mut self.model))
    }

    fn restore_sky_model(&mut self, saved: GimbalSkyModel) {
        self.model.restore_from(saved);
        self.restored_unverified = self.model.is_calibrated();
    }

    fn poll(&mut self) -> IoResult<MountRawStatus> {
        // Query slew status BEFORE reading encoders so `raw_slewing == false` guarantees
        // both axes came to rest prior to sampling `last_axes_sample`.
        let raw_slewing = if self.manual_moving {
            false
        } else {
            self.raw.is_slewing()?
        };
        let read_started = Instant::now();
        let (ax1, ax2) = self.raw.read_axes_rad()?;
        let clean_read = read_started.elapsed() < MAX_CLEAN_AXIS_READ;
        self.poll_at(raw_slewing, ax1, ax2, clean_read, read_started, Utc::now())
    }

    fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, centering: bool) -> IoResult<bool> {
        if !self.is_calibrated() {
            return Ok(false);
        }
        let (cur_ax1, cur_ax2) = self.raw.read_axes_rad()?;
        let now = Utc::now();
        let Some((t1, t2)) = self.model.jnow_to_axes_with_lead(
            ra_deg,
            dec_deg,
            cur_ax1,
            cur_ax2,
            now,
            &self.timescale,
            centering,
            |d1, d2| self.estimate_lead_ms(d1, d2),
        ) else {
            warn!(
                "KinematicMount rejected GoTo ({:.3}, {:.3}): invalid coordinate or uncalibrated",
                ra_deg, dec_deg
            );
            return Ok(false);
        };

        self.command_goto_leg(cur_ax1, cur_ax2, t1, t2, MAX_GOTO_CONTINUATION_LEGS, false)?;
        self.manual_moving = false;
        self.track_target_jnow = Some((ra_deg, dec_deg));
        self.track_anchor_at = Some(now);
        self.tracking = true;
        Ok(true)
    }

    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>> {
        let (ax1, ax2) = self.raw.read_axes_rad()?;
        let now = Utc::now();

        if self.restored_unverified {
            self.restored_unverified = false;
            let verify_err = self.model_sky_error_deg(ax1, ax2, ra_deg, dec_deg, now);
            if verify_err <= RECONNECT_VERIFY_MAX_ERR_DEG
                && self
                    .model
                    .sync_local(ax1, ax2, ra_deg, dec_deg, now, &self.timescale)
            {
                info!(
                    "Restored Class B sky model verified on reconnect (residual {:.2}°)",
                    verify_err
                );
                self.finish_local_sync(ra_deg, dec_deg, now);
                return Ok(Ok(()));
            }
            info!(
                "Restored Class B sky model invalid after reconnect (offset {:.1}°); resetting calibration",
                verify_err
            );
            self.reset_and_seed_observation(ax1, ax2, ra_deg, dec_deg, now)?;
            return Ok(Ok(()));
        }

        let was_cal = self.model.is_calibrated();
        let was_samples = self.model.sample_count();

        if was_cal {
            let accepted = self
                .model
                .sync_local(ax1, ax2, ra_deg, dec_deg, now, &self.timescale);
            let err = self.model_sky_error_deg(ax1, ax2, ra_deg, dec_deg, now);
            if !accepted || err >= MAX_LOCAL_SYNC_ERROR_DEG {
                info!(
                    "Class B sky model diverged (offset {:.1}°); resetting calibration",
                    err
                );
                self.reset_and_seed_observation(ax1, ax2, ra_deg, dec_deg, now)?;
                return Ok(Ok(()));
            }
            // Update track target only while actively tracking so paused syncs don't leave a stale target.
            self.finish_local_sync(ra_deg, dec_deg, now);
            return Ok(Ok(()));
        }

        let is_cal = self
            .model
            .add_observation(ax1, ax2, ra_deg, dec_deg, now, &self.timescale);
        self.last_axes_sample = None;
        if !is_cal {
            if was_samples == 0 && self.model.sample_count() > 0 {
                info!("Class B initial plate solve recorded — GoTo ready");
            } else {
                debug!(
                    "Class B sky model collecting samples ({} stored)",
                    self.model.sample_count()
                );
            }
            return Ok(Ok(()));
        }

        let mode_label = match self.model.detected_alt_az() {
            Some(true) => "Alt-Az",
            Some(false) => "EQ",
            None => "Unconstrained",
        };
        info!(
            "Class B SO(3) sky model calibrated (mode={}, rms={:.3}°) — GoTo & tracking ready",
            mode_label,
            self.model.fit_rms_deg().unwrap_or(0.0)
        );
        Ok(Ok(()))
    }

    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
        if !self.is_calibrated() {
            return Ok(StartTrackingOutcome::Refused);
        }
        if self.manual_moving {
            self.raw.manual_slew(0, 0, 0)?;
            self.manual_moving = false;
        }
        self.raw.wait_until_stopped()?;
        let (ax1, ax2) = self.raw.read_axes_rad()?;
        let now = Utc::now();
        self.reset_slew_and_rate_state();
        self.raw.invalidate_rate_cache();
        if !self.tracking || self.track_target_jnow.is_none() {
            self.track_target_jnow = self.model.axes_to_jnow(ax1, ax2, now, &self.timescale);
            self.track_anchor_at = Some(now);
        }
        self.tracking = self.track_target_jnow.is_some();
        if !self.tracking {
            return Ok(StartTrackingOutcome::Refused);
        }
        if let Some(notice) = self.refresh_tracking(ax1, ax2, now)? {
            return Ok(StartTrackingOutcome::SafetyHalt(notice));
        }
        Ok(StartTrackingOutcome::Started)
    }

    fn stop_tracking(&mut self) -> IoResult<bool> {
        self.clear_motion_state();
        self.raw.stop_axes()?;
        Ok(true)
    }

    fn set_tracking_rate(&mut self, rate: TrackingRate) -> IoResult<()> {
        if self.tracking_rate == rate {
            return Ok(());
        }
        let now = Utc::now();
        if let Some(cur) = self.effective_track_target_jnow(now) {
            self.track_target_jnow = Some(cur);
            self.track_anchor_at = Some(now);
        }
        self.tracking_rate = rate;
        self.cmd_rates = None;
        Ok(())
    }

    fn jog_axes_rad(&mut self, d_ax1: f64, d_ax2: f64) -> IoResult<bool> {
        let (cur_ax1, cur_ax2) = self.raw.read_axes_rad()?;
        self.raw.goto_axes_rad(cur_ax1 + d_ax1, cur_ax2 + d_ax2)?;
        self.clear_motion_state();
        self.our_slew_started_at = Some(Instant::now());
        Ok(true)
    }

    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
        let active = (axis1_dir != 0 || axis2_dir != 0) && speed > 0;
        self.clear_motion_state();
        self.raw.manual_slew(axis1_dir, axis2_dir, speed)?;
        self.manual_moving = active;
        Ok(())
    }

    fn abort(&mut self) -> IoResult<()> {
        self.clear_motion_state();
        self.raw.abort()
    }

    fn unpark(&mut self) -> IoResult<bool> {
        Ok(true)
    }

    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, _utc_ms: i64) -> IoResult<()> {
        self.model.set_site(lat_deg, lon_deg);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::sky_model::{earth_vec_to_jnow, sph_to_unit_vec};
    use chrono::TimeDelta;
    use std::thread::sleep;

    struct LegSimMount {
        ax1: f64,
        ax2: f64,
        start_delay_polls: usize,
        slewing_polls: usize,
        stalled: bool,
        legs: Vec<(f64, f64)>,
        last_rates: Option<(f64, f64)>,
    }

    impl RawAxisMount for LegSimMount {
        fn model_name(&self) -> &str {
            "LegSim"
        }
        fn is_alt_az(&self) -> bool {
            false
        }
        fn read_axes_rad(&mut self) -> IoResult<(f64, f64)> {
            Ok((self.ax1, self.ax2))
        }
        fn is_slewing(&mut self) -> IoResult<bool> {
            if self.start_delay_polls > 0 {
                self.start_delay_polls -= 1;
                Ok(false)
            } else if self.slewing_polls > 0 {
                self.slewing_polls -= 1;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn goto_axes_rad(&mut self, ax1_rad: f64, ax2_rad: f64) -> IoResult<()> {
            // Mirror Celestron MC_GOTO_FAST: verify every leg stays strictly < π so hardware
            // can never wrap the wrong way around the circle!
            assert!(
                (ax1_rad - self.ax1).abs() < PI && (ax2_rad - self.ax2).abs() < PI,
                "Single GoTo leg exceeded π: d1={:.1}°, d2={:.1}°",
                (ax1_rad - self.ax1).to_degrees(),
                (ax2_rad - self.ax2).to_degrees()
            );
            self.legs.push((ax1_rad, ax2_rad));
            if !self.stalled {
                self.ax1 = ax1_rad;
                self.ax2 = ax2_rad;
            }
            self.slewing_polls = 1;
            Ok(())
        }
        fn max_goto_step_rad(&self) -> Option<f64> {
            Some(0.75 * PI)
        }
        fn set_rates_rad_per_sec(&mut self, r1: f64, r2: f64) -> IoResult<()> {
            self.last_rates = Some((r1, r2));
            Ok(())
        }
        fn manual_slew(&mut self, _a1: i8, _a2: i8, _speed: u8) -> IoResult<()> {
            Ok(())
        }
        fn abort(&mut self) -> IoResult<()> {
            self.start_delay_polls = 0;
            self.slewing_polls = 0;
            Ok(())
        }
    }

    #[test]
    fn test_multileg_goto_splits_over_pole_gem_meridian_flip() {
        let ts = Arc::new(Timescale::default());
        let lat = 37.75_f64;
        let lon = -122.5_f64;
        let now = Utc::now();
        let (lst_deg, _) = earth_vec_to_jnow(sph_to_unit_vec(lon.to_radians(), 0.0), now, &ts);

        let east_ax1 = (lon + 40.0).to_radians();
        let east_ax2 = -20.0_f64.to_radians();
        let raw = LegSimMount {
            ax1: east_ax1,
            ax2: east_ax2,
            start_delay_polls: 0,
            slewing_polls: 0,
            stalled: false,
            legs: Vec::new(),
            last_rates: None,
        };
        let mut km = KinematicMount::new(raw, ts.clone(), true);
        km.sync_site_time(lat, lon, 0).unwrap();

        // Calibrate as ideal Northern Hemisphere GEM on East pier side (Dec = -20°).
        calibrate_sim(&mut km, east_ax1, east_ax2, now, |m, a1, a2| {
            m.ax1 = a1;
            m.ax2 = a2;
        });
        assert!(km.is_calibrated());
        km.raw.ax1 = east_ax1;
        km.raw.ax2 = east_ax2;

        // 1) GoTo West sky Dec = -20° requires a +220° over-the-North-Pole Dec flip (-20° -> +90° -> +200°).
        let west_ra = (lst_deg - 40.0).rem_euclid(360.0);
        assert!(km.goto_jnow(west_ra, -20.0, false).unwrap());
        assert_eq!(km.raw.legs.len(), 1);
        assert!(km.pending_goto.is_some());

        // Poll 1: leg 1 slewing.
        assert!(km.poll().unwrap().is_slewing);
        // Poll 2: leg 1 done -> commands leg 2 and reports is_slewing=true.
        assert!(km.poll().unwrap().is_slewing);
        assert_eq!(km.raw.legs.len(), 2);
        assert!(km.pending_goto.is_none());
        // Simulate MC start delay on leg 2: raw.is_slewing() returns false for 1 poll while in_start_grace!
        km.raw.start_delay_polls = 1;
        // Poll 3: leg 2 still in start_delay (raw.is_slewing() == false), MUST still report is_slewing=true!
        assert!(km.poll().unwrap().is_slewing);
        // Poll 4: leg 2 actively slewing; Poll 5: leg 2 done -> lands at +200° and starts tracking!
        assert!(km.poll().unwrap().is_slewing);
        let st = km.poll().unwrap();
        assert!(!st.is_slewing);
        assert!(st.is_tracking);
        assert!(
            (km.raw.ax2.to_degrees() - 200.0).abs() < 0.5,
            "Multi-leg GEM flip did not land at +200°: {:.1}°",
            km.raw.ax2.to_degrees()
        );

        // 2) Motor stall on leg 1 must abort cleanly with a safety notice instead of looping forever.
        km.raw.ax1 = east_ax1;
        km.raw.ax2 = east_ax2;
        km.raw.stalled = true;
        km.raw.legs.clear();
        assert!(km.goto_jnow(west_ra, -20.0, false).unwrap());
        assert!(km.poll().unwrap().is_slewing);
        let stalled_st = km.poll().unwrap();
        assert!(!stalled_st.is_slewing);
        assert!(!stalled_st.is_tracking);
        assert!(stalled_st.safety_notice.is_some());
        assert!(km.pending_goto.is_none());
        assert_eq!(km.raw.legs.len(), 1);
    }

    #[test]
    fn test_sky_space_trim_clamp_and_diverged_sync_reset() {
        let ts = Arc::new(Timescale::default());
        let raw = LegSimMount {
            ax1: 0.2,
            ax2: 0.0,
            start_delay_polls: 0,
            slewing_polls: 0,
            stalled: false,
            legs: Vec::new(),
            last_rates: None,
        };
        let mut km = KinematicMount::new(raw, ts.clone(), false);
        calibrate_sim(&mut km, 0.2, 0.0, Utc::now(), |m, a1, a2| {
            m.ax1 = a1;
            m.ax2 = a2;
        });

        // At equator (cos_elev = 1.0), a 1.0° lag must clamp trim to 1x sidereal (total <= 2x sidereal),
        // never smearing centering exposures.
        let (target_ra, target_dec) = earth_vec_to_jnow(sph_to_unit_vec(0.2, 0.0), Utc::now(), &ts);
        km.raw.ax1 = 0.2 - 1.0_f64.to_radians();
        km.raw.ax2 = 0.0;
        km.tracking = true;
        km.track_target_jnow = Some((target_ra, target_dec));
        km.refresh_tracking(km.raw.ax1, km.raw.ax2, Utc::now())
            .unwrap();
        let (r1_eq, r2_eq) = km.raw.last_rates.unwrap();
        assert!(r1_eq.abs() <= 2.1 * SIDEREAL_RAD_PER_SEC);
        assert!(r2_eq.abs() <= 1.1 * SIDEREAL_RAD_PER_SEC);

        // Near pole (89.5°, cos_elev < 0.01), Axis-1 shaft trim opens up to 100x sidereal ceiling!
        let (pole_ra, pole_dec) =
            earth_vec_to_jnow(sph_to_unit_vec(1.5, 89.5_f64.to_radians()), Utc::now(), &ts);
        km.raw.ax1 = 0.5;
        km.raw.ax2 = 89.5_f64.to_radians();
        km.track_target_jnow = Some((pole_ra, pole_dec));
        km.refresh_tracking(km.raw.ax1, km.raw.ax2, Utc::now())
            .unwrap();
        let (r1_pole, _) = km.raw.last_rates.unwrap();
        assert!(
            r1_pole > 50.0 * SIDEREAL_RAD_PER_SEC && r1_pole <= MAX_TRACK_RATE_RAD_PER_SEC + 1e-12,
            "Expected high-speed pole keyhole catch-up within 100x cap, got {r1_pole}"
        );

        // Divergent sync (e.g. mount moved by hand) halts stale tracking, resets calibration,
        // seeds the verified solve as Sample #1 (goto_ready=true, calibrated=false), and returns Ok.
        let (far_ra, far_dec) =
            earth_vec_to_jnow(sph_to_unit_vec(2.5, 10.0_f64.to_radians()), Utc::now(), &ts);
        km.raw.ax1 = 0.2;
        km.raw.ax2 = 0.2;
        km.tracking = true;
        km.track_target_jnow = Some((target_ra, target_dec));
        assert!(km.sync_jnow(far_ra, far_dec).unwrap().is_ok());
        assert!(!km.is_calibrated());
        assert!(km.is_goto_ready());
        assert!(!km.tracking);
        assert!(km.track_target_jnow.is_none());
        assert_eq!(km.model.sample_count(), 1);
    }

    struct CoastingSimMount {
        ax1: f64,
        ax2: f64,
        coast_delta_rad: f64,
        slew_polls_left: usize,
        tail_decel_rad: f64,
        wait_calls: usize,
        last_rates: Option<(f64, f64)>,
        rate_calls: usize,
        cache_invalidations: usize,
        abort_calls: usize,
        stop_axes_calls: usize,
    }

    impl CoastingSimMount {
        fn new(ax1: f64, ax2: f64) -> Self {
            Self {
                ax1,
                ax2,
                coast_delta_rad: 0.0,
                slew_polls_left: 0,
                tail_decel_rad: 0.0,
                wait_calls: 0,
                last_rates: None,
                rate_calls: 0,
                cache_invalidations: 0,
                abort_calls: 0,
                stop_axes_calls: 0,
            }
        }
    }

    fn calibrate_sim<M: RawAxisMount>(
        km: &mut KinematicMount<M>,
        ax1: f64,
        ax2: f64,
        t_utc: DateTime<Utc>,
        set_axes: impl Fn(&mut M, f64, f64),
    ) {
        let step = 5.0_f64.to_radians();
        let ts = km.timescale.clone();
        for (a1, a2) in [(ax1, ax2), (ax1, ax2 + step), (ax1 + step, ax2 + step)] {
            set_axes(&mut km.raw, a1, a2);
            let (ra, dec) = earth_vec_to_jnow(sph_to_unit_vec(a1, a2), t_utc, &ts);
            assert!(km.sync_jnow(ra, dec).unwrap().is_ok());
        }
    }

    fn calibrate_coasting_sim(
        ts: &Arc<Timescale>,
        t_utc: DateTime<Utc>,
    ) -> KinematicMount<CoastingSimMount> {
        let mut km = KinematicMount::new(CoastingSimMount::new(0.2, 0.0), ts.clone(), false);
        calibrate_sim(&mut km, 0.2, 0.0, t_utc, |m, a1, a2| {
            m.ax1 = a1;
            m.ax2 = a2;
        });
        km
    }

    impl RawAxisMount for CoastingSimMount {
        fn model_name(&self) -> &str {
            "CoastSim"
        }
        fn is_alt_az(&self) -> bool {
            false
        }
        fn read_axes_rad(&mut self) -> IoResult<(f64, f64)> {
            Ok((self.ax1, self.ax2))
        }
        fn is_slewing(&mut self) -> IoResult<bool> {
            if self.slew_polls_left > 0 {
                self.slew_polls_left -= 1;
                if self.slew_polls_left == 0 {
                    self.ax1 += self.tail_decel_rad;
                    self.tail_decel_rad = 0.0;
                    return Ok(false);
                }
                return Ok(true);
            }
            Ok(self.coast_delta_rad != 0.0)
        }
        fn goto_axes_rad(&mut self, ax1_rad: f64, ax2_rad: f64) -> IoResult<()> {
            self.ax1 = ax1_rad - self.tail_decel_rad;
            self.ax2 = ax2_rad;
            Ok(())
        }
        fn set_rates_rad_per_sec(&mut self, rate1: f64, rate2: f64) -> IoResult<()> {
            self.last_rates = Some((rate1, rate2));
            self.rate_calls += 1;
            Ok(())
        }
        fn invalidate_rate_cache(&mut self) {
            self.cache_invalidations += 1;
        }
        fn manual_slew(&mut self, _a1: i8, _a2: i8, _speed: u8) -> IoResult<()> {
            Ok(())
        }
        fn abort(&mut self) -> IoResult<()> {
            self.abort_calls += 1;
            Ok(())
        }
        fn stop_axes(&mut self) -> IoResult<()> {
            self.stop_axes_calls += 1;
            Ok(())
        }
        fn wait_until_stopped(&mut self) -> IoResult<()> {
            self.wait_calls += 1;
            self.ax1 += self.coast_delta_rad;
            self.coast_delta_rad = 0.0;
            Ok(())
        }
    }

    #[test]
    fn test_start_tracking_waits_for_stop_settle_after_abort() {
        let ts = Arc::new(Timescale::default());
        let mut km = calibrate_coasting_sim(&ts, Utc::now());

        // Simulate coasting by 0.5° after abort; start_tracking must wait for settle before sampling.
        km.abort().unwrap();
        km.raw.coast_delta_rad = 0.5_f64.to_radians();
        assert_eq!(km.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert_eq!(km.raw.wait_calls, 1);
        let (settled_ra, settled_dec) = km
            .model
            .axes_to_jnow(km.raw.ax1, km.raw.ax2, Utc::now(), &ts)
            .unwrap();
        let (locked_ra, locked_dec) = km.track_target_jnow.unwrap();
        assert!(angular_separation_deg(settled_ra, settled_dec, locked_ra, locked_dec) < 0.01);
    }

    #[test]
    fn test_external_hc_slew_and_tracking_deadband() {
        let ts = Arc::new(Timescale::default());
        let mut km = calibrate_coasting_sim(&ts, Utc::now());

        // 1) Deadband: steady EQ tracking (Dec rate == 0.0) skips redundant set_rates, while
        //    lag > 1" (trim > 0.15"/s) updates hardware rates cleanly.
        assert_eq!(km.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert!(km.last_axes_sample.is_none());
        let mut t_inst = Instant::now();
        let mut t_utc = Utc::now();
        let mut poll_step = |km: &mut KinematicMount<CoastingSimMount>,
                             ax1: f64,
                             ax2: f64,
                             clean_read: bool,
                             dt_ms: u64| {
            t_inst += Duration::from_millis(dt_ms);
            t_utc += TimeDelta::milliseconds(dt_ms as i64);
            let raw_slewing = km.raw.is_slewing().unwrap();
            (
                km.poll_at(raw_slewing, ax1, ax2, clean_read, t_inst, t_utc)
                    .unwrap(),
                t_utc,
            )
        };

        let calls_after_start = km.raw.rate_calls;
        let (r1_cmd, r2_cmd) = km.cmd_rates.unwrap();
        let (ax1_0, ax2_0) = (km.raw.ax1, km.raw.ax2);
        let (st_steady, _) = poll_step(
            &mut km,
            ax1_0 + r1_cmd * 0.5,
            ax2_0 + r2_cmd * 0.5,
            true,
            500,
        );
        assert!(!st_steady.is_slewing && st_steady.is_tracking);
        assert_eq!(km.raw.rate_calls, calls_after_start);

        let (st_lag, _) = poll_step(&mut km, ax1_0 + r1_cmd * 0.5, ax2_0, true, 500);
        assert!(!st_lag.is_slewing && st_lag.is_tracking);
        assert_eq!(km.raw.rate_calls, calls_after_start + 1);

        // 2) Cross-axis retry skew (`!clean_read`) resets baseline without false-triggering HC slew.
        let (st_skew, _) = poll_step(&mut km, ax1_0 + 0.5_f64.to_radians(), ax2_0, false, 500);
        assert!(!st_skew.is_slewing && st_skew.is_tracking && km.last_axes_sample.is_none());
        let (_, _) = poll_step(&mut km, ax1_0 + r1_cmd * 1.5, ax2_0, true, 500);

        // 3) External HC slew (+1° in 500 ms) yields without calling set_rates, invalidates cache
        //    once on entry, ignores sub-50ms rapid polls & retry skew, stays slewing while
        //    decelerating, and resumes tracking at the settled position.
        let calls_before_hc = km.raw.rate_calls;
        let inv_before = km.raw.cache_invalidations;
        let moved_ax1 = ax1_0 + 1.0_f64.to_radians();
        let (st_hc, _) = poll_step(&mut km, moved_ax1, ax2_0, true, 500);
        assert!(st_hc.is_slewing && !st_hc.is_tracking && km.is_calibrated());
        assert_eq!(km.raw.rate_calls, calls_before_hc);
        assert_eq!(km.raw.cache_invalidations, inv_before + 1);

        // Rapid 5 ms poll with 0 delta and retry-skewed poll must NOT prematurely settle HC slew.
        let (st_rapid, _) = poll_step(&mut km, moved_ax1, ax2_0, true, 5);
        assert!(st_rapid.is_slewing && !st_rapid.is_tracking);
        let (st_hc_skew, _) = poll_step(&mut km, moved_ax1, ax2_0, false, 200);
        assert!(st_hc_skew.is_slewing && !st_hc_skew.is_tracking);

        // Intermediate deceleration step (+0.05° over 200 ms) seeds sample & keeps is_slewing=true.
        let decel_ax1 = moved_ax1 + 0.05_f64.to_radians();
        let (st_decel, _) = poll_step(&mut km, decel_ax1, ax2_0, true, 200);
        assert!(st_decel.is_slewing && !st_decel.is_tracking);
        assert_eq!(km.raw.cache_invalidations, inv_before + 1);

        // Settled (0 rad delta over 200 ms) -> resumes sidereal tracking anchored at decel_ax1.
        let (st_settled, t_settled) = poll_step(&mut km, decel_ax1, ax2_0, true, 200);
        assert!(!st_settled.is_slewing && st_settled.is_tracking);
        assert_eq!(km.raw.rate_calls, calls_before_hc + 1);
        assert!(km.last_axes_sample.is_none());
        let (exp_ra, exp_dec) = km
            .model
            .axes_to_jnow(decel_ax1, ax2_0, t_settled, &ts)
            .unwrap();
        let (locked_ra, locked_dec) = km.track_target_jnow.unwrap();
        assert!(angular_separation_deg(exp_ra, exp_dec, locked_ra, locked_dec) < 0.01);

        // 4) Keyhole sign reversal resets baseline so `:K` deceleration coast doesn't false-trigger.
        let pole_ax2 = 89.5_f64.to_radians();
        let (pos_ra, pos_dec) = earth_vec_to_jnow(sph_to_unit_vec(1.5, pole_ax2), t_settled, &ts);
        km.track_target_jnow = Some((pos_ra, pos_dec));
        let _ = poll_step(&mut km, 0.5, pole_ax2, true, 500);
        let _ = poll_step(&mut km, 0.5, pole_ax2, true, 500);
        assert!(km.cmd_rates.unwrap().0 > 50.0 * SIDEREAL_RAD_PER_SEC);
        assert!(km.last_axes_sample.is_some());
        let (neg_ra, neg_dec) = earth_vec_to_jnow(sph_to_unit_vec(-0.5, pole_ax2), t_settled, &ts);
        km.track_target_jnow = Some((neg_ra, neg_dec));
        let (st_rev, _) = poll_step(&mut km, 0.5, pole_ax2, true, 500);
        assert!(
            !st_rev.is_slewing && km.cmd_rates.unwrap().0 < 0.0 && km.last_axes_sample.is_none()
        );
        let (st_coast, _) = poll_step(&mut km, 0.5 + 30.0 * ARCSEC_TO_RAD, pole_ax2, true, 200);
        assert!(!st_coast.is_slewing && st_coast.is_tracking);

        // 5) Idle raw_slewing HC slew (:G3 / HC GoTo) does NOT auto-start tracking on settle,
        //    and stop_tracking() routes through live stop_axes() rather than emergency abort().
        let aborts_before_stop = km.raw.abort_calls;
        assert!(km.stop_tracking().unwrap());
        assert_eq!(km.raw.stop_axes_calls, 1);
        assert_eq!(km.raw.abort_calls, aborts_before_stop);
        km.raw.coast_delta_rad = 0.2_f64.to_radians();
        let idle_ax1 = decel_ax1 + 0.2_f64.to_radians();
        let (st_idle_hc, _) = poll_step(&mut km, idle_ax1, ax2_0, true, 100);
        assert!(st_idle_hc.is_slewing && !st_idle_hc.is_tracking);
        km.raw.coast_delta_rad = 0.0;
        let (st_idle_done, _) = poll_step(&mut km, idle_ax1, ax2_0, true, 200);
        assert!(!st_idle_done.is_slewing && !st_idle_done.is_tracking);

        // 6) Real `poll()` ordering: GoTo finishing its final +100" tail deceleration right inside
        //    `is_slewing()` before `read_axes_rad()` must never false-trigger an external HC slew!
        km.raw.tail_decel_rad = 100.0 * ARCSEC_TO_RAD;
        km.raw.slew_polls_left = 2;
        let (goto_ra, goto_dec) = earth_vec_to_jnow(sph_to_unit_vec(0.6, 0.1), Utc::now(), &ts);
        assert!(km.goto_jnow(goto_ra, goto_dec, false).unwrap());
        assert!(km.poll().unwrap().is_slewing);
        let st_stop = km.poll().unwrap();
        assert!(!st_stop.is_slewing && st_stop.is_tracking && km.last_axes_sample.is_none());
        let st_seed = km.poll().unwrap();
        assert!(!st_seed.is_slewing && st_seed.is_tracking && km.last_axes_sample.is_some());
        sleep(Duration::from_millis(55));
        let st_after = km.poll().unwrap();
        assert!(!st_after.is_slewing && st_after.is_tracking);
    }

    #[test]
    fn test_lunar_tracking_rate_slows_eq_ra_velocity() {
        let ts = Arc::new(Timescale::default());
        let raw = LegSimMount {
            ax1: 0.2,
            ax2: 0.1,
            start_delay_polls: 0,
            slewing_polls: 0,
            stalled: false,
            legs: Vec::new(),
            last_rates: None,
        };
        let mut km = KinematicMount::new(raw, ts.clone(), true);
        let t0 = Utc::now();
        for (ax1, ax2) in [(0.0, 0.0), (0.3, 0.0), (0.3, 0.3)] {
            let (ra, dec) = earth_vec_to_jnow(sph_to_unit_vec(ax1, ax2), t0, &ts);
            km.model.add_observation(ax1, ax2, ra, dec, t0, &ts);
        }
        assert!(km.is_calibrated());
        let (ra0, dec0) = earth_vec_to_jnow(sph_to_unit_vec(0.2, 0.1), t0, &ts);
        km.tracking = true;
        km.track_target_jnow = Some((ra0, dec0));
        km.track_anchor_at = Some(t0);
        km.refresh_tracking(0.2, 0.1, t0).unwrap();
        let sidereal_r1 = km.cmd_rates.unwrap().0.abs();

        km.set_tracking_rate(TrackingRate::Lunar).unwrap();
        km.refresh_tracking(0.2, 0.1, t0).unwrap();
        let lunar_r1 = km.cmd_rates.unwrap().0.abs();

        let expected_delta = LUNAR_RA_DRIFT_DEG_PER_SEC.to_radians();
        assert!((sidereal_r1 - lunar_r1 - expected_delta).abs() < 5e-7);
    }
}
