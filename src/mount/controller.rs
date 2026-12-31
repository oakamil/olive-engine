// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Blocking single-thread `MountController` event loop, polling, and connection lifecycle.

mod calibration;
mod commands;
mod solve;
#[cfg(test)]
mod tests;

use std::io::{Error, ErrorKind, Result as IoResult};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use chrono::Utc;
use log::{debug, info, warn};
use nalgebra::Matrix3;
use starfield::time::Timescale;

use crate::engine::calculate_alt_az;

use super::alpaca::AlpacaMount;
use super::celestron_aux::CelestronAuxMount;
#[cfg(test)]
use super::handle::MountHandle;
use super::handle::{ManualSlewGoal, MountCmd, MountShared, ZeroAction};
use super::ioptron::IoptronMount;
use super::kinematic::{KinematicMount, RawAxisMount};
use super::lx200::{Lx200Mount, PROBE_TIMEOUT as LX200_PROBE_TIMEOUT};
use super::net::{MountCancel, SerialConnector, TcpConnector, UdpConnector};
use super::sky_model::GimbalSkyModel;
use super::skywatcher::SkyWatcherMount;
use super::{
    ByteTransport, MountConfig, MountDriver, MountEndpoint, MountNotice, MountProtocol,
    MountRawStatus, MountUiState, SafetyEvent, TrackingRate, j2000_to_jnow,
};
use calibration::{CalPostAction, CalStep};
use solve::{MAX_CENTERING_PASSES, TARGET_LOCK_MIN_RECENTER_INTERVAL};

const DEFAULT_POLL_INTERVAL_SLEWING: Duration = Duration::from_millis(200);
const DEFAULT_POLL_INTERVAL_IDLE: Duration = Duration::from_millis(500);
const DEFAULT_COARSE_START_GRACE: Duration = Duration::from_millis(1_200);
const DEFAULT_FINE_START_GRACE: Duration = Duration::from_millis(1_200);
const DEFAULT_RECONNECT_BACKOFF: Duration = Duration::from_secs(2);
const DEFAULT_MIN_SOLVE_TIMEOUT: Duration = Duration::from_secs(8);
const DEFAULT_MAX_SOLVE_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_MANUAL_DEADMAN_TIMEOUT: Duration = Duration::from_secs(1);
const MIN_SOLVE_WINDOW_MS: u64 = 1_000;
const SOLVE_TIMEOUT_MULTIPLIER: u64 = 3;
const HOMING_START_GRACE: Duration = Duration::from_millis(1_500);
const HOMING_AT_ZERO_CONFIRM_POLLS: u8 = 2;
const HOMING_NONZERO_STOP_POLLS: u8 = 8;
const RECONNECT_BACKOFF_MAX: Duration = Duration::from_secs(15);
const RECONNECT_BACKOFF_MAX_SHIFT: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisconnectMode {
    /// Permanent disable, endpoint change, or shutdown: aborts motion/host-tracking and drops saved model.
    Teardown,
    /// Link lost: preserves calibrated Class B model and active GoTo/auto-centering target, skips abort on dead link, schedules exponential backoff.
    Reconnect,
    /// App backgrounded: preserves calibrated Class B model and active auto-centering, aborts active motion/host-tracking, pauses reconnects.
    Suspend,
}

enum ControllerState {
    Disconnected,
    Idle,
    Calibrating {
        step: CalStep,
        post_action: CalPostAction,
    },
    Homing {
        started_at: Instant,
        slew_seen: bool,
        stop_confirm_polls: u8,
        action: ZeroAction,
    },
    ManualSlewing {
        applied: ManualSlewGoal,
        was_tracking: bool,
    },
    Slewing {
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
        started_at: Instant,
        slew_seen: bool,
    },
    WaitingPostStopSolve {
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
        epoch: u64,
    },
}

#[derive(Default)]
struct TargetLockState {
    target: Option<((f64, f64), u64)>,
    ui_target: Option<(f64, f64)>,
    relock_on_sync: bool,
    last_recenter_at: Option<Instant>,
    drift_confirmations: u8,
    jump_confirmations: u8,
}

impl TargetLockState {
    fn reset_confirmations(&mut self) {
        self.drift_confirmations = 0;
        self.jump_confirmations = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ControllerTimings {
    pub(super) poll_interval_slewing: Duration,
    pub(super) poll_interval_idle: Duration,
    pub(super) coarse_start_grace: Duration,
    pub(super) fine_start_grace: Duration,
    pub(super) homing_start_grace: Duration,
    pub(super) target_lock_cooldown: Duration,
    pub(super) reconnect_backoff: Duration,
    pub(super) min_solve_timeout: Duration,
    pub(super) max_solve_timeout: Duration,
    pub(super) manual_deadman_timeout: Duration,
}

impl Default for ControllerTimings {
    fn default() -> Self {
        Self {
            poll_interval_slewing: DEFAULT_POLL_INTERVAL_SLEWING,
            poll_interval_idle: DEFAULT_POLL_INTERVAL_IDLE,
            coarse_start_grace: DEFAULT_COARSE_START_GRACE,
            fine_start_grace: DEFAULT_FINE_START_GRACE,
            homing_start_grace: HOMING_START_GRACE,
            target_lock_cooldown: TARGET_LOCK_MIN_RECENTER_INTERVAL,
            reconnect_backoff: DEFAULT_RECONNECT_BACKOFF,
            min_solve_timeout: DEFAULT_MIN_SOLVE_TIMEOUT,
            max_solve_timeout: DEFAULT_MAX_SOLVE_TIMEOUT,
            manual_deadman_timeout: DEFAULT_MANUAL_DEADMAN_TIMEOUT,
        }
    }
}

const SERIAL_PROBE_TIMEOUT: Duration = Duration::from_millis(1_500);
const SERIAL_SKYWATCHER_PROBE_ATTEMPTS: usize = 2;

pub(super) type DriverFactory = Box<
    dyn Fn(
            &MountConfig,
            Option<&TcpConnector>,
            Option<&UdpConnector>,
            Option<&SerialConnector>,
            &Arc<Timescale>,
            &MountCancel,
        ) -> IoResult<Box<dyn MountDriver>>
        + Send,
>;

fn box_kinematic<G: RawAxisMount + 'static>(
    raw: G,
    timescale: &Arc<Timescale>,
    gem_meridian_flip: bool,
) -> Box<dyn MountDriver> {
    Box::new(KinematicMount::new(
        raw,
        timescale.clone(),
        gem_meridian_flip,
    ))
}

fn probe_serial_baud<T>(
    device: &str,
    explicit_baud: u32,
    candidates: &[u32],
    serial_connector: Option<&SerialConnector>,
    cancel: &MountCancel,
    mut handshake: impl FnMut(Box<dyn ByteTransport>, MountCancel) -> IoResult<T>,
) -> IoResult<T> {
    let Some(open) = serial_connector else {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "Serial mount connector is not configured",
        ));
    };
    let single = [explicit_baud];
    let bauds = if explicit_baud != 0 {
        &single[..]
    } else {
        candidates
    };
    for (idx, &baud) in bauds.iter().enumerate() {
        let io = open(device, baud, cancel)?;
        match handshake(io, cancel.clone()) {
            Ok(driver) => return Ok(driver),
            Err(e) => {
                let retry_next = idx + 1 < bauds.len()
                    && !cancel.is_cancelled()
                    && matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::InvalidData);
                if !retry_next {
                    return Err(e);
                }
                debug!(
                    "Serial handshake at {} baud failed ({}); trying next baud rate",
                    baud, e
                );
            }
        }
    }
    Err(Error::new(
        ErrorKind::InvalidInput,
        "No serial baud rate configured",
    ))
}

pub(super) fn default_driver_factory(
    cfg: &MountConfig,
    tcp_connector: Option<&TcpConnector>,
    udp_connector: Option<&UdpConnector>,
    serial_connector: Option<&SerialConnector>,
    timescale: &Arc<Timescale>,
    cancel: &MountCancel,
) -> IoResult<Box<dyn MountDriver>> {
    match &cfg.endpoint {
        MountEndpoint::Network { host, port } => match cfg.protocol {
            MountProtocol::Ioptron => Ok(Box::new(IoptronMount::connect(
                host,
                *port,
                tcp_connector,
                cancel.clone(),
            )?)),
            MountProtocol::SkyWatcher => Ok(box_kinematic(
                SkyWatcherMount::connect(host, *port, udp_connector, cancel.clone())?,
                timescale,
                cfg.gem_meridian_flip,
            )),
            MountProtocol::CelestronAux => Ok(box_kinematic(
                CelestronAuxMount::connect(host, *port, tcp_connector, cancel.clone())?,
                timescale,
                cfg.gem_meridian_flip,
            )),
            MountProtocol::Lx200 => Ok(Box::new(Lx200Mount::connect(
                host,
                *port,
                tcp_connector,
                cancel.clone(),
            )?)),
            MountProtocol::Alpaca => Ok(Box::new(AlpacaMount::connect(
                host,
                *port,
                tcp_connector,
                timescale.clone(),
                cancel.clone(),
            )?)),
        },
        MountEndpoint::Serial { device, baud } => match cfg.protocol {
            MountProtocol::Ioptron => Ok(Box::new(probe_serial_baud(
                device,
                *baud,
                &[115_200, 9_600],
                serial_connector,
                cancel,
                |io, c| IoptronMount::from_transport(io, SERIAL_PROBE_TIMEOUT, c),
            )?)),
            MountProtocol::SkyWatcher => Ok(box_kinematic(
                probe_serial_baud(
                    device,
                    *baud,
                    &[9_600, 115_200],
                    serial_connector,
                    cancel,
                    |io, c| {
                        SkyWatcherMount::from_transport(
                            io,
                            1,
                            SERIAL_SKYWATCHER_PROBE_ATTEMPTS,
                            SERIAL_PROBE_TIMEOUT / SERIAL_SKYWATCHER_PROBE_ATTEMPTS as u32,
                            c,
                        )
                    },
                )?,
                timescale,
                cfg.gem_meridian_flip,
            )),
            MountProtocol::CelestronAux => Ok(box_kinematic(
                probe_serial_baud(
                    device,
                    *baud,
                    &[9_600],
                    serial_connector,
                    cancel,
                    CelestronAuxMount::from_nexstar_hc,
                )?,
                timescale,
                cfg.gem_meridian_flip,
            )),
            MountProtocol::Lx200 => Ok(Box::new(probe_serial_baud(
                device,
                *baud,
                &[9_600, 115_200],
                serial_connector,
                cancel,
                |io, c| Lx200Mount::from_transport(io, LX200_PROBE_TIMEOUT, c),
            )?)),
            MountProtocol::Alpaca => Err(Error::new(
                ErrorKind::Unsupported,
                "ASCOM Alpaca only supports network connections",
            )),
        },
    }
}

pub(super) struct MountController {
    handle: Arc<MountShared>,
    cmd_rx: Receiver<MountCmd>,
    timescale: Arc<Timescale>,
    factory: DriverFactory,
    timings: ControllerTimings,

    config: Option<MountConfig>,
    driver: Option<Box<dyn MountDriver>>,
    active_cancel: MountCancel,
    saved_sky_model: Option<GimbalSkyModel>,
    state: ControllerState,
    last_status: Option<MountRawStatus>,
    hc_slewing: bool,
    site_synced: bool,
    needs_bg_sync: bool,
    sync_rejected: bool,
    /// Persistent Class A rotation mapping shifted readback -> true JNow sky when firmware rejects hardware sync.
    sky_offset: Option<Matrix3<f64>>,
    /// Latest verified `(eyepiece_j2000, center_j2000)` solve pair mapping `target_pixel` <-> camera optical center.
    boresight: Option<((f64, f64), (f64, f64))>,
    tracking_paused: bool,
    tracking_rate: TrackingRate,
    target_lock: TargetLockState,
    last_passive_sample: Option<(Instant, f64, f64)>,
    next_poll_at: Instant,
    next_reconnect_at: Option<Instant>,
    reconnect_failures: u32,
    urgent_reconnect: bool,
    suspended: bool,
    last_connect_err: Option<String>,
}

impl MountController {
    pub(super) fn new(
        handle: Arc<MountShared>,
        cmd_rx: Receiver<MountCmd>,
        timescale: Arc<Timescale>,
        factory: DriverFactory,
        timings: ControllerTimings,
    ) -> Self {
        let suspended = handle.is_suspend_desired();
        Self {
            handle,
            cmd_rx,
            timescale,
            factory,
            timings,
            config: None,
            driver: None,
            active_cancel: MountCancel::never(),
            saved_sky_model: None,
            state: ControllerState::Disconnected,
            last_status: None,
            hc_slewing: false,
            site_synced: false,
            needs_bg_sync: false,
            sync_rejected: false,
            sky_offset: None,
            boresight: None,
            tracking_paused: false,
            tracking_rate: TrackingRate::Sidereal,
            target_lock: TargetLockState::default(),
            last_passive_sample: None,
            next_poll_at: Instant::now(),
            next_reconnect_at: None,
            reconnect_failures: 0,
            urgent_reconnect: false,
            suspended,
            last_connect_err: None,
        }
    }

    pub(super) fn log_io_error(&self, context: &str, err: &Error) {
        if self.active_cancel.is_cancelled() {
            debug!("{}: {}", context, err);
        } else {
            warn!("{}: {}", context, err);
        }
    }

    fn is_driver_calibrated(&self) -> bool {
        self.driver.as_ref().is_some_and(|d| d.is_calibrated())
    }

    fn driver_needs_calibration(&self) -> bool {
        self.driver.as_ref().is_some_and(|d| !d.is_calibrated())
    }

    fn is_driver_goto_ready(&self) -> bool {
        self.driver.as_ref().is_some_and(|d| d.is_goto_ready())
    }

    fn is_motor_slewing(&self) -> bool {
        matches!(
            self.state,
            ControllerState::Slewing { .. }
                | ControllerState::Homing { .. }
                | ControllerState::ManualSlewing { .. }
        ) || matches!(
            self.state,
            ControllerState::Calibrating { ref step, .. } if step.is_slewing()
        ) || self.hc_slewing
            || self.last_status.is_some_and(|s| s.is_slewing)
    }

    fn is_actively_moving(&self) -> bool {
        self.is_motor_slewing()
            || matches!(
                self.state,
                ControllerState::WaitingPostStopSolve { .. } | ControllerState::Calibrating { .. }
            )
    }

    fn to_jnow(&self, ra_j2000: f64, dec_j2000: f64) -> (f64, f64) {
        j2000_to_jnow(ra_j2000, dec_j2000, &self.timescale)
    }

    fn alt_az_now(&self, ra_jnow: f64, dec_jnow: f64) -> Option<(f64, f64)> {
        let (lat, lon) = self.handle.site_location()?;
        Some(calculate_alt_az(
            ra_jnow,
            dec_jnow,
            lat,
            lon,
            &Utc::now(),
            &self.timescale,
        ))
    }

    fn ready_idle_ui_state(&self) -> MountUiState {
        if self.is_driver_goto_ready() {
            MountUiState::Connected
        } else {
            MountUiState::NeedsCalibration
        }
    }

    fn current_idle_ui_state(&self) -> MountUiState {
        let goto_ready = self.is_driver_goto_ready();
        self.last_status.map_or_else(
            || self.ready_idle_ui_state(),
            |s| s.effective_ui_state(goto_ready),
        )
    }

    fn compute_solve_timeout(&self) -> Duration {
        let win_ms = self
            .handle
            .expected_solve_window_ms()
            .max(MIN_SOLVE_WINDOW_MS);
        Duration::from_millis(win_ms.saturating_mul(SOLVE_TIMEOUT_MULTIPLIER)).clamp(
            self.timings.min_solve_timeout,
            self.timings.max_solve_timeout,
        )
    }

    pub(super) fn update_wants_solve(&self) {
        if matches!(
            self.state,
            ControllerState::Idle | ControllerState::Disconnected
        ) && !self.hc_slewing
            && self.is_auto_centering_active()
            && let Some((_, seq)) = self.target_lock.target
        {
            let _ = self.handle.with_current_seq(seq, || {
                self.handle.set_target_lock_armed(true);
            });
        } else {
            self.handle.set_target_lock_armed(false);
        }

        let wants = match self.state {
            ControllerState::WaitingPostStopSolve { .. } => true,
            ControllerState::Calibrating { ref step, .. } => !step.is_slewing(),
            ControllerState::Idle => {
                self.driver_needs_calibration()
                    || self.is_auto_centering_active()
                    || self.boresight.is_none()
                    || (!self.tracking_paused && self.needs_bg_sync && !self.sync_rejected)
            }
            ControllerState::Disconnected
            | ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. } => false,
        };
        self.handle.set_wants_solve(wants);
    }

    pub(super) fn run(&mut self) {
        loop {
            if self.handle.take_abort_request() {
                self.handle_abort();
            }

            let first_cmd = match self.next_wait_duration() {
                Some(wait) => match self.cmd_rx.recv_timeout(wait) {
                    Ok(cmd) => Some(cmd),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => {
                        self.disconnect(DisconnectMode::Teardown);
                        return;
                    }
                },
                None => match self.cmd_rx.recv() {
                    Ok(cmd) => Some(cmd),
                    Err(_) => {
                        self.disconnect(DisconnectMode::Teardown);
                        return;
                    }
                },
            };
            let mut pending = first_cmd;
            while let Some(next) = pending.take().or_else(|| self.cmd_rx.try_recv().ok()) {
                if !self.process_command(next) {
                    return;
                }
            }

            if self.handle.take_abort_request() {
                self.handle_abort();
            }

            self.sync_manual_slew();
            self.tick();
        }
    }

    fn next_wait_duration(&self) -> Option<Duration> {
        if self.config.is_none() || self.suspended {
            return None;
        }
        let now = Instant::now();
        let wait = match self.state {
            ControllerState::Disconnected => self
                .next_reconnect_at
                .map_or(Duration::ZERO, |at| at.saturating_duration_since(now)),
            ControllerState::ManualSlewing { .. } => self.handle.manual_slew_wait(now),
            ControllerState::Calibrating { ref step, .. } => step
                .wait_deadline()
                .map_or(self.next_poll_at, |d| self.next_poll_at.min(d))
                .saturating_duration_since(now),
            ControllerState::Slewing { .. }
            | ControllerState::WaitingPostStopSolve { .. }
            | ControllerState::Homing { .. }
            | ControllerState::Idle => self.next_poll_at.saturating_duration_since(now),
        };
        Some(wait)
    }

    fn process_command(&mut self, cmd: MountCmd) -> bool {
        match cmd {
            MountCmd::Shutdown => {
                self.disconnect(DisconnectMode::Teardown);
                return false;
            }
            MountCmd::Configure(new_cfg) => self.handle_configure(new_cfg),
            MountCmd::Reconnect => {
                if self.config.is_some() && !self.suspended && !self.handle.is_suspend_desired() {
                    self.reconnect_failures = 0;
                    self.disconnect(DisconnectMode::Reconnect);
                    self.next_reconnect_at = Some(Instant::now());
                    self.try_connect();
                }
            }
            MountCmd::Suspend(epoch) => self.handle_suspend(epoch),
            MountCmd::Resume => self.handle_resume(),
            MountCmd::GoTo {
                ra_j2000,
                dec_j2000,
                rate,
                seq,
            } => self.handle_goto(ra_j2000, dec_j2000, rate, seq),
            MountCmd::ClearTarget { seq } => self.handle_clear_target(seq),
            MountCmd::Calibrate { seq } => self.handle_calibrate(seq),
            MountCmd::SetTracking { enabled, seq } => self.handle_set_tracking(enabled, seq),
            MountCmd::SetZeroPosition { seq } => self.handle_set_zero_position(seq),
            MountCmd::ZeroSlew { action, seq } => self.handle_homing_command(seq, action),
            MountCmd::Wake => {
                if self.handle.take_abort_request() {
                    self.handle_abort();
                }
            }
            MountCmd::Solved {
                ep_j2000,
                center_j2000,
                epoch,
            } => self.handle_solved(ep_j2000, center_j2000, epoch),
            MountCmd::TargetPixelChanged => {
                self.boresight = None;
                if self.target_lock.target.is_some()
                    && self.tracking_rate == TrackingRate::Sidereal
                    && matches!(self.state, ControllerState::Idle)
                {
                    self.target_lock.relock_on_sync = true;
                    self.target_lock.reset_confirmations();
                }
                self.update_wants_solve();
            }
        }
        true
    }

    fn handle_suspend(&mut self, epoch: u64) {
        if !self.handle.is_suspend_current(epoch) {
            return;
        }
        if !self.suspended {
            self.disconnect(DisconnectMode::Suspend);
        } else if self.config.is_some() {
            self.handle
                .set_state_and_notice(MountUiState::Reconnecting, None);
        }
        self.handle.mark_suspended(epoch);
    }

    fn handle_resume(&mut self) {
        if self.handle.is_suspend_desired() || !self.suspended {
            return;
        }
        self.suspended = false;
        self.reconnect_failures = 0;
        self.last_connect_err = None;
        if self.config.is_some() {
            self.handle.clear_connected_model();
            self.handle
                .set_state_and_notice(MountUiState::Connecting, None);
            self.next_reconnect_at = Some(Instant::now());
            self.try_connect();
        }
    }

    fn handle_configure(&mut self, new_cfg: Option<MountConfig>) {
        let paused = self.suspended || self.handle.is_suspend_desired();
        if let (Some(old), Some(new)) = (&self.config, &new_cfg)
            && old.same_endpoint(new)
        {
            let gem_flip = new.gem_meridian_flip;
            self.config = new_cfg;
            self.reconnect_failures = 0;
            if paused {
                self.handle
                    .set_state_and_notice(MountUiState::Reconnecting, None);
            } else if let Some(driver) = self.driver.as_mut() {
                driver.set_gem_meridian_flip(gem_flip);
                if matches!(
                    self.config.as_ref().map(|c| &c.endpoint),
                    Some(MountEndpoint::Serial { .. })
                ) {
                    self.urgent_reconnect = true;
                    self.next_poll_at = Instant::now();
                }
            } else {
                self.next_reconnect_at = Some(Instant::now());
                self.try_connect();
            }
            return;
        }

        let had_config = self.config.is_some();
        self.disconnect(DisconnectMode::Teardown);
        self.reconnect_failures = 0;
        self.last_connect_err = None;
        self.config = new_cfg;
        if let Some(ref cfg) = self.config {
            info!(
                "Mount control configured: {:?} {} (gem_flip={})",
                cfg.protocol, cfg.endpoint, cfg.gem_meridian_flip
            );
            self.handle.clear_connected_model();
            if paused {
                self.suspended = true;
                self.next_reconnect_at = None;
                self.handle
                    .set_state_and_notice(MountUiState::Reconnecting, None);
            } else {
                self.handle
                    .set_state_and_notice(MountUiState::Connecting, None);
                self.next_reconnect_at = Some(Instant::now());
                self.try_connect();
            }
        } else {
            if had_config {
                info!("Mount control disabled");
            }
            self.handle.reset_telemetry_disabled();
        }
    }

    fn tick(&mut self) {
        if self.config.is_none() || self.suspended || self.handle.is_suspend_desired() {
            return;
        }

        if self.driver.is_none() {
            if self.next_reconnect_at.is_none_or(|at| Instant::now() >= at) {
                self.try_connect();
            }
            return;
        }

        // Skip periodic polling during manual slewing so stop commands never queue behind RTTs.
        if matches!(self.state, ControllerState::ManualSlewing { .. }) {
            return;
        }

        let now = Instant::now();
        if self.check_solve_deadlines(now) || now < self.next_poll_at {
            return;
        }

        let interval = match self.state {
            ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::Calibrating { .. } => self.timings.poll_interval_slewing,
            ControllerState::Idle if self.hc_slewing => self.timings.poll_interval_slewing,
            ControllerState::WaitingPostStopSolve { .. }
            | ControllerState::Idle
            | ControllerState::Disconnected => self.timings.poll_interval_idle,
            ControllerState::ManualSlewing { .. } => unreachable!(),
        };
        self.next_poll_at = now + interval;

        let cmd_seq_before_poll = self.handle.cmd_seq();
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        let poll_res = driver.poll();

        if self.handle.take_abort_request() {
            self.handle_abort();
            return;
        }

        let raw = match poll_res {
            Ok(s) => {
                self.urgent_reconnect = false;
                s
            }
            Err(e) => {
                self.log_io_error("Mount poll error", &e);
                self.disconnect_on_io_error();
                return;
            }
        };
        self.last_status = Some(raw);
        self.publish_estimated_j2000(&raw);

        if let Some(ev) = raw.safety_notice
            && matches!(self.state, ControllerState::Idle)
        {
            self.clear_target_lock();
            self.tracking_paused = true;
            let ui_state = raw.effective_ui_state(self.is_driver_goto_ready());
            self.handle
                .set_state_and_notice(ui_state, Some(ev.notice()));
        }

        if let Err(e) = self.sync_site_if_needed(raw.gps_locked) {
            self.log_io_error("Mount site/time sync error", &e);
            self.disconnect_on_io_error();
            return;
        }

        // If a new control command was queued while `driver.poll()` blocked on I/O,
        // defer state transitions so the queued command is handled cleanly next loop.
        if self.handle.cmd_seq() != cmd_seq_before_poll {
            return;
        }

        match self.state {
            ControllerState::Calibrating { .. } => self.poll_calibrating(now, &raw),
            ControllerState::Homing { .. } => self.poll_homing(now, &raw),
            ControllerState::Slewing { .. } => self.poll_slewing(now, &raw),
            ControllerState::WaitingPostStopSolve { .. } => {
                if raw.is_slewing {
                    self.handle_external_slew_interrupt(
                        "Manual/external slew detected during centering; cancelling centering",
                    );
                } else if let Some(ev) = raw.safety_notice {
                    self.tracking_paused = true;
                    let ui_state = raw.effective_ui_state(self.is_driver_goto_ready());
                    self.finish_goto_idle(false, false, ui_state, Some(ev.notice()));
                }
            }
            ControllerState::Idle => self.poll_idle(&raw),
            ControllerState::Disconnected | ControllerState::ManualSlewing { .. } => {}
        }
    }

    fn check_solve_deadlines(&mut self, now: Instant) -> bool {
        if let ControllerState::Calibrating { ref step, .. } = self.state
            && step.wait_deadline().is_some_and(|d| now >= d)
        {
            warn!("Mount calibration timed out waiting for plate solve");
            self.handle.set_goto_ready(self.is_driver_goto_ready());
            let ui_state = self.ready_idle_ui_state();
            self.finish_goto_idle(true, false, ui_state, Some(MountNotice::CalibrationFailed));
            return true;
        }
        false
    }

    fn poll_homing(&mut self, now: Instant, raw: &MountRawStatus) {
        let ControllerState::Homing {
            started_at,
            ref mut slew_seen,
            ref mut stop_confirm_polls,
            action,
        } = self.state
        else {
            return;
        };
        if raw.is_slewing {
            *slew_seen = true;
            *stop_confirm_polls = 0;
            return;
        }
        if !*slew_seen
            && now.saturating_duration_since(started_at) < self.timings.homing_start_grace
        {
            return;
        }
        let record_stop = *slew_seen;
        let done = if record_stop {
            *stop_confirm_polls = stop_confirm_polls.saturating_add(1);
            let needed = if raw.at_zero {
                HOMING_AT_ZERO_CONFIRM_POLLS
            } else {
                HOMING_NONZERO_STOP_POLLS
            };
            *stop_confirm_polls >= needed
        } else {
            true
        };
        if done {
            info!(
                "Mount {} finished (at_zero={}, ui={:?})",
                action.label(),
                raw.at_zero,
                raw.ui_state()
            );
            self.tracking_paused = true;
            self.reset_sky_alignment(raw);
            self.finish_goto_idle(true, record_stop, raw.ui_state(), None);
        }
    }

    fn poll_slewing(&mut self, now: Instant, raw: &MountRawStatus) {
        let ControllerState::Slewing {
            target_j2000,
            seq,
            fine_passes_done,
            prev_err_deg,
            started_at,
            ref mut slew_seen,
        } = self.state
        else {
            return;
        };
        if raw.is_slewing {
            *slew_seen = true;
            return;
        }
        let grace = if fine_passes_done == 0 {
            self.timings.coarse_start_grace
        } else {
            self.timings.fine_start_grace
        };
        if !*slew_seen && now.saturating_duration_since(started_at) < grace {
            return;
        }

        let can_verify_landing = fine_passes_done <= MAX_CENTERING_PASSES
            && match raw.safety_notice {
                None => true,
                Some(SafetyEvent::Tracking(_)) => fine_passes_done == 0,
                Some(SafetyEvent::Slew(_)) => false,
            };
        if can_verify_landing {
            if raw.safety_notice.is_none() && !self.ensure_tracking_or_finish_idle(true, true) {
                return;
            }
            let post_stop_epoch = self.handle.clear_slewing(true);
            debug!(
                "Slew pass {} stopped (epoch={}); waiting for post-stop solve",
                fine_passes_done, post_stop_epoch
            );
            self.state = ControllerState::WaitingPostStopSolve {
                target_j2000,
                seq,
                fine_passes_done,
                prev_err_deg,
                epoch: post_stop_epoch,
            };
            self.update_wants_solve();
            self.handle
                .set_state_and_notice(MountUiState::Slewing, None);
        } else if let Some(ev) = raw.safety_notice {
            self.tracking_paused = true;
            let fallback = self.ready_idle_ui_state();
            self.finish_goto_idle(true, true, fallback, Some(ev.notice()));
        } else {
            self.finish_goto_tracking_settled(None, true);
        }
    }

    fn poll_idle(&mut self, raw: &MountRawStatus) {
        let goto_ready = self.is_driver_goto_ready();
        self.handle.set_goto_ready(goto_ready);

        let ui_state = raw.effective_ui_state(goto_ready);
        let mut settled_hc_slew = false;
        if raw.is_slewing && !self.hc_slewing {
            info!("External mount slew detected");
            self.hc_slewing = true;
            self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
            self.handle.mark_slew_started();
            if self.is_target_lock_active() {
                if self.tracking_rate == TrackingRate::Sidereal {
                    self.target_lock.relock_on_sync = true;
                }
            } else {
                self.clear_target_lock();
            }
            self.update_wants_solve();
        } else if !raw.is_slewing && self.hc_slewing {
            info!("External mount slew settled");
            self.hc_slewing = false;
            self.rearm_bg_sync();
            settled_hc_slew = true;
        }
        if self.target_lock.target.is_some() && !self.can_hold_target_lock_in_idle(raw) {
            let why = if raw.is_parked {
                "mount parked"
            } else if raw.at_zero {
                "mount at zero position"
            } else {
                "tracking stopped"
            };
            self.disarm_target_lock(MountNotice::TrackingStopped, why);
        }
        if settled_hc_slew {
            self.update_wants_solve();
            self.handle.clear_slewing(true);
        }

        self.handle.update_idle_state(ui_state, raw.is_slewing);
    }

    fn handle_external_slew_interrupt(&mut self, reason: &str) {
        info!("{}", reason);
        self.clear_target_lock();
        self.hc_slewing = true;
        self.rearm_bg_sync();
        self.handle.set_goto_active(false);
        self.handle.mark_slew_started();
        self.state = ControllerState::Idle;
        self.update_wants_solve();
        self.handle
            .set_state_and_notice(MountUiState::Slewing, None);
    }

    fn try_connect(&mut self) {
        self.urgent_reconnect = false;
        if self.suspended || self.handle.is_suspend_desired() || self.handle.is_shutdown_requested()
        {
            return;
        }
        let Some(ref cfg) = self.config else {
            return;
        };
        let (connector, udp_connector, serial_connector) = self.handle.connectors();
        let cancel = self.handle.cancel_token();
        let connect_res = (self.factory)(
            cfg,
            connector.as_ref(),
            udp_connector.as_ref(),
            serial_connector.as_ref(),
            &self.timescale,
            &cancel,
        );
        match connect_res {
            Ok(mut driver) => {
                if cancel.is_cancelled() {
                    drop(driver);
                    self.handle_cancelled_connect();
                    return;
                }
                let model = driver.model_name().to_string();
                let init_res = (|| -> IoResult<(MountRawStatus, bool)> {
                    // Halt any active Class B axis motion or hardware guiderates left running across a Wi-Fi drop.
                    if driver.requires_host_tracking() {
                        let _ = driver.stop_tracking()?;
                    }
                    let mut status = driver.poll()?;
                    let mut site_synced = status.gps_locked;
                    if !status.gps_locked
                        && let Some((lat, lon)) = self.handle.site_location()
                    {
                        driver.sync_site_time(lat, lon, Utc::now().timestamp_millis())?;
                        site_synced = true;
                    }
                    if status.is_parked {
                        info!("Mount {} is parked; sending unpark", model);
                        if driver.unpark()? {
                            status = driver.poll()?;
                        }
                    }
                    driver.set_tracking_rate(self.tracking_rate)?;
                    Ok((status, site_synced))
                })();

                if cancel.is_cancelled() {
                    drop(driver);
                    self.handle_cancelled_connect();
                    return;
                }

                match init_res {
                    Ok((status, site_synced)) => {
                        if let Some(saved) = self.saved_sky_model.take() {
                            driver.restore_sky_model(saved);
                        } else if status.is_tracking {
                            self.tracking_paused = false;
                        }
                        let goto_ready = driver.is_goto_ready();
                        let can_goto_zero = driver.can_goto_zero();
                        let can_search_zero = driver.can_search_zero();
                        let can_set_zero = driver.can_set_zero();
                        let ui_state = status.effective_ui_state(goto_ready);
                        self.driver = Some(driver);
                        self.active_cancel = cancel;
                        self.last_status = Some(status);
                        self.hc_slewing = status.is_slewing;
                        if status.is_slewing {
                            self.handle.mark_slew_started();
                        }
                        self.site_synced = site_synced;
                        self.reset_sky_alignment(&status);
                        self.state = ControllerState::Idle;
                        self.next_reconnect_at = None;
                        self.reconnect_failures = 0;
                        self.last_connect_err = None;
                        self.next_poll_at = Instant::now()
                            + if status.is_slewing {
                                self.timings.poll_interval_slewing
                            } else {
                                self.timings.poll_interval_idle
                            };
                        let aborted_while_disconnected = self.handle.take_abort_request();
                        self.handle.clear_manual_slew_slot();
                        let tracking_or_restoring = status.is_tracking
                            || self.hc_slewing
                            || self.driver_needs_calibration();
                        if self.target_lock.target.is_some_and(|(_, seq)| {
                            aborted_while_disconnected
                                || self.handle.is_stale_cmd(seq)
                                || !tracking_or_restoring
                                || !self.can_hold_target_lock_in_idle(&status)
                        }) {
                            self.clear_target_lock();
                        }
                        self.handle.set_connected(true);
                        self.update_wants_solve();
                        self.handle.set_connected_model(
                            Some(model),
                            goto_ready,
                            can_goto_zero,
                            can_search_zero,
                            can_set_zero,
                        );
                        self.handle.set_state_and_notice(ui_state, None);
                    }
                    Err(e) => {
                        drop(driver);
                        let err_msg = e.to_string();
                        self.log_connect_error(format!("Mount initialization failed: {}", err_msg));
                        self.schedule_reconnect(Some(MountNotice::ConnectionError));
                    }
                }
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    self.handle_cancelled_connect();
                    return;
                }
                let Some(ref cfg) = self.config else {
                    return;
                };
                let log_msg = format!("Mount connect to {} failed: {}", cfg.endpoint, e);
                self.log_connect_error(log_msg);
                self.schedule_reconnect(Some(MountNotice::ConnectionError));
            }
        }
    }

    fn log_connect_error(&mut self, msg: String) {
        if self.last_connect_err.as_deref() != Some(msg.as_str()) {
            warn!("{}", msg);
            self.last_connect_err = Some(msg);
        } else {
            debug!("{}", msg);
        }
    }

    fn handle_cancelled_connect(&mut self) {
        if self.handle.is_shutdown_requested() {
            self.disconnect(DisconnectMode::Teardown);
        } else if self.handle.is_suspend_desired() {
            self.disconnect(DisconnectMode::Suspend);
        }
    }

    fn sync_site_if_needed(&mut self, gps_locked: bool) -> IoResult<()> {
        if self.site_synced || gps_locked {
            self.site_synced = true;
            return Ok(());
        }
        if let (Some(driver), Some((lat, lon))) =
            (self.driver.as_mut(), self.handle.site_location())
        {
            driver.sync_site_time(lat, lon, Utc::now().timestamp_millis())?;
            self.site_synced = true;
        }
        Ok(())
    }

    fn disconnect_on_io_error(&mut self) {
        // Route disable and endpoint-switch cancellations to Teardown so driver.abort() halts motors.
        if self.handle.is_shutdown_requested() || !self.handle.is_enabled() {
            self.disconnect(DisconnectMode::Teardown);
        } else if self.handle.is_suspend_desired() {
            self.disconnect(DisconnectMode::Suspend);
        } else if self.active_cancel.is_cancelled() {
            self.disconnect(DisconnectMode::Teardown);
        } else {
            self.disconnect(DisconnectMode::Reconnect);
        }
    }

    fn disconnect(&mut self, mode: DisconnectMode) {
        if let Some(driver) = self.driver.as_ref() {
            info!(
                "Disconnecting mount {} (mode={:?})",
                driver.model_name(),
                mode
            );
        }
        let was_slewing = self.is_motor_slewing() || self.handle.is_physically_slewing();
        let needs_track_halt = self
            .driver
            .as_ref()
            .is_some_and(|d| d.requires_host_tracking());

        match mode {
            DisconnectMode::Reconnect => {
                if let Some(driver) = self.driver.as_mut() {
                    self.saved_sky_model = driver.take_saved_sky_model();
                }
                if matches!(
                    self.state,
                    ControllerState::ManualSlewing {
                        was_tracking: false,
                        ..
                    }
                ) {
                    self.tracking_paused = true;
                }
            }
            DisconnectMode::Suspend => {
                if let Some(driver) = self.driver.as_mut() {
                    self.saved_sky_model = driver.take_saved_sky_model();
                }
                let aborted_active_motion = matches!(
                    self.state,
                    ControllerState::Slewing { .. }
                        | ControllerState::Homing { .. }
                        | ControllerState::Calibrating { .. }
                        | ControllerState::ManualSlewing { .. }
                ) || (needs_track_halt
                    && matches!(self.state, ControllerState::WaitingPostStopSolve { .. }));
                if aborted_active_motion {
                    self.tracking_paused = true;
                }
            }
            DisconnectMode::Teardown => {
                self.saved_sky_model = None;
                self.tracking_paused = false;
                self.tracking_rate = TrackingRate::Sidereal;
            }
        }

        let in_manual_slew = matches!(self.state, ControllerState::ManualSlewing { .. });
        if (mode != DisconnectMode::Reconnect || in_manual_slew)
            && (was_slewing || needs_track_halt)
            && let Some(driver) = self.driver.as_mut()
        {
            let _ = driver.abort();
        }

        self.driver = None;
        self.active_cancel = MountCancel::never();
        self.last_status = None;
        self.sky_offset = None;
        if mode != DisconnectMode::Reconnect {
            self.boresight = None;
        }
        self.site_synced = false;
        self.last_passive_sample = None;
        let drop_lock = mode == DisconnectMode::Teardown
            || self.tracking_paused
            || self.hc_slewing
            || matches!(
                self.state,
                ControllerState::Calibrating { .. }
                    | ControllerState::Homing { .. }
                    | ControllerState::ManualSlewing { .. }
            );
        self.hc_slewing = false;
        self.state = ControllerState::Disconnected;
        self.target_lock.relock_on_sync = false;
        if drop_lock {
            self.clear_target_lock();
        } else {
            self.update_wants_solve();
        }
        self.handle.set_connected(false);
        self.handle.clear_manual_slew_slot();
        self.handle.set_goto_active(false);
        self.handle.clear_slewing_and_estimate(was_slewing);

        if mode != DisconnectMode::Reconnect {
            self.urgent_reconnect = false;
        }
        match mode {
            DisconnectMode::Reconnect if self.config.is_some() => {
                self.schedule_reconnect(None);
            }
            DisconnectMode::Suspend => {
                self.suspended = true;
                self.next_reconnect_at = None;
                self.handle.clear_connected_model();
                if self.config.is_some() {
                    self.handle
                        .set_state_and_notice(MountUiState::Reconnecting, None);
                }
                self.handle.mark_suspended_current();
            }
            DisconnectMode::Teardown | DisconnectMode::Reconnect => {
                self.handle.clear_connected_model();
                self.next_reconnect_at = None;
            }
        }
    }

    fn schedule_reconnect(&mut self, notice: Option<MountNotice>) {
        let delay = if std::mem::take(&mut self.urgent_reconnect) {
            self.reconnect_failures = 0;
            Duration::ZERO
        } else {
            let base = self.timings.reconnect_backoff;
            let shift = self.reconnect_failures.min(RECONNECT_BACKOFF_MAX_SHIFT);
            let d = base
                .saturating_mul(1u32 << shift)
                .min(RECONNECT_BACKOFF_MAX.max(base));
            self.reconnect_failures = self.reconnect_failures.saturating_add(1);
            d
        };
        self.next_reconnect_at = Some(Instant::now() + delay);
        self.handle.clear_connected_model();
        self.handle
            .set_state_and_notice(MountUiState::Reconnecting, notice);
    }
}
