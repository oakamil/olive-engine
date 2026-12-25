// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Thread-safe `MountHandle` coordinating `Engine` threads, mobile FFI, and `MountController`.

use std::mem::replace;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::Builder;
use std::time::{Duration, Instant, SystemTime};

use starfield::time::Timescale;

use crate::telescope_server::AtomicOptionF64;

use super::controller::{
    ControllerTimings, DriverFactory, MountController, default_driver_factory,
};
use super::net::{CancelSignal, MountCancel, SerialConnector, TcpConnector, UdpConnector};
use super::{MountConfig, MountNotice, MountTelemetry, MountUiState, TrackingRate};

const FRAME_FENCE_MARGIN: Duration = Duration::from_millis(250);
const DEFAULT_EXPECTED_SOLVE_WINDOW_MS: u64 = 2_000;

/// Grace period for `MountHandle::shutdown_and_wait()` to abort motion and close sockets cleanly.
pub const MOUNT_SHUTDOWN_GRACE: Duration = Duration::from_millis(1_500);

/// Minimum manual directional slew speed index (1x sidereal).
pub const MANUAL_SLEW_MIN_SPEED: u8 = 1;
/// Maximum manual directional slew speed index (max slew speed).
pub const MANUAL_SLEW_MAX_SPEED: u8 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ZeroAction {
    Goto,
    Search,
}

impl ZeroAction {
    pub(super) fn label(self) -> &'static str {
        match self {
            ZeroAction::Goto => "Go to Zero Position",
            ZeroAction::Search => "Search Zero Position",
        }
    }
}

pub(super) enum MountCmd {
    Configure(Option<MountConfig>),
    Reconnect,
    Suspend(u64),
    Resume,
    GoTo {
        ra_j2000: f64,
        dec_j2000: f64,
        rate: TrackingRate,
        seq: u64,
    },
    ClearTarget {
        seq: u64,
    },
    Calibrate {
        seq: u64,
    },
    SetTracking {
        enabled: bool,
        seq: u64,
    },
    SetZeroPosition {
        seq: u64,
    },
    ZeroSlew {
        action: ZeroAction,
        seq: u64,
    },
    Wake,
    Solved {
        ep_j2000: (f64, f64),
        center_j2000: (f64, f64),
        epoch: u64,
    },
    TargetPixelChanged,
    Shutdown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ManualSlewGoal {
    pub(super) axis1_dir: i8,
    pub(super) axis2_dir: i8,
    pub(super) speed: u8,
}

impl ManualSlewGoal {
    fn new(axis1_dir: i8, axis2_dir: i8, speed: u8) -> Self {
        let a1 = axis1_dir.clamp(-1, 1);
        let a2 = axis2_dir.clamp(-1, 1);
        if (a1 == 0 && a2 == 0) || speed == 0 {
            Self::default()
        } else {
            Self {
                axis1_dir: a1,
                axis2_dir: a2,
                speed: speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED),
            }
        }
    }

    pub(super) fn is_active(self) -> bool {
        self.axis1_dir != 0 || self.axis2_dir != 0
    }
}

#[derive(Default)]
struct ManualSlewSlot {
    goal: ManualSlewGoal,
    expires_at: Option<Instant>,
    /// Sequence bumped by `manual_slew()` on a fresh press, consumed by `sync_manual_slew()`
    /// so a tap-and-release before `sync_manual_slew()` preserves any active GoTo / auto-centering.
    pending_start_seq: Option<u64>,
    active_config: Option<MountConfig>,
    /// Authoritative motorized GoTo UI target `((ra_j2000, dec_j2000), seq)`.
    ui_target: Option<((f64, f64), u64)>,
}

impl ManualSlewSlot {
    fn stop(&mut self) -> bool {
        let was_active = self.goal.is_active();
        self.goal = ManualSlewGoal::default();
        self.expires_at = None;
        was_active
    }

    fn reset_all(&mut self) {
        self.stop();
        self.pending_start_seq = None;
        self.active_config = None;
        self.ui_target = None;
    }
}

#[derive(Default)]
struct FenceState {
    physically_slewing: bool,
    slew_epoch: u64,
    last_solved_epoch: u64,
    estimated_j2000: Option<(f64, f64)>,
    last_slew_stop: Option<SystemTime>,
}

impl FenceState {
    fn start_slew(&mut self) -> u64 {
        self.slew_epoch += 1;
        self.physically_slewing = true;
        self.slew_epoch
    }

    fn stop_slew(&mut self, record_stop: bool, retire_estimate: bool) -> u64 {
        if record_stop {
            self.last_slew_stop = Some(SystemTime::now());
        }
        self.slew_epoch += 1;
        self.physically_slewing = false;
        if retire_estimate {
            self.estimated_j2000 = None;
            self.last_solved_epoch = self.slew_epoch;
        }
        self.slew_epoch
    }
}

#[derive(Default)]
struct LifecycleState {
    exited: bool,
    suspend_desired: bool,
    suspend_epoch: u64,
    suspended_epoch: u64,
}

struct ExitGuard {
    shared: Arc<MountShared>,
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        self.shared.mark_exited();
    }
}

enum WorkerSlot {
    Dormant {
        timescale: Arc<Timescale>,
        factory: DriverFactory,
        timings: ControllerTimings,
    },
    Active(Sender<MountCmd>),
    ShutDown,
}

/// Controller-shared mount state (held via `Arc<MountShared>` so `MountController` never retains `Sender<MountCmd>`).
pub(super) struct MountShared {
    enabled: AtomicBool,
    connected: AtomicBool,
    /// Monotonic sequence bumped on control commands; kept separate from `slew_epoch`
    /// so polls and reconnects never invalidate active commands.
    cmd_seq: AtomicU64,
    abort_flag: AtomicBool,
    goto_active: AtomicBool,
    target_lock_armed: AtomicBool,
    wants_solve: AtomicBool,
    cancel_signal: Arc<CancelSignal>,
    lifecycle: Mutex<LifecycleState>,
    lifecycle_cv: Condvar,
    // Lock order: `manual_slew` -> `fence` -> `telemetry` -> `MountHandle.worker` (never invert).
    manual_slew: Mutex<ManualSlewSlot>,
    manual_deadman_timeout: Duration,
    fence: Mutex<FenceState>,
    telemetry: Mutex<(MountTelemetry, u64)>,
    site_lat: AtomicOptionF64,
    site_lon: AtomicOptionF64,
    slew_limits: Mutex<(f64, f64)>,
    expected_solve_window_ms: AtomicU64,
    connector: Mutex<Option<TcpConnector>>,
    udp_connector: Mutex<Option<UdpConnector>>,
    serial_connector: Mutex<Option<SerialConnector>>,
}

/// Thread-safe handle for configuring and controlling an optional motorized telescope mount.
///
/// Remains completely dormant (zero background threads or channels) until [`Self::configure`]
/// is called with `Some(MountConfig)`, and automatically tears down any active worker on drop.
pub struct MountHandle {
    shared: Arc<MountShared>,
    worker: Mutex<WorkerSlot>,
}

impl Drop for MountHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl MountHandle {
    /// Creates a dormant mount handle (spawns the background worker lazily on [`Self::configure`]).
    pub fn start(timescale: Arc<Timescale>, connector: Option<TcpConnector>) -> Arc<Self> {
        Self::start_internal(
            timescale,
            connector,
            Box::new(default_driver_factory),
            ControllerTimings::default(),
        )
    }

    pub(super) fn start_internal(
        timescale: Arc<Timescale>,
        connector: Option<TcpConnector>,
        factory: DriverFactory,
        timings: ControllerTimings,
    ) -> Arc<Self> {
        let shared = Arc::new(MountShared {
            enabled: AtomicBool::new(false),
            connected: AtomicBool::new(false),
            cmd_seq: AtomicU64::new(0),
            abort_flag: AtomicBool::new(false),
            goto_active: AtomicBool::new(false),
            target_lock_armed: AtomicBool::new(false),
            wants_solve: AtomicBool::new(false),
            cancel_signal: Arc::new(CancelSignal::default()),
            lifecycle: Mutex::new(LifecycleState::default()),
            lifecycle_cv: Condvar::new(),
            manual_slew: Mutex::new(ManualSlewSlot::default()),
            manual_deadman_timeout: timings.manual_deadman_timeout,
            fence: Mutex::new(FenceState::default()),
            telemetry: Mutex::new((MountTelemetry::default(), 0)),
            site_lat: AtomicOptionF64::new(None),
            site_lon: AtomicOptionF64::new(None),
            slew_limits: Mutex::new((0.0, 90.0)),
            expected_solve_window_ms: AtomicU64::new(DEFAULT_EXPECTED_SOLVE_WINDOW_MS),
            connector: Mutex::new(connector),
            udp_connector: Mutex::new(None),
            serial_connector: Mutex::new(None),
        });
        Arc::new(Self {
            shared,
            worker: Mutex::new(WorkerSlot::Dormant {
                timescale,
                factory,
                timings,
            }),
        })
    }

    fn send_or_spawn(&self, cmd: MountCmd) {
        let mut worker = self.worker.lock().unwrap();
        if matches!(*worker, WorkerSlot::Dormant { .. }) {
            let WorkerSlot::Dormant {
                timescale,
                factory,
                timings,
            } = replace(&mut *worker, WorkerSlot::ShutDown)
            else {
                return;
            };
            let (cmd_tx, cmd_rx) = channel();
            let controller_shared = self.shared.clone();
            let exit_shared = self.shared.clone();
            Builder::new()
                .name("olive-mount".to_string())
                .spawn(move || {
                    // Declare before `MountController` so its socket drops before signaling exit.
                    let _exit_guard = ExitGuard {
                        shared: exit_shared,
                    };
                    MountController::new(controller_shared, cmd_rx, timescale, factory, timings)
                        .run();
                })
                .expect("Failed to spawn olive-mount thread");
            *worker = WorkerSlot::Active(cmd_tx);
        }
        if let WorkerSlot::Active(ref tx) = *worker {
            let _ = tx.send(cmd);
        }
    }

    fn send_if_active(&self, cmd: MountCmd) -> bool {
        let guard = self.worker.lock().unwrap();
        if let WorkerSlot::Active(ref tx) = *guard {
            let _ = tx.send(cmd);
            true
        } else {
            false
        }
    }

    fn request_reconnect_if_enabled(&self) {
        if self.shared.is_enabled() {
            let _ = self.send_if_active(MountCmd::Reconnect);
        }
    }

    /// Installs or clears an optional platform TCP socket connector (e.g. Android/iOS Wi-Fi socket).
    pub fn set_tcp_connector(&self, connector: Option<TcpConnector>) {
        *self.shared.connector.lock().unwrap() = connector;
        self.request_reconnect_if_enabled();
    }

    /// Installs or clears an optional platform UDP socket connector (e.g. Android/iOS Wi-Fi socket).
    pub fn set_udp_connector(&self, connector: Option<UdpConnector>) {
        *self.shared.udp_connector.lock().unwrap() = connector;
        self.request_reconnect_if_enabled();
    }

    /// Installs or clears an optional platform serial transport connector (e.g. Android USB serial).
    pub fn set_serial_connector(&self, connector: Option<SerialConnector>) {
        *self.shared.serial_connector.lock().unwrap() = connector;
        self.request_reconnect_if_enabled();
    }

    /// Enables or updates motorized mount control, or disables and disconnects when `None`.
    pub fn configure(&self, config: Option<MountConfig>) {
        let mut slot = self.shared.manual_slew.lock().unwrap();
        if self.shared.cancel_signal.is_shutdown_requested() {
            return;
        }
        if let Some(ref cfg) = config {
            let same_ep = slot
                .active_config
                .as_ref()
                .is_some_and(|prev| prev.same_endpoint(cfg));
            let was_enabled = self.shared.enabled.swap(true, Ordering::SeqCst);
            // Preserve active manual slews and in-flight I/O across same-endpoint live updates (e.g. GEM flip).
            if !same_ep {
                slot.stop();
                slot.ui_target = None;
                slot.active_config = Some(cfg.clone());
                if was_enabled {
                    self.shared.cancel_signal.bump_config_gen();
                }
            }
            self.send_or_spawn(MountCmd::Configure(config));
        } else {
            self.shared.reset_disabled_state_locked(&mut slot);
            let _ = self.send_if_active(MountCmd::Configure(None));
        }
    }

    /// Returns `true` when motorized mount control is configured and enabled.
    pub fn is_enabled(&self) -> bool {
        self.shared.is_enabled()
    }

    /// Returns the mount's live J2000 pointing estimate while slewing or settling prior to the
    /// first post-stop plate solve, or `None` when stationary, solved, or disabled.
    pub fn active_estimate_j2000(&self) -> Option<(f64, f64)> {
        if !self.shared.is_enabled() {
            return None;
        }
        let f = self.shared.fence.lock().unwrap();
        (f.slew_epoch != f.last_solved_epoch)
            .then_some(f.estimated_j2000)
            .flatten()
    }

    /// Returns `true` strictly while the mount's physical motors are slewing.
    pub fn is_physically_slewing(&self) -> bool {
        self.shared.is_physically_slewing()
    }

    /// Returns `true` across an active motorized GoTo and closed-loop centering sequence.
    pub fn is_goto_active(&self) -> bool {
        self.shared.is_enabled() && self.shared.goto_active.load(Ordering::Acquire)
    }

    /// Returns the active motorized GoTo target `(ra_j2000, dec_j2000)` in degrees, or `None`
    /// when no GoTo/auto-centering target is active or mount control is disabled.
    pub fn active_target_j2000(&self) -> Option<(f64, f64)> {
        if !self.shared.is_enabled() {
            return None;
        }
        self.shared
            .manual_slew
            .lock()
            .unwrap()
            .ui_target
            .map(|(coords, _)| coords)
    }

    /// Returns `true` while an abort request is queued and awaiting controller processing.
    pub fn is_abort_pending(&self) -> bool {
        self.shared.abort_flag.load(Ordering::Acquire)
    }

    /// Evaluates whether a captured camera frame overlapped active or recently stopped mount motion,
    /// returning `(should_drop, slew_epoch)`.
    pub fn frame_fence(&self, img_timestamp: SystemTime, exposure_us: i32) -> (bool, u64) {
        if !self.shared.is_enabled() {
            return (false, 0);
        }
        let f = self.shared.fence.lock().unwrap();
        if f.physically_slewing {
            return (true, f.slew_epoch);
        }
        if let Some(t_stop) = f.last_slew_stop {
            let half_exp = Duration::from_micros((exposure_us.max(0) as u64) / 2);
            let lookback = half_exp + FRAME_FENCE_MARGIN;
            let overlapped = img_timestamp
                .checked_sub(lookback)
                .is_none_or(|t_start| t_start < t_stop);
            if overlapped {
                return (true, f.slew_epoch);
            }
        }
        (false, f.slew_epoch)
    }

    fn enqueue_cmd(
        &self,
        mark_slew: bool,
        goto_active: Option<bool>,
        make_cmd: impl FnOnce(u64) -> MountCmd,
    ) {
        if !self.shared.is_enabled() {
            return;
        }
        let mut slot = self.shared.manual_slew.lock().unwrap();
        if !self.shared.is_enabled() {
            return;
        }
        let seq = self.shared.cmd_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let cmd = make_cmd(seq);
        match &cmd {
            MountCmd::GoTo {
                ra_j2000,
                dec_j2000,
                ..
            } => slot.ui_target = Some(((*ra_j2000, *dec_j2000), seq)),
            MountCmd::SetTracking { enabled: true, .. } => {}
            _ => slot.ui_target = None,
        }
        self.shared.set_target_lock_armed(false);
        if mark_slew {
            self.shared.mark_slew_started();
        }
        if let Some(active) = goto_active {
            self.shared.goto_active.store(active, Ordering::Release);
        }
        let _ = self.send_if_active(cmd);
    }

    /// Initiates a motorized GoTo to J2000 `(ra_j2000, dec_j2000)` in degrees at sidereal rate.
    pub fn goto(&self, ra_j2000: f64, dec_j2000: f64) {
        self.goto_with_rate(ra_j2000, dec_j2000, TrackingRate::Sidereal);
    }

    /// Initiates a motorized GoTo to J2000 `(ra_j2000, dec_j2000)` in degrees with `rate`.
    pub fn goto_with_rate(&self, ra_j2000: f64, dec_j2000: f64, rate: TrackingRate) {
        self.enqueue_cmd(true, Some(true), |seq| MountCmd::GoTo {
            ra_j2000,
            dec_j2000,
            rate,
            seq,
        });
    }

    /// Disarms auto-centering and halts any active GoTo/centering slew without interrupting
    /// Zero-Position homing or manual slewing.
    pub fn clear_target(&self) {
        self.enqueue_cmd(false, Some(false), |seq| MountCmd::ClearTarget { seq });
    }

    /// Initiates a 2-step alignment calibration probe for Class B mounts.
    pub fn calibrate(&self) {
        self.enqueue_cmd(false, None, |seq| MountCmd::Calibrate { seq });
    }

    /// Starts or stops sidereal tracking (auto-calibrating uncalibrated Class B mounts after an initial solve).
    pub fn set_tracking(&self, enabled: bool) {
        self.enqueue_cmd(false, None, |seq| MountCmd::SetTracking { enabled, seq });
    }

    /// Registers the mount's current physical orientation as its Zero / Home Position.
    pub fn set_zero_position(&self) {
        self.enqueue_cmd(false, None, |seq| MountCmd::SetZeroPosition { seq });
    }

    /// Slews the mount back to its stored Zero / Home Position.
    pub fn goto_zero_position(&self) {
        self.enqueue_cmd(true, Some(false), |seq| MountCmd::ZeroSlew {
            action: ZeroAction::Goto,
            seq,
        });
    }

    /// Initiates a hardware home-sensor search to locate mechanical Zero / Home Position.
    pub fn search_zero_position(&self) {
        self.enqueue_cmd(true, Some(false), |seq| MountCmd::ZeroSlew {
            action: ZeroAction::Search,
            seq,
        });
    }

    /// Commands continuous directional manual slewing (`axis*_dir` in `-1..=1`, `speed` in `1..=9`),
    /// renewing the dead-man watchdog when called periodically; `(0, 0, _)` or `speed == 0` stops motion.
    pub fn manual_slew(&self, axis1_dir: i8, axis2_dir: i8, speed: u8) {
        if !self.shared.is_enabled() || !self.shared.connected.load(Ordering::Acquire) {
            return;
        }
        let goal = ManualSlewGoal::new(axis1_dir, axis2_dir, speed);
        if !goal.is_active() {
            self.stop_manual_slew();
            return;
        }

        let mut slot = self.shared.manual_slew.lock().unwrap();
        if !self.shared.is_enabled() || !self.shared.connected.load(Ordering::Acquire) {
            return;
        }
        let was_active = slot.goal.is_active();
        let changed = slot.goal != goal;
        slot.goal = goal;
        slot.expires_at = Some(Instant::now() + self.shared.manual_deadman_timeout);
        if !was_active {
            let seq = self.shared.cmd_seq.fetch_add(1, Ordering::SeqCst) + 1;
            slot.pending_start_seq = Some(seq);
            self.shared.set_target_lock_armed(false);
            self.shared.goto_active.store(false, Ordering::Release);
            self.shared.mark_slew_started();
        }
        if changed {
            let _ = self.send_if_active(MountCmd::Wake);
        }
    }

    /// Immediately requests stopping any active manual directional slew.
    pub fn stop_manual_slew(&self) {
        if self.shared.clear_manual_slew_slot() {
            let _ = self.send_if_active(MountCmd::Wake);
        }
    }

    /// Requests an immediate halt of all active mount motion. Safe to call from any thread.
    pub fn abort(&self) {
        if !self.shared.is_enabled() {
            return;
        }
        let mut slot = self.shared.manual_slew.lock().unwrap();
        if !self.shared.is_enabled() {
            return;
        }
        slot.stop();
        slot.pending_start_seq = None;
        self.shared.cmd_seq.fetch_add(1, Ordering::SeqCst);
        self.shared.set_target_lock_armed(false);
        self.shared.goto_active.store(false, Ordering::Release);
        self.shared.abort_flag.store(true, Ordering::SeqCst);
        let _ = self.send_if_active(MountCmd::Wake);
    }

    /// Aborts active motion (or pending reconnect auto-centering) if enabled and no abort is pending.
    pub fn abort_if_active(&self) {
        if self.is_enabled()
            && !self.is_abort_pending()
            && (self.is_goto_active()
                || self.is_physically_slewing()
                || self.shared.is_target_lock_armed())
        {
            self.abort();
        }
    }

    /// Delivers a verified plate solve carrying both the aligned eyepiece coordinate
    /// `ep_j2000` and raw camera optical center `center_j2000` (J2000 degrees).
    pub fn on_solved_with_center(
        &self,
        ep_j2000: (f64, f64),
        center_j2000: (f64, f64),
        epoch: u64,
    ) {
        if !self.shared.is_enabled() {
            return;
        }
        {
            let mut f = self.shared.fence.lock().unwrap();
            if epoch == f.slew_epoch {
                f.last_solved_epoch = epoch;
            }
        }
        if !self.shared.wants_solve.load(Ordering::Acquire) {
            return;
        }
        let _ = self.send_if_active(MountCmd::Solved {
            ep_j2000,
            center_j2000,
            epoch,
        });
    }

    /// Refreshes boresight offset and re-anchors active auto-centering after `target_pixel` changes.
    pub fn notify_target_pixel_changed(&self) {
        if !self.shared.is_enabled() {
            return;
        }
        if self.shared.connected.load(Ordering::Acquire) {
            self.shared.set_wants_solve(true);
        }
        let _ = self.send_if_active(MountCmd::TargetPixelChanged);
    }

    /// Updates observer latitude/longitude (degrees, East positive) for slew limits,
    /// GPS-unlocked seeding, and Class B site/GEM modeling.
    pub fn set_site_location(&self, lat: Option<f64>, lon: Option<f64>) {
        if lat.is_some() {
            self.shared.site_lat.store(lat, Ordering::Relaxed);
        }
        if lon.is_some() {
            self.shared.site_lon.store(lon, Ordering::Relaxed);
        }
    }

    /// Sets minimum and maximum target altitude limits (degrees, `-90..=90`) for automated GoTo commands.
    pub fn set_slew_limits(&self, min_altitude_deg: f64, max_altitude_deg: f64) {
        // Check finiteness before clamping: Rust's `f64::NAN.clamp(-90.0, 90.0)` returns `-90.0`.
        if !min_altitude_deg.is_finite() || !max_altitude_deg.is_finite() {
            return;
        }
        let min_alt = min_altitude_deg.clamp(-90.0, 90.0);
        let max_alt = max_altitude_deg.clamp(-90.0, 90.0);
        if min_alt <= max_alt {
            *self.shared.slew_limits.lock().unwrap() = (min_alt, max_alt);
        }
    }

    /// Returns the currently configured `(min_altitude_deg, max_altitude_deg)` GoTo slew limits.
    pub fn slew_limits(&self) -> (f64, f64) {
        self.shared.slew_limits()
    }

    /// Updates the expected single-solve integration window (ms) so calibration solve timeouts adapt to exposure/stacking.
    pub fn set_expected_solve_window_ms(&self, ms: u64) {
        if self.shared.expected_solve_window_ms.load(Ordering::Relaxed) != ms {
            self.shared
                .expected_solve_window_ms
                .store(ms, Ordering::Relaxed);
        }
    }

    /// Atomically returns a snapshot of mount UI telemetry and its monotonic revision number.
    pub fn telemetry_with_seq(&self) -> (MountTelemetry, u64) {
        let guard = self.shared.telemetry.lock().unwrap();
        (guard.0.clone(), guard.1)
    }

    /// Signals the background mount worker (if active) to abort any active slew and exit without blocking.
    pub fn shutdown(&self) {
        if self.shared.cancel_signal.request_shutdown() {
            return;
        }
        {
            let mut slot = self.shared.manual_slew.lock().unwrap();
            self.shared.reset_disabled_state_locked(&mut slot);
        }
        let prev = replace(&mut *self.worker.lock().unwrap(), WorkerSlot::ShutDown);
        match prev {
            WorkerSlot::Active(tx) => {
                let _ = tx.send(MountCmd::Shutdown);
            }
            WorkerSlot::Dormant { .. } | WorkerSlot::ShutDown => {
                self.shared.mark_exited();
            }
        }
    }

    /// Waits up to `timeout` for the background mount worker to drop its driver/socket and exit.
    pub fn wait_until_exited(&self, timeout: Duration) -> bool {
        self.shared.wait_lifecycle(timeout, |st| st.exited)
    }

    /// Signals shutdown and waits up to `timeout` for the mount worker to close its socket and exit.
    pub fn shutdown_and_wait(&self, timeout: Duration) -> bool {
        self.shutdown();
        self.wait_until_exited(timeout)
    }

    /// Marks the mount connection for background suspension and cancels in-flight I/O.
    /// Returns a non-zero suspend epoch when enabled, or `0` when disabled/exited.
    pub fn begin_suspend(&self) -> u64 {
        let epoch = {
            let mut st = self.shared.lifecycle.lock().unwrap();
            if st.exited {
                return 0;
            }
            st.suspend_desired = true;
            st.suspend_epoch = st.suspend_epoch.wrapping_add(1).max(1);
            self.shared.cancel_signal.set_suspend_desired(true);
            st.suspend_epoch
        };
        if !self.send_if_active(MountCmd::Suspend(epoch)) {
            self.shared.mark_suspended(epoch);
        }
        if self.shared.is_enabled() { epoch } else { 0 }
    }

    /// Waits up to `timeout` for the mount controller to halt active motion/host tracking and close its socket.
    pub fn wait_until_suspended(&self, epoch: u64, timeout: Duration) -> bool {
        if epoch == 0 {
            return true;
        }
        self.shared.wait_lifecycle(timeout, |st| {
            st.suspended_epoch >= epoch || st.exited || !st.suspend_desired
        })
    }

    /// Resumes mount connectivity after foregrounding and wakes any pending suspend wait.
    pub fn resume_connection(&self) {
        {
            let mut st = self.shared.lifecycle.lock().unwrap();
            if !st.suspend_desired {
                return;
            }
            st.suspend_desired = false;
            st.suspend_epoch = st.suspend_epoch.wrapping_add(1).max(1);
            self.shared.cancel_signal.set_suspend_desired(false);
            self.shared.lifecycle_cv.notify_all();
        }
        let _ = self.send_if_active(MountCmd::Resume);
    }

    #[cfg(test)]
    pub(super) fn on_solved(&self, ra_j2000: f64, dec_j2000: f64, epoch: u64) {
        self.on_solved_with_center((ra_j2000, dec_j2000), (ra_j2000, dec_j2000), epoch);
    }

    #[cfg(test)]
    pub(super) fn is_worker_spawned(&self) -> bool {
        matches!(*self.worker.lock().unwrap(), WorkerSlot::Active(_))
    }

    #[cfg(test)]
    pub(super) fn telemetry(&self) -> MountTelemetry {
        self.shared.telemetry()
    }

    #[cfg(test)]
    pub(super) fn slew_epoch(&self) -> u64 {
        self.shared.slew_epoch()
    }

    #[cfg(test)]
    pub(super) fn wants_solve(&self) -> bool {
        self.shared.wants_solve()
    }

    #[cfg(test)]
    pub(super) fn is_target_lock_armed(&self) -> bool {
        self.shared.is_target_lock_armed()
    }

    #[cfg(test)]
    pub(super) fn mark_slew_started(&self) -> u64 {
        self.shared.mark_slew_started()
    }
}

impl MountShared {
    pub(super) fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub(super) fn is_physically_slewing(&self) -> bool {
        self.is_enabled() && self.fence.lock().unwrap().physically_slewing
    }

    pub(super) fn slew_limits(&self) -> (f64, f64) {
        *self.slew_limits.lock().unwrap()
    }

    fn wait_lifecycle(&self, timeout: Duration, done: impl Fn(&LifecycleState) -> bool) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.lifecycle.lock().unwrap();
        while !done(&st) {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (next, res) = self.lifecycle_cv.wait_timeout(st, rem).unwrap();
            st = next;
            if res.timed_out() {
                return done(&st);
            }
        }
        true
    }

    fn mark_exited(&self) {
        let mut st = self.lifecycle.lock().unwrap();
        st.exited = true;
        self.lifecycle_cv.notify_all();
    }

    pub(super) fn connectors(
        &self,
    ) -> (
        Option<TcpConnector>,
        Option<UdpConnector>,
        Option<SerialConnector>,
    ) {
        (
            self.connector.lock().unwrap().clone(),
            self.udp_connector.lock().unwrap().clone(),
            self.serial_connector.lock().unwrap().clone(),
        )
    }

    pub(super) fn cancel_token(&self) -> MountCancel {
        MountCancel::from_signal(&self.cancel_signal)
    }

    pub(super) fn is_shutdown_requested(&self) -> bool {
        self.cancel_signal.is_shutdown_requested()
    }

    pub(super) fn is_suspend_desired(&self) -> bool {
        self.cancel_signal.is_suspend_desired()
    }

    pub(super) fn is_suspend_current(&self, epoch: u64) -> bool {
        let st = self.lifecycle.lock().unwrap();
        st.suspend_desired && st.suspend_epoch == epoch
    }

    pub(super) fn mark_suspended(&self, epoch: u64) {
        let mut st = self.lifecycle.lock().unwrap();
        if epoch > st.suspended_epoch {
            st.suspended_epoch = epoch;
        }
        self.lifecycle_cv.notify_all();
    }

    pub(super) fn mark_suspended_current(&self) {
        let mut st = self.lifecycle.lock().unwrap();
        if st.suspend_desired && st.suspend_epoch > st.suspended_epoch {
            st.suspended_epoch = st.suspend_epoch;
        }
        self.lifecycle_cv.notify_all();
    }

    pub(super) fn cmd_seq(&self) -> u64 {
        self.cmd_seq.load(Ordering::Acquire)
    }

    pub(super) fn is_stale_cmd(&self, seq: u64) -> bool {
        !self.is_enabled()
            || self.abort_flag.load(Ordering::Acquire)
            || seq != self.cmd_seq.load(Ordering::Acquire)
    }

    /// Runs `f` while holding the `manual_slew` command-sequence lock if `seq` is still current.
    pub(super) fn with_current_seq(&self, seq: u64, f: impl FnOnce()) -> bool {
        let _slot = self.manual_slew.lock().unwrap();
        if self.is_stale_cmd(seq) {
            return false;
        }
        f();
        true
    }

    /// Synchronizes `slot.ui_target` for `seq` while holding `manual_slew`.
    /// When `expected_prev` is `Some(prev)`, adopts `seq` onto an unchanged `prev` target (even after `take_abort_request()`).
    pub(super) fn sync_ui_target(
        &self,
        seq: u64,
        expected_prev: Option<u64>,
        ui_target: Option<(f64, f64)>,
    ) -> bool {
        let mut slot = self.manual_slew.lock().unwrap();
        let ok = if let Some(prev) = expected_prev {
            self.is_enabled()
                && seq == self.cmd_seq.load(Ordering::Acquire)
                && slot.ui_target.is_some_and(|(_, s)| s == prev)
        } else {
            !self.is_stale_cmd(seq)
        };
        if ok {
            slot.ui_target = ui_target.map(|coords| (coords, seq));
        } else if (ui_target.is_none() || expected_prev.is_some())
            && slot.ui_target.is_some_and(|(_, s)| s <= seq)
        {
            slot.ui_target = None;
        }
        ok
    }

    pub(super) fn manual_slew_wait(&self, now: Instant) -> Duration {
        self.manual_slew
            .lock()
            .unwrap()
            .expires_at
            .map_or(Duration::ZERO, |exp| exp.saturating_duration_since(now))
    }

    pub(super) fn poll_manual_slew_slot(
        &self,
        now: Instant,
    ) -> (ManualSlewGoal, bool, Option<u64>) {
        let mut slot = self.manual_slew.lock().unwrap();
        let expired = slot.goal.is_active() && slot.expires_at.is_some_and(|exp| now >= exp);
        if expired {
            slot.stop();
        }
        (slot.goal, expired, slot.pending_start_seq.take())
    }

    pub(super) fn clear_manual_slew_slot(&self) -> bool {
        self.manual_slew.lock().unwrap().stop()
    }

    pub(super) fn take_abort_request(&self) -> bool {
        self.abort_flag.swap(false, Ordering::SeqCst)
    }

    pub(super) fn set_connected(&self, connected: bool) {
        self.connected.store(connected, Ordering::Release);
    }

    pub(super) fn set_goto_active(&self, active: bool) {
        self.goto_active.store(active, Ordering::Release);
    }

    fn resolve_tracking_state(&self, state: MountUiState) -> MountUiState {
        match (state, self.is_target_lock_armed()) {
            (MountUiState::Tracking, true) => MountUiState::AutoCentering,
            (MountUiState::AutoCentering, false) => MountUiState::Tracking,
            _ => state,
        }
    }

    pub(super) fn is_target_lock_armed(&self) -> bool {
        self.target_lock_armed.load(Ordering::Acquire)
    }

    pub(super) fn set_target_lock_armed(&self, armed: bool) {
        self.target_lock_armed.store(armed, Ordering::Release);
        let mut guard = self.telemetry.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let next = self.resolve_tracking_state(guard.0.state);
        if guard.0.state != next {
            guard.0.state = next;
            guard.1 += 1;
        }
    }

    #[cfg(test)]
    pub(super) fn wants_solve(&self) -> bool {
        self.wants_solve.load(Ordering::Acquire)
    }

    pub(super) fn set_wants_solve(&self, wants: bool) {
        self.wants_solve.store(wants, Ordering::Release);
    }

    pub(super) fn expected_solve_window_ms(&self) -> u64 {
        self.expected_solve_window_ms.load(Ordering::Relaxed)
    }

    fn reset_disabled_state_locked(&self, slot: &mut ManualSlewSlot) {
        slot.reset_all();
        self.enabled.store(false, Ordering::SeqCst);
        self.connected.store(false, Ordering::SeqCst);
        self.cancel_signal.bump_config_gen();
        self.cmd_seq.fetch_add(1, Ordering::SeqCst);
        self.target_lock_armed.store(false, Ordering::SeqCst);
        self.goto_active.store(false, Ordering::SeqCst);
        self.wants_solve.store(false, Ordering::SeqCst);
        self.abort_flag.store(false, Ordering::SeqCst);
        self.clear_slewing_and_estimate(false);
        self.reset_telemetry_disabled();
    }

    pub(super) fn set_estimated_j2000(&self, pos: Option<(f64, f64)>) {
        self.fence.lock().unwrap().estimated_j2000 = pos;
    }

    pub(super) fn clear_slewing_and_estimate(&self, record_stop: bool) {
        self.fence.lock().unwrap().stop_slew(record_stop, true);
    }

    pub(super) fn slew_epoch(&self) -> u64 {
        self.fence.lock().unwrap().slew_epoch
    }

    pub(super) fn telemetry(&self) -> MountTelemetry {
        self.telemetry.lock().unwrap().0.clone()
    }

    pub(super) fn site_location(&self) -> Option<(f64, f64)> {
        Some((
            self.site_lat.load(Ordering::Relaxed)?,
            self.site_lon.load(Ordering::Relaxed)?,
        ))
    }

    pub(super) fn reset_telemetry_disabled(&self) {
        let mut guard = self.telemetry.lock().unwrap();
        guard.0 = MountTelemetry {
            notice_seq: guard.0.notice_seq,
            ..MountTelemetry::default()
        };
        guard.1 += 1;
    }

    pub(super) fn set_connected_model(
        &self,
        model: Option<String>,
        goto_ready: bool,
        can_goto_zero: bool,
        can_search_zero: bool,
        can_set_zero: bool,
    ) {
        let mut guard = self.telemetry.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        guard.0.model = model;
        guard.0.goto_ready = goto_ready;
        guard.0.can_goto_zero = can_goto_zero;
        guard.0.can_search_zero = can_search_zero;
        guard.0.can_set_zero = can_set_zero;
        guard.1 += 1;
    }

    pub(super) fn clear_connected_model(&self) {
        self.set_connected_model(None, false, false, false, false);
    }

    pub(super) fn set_goto_ready(&self, goto_ready: bool) {
        let mut guard = self.telemetry.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) || guard.0.goto_ready == goto_ready {
            return;
        }
        guard.0.goto_ready = goto_ready;
        guard.1 += 1;
    }

    pub(super) fn set_state_and_notice(&self, state: MountUiState, notice: Option<MountNotice>) {
        let mut guard = self.telemetry.lock().unwrap();
        if state != MountUiState::Disabled && !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let state = self.resolve_tracking_state(state);
        let bump_notice_seq =
            notice.is_some() && !(state == MountUiState::Reconnecting && guard.0.notice == notice);
        if !bump_notice_seq && guard.0.state == state && guard.0.notice == notice {
            return;
        }
        guard.0.state = state;
        guard.0.notice = notice;
        if bump_notice_seq {
            guard.0.notice_seq = guard.0.notice_seq.wrapping_add(1).max(1);
        }
        guard.1 += 1;
    }

    pub(super) fn update_idle_state(&self, state: MountUiState, clear_notice: bool) {
        let mut guard = self.telemetry.lock().unwrap();
        if state != MountUiState::Disabled && !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let state = self.resolve_tracking_state(state);
        let next_notice = if clear_notice { None } else { guard.0.notice };
        if guard.0.state == state && guard.0.notice == next_notice {
            return;
        }
        guard.0.state = state;
        guard.0.notice = next_notice;
        guard.1 += 1;
    }

    pub(super) fn mark_slew_started(&self) -> u64 {
        self.fence.lock().unwrap().start_slew()
    }

    pub(super) fn clear_slewing(&self, record_stop: bool) -> u64 {
        self.fence.lock().unwrap().stop_slew(record_stop, false)
    }
}
