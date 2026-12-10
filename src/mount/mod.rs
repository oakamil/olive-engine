// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Wireless motorized telescope mount control and closed-loop astrometric GoTo.
//!
//! Runs a single blocking `std::thread` controller (`MountController`) over a
//! small synchronous `MountDriver` trait. Keeping the mount loop off Tokio
//! avoids cancelling half-duplex TCP/UDP exchanges mid-flight and keeps aborts
//! serialized on the same socket.

mod celestron_aux;
mod ioptron;
mod kinematic;
mod sky_model;
mod skywatcher;

use std::io::{Error, ErrorKind, Read, Result as IoResult};
use std::net::{Shutdown, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use chrono::Utc;
use clap::ValueEnum;
#[cfg(unix)]
use libc::{EINPROGRESS, EINTR, POLLERR, POLLHUP, POLLNVAL, POLLOUT, c_int, poll, pollfd};
use log::{debug, info, warn};
use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};
use socket2::{Domain, Protocol, Socket, Type};
use starfield::time::Timescale;

use crate::engine::calculate_alt_az;
use crate::telescope_server::{AtomicOptionF64, precess_coordinates};
use celestron_aux::CelestronAuxMount;
use ioptron::IoptronMount;
use kinematic::KinematicMount;
use sky_model::{GimbalSkyModel, rotation_between_unit_vecs, sph_to_unit_vec, unit_vec_to_sph_deg};
use skywatcher::SkyWatcherMount;

const GOTO_CENTERING_TOLERANCE_DEG: f64 = 1.0 / 60.0;
const BG_SYNC_TOLERANCE_DEG: f64 = 3.0 / 60.0;
const TARGET_LOCK_DRIFT_THRESHOLD_DEG: f64 = 3.0 / 60.0;
const TARGET_LOCK_MAX_DRIFT_DEG: f64 = 2.0; // Disarm Target Lock on >2° manual clutch move
const TARGET_LOCK_CONFIRM_SOLVES: u8 = 3;
const TARGET_LOCK_MIN_RECENTER_INTERVAL: Duration = Duration::from_secs(10);
const HOMING_START_GRACE: Duration = Duration::from_millis(1_500);
const HOMING_AT_ZERO_CONFIRM_POLLS: u8 = 2;
const HOMING_NONZERO_STOP_POLLS: u8 = 8;
const SYNC_READBACK_MAX_ERROR_DEG: f64 = 0.25;
const MAX_CENTERING_PASSES: u8 = 5;
const CENTERING_STALL_GUARD_MIN_PASS: u8 = 2;
const CENTERING_MIN_PROGRESS_RATIO: f64 = 0.85;
const CLASS_A_MAX_OFFSET_CENTER_DEG: f64 = 30.0;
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
const PASSIVE_CAL_MIN_INTERVAL: Duration = Duration::from_secs(1);
const PASSIVE_CAL_MIN_SKY_SEP_DEG: f64 = 2.0;
const POLE_SINGULARITY_SKIP_DEG: f64 = 88.0;
const FRAME_FENCE_MARGIN: Duration = Duration::from_millis(250);
const J2000_EPOCH: f64 = 2000.0;
const J2000_JULIAN_DATE: f64 = 2_451_545.0;
const DAYS_PER_JULIAN_YEAR: f64 = 365.25;
/// Maximum resolved addresses attempted per mount connect / reconnect cycle.
pub const MAX_RESOLVE_ADDRS: usize = 2;
/// Unified 3.0 s TCP connect timeout shared across desktop and mobile mount connectors.
pub const MOUNT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const MOUNT_CONNECT_POLL_SLICE: Duration = Duration::from_millis(150);
/// Unified 3.0 s total I/O budget across all mount protocols (matches SkySafari's default).
const MOUNT_IO_TIMEOUT: Duration = Duration::from_secs(3);
/// Per-attempt timeout for retryable half-duplex AUX exchanges (`6 × 500 ms = 3.0 s`),
/// cancel-check read slice for TCP/UDP waits, and single-attempt bounded `abort()` (`<= 1.0 s`).
const MOUNT_IO_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(500);
const MOUNT_IO_MAX_ATTEMPTS: usize =
    (MOUNT_IO_TIMEOUT.as_millis() / MOUNT_IO_ATTEMPT_TIMEOUT.as_millis()) as usize;
const RECONNECT_BACKOFF_MAX: Duration = Duration::from_secs(15);
const RECONNECT_BACKOFF_MAX_SHIFT: u32 = 4;
const TCP_DRAIN_MAX_CHUNKS: usize = 16;
const TCP_DRAIN_BUF_SIZE: usize = 256;
const SUSPENDED_MOUNT_NOTICE: &str = "Mount paused in background";

/// Grace period for `MountHandle::shutdown_and_wait()` to abort motion and close sockets cleanly.
pub const MOUNT_SHUTDOWN_GRACE: Duration = Duration::from_millis(1_500);

/// Minimum manual directional slew speed index (1x sidereal).
pub const MANUAL_SLEW_MIN_SPEED: u8 = 1;
/// Maximum manual directional slew speed index (max slew speed).
pub const MANUAL_SLEW_MAX_SPEED: u8 = 9;

#[derive(Default)]
struct CancelSignal {
    shutdown_requested: AtomicBool,
    suspend_desired: AtomicBool,
    config_gen: AtomicU64,
}

/// Lightweight, lock-free cancellation token checked during mount connects and blocking I/O.
#[derive(Clone, Default)]
pub struct MountCancel(Option<(Arc<CancelSignal>, u64)>);

impl MountCancel {
    /// Returns a token that never cancels (used for bounded `abort()` and unit tests).
    pub fn never() -> Self {
        Self(None)
    }

    fn from_signal(signal: &Arc<CancelSignal>) -> Self {
        let expected_gen = signal.config_gen.load(Ordering::Acquire);
        Self(Some((signal.clone(), expected_gen)))
    }

    /// Returns `true` when mount shutdown, background suspend, or disable/reconfigure cancelled this operation.
    pub fn is_cancelled(&self) -> bool {
        let Some((signal, expected_gen)) = &self.0 else {
            return false;
        };
        signal.shutdown_requested.load(Ordering::Acquire)
            || signal.suspend_desired.load(Ordering::Acquire)
            || signal.config_gen.load(Ordering::Acquire) != *expected_gen
    }
}

/// Optional platform TCP socket factory (e.g. Android `ConnectivityManager` or iOS `en0` Wi-Fi socket).
pub type TcpConnector = Arc<dyn Fn(&str, u16, &MountCancel) -> IoResult<TcpStream> + Send + Sync>;

/// Optional platform UDP socket factory (e.g. Android `TRANSPORT_WIFI` or iOS `en0` bound socket).
/// Returned `UdpSocket`s must already be `connect`ed to `(host, port)`.
pub type UdpConnector = Arc<dyn Fn(&str, u16) -> IoResult<UdpSocket> + Send + Sync>;

/// Supported wireless mount protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
pub enum MountProtocol {
    /// Class A: iOptron V2.5 & V3.10 over Wi-Fi TCP (default port 8899).
    #[default]
    Ioptron,
    /// Class B: Sky-Watcher SynScan Wi-Fi Motor Controller over UDP (default port 11880).
    #[value(name = "skywatcher", alias = "synscan")]
    SkyWatcher,
    /// Class B: Celestron NexStar AUX Wi-Fi Motor Controller over TCP (default port 2000).
    #[value(name = "celestron", alias = "celestron-aux", alias = "nexstar")]
    CelestronAux,
}

impl MountProtocol {
    /// Parses a canonical wire/UI mount protocol identifier (case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ioptron" => Some(MountProtocol::Ioptron),
            "celestron" => Some(MountProtocol::CelestronAux),
            "skywatcher" => Some(MountProtocol::SkyWatcher),
            _ => None,
        }
    }

    /// Returns the default network port for this mount protocol.
    pub fn default_port(self) -> u16 {
        match self {
            MountProtocol::Ioptron => 8899,
            MountProtocol::SkyWatcher => 11880,
            MountProtocol::CelestronAux => 2000,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Runtime configuration for motorized mount control.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountConfig {
    pub protocol: MountProtocol,
    pub host: String,
    pub port: u16,
    /// When `true` (default), automatically re-centers the GoTo target if it drifts while tracking.
    #[serde(default = "default_true")]
    pub keep_target_centered: bool,
    /// When `true` (default), enforces counterweight-down pier-side meridian flips on GoTo
    /// and a `+10°` past-meridian tracking safety halt for Class B German Equatorial mounts.
    #[serde(default = "default_true")]
    pub gem_meridian_flip: bool,
}

impl MountConfig {
    /// Convenience constructor for an iOptron Wi-Fi mount (`TCP 8899`).
    pub fn ioptron(host: impl Into<String>, port: u16) -> Self {
        Self::new(MountProtocol::Ioptron, host, port)
    }

    /// Convenience constructor for a Sky-Watcher SynScan Wi-Fi mount (`UDP 11880`).
    pub fn skywatcher(host: impl Into<String>, port: u16) -> Self {
        Self::new(MountProtocol::SkyWatcher, host, port)
    }

    /// Convenience constructor for a Celestron NexStar AUX Wi-Fi mount (`TCP 2000`).
    pub fn celestron_aux(host: impl Into<String>, port: u16) -> Self {
        Self::new(MountProtocol::CelestronAux, host, port)
    }

    /// Constructs a mount config with Target Lock (`keep_target_centered`) and GEM meridian safety enabled.
    pub fn new(protocol: MountProtocol, host: impl Into<String>, port: u16) -> Self {
        Self {
            protocol,
            host: host.into(),
            port,
            keep_target_centered: true,
            gem_meridian_flip: true,
        }
    }
}

/// High-level mount state published in [`crate::engine::EngineStateData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MountUiState {
    #[default]
    Disabled,
    Connecting,
    Connected,
    NeedsCalibration,
    Calibrating,
    AtZero,
    Parked,
    Slewing,
    Centering,
    Tracking,
    TrackingNoSolve,
    Reconnecting,
}

/// Snapshot of mount telemetry exposed to the UI and engine state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountTelemetry {
    pub state: MountUiState,
    pub model: Option<String>,
    pub notice: Option<String>,
    /// `true` when the mount is ready to accept GoTo commands (always `true` when connected
    /// for Class A mounts; `true` after the first stationary plate solve for Class B mounts).
    pub goto_ready: bool,
    /// `true` when the connected mount supports Go to Zero Position (`:MH#`).
    pub can_goto_zero: bool,
    /// `true` when the connected mount has mechanical home sensors supporting Search Zero (`:MSH#`).
    pub can_search_zero: bool,
    /// `true` when the connected mount supports manually setting Zero Position (`:SZP#`).
    pub can_set_zero: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SafetyEvent {
    /// Tracking safety limit (+10° GEM meridian); coarse closed-loop centering may still recover.
    Tracking(&'static str),
    /// Active slew/flip fault (e.g. stalled multi-leg flip); aborts the GoTo immediately without centering.
    Slew(&'static str),
}

impl SafetyEvent {
    fn message(self) -> &'static str {
        match self {
            SafetyEvent::Tracking(m) | SafetyEvent::Slew(m) => m,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MountRawStatus {
    is_slewing: bool,
    is_tracking: bool,
    is_parked: bool,
    at_zero: bool,
    gps_locked: bool,
    ra_jnow_deg: f64,
    dec_jnow_deg: f64,
    safety_notice: Option<SafetyEvent>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SyncRejection {
    offset_deg: f64,
    readback_jnow: (f64, f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartTrackingOutcome {
    Started,
    Refused,
    SafetyHalt(&'static str),
}

impl MountRawStatus {
    fn ui_state(&self) -> MountUiState {
        if self.is_slewing {
            MountUiState::Slewing
        } else if self.is_parked {
            MountUiState::Parked
        } else if self.at_zero {
            MountUiState::AtZero
        } else if self.is_tracking {
            MountUiState::Tracking
        } else {
            MountUiState::Connected
        }
    }

    fn effective_ui_state(&self, goto_ready: bool) -> MountUiState {
        if !goto_ready && !self.is_slewing {
            MountUiState::NeedsCalibration
        } else {
            self.ui_state()
        }
    }

    fn is_actively_tracking_sky(&self) -> bool {
        self.is_tracking && !self.is_slewing && !self.is_parked && !self.at_zero
    }
}

trait MountDriver: Send {
    fn model_name(&self) -> &str;
    fn is_alt_az(&self) -> bool;
    /// Returns `true` when the mount has a complete alignment/sky model.
    /// Class A mounts return `true` unconditionally; Class B mounts return `true` once fitted.
    fn is_calibrated(&self) -> bool {
        true
    }
    /// Returns `true` when the mount can accept a GoTo command.
    /// Class A mounts return `true` unconditionally; Class B mounts return `true` once at least
    /// one stationary plate solve has been recorded (auto-calibrating on the first GoTo).
    fn is_goto_ready(&self) -> bool {
        true
    }
    /// Returns `true` for Class B mounts whose tracking is host-driven (halted on disconnect;
    /// syncs without hardware tracking active).
    fn requires_host_tracking(&self) -> bool {
        false
    }
    /// Returns `true` if the mount supports Go to Zero Position (`:MH#`).
    fn can_goto_zero(&self) -> bool {
        false
    }
    /// Returns `true` if the mount has home sensors supporting Search Zero Position (`:MSH#`).
    fn can_search_zero(&self) -> bool {
        false
    }
    /// Returns `true` if the mount supports manually setting Zero Position (`:SZP#`).
    fn can_set_zero(&self) -> bool {
        false
    }
    fn set_zero_position(&mut self) -> IoResult<bool> {
        Ok(false)
    }
    fn goto_zero_position(&mut self) -> IoResult<bool> {
        Ok(false)
    }
    fn search_zero_position(&mut self) -> IoResult<bool> {
        Ok(false)
    }
    /// Enables or disables counterweight-down GEM meridian safety for Class B EQ mounts.
    fn set_gem_meridian_flip(&mut self, _enabled: bool) {}
    /// Clears any internal Class B sky-model samples prior to a fresh calibration run.
    fn reset_calibration(&mut self) {}
    /// Extracts a calibrated Class B sky model before an automatic reconnect.
    fn take_saved_sky_model(&mut self) -> Option<GimbalSkyModel> {
        None
    }
    /// Restores a previously calibrated Class B sky model pending 1-solve verification.
    fn restore_sky_model(&mut self, _saved: GimbalSkyModel) {}
    fn poll(&mut self) -> IoResult<MountRawStatus>;
    fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, centering: bool) -> IoResult<bool>;
    /// Syncs the mount to `(ra_deg, dec_deg)` JNow (trusting Class A accept acks on wire and
    /// updating/resetting Class B calibration). Returns `Ok(Err(SyncRejection))` if sync is rejected.
    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>>;
    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome>;
    fn stop_tracking(&mut self) -> IoResult<bool>;
    fn abort(&mut self) -> IoResult<()>;
    fn unpark(&mut self) -> IoResult<bool>;
    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, utc_ms: i64) -> IoResult<()>;
    /// Relative axis slew in radians for Class B mini-calibration.
    fn jog_axes_rad(&mut self, _d_ax1: f64, _d_ax2: f64) -> IoResult<bool> {
        Ok(false)
    }
    /// Commands continuous directional manual slewing (`axis*_dir` in `-1..=1`, `speed` in `1..=9`),
    /// or stops when `(0, 0, _)` or `speed == 0`. Works even before plate solving or calibration.
    fn manual_slew(&mut self, _axis1_dir: i8, _axis2_dir: i8, _speed: u8) -> IoResult<()> {
        Ok(())
    }
}

fn invalid_data(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

/// Standard `Interrupted` I/O error returned when a [`MountCancel`] token aborts an operation.
pub fn cancelled_err() -> Error {
    Error::new(ErrorKind::Interrupted, "Mount operation cancelled")
}

/// Non-blockingly drains unread RX bytes and shuts down a TCP stream so BSD/Darwin/Linux
/// emits a clean TCP `FIN` rather than a `RST` when the socket is dropped.
pub(super) fn close_tcp_cleanly(stream: &mut TcpStream) {
    let _ = stream.set_nonblocking(true);
    let mut discard = [0u8; TCP_DRAIN_BUF_SIZE];
    for _ in 0..TCP_DRAIN_MAX_CHUNKS {
        match stream.read(&mut discard) {
            Ok(0) => break,
            Ok(_) => continue,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let _ = stream.shutdown(Shutdown::Both);
}

/// Connects a pre-configured `socket2::Socket` to `addr` within `timeout`, aborting promptly
/// (within `<= 150 ms`) if `cancel` is triggered. Restores blocking mode before returning `Ok(())`.
#[cfg(unix)]
pub fn connect_socket_cancellable(
    sock: &Socket,
    addr: SocketAddr,
    timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<()> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    sock.set_nonblocking(true)?;
    match sock.connect(&addr.into()) {
        Ok(()) => {
            sock.set_nonblocking(false)?;
            return Ok(());
        }
        Err(e)
            if e.raw_os_error() == Some(EINPROGRESS)
                || e.raw_os_error() == Some(EINTR)
                || e.kind() == ErrorKind::WouldBlock => {}
        Err(e) => return Err(e),
    }

    let deadline = Instant::now() + timeout;
    loop {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(Error::new(
                ErrorKind::TimedOut,
                "Mount TCP connect timed out",
            ));
        }
        let slice = rem.min(MOUNT_CONNECT_POLL_SLICE);
        let timeout_ms = slice.as_millis().clamp(1, i32::MAX as u128) as c_int;
        let mut pfd = pollfd {
            fd: sock.as_raw_fd(),
            events: POLLOUT,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if rc == 0 {
            continue;
        }
        if rc < 0 {
            let err = Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if (pfd.revents & POLLNVAL) != 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Invalid socket fd during TCP connect",
            ));
        }
        if let Some(err) = sock.take_error()? {
            return Err(err);
        }
        if (pfd.revents & POLLERR) != 0 {
            return Err(Error::new(
                ErrorKind::ConnectionRefused,
                "Mount TCP connect failed",
            ));
        }
        if (pfd.revents & POLLOUT) != 0 {
            sock.set_nonblocking(false)?;
            return Ok(());
        }
        if (pfd.revents & POLLHUP) != 0 {
            return Err(Error::new(
                ErrorKind::ConnectionRefused,
                "Mount TCP connect hung up",
            ));
        }
    }
}

/// Connects a pre-configured `socket2::Socket` to `addr` within `timeout`, checking `cancel`.
#[cfg(not(unix))]
pub fn connect_socket_cancellable(
    sock: &Socket,
    addr: SocketAddr,
    timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<()> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    sock.connect_timeout(&addr.into(), timeout)?;
    sock.set_nonblocking(false)?;
    Ok(())
}

/// Default cancellable TCP connector used by `olive-engine` and mobile fallbacks.
pub fn connect_tcp_default(host: &str, port: u16, cancel: &MountCancel) -> IoResult<TcpStream> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    let mut last_err = None;
    for addr in (host, port).to_socket_addrs()?.take(MAX_RESOLVE_ADDRS) {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let attempt = (|| -> IoResult<TcpStream> {
            let sock = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
            connect_socket_cancellable(&sock, addr, MOUNT_CONNECT_TIMEOUT, cancel)?;
            Ok(TcpStream::from(sock))
        })();
        match attempt {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                if cancel.is_cancelled() {
                    return Err(e);
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err
        .unwrap_or_else(|| Error::new(ErrorKind::AddrNotAvailable, "No socket address resolved")))
}

/// Binds a `socket2::Socket` to an ephemeral local port matching `remote`'s family and `connect`s it.
pub fn bind_and_connect_udp(sock: Socket, remote: SocketAddr) -> IoResult<UdpSocket> {
    let bind_addr: SocketAddr = if remote.is_ipv6() {
        ([0u16; 8], 0).into()
    } else {
        ([0u8; 4], 0).into()
    };
    sock.bind(&bind_addr.into())?;
    sock.connect(&remote.into())?;
    Ok(UdpSocket::from(sock))
}

/// Default local UDP socket connector used by `olive-engine` and loopback/test fallbacks.
pub fn connect_udp_default(host: &str, port: u16) -> IoResult<UdpSocket> {
    let mut last_err = None;
    for remote in (host, port).to_socket_addrs()?.take(MAX_RESOLVE_ADDRS) {
        let attempt = Socket::new(
            Domain::for_address(remote),
            Type::DGRAM,
            Some(Protocol::UDP),
        )
        .and_then(|sock| bind_and_connect_udp(sock, remote));
        match attempt {
            Ok(sock) => return Ok(sock),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err
        .unwrap_or_else(|| Error::new(ErrorKind::AddrNotAvailable, "No UDP address resolved")))
}

fn connect_tcp_stream(
    host: &str,
    port: u16,
    connector: Option<&TcpConnector>,
    cancel: &MountCancel,
) -> IoResult<TcpStream> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    let stream = if let Some(connect_fn) = connector {
        connect_fn(host, port, cancel)?
    } else {
        connect_tcp_default(host, port, cancel)?
    };
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(MOUNT_IO_TIMEOUT))?;
    stream.set_write_timeout(Some(MOUNT_IO_TIMEOUT))?;
    Ok(stream)
}

/// Exact 3D great-circle angular separation in degrees (immune to 0h/24h wrap & poles).
fn angular_separation_deg(ra1_deg: f64, dec1_deg: f64, ra2_deg: f64, dec2_deg: f64) -> f64 {
    let v1 = sph_to_unit_vec(ra1_deg.to_radians(), dec1_deg.to_radians());
    let v2 = sph_to_unit_vec(ra2_deg.to_radians(), dec2_deg.to_radians());
    v1.cross(&v2)
        .norm()
        .atan2(v1.dot(&v2).clamp(-1.0, 1.0))
        .to_degrees()
}

/// Transports `pt` by the shortest 3D celestial rotation mapping `from -> to`
/// (`R(u_from -> u_to) * u_pt`). Used for Class A syncless GoTo offsets and
/// preserving off-center `target_pixel` optical-center geometry during slews.
pub(crate) fn transport_sky_coord(
    from_ra_deg: f64,
    from_dec_deg: f64,
    to_ra_deg: f64,
    to_dec_deg: f64,
    pt_ra_deg: f64,
    pt_dec_deg: f64,
) -> (f64, f64) {
    let u_from = sph_to_unit_vec(from_ra_deg.to_radians(), from_dec_deg.to_radians());
    let u_to = sph_to_unit_vec(to_ra_deg.to_radians(), to_dec_deg.to_radians());
    let u_pt = sph_to_unit_vec(pt_ra_deg.to_radians(), pt_dec_deg.to_radians());
    unit_vec_to_sph_deg(rotation_between_unit_vecs(u_from, u_to) * u_pt)
}

fn current_julian_epoch(ts: &Timescale) -> f64 {
    let t = ts.from_datetime(Utc::now());
    J2000_EPOCH + (t.tdb() - J2000_JULIAN_DATE) / DAYS_PER_JULIAN_YEAR
}

fn j2000_to_jnow(ra_deg: f64, dec_deg: f64, ts: &Timescale) -> (f64, f64) {
    precess_coordinates(ra_deg, dec_deg, J2000_EPOCH, current_julian_epoch(ts), ts)
}

fn jnow_to_j2000(ra_deg: f64, dec_deg: f64, ts: &Timescale) -> (f64, f64) {
    precess_coordinates(ra_deg, dec_deg, current_julian_epoch(ts), J2000_EPOCH, ts)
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
        .map(|a| cos_dec.min(a.to_radians().cos().abs()))
        .unwrap_or(cos_dec)
        .max(CALIBRATION_STEP_DEG / CALIBRATION_MAX_AX1_STEP_DEG);
    (CALIBRATION_STEP_DEG / cos_min).clamp(CALIBRATION_STEP_DEG, CALIBRATION_MAX_AX1_STEP_DEG)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroAction {
    Goto,
    Search,
}

impl ZeroAction {
    fn label(self) -> &'static str {
        match self {
            ZeroAction::Goto => "Go to Zero Position",
            ZeroAction::Search => "Search Zero Position",
        }
    }
}

enum MountCmd {
    Configure(Option<MountConfig>),
    Reconnect,
    Suspend(u64),
    Resume,
    GoTo {
        ra_j2000: f64,
        dec_j2000: f64,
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
        ra_j2000: f64,
        dec_j2000: f64,
        epoch: u64,
    },
    TargetPixelChanged,
    Shutdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisconnectMode {
    /// Permanent disable, endpoint change, or shutdown: aborts motion/host-tracking and drops saved model.
    Teardown,
    /// Link lost: preserves calibrated Class B model and active GoTo/Target Lock target, skips abort on dead link, schedules exponential backoff.
    Reconnect,
    /// App backgrounded: preserves calibrated Class B model, aborts active motion/host-tracking, pauses reconnects.
    Suspend,
}

#[derive(Clone, Copy, Debug)]
enum CalStep {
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

#[derive(Clone, Copy, Debug)]
enum CalPostAction {
    TrackInPlace,
    ReturnToInitialAndTrack,
    GoTo(f64, f64, u64),
}

impl CalPostAction {
    fn is_goto_active(self) -> bool {
        !matches!(self, CalPostAction::TrackInPlace)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ManualSlewGoal {
    axis1_dir: i8,
    axis2_dir: i8,
    speed: u8,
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

    fn is_active(self) -> bool {
        self.axis1_dir != 0 || self.axis2_dir != 0
    }
}

#[derive(Default)]
struct ManualSlewSlot {
    goal: ManualSlewGoal,
    expires_at: Option<Instant>,
    /// Sequence bumped by `manual_slew()` on a fresh press, consumed by `sync_manual_slew()`
    /// so a tap-and-release before `sync_manual_slew()` preserves any active GoTo / Target Lock.
    pending_start_seq: Option<u64>,
    endpoint: Option<(MountProtocol, String, u16)>,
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
        deadline: Instant,
    },
}

#[derive(Clone, Copy, Debug)]
struct ControllerTimings {
    poll_interval_slewing: Duration,
    poll_interval_idle: Duration,
    coarse_start_grace: Duration,
    fine_start_grace: Duration,
    homing_start_grace: Duration,
    target_lock_cooldown: Duration,
    reconnect_backoff: Duration,
    min_solve_timeout: Duration,
    max_solve_timeout: Duration,
    manual_deadman_timeout: Duration,
}

impl Default for ControllerTimings {
    fn default() -> Self {
        Self {
            poll_interval_slewing: Duration::from_millis(200),
            poll_interval_idle: Duration::from_millis(500),
            coarse_start_grace: Duration::from_millis(400),
            fine_start_grace: Duration::from_millis(400),
            homing_start_grace: HOMING_START_GRACE,
            target_lock_cooldown: TARGET_LOCK_MIN_RECENTER_INTERVAL,
            reconnect_backoff: Duration::from_secs(2),
            min_solve_timeout: Duration::from_secs(8),
            max_solve_timeout: Duration::from_secs(20),
            manual_deadman_timeout: Duration::from_secs(1),
        }
    }
}

type DriverFactory = Box<
    dyn Fn(
            &MountConfig,
            Option<&TcpConnector>,
            Option<&UdpConnector>,
            &Arc<Timescale>,
            &MountCancel,
        ) -> IoResult<Box<dyn MountDriver>>
        + Send,
>;

fn default_driver_factory(
    cfg: &MountConfig,
    tcp_connector: Option<&TcpConnector>,
    udp_connector: Option<&UdpConnector>,
    timescale: &Arc<Timescale>,
    cancel: &MountCancel,
) -> IoResult<Box<dyn MountDriver>> {
    match cfg.protocol {
        MountProtocol::Ioptron => Ok(Box::new(IoptronMount::connect(
            &cfg.host,
            cfg.port,
            tcp_connector,
            cancel.clone(),
        )?)),
        MountProtocol::SkyWatcher => {
            let raw = SkyWatcherMount::connect(&cfg.host, cfg.port, udp_connector, cancel.clone())?;
            Ok(Box::new(KinematicMount::new(
                raw,
                timescale.clone(),
                cfg.gem_meridian_flip,
            )))
        }
        MountProtocol::CelestronAux => {
            let raw =
                CelestronAuxMount::connect(&cfg.host, cfg.port, tcp_connector, cancel.clone())?;
            Ok(Box::new(KinematicMount::new(
                raw,
                timescale.clone(),
                cfg.gem_meridian_flip,
            )))
        }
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

#[derive(Default)]
struct LifecycleState {
    exited: bool,
    suspend_desired: bool,
    suspend_epoch: u64,
    suspended_epoch: u64,
}

struct ExitGuard {
    handle: Arc<MountHandle>,
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        let mut st = self.handle.lifecycle.lock().unwrap();
        st.exited = true;
        self.handle.lifecycle_cv.notify_all();
    }
}

/// Thread-safe handle shared across `Engine` (`t1`, `t2`, `polling_task`) and external callers/FFI.
pub struct MountHandle {
    cmd_tx: Sender<MountCmd>,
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
    // Lock order: `manual_slew` -> `fence` -> `telemetry` (never invert).
    fence: Mutex<FenceState>,
    manual_slew: Mutex<ManualSlewSlot>,
    manual_deadman_timeout: Duration,
    telemetry: Mutex<(MountTelemetry, u64)>,
    site_lat: AtomicOptionF64,
    site_lon: AtomicOptionF64,
    slew_limits: Mutex<(f64, f64)>,
    expected_solve_window_ms: AtomicU64,
    connector: Mutex<Option<TcpConnector>>,
    udp_connector: Mutex<Option<UdpConnector>>,
}

impl MountHandle {
    /// Spawns the background `MountController` thread (initially disabled until [`Self::configure`]).
    pub fn start(timescale: Arc<Timescale>, connector: Option<TcpConnector>) -> Arc<Self> {
        let (handle, _join) = Self::start_internal(
            timescale,
            connector,
            Box::new(default_driver_factory),
            ControllerTimings::default(),
        );
        handle
    }

    fn start_internal(
        timescale: Arc<Timescale>,
        connector: Option<TcpConnector>,
        factory: DriverFactory,
        timings: ControllerTimings,
    ) -> (Arc<Self>, JoinHandle<()>) {
        let (cmd_tx, cmd_rx) = channel();
        let handle = Arc::new(Self {
            cmd_tx,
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
            fence: Mutex::new(FenceState::default()),
            manual_slew: Mutex::new(ManualSlewSlot::default()),
            manual_deadman_timeout: timings.manual_deadman_timeout,
            telemetry: Mutex::new((MountTelemetry::default(), 0)),
            site_lat: AtomicOptionF64::new(None),
            site_lon: AtomicOptionF64::new(None),
            slew_limits: Mutex::new((0.0, 90.0)),
            expected_solve_window_ms: AtomicU64::new(2_000),
            connector: Mutex::new(connector),
            udp_connector: Mutex::new(None),
        });

        let controller_handle = handle.clone();
        let exit_handle = handle.clone();
        let join = Builder::new()
            .name("olive-mount".to_string())
            .spawn(move || {
                // Declare before `controller` so `controller` (and its socket) drops before signaling exit.
                let _exit_guard = ExitGuard {
                    handle: exit_handle,
                };
                let mut controller =
                    MountController::new(controller_handle, cmd_rx, timescale, factory, timings);
                controller.run();
            })
            .expect("Failed to spawn olive-mount thread");

        (handle, join)
    }

    /// Installs or clears an optional platform TCP socket connector (e.g. Android Wi-Fi socket).
    pub fn set_tcp_connector(&self, connector: Option<TcpConnector>) {
        *self.connector.lock().unwrap() = connector;
        if self.enabled.load(Ordering::Acquire) {
            let _ = self.cmd_tx.send(MountCmd::Reconnect);
        }
    }

    /// Installs or clears an optional platform UDP socket connector (e.g. Android/iOS Wi-Fi socket).
    pub fn set_udp_connector(&self, connector: Option<UdpConnector>) {
        *self.udp_connector.lock().unwrap() = connector;
        if self.enabled.load(Ordering::Acquire) {
            let _ = self.cmd_tx.send(MountCmd::Reconnect);
        }
    }

    /// Enables/updates motorized mount control, or disables and disconnects when `None`.
    pub fn configure(&self, config: Option<MountConfig>) {
        let mut slot = self.manual_slew.lock().unwrap();
        if let Some(ref cfg) = config {
            let new_ep = Some((cfg.protocol, cfg.host.clone(), cfg.port));
            let was_enabled = self.enabled.swap(true, Ordering::SeqCst);
            // Preserve active manual slews and in-flight I/O across same-endpoint live updates (e.g. Target Lock).
            if slot.endpoint != new_ep {
                slot.endpoint = new_ep;
                slot.goal = ManualSlewGoal::default();
                slot.expires_at = None;
                if was_enabled {
                    self.cancel_signal.config_gen.fetch_add(1, Ordering::SeqCst);
                }
            }
        } else {
            self.reset_disabled_state_locked(&mut slot);
        }
        let _ = self.cmd_tx.send(MountCmd::Configure(config));
    }

    /// Returns `true` when motorized mount control is configured and enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Returns the mount's latest J2000 sky position estimate while the mount has moved
    /// since the last plate solve (from slew start through post-stop settling until a
    /// post-stop `on_solved` matches `slew_epoch`), or `None` when stationary/solved/disabled.
    pub fn active_estimate_j2000(&self) -> Option<(f64, f64)> {
        if !self.enabled.load(Ordering::Acquire) {
            return None;
        }
        let f = self.fence.lock().unwrap();
        (f.slew_epoch != f.last_solved_epoch)
            .then_some(f.estimated_j2000)
            .flatten()
    }

    /// Returns `true` strictly while the mount's physical motors are slewing.
    pub fn is_physically_slewing(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && self.fence.lock().unwrap().physically_slewing
    }

    /// Returns `true` across the entire motorized GoTo sequence (Coarse -> Centering -> Fine).
    pub fn is_goto_active(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && self.goto_active.load(Ordering::Acquire)
    }

    /// Returns `true` while an abort request is queued and awaiting controller processing.
    pub fn is_abort_pending(&self) -> bool {
        self.abort_flag.load(Ordering::Acquire)
    }

    /// Atomically evaluates the `t1` frame fence, returning `(should_drop, slew_epoch)`.
    ///
    /// Drops frames while motors are physically slewing or when the frame's estimated
    /// exposure start (`img_timestamp - exposure/2 - 250ms`) precedes `last_slew_stop`.
    pub fn frame_fence(&self, img_timestamp: SystemTime, exposure_us: i32) -> (bool, u64) {
        if !self.enabled.load(Ordering::Acquire) {
            return (false, 0);
        }
        let f = self.fence.lock().unwrap();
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
        let _slot = self.manual_slew.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let seq = self.cmd_seq.fetch_add(1, Ordering::SeqCst) + 1;
        self.target_lock_armed.store(false, Ordering::Release);
        if mark_slew {
            self.mark_slew_started();
        }
        if let Some(active) = goto_active {
            self.goto_active.store(active, Ordering::Release);
        }
        let _ = self.cmd_tx.send(make_cmd(seq));
    }

    /// Initiates a motorized GoTo to J2000 `(ra_j2000, dec_j2000)` in degrees.
    pub fn goto(&self, ra_j2000: f64, dec_j2000: f64) {
        self.enqueue_cmd(true, Some(true), |seq| MountCmd::GoTo {
            ra_j2000,
            dec_j2000,
            seq,
        });
    }

    /// Disarms Target Lock (and halts any active GoTo/centering slew while keeping sidereal tracking)
    /// without interrupting physical Zero-Position homing or manual slewing.
    pub fn clear_target(&self) {
        self.enqueue_cmd(false, Some(false), |seq| MountCmd::ClearTarget { seq });
    }

    /// Initiates a safe 2-step mini-calibration (Axis 2 first, then adaptive Axis 1) for Class B mounts.
    pub fn calibrate(&self) {
        self.enqueue_cmd(false, None, |seq| MountCmd::Calibrate { seq });
    }

    /// Starts or stops sidereal tracking on the mount.
    ///
    /// For an uncalibrated Class B mount with at least one plate solve, enabling tracking
    /// automatically runs the 2-step alignment probe and returns to track the aimed position.
    pub fn set_tracking(&self, enabled: bool) {
        self.enqueue_cmd(false, None, |seq| MountCmd::SetTracking { enabled, seq });
    }

    /// Registers the mount's current physical orientation as its Zero Position (`:SZP#`).
    pub fn set_zero_position(&self) {
        self.enqueue_cmd(false, None, |seq| MountCmd::SetZeroPosition { seq });
    }

    /// Slews open-loop back to the mount's stored Zero Position (`:MH#`).
    pub fn goto_zero_position(&self) {
        self.enqueue_cmd(true, Some(false), |seq| MountCmd::ZeroSlew {
            action: ZeroAction::Goto,
            seq,
        });
    }

    /// Initiates a hardware home-sensor search to find mechanical Zero Position (`:MSH#`).
    pub fn search_zero_position(&self) {
        self.enqueue_cmd(true, Some(false), |seq| MountCmd::ZeroSlew {
            action: ZeroAction::Search,
            seq,
        });
    }

    /// Commands continuous directional manual slewing (`axis*_dir` in `-1..=1`, `speed` in `1..=9`),
    /// working even before plate solving or calibration (e.g. pointing a strain-wave mount at clear sky).
    ///
    /// Call periodically (~250 ms) while a button is held to renew the dead-man watchdog; repeating
    /// the same `(axis1_dir, axis2_dir, speed)` refreshes the timer without sending wire commands.
    /// Passing `(0, 0, _)` or `speed == 0` stops manual movement cleanly.
    pub fn manual_slew(&self, axis1_dir: i8, axis2_dir: i8, speed: u8) {
        if !self.enabled.load(Ordering::Acquire) || !self.connected.load(Ordering::Acquire) {
            return;
        }
        let goal = ManualSlewGoal::new(axis1_dir, axis2_dir, speed);
        if !goal.is_active() {
            self.stop_manual_slew();
            return;
        }

        let mut slot = self.manual_slew.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) || !self.connected.load(Ordering::Acquire) {
            return;
        }
        let was_active = slot.goal.is_active();
        let changed = slot.goal != goal;
        slot.goal = goal;
        slot.expires_at = Some(Instant::now() + self.manual_deadman_timeout);
        if !was_active {
            let seq = self.cmd_seq.fetch_add(1, Ordering::SeqCst) + 1;
            slot.pending_start_seq = Some(seq);
            self.target_lock_armed.store(false, Ordering::Release);
            self.goto_active.store(false, Ordering::Release);
            self.mark_slew_started();
        }
        if changed {
            let _ = self.cmd_tx.send(MountCmd::Wake);
        }
    }

    /// Immediately requests stopping any active manual directional slew.
    pub fn stop_manual_slew(&self) {
        if self.clear_manual_slew_slot() {
            let _ = self.cmd_tx.send(MountCmd::Wake);
        }
    }

    /// Requests immediate slew abort (`:Q#` / `:q#` / axis halt). Safe to call from any thread.
    pub fn abort(&self) {
        let mut slot = self.manual_slew.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        slot.goal = ManualSlewGoal::default();
        slot.expires_at = None;
        slot.pending_start_seq = None;
        self.cmd_seq.fetch_add(1, Ordering::SeqCst);
        self.target_lock_armed.store(false, Ordering::Release);
        self.goto_active.store(false, Ordering::Release);
        self.abort_flag.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.send(MountCmd::Wake);
    }

    /// Aborts only if the mount is enabled, actively slewing, running a GoTo, or Target Lock is armed,
    /// and no abort is pending.
    pub fn abort_if_active(&self) {
        if self.is_enabled()
            && !self.is_abort_pending()
            && (self.is_goto_active()
                || self.is_physically_slewing()
                || self.target_lock_armed.load(Ordering::Acquire))
        {
            self.abort();
        }
    }

    /// Delivers a verified `t2` plate solve (`SolveStatus::MatchFound`) with its `slew_epoch`.
    /// Records `last_solved_epoch` on matching epochs to retire live slew estimates, then
    /// fast-paths out without queuing when the controller does not currently need a solve.
    pub fn on_solved(&self, ra_j2000: f64, dec_j2000: f64, epoch: u64) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        {
            let mut f = self.fence.lock().unwrap();
            if epoch == f.slew_epoch {
                f.last_solved_epoch = epoch;
            }
        }
        if !self.wants_solve.load(Ordering::Acquire) {
            return;
        }
        let _ = self.cmd_tx.send(MountCmd::Solved {
            ra_j2000,
            dec_j2000,
            epoch,
        });
    }

    /// Re-arms the background sync latch after `target_pixel` eyepiece alignment changes.
    pub fn notify_target_pixel_changed(&self) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let _ = self.cmd_tx.send(MountCmd::TargetPixelChanged);
    }

    /// Updates observer latitude/longitude (degrees, East positive) for slew limits,
    /// GPS-unlocked seeding, and Class B site/GEM modeling.
    pub fn set_site_location(&self, lat: Option<f64>, lon: Option<f64>) {
        if lat.is_some() {
            self.site_lat.store(lat, Ordering::Relaxed);
        }
        if lon.is_some() {
            self.site_lon.store(lon, Ordering::Relaxed);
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
            *self.slew_limits.lock().unwrap() = (min_alt, max_alt);
        }
    }

    /// Returns the currently configured `(min_altitude_deg, max_altitude_deg)` GoTo slew limits.
    pub fn slew_limits(&self) -> (f64, f64) {
        *self.slew_limits.lock().unwrap()
    }

    /// Updates the expected single-solve integration window (ms) so centering timeout adapts to exposure/stacking.
    pub fn set_expected_solve_window_ms(&self, ms: u64) {
        self.expected_solve_window_ms.store(ms, Ordering::Relaxed);
    }

    /// Atomically returns a snapshot of mount UI telemetry and its monotonic revision number.
    pub fn telemetry_with_seq(&self) -> (MountTelemetry, u64) {
        let guard = self.telemetry.lock().unwrap();
        (guard.0.clone(), guard.1)
    }

    /// Signals the background mount thread to abort any active slew and exit without blocking the caller.
    pub fn shutdown(&self) {
        if self
            .cancel_signal
            .shutdown_requested
            .swap(true, Ordering::AcqRel)
        {
            return;
        }
        let mut slot = self.manual_slew.lock().unwrap();
        self.reset_disabled_state_locked(&mut slot);
        let _ = self.cmd_tx.send(MountCmd::Shutdown);
    }

    /// Waits up to `timeout` for the background mount thread to drop its driver/socket and exit.
    pub fn wait_until_exited(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.lifecycle.lock().unwrap();
        while !st.exited {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (next, res) = self.lifecycle_cv.wait_timeout(st, rem).unwrap();
            st = next;
            if res.timed_out() && !st.exited {
                return false;
            }
        }
        true
    }

    /// Signals shutdown and waits up to `timeout` for the mount thread to close its socket and exit.
    pub fn shutdown_and_wait(&self, timeout: Duration) -> bool {
        self.shutdown();
        self.wait_until_exited(timeout)
    }

    /// Synchronously marks the mount connection for background suspension and cancels in-flight I/O.
    ///
    /// Returns a non-zero suspend epoch when mount control is enabled (for [`Self::wait_until_suspended`]),
    /// or `0` when disabled/exited so mobile callers can skip acquiring a background task.
    /// Callers must still pair this with [`Self::resume_connection`] on foreground entry.
    pub fn begin_suspend(&self) -> u64 {
        let epoch = {
            let mut st = self.lifecycle.lock().unwrap();
            if st.exited {
                return 0;
            }
            st.suspend_desired = true;
            st.suspend_epoch = st.suspend_epoch.wrapping_add(1).max(1);
            self.cancel_signal
                .suspend_desired
                .store(true, Ordering::Release);
            st.suspend_epoch
        };
        let _ = self.cmd_tx.send(MountCmd::Suspend(epoch));
        if self.enabled.load(Ordering::Acquire) {
            epoch
        } else {
            0
        }
    }

    /// Waits up to `timeout` for the mount controller to halt active motion/host tracking and close its socket.
    pub fn wait_until_suspended(&self, epoch: u64, timeout: Duration) -> bool {
        if epoch == 0 {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let mut st = self.lifecycle.lock().unwrap();
        while st.suspended_epoch < epoch && !st.exited && st.suspend_desired {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (next, res) = self.lifecycle_cv.wait_timeout(st, rem).unwrap();
            st = next;
            if res.timed_out() {
                break;
            }
        }
        st.suspended_epoch >= epoch || st.exited || !st.suspend_desired
    }

    /// Synchronously resumes mount connectivity after foregrounding and wakes any pending suspend wait.
    pub fn resume_connection(&self) {
        {
            let mut st = self.lifecycle.lock().unwrap();
            if !st.suspend_desired {
                return;
            }
            st.suspend_desired = false;
            st.suspend_epoch = st.suspend_epoch.wrapping_add(1).max(1);
            self.cancel_signal
                .suspend_desired
                .store(false, Ordering::Release);
            self.lifecycle_cv.notify_all();
        }
        let _ = self.cmd_tx.send(MountCmd::Resume);
    }

    fn cancel_token(&self) -> MountCancel {
        MountCancel::from_signal(&self.cancel_signal)
    }

    fn is_shutdown_requested(&self) -> bool {
        self.cancel_signal
            .shutdown_requested
            .load(Ordering::Acquire)
    }

    fn is_suspend_desired(&self) -> bool {
        self.cancel_signal.suspend_desired.load(Ordering::Acquire)
    }

    fn is_suspend_current(&self, epoch: u64) -> bool {
        let st = self.lifecycle.lock().unwrap();
        st.suspend_desired && st.suspend_epoch == epoch
    }

    fn mark_suspended(&self, epoch: u64) {
        let mut st = self.lifecycle.lock().unwrap();
        if epoch > st.suspended_epoch {
            st.suspended_epoch = epoch;
        }
        self.lifecycle_cv.notify_all();
    }

    fn mark_suspended_current(&self) {
        let mut st = self.lifecycle.lock().unwrap();
        if st.suspend_desired && st.suspend_epoch > st.suspended_epoch {
            st.suspended_epoch = st.suspend_epoch;
        }
        self.lifecycle_cv.notify_all();
    }

    fn clear_manual_slew_slot(&self) -> bool {
        let mut slot = self.manual_slew.lock().unwrap();
        let was_active = slot.goal.is_active();
        slot.goal = ManualSlewGoal::default();
        slot.expires_at = None;
        was_active
    }

    fn reset_disabled_state_locked(&self, slot: &mut ManualSlewSlot) {
        slot.goal = ManualSlewGoal::default();
        slot.expires_at = None;
        slot.pending_start_seq = None;
        slot.endpoint = None;
        self.enabled.store(false, Ordering::SeqCst);
        self.connected.store(false, Ordering::SeqCst);
        self.cancel_signal.config_gen.fetch_add(1, Ordering::SeqCst);
        self.cmd_seq.fetch_add(1, Ordering::SeqCst);
        self.target_lock_armed.store(false, Ordering::SeqCst);
        self.goto_active.store(false, Ordering::SeqCst);
        self.wants_solve.store(false, Ordering::SeqCst);
        self.abort_flag.store(false, Ordering::SeqCst);
        self.clear_slewing_and_estimate(false);
        self.reset_telemetry_disabled();
    }

    fn set_estimated_j2000(&self, pos: Option<(f64, f64)>) {
        self.fence.lock().unwrap().estimated_j2000 = pos;
    }

    fn clear_slewing_and_estimate(&self, record_stop: bool) {
        let mut f = self.fence.lock().unwrap();
        if record_stop {
            f.last_slew_stop = Some(SystemTime::now());
        }
        f.slew_epoch += 1;
        f.physically_slewing = false;
        f.estimated_j2000 = None;
        f.last_solved_epoch = f.slew_epoch;
    }

    fn slew_epoch(&self) -> u64 {
        self.fence.lock().unwrap().slew_epoch
    }

    fn telemetry(&self) -> MountTelemetry {
        self.telemetry.lock().unwrap().0.clone()
    }

    fn site_location(&self) -> Option<(f64, f64)> {
        Some((
            self.site_lat.load(Ordering::Relaxed)?,
            self.site_lon.load(Ordering::Relaxed)?,
        ))
    }

    fn reset_telemetry_disabled(&self) {
        let mut guard = self.telemetry.lock().unwrap();
        guard.0 = MountTelemetry::default();
        guard.1 += 1;
    }

    fn set_connected_model(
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

    fn clear_connected_model(&self) {
        self.set_connected_model(None, false, false, false, false);
    }

    fn set_goto_ready(&self, goto_ready: bool) {
        let mut guard = self.telemetry.lock().unwrap();
        if !self.enabled.load(Ordering::Acquire) || guard.0.goto_ready == goto_ready {
            return;
        }
        guard.0.goto_ready = goto_ready;
        guard.1 += 1;
    }

    fn set_state_and_notice(&self, state: MountUiState, notice: Option<String>) {
        let mut guard = self.telemetry.lock().unwrap();
        if state != MountUiState::Disabled && !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if guard.0.state == state && guard.0.notice == notice {
            return;
        }
        guard.0.state = state;
        guard.0.notice = notice;
        guard.1 += 1;
    }

    fn mark_slew_started(&self) -> u64 {
        let mut f = self.fence.lock().unwrap();
        f.slew_epoch += 1;
        f.physically_slewing = true;
        f.slew_epoch
    }

    fn clear_slewing(&self, record_stop: bool) -> u64 {
        let mut f = self.fence.lock().unwrap();
        if record_stop {
            f.last_slew_stop = Some(SystemTime::now());
        }
        f.slew_epoch += 1;
        f.physically_slewing = false;
        f.slew_epoch
    }
}

struct MountController {
    handle: Arc<MountHandle>,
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
    /// Persistent Class A rotation mapping shifted readback -> true JNow sky when firmware rejects `:CM#`.
    sky_offset: Option<Matrix3<f64>>,
    tracking_paused: bool,
    locked_target: Option<((f64, f64), u64)>,
    last_lock_recenter_at: Option<Instant>,
    lock_drift_confirmations: u8,
    lock_jump_confirmations: u8,
    last_passive_sample: Option<(Instant, f64, f64)>,
    next_poll_at: Instant,
    next_reconnect_at: Option<Instant>,
    reconnect_failures: u32,
    suspended: bool,
    last_connect_err: Option<String>,
}

impl MountController {
    fn new(
        handle: Arc<MountHandle>,
        cmd_rx: Receiver<MountCmd>,
        timescale: Arc<Timescale>,
        factory: DriverFactory,
        timings: ControllerTimings,
    ) -> Self {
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
            tracking_paused: false,
            locked_target: None,
            last_lock_recenter_at: None,
            lock_drift_confirmations: 0,
            lock_jump_confirmations: 0,
            last_passive_sample: None,
            next_poll_at: Instant::now(),
            next_reconnect_at: None,
            reconnect_failures: 0,
            suspended: false,
            last_connect_err: None,
        }
    }

    fn is_motor_slewing(&self) -> bool {
        matches!(
            self.state,
            ControllerState::Slewing { .. }
                | ControllerState::Homing { .. }
                | ControllerState::ManualSlewing { .. }
                | ControllerState::Calibrating {
                    step: CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. },
                    ..
                }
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

    fn keep_target_centered_enabled(&self) -> bool {
        self.config.as_ref().is_some_and(|c| c.keep_target_centered)
    }

    fn is_target_lock_active(&self) -> bool {
        self.locked_target.is_some() && !self.tracking_paused && self.keep_target_centered_enabled()
    }

    /// Holds `locked_target` while actively tracking, or across post-reconnect verification/sync
    /// (including an inherited pre-reconnect slew) unless paused, parked, or at zero.
    fn can_hold_target_lock_in_idle(&self, raw: &MountRawStatus) -> bool {
        !self.tracking_paused
            && (raw.is_actively_tracking_sky()
                || (self.needs_bg_sync
                    && !self.sync_rejected
                    && !raw.is_parked
                    && !raw.at_zero
                    && (!raw.is_slewing || self.hc_slewing)))
    }

    fn arm_target_lock(&mut self, target_j2000: (f64, f64), seq: u64) {
        let updated = {
            let _slot = self.handle.manual_slew.lock().unwrap();
            if self.is_stale_command(seq) {
                false
            } else {
                let enabled = self.keep_target_centered_enabled() && !self.tracking_paused;
                self.locked_target = Some((target_j2000, seq));
                self.last_lock_recenter_at = Some(Instant::now());
                self.lock_drift_confirmations = 0;
                self.lock_jump_confirmations = 0;
                self.handle
                    .target_lock_armed
                    .store(enabled, Ordering::Release);
                true
            }
        };
        if updated {
            self.update_wants_solve();
        }
    }

    fn clear_target_lock(&mut self) {
        self.locked_target = None;
        self.lock_drift_confirmations = 0;
        self.lock_jump_confirmations = 0;
        self.handle
            .target_lock_armed
            .store(false, Ordering::Release);
        self.update_wants_solve();
    }

    /// Adopts `incoming_seq` onto preserved active GoTo / Target Lock state whenever a newer
    /// command is rejected or ignored without disturbing the ongoing operation.
    fn preserve_active_seq(&mut self, incoming_seq: u64) {
        let armed = self.keep_target_centered_enabled() && !self.tracking_paused;
        let _slot = self.handle.manual_slew.lock().unwrap();
        if self.is_stale_command(incoming_seq) {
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
        if let Some((_, seq)) = self.locked_target.as_mut() {
            *seq = incoming_seq;
            self.handle
                .target_lock_armed
                .store(armed, Ordering::Release);
        }
    }

    /// Stops Class A hardware tracking (`:ST0#`) on non-resuming aborts/stops so firmware cannot
    /// revert to pre-slew tracking. Returns `false` if I/O error triggered disconnect.
    fn stop_class_a_tracking_if_needed(&mut self) -> bool {
        let needs_explicit_stop = self
            .driver
            .as_ref()
            .is_some_and(|d| !d.requires_host_tracking());
        if !needs_explicit_stop {
            return true;
        }
        if let Some(driver) = self.driver.as_mut() {
            if let Err(e) = driver.stop_tracking() {
                warn!("Mount stop tracking failed: {}", e);
                self.disconnect_on_io_error();
                return false;
            }
        }
        if let Some(st) = self.last_status.as_mut() {
            st.is_tracking = false;
        }
        true
    }

    fn run(&mut self) {
        loop {
            if self.handle.abort_flag.swap(false, Ordering::SeqCst) {
                self.handle_abort();
            }

            let wait = self.next_wait_duration();
            match self.cmd_rx.recv_timeout(wait) {
                Ok(cmd) => {
                    if !self.process_command(cmd) {
                        return;
                    }
                    while let Ok(next) = self.cmd_rx.try_recv() {
                        if !self.process_command(next) {
                            return;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }

            if self.handle.abort_flag.swap(false, Ordering::SeqCst) {
                self.handle_abort();
            }

            self.sync_manual_slew();
            self.tick();
        }
    }

    fn next_wait_duration(&self) -> Duration {
        if self.config.is_none() || self.suspended {
            return Duration::from_secs(60);
        }
        let now = Instant::now();
        match self.state {
            ControllerState::Disconnected => self
                .next_reconnect_at
                .map_or(Duration::ZERO, |at| at.saturating_duration_since(now)),
            ControllerState::ManualSlewing { .. } => self
                .handle
                .manual_slew
                .lock()
                .unwrap()
                .expires_at
                .map_or(Duration::ZERO, |exp| exp.saturating_duration_since(now)),
            ControllerState::WaitingPostStopSolve { deadline, .. }
            | ControllerState::Calibrating {
                step:
                    CalStep::WaitInitialSolve { deadline, .. }
                    | CalStep::WaitAx1Solve { deadline, .. }
                    | CalStep::WaitAx2Solve { deadline, .. },
                ..
            } => self
                .next_poll_at
                .min(deadline)
                .saturating_duration_since(now),
            ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::Calibrating {
                step: CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. },
                ..
            }
            | ControllerState::Idle => self.next_poll_at.saturating_duration_since(now),
        }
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
                seq,
            } => self.handle_goto(ra_j2000, dec_j2000, seq),
            MountCmd::ClearTarget { seq } => self.handle_clear_target(seq),
            MountCmd::Calibrate { seq } => self.handle_calibrate(seq),
            MountCmd::SetTracking { enabled, seq } => self.handle_set_tracking(enabled, seq),
            MountCmd::SetZeroPosition { seq } => self.handle_set_zero_position(seq),
            MountCmd::ZeroSlew { action, seq } => self.handle_homing_command(seq, action),
            MountCmd::Wake => {
                if self.handle.abort_flag.swap(false, Ordering::SeqCst) {
                    self.handle_abort();
                }
            }
            MountCmd::Solved {
                ra_j2000,
                dec_j2000,
                epoch,
            } => self.handle_solved(ra_j2000, dec_j2000, epoch),
            MountCmd::TargetPixelChanged => {
                self.clear_target_lock();
                self.rearm_bg_sync();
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
            self.handle.set_state_and_notice(
                MountUiState::Reconnecting,
                Some(SUSPENDED_MOUNT_NOTICE.to_string()),
            );
        }
        self.handle.mark_suspended(epoch);
    }

    fn handle_resume(&mut self) {
        if self.handle.is_suspend_desired() {
            return;
        }
        if !self.suspended {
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
        match (&self.config, &new_cfg) {
            (Some(old), Some(new))
                if old.protocol == new.protocol && old.host == new.host && old.port == new.port =>
            {
                let gem_flip = new.gem_meridian_flip;
                let keep_centered = new.keep_target_centered;
                self.config = new_cfg;
                self.reconnect_failures = 0;
                if !keep_centered {
                    self.lock_drift_confirmations = 0;
                    self.lock_jump_confirmations = 0;
                    self.handle
                        .target_lock_armed
                        .store(false, Ordering::Release);
                    self.update_wants_solve();
                } else if !paused
                    && let Some((tgt, seq)) = self.locked_target
                    && !self.handle.target_lock_armed.load(Ordering::Acquire)
                {
                    let can_arm = self.driver.is_none()
                        || (matches!(self.state, ControllerState::Idle)
                            && self
                                .last_status
                                .is_some_and(|s| self.can_hold_target_lock_in_idle(&s)));
                    if can_arm {
                        self.arm_target_lock(tgt, seq);
                    } else {
                        self.clear_target_lock();
                    }
                }
                if paused {
                    self.handle.set_state_and_notice(
                        MountUiState::Reconnecting,
                        Some(SUSPENDED_MOUNT_NOTICE.to_string()),
                    );
                } else if let Some(driver) = self.driver.as_mut() {
                    driver.set_gem_meridian_flip(gem_flip);
                } else {
                    self.next_reconnect_at = Some(Instant::now());
                    self.try_connect();
                }
                return;
            }
            _ => {}
        }

        self.disconnect(DisconnectMode::Teardown);
        self.reconnect_failures = 0;
        self.last_connect_err = None;
        self.config = new_cfg;
        if self.config.is_some() {
            self.handle.clear_connected_model();
            if paused {
                self.suspended = true;
                self.next_reconnect_at = None;
                self.handle.set_state_and_notice(
                    MountUiState::Reconnecting,
                    Some(SUSPENDED_MOUNT_NOTICE.to_string()),
                );
            } else {
                self.handle
                    .set_state_and_notice(MountUiState::Connecting, None);
                self.next_reconnect_at = Some(Instant::now());
                self.try_connect();
            }
        } else {
            self.handle.reset_telemetry_disabled();
        }
    }

    fn sync_manual_slew(&mut self) {
        let (goal, expired, pending_start_seq) = {
            let mut slot = self.handle.manual_slew.lock().unwrap();
            let expired =
                slot.goal.is_active() && slot.expires_at.is_some_and(|exp| Instant::now() >= exp);
            if expired {
                slot.goal = ManualSlewGoal::default();
                slot.expires_at = None;
            }
            (slot.goal, expired, slot.pending_start_seq.take())
        };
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
                    warn!("Mount manual slew update failed: {}", e);
                    self.disconnect_on_io_error();
                    return;
                }
                *applied = goal;
                return;
            }

            let was_tracking = match self.state {
                ControllerState::Idle => self.last_status.is_some_and(|s| s.is_tracking),
                ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => {
                    true
                }
                _ => false,
            };
            self.clear_target_lock();
            let mut aborted_prior_motion = false;
            if self.is_actively_moving() {
                let Some(was_slewing) = self.abort_driver_motion("Abort before manual slew failed")
                else {
                    return;
                };
                aborted_prior_motion = was_slewing;
            }
            if !self.unpark_if_needed(aborted_prior_motion) {
                self.handle.clear_manual_slew_slot();
                return;
            }

            if !self.handle.is_physically_slewing() {
                self.handle.mark_slew_started();
            }
            self.handle.goto_active.store(false, Ordering::Release);

            let Some(driver) = self.driver.as_mut() else {
                return;
            };
            if let Err(e) = driver.manual_slew(goal.axis1_dir, goal.axis2_dir, goal.speed) {
                warn!("Mount manual slew start failed: {}", e);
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
                warn!("Mount manual slew stop failed: {}", e);
                self.disconnect_on_io_error();
                return;
            }
            if let Some(st) = self.last_status.as_mut() {
                st.is_slewing = false;
                st.is_tracking = false;
                st.at_zero = false;
            }
            self.rearm_bg_sync();
            self.handle.clear_slewing(true);
            self.next_poll_at = Instant::now();

            let is_calibrated = self.driver.as_ref().is_some_and(|d| d.is_calibrated());
            if was_tracking && is_calibrated {
                self.tracking_paused = false;
                self.finish_goto_tracking(MountUiState::Tracking, None);
            } else {
                if !self.stop_class_a_tracking_if_needed() {
                    return;
                }
                self.tracking_paused = true;
                let ui_state = self.ready_idle_ui_state();
                self.finish_goto_idle(false, false, ui_state, None);
            }
        } else {
            // Clear any orphaned optimistic fence/seq from a tap-and-release or deadman expiry
            // that completed before `sync_manual_slew()` entered `ManualSlewing`.
            if let Some(orphan_seq) = pending_start_seq {
                self.preserve_active_seq(orphan_seq);
            }
            self.reconcile_fence_with_state();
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
        match self.state {
            ControllerState::WaitingPostStopSolve { deadline, .. } if now >= deadline => {
                warn!("Mount centering timed out waiting for plate solve; tracking open-loop");
                self.clear_target_lock();
                self.finish_goto_tracking(
                    MountUiState::TrackingNoSolve,
                    Some("Centering timed out (no plate solve) — tracking open-loop".to_string()),
                );
                return;
            }
            ControllerState::Calibrating {
                step:
                    CalStep::WaitInitialSolve { deadline, .. }
                    | CalStep::WaitAx1Solve { deadline, .. }
                    | CalStep::WaitAx2Solve { deadline, .. },
                ..
            } if now >= deadline => {
                warn!("Mount calibration timed out waiting for plate solve");
                let ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
                self.handle.set_goto_ready(ready);
                let ui_state = self.ready_idle_ui_state();
                self.finish_goto_idle(
                    true,
                    false,
                    ui_state,
                    Some("Calibration timed out waiting for plate solve".to_string()),
                );
                return;
            }
            _ => {}
        }

        if now < self.next_poll_at {
            return;
        }
        let interval = match self.state {
            ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::WaitingPostStopSolve { .. }
            | ControllerState::Calibrating { .. } => self.timings.poll_interval_slewing,
            ControllerState::Idle if self.hc_slewing => self.timings.poll_interval_slewing,
            ControllerState::Idle | ControllerState::Disconnected => {
                self.timings.poll_interval_idle
            }
            ControllerState::ManualSlewing { .. } => unreachable!(),
        };
        self.next_poll_at = now + interval;

        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        let cmd_seq_before_poll = self.handle.cmd_seq.load(Ordering::Acquire);
        let poll_res = driver.poll();

        if self.handle.abort_flag.swap(false, Ordering::SeqCst) {
            self.handle_abort();
            return;
        }

        let raw = match poll_res {
            Ok(s) => s,
            Err(e) => {
                warn!("Mount poll error: {}", e);
                self.disconnect_on_io_error();
                return;
            }
        };
        self.last_status = Some(raw);
        self.publish_estimated_j2000(&raw);

        if let Some(ev) = raw.safety_notice {
            if matches!(self.state, ControllerState::Idle) {
                self.clear_target_lock();
                self.tracking_paused = true;
                self.update_wants_solve();
                let goto_ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
                let ui_state = raw.effective_ui_state(goto_ready);
                self.handle
                    .set_state_and_notice(ui_state, Some(ev.message().to_string()));
            }
        }

        if let Err(e) = self.sync_site_if_needed(raw.gps_locked) {
            warn!("Mount site/time sync error: {}", e);
            self.disconnect_on_io_error();
            return;
        }

        // If a new control command was queued while `driver.poll()` blocked on I/O,
        // defer state transitions so the queued command is handled cleanly next loop.
        if self.handle.cmd_seq.load(Ordering::Acquire) != cmd_seq_before_poll {
            return;
        }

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
            ControllerState::Homing {
                started_at,
                ref mut slew_seen,
                ref mut stop_confirm_polls,
                action,
            } => {
                if raw.is_slewing {
                    *slew_seen = true;
                    *stop_confirm_polls = 0;
                } else if *slew_seen
                    || now.saturating_duration_since(started_at) >= self.timings.homing_start_grace
                {
                    let done = if *slew_seen {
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
                        let record_stop = *slew_seen;
                        info!(
                            "Mount {} finished (at_zero={}, ui={:?})",
                            action.label(),
                            raw.at_zero,
                            raw.ui_state()
                        );
                        self.tracking_paused = true;
                        self.reset_sky_alignment(&raw);
                        self.finish_goto_idle(true, record_stop, raw.ui_state(), None);
                    }
                }
            }
            ControllerState::Slewing {
                target_j2000,
                seq,
                fine_passes_done,
                prev_err_deg,
                started_at,
                ref mut slew_seen,
            } => {
                if raw.is_slewing {
                    *slew_seen = true;
                    return;
                }
                let grace = if fine_passes_done == 0 {
                    self.timings.coarse_start_grace
                } else {
                    self.timings.fine_start_grace
                };
                if *slew_seen || now.saturating_duration_since(started_at) >= grace {
                    let post_stop_epoch = self.handle.clear_slewing(true);

                    if let Some(SafetyEvent::Slew(msg)) = raw.safety_notice {
                        self.clear_target_lock();
                        self.tracking_paused = true;
                        let fallback = self.ready_idle_ui_state();
                        self.finish_goto_idle(false, false, fallback, Some(msg.to_string()));
                    } else if fine_passes_done <= MAX_CENTERING_PASSES
                        && (fine_passes_done == 0 || raw.safety_notice.is_none())
                    {
                        let timeout = self.compute_solve_timeout();
                        debug!(
                            "Slew pass {} stopped (epoch={}); waiting up to {:?} for post-stop solve",
                            fine_passes_done, post_stop_epoch, timeout
                        );
                        self.state = ControllerState::WaitingPostStopSolve {
                            target_j2000,
                            seq,
                            fine_passes_done,
                            prev_err_deg,
                            epoch: post_stop_epoch,
                            deadline: Instant::now() + timeout,
                        };
                        self.update_wants_solve();
                        self.handle
                            .set_state_and_notice(MountUiState::Centering, None);
                    } else if let Some(ev) = raw.safety_notice {
                        self.clear_target_lock();
                        self.tracking_paused = true;
                        let fallback = self.ready_idle_ui_state();
                        self.finish_goto_idle(
                            false,
                            false,
                            fallback,
                            Some(ev.message().to_string()),
                        );
                    } else {
                        self.finish_goto_tracking(MountUiState::Tracking, None);
                    }
                }
            }
            ControllerState::WaitingPostStopSolve { .. } => {
                if raw.is_slewing {
                    self.handle_external_slew_interrupt(
                        "Manual/external slew detected during centering; cancelling centering",
                    );
                }
            }
            ControllerState::Idle => {
                if self.locked_target.is_some() && !self.can_hold_target_lock_in_idle(&raw) {
                    self.clear_target_lock();
                }

                let goto_ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
                self.handle.set_goto_ready(goto_ready);

                let ui_state = raw.effective_ui_state(goto_ready);
                if raw.is_slewing && !self.hc_slewing {
                    info!("External mount slew detected");
                    self.hc_slewing = true;
                    self.next_poll_at = Instant::now() + self.timings.poll_interval_slewing;
                    self.handle.mark_slew_started();
                } else if !raw.is_slewing && self.hc_slewing {
                    info!("External mount slew settled");
                    self.hc_slewing = false;
                    self.rearm_bg_sync();
                    self.update_wants_solve();
                    self.handle.clear_slewing(true);
                }

                let prev = self.handle.telemetry();
                let leaving_no_solve = prev.state == MountUiState::TrackingNoSolve
                    && ui_state != MountUiState::Tracking;
                let notice = if raw.is_slewing || leaving_no_solve {
                    None
                } else {
                    prev.notice
                };
                // Keep TrackingNoSolve and its timeout notice while open-loop tracking continues.
                if prev.state != MountUiState::TrackingNoSolve || ui_state != MountUiState::Tracking
                {
                    self.handle.set_state_and_notice(ui_state, notice);
                }
            }
            ControllerState::Disconnected | ControllerState::ManualSlewing { .. } => {}
        }
    }

    fn try_connect(&mut self) {
        if self.suspended || self.handle.is_suspend_desired() || self.handle.is_shutdown_requested()
        {
            return;
        }
        let Some(cfg) = self.config.clone() else {
            return;
        };
        let connector = self.handle.connector.lock().unwrap().clone();
        let udp_connector = self.handle.udp_connector.lock().unwrap().clone();
        let cancel = self.handle.cancel_token();
        match (self.factory)(
            &cfg,
            connector.as_ref(),
            udp_connector.as_ref(),
            &self.timescale,
            &cancel,
        ) {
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
                    if status.is_parked {
                        info!("Mount {} is parked; sending unpark", model);
                        if driver.unpark()? {
                            status = driver.poll()?;
                        }
                    }
                    let mut site_synced = status.gps_locked;
                    if !status.gps_locked {
                        if let Some((lat, lon)) = self.handle.site_location() {
                            driver.sync_site_time(lat, lon, Utc::now().timestamp_millis())?;
                            site_synced = true;
                        }
                    }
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
                        // Discard any stale abort or manual slew requested while disconnected.
                        self.handle.abort_flag.store(false, Ordering::SeqCst);
                        self.handle.clear_manual_slew_slot();
                        if self.locked_target.is_some_and(|(_, seq)| {
                            self.is_stale_command(seq)
                                || !self.can_hold_target_lock_in_idle(&status)
                        }) {
                            self.clear_target_lock();
                        }
                        self.handle.connected.store(true, Ordering::Release);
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
                        warn!("Mount initialization failed: {}", e);
                        self.schedule_reconnect(format!("Mount connection error: {}", e));
                    }
                }
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    self.handle_cancelled_connect();
                    return;
                }
                let err_msg = e.to_string();
                if self.last_connect_err.as_deref() != Some(err_msg.as_str()) {
                    warn!(
                        "Mount connect to {}:{} failed: {}",
                        cfg.host, cfg.port, err_msg
                    );
                    self.last_connect_err = Some(err_msg);
                } else {
                    debug!(
                        "Mount connect to {}:{} failed: {}",
                        cfg.host, cfg.port, err_msg
                    );
                }
                self.schedule_reconnect(format!("Connecting to {}:{}...", cfg.host, cfg.port));
            }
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

    fn to_jnow(&self, ra_j2000: f64, dec_j2000: f64) -> (f64, f64) {
        j2000_to_jnow(ra_j2000, dec_j2000, &self.timescale)
    }

    fn rearm_bg_sync(&mut self) {
        self.needs_bg_sync = true;
        self.sync_rejected = false;
    }

    fn reset_sky_alignment(&mut self, raw: &MountRawStatus) {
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

    fn publish_estimated_j2000(&self, raw: &MountRawStatus) {
        if !self.driver.as_ref().is_some_and(|d| d.is_calibrated()) {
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
        self.handle.set_estimated_j2000(Some(pos));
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

    fn finish_goto_idle(
        &mut self,
        clear_fence: bool,
        record_stop: bool,
        ui_state: MountUiState,
        notice: Option<String>,
    ) {
        self.handle.goto_active.store(false, Ordering::Release);
        if clear_fence {
            self.handle.clear_slewing(record_stop);
        }
        self.hc_slewing = false;
        self.state = ControllerState::Idle;
        self.update_wants_solve();
        self.handle.set_state_and_notice(ui_state, notice);
    }

    fn finish_class_b_model_reset_idle(&mut self, solved_jnow: (f64, f64)) {
        self.clear_target_lock();
        self.tracking_paused = true;
        if let Some(st) = self.last_status.as_mut() {
            st.is_tracking = false;
        }
        self.needs_bg_sync = false;
        self.sync_rejected = false;
        self.last_passive_sample = Some((Instant::now(), solved_jnow.0, solved_jnow.1));
        let goto_ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
        self.handle.set_goto_ready(goto_ready);
        let idle_state = self.ready_idle_ui_state();
        self.finish_goto_idle(
            true,
            false,
            idle_state,
            Some("Mount moved — will re-align on next GoTo".to_string()),
        );
    }

    fn finish_goto_tracking(&mut self, ui_state: MountUiState, notice: Option<String>) {
        self.finish_goto_tracking_settled(ui_state, notice, false);
    }

    fn finish_goto_tracking_settled(
        &mut self,
        ui_state: MountUiState,
        notice: Option<String>,
        record_stop: bool,
    ) {
        let clear_fence = record_stop || self.handle.is_physically_slewing();
        match self.ensure_tracking() {
            Ok(StartTrackingOutcome::Started) => {
                self.finish_goto_idle(clear_fence, record_stop, ui_state, notice);
            }
            Ok(StartTrackingOutcome::Refused) => {
                self.clear_target_lock();
                let fallback = self.ready_idle_ui_state();
                self.finish_goto_idle(
                    clear_fence,
                    record_stop,
                    fallback,
                    Some("Mount refused to start tracking".to_string()),
                );
            }
            Ok(StartTrackingOutcome::SafetyHalt(msg)) => {
                self.clear_target_lock();
                let fallback = self.ready_idle_ui_state();
                self.finish_goto_idle(clear_fence, record_stop, fallback, Some(msg.to_string()));
            }
            Err(e) => {
                self.clear_target_lock();
                warn!("Start tracking after GoTo failed: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    /// Aborts active driver motion and settles into sidereal tracking (when `resume_tracking && calibrated`)
    /// or stopped idle, keeping `frame_fence` raised until Class B `wait_until_stopped()` completes.
    fn abort_motion_and_settle(
        &mut self,
        resume_tracking: bool,
        notice: Option<String>,
        err_context: &str,
    ) {
        let Some(motors_moving) = self.abort_driver_motion(err_context) else {
            return;
        };
        self.rearm_bg_sync();

        let ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
        self.handle.set_goto_ready(ready);
        let is_calibrated = self.driver.as_ref().is_some_and(|d| d.is_calibrated());
        if resume_tracking && is_calibrated {
            self.tracking_paused = false;
            self.finish_goto_tracking_settled(MountUiState::Tracking, notice, motors_moving);
        } else {
            if !self.stop_class_a_tracking_if_needed() {
                return;
            }
            self.tracking_paused = true;
            let idle_state = self.ready_idle_ui_state();
            self.finish_goto_idle(true, motors_moving, idle_state, notice);
        }
    }

    fn ensure_connected_or_notify(&mut self) -> bool {
        if self.driver.is_some() {
            return true;
        }
        let cur = self.handle.telemetry().state;
        let state = if cur == MountUiState::Connecting {
            MountUiState::Connecting
        } else {
            MountUiState::Reconnecting
        };
        self.clear_target_lock();
        self.handle.goto_active.store(false, Ordering::Release);
        self.handle.clear_slewing(false);
        let notice = if self.suspended {
            SUSPENDED_MOUNT_NOTICE
        } else {
            "Mount not connected"
        };
        self.handle
            .set_state_and_notice(state, Some(notice.to_string()));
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
                self.clear_target_lock();
                self.finish_goto_idle(
                    true,
                    aborted_prior_motion,
                    MountUiState::Parked,
                    Some("Mount refused to unpark".to_string()),
                );
                false
            }
            Err(e) => {
                warn!("Mount unpark failed: {}", e);
                self.disconnect_on_io_error();
                false
            }
        }
    }

    fn ready_idle_ui_state(&self) -> MountUiState {
        if self.driver.as_ref().is_some_and(|d| d.is_goto_ready()) {
            MountUiState::Connected
        } else {
            MountUiState::NeedsCalibration
        }
    }

    fn current_idle_ui_state(&self) -> MountUiState {
        let goto_ready = self.driver.as_ref().is_some_and(|d| d.is_goto_ready());
        self.last_status.map_or_else(
            || self.ready_idle_ui_state(),
            |s| s.effective_ui_state(goto_ready),
        )
    }

    fn is_near_axis_pole(&self, is_alt_az: bool, ra_jnow: f64, dec_jnow: f64) -> bool {
        if is_alt_az {
            self.alt_az_now(ra_jnow, dec_jnow)
                .is_some_and(|(alt, _)| alt > POLE_SINGULARITY_SKIP_DEG)
        } else {
            dec_jnow.abs() > POLE_SINGULARITY_SKIP_DEG
        }
    }

    fn handle_external_slew_interrupt(&mut self, reason: &str) {
        info!("{}", reason);
        self.clear_target_lock();
        self.hc_slewing = true;
        self.rearm_bg_sync();
        self.handle.goto_active.store(false, Ordering::Release);
        self.handle.mark_slew_started();
        self.state = ControllerState::Idle;
        self.update_wants_solve();
        self.handle
            .set_state_and_notice(MountUiState::Slewing, None);
    }

    fn refresh_cal_wait_fence(&mut self, new_deadline: Option<Instant>) {
        if self.is_motor_slewing() {
            return;
        }
        let new_epoch = self.handle.clear_slewing(false);
        if let ControllerState::Calibrating { ref mut step, .. } = self.state {
            match step {
                CalStep::WaitInitialSolve { epoch, deadline }
                | CalStep::WaitAx1Solve { epoch, deadline }
                | CalStep::WaitAx2Solve {
                    epoch, deadline, ..
                } => {
                    *epoch = new_epoch;
                    if let Some(d) = new_deadline {
                        *deadline = d;
                    }
                }
                CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. } => {}
            }
        }
    }

    /// Clears `MountHandle::goto()`'s optimistic fence and resyncs wait epochs so active motion/solves aren't disrupted.
    fn reject_goto_preserving_active_motion(
        &mut self,
        incoming_seq: u64,
        idle_state: MountUiState,
        notice: String,
    ) {
        self.preserve_active_seq(incoming_seq);
        match self.state {
            ControllerState::Calibrating { post_action, .. } => {
                self.handle
                    .goto_active
                    .store(post_action.is_goto_active(), Ordering::Release);
                self.refresh_cal_wait_fence(None);
                self.handle
                    .set_state_and_notice(MountUiState::Calibrating, Some(notice));
            }
            ControllerState::Homing { .. } => {
                self.handle.goto_active.store(false, Ordering::Release);
                self.handle
                    .set_state_and_notice(MountUiState::Slewing, Some(notice));
            }
            ControllerState::Slewing {
                fine_passes_done, ..
            } => {
                self.handle.goto_active.store(true, Ordering::Release);
                let ui = if fine_passes_done > 0 {
                    MountUiState::Centering
                } else {
                    MountUiState::Slewing
                };
                self.handle.set_state_and_notice(ui, Some(notice));
            }
            ControllerState::WaitingPostStopSolve { ref mut epoch, .. } => {
                *epoch = self.handle.clear_slewing(false);
                self.handle.goto_active.store(true, Ordering::Release);
                self.handle
                    .set_state_and_notice(MountUiState::Centering, Some(notice));
            }
            ControllerState::ManualSlewing { .. }
            | ControllerState::Idle
            | ControllerState::Disconnected => {
                if matches!(self.state, ControllerState::ManualSlewing { .. })
                    || self.is_motor_slewing()
                {
                    self.handle.goto_active.store(false, Ordering::Release);
                    self.handle
                        .set_state_and_notice(MountUiState::Slewing, Some(notice));
                } else {
                    self.finish_goto_idle(true, false, idle_state, Some(notice));
                }
            }
        }
    }

    fn enter_slewing_state(
        &mut self,
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
        ui_state: MountUiState,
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
        self.handle.set_state_and_notice(ui_state, None);
    }

    fn start_coarse_goto(
        &mut self,
        ra_j2000: f64,
        dec_j2000: f64,
        seq: u64,
        aborted_prior_motion: bool,
        rejected_state: MountUiState,
    ) {
        let (ra_jnow, dec_jnow) = self.to_jnow(ra_j2000, dec_j2000);
        // Re-assert fence and active flags right before commanding motors so a concurrent
        // `tick()` slew-stop transition cannot clear them between `MountHandle::goto()` and here.
        self.clear_target_lock();
        self.last_lock_recenter_at = None;
        self.sync_rejected = false;
        self.tracking_paused = false;
        self.handle.mark_slew_started();
        self.handle.goto_active.store(true, Ordering::Release);
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.goto_jnow(ra_jnow, dec_jnow, false) {
            Ok(true) => {
                info!(
                    "Mount coarse GoTo started -> J2000 ({:.4}, {:.4}) / JNow ({:.4}, {:.4})",
                    ra_j2000, dec_j2000, ra_jnow, dec_jnow
                );
                self.enter_slewing_state(
                    (ra_j2000, dec_j2000),
                    seq,
                    0,
                    None,
                    MountUiState::Slewing,
                );
            }
            Ok(false) => {
                warn!("Mount rejected GoTo command");
                let mut final_state = rejected_state;
                let mut notice = "Mount rejected GoTo command";
                if rejected_state == MountUiState::Tracking {
                    match self.ensure_tracking() {
                        Ok(StartTrackingOutcome::Started) => {}
                        Ok(StartTrackingOutcome::Refused) => {
                            final_state = self.ready_idle_ui_state();
                        }
                        Ok(StartTrackingOutcome::SafetyHalt(msg)) => {
                            final_state = self.ready_idle_ui_state();
                            notice = msg;
                        }
                        Err(e) => {
                            warn!("Resume tracking after rejected GoTo failed: {}", e);
                            self.disconnect_on_io_error();
                            return;
                        }
                    }
                }
                self.finish_goto_idle(
                    true,
                    aborted_prior_motion,
                    final_state,
                    Some(notice.to_string()),
                );
            }
            Err(e) => {
                warn!("Mount GoTo I/O error: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    /// Aborts active driver motion and clears local motion flags.
    /// Returns `Some(was_motor_slewing)` on success, or `None` after disconnecting on I/O error.
    fn abort_driver_motion(&mut self, err_context: &str) -> Option<bool> {
        let was_slewing = self.is_motor_slewing();
        let driver = self.driver.as_mut()?;
        if let Err(e) = driver.abort() {
            warn!("{}: {}", err_context, e);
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

    fn start_calibration(&mut self, post_action: CalPostAction) {
        self.clear_target_lock();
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

        self.handle
            .goto_active
            .store(post_action.is_goto_active(), Ordering::Release);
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

    /// Reconciles optimistic `physically_slewing` / `goto_active` flags (e.g. from a superseded
    /// queued `GoTo`) with actual controller state so wait states never starve `frame_fence`.
    fn reconcile_fence_with_state(&mut self) {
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
        self.handle
            .goto_active
            .store(goto_active, Ordering::Release);
    }

    fn is_stale_command(&self, cmd_seq: u64) -> bool {
        !self.handle.is_enabled()
            || self.handle.abort_flag.load(Ordering::Acquire)
            || cmd_seq != self.handle.cmd_seq.load(Ordering::Acquire)
    }

    fn handle_goto(&mut self, ra_j2000: f64, dec_j2000: f64, cmd_seq: u64) {
        // Skip GoTos superseded by a newer command, Abort, disable, or shutdown.
        if self.is_stale_command(cmd_seq) {
            return;
        }

        if !self.ensure_connected_or_notify() {
            return;
        }

        if self.driver.as_ref().is_some_and(|d| !d.is_goto_ready()) {
            warn!("Rejected GoTo: initial plate solve required before moving Class B mount");
            self.reject_goto_preserving_active_motion(
                cmd_seq,
                MountUiState::NeedsCalibration,
                "Initial plate solve required before GoTo".to_string(),
            );
            return;
        }

        let (ra_jnow, dec_jnow) = self.to_jnow(ra_j2000, dec_j2000);
        let idle_state = self.current_idle_ui_state();

        if let Some((alt, _)) = self.alt_az_now(ra_jnow, dec_jnow) {
            let (min_alt, max_alt) = self.handle.slew_limits();
            if alt < min_alt {
                warn!(
                    "Rejected GoTo to ({:.3}, {:.3}): target altitude {:.1}° < {:.1}°",
                    ra_j2000, dec_j2000, alt, min_alt
                );
                let notice = format!("Target below horizon limit ({:.1}° < {:.1}°)", alt, min_alt);
                self.reject_goto_preserving_active_motion(cmd_seq, idle_state, notice);
                return;
            }
            if alt > max_alt {
                warn!(
                    "Rejected GoTo to ({:.3}, {:.3}): target altitude {:.1}° > {:.1}°",
                    ra_j2000, dec_j2000, alt, max_alt
                );
                let notice = format!(
                    "Target above altitude limit ({:.1}° > {:.1}°)",
                    alt, max_alt
                );
                self.reject_goto_preserving_active_motion(cmd_seq, idle_state, notice);
                return;
            }
        }

        // Uncalibrated Class B mount with >= 1 plate solve: automatically probe Alt-Az vs EQ
        // and build the sky model, then chain straight into slewing to `(ra_j2000, dec_j2000)`.
        if self.driver.as_ref().is_some_and(|d| !d.is_calibrated()) {
            if let ControllerState::Calibrating {
                ref mut post_action,
                ..
            } = self.state
            {
                self.handle.clear_manual_slew_slot();
                *post_action = CalPostAction::GoTo(ra_j2000, dec_j2000, cmd_seq);
                let new_deadline = Instant::now() + self.compute_solve_timeout();
                self.refresh_cal_wait_fence(Some(new_deadline));
                self.handle.goto_active.store(true, Ordering::Release);
            } else {
                self.start_calibration(CalPostAction::GoTo(ra_j2000, dec_j2000, cmd_seq));
            }
            return;
        }

        self.handle.clear_manual_slew_slot();
        let mut aborted_prior_motion = false;
        if self.is_actively_moving() {
            let Some(was_slewing) = self.abort_driver_motion("Abort before new GoTo failed") else {
                return;
            };
            aborted_prior_motion = was_slewing;
        }

        if !self.unpark_if_needed(aborted_prior_motion) {
            return;
        }

        // Recompute post-abort/post-unpark state so a rejected GoTo never reports Slewing/Parked.
        let rejected_state = self.current_idle_ui_state();
        self.start_coarse_goto(
            ra_j2000,
            dec_j2000,
            cmd_seq,
            aborted_prior_motion,
            rejected_state,
        );
    }

    fn handle_clear_target(&mut self, cmd_seq: u64) {
        if self.locked_target.is_some_and(|(_, lseq)| lseq <= cmd_seq) {
            self.clear_target_lock();
        }
        if self.is_stale_command(cmd_seq) {
            return;
        }

        match self.state {
            ControllerState::Slewing { .. } | ControllerState::WaitingPostStopSolve { .. } => {
                self.abort_motion_and_settle(
                    true,
                    Some("Slew aborted".to_string()),
                    "Mount abort on clear target failed",
                );
            }
            ControllerState::Calibrating { post_action, .. } if post_action.is_goto_active() => {
                self.abort_motion_and_settle(
                    false,
                    Some("Calibration aborted".to_string()),
                    "Mount calibration abort on clear target failed",
                );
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
                warn!("Calibration sample failed: {}", e);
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
                warn!("Calibration jog failed: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn handle_calibrate(&mut self, cmd_seq: u64) {
        if self.is_stale_command(cmd_seq) {
            return;
        }
        if !self.ensure_connected_or_notify() {
            return;
        }
        self.reconcile_fence_with_state();
        if self.driver.as_ref().is_some_and(|d| d.is_calibrated())
            || matches!(self.state, ControllerState::Calibrating { .. })
        {
            self.preserve_active_seq(cmd_seq);
            return;
        }
        self.start_calibration(CalPostAction::TrackInPlace);
    }

    fn handle_set_tracking(&mut self, enabled: bool, cmd_seq: u64) {
        if self.is_stale_command(cmd_seq) {
            return;
        }
        if !self.ensure_connected_or_notify() {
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
                    let cur = self.handle.telemetry().state;
                    self.handle.set_state_and_notice(
                        cur,
                        Some("Mount refused to stop tracking".to_string()),
                    );
                }
                Err(e) => {
                    warn!("Mount stop tracking failed: {}", e);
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

        let is_calibrated = self.driver.as_ref().is_some_and(|d| d.is_calibrated());
        if !is_calibrated {
            if self.driver.as_ref().is_some_and(|d| !d.is_goto_ready()) {
                self.clear_target_lock();
                self.handle.set_state_and_notice(
                    MountUiState::NeedsCalibration,
                    Some("Initial plate solve required before tracking".to_string()),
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
        self.finish_goto_tracking(MountUiState::Tracking, None);
    }

    fn handle_set_zero_position(&mut self, cmd_seq: u64) {
        if self.is_stale_command(cmd_seq) {
            return;
        }
        if !self.ensure_connected_or_notify() {
            return;
        }
        self.reconcile_fence_with_state();
        let can_set_zero = self.driver.as_ref().is_some_and(|d| d.can_set_zero());
        if !can_set_zero {
            self.preserve_active_seq(cmd_seq);
            let cur = self.handle.telemetry().state;
            self.handle.set_state_and_notice(
                cur,
                Some("Mount does not support Set Zero Position".to_string()),
            );
            return;
        }
        if self.is_actively_moving() {
            self.preserve_active_seq(cmd_seq);
            let cur = self.handle.telemetry().state;
            self.handle.set_state_and_notice(
                cur,
                Some("Stop slewing before setting zero position".to_string()),
            );
            return;
        }
        if self.last_status.is_some_and(|s| s.is_parked) {
            self.preserve_active_seq(cmd_seq);
            self.handle.set_state_and_notice(
                MountUiState::Parked,
                Some("Unpark mount before setting zero position".to_string()),
            );
            return;
        }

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
                        warn!("Mount poll after Set Zero Position failed: {}", e);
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
                let ui_state = self.current_idle_ui_state();
                self.handle.set_state_and_notice(
                    ui_state,
                    Some("Mount refused to set zero position".to_string()),
                );
            }
            Err(e) => {
                warn!("Mount Set Zero Position I/O error: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn handle_homing_command(&mut self, cmd_seq: u64, action: ZeroAction) {
        if self.is_stale_command(cmd_seq) {
            return;
        }
        if !self.ensure_connected_or_notify() {
            return;
        }
        let supported = self.driver.as_ref().is_some_and(|d| match action {
            ZeroAction::Goto => d.can_goto_zero(),
            ZeroAction::Search => d.can_search_zero(),
        });
        let idle_state = self.current_idle_ui_state();
        if !supported {
            self.reject_goto_preserving_active_motion(
                cmd_seq,
                idle_state,
                format!("Mount does not support {}", action.label()),
            );
            return;
        }

        self.clear_target_lock();
        self.handle.clear_manual_slew_slot();
        let aborted_active = self.is_actively_moving();
        let mut aborted_prior_motion = false;
        if aborted_active {
            let Some(was_slewing) =
                self.abort_driver_motion("Abort before zero-position slew failed")
            else {
                return;
            };
            aborted_prior_motion = was_slewing;
        }
        if !self.unpark_if_needed(aborted_prior_motion) {
            return;
        }

        self.handle.mark_slew_started();
        self.handle.goto_active.store(false, Ordering::Release);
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
                let fallback = self.current_idle_ui_state();
                self.finish_goto_idle(
                    true,
                    aborted_prior_motion,
                    fallback,
                    Some(format!("Mount refused {}", action.label())),
                );
            }
            Err(e) => {
                warn!("Mount zero-position slew I/O error: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn handle_calibration_solve(&mut self, ra_j2000: f64, dec_j2000: f64, solve_epoch: u64) {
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
                if let Some(alt) = alt0_opt {
                    if !(CALIBRATION_HARD_MIN_ALT_DEG..=CALIBRATION_HARD_MAX_ALT_DEG).contains(&alt)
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
                }
                let next_action = match post_action {
                    CalPostAction::ReturnToInitialAndTrack => CalPostAction::GoTo(
                        ra_j2000,
                        dec_j2000,
                        self.handle.cmd_seq.load(Ordering::Acquire),
                    ),
                    other => other,
                };
                self.handle
                    .goto_active
                    .store(next_action.is_goto_active(), Ordering::Release);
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
                        warn!("Calibration final sample failed: {}", e);
                        self.disconnect_on_io_error();
                        return;
                    }
                };
                let calibrated = sync_ok && driver.is_calibrated();
                if calibrated {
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
                            self.finish_goto_tracking(MountUiState::Tracking, None);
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

    fn handle_abort(&mut self) {
        self.clear_target_lock();
        if !self.is_actively_moving() {
            self.handle.goto_active.store(false, Ordering::Release);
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
        let notice = match self.state {
            ControllerState::Calibrating { .. } => Some("Calibration aborted".to_string()),
            ControllerState::ManualSlewing { .. } => None,
            _ => Some("Slew aborted".to_string()),
        };

        self.abort_motion_and_settle(resume_tracking, notice, "Mount abort I/O error");
    }

    fn handle_solved(&mut self, ra_j2000: f64, dec_j2000: f64, solve_epoch: u64) {
        match self.state {
            ControllerState::WaitingPostStopSolve {
                target_j2000,
                seq,
                fine_passes_done,
                prev_err_deg,
                epoch,
                ..
            } => {
                if solve_epoch != epoch {
                    debug!(
                        "Ignoring stale solve (epoch={}, expected={})",
                        solve_epoch, epoch
                    );
                    return;
                }
                self.handle_post_stop_solve(
                    ra_j2000,
                    dec_j2000,
                    target_j2000,
                    seq,
                    fine_passes_done,
                    prev_err_deg,
                );
            }
            ControllerState::Calibrating { .. } => {
                self.handle_calibration_solve(ra_j2000, dec_j2000, solve_epoch);
            }
            ControllerState::Idle => {
                if solve_epoch != self.handle.slew_epoch()
                    || self.last_status.is_some_and(|s| s.is_slewing)
                {
                    return;
                }
                let needs_cal = self.driver.as_ref().is_some_and(|d| !d.is_calibrated());
                let run_bg_sync = needs_cal
                    || (!self.tracking_paused && self.needs_bg_sync && !self.sync_rejected);
                if run_bg_sync {
                    self.handle_background_sync(ra_j2000, dec_j2000);
                    if self.driver.is_none() {
                        return;
                    }
                    if let Some((target, _)) = self.locked_target {
                        let sync_ok = !self.sync_rejected || self.sky_offset.is_some();
                        let active = sync_ok
                            && self.driver.as_ref().is_some_and(|d| d.is_calibrated())
                            && self
                                .last_status
                                .is_some_and(|s| self.can_hold_target_lock_in_idle(&s));
                        let err_deg =
                            angular_separation_deg(ra_j2000, dec_j2000, target.0, target.1);
                        if !active || err_deg > TARGET_LOCK_MAX_DRIFT_DEG {
                            if active && self.keep_target_centered_enabled() {
                                info!(
                                    "Skipping Target Lock re-arm after reconnect: {:.2}° from target (> {:.1}°)",
                                    err_deg, TARGET_LOCK_MAX_DRIFT_DEG
                                );
                            }
                            self.clear_target_lock();
                        } else {
                            self.last_lock_recenter_at = Some(Instant::now());
                        }
                    }
                    return;
                }
                if self.is_target_lock_active() {
                    self.handle_target_lock_solve(ra_j2000, dec_j2000);
                }
            }
            ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. }
            | ControllerState::Disconnected => {}
        }
    }

    fn ensure_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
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

    fn handle_post_stop_solve(
        &mut self,
        solved_ra_j2000: f64,
        solved_dec_j2000: f64,
        target_j2000: (f64, f64),
        seq: u64,
        fine_passes_done: u8,
        prev_err_deg: Option<f64>,
    ) {
        if self.is_stale_command(seq) {
            return;
        }
        let Some(is_class_b) = self.driver.as_ref().map(|d| d.requires_host_tracking()) else {
            return;
        };
        let err_deg = angular_separation_deg(
            solved_ra_j2000,
            solved_dec_j2000,
            target_j2000.0,
            target_j2000.1,
        );
        let (solved_ra_jnow, solved_dec_jnow) = self.to_jnow(solved_ra_j2000, solved_dec_j2000);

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
            if is_class_b {
                if let Some(driver) = self.driver.as_mut() {
                    if let Err(e) = driver.sync_jnow(solved_ra_jnow, solved_dec_jnow) {
                        warn!("Post-centering Class B sync I/O error: {}", e);
                        self.disconnect_on_io_error();
                        return;
                    }
                    if !driver.is_calibrated() {
                        self.finish_class_b_model_reset_idle((solved_ra_jnow, solved_dec_jnow));
                        return;
                    }
                }
            }
            self.needs_bg_sync = false;
            if err_deg <= TARGET_LOCK_DRIFT_THRESHOLD_DEG {
                self.arm_target_lock(target_j2000, seq);
            } else {
                self.clear_target_lock();
            }
            self.finish_goto_tracking(MountUiState::Tracking, None);
            return;
        }

        info!(
            "Post-slew pass {} error {:.3}° > {:.3}°; syncing mount and issuing fine re-GoTo",
            fine_passes_done, err_deg, GOTO_CENTERING_TOLERANCE_DEG
        );
        self.issue_fine_recenter(
            (solved_ra_jnow, solved_dec_jnow),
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

        // Class A mounts require tracking active before accepting `:CM#`; Class B mounts update
        // their internal sky model directly without moving motors.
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
                        Some("Mount refused to enable tracking".to_string()),
                    );
                    return;
                }
                Ok(StartTrackingOutcome::SafetyHalt(msg)) => {
                    warn!("Mount safety halt before post-slew sync: {}", msg);
                    let fallback = self.ready_idle_ui_state();
                    self.finish_goto_idle(false, false, fallback, Some(msg.to_string()));
                    return;
                }
                Err(e) => {
                    warn!("Mount start tracking before sync failed: {}", e);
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
                        let stale = {
                            let _slot = self.handle.manual_slew.lock().unwrap();
                            self.is_stale_command(seq)
                        };
                        if stale {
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
                        self.finish_goto_tracking(
                            MountUiState::Tracking,
                            Some(format!(
                                "Mount rejected sync (offset {:.2}°)",
                                rej.offset_deg
                            )),
                        );
                        return;
                    }
                    sync_rejection = Some(rej);
                }
                Err(e) => {
                    warn!("Mount sync I/O error: {}", e);
                    self.disconnect_on_io_error();
                    return;
                }
            }
        }

        let (target_ra_jnow, target_dec_jnow) = self.to_jnow(target_j2000.0, target_j2000.1);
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
                        warn!(
                            "Mount readback poll before syncless offset GoTo failed: {}",
                            e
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
                self.finish_goto_tracking(
                    MountUiState::Tracking,
                    Some(format!("Mount rejected sync (offset {:.2}°)", rb_sep)),
                );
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
        {
            let _slot = self.handle.manual_slew.lock().unwrap();
            if self.is_stale_command(seq) {
                return;
            }
            self.handle.goto_active.store(true, Ordering::Release);
            self.handle.mark_slew_started();
        }
        let Some(driver) = self.driver.as_mut() else {
            return;
        };
        match driver.goto_jnow(cmd_jnow.0, cmd_jnow.1, true) {
            Ok(true) => {
                self.enter_slewing_state(
                    target_j2000,
                    seq,
                    fine_passes_done + 1,
                    Some(err_deg),
                    MountUiState::Centering,
                );
            }
            Ok(false) => {
                warn!("Mount rejected fine re-GoTo command");
                self.finish_goto_tracking(
                    MountUiState::Tracking,
                    Some("Mount rejected centering slew".to_string()),
                );
            }
            Err(e) => {
                warn!("Mount fine re-GoTo I/O error: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn handle_target_lock_solve(&mut self, solved_ra_j2000: f64, solved_dec_j2000: f64) {
        let Some((target, seq)) = self.locked_target else {
            return;
        };
        if self.is_stale_command(seq) || !self.is_target_lock_active() {
            return;
        }
        if !self
            .last_status
            .is_some_and(|s| s.is_actively_tracking_sky())
        {
            return;
        }

        let err_deg = angular_separation_deg(solved_ra_j2000, solved_dec_j2000, target.0, target.1);
        if err_deg <= TARGET_LOCK_DRIFT_THRESHOLD_DEG {
            self.lock_drift_confirmations = 0;
            self.lock_jump_confirmations = 0;
            return;
        }

        if err_deg > TARGET_LOCK_MAX_DRIFT_DEG {
            self.lock_drift_confirmations = 0;
            self.lock_jump_confirmations = self.lock_jump_confirmations.saturating_add(1);
            if self.lock_jump_confirmations >= TARGET_LOCK_CONFIRM_SOLVES {
                warn!(
                    "Disarming Target Lock: mount jumped {:.2}° off target (> {:.1}°); syncing to current sky",
                    err_deg, TARGET_LOCK_MAX_DRIFT_DEG
                );
                self.rearm_bg_sync();
                self.clear_target_lock();
                self.handle_background_sync(solved_ra_j2000, solved_dec_j2000);
            }
            return;
        }

        self.lock_jump_confirmations = 0;
        self.lock_drift_confirmations = self.lock_drift_confirmations.saturating_add(1);
        if self.lock_drift_confirmations < TARGET_LOCK_CONFIRM_SOLVES {
            return;
        }

        let (target_ra_jnow, target_dec_jnow) = self.to_jnow(target.0, target.1);
        let (solved_ra_jnow, solved_dec_jnow) = self.to_jnow(solved_ra_j2000, solved_dec_j2000);

        if let Some((alt, _)) = self.alt_az_now(target_ra_jnow, target_dec_jnow) {
            let (min_alt, max_alt) = self.handle.slew_limits();
            if alt < min_alt || alt > max_alt {
                info!(
                    "Disarming Target Lock: target altitude {:.1}° outside limits ({:.1}°–{:.1}°)",
                    alt, min_alt, max_alt
                );
                self.clear_target_lock();
                return;
            }
        }

        let Some(is_alt_az) = self.driver.as_ref().map(|d| d.is_alt_az()) else {
            return;
        };
        if self.is_near_axis_pole(is_alt_az, solved_ra_jnow, solved_dec_jnow)
            || self.is_near_axis_pole(is_alt_az, target_ra_jnow, target_dec_jnow)
        {
            return;
        }

        if self
            .last_lock_recenter_at
            .is_some_and(|t| t.elapsed() < self.timings.target_lock_cooldown)
        {
            return;
        }

        // Overlap `goto_active = true` before clearing `target_lock_armed` so `abort_if_active()`
        // never observes a gap across blocking sync I/O.
        {
            let _slot = self.handle.manual_slew.lock().unwrap();
            if self.is_stale_command(seq) {
                return;
            }
            self.handle.goto_active.store(true, Ordering::Release);
            self.handle
                .target_lock_armed
                .store(false, Ordering::Release);
        }
        self.clear_target_lock();
        self.last_lock_recenter_at = Some(Instant::now());

        info!(
            "Target Lock drift {:.3}° > {:.3}°; syncing and issuing fine recenter",
            err_deg, TARGET_LOCK_DRIFT_THRESHOLD_DEG
        );
        self.issue_fine_recenter(
            (solved_ra_jnow, solved_dec_jnow),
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
                                Ok(StartTrackingOutcome::SafetyHalt(msg)) => {
                                    self.handle.set_state_and_notice(
                                        MountUiState::Connected,
                                        Some(msg.to_string()),
                                    );
                                }
                                Err(e) => {
                                    warn!("Start tracking after passive calibration failed: {}", e);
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
                    warn!("Passive Class B calibration sample I/O error: {}", e);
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
            self.update_wants_solve();
            if self.handle.telemetry().state == MountUiState::TrackingNoSolve {
                self.handle
                    .set_state_and_notice(MountUiState::Tracking, None);
            }
            return;
        }

        if !is_class_b {
            match self.ensure_tracking() {
                Ok(StartTrackingOutcome::Started) => {}
                Ok(StartTrackingOutcome::Refused) => {
                    self.sync_rejected = true;
                    self.update_wants_solve();
                    return;
                }
                Ok(StartTrackingOutcome::SafetyHalt(msg)) => {
                    let ui_state = self.ready_idle_ui_state();
                    self.handle
                        .set_state_and_notice(ui_state, Some(msg.to_string()));
                    return;
                }
                Err(e) => {
                    warn!("Mount start tracking before background sync failed: {}", e);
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
                    self.finish_goto_tracking(MountUiState::Tracking, None);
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
                self.update_wants_solve();
                let cur_state = self.handle.telemetry().state;
                self.handle.set_state_and_notice(
                    cur_state,
                    Some(format!(
                        "Mount rejected sync (offset {:.2}°)",
                        rej.offset_deg
                    )),
                );
            }
            Err(e) => {
                warn!("Background mount sync I/O error: {}", e);
                self.disconnect_on_io_error();
            }
        }
    }

    fn update_wants_solve(&self) {
        let wants = match self.state {
            ControllerState::WaitingPostStopSolve { .. }
            | ControllerState::Calibrating {
                step:
                    CalStep::WaitInitialSolve { .. }
                    | CalStep::WaitAx1Solve { .. }
                    | CalStep::WaitAx2Solve { .. },
                ..
            } => true,
            ControllerState::Idle => {
                let needs_cal = self.driver.as_ref().is_some_and(|d| !d.is_calibrated());
                needs_cal
                    || self.is_target_lock_active()
                    || (!self.tracking_paused && self.needs_bg_sync && !self.sync_rejected)
            }
            ControllerState::Disconnected
            | ControllerState::Slewing { .. }
            | ControllerState::Homing { .. }
            | ControllerState::ManualSlewing { .. }
            | ControllerState::Calibrating {
                step: CalStep::SlewAx1 { .. } | CalStep::SlewAx2 { .. },
                ..
            } => false,
        };
        self.handle.wants_solve.store(wants, Ordering::Release);
    }

    fn compute_solve_timeout(&self) -> Duration {
        let win_ms = self
            .handle
            .expected_solve_window_ms
            .load(Ordering::Relaxed)
            .max(1_000);
        Duration::from_millis(win_ms.saturating_mul(3)).clamp(
            self.timings.min_solve_timeout,
            self.timings.max_solve_timeout,
        )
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
            }
        }

        if mode != DisconnectMode::Reconnect && (was_slewing || needs_track_halt) {
            if let Some(driver) = self.driver.as_mut() {
                let _ = driver.abort();
            }
        }

        self.driver = None;
        self.active_cancel = MountCancel::never();
        self.last_status = None;
        self.sky_offset = None;
        self.hc_slewing = false;
        self.site_synced = false;
        self.last_passive_sample = None;
        let reconnect_target = (mode == DisconnectMode::Reconnect && !self.tracking_paused)
            .then(|| match self.state {
                ControllerState::Slewing {
                    target_j2000, seq, ..
                }
                | ControllerState::WaitingPostStopSolve {
                    target_j2000, seq, ..
                } => Some((target_j2000, seq)),
                _ => self.locked_target,
            })
            .flatten();
        self.state = ControllerState::Disconnected;
        self.locked_target = None;
        if let Some((target_j2000, seq)) = reconnect_target {
            self.arm_target_lock(target_j2000, seq);
        }
        if self.locked_target.is_none() {
            self.clear_target_lock();
        }
        self.handle.connected.store(false, Ordering::Release);
        self.handle.clear_manual_slew_slot();
        self.handle.goto_active.store(false, Ordering::Release);
        self.handle.clear_slewing_and_estimate(was_slewing);

        match mode {
            DisconnectMode::Reconnect if self.config.is_some() => {
                self.schedule_reconnect("Mount disconnected — reconnecting...".to_string());
            }
            DisconnectMode::Suspend => {
                self.suspended = true;
                self.next_reconnect_at = None;
                self.handle.clear_connected_model();
                if self.config.is_some() {
                    self.handle.set_state_and_notice(
                        MountUiState::Reconnecting,
                        Some(SUSPENDED_MOUNT_NOTICE.to_string()),
                    );
                }
                self.handle.mark_suspended_current();
            }
            DisconnectMode::Teardown | DisconnectMode::Reconnect => {
                self.handle.clear_connected_model();
                self.next_reconnect_at = None;
            }
        }
    }

    fn schedule_reconnect(&mut self, notice: String) {
        let base = self.timings.reconnect_backoff;
        let shift = self.reconnect_failures.min(RECONNECT_BACKOFF_MAX_SHIFT);
        let delay = base
            .saturating_mul(1u32 << shift)
            .min(RECONNECT_BACKOFF_MAX.max(base));
        self.reconnect_failures = self.reconnect_failures.saturating_add(1);
        self.next_reconnect_at = Some(Instant::now() + delay);
        self.handle.clear_connected_model();
        self.handle
            .set_state_and_notice(MountUiState::Reconnecting, Some(notice));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread::{sleep, spawn};

    use kinematic::RawAxisMount;
    use nalgebra::{Matrix3, Rotation3};
    use sky_model::earth_vec_to_jnow;

    #[derive(Clone, Debug)]
    struct MockMountState {
        is_alt_az: bool,
        status: MountRawStatus,
        goto_accepts: bool,
        sync_accepts: bool,
        sync_reject_offset: f64,
        can_goto_zero: bool,
        can_search_zero: bool,
        can_set_zero: bool,
        zero_accepts: bool,
        homing_finishes_at_zero: bool,
        slew_polls_remaining: usize,
        poll_calls: usize,
        goto_calls: Vec<(f64, f64)>,
        sync_calls: Vec<(f64, f64)>,
        abort_calls: usize,
        unpark_calls: usize,
        start_tracking_calls: usize,
        start_tracking_delay: Duration,
        stop_tracking_calls: usize,
        site_sync_calls: usize,
        set_zero_calls: usize,
        goto_zero_calls: usize,
        search_zero_calls: usize,
        manual_slew_calls: Vec<(i8, i8, u8)>,
        block_poll_until_cancel: bool,
        in_blocked_poll: bool,
    }

    impl MockMountState {
        fn idle_tracking(is_alt_az: bool, ra_jnow_deg: f64, dec_jnow_deg: f64) -> Arc<Mutex<Self>> {
            Arc::new(Mutex::new(Self {
                is_alt_az,
                status: MountRawStatus {
                    is_slewing: false,
                    is_tracking: true,
                    is_parked: false,
                    at_zero: false,
                    gps_locked: true,
                    ra_jnow_deg,
                    dec_jnow_deg,
                    safety_notice: None,
                },
                goto_accepts: true,
                sync_accepts: true,
                sync_reject_offset: 0.0,
                can_goto_zero: true,
                can_search_zero: true,
                can_set_zero: true,
                zero_accepts: true,
                homing_finishes_at_zero: true,
                slew_polls_remaining: 0,
                poll_calls: 0,
                goto_calls: Vec::new(),
                sync_calls: Vec::new(),
                abort_calls: 0,
                unpark_calls: 0,
                start_tracking_calls: 0,
                start_tracking_delay: Duration::ZERO,
                stop_tracking_calls: 0,
                site_sync_calls: 0,
                set_zero_calls: 0,
                goto_zero_calls: 0,
                search_zero_calls: 0,
                manual_slew_calls: Vec::new(),
                block_poll_until_cancel: false,
                in_blocked_poll: false,
            }))
        }
    }

    struct MockMountDriver {
        shared: Arc<Mutex<MockMountState>>,
        cancel: MountCancel,
    }

    impl MountDriver for MockMountDriver {
        fn model_name(&self) -> &str {
            "MockMount"
        }

        fn is_alt_az(&self) -> bool {
            self.shared.lock().unwrap().is_alt_az
        }

        fn can_goto_zero(&self) -> bool {
            self.shared.lock().unwrap().can_goto_zero
        }

        fn can_search_zero(&self) -> bool {
            self.shared.lock().unwrap().can_search_zero
        }

        fn can_set_zero(&self) -> bool {
            self.shared.lock().unwrap().can_set_zero
        }

        fn set_zero_position(&mut self) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.set_zero_calls += 1;
            if !st.zero_accepts {
                return Ok(false);
            }
            st.status.is_tracking = false;
            st.status.at_zero = true;
            Ok(true)
        }

        fn goto_zero_position(&mut self) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.goto_zero_calls += 1;
            if !st.zero_accepts {
                return Ok(false);
            }
            st.status.is_tracking = false;
            st.status.at_zero = st.slew_polls_remaining == 0 && st.homing_finishes_at_zero;
            st.status.is_slewing = st.slew_polls_remaining > 0;
            Ok(true)
        }

        fn search_zero_position(&mut self) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.search_zero_calls += 1;
            if !st.zero_accepts {
                return Ok(false);
            }
            st.status.is_tracking = false;
            st.status.at_zero = st.slew_polls_remaining == 0 && st.homing_finishes_at_zero;
            st.status.is_slewing = st.slew_polls_remaining > 0;
            Ok(true)
        }

        fn poll(&mut self) -> IoResult<MountRawStatus> {
            let block = {
                let mut st = self.shared.lock().unwrap();
                if st.block_poll_until_cancel {
                    st.in_blocked_poll = true;
                    true
                } else {
                    false
                }
            };
            if block {
                let deadline = Instant::now() + MOUNT_IO_TIMEOUT;
                while Instant::now() < deadline {
                    if self.cancel.is_cancelled() {
                        self.shared.lock().unwrap().in_blocked_poll = false;
                        return Err(cancelled_err());
                    }
                    sleep(Duration::from_millis(5));
                }
                self.shared.lock().unwrap().in_blocked_poll = false;
            }
            let mut st = self.shared.lock().unwrap();
            st.poll_calls += 1;
            if st.slew_polls_remaining > 0 {
                st.slew_polls_remaining -= 1;
                st.status.is_slewing = true;
            } else {
                if st.status.is_slewing && !st.status.is_tracking && st.homing_finishes_at_zero {
                    st.status.at_zero = true;
                }
                st.status.is_slewing = false;
            }
            Ok(st.status)
        }

        fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, _centering: bool) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.goto_calls.push((ra_deg, dec_deg));
            if !st.goto_accepts {
                return Ok(false);
            }
            st.status.at_zero = false;
            st.status.is_tracking = true;
            st.status.is_slewing = st.slew_polls_remaining > 0;
            Ok(true)
        }

        fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>> {
            let mut st = self.shared.lock().unwrap();
            st.sync_calls.push((ra_deg, dec_deg));
            if st.sync_accepts {
                st.status.ra_jnow_deg = ra_deg;
                st.status.dec_jnow_deg = dec_deg;
                Ok(Ok(()))
            } else {
                let offset_deg = if st.sync_reject_offset > 0.0 {
                    st.sync_reject_offset
                } else {
                    angular_separation_deg(
                        ra_deg,
                        dec_deg,
                        st.status.ra_jnow_deg,
                        st.status.dec_jnow_deg,
                    )
                };
                Ok(Err(SyncRejection {
                    offset_deg,
                    readback_jnow: (st.status.ra_jnow_deg, st.status.dec_jnow_deg),
                }))
            }
        }

        fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
            let delay = {
                let mut st = self.shared.lock().unwrap();
                st.start_tracking_calls += 1;
                st.start_tracking_delay
            };
            if !delay.is_zero() {
                sleep(delay);
            }
            self.shared.lock().unwrap().status.is_tracking = true;
            Ok(StartTrackingOutcome::Started)
        }

        fn stop_tracking(&mut self) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.stop_tracking_calls += 1;
            st.status.is_tracking = false;
            Ok(true)
        }

        fn abort(&mut self) -> IoResult<()> {
            let mut st = self.shared.lock().unwrap();
            st.abort_calls += 1;
            st.slew_polls_remaining = 0;
            st.status.is_slewing = false;
            Ok(())
        }

        fn unpark(&mut self) -> IoResult<bool> {
            let mut st = self.shared.lock().unwrap();
            st.unpark_calls += 1;
            st.status.is_parked = false;
            Ok(true)
        }

        fn sync_site_time(&mut self, _lat: f64, _lon: f64, _utc: i64) -> IoResult<()> {
            self.shared.lock().unwrap().site_sync_calls += 1;
            Ok(())
        }

        fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
            let mut st = self.shared.lock().unwrap();
            st.manual_slew_calls.push((axis1_dir, axis2_dir, speed));
            let active = (axis1_dir != 0 || axis2_dir != 0) && speed > 0;
            st.status.is_slewing = active;
            if active {
                st.status.at_zero = false;
                st.status.is_tracking = false;
            }
            Ok(())
        }
    }

    struct TestMount {
        handle: Arc<MountHandle>,
        join: Option<JoinHandle<()>>,
    }

    impl TestMount {
        fn stop(self) {
            drop(self);
        }
    }

    impl Drop for TestMount {
        fn drop(&mut self) {
            self.handle.shutdown();
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }

    fn fast_timings() -> ControllerTimings {
        ControllerTimings {
            poll_interval_slewing: Duration::from_millis(5),
            poll_interval_idle: Duration::from_millis(15),
            coarse_start_grace: Duration::from_millis(10),
            fine_start_grace: Duration::from_millis(0),
            homing_start_grace: Duration::from_millis(25),
            target_lock_cooldown: Duration::from_millis(40),
            reconnect_backoff: Duration::from_millis(20),
            min_solve_timeout: Duration::from_millis(80),
            max_solve_timeout: Duration::from_millis(120),
            manual_deadman_timeout: Duration::from_millis(120),
        }
    }

    fn start_mock_controller(
        mock: Arc<Mutex<MockMountState>>,
        timings: ControllerTimings,
    ) -> TestMount {
        let ts = Arc::new(Timescale::default());
        let mock_factory = mock.clone();
        let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _ts, cancel| {
            Ok(Box::new(MockMountDriver {
                shared: mock_factory.clone(),
                cancel: cancel.clone(),
            }))
        });
        let (handle, join) = MountHandle::start_internal(ts, None, factory, timings);
        handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
        wait_until(
            || handle.telemetry().model.is_some(),
            Duration::from_secs(2),
        );
        TestMount {
            handle,
            join: Some(join),
        }
    }

    fn wait_until<F: Fn() -> bool>(cond: F, timeout: Duration) {
        let start = Instant::now();
        while !cond() {
            assert!(start.elapsed() < timeout, "Timed out waiting for condition");
            sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn test_angular_separation_wrap_and_poles() {
        assert!((angular_separation_deg(359.99, 0.0, 0.01, 0.0) - 0.02).abs() < 1e-6);
        assert!((angular_separation_deg(0.0, 89.9, 180.0, 89.9) - 0.2).abs() < 1e-6);
        assert!(angular_separation_deg(123.456, -45.678, 123.456, -45.678) < 1e-9);
    }

    #[test]
    fn test_closed_loop_goto_stale_epoch_and_single_fine_pass() {
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        let pre_goto_epoch = handle.slew_epoch();

        mock.lock().unwrap().slew_polls_remaining = 2;
        handle.goto(150.0, 30.0);
        assert!(handle.is_goto_active());
        assert!(handle.is_physically_slewing());

        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            Duration::from_secs(2),
        );
        assert!(!handle.is_physically_slewing());
        assert!(handle.is_goto_active());

        // Stale pre-GoTo solve must be ignored.
        handle.on_solved(100.0, 20.0, pre_goto_epoch);
        sleep(Duration::from_millis(20));
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 0);
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 1);

        // Fresh post-stop solve with 1.0 deg error triggers sync + fine re-GoTo, which then
        // re-enters Centering to verify landing before completing into Tracking.
        let post_stop_epoch = handle.slew_epoch();
        handle.on_solved(151.0, 30.0, post_stop_epoch);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 2
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != post_stop_epoch
            },
            Duration::from_secs(2),
        );
        handle.on_solved(150.0, 30.0, handle.slew_epoch());

        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 2);

        tm.stop();
    }

    #[test]
    fn test_cloud_timeout_fallback_and_no_surprise_slew() {
        let mock = MockMountState::idle_tracking(true, 50.0, 10.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        mock.lock().unwrap().slew_polls_remaining = 1;
        handle.goto(60.0, 15.0);

        wait_until(
            || handle.telemetry().state == MountUiState::TrackingNoSolve,
            Duration::from_secs(2),
        );
        assert!(!handle.is_goto_active());
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 1);

        let ep = handle.slew_epoch();
        handle.on_solved(61.5, 15.0, ep);
        sleep(Duration::from_millis(30));
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 1);

        tm.stop();
    }

    #[test]
    fn test_sync_rejection_latch_and_start_tracking_before_sync() {
        let mock = MockMountState::idle_tracking(true, 10.0, 10.0);
        {
            let mut st = mock.lock().unwrap();
            st.status.is_tracking = false;
            st.sync_accepts = false;
            st.sync_reject_offset = 12.5;
        }

        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        let ep = handle.slew_epoch();
        handle.on_solved(20.0, 20.0, ep);
        wait_until(
            || handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().start_tracking_calls, 1);
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);

        for _ in 0..5 {
            handle.on_solved(20.0, 20.0, ep);
        }
        sleep(Duration::from_millis(30));
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);

        handle.notify_target_pixel_changed();
        sleep(Duration::from_millis(15));
        handle.on_solved(20.0, 20.0, ep);
        wait_until(
            || mock.lock().unwrap().sync_calls.len() == 2,
            Duration::from_secs(2),
        );

        tm.stop();
    }

    #[test]
    fn test_at_zero_skips_bg_sync_and_allows_first_goto() {
        let mock = MockMountState::idle_tracking(true, 0.0, 37.0);
        {
            let mut st = mock.lock().unwrap();
            st.status.is_tracking = false;
            st.status.at_zero = true;
        }

        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        assert_eq!(handle.telemetry().state, MountUiState::AtZero);

        handle.on_solved(10.0, 37.0, handle.slew_epoch());
        sleep(Duration::from_millis(30));
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 0);

        mock.lock().unwrap().slew_polls_remaining = 1;
        handle.goto(80.0, 25.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            Duration::from_secs(2),
        );
        let ep = handle.slew_epoch();
        handle.on_solved(82.0, 25.0, ep);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 2
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != ep
            },
            Duration::from_secs(2),
        );
        handle.on_solved(80.0, 25.0, handle.slew_epoch());
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 2);

        tm.stop();
    }

    #[test]
    fn test_fast_abort_single_fire_idle_abort_noop_and_frame_fence() {
        let mock = MockMountState::idle_tracking(true, 0.0, 0.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        // Abort while idle must NOT send spurious :Q# or drop stationary frames.
        handle.abort();
        sleep(Duration::from_millis(25));
        assert_eq!(mock.lock().unwrap().abort_calls, 0);
        assert_eq!(handle.telemetry().state, MountUiState::Tracking);
        assert!(!handle.frame_fence(SystemTime::now(), 500_000).0);

        mock.lock().unwrap().slew_polls_remaining = 100;
        handle.goto(45.0, 45.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );

        assert!(handle.frame_fence(SystemTime::now(), 33_333).0);

        let t0 = Instant::now();
        handle.abort();
        assert!(!handle.is_goto_active());
        wait_until(
            || mock.lock().unwrap().abort_calls == 1 && !handle.is_physically_slewing(),
            Duration::from_secs(1),
        );
        assert!(t0.elapsed() < Duration::from_millis(200));

        sleep(Duration::from_millis(25));
        assert_eq!(mock.lock().unwrap().abort_calls, 1);

        assert!(handle.frame_fence(SystemTime::now(), 500_000).0);
        assert!(
            !handle
                .frame_fence(SystemTime::now() + Duration::from_millis(500), 33_333)
                .0
        );

        tm.stop();
    }

    #[test]
    fn test_configure_then_immediate_goto_and_goto_then_immediate_abort() {
        let mock = MockMountState::idle_tracking(true, 10.0, 10.0);
        let ts = Arc::new(Timescale::default());
        let mock_factory = mock.clone();
        let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _ts, cancel| {
            Ok(Box::new(MockMountDriver {
                shared: mock_factory.clone(),
                cancel: cancel.clone(),
            }))
        });
        let (handle, join) = MountHandle::start_internal(ts, None, factory, fast_timings());
        let tm = TestMount {
            handle,
            join: Some(join),
        };

        // configure(Some) immediately followed by goto() must NOT drop the GoTo.
        mock.lock().unwrap().slew_polls_remaining = 2;
        tm.handle
            .configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
        tm.handle.goto(70.0, 20.0);
        wait_until(
            || mock.lock().unwrap().goto_calls.len() == 1,
            Duration::from_secs(2),
        );

        // Wait until settled, then issue goto() immediately followed by abort():
        // cmd_seq bumps in abort(), so the superseded GoTo never commands motors.
        tm.handle.abort();
        wait_until(
            || !tm.handle.is_physically_slewing() && !tm.handle.is_abort_pending(),
            Duration::from_secs(2),
        );
        let gotos_before = mock.lock().unwrap().goto_calls.len();
        tm.handle.goto(90.0, 30.0);
        tm.handle.abort();
        wait_until(
            || !tm.handle.is_abort_pending() && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        sleep(Duration::from_millis(20));
        assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_before);
        assert!(!tm.handle.is_goto_active());
        assert!(!tm.handle.is_physically_slewing());

        tm.stop();
    }

    #[test]
    fn test_horizon_safety_floor_unpark_gps_respect_and_no_false_frame_drop() {
        let mock = MockMountState::idle_tracking(true, 0.0, 0.0);
        mock.lock().unwrap().status.is_parked = true;

        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        assert_eq!(mock.lock().unwrap().unpark_calls, 1);
        assert_eq!(mock.lock().unwrap().site_sync_calls, 0);

        handle.set_site_location(Some(89.9), Some(0.0));
        handle.goto(0.0, -45.0);
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);
        assert!(
            handle
                .telemetry()
                .notice
                .unwrap()
                .contains("below horizon limit")
        );
        assert!(!handle.frame_fence(SystemTime::now(), 500_000).0);

        tm.stop();
    }

    #[test]
    fn test_goto_while_slewing_goto_rejected_and_hc_cancels_centering() {
        let mock = MockMountState::idle_tracking(false, 0.0, 0.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        mock.lock().unwrap().slew_polls_remaining = 50;
        handle.goto(30.0, 20.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );

        handle.goto(40.0, 25.0);
        wait_until(
            || mock.lock().unwrap().goto_calls.len() == 2,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().abort_calls, 1);

        mock.lock().unwrap().goto_accepts = false;
        handle.goto(50.0, 30.0);
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert!(handle.telemetry().notice.unwrap().contains("rejected GoTo"));

        {
            let mut st = mock.lock().unwrap();
            st.goto_accepts = true;
            st.slew_polls_remaining = 1;
        }
        handle.goto(60.0, 30.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            Duration::from_secs(2),
        );
        mock.lock().unwrap().slew_polls_remaining = 10;
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );

        let aborts_before = mock.lock().unwrap().abort_calls;
        handle.configure(None);
        wait_until(
            || mock.lock().unwrap().abort_calls == aborts_before + 1,
            Duration::from_secs(2),
        );
        assert_eq!(handle.telemetry().state, MountUiState::Disabled);

        tm.stop();
    }

    #[test]
    fn test_silent_axis_pole_guard_altaz_vs_eq() {
        let mock_aa = MockMountState::idle_tracking(true, 0.0, 80.0);
        let tm_aa = start_mock_controller(mock_aa.clone(), fast_timings());
        tm_aa.handle.set_site_location(Some(45.0), Some(0.0));
        tm_aa
            .handle
            .on_solved(37.95, 89.26, tm_aa.handle.slew_epoch());
        wait_until(
            || mock_aa.lock().unwrap().sync_calls.len() == 1,
            Duration::from_secs(2),
        );
        assert!(tm_aa.handle.telemetry().notice.is_none());
        tm_aa.stop();

        let mock_eq = MockMountState::idle_tracking(false, 0.0, 80.0);
        let tm_eq = start_mock_controller(mock_eq.clone(), fast_timings());
        tm_eq
            .handle
            .on_solved(37.95, 89.26, tm_eq.handle.slew_epoch());
        sleep(Duration::from_millis(30));
        assert_eq!(mock_eq.lock().unwrap().sync_calls.len(), 0);
        assert!(tm_eq.handle.telemetry().notice.is_none());
        tm_eq.stop();
    }

    #[test]
    fn test_solves_do_not_flood_tcp_polling() {
        let mock = MockMountState::idle_tracking(true, 10.0, 10.0);
        let mut timings = fast_timings();
        timings.poll_interval_idle = Duration::from_millis(200);

        let tm = start_mock_controller(mock.clone(), timings);
        let polls_after_connect = mock.lock().unwrap().poll_calls;
        let ep = tm.handle.slew_epoch();

        for _ in 0..50 {
            tm.handle.on_solved(10.0, 10.0, ep);
        }
        sleep(Duration::from_millis(50));
        assert_eq!(mock.lock().unwrap().poll_calls, polls_after_connect);

        tm.stop();
    }

    #[test]
    fn test_disabled_push_to_passthrough() {
        let ts = Arc::new(Timescale::default());
        let handle = MountHandle::start(ts, None);
        assert!(!handle.is_enabled());
        assert!(!handle.is_goto_active());
        assert!(!handle.is_physically_slewing());
        assert_eq!(handle.telemetry().state, MountUiState::Disabled);
        assert!(!handle.telemetry().goto_ready);
        assert_eq!(handle.frame_fence(SystemTime::now(), 1_000_000), (false, 0));
        handle.goto(10.0, 20.0);
        assert!(!handle.is_goto_active());
        handle.shutdown();
    }

    struct SimRawState {
        ax1: f64,
        ax2: f64,
        rot: Matrix3<f64>,
        slew_polls_per_goto: usize,
        slew_polls_remaining: usize,
        goto_count: usize,
        rate_updates: usize,
        abort_calls: usize,
        fail_next_poll: bool,
        fail_connects_remaining: usize,
    }

    struct SimRawMount(Arc<Mutex<SimRawState>>);

    impl RawAxisMount for SimRawMount {
        fn model_name(&self) -> &str {
            "SimClassB"
        }
        fn is_alt_az(&self) -> bool {
            true
        }
        fn read_axes_rad(&mut self) -> IoResult<(f64, f64)> {
            let mut s = self.0.lock().unwrap();
            if s.fail_next_poll {
                s.fail_next_poll = false;
                return Err(Error::new(ErrorKind::TimedOut, "simulated Wi-Fi drop"));
            }
            Ok((s.ax1, s.ax2))
        }
        fn is_slewing(&mut self) -> IoResult<bool> {
            let mut s = self.0.lock().unwrap();
            if s.slew_polls_remaining > 0 {
                s.slew_polls_remaining -= 1;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn goto_axes_rad(&mut self, ax1_rad: f64, ax2_rad: f64) -> IoResult<()> {
            let mut s = self.0.lock().unwrap();
            s.ax1 = ax1_rad;
            s.ax2 = ax2_rad;
            s.slew_polls_remaining = s.slew_polls_per_goto;
            s.goto_count += 1;
            Ok(())
        }
        fn set_rates_rad_per_sec(&mut self, _r1: f64, _r2: f64) -> IoResult<()> {
            self.0.lock().unwrap().rate_updates += 1;
            Ok(())
        }
        fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
            let mut s = self.0.lock().unwrap();
            if (axis1_dir != 0 || axis2_dir != 0) && speed > 0 {
                let delta = 0.05 * (speed as f64);
                s.ax1 += (axis1_dir as f64) * delta;
                s.ax2 += (axis2_dir as f64) * delta;
            }
            Ok(())
        }
        fn abort(&mut self) -> IoResult<()> {
            let mut s = self.0.lock().unwrap();
            s.slew_polls_remaining = 0;
            s.abort_calls += 1;
            Ok(())
        }
    }

    fn solve_sim_j2000(sim: &Arc<Mutex<SimRawState>>, ts: &Timescale) -> (f64, f64) {
        let s = sim.lock().unwrap();
        let m = sph_to_unit_vec(s.ax1, s.ax2);
        let (ra_jnow, dec_jnow) = earth_vec_to_jnow(s.rot * m, Utc::now(), ts);
        precess_coordinates(ra_jnow, dec_jnow, current_julian_epoch(ts), 2000.0, ts)
    }

    fn drive_sim_calibration(handle: &MountHandle, sim: &Arc<Mutex<SimRawState>>, ts: &Timescale) {
        let base_gotos = sim.lock().unwrap().goto_count;
        for step in 0..3 {
            wait_until(
                || {
                    sim.lock().unwrap().goto_count == base_gotos + step
                        && handle.telemetry().state == MountUiState::Calibrating
                        && !handle.is_physically_slewing()
                        && handle.wants_solve.load(Ordering::Acquire)
                },
                Duration::from_secs(2),
            );
            let (ra, dec) = solve_sim_j2000(sim, ts);
            handle.on_solved(ra, dec, handle.slew_epoch());
        }
    }

    fn start_sim_class_b(
        ax1: f64,
        ax2: f64,
        rot: Matrix3<f64>,
        site: Option<(f64, f64)>,
        slew_polls_per_goto: usize,
    ) -> (Arc<Timescale>, Arc<Mutex<SimRawState>>, TestMount) {
        let ts = Arc::new(Timescale::default());
        let sim = Arc::new(Mutex::new(SimRawState {
            ax1,
            ax2,
            rot,
            slew_polls_per_goto,
            slew_polls_remaining: 0,
            goto_count: 0,
            rate_updates: 0,
            abort_calls: 0,
            fail_next_poll: false,
            fail_connects_remaining: 0,
        }));
        let sim_factory = sim.clone();
        let factory: DriverFactory = Box::new(move |cfg, _conn, _udp, ts_ref, _cancel| {
            {
                let mut s = sim_factory.lock().unwrap();
                if s.fail_connects_remaining > 0 {
                    s.fail_connects_remaining -= 1;
                    return Err(Error::new(
                        ErrorKind::ConnectionRefused,
                        "simulated reconnect failure",
                    ));
                }
            }
            Ok(Box::new(KinematicMount::new(
                SimRawMount(sim_factory.clone()),
                ts_ref.clone(),
                cfg.gem_meridian_flip,
            )))
        });
        let (handle, join) = MountHandle::start_internal(ts.clone(), None, factory, fast_timings());
        let tm = TestMount {
            handle,
            join: Some(join),
        };
        if let Some((lat, lon)) = site {
            tm.handle.set_site_location(Some(lat), Some(lon));
        }
        tm.handle
            .configure(Some(MountConfig::skywatcher("127.0.0.1", 11880)));
        wait_until(
            || tm.handle.telemetry().state == MountUiState::NeedsCalibration,
            Duration::from_secs(2),
        );
        (ts, sim, tm)
    }

    #[test]
    fn test_class_b_single_solve_unlocks_goto_auto_probes_and_chains_slew() {
        let rot = *Rotation3::from_euler_angles(0.5, -0.3, 1.1).matrix();
        let (ts, sim, tm) = start_sim_class_b(0.4, 0.7, rot, None, 2);
        assert!(!tm.handle.telemetry().goto_ready);

        // Before ANY plate solve, Class B mount MUST reject GoTo.
        tm.handle.goto(120.0, 25.0);
        wait_until(
            || !tm.handle.is_goto_active() && tm.handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().goto_count, 0);
        assert!(
            tm.handle
                .telemetry()
                .notice
                .unwrap()
                .contains("Initial plate solve required")
        );

        // A single stationary plate solve unlocks GoTo WITHOUT moving motors!
        let (ra0, dec0) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra0, dec0, tm.handle.slew_epoch());
        wait_until(
            || {
                tm.handle.telemetry().goto_ready
                    && tm.handle.telemetry().state == MountUiState::Connected
            },
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().goto_count, 0);

        // First GoTo automatically runs the 2-hop probe and chains straight into slewing to target!
        let (tgt_a_ra, tgt_a_dec) = ((ra0 + 8.0).rem_euclid(360.0), dec0);
        let (tgt_b_ra, tgt_b_dec) = (
            (ra0 + 14.0).rem_euclid(360.0),
            (dec0 + 4.0).clamp(-70.0, 70.0),
        );
        tm.handle.goto(tgt_a_ra, tgt_a_dec);
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Calibrating
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert!(tm.handle.is_goto_active());

        // Deliver initial probe solve -> triggers Axis-2-first jog (goto_count == 1).
        tm.handle.on_solved(ra0, dec0, tm.handle.slew_epoch());
        wait_until(
            || sim.lock().unwrap().goto_count == 1 && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );

        // Mid-probe retargeting updates pending target without aborting calibration or wedging epoch!
        tm.handle.goto(tgt_b_ra, tgt_b_dec);
        wait_until(
            || !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );

        let (ra1, dec1) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra1, dec1, tm.handle.slew_epoch());
        wait_until(
            || sim.lock().unwrap().goto_count == 2 && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );

        // Final probe solve fits the sky model and immediately chains coarse GoTo -> tgt_b (goto_count == 3)!
        let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra2, dec2, tm.handle.slew_epoch());
        wait_until(
            || {
                sim.lock().unwrap().goto_count == 3
                    && tm.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );

        // Post-slew solve confirms we landed on tgt_b (the retargeted destination) -> Tracking!
        let (landed_ra, landed_dec) = solve_sim_j2000(&sim, &ts);
        assert!(
            angular_separation_deg(tgt_b_ra, tgt_b_dec, landed_ra, landed_dec) < 0.25,
            "Chained GoTo did not land on retargeted destination"
        );
        tm.handle
            .on_solved(landed_ra, landed_dec, tm.handle.slew_epoch());
        wait_until(
            || !tm.handle.is_goto_active() && tm.handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        wait_until(
            || sim.lock().unwrap().rate_updates >= 1,
            Duration::from_secs(2),
        );

        tm.stop();
    }

    fn drive_cal_probe_steps(ts: &Timescale, sim: &Arc<Mutex<SimRawState>>, handle: &MountHandle) {
        for expected_gotos in [1usize, 2] {
            let (ra, dec) = solve_sim_j2000(sim, ts);
            handle.on_solved(ra, dec, handle.slew_epoch());
            wait_until(
                || {
                    sim.lock().unwrap().goto_count == expected_gotos
                        && !handle.is_physically_slewing()
                },
                Duration::from_secs(2),
            );
        }
    }

    #[test]
    fn test_class_b_eq_polaris_home_auto_probe_and_manual_calibrate() {
        // 1) Start dead-center on Polaris (Dec = +89.2°); +9° Axis-2 jog crosses straight over the pole!
        let (ts, sim, tm) = start_sim_class_b(
            0.2,
            89.2_f64.to_radians(),
            Matrix3::identity(),
            Some((38.0, -122.0)),
            1,
        );

        // Single Polaris solve unlocks GoTo.
        let (ra0, dec0) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra0, dec0, tm.handle.slew_epoch());
        wait_until(|| tm.handle.telemetry().goto_ready, Duration::from_secs(2));

        // Pick an Eastern target (HA = -3h, Dec = +40°) and a Western target (HA = +3h, Dec = +40°)
        // to verify BOTH unflipped East GoTo AND counterweight-down meridian flip to West!
        let lst_deg = (ts.from_datetime(Utc::now()).gast() * 15.0 - 122.0).rem_euclid(360.0);
        let east_ra = (lst_deg + 45.0).rem_euclid(360.0);
        let west_ra = (lst_deg - 45.0).rem_euclid(360.0);
        tm.handle.goto(east_ra, 40.0);
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Calibrating
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );

        drive_cal_probe_steps(&ts, &sim, &tm.handle);

        // Final probe solve fits EQ model across the pole and chains straight into East GoTo!
        let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra2, dec2, tm.handle.slew_epoch());
        wait_until(
            || {
                sim.lock().unwrap().goto_count == 3
                    && tm.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );
        let (land_ra, land_dec) = solve_sim_j2000(&sim, &ts);
        assert!(
            angular_separation_deg(east_ra, 40.0, land_ra, land_dec) < 0.25,
            "Polaris EQ auto-probe GoTo missed East target"
        );
        let east_ax2_deg = sim.lock().unwrap().ax2.to_degrees();
        tm.handle
            .on_solved(land_ra, land_dec, tm.handle.slew_epoch());
        wait_until(
            || !tm.handle.is_goto_active() && tm.handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        // Now GoTo West (HA = +3h) MUST meridian-flip pier side across the North Pole!
        tm.handle.goto(west_ra, 40.0);
        wait_until(
            || {
                sim.lock().unwrap().goto_count == 4
                    && tm.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );
        let (west_land_ra, west_land_dec) = solve_sim_j2000(&sim, &ts);
        assert!(
            angular_separation_deg(west_ra, 40.0, west_land_ra, west_land_dec) < 0.25,
            "Meridian-flipped West GoTo missed target"
        );
        let west_ax2_deg = sim.lock().unwrap().ax2.to_degrees();
        // East and West pier sides MUST be symmetric across +90° (40° vs 140°)!
        assert!(
            ((east_ax2_deg - 40.0).abs() < 1.0 && (west_ax2_deg - 140.0).abs() < 1.0)
                || ((east_ax2_deg - 140.0).abs() < 1.0 && (west_ax2_deg - 40.0).abs() < 1.0),
            "GEM East->West GoTo did not meridian flip across North Pole (east={:.1}°, west={:.1}°)",
            east_ax2_deg,
            west_ax2_deg
        );
        tm.stop();

        // 2) Direct `handle.calibrate()` finishes into Tracking without a GoTo target.
        let (ts2, sim2, tm2) = start_sim_class_b(0.5, 0.7, Matrix3::identity(), None, 1);
        tm2.handle.calibrate();
        wait_until(
            || tm2.handle.telemetry().state == MountUiState::Calibrating,
            Duration::from_secs(2),
        );
        drive_cal_probe_steps(&ts2, &sim2, &tm2.handle);
        let (ra2, dec2) = solve_sim_j2000(&sim2, &ts2);
        tm2.handle.on_solved(ra2, dec2, tm2.handle.slew_epoch());
        wait_until(
            || {
                tm2.handle.telemetry().goto_ready
                    && tm2.handle.telemetry().state == MountUiState::Tracking
            },
            Duration::from_secs(2),
        );
        tm2.stop();
    }

    #[test]
    fn test_set_tracking_class_a_and_class_b_probe_return() {
        // 1) Class A: stop_tracking -> Connected (and background solves do NOT re-enable tracking!),
        //    start_tracking -> Tracking, and `abort()` followed immediately by `set_tracking(false)`
        //    still executes the abort.
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm_a = start_mock_controller(mock.clone(), fast_timings());
        assert_eq!(tm_a.handle.telemetry().state, MountUiState::Tracking);

        tm_a.handle.set_tracking(false);
        wait_until(
            || {
                mock.lock().unwrap().stop_tracking_calls == 1
                    && tm_a.handle.telemetry().state == MountUiState::Connected
            },
            Duration::from_secs(2),
        );
        // Background solve while tracking is paused must NOT silently turn tracking back on!
        tm_a.handle.on_solved(105.0, 25.0, tm_a.handle.slew_epoch());
        sleep(Duration::from_millis(25));
        assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
        assert_eq!(tm_a.handle.telemetry().state, MountUiState::Connected);

        tm_a.handle.set_tracking(true);
        wait_until(
            || {
                mock.lock().unwrap().start_tracking_calls == 1
                    && tm_a.handle.telemetry().state == MountUiState::Tracking
            },
            Duration::from_secs(2),
        );

        // `abort()` followed immediately by `set_tracking(false)` must NOT drop the abort.
        mock.lock().unwrap().slew_polls_remaining = 50;
        tm_a.handle.goto(130.0, 30.0);
        wait_until(
            || tm_a.handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        tm_a.handle.abort();
        tm_a.handle.set_tracking(false);
        wait_until(
            || mock.lock().unwrap().abort_calls == 1 && !tm_a.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        tm_a.stop();

        // 2) Class B (uncalibrated, manually aimed): 1 plate solve + set_tracking(true)
        //    runs the 2-hop probe AND returns straight back to the aimed coordinate + tracks!
        let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.9).matrix();
        let (ts, sim, tm_b) = start_sim_class_b(0.6, 0.75, rot, None, 1);

        // Before any solve, set_tracking(true) refuses cleanly without moving motors.
        tm_b.handle.set_tracking(true);
        wait_until(
            || tm_b.handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().goto_count, 0);

        // Single solve at aimed position unlocks tracking.
        let (aim_ra, aim_dec) = solve_sim_j2000(&sim, &ts);
        tm_b.handle
            .on_solved(aim_ra, aim_dec, tm_b.handle.slew_epoch());
        wait_until(
            || tm_b.handle.telemetry().goto_ready,
            Duration::from_secs(2),
        );

        // Enabling tracking probes and chains GoTo right back to `(aim_ra, aim_dec)`!
        tm_b.handle.set_tracking(true);
        wait_until(
            || {
                tm_b.handle.telemetry().state == MountUiState::Calibrating
                    && !tm_b.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        drive_cal_probe_steps(&ts, &sim, &tm_b.handle);
        let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
        tm_b.handle.on_solved(ra2, dec2, tm_b.handle.slew_epoch());
        wait_until(
            || {
                sim.lock().unwrap().goto_count == 3
                    && tm_b.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );
        let (ret_ra, ret_dec) = solve_sim_j2000(&sim, &ts);
        assert!(
            angular_separation_deg(aim_ra, aim_dec, ret_ra, ret_dec) < 0.25,
            "Class B set_tracking(true) did not return to original aimed position"
        );
        tm_b.handle
            .on_solved(ret_ra, ret_dec, tm_b.handle.slew_epoch());
        wait_until(
            || {
                !tm_b.handle.is_goto_active()
                    && tm_b.handle.telemetry().state == MountUiState::Tracking
            },
            Duration::from_secs(2),
        );

        // Stopping & restarting tracking keeps the calibrated sky model intact!
        tm_b.handle.set_tracking(false);
        wait_until(
            || tm_b.handle.telemetry().state == MountUiState::Connected,
            Duration::from_secs(2),
        );
        let rates_before = sim.lock().unwrap().rate_updates;
        tm_b.handle.set_tracking(true);
        wait_until(
            || {
                tm_b.handle.telemetry().state == MountUiState::Tracking
                    && sim.lock().unwrap().rate_updates > rates_before
            },
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().goto_count, 3);

        tm_b.stop();
    }

    #[test]
    fn test_manual_slew_presolve_deadman_tracking_preservation_and_interrupts() {
        // 1) Class A: tracking before manual nudge -> auto-resumes tracking on release;
        //    heartbeat renewals stay idempotent on the wire; dead-man timeout auto-stops!
        let mock = MockMountState::idle_tracking(true, 100.0, 30.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        let epoch_before = tm.handle.slew_epoch();
        tm.handle.manual_slew(1, 0, 5);
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Slewing
                    && mock.lock().unwrap().manual_slew_calls == vec![(1, 0, 5)]
            },
            Duration::from_secs(2),
        );
        assert!(tm.handle.is_physically_slewing());
        assert!(tm.handle.slew_epoch() > epoch_before);

        // Renewing the same hold past deadman (120ms) keeps slewing with ZERO extra wire calls!
        for _ in 0..5 {
            sleep(Duration::from_millis(35));
            tm.handle.manual_slew(1, 0, 5);
        }
        assert_eq!(tm.handle.telemetry().state, MountUiState::Slewing);
        assert_eq!(mock.lock().unwrap().manual_slew_calls, vec![(1, 0, 5)]);

        // Stop renewing -> dead-man fires automatically, clears fence, and resumes Tracking!
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Tracking
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert_eq!(
            mock.lock().unwrap().manual_slew_calls,
            vec![(1, 0, 5), (0, 0, 0)]
        );
        assert!(mock.lock().unwrap().start_tracking_calls >= 1);

        // 2) Class A parked + stopped -> manual slew auto-unparks, stays stopped on release,
        //    and a subsequent plate solve must NOT silently turn tracking back ON!
        {
            let mut st = mock.lock().unwrap();
            st.status.is_parked = true;
            st.status.is_tracking = false;
            st.status.at_zero = true;
            st.start_tracking_calls = 0;
        }
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Parked,
            Duration::from_secs(2),
        );
        tm.handle.manual_slew(0, 1, 9);
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().unpark_calls, 1);
        tm.handle.stop_manual_slew();
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Connected
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        // Feed a plate solve far from mount coords — tracking_paused must keep tracking OFF!
        tm.handle.on_solved(150.0, 45.0, tm.handle.slew_epoch());
        sleep(Duration::from_millis(50));
        assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
        assert_eq!(tm.handle.telemetry().state, MountUiState::Connected);

        // 3) Manual slew interrupting an active GoTo aborts the GoTo and maintains sidereal tracking.
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 50;
            st.abort_calls = 0;
            st.start_tracking_calls = 0;
        }
        tm.handle.goto(120.0, 20.0);
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Slewing && tm.handle.is_goto_active(),
            Duration::from_secs(2),
        );
        tm.handle.manual_slew(-1, 0, 7);
        wait_until(
            || !tm.handle.is_goto_active() && mock.lock().unwrap().abort_calls >= 1,
            Duration::from_secs(2),
        );
        tm.handle.stop_manual_slew();
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Tracking
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert!(mock.lock().unwrap().start_tracking_calls >= 1);
        tm.stop();

        // 4) Class B with ZERO plate solves (uncalibrated strain-wave mount pointing at a tree):
        //    manual slew works immediately pre-solve, moves axes, stops cleanly, and the very
        //    next plate solve unlocks goto_ready without moving motors or starting tracking!
        let rot = *Rotation3::from_euler_angles(0.4, -0.2, 0.9).matrix();
        let (ts, sim, tm_b) = start_sim_class_b(0.2, 0.3, rot, None, 1);
        assert!(!tm_b.handle.telemetry().goto_ready);
        assert_eq!(
            tm_b.handle.telemetry().state,
            MountUiState::NeedsCalibration
        );

        tm_b.handle.manual_slew(1, 1, 8);
        wait_until(
            || {
                tm_b.handle.telemetry().state == MountUiState::Slewing
                    && sim.lock().unwrap().ax1 > 0.2
                    && sim.lock().unwrap().ax2 > 0.3
            },
            Duration::from_secs(2),
        );
        tm_b.handle.stop_manual_slew();
        wait_until(
            || {
                tm_b.handle.telemetry().state == MountUiState::NeedsCalibration
                    && !tm_b.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().rate_updates, 0);

        // Now solve the newly pointed clear patch of sky -> unlocks GoTo immediately!
        let (ra, dec) = solve_sim_j2000(&sim, &ts);
        tm_b.handle.on_solved(ra, dec, tm_b.handle.slew_epoch());
        wait_until(
            || {
                tm_b.handle.telemetry().goto_ready
                    && tm_b.handle.telemetry().state == MountUiState::Connected
            },
            Duration::from_secs(2),
        );
        assert_eq!(sim.lock().unwrap().goto_count, 0);
        assert_eq!(sim.lock().unwrap().rate_updates, 0);

        tm_b.stop();
    }

    #[test]
    fn test_configurable_goto_slew_limits_and_nan_rejection() {
        let mock = MockMountState::idle_tracking(true, 0.0, 0.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        // North pole observer: target Dec == target Altitude!
        handle.set_site_location(Some(89.99), Some(0.0));
        assert_eq!(handle.slew_limits(), (0.0, 90.0));

        // NaN and inverted limits must be ignored cleanly.
        handle.set_slew_limits(f64::NAN, 80.0);
        handle.set_slew_limits(10.0, f64::INFINITY);
        handle.set_slew_limits(80.0, 10.0);
        assert_eq!(handle.slew_limits(), (0.0, 90.0));

        // Custom 10°..=80° limits gate GoTo below 10° and above 80°.
        handle.set_slew_limits(10.0, 80.0);
        assert_eq!(handle.slew_limits(), (10.0, 80.0));

        handle.goto(0.0, 5.0);
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert!(
            handle
                .telemetry()
                .notice
                .unwrap()
                .contains("below horizon limit")
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);

        handle.goto(0.0, 85.0);
        wait_until(
            || {
                !handle.is_goto_active()
                    && handle
                        .telemetry()
                        .notice
                        .as_deref()
                        .is_some_and(|n| n.contains("above altitude limit"))
            },
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);

        // Negative lower limit allows below-horizon GoTo when explicitly requested by user.
        handle.set_slew_limits(-10.0, 90.0);
        handle.goto(0.0, -5.0);
        wait_until(
            || mock.lock().unwrap().goto_calls.len() == 1,
            Duration::from_secs(2),
        );

        tm.stop();
    }

    #[test]
    fn test_class_b_reconnect_preserves_model_double_drop_and_resets_on_clutch_slip() {
        let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.8).matrix();
        let (ts, sim, tm) = start_sim_class_b(0.5, 0.6, rot, None, 1);

        // Calibrate passively with 3 non-collinear stationary solves so mount enters Tracking.
        let step = 5.0_f64.to_radians();
        for (a1, a2) in [(0.5, 0.6), (0.5, 0.6 + step), (0.5 + step, 0.6 + step)] {
            {
                let mut s = sim.lock().unwrap();
                s.ax1 = a1;
                s.ax2 = a2;
            }
            let (ra, dec) = solve_sim_j2000(&sim, &ts);
            tm.handle.on_solved(ra, dec, tm.handle.slew_epoch());
            if a1 > 0.5 {
                break;
            }
            sleep(Duration::from_millis(1_050));
        }
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        // 1) Transient drop + 1 failed reconnect attempt + Reconnect cmd during backoff + 2nd drop
        //    before verification solve: model stays preserved, goto_ready stays false until verified,
        //    then 1 matching solve verifies & auto-resumes Tracking with zero re-probing!
        {
            let mut s = sim.lock().unwrap();
            s.fail_connects_remaining = 1;
            s.fail_next_poll = true;
        }
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Reconnecting,
            Duration::from_secs(2),
        );
        // Trigger MountCmd::Reconnect while driver is None during backoff (must not wipe saved model).
        tm.handle.set_udp_connector(None);
        wait_until(
            || tm.handle.telemetry().state == MountUiState::NeedsCalibration,
            Duration::from_secs(2),
        );
        assert!(!tm.handle.telemetry().goto_ready);

        // Trigger a 2nd Wi-Fi drop BEFORE the verification solve arrives!
        {
            let mut s = sim.lock().unwrap();
            s.fail_connects_remaining = 1;
            s.fail_next_poll = true;
        }
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Reconnecting,
            Duration::from_secs(2),
        );
        wait_until(
            || tm.handle.telemetry().state == MountUiState::NeedsCalibration,
            Duration::from_secs(2),
        );

        // 1 matching stationary plate solve verifies the restored model and auto-resumes Tracking!
        let (ra_v, dec_v) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra_v, dec_v, tm.handle.slew_epoch());
        wait_until(
            || {
                tm.handle.telemetry().goto_ready
                    && tm.handle.telemetry().state == MountUiState::Tracking
            },
            Duration::from_secs(2),
        );

        // Next GoTo goes directly to target (1 goto, 0 calibration jogs).
        let before_gotos = sim.lock().unwrap().goto_count;
        tm.handle.goto(
            (ra_v + 6.0).rem_euclid(360.0),
            (dec_v + 2.0).clamp(-70.0, 70.0),
        );
        wait_until(
            || {
                sim.lock().unwrap().goto_count == before_gotos + 1
                    && tm.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );
        let (land_ra, land_dec) = solve_sim_j2000(&sim, &ts);
        tm.handle
            .on_solved(land_ra, land_dec, tm.handle.slew_epoch());
        wait_until(
            || !tm.handle.is_goto_active() && tm.handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        // 2) Clutch slip (+4° great-circle shift) while disconnected resets model to Sample #0 -> Connected.
        {
            let mut s = sim.lock().unwrap();
            s.fail_connects_remaining = 1;
            s.fail_next_poll = true;
        }
        wait_until(
            || tm.handle.telemetry().state == MountUiState::Reconnecting,
            Duration::from_secs(2),
        );
        wait_until(
            || tm.handle.telemetry().state == MountUiState::NeedsCalibration,
            Duration::from_secs(2),
        );
        let (slip_ra, slip_dec) = solve_sim_j2000(&sim, &ts);
        let shifted_dec = if slip_dec > 0.0 {
            slip_dec - 4.0
        } else {
            slip_dec + 4.0
        };
        tm.handle
            .on_solved(slip_ra, shifted_dec, tm.handle.slew_epoch());
        wait_until(
            || {
                tm.handle.telemetry().goto_ready
                    && tm.handle.telemetry().state == MountUiState::Connected
            },
            Duration::from_secs(2),
        );

        tm.stop();
    }

    #[test]
    fn test_class_b_adaptive_probing_near_zenith_and_horizon() {
        // Use North Pole site (lat=89.99°) so Dec == Altitude with Matrix3::identity()!
        // 1) Starting at 82° alt with +ax2 = UP -> +2.5° probe -> -7.5° retreat -> scaled Az -> GoTo!
        let (ts, sim, tm) = start_sim_class_b(
            0.3,
            82.0_f64.to_radians(),
            Matrix3::identity(),
            Some((89.99, 0.0)),
            1,
        );
        let (ra0, dec0) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra0, dec0, tm.handle.slew_epoch());
        wait_until(|| tm.handle.telemetry().goto_ready, Duration::from_secs(2));

        let tgt_ra = (ra0 + 20.0).rem_euclid(360.0);
        tm.handle.goto(tgt_ra, 50.0);
        wait_until(
            || {
                tm.handle.telemetry().state == MountUiState::Calibrating
                    && !tm.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        // Initial solve -> small +2.5° probe (goto_count == 1, ax2 == 84.5° < 90°!).
        tm.handle.on_solved(ra0, dec0, tm.handle.slew_epoch());
        wait_until(
            || sim.lock().unwrap().goto_count == 1 && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        assert!((sim.lock().unwrap().ax2.to_degrees() - 84.5).abs() < 0.2);

        // Moved toward zenith -> triggers -7.5° retreat (goto_count == 2, ax2 == 77.0°!).
        let (ra1, dec1) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra1, dec1, tm.handle.slew_epoch());
        wait_until(
            || sim.lock().unwrap().goto_count == 2 && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        assert!((sim.lock().unwrap().ax2.to_degrees() - 77.0).abs() < 0.2);

        // Safe altitude -> scaled Axis-1 jog (goto_count == 3), then final solve -> GoTo (goto_count == 4)!
        let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra2, dec2, tm.handle.slew_epoch());
        wait_until(
            || sim.lock().unwrap().goto_count == 3 && !tm.handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        assert!(sim.lock().unwrap().ax1.to_degrees() > 25.0);

        let (ra3, dec3) = solve_sim_j2000(&sim, &ts);
        tm.handle.on_solved(ra3, dec3, tm.handle.slew_epoch());
        wait_until(
            || {
                sim.lock().unwrap().goto_count == 4
                    && tm.handle.telemetry().state == MountUiState::Centering
            },
            Duration::from_secs(2),
        );
        let (land_ra, land_dec) = solve_sim_j2000(&sim, &ts);
        assert!(angular_separation_deg(tgt_ra, 50.0, land_ra, land_dec) < 0.25);
        tm.stop();

        // 2) Starting at 88° alt (> 87° hard bound) refuses safely with notice and 0 motor moves.
        let (ts2, sim2, tm2) = start_sim_class_b(
            0.3,
            88.0_f64.to_radians(),
            Matrix3::identity(),
            Some((89.99, 0.0)),
            1,
        );
        let (r88, d88) = solve_sim_j2000(&sim2, &ts2);
        tm2.handle.on_solved(r88, d88, tm2.handle.slew_epoch());
        wait_until(|| tm2.handle.telemetry().goto_ready, Duration::from_secs(2));
        tm2.handle.goto(tgt_ra, 50.0);
        wait_until(
            || {
                tm2.handle.telemetry().state == MountUiState::Calibrating
                    && !tm2.handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        tm2.handle.on_solved(r88, d88, tm2.handle.slew_epoch());
        wait_until(
            || !tm2.handle.is_goto_active() && tm2.handle.telemetry().notice.is_some(),
            Duration::from_secs(2),
        );
        assert_eq!(sim2.lock().unwrap().goto_count, 0);
        tm2.stop();
    }

    #[test]
    fn test_iterative_centering_backlash_deadband_and_stall_guard() {
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        // 1) Spur-gear deadband: Coarse lands 0.55° off -> Pass 1 spends 100% taking up lash
        //    (still 0.55° off; MUST NOT abort on Pass 1!) -> Pass 2 drives engaged gear to 0.01°!
        mock.lock().unwrap().slew_polls_remaining = 1;
        handle.goto(150.0, 30.0);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        let ep0 = handle.slew_epoch();
        handle.on_solved(150.55, 30.0, ep0);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 2
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != ep0
            },
            Duration::from_secs(2),
        );
        // Pass 1 had 0.0° sky motion due to reversal deadband -> must issue Pass 2!
        let ep1 = handle.slew_epoch();
        handle.on_solved(150.55, 30.0, ep1);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 3
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != ep1
            },
            Duration::from_secs(2),
        );
        // Pass 2 lands within 1.0' (0.01°) -> finishes cleanly into Tracking!
        handle.on_solved(150.01, 30.0, handle.slew_epoch());
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 3);

        // 2) Mechanical floor stall on Pass 2 (0.20° -> 0.19°, >= 85%) exits early without Pass 3.
        mock.lock().unwrap().goto_calls.clear();
        mock.lock().unwrap().slew_polls_remaining = 1;
        handle.goto(160.0, 30.0);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        let e0 = handle.slew_epoch();
        handle.on_solved(160.40, 30.0, e0);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 2
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != e0
            },
            Duration::from_secs(2),
        );
        let e1 = handle.slew_epoch();
        handle.on_solved(160.20, 30.0, e1);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() == 3
                    && !handle.is_physically_slewing()
                    && handle.wants_solve.load(Ordering::Acquire)
                    && handle.slew_epoch() != e1
            },
            Duration::from_secs(2),
        );
        // Pass 2 barely improves (0.20° -> 0.19°): stall guard finishes without launching Pass 3!
        handle.on_solved(160.19, 30.0, handle.slew_epoch());
        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 3);

        tm.stop();
    }

    #[test]
    fn test_class_a_syncless_offset_centering_when_cm_rejected() {
        // Simulate a Class A mount with an 8° rotational Zero-Position error whose `:CM#` is
        // permanently rejected by firmware, targeting a high-declination star (Dec = +65°).
        let mock = MockMountState::idle_tracking(false, 100.0, 20.0);
        {
            let mut st = mock.lock().unwrap();
            st.sync_accepts = false;
            st.sync_reject_offset = 8.0;
        }
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        let ts = Timescale::default();

        // Mount frame is rotated +8° in RA relative to true sky (u_rb = Rz(+8°) * u_true).
        let rot_err = *Rotation3::from_euler_angles(0.0, 0.0, 8.0_f64.to_radians()).matrix();
        let target_j2000 = (120.0, 65.0);
        let (target_ra_jnow, target_dec_jnow) = j2000_to_jnow(target_j2000.0, target_j2000.1, &ts);

        mock.lock().unwrap().slew_polls_remaining = 1;
        mock.lock().unwrap().status.ra_jnow_deg = target_ra_jnow;
        mock.lock().unwrap().status.dec_jnow_deg = target_dec_jnow;
        handle.goto(target_j2000.0, target_j2000.1);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );

        // Drive closed-loop passes (Coarse + up to MAX_CENTERING_PASSES fine passes + final solve).
        let max_gotos = MAX_CENTERING_PASSES as usize + 2;
        for expected_gotos in 2..=max_gotos {
            let (rb_ra, rb_dec) = {
                let st = mock.lock().unwrap();
                (st.status.ra_jnow_deg, st.status.dec_jnow_deg)
            };
            let u_true =
                rot_err.transpose() * sph_to_unit_vec(rb_ra.to_radians(), rb_dec.to_radians());
            let (true_ra_jnow, true_dec_jnow) = unit_vec_to_sph_deg(u_true);
            let (true_ra_j2000, true_dec_j2000) = precess_coordinates(
                true_ra_jnow,
                true_dec_jnow,
                current_julian_epoch(&ts),
                2000.0,
                &ts,
            );
            let ep = handle.slew_epoch();
            handle.on_solved(true_ra_j2000, true_dec_j2000, ep);

            if expected_gotos == max_gotos
                || angular_separation_deg(
                    true_ra_j2000,
                    true_dec_j2000,
                    target_j2000.0,
                    target_j2000.1,
                ) <= GOTO_CENTERING_TOLERANCE_DEG
            {
                break;
            }
            wait_until(
                || {
                    let st = mock.lock().unwrap();
                    st.goto_calls.len() == expected_gotos
                        && !handle.is_physically_slewing()
                        && handle.wants_solve.load(Ordering::Acquire)
                        && handle.slew_epoch() != ep
                },
                Duration::from_secs(2),
            );
            // Update simulated mount readback to the commanded offset GoTo coordinate.
            let mut st = mock.lock().unwrap();
            let last_cmd = *st.goto_calls.last().unwrap();
            st.status.ra_jnow_deg = last_cmd.0;
            st.status.dec_jnow_deg = last_cmd.1;
        }

        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        // `:CM#` must only have been attempted on Pass 1, then skipped on subsequent passes!
        assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);
        let last_rb = {
            let st = mock.lock().unwrap();
            (st.status.ra_jnow_deg, st.status.dec_jnow_deg)
        };
        let final_true = unit_vec_to_sph_deg(
            rot_err.transpose() * sph_to_unit_vec(last_rb.0.to_radians(), last_rb.1.to_radians()),
        );
        assert!(
            angular_separation_deg(final_true.0, final_true.1, target_ra_jnow, target_dec_jnow)
                <= GOTO_CENTERING_TOLERANCE_DEG,
            "Syncless Class A offset centering did not converge within 1.0'"
        );

        tm.stop();
    }

    #[test]
    fn test_shutdown_and_wait_and_close_tcp_cleanly_fin() {
        // 1) `close_tcp_cleanly` drains unread RX bytes and emits clean TCP FIN (EOF, not RST).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = spawn(move || {
            let (mut peer, _) = listener.accept().unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            // Send unsolicited bytes that remain unread in client RX buffer before teardown.
            peer.write_all(b"unsolicited-aux-broadcast").unwrap();
            let mut buf = [0u8; 16];
            peer.read(&mut buf)
        });
        let mut client = connect_tcp_default("127.0.0.1", addr.port(), &MountCancel::never())
            .expect("connect_tcp_default");
        sleep(Duration::from_millis(30));
        close_tcp_cleanly(&mut client);
        drop(client);
        let peer_res = srv.join().unwrap();
        assert_eq!(
            peer_res.unwrap(),
            0,
            "Peer should observe clean EOF (FIN), not RST"
        );

        // 2) `shutdown_and_wait` cancels a stalled handshake promptly and returns true after exit.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let silent_port = silent.local_addr().unwrap().port();
        let accepted = Arc::new(AtomicBool::new(false));
        let accepted_c = accepted.clone();
        let _srv2 = spawn(move || {
            if let Ok((mut sock, _)) = silent.accept() {
                accepted_c.store(true, Ordering::Release);
                sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let mut b = [0u8; 64];
                while let Ok(n) = sock.read(&mut b) {
                    if n == 0 {
                        break;
                    }
                }
            }
        });
        let ts = Arc::new(Timescale::default());
        let handle = MountHandle::start(ts, None);
        handle.configure(Some(MountConfig::celestron_aux("127.0.0.1", silent_port)));
        wait_until(|| accepted.load(Ordering::Acquire), Duration::from_secs(2));
        let t0 = Instant::now();
        assert!(
            handle.shutdown_and_wait(Duration::from_millis(1_500)),
            "shutdown_and_wait should complete promptly during stalled handshake"
        );
        assert!(
            t0.elapsed() < Duration::from_millis(900),
            "Cancelled handshake took too long: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn test_suspend_resume_preserves_class_b_model_and_handles_races() {
        let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.8).matrix();
        let (ts, sim, tm) = start_sim_class_b(0.5, 0.6, rot, None, 1);
        let handle = &tm.handle;

        // Calibrate via manual calibrate -> TrackInPlace -> Tracking.
        handle.calibrate();
        drive_sim_calibration(handle, &sim, &ts);
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        let aborts_before = sim.lock().unwrap().abort_calls;

        // 1) Suspend while Class B tracking: halts host tracking, preserves model, stops reconnects.
        let ep = handle.begin_suspend();
        assert_ne!(ep, 0);
        assert!(handle.wait_until_suspended(ep, Duration::from_secs(1)));
        assert!(
            sim.lock().unwrap().abort_calls > aborts_before,
            "Suspend must halt Class B host tracking"
        );
        assert_eq!(handle.telemetry().state, MountUiState::Reconnecting);
        assert_eq!(
            handle.telemetry().notice.as_deref(),
            Some(SUSPENDED_MOUNT_NOTICE)
        );
        // Zero reconnect attempts while suspended.
        sleep(Duration::from_millis(80));
        assert_eq!(handle.telemetry().state, MountUiState::Reconnecting);

        // Configure(Some) arriving while suspended must NOT reconnect in background.
        handle.configure(Some(MountConfig::skywatcher("127.0.0.1", 11880)));
        sleep(Duration::from_millis(60));
        assert_eq!(handle.telemetry().state, MountUiState::Reconnecting);

        // 2) Resume: reconnects, restores saved sky model, and auto-resumes Tracking on 1st solve!
        handle.resume_connection();
        wait_until(
            || handle.telemetry().state == MountUiState::NeedsCalibration,
            Duration::from_secs(2),
        );
        let (ra_j2000, dec_j2000) = solve_sim_j2000(&sim, &ts);
        handle.on_solved(ra_j2000, dec_j2000, handle.slew_epoch());
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        // 3) Rapid < 1s bg->fg race: begin_suspend immediately followed by resume_connection
        //    must never leave the mount stranded suspended!
        let ep2 = handle.begin_suspend();
        handle.resume_connection();
        assert!(handle.wait_until_suspended(ep2, Duration::from_millis(200)));
        wait_until(
            || {
                matches!(
                    handle.telemetry().state,
                    MountUiState::Tracking | MountUiState::NeedsCalibration
                )
            },
            Duration::from_secs(2),
        );

        tm.stop();
    }

    #[test]
    fn test_reconnect_exponential_backoff_and_reset() {
        let attempts = Arc::new(Mutex::new(Vec::<Instant>::new()));
        let attempts_f = attempts.clone();
        let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _ts, _cancel| {
            attempts_f.lock().unwrap().push(Instant::now());
            Err(Error::new(
                ErrorKind::ConnectionRefused,
                "simulated offline mount",
            ))
        });
        let mut timings = fast_timings();
        timings.reconnect_backoff = Duration::from_millis(40);
        let ts = Arc::new(Timescale::default());
        let (handle, join) = MountHandle::start_internal(ts, None, factory, timings);
        let tm = TestMount {
            handle,
            join: Some(join),
        };

        tm.handle
            .configure(Some(MountConfig::celestron_aux("127.0.0.1", 2000)));
        wait_until(
            || attempts.lock().unwrap().len() >= 4,
            Duration::from_secs(2),
        );
        let times = attempts.lock().unwrap().clone();
        let gap1 = times[1].duration_since(times[0]);
        let gap2 = times[2].duration_since(times[1]);
        let gap3 = times[3].duration_since(times[2]);
        assert!(
            gap2 > gap1 && gap3 > gap2,
            "Expected exponential backoff growth: gap1={:?}, gap2={:?}, gap3={:?}",
            gap1,
            gap2,
            gap3
        );

        // Suspend + Resume resets backoff and reconnects immediately.
        let ep = tm.handle.begin_suspend();
        assert!(tm.handle.wait_until_suspended(ep, Duration::from_secs(1)));
        let count_before_resume = attempts.lock().unwrap().len();
        let t_resume = Instant::now();
        tm.handle.resume_connection();
        wait_until(
            || attempts.lock().unwrap().len() > count_before_resume,
            Duration::from_secs(1),
        );
        assert!(
            t_resume.elapsed() < Duration::from_millis(120),
            "Resume should reconnect immediately without waiting for backed-off timer"
        );

        tm.stop();
    }

    #[test]
    fn test_target_lock_drift_confirmations_cooldown_toggle_and_tracking_preservation() {
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        // 1) Initial GoTo converges within 1' -> Target Lock arms and keeps wants_solve == true.
        handle.goto(100.0, 20.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            Duration::from_secs(2),
        );
        handle.on_solved(100.0, 20.0, handle.slew_epoch());
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert!(handle.wants_solve.load(Ordering::Acquire));
        assert!(handle.target_lock_armed.load(Ordering::Acquire));
        let gotos_after_initial = mock.lock().unwrap().goto_calls.len();

        // Wait past fast cooldown (40 ms).
        sleep(Duration::from_millis(60));

        // 2) Drift <= 3.0' is ignored; 2 solves > 3.0' are not enough (needs 3).
        let ep = handle.slew_epoch();
        handle.on_solved(100.04, 20.0, ep); // 2.4' <= 3.0'
        handle.on_solved(100.12, 20.0, ep); // 7.2' (confirm 1/3)
        handle.on_solved(100.12, 20.0, ep); // 7.2' (confirm 2/3)
        sleep(Duration::from_millis(40));
        assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_after_initial);

        // 3) 3rd solve > 3.0' triggers fine recenter bump and re-arms on convergence.
        handle.on_solved(100.12, 20.0, ep);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() > gotos_after_initial
                    && handle.telemetry().state == MountUiState::Centering
                    && handle.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        handle.on_solved(100.0, 20.0, handle.slew_epoch());
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert!(handle.target_lock_armed.load(Ordering::Acquire));
        let gotos_after_recenter = mock.lock().unwrap().goto_calls.len();

        // 4) Live toggle keep_target_centered OFF -> disarms lock (keeps tracking); ON -> re-arms!
        let mut cfg_off = MountConfig::ioptron("127.0.0.1", 8899);
        cfg_off.keep_target_centered = false;
        handle.configure(Some(cfg_off));
        wait_until(
            || !handle.target_lock_armed.load(Ordering::Acquire),
            Duration::from_secs(2),
        );
        assert_eq!(handle.telemetry().state, MountUiState::Tracking);

        handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
        wait_until(
            || handle.target_lock_armed.load(Ordering::Acquire),
            Duration::from_secs(2),
        );

        // 5) 3 consecutive > 2.0° solves (manual clutch push) disarm Target Lock without slewing,
        //    syncing in background while keeping sidereal tracking.
        sleep(Duration::from_millis(60));
        let syncs_before_jump = mock.lock().unwrap().sync_calls.len();
        let ep2 = handle.slew_epoch();
        for _ in 0..3 {
            handle.on_solved(105.0, 20.0, ep2);
        }
        wait_until(
            || !handle.target_lock_armed.load(Ordering::Acquire),
            Duration::from_secs(2),
        );
        wait_until(
            || mock.lock().unwrap().sync_calls.len() > syncs_before_jump,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_after_recenter);
        assert_eq!(handle.telemetry().state, MountUiState::Tracking);

        // 6) Clear target during active GoTo slew aborts the slew AND maintains sidereal tracking.
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 50;
            st.abort_calls = 0;
        }
        handle.goto(110.0, 25.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing && handle.is_goto_active(),
            Duration::from_secs(2),
        );
        handle.clear_target();
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && !handle.is_goto_active()
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert!(mock.lock().unwrap().abort_calls >= 1);
        assert!(!handle.target_lock_armed.load(Ordering::Acquire));

        // 7) Abort during active GoTo slew also maintains sidereal tracking and disarms Target Lock.
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 50;
            st.abort_calls = 0;
        }
        handle.goto(115.0, 30.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        handle.abort();
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && !handle.is_goto_active()
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert!(mock.lock().unwrap().abort_calls >= 1);
        assert!(!handle.target_lock_armed.load(Ordering::Acquire));

        // 8) TargetPixelChanged disarms Target Lock without moving motors.
        handle.goto(120.0, 20.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            Duration::from_secs(2),
        );
        handle.on_solved(120.0, 20.0, handle.slew_epoch());
        wait_until(
            || handle.target_lock_armed.load(Ordering::Acquire),
            Duration::from_secs(2),
        );
        handle.notify_target_pixel_changed();
        wait_until(
            || !handle.target_lock_armed.load(Ordering::Acquire),
            Duration::from_secs(2),
        );
        assert_eq!(handle.telemetry().state, MountUiState::Tracking);

        tm.stop();
    }

    #[test]
    fn test_target_lock_stall_no_loop_and_syncless_fallback() {
        // 1) Stalled GoTo finishing > 3.0' must NOT arm Target Lock (prevents infinite recenter loop).
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;
        handle.goto(100.0, 20.0);
        for _ in 0..=MAX_CENTERING_PASSES {
            wait_until(
                || {
                    handle.telemetry().state == MountUiState::Tracking
                        || (handle.telemetry().state == MountUiState::Centering
                            && handle.wants_solve.load(Ordering::Acquire))
                },
                Duration::from_secs(2),
            );
            if handle.telemetry().state == MountUiState::Tracking {
                break;
            }
            let prev_gotos = mock.lock().unwrap().goto_calls.len();
            handle.on_solved(100.1, 20.0, handle.slew_epoch()); // 6' stuck error
            wait_until(
                || {
                    handle.telemetry().state == MountUiState::Tracking
                        || mock.lock().unwrap().goto_calls.len() > prev_gotos
                },
                Duration::from_secs(2),
            );
            if handle.telemetry().state == MountUiState::Tracking {
                break;
            }
        }
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert!(!handle.target_lock_armed.load(Ordering::Acquire));
        tm.stop();

        // 2) Syncless Class A offset fallback works during Target Lock even when sync_rejected == true.
        let mock2 = MockMountState::idle_tracking(true, 100.0, 20.0);
        {
            let mut st = mock2.lock().unwrap();
            st.sync_accepts = false;
            st.sync_reject_offset = 0.5;
        }
        let tm2 = start_mock_controller(mock2.clone(), fast_timings());
        let h2 = &tm2.handle;
        h2.goto(100.0, 20.0);
        wait_until(
            || {
                h2.telemetry().state == MountUiState::Centering
                    && h2.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        // Pass 0 off by 0.2° triggers sync rejection + syncless offset fine GoTo.
        h2.on_solved(100.2, 20.0, h2.slew_epoch());
        wait_until(
            || {
                mock2.lock().unwrap().goto_calls.len() >= 2
                    && h2.telemetry().state == MountUiState::Centering
                    && h2.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        // Converge -> Target Lock arms despite sync_rejected == true.
        h2.on_solved(100.0, 20.0, h2.slew_epoch());
        wait_until(
            || h2.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert!(h2.target_lock_armed.load(Ordering::Acquire));
        let gotos_before = mock2.lock().unwrap().goto_calls.len();

        sleep(Duration::from_millis(60));
        let ep = h2.slew_epoch();
        for _ in 0..3 {
            h2.on_solved(100.12, 20.0, ep);
        }
        wait_until(
            || mock2.lock().unwrap().goto_calls.len() > gotos_before,
            Duration::from_secs(2),
        );
        tm2.stop();
    }

    #[test]
    fn test_zero_position_set_goto_search_and_homing_abort() {
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        // Capabilities published in telemetry.
        let tel = handle.telemetry();
        assert!(tel.can_goto_zero);
        assert!(tel.can_search_zero);
        assert!(tel.can_set_zero);

        // 1) Set Zero Position stops tracking, pauses tracking unconditionally, and settles at AtZero with notice=None.
        handle.set_zero_position();
        wait_until(
            || handle.telemetry().state == MountUiState::AtZero,
            Duration::from_secs(2),
        );
        assert_eq!(handle.telemetry().notice, None);
        assert_eq!(mock.lock().unwrap().set_zero_calls, 1);
        assert!(mock.lock().unwrap().stop_tracking_calls >= 1);

        // 2) Search Zero Position started while already AtZero slews and finishes cleanly at AtZero (goto_active=false).
        mock.lock().unwrap().slew_polls_remaining = 4;
        handle.search_zero_position();
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        assert!(!handle.is_goto_active());
        // Clearing celestial target while Homing must NOT abort Homing.
        handle.clear_target();
        wait_until(
            || handle.telemetry().state == MountUiState::AtZero && !handle.is_physically_slewing(),
            Duration::from_secs(2),
        );
        assert_eq!(handle.telemetry().notice, None);
        assert_eq!(mock.lock().unwrap().search_zero_calls, 1);
        assert_eq!(mock.lock().unwrap().abort_calls, 0);

        // 3) Go to Zero Position aborted mid-slew leaves motors stopped (tracking_paused=true, no tracking).
        {
            let mut st = mock.lock().unwrap();
            st.status.at_zero = false;
            st.homing_finishes_at_zero = false;
            st.slew_polls_remaining = 50;
            st.start_tracking_calls = 0;
            st.stop_tracking_calls = 0;
        }
        handle.goto_zero_position();
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        handle.abort();
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Connected
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
        assert!(mock.lock().unwrap().stop_tracking_calls >= 1);

        // 4) Parked mount refuses Set Zero Position with clear notice.
        mock.lock().unwrap().status.is_parked = true;
        wait_until(
            || handle.telemetry().state == MountUiState::Parked,
            Duration::from_secs(2),
        );
        handle.set_zero_position();
        wait_until(
            || {
                handle
                    .telemetry()
                    .notice
                    .as_deref()
                    .is_some_and(|n| n.contains("Unpark"))
            },
            Duration::from_secs(2),
        );

        // 5) Sensorless mount rejects Search Zero Position while preserving telemetry capabilities.
        mock.lock().unwrap().status.is_parked = false;
        mock.lock().unwrap().can_search_zero = false;
        wait_until(
            || handle.telemetry().state != MountUiState::Parked,
            Duration::from_secs(2),
        );
        let search_before = mock.lock().unwrap().search_zero_calls;
        handle.search_zero_position();
        wait_until(
            || {
                handle
                    .telemetry()
                    .notice
                    .as_deref()
                    .is_some_and(|n| n.contains("does not support Search Zero Position"))
            },
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().search_zero_calls, search_before);

        // 6) GotoOnly mount (e.g. HAZ31) rejects Set Zero Position without calling driver.
        mock.lock().unwrap().can_set_zero = false;
        let set_before = mock.lock().unwrap().set_zero_calls;
        handle.set_zero_position();
        wait_until(
            || {
                handle
                    .telemetry()
                    .notice
                    .as_deref()
                    .is_some_and(|n| n.contains("does not support Set Zero Position"))
            },
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().set_zero_calls, set_before);

        tm.stop();
    }

    #[test]
    fn test_target_lock_preserved_across_set_tracking_tap_manual_slew_and_abort_fence() {
        let mock = MockMountState::idle_tracking(false, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        // Arm Target Lock via converged GoTo.
        handle.goto(100.0, 20.0);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && handle.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        handle.on_solved(100.0, 20.0, handle.slew_epoch());
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && handle.target_lock_armed.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );

        // 1) Idempotent set_tracking(true) while already tracking must preserve Target Lock seq.
        handle.set_tracking(true);
        sleep(Duration::from_millis(80));
        assert!(handle.target_lock_armed.load(Ordering::Acquire));
        let gotos_before = mock.lock().unwrap().goto_calls.len();
        let ep1 = handle.slew_epoch();
        for _ in 0..3 {
            handle.on_solved(100.12, 20.0, ep1);
        }
        wait_until(
            || mock.lock().unwrap().goto_calls.len() > gotos_before,
            Duration::from_secs(2),
        );
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && handle.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        handle.on_solved(100.0, 20.0, handle.slew_epoch());
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && handle.target_lock_armed.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );

        // 2) Instant tap-and-release manual_slew + stop_manual_slew (before controller observes
        //    goal.is_active()) must preserve Target Lock seq rather than orphaning it.
        handle.manual_slew(1, 0, 5);
        handle.stop_manual_slew();
        sleep(Duration::from_millis(80));
        // If controller never ran ManualSlewing, Target Lock must remain armed and responsive.
        if mock.lock().unwrap().manual_slew_calls.is_empty() {
            assert!(handle.target_lock_armed.load(Ordering::Acquire));
            let gotos_before_tap = mock.lock().unwrap().goto_calls.len();
            let ep2 = handle.slew_epoch();
            for _ in 0..3 {
                handle.on_solved(100.12, 20.0, ep2);
            }
            wait_until(
                || mock.lock().unwrap().goto_calls.len() > gotos_before_tap,
                Duration::from_secs(2),
            );
            wait_until(
                || {
                    handle.telemetry().state == MountUiState::Centering
                        && handle.wants_solve.load(Ordering::Acquire)
                },
                Duration::from_secs(2),
            );
            handle.on_solved(100.0, 20.0, handle.slew_epoch());
            wait_until(
                || handle.telemetry().state == MountUiState::Tracking,
                Duration::from_secs(2),
            );
        }

        // 3) Aborting an active slew must keep `frame_fence` (physically_slewing) raised while
        //    `start_tracking()` settles deceleration (e.g. Class B `wait_until_stopped()`).
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 50;
            st.start_tracking_calls = 0;
            st.start_tracking_delay = Duration::from_millis(120);
        }
        handle.goto(110.0, 25.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        handle.abort();
        wait_until(
            || mock.lock().unwrap().start_tracking_calls >= 1,
            Duration::from_secs(2),
        );
        assert!(handle.is_physically_slewing());
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );

        tm.stop();
    }

    #[test]
    fn test_five_centering_passes_and_ten_sec_target_lock_cooldown() {
        assert_eq!(
            ControllerTimings::default().target_lock_cooldown,
            Duration::from_secs(10)
        );
        assert_eq!(MAX_CENTERING_PASSES, 5);

        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let tm = start_mock_controller(mock.clone(), fast_timings());
        let handle = &tm.handle;

        handle.goto(100.0, 20.0);
        // Simulate steady contraction (each pass halves error) requiring 5 fine passes to converge:
        // coarse: 1.6°, pass 1: 0.8°, pass 2: 0.4°, pass 3: 0.2°, pass 4: 0.08°, pass 5: 0.0°
        let errs = [1.6_f64, 0.8, 0.4, 0.2, 0.08, 0.0];
        for (i, &err) in errs.iter().enumerate() {
            let expected_gotos = i + 1;
            wait_until(
                || {
                    mock.lock().unwrap().goto_calls.len() == expected_gotos
                        && handle.telemetry().state == MountUiState::Centering
                        && handle.wants_solve.load(Ordering::Acquire)
                },
                Duration::from_secs(2),
            );
            handle.on_solved(100.0 + err, 20.0, handle.slew_epoch());
        }

        wait_until(
            || !handle.is_goto_active() && handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        assert_eq!(mock.lock().unwrap().goto_calls.len(), 6);
        assert!(handle.target_lock_armed.load(Ordering::Acquire));
        tm.stop();
    }

    #[test]
    fn test_class_b_physical_move_resets_cleanly_in_idle_and_mid_goto() {
        let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.9).matrix();
        let (ts, sim, tm) = start_sim_class_b(0.5, 0.6, rot, None, 1);
        let handle = &tm.handle;

        handle.calibrate();
        drive_sim_calibration(handle, &sim, &ts);
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );

        // 1) Arm Target Lock on current target, then physically rotate the mount 15° (clutch slip).
        let (ra_fin, dec_fin) = solve_sim_j2000(&sim, &ts);
        handle.goto(ra_fin, dec_fin);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && handle.wants_solve.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );
        let (ra_land, dec_land) = solve_sim_j2000(&sim, &ts);
        handle.on_solved(ra_land, dec_land, handle.slew_epoch());
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && handle.target_lock_armed.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );

        let moved_rot =
            *Rotation3::from_euler_angles(0.4, -0.25, 0.9 + 15.0_f64.to_radians()).matrix();
        sim.lock().unwrap().rot = moved_rot;
        let (moved_ra, moved_dec) = solve_sim_j2000(&sim, &ts);
        let ep = handle.slew_epoch();
        for _ in 0..3 {
            handle.on_solved(moved_ra, moved_dec, ep);
        }
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Connected
                    && handle.telemetry().goto_ready
                    && handle
                        .telemetry()
                        .notice
                        .as_deref()
                        .is_some_and(|n| n.contains("Mount moved"))
            },
            Duration::from_secs(2),
        );
        let notice_idle = handle.telemetry().notice.unwrap_or_default();
        assert!(!notice_idle.contains("rejected sync"));

        // 2) Next GoTo automatically re-calibrates on the moved orientation and enters Centering.
        let tgt = (
            (moved_ra + 8.0).rem_euclid(360.0),
            moved_dec.clamp(-60.0, 60.0),
        );
        handle.goto(tgt.0, tgt.1);
        drive_sim_calibration(handle, &sim, &ts);
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Centering
                    && handle.wants_solve.load(Ordering::Acquire)
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );

        // 3) Simulate a clutch slip mid-GoTo (before post-stop centering solve): controller must
        //    chain directly into auto-recalibration without ever showing "Mount rejected sync"!
        let moved_rot_2 =
            *Rotation3::from_euler_angles(0.4, -0.25, 0.9 + 35.0_f64.to_radians()).matrix();
        sim.lock().unwrap().rot = moved_rot_2;
        let (slipped_ra, slipped_dec) = solve_sim_j2000(&sim, &ts);
        handle.on_solved(slipped_ra, slipped_dec, handle.slew_epoch());
        wait_until(
            || handle.telemetry().state == MountUiState::Calibrating && handle.is_goto_active(),
            Duration::from_secs(2),
        );
        let notice_mid = handle.telemetry().notice.unwrap_or_default();
        assert!(!notice_mid.contains("rejected sync"));

        tm.stop();
    }

    #[test]
    fn test_disconnect_and_endpoint_switch_cancel_poll_and_abort_slew() {
        let mock = MockMountState::idle_tracking(true, 45.0, 15.0);
        let in_slow_connect = Arc::new(AtomicBool::new(false));
        let connect_b_calls = Arc::new(AtomicU64::new(0));
        let ts = Arc::new(Timescale::default());
        let mock_factory = mock.clone();
        let in_slow_factory = in_slow_connect.clone();
        let connect_b_factory = connect_b_calls.clone();

        let factory: DriverFactory = Box::new(move |cfg, _conn, _udp, _ts, cancel| {
            if cfg.port == 9999 {
                in_slow_factory.store(true, Ordering::Release);
                let deadline = Instant::now() + MOUNT_CONNECT_TIMEOUT;
                while Instant::now() < deadline {
                    if cancel.is_cancelled() {
                        in_slow_factory.store(false, Ordering::Release);
                        return Err(cancelled_err());
                    }
                    sleep(Duration::from_millis(5));
                }
                in_slow_factory.store(false, Ordering::Release);
                return Err(Error::new(ErrorKind::TimedOut, "slow connect timed out"));
            }
            if cfg.port == 8900 {
                connect_b_factory.fetch_add(1, Ordering::AcqRel);
            }
            Ok(Box::new(MockMountDriver {
                shared: mock_factory.clone(),
                cancel: cancel.clone(),
            }))
        });

        let (handle, join) = MountHandle::start_internal(ts, None, factory, fast_timings());
        let tm = TestMount {
            handle,
            join: Some(join),
        };
        let handle = &tm.handle;

        // 1) Disconnect (`configure(None)`) while `poll()` is blocked mid-slew must cancel `poll()`,
        //    route to `Teardown` (not `Reconnect`), and invoke `driver.abort()` before dropping!
        handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(2),
        );
        mock.lock().unwrap().slew_polls_remaining = 50;
        handle.goto(60.0, 20.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            Duration::from_secs(2),
        );
        mock.lock().unwrap().block_poll_until_cancel = true;
        wait_until(
            || mock.lock().unwrap().in_blocked_poll,
            Duration::from_secs(2),
        );

        let t0 = Instant::now();
        handle.configure(None);
        wait_until(
            || {
                !mock.lock().unwrap().in_blocked_poll
                    && mock.lock().unwrap().abort_calls == 1
                    && handle.telemetry().state == MountUiState::Disabled
            },
            Duration::from_secs(1),
        );
        assert!(t0.elapsed() < Duration::from_millis(400));
        mock.lock().unwrap().block_poll_until_cancel = false;

        // 2) Switching endpoint while stuck in a 3s connect on `port = 9999` cancels promptly
        //    and connects `port = 8900` without waiting out the 3s timeout.
        handle.configure(Some(MountConfig::ioptron("127.0.0.1", 9999)));
        wait_until(
            || in_slow_connect.load(Ordering::Acquire),
            Duration::from_secs(2),
        );
        let t_switch = Instant::now();
        handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8900)));
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            Duration::from_secs(1),
        );
        assert!(t_switch.elapsed() < Duration::from_millis(400));
        assert_eq!(connect_b_calls.load(Ordering::Acquire), 1);

        // 3) Same-endpoint live config update (`keep_target_centered`) must NOT bump `config_gen`
        //    or trigger a reconnect.
        let mut live_cfg = MountConfig::ioptron("127.0.0.1", 8900);
        live_cfg.keep_target_centered = false;
        handle.configure(Some(live_cfg));
        sleep(Duration::from_millis(50));
        assert_eq!(connect_b_calls.load(Ordering::Acquire), 1);
        assert_eq!(handle.telemetry().state, MountUiState::Tracking);

        // 4) `shutdown()` is idempotent across repeated calls (e.g. `stop_engine_locked` + `Engine::drop`).
        assert!(handle.shutdown_and_wait(Duration::from_secs(1)));
        let (_, seq_after_first) = handle.telemetry_with_seq();
        handle.shutdown();
        let (_, seq_after_second) = handle.telemetry_with_seq();
        assert_eq!(seq_after_first, seq_after_second);
    }

    #[test]
    fn jnow_to_j2000_roundtrip_and_transport_sky_coord() {
        let ts = Arc::new(Timescale::default());
        let (ra_jnow, dec_jnow) = j2000_to_jnow(123.456, 37.89, &ts);
        let (ra_rt, dec_rt) = jnow_to_j2000(ra_jnow, dec_jnow, &ts);
        assert!(angular_separation_deg(123.456, 37.89, ra_rt, dec_rt) < 1e-4);

        // Transporting an optical center 5 deg South of target along a +30 deg RA slew preserves the 5 deg separation.
        let (c_ra, c_dec) = transport_sky_coord(100.0, 20.0, 130.0, 20.0, 100.0, 15.0);
        assert!(angular_separation_deg(130.0, 20.0, c_ra, c_dec) - 5.0 < 1e-3);
        assert!((c_dec - 15.0).abs() < 0.5);
    }

    #[test]
    fn active_estimate_tracks_slew_without_snapback_and_handles_class_a_offset() {
        const WAIT_TIMEOUT: Duration = Duration::from_secs(2);
        const EXACT_TOL_DEG: f64 = 0.05;
        const OFFSET_TOL_DEG: f64 = 0.25;

        let ts = Arc::new(Timescale::default());
        let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
        let mut timings = fast_timings();
        timings.min_solve_timeout = WAIT_TIMEOUT;
        timings.max_solve_timeout = WAIT_TIMEOUT;
        let tm = start_mock_controller(mock.clone(), timings);
        let handle = &tm.handle;
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            WAIT_TIMEOUT,
        );

        assert!(handle.active_estimate_j2000().is_none());

        // Live J2000 estimate streams during Slewing and persists post-stop until on_solved matches slew_epoch.
        let (ra1_jnow, dec1_jnow) = j2000_to_jnow(120.0, 35.0, &ts);
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 4;
            st.status.ra_jnow_deg = ra1_jnow;
            st.status.dec_jnow_deg = dec1_jnow;
        }
        handle.goto(120.0, 35.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            WAIT_TIMEOUT,
        );
        wait_until(
            || {
                handle.active_estimate_j2000().is_some_and(|(ra, dec)| {
                    angular_separation_deg(ra, dec, 120.0, 35.0) < EXACT_TOL_DEG
                })
            },
            WAIT_TIMEOUT,
        );
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            WAIT_TIMEOUT,
        );
        let post_stop_est = handle
            .active_estimate_j2000()
            .expect("estimate must persist post-stop");
        assert!(
            angular_separation_deg(post_stop_est.0, post_stop_est.1, 120.0, 35.0) < EXACT_TOL_DEG
        );

        let epoch = handle.slew_epoch();
        handle.on_solved(120.0, 35.0, epoch);
        assert!(handle.active_estimate_j2000().is_none());
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            WAIT_TIMEOUT,
        );

        // Class A syncless offset inverse maps shifted readback to true sky J2000 and persists across target #2.
        let (ra2_jnow, dec2_jnow) = j2000_to_jnow(140.0, 30.0, &ts);
        {
            let mut st = mock.lock().unwrap();
            st.sync_accepts = false;
            st.sync_reject_offset = 0.0;
            st.slew_polls_remaining = 1;
            st.status.ra_jnow_deg = ra2_jnow;
            st.status.dec_jnow_deg = dec2_jnow;
        }
        handle.goto(140.0, 30.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Centering,
            WAIT_TIMEOUT,
        );
        let ep1 = handle.slew_epoch();
        let gotos_before = mock.lock().unwrap().goto_calls.len();
        handle.on_solved(140.0, 25.0, ep1);
        wait_until(
            || {
                mock.lock().unwrap().goto_calls.len() > gotos_before
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
                    && handle.slew_epoch() > ep1
            },
            WAIT_TIMEOUT,
        );
        let fine_cmd = *mock.lock().unwrap().goto_calls.last().unwrap();
        {
            let mut st = mock.lock().unwrap();
            st.status.ra_jnow_deg = fine_cmd.0;
            st.status.dec_jnow_deg = fine_cmd.1;
        }
        wait_until(
            || {
                handle.active_estimate_j2000().is_some_and(|(ra, dec)| {
                    angular_separation_deg(ra, dec, 140.0, 30.0) < OFFSET_TOL_DEG
                })
            },
            WAIT_TIMEOUT,
        );
        let ep2 = handle.slew_epoch();
        handle.on_solved(140.0, 30.0, ep2);
        wait_until(
            || handle.telemetry().state == MountUiState::Tracking,
            WAIT_TIMEOUT,
        );

        let (ra3_jnow, dec3_jnow) = j2000_to_jnow(160.0, 30.0, &ts);
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 3;
            st.status.ra_jnow_deg = ra3_jnow;
            st.status.dec_jnow_deg = dec3_jnow;
        }
        handle.goto(160.0, 30.0);
        wait_until(
            || handle.telemetry().state == MountUiState::Slewing,
            WAIT_TIMEOUT,
        );
        let (exp_ra3, exp_dec3) = transport_sky_coord(140.0, 30.0, 140.0, 25.0, 160.0, 30.0);
        wait_until(
            || {
                handle.active_estimate_j2000().is_some_and(|(ra, dec)| {
                    angular_separation_deg(ra, dec, exp_ra3, exp_dec3) < OFFSET_TOL_DEG
                })
            },
            WAIT_TIMEOUT,
        );
    }

    #[test]
    fn class_b_uncalibrated_suppresses_active_estimate() {
        let (_ts, _sim, tm) = start_sim_class_b(0.4, 0.7, Matrix3::identity(), None, 2);
        let handle = &tm.handle;
        handle.mark_slew_started();
        sleep(fast_timings().poll_interval_idle * 3);
        assert!(handle.active_estimate_j2000().is_none());
    }

    #[test]
    fn test_reconnect_mid_centering_rearms_target_lock_and_disarms_when_far_or_cleared() {
        let rot = *Rotation3::from_euler_angles(0.35, -0.2, 0.7).matrix();
        let (ts, sim, tm) = start_sim_class_b(0.5, 0.5, rot, None, 2);
        let handle = &tm.handle;
        let wait_state = |st| wait_until(|| handle.telemetry().state == st, Duration::from_secs(2));
        let trigger_drop = || {
            let mut s = sim.lock().unwrap();
            s.fail_connects_remaining = 1;
            s.fail_next_poll = true;
            drop(s);
            wait_state(MountUiState::Reconnecting);
        };

        handle.calibrate();
        drive_sim_calibration(handle, &sim, &ts);
        wait_state(MountUiState::Tracking);

        // 1) Mid-centering poll failure (~0.48° residual) -> reconnect -> Solve #1 verifies
        //    restored sky model, resumes tracking, re-arms Target Lock, and recenters after cooldown.
        let (cur_ra, cur_dec) = solve_sim_j2000(&sim, &ts);
        let tgt_ra = (cur_ra + 8.0).rem_euclid(360.0);
        let tgt_dec = (cur_dec - 3.0).clamp(-70.0, 70.0);
        handle.goto(tgt_ra, tgt_dec);
        wait_state(MountUiState::Slewing);
        sim.lock().unwrap().ax2 += 0.48_f64.to_radians();
        trigger_drop();
        wait_state(MountUiState::NeedsCalibration);

        let (off_ra, off_dec) = solve_sim_j2000(&sim, &ts);
        let sep_before = angular_separation_deg(off_ra, off_dec, tgt_ra, tgt_dec);
        assert!(sep_before > 0.3 && sep_before < 0.7);
        handle.on_solved(off_ra, off_dec, handle.slew_epoch());
        wait_until(
            || {
                handle.telemetry().state == MountUiState::Tracking
                    && handle.target_lock_armed.load(Ordering::Acquire)
            },
            Duration::from_secs(2),
        );

        sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
        let gotos_before_lock = sim.lock().unwrap().goto_count;
        for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
            handle.on_solved(off_ra, off_dec, handle.slew_epoch());
        }
        wait_until(
            || {
                sim.lock().unwrap().goto_count > gotos_before_lock
                    && handle.telemetry().state == MountUiState::Centering
                    && !handle.is_physically_slewing()
            },
            Duration::from_secs(2),
        );
        let (centered_ra, centered_dec) = solve_sim_j2000(&sim, &ts);
        assert!(angular_separation_deg(centered_ra, centered_dec, tgt_ra, tgt_dec) < 0.02);
        handle.on_solved(centered_ra, centered_dec, handle.slew_epoch());
        wait_state(MountUiState::Tracking);

        // 2) clear_target() or abort_if_active() during reconnect prevents Target Lock re-arm.
        trigger_drop();
        handle.abort_if_active();
        wait_state(MountUiState::NeedsCalibration);
        let (v_ra, v_dec) = solve_sim_j2000(&sim, &ts);
        handle.on_solved(v_ra, v_dec, handle.slew_epoch());
        wait_state(MountUiState::Tracking);
        assert!(!handle.target_lock_armed.load(Ordering::Acquire));

        // 3) Disconnect > 2.0° from target disarms Target Lock with zero surprise slews.
        let far_tgt_ra = (v_ra + 15.0).rem_euclid(360.0);
        let (base_ax1, base_ax2) = {
            let s = sim.lock().unwrap();
            (s.ax1, s.ax2)
        };
        handle.goto(far_tgt_ra, v_dec);
        wait_state(MountUiState::Slewing);
        {
            let mut s = sim.lock().unwrap();
            s.ax1 = base_ax1 + 1.0_f64.to_radians();
            s.ax2 = base_ax2;
        }
        trigger_drop();
        wait_state(MountUiState::NeedsCalibration);
        let gotos_after_drop = sim.lock().unwrap().goto_count;
        let (short_ra, short_dec) = solve_sim_j2000(&sim, &ts);
        handle.on_solved(short_ra, short_dec, handle.slew_epoch());
        wait_state(MountUiState::Tracking);
        assert!(!handle.target_lock_armed.load(Ordering::Acquire));
        assert_eq!(sim.lock().unwrap().goto_count, gotos_after_drop);

        tm.stop();
    }
}
