// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Wireless motorized telescope mount control and closed-loop astrometric GoTo.
//!
//! Supports Class A sky-coordinate mounts (iOptron, LX200, ASCOM Alpaca) and Class B raw
//! two-axis motor controllers (Sky-Watcher SynScan, Celestron NexStar AUX) behind [`MountHandle`].

mod alpaca;
mod celestron_aux;
mod controller;
mod handle;
mod ioptron;
mod kinematic;
mod lx200;
mod net;
mod sky_model;
mod skywatcher;

use std::fmt;
use std::io::Result as IoResult;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use starfield::time::Timescale;

use crate::telescope_server::{J2000_EPOCH, current_julian_epoch, precess_coordinates};

pub use handle::{MANUAL_SLEW_MAX_SPEED, MANUAL_SLEW_MIN_SPEED, MOUNT_SHUTDOWN_GRACE, MountHandle};
pub(crate) use lx200::{
    fmt_dec_dms, fmt_ra_hms, fmt_site_lat_dm, fmt_site_lon_dm, ok_or_timeout, parse_dec_deg,
    parse_ra_deg, probe_gvp, sleep_cancellable_on,
};
pub use net::{
    ByteTransport, MAX_RESOLVE_ADDRS, MOUNT_CONNECT_TIMEOUT, MountCancel, SerialConnector,
    TcpConnector, UdpConnector, bind_and_connect_udp, cancelled_err, connect_socket_cancellable,
    connect_tcp_default, connect_tcp_with_timeout, connect_udp_default,
};
pub(crate) use net::{
    CancelSignal, TcpTransport, close_tcp_cleanly, read_exact_cancellable,
    read_until_hash_cancellable,
};

use net::{
    MIN_SOCKET_TIMEOUT, MOUNT_IO_ATTEMPT_TIMEOUT, MOUNT_IO_MAX_ATTEMPTS, MOUNT_IO_TIMEOUT,
    UdpTransport, bind_udp_to_addr, connect_tcp_stream, invalid_data,
};
use sky_model::{GimbalSkyModel, rotation_between_unit_vecs, sph_to_unit_vec, unit_vec_to_sph_deg};

const IOPTRON_DEFAULT_PORT: u16 = 8899;
const SKYWATCHER_DEFAULT_PORT: u16 = 11880;
const CELESTRON_AUX_DEFAULT_PORT: u16 = 2000;
const LX200_DEFAULT_PORT: u16 = 4030;
const ALPACA_DEFAULT_PORT: u16 = 11111;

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
    /// Class A: Unified LX200 over Wi-Fi TCP — ZWO AM3/AM5, OnStep/OnStepX, Meade, Generic (default port 4030).
    #[value(name = "lx200", alias = "zwo", alias = "onstep", alias = "meade")]
    Lx200,
    /// Class A: ASCOM Alpaca Telescope v1 over Wi-Fi HTTP/JSON (default port 11111).
    #[value(name = "alpaca", alias = "ascom")]
    Alpaca,
}

impl MountProtocol {
    /// Parses a canonical wire/UI mount protocol identifier (case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ioptron" => Some(MountProtocol::Ioptron),
            "celestron" => Some(MountProtocol::CelestronAux),
            "skywatcher" => Some(MountProtocol::SkyWatcher),
            "lx200" | "zwo" | "onstep" | "meade" => Some(MountProtocol::Lx200),
            "alpaca" | "ascom" => Some(MountProtocol::Alpaca),
            _ => None,
        }
    }

    /// Returns the default network port for this mount protocol.
    pub fn default_port(self) -> u16 {
        match self {
            MountProtocol::Ioptron => IOPTRON_DEFAULT_PORT,
            MountProtocol::SkyWatcher => SKYWATCHER_DEFAULT_PORT,
            MountProtocol::CelestronAux => CELESTRON_AUX_DEFAULT_PORT,
            MountProtocol::Lx200 => LX200_DEFAULT_PORT,
            MountProtocol::Alpaca => ALPACA_DEFAULT_PORT,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Connection endpoint for a motorized mount (network host/port or USB-serial device).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MountEndpoint {
    Network {
        host: String,
        port: u16,
    },
    /// Serial device identifier (`"vid:pid"` on Android or device path on desktop).
    /// `baud == 0` auto-probes protocol-specific baud rates.
    Serial {
        device: String,
        #[serde(default)]
        baud: u32,
    },
}

impl fmt::Display for MountEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MountEndpoint::Network { host, port } => write!(f, "{}:{}", host, port),
            MountEndpoint::Serial { device, baud: 0 } => write!(f, "usb:{}", device),
            MountEndpoint::Serial { device, baud } => write!(f, "usb:{}@{}", device, baud),
        }
    }
}

/// Runtime configuration for motorized mount control.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountConfig {
    /// Mount protocol dialect.
    pub protocol: MountProtocol,
    /// Network or serial connection endpoint.
    pub endpoint: MountEndpoint,
    /// Enforces counterweight-down GEM pier-side flips and `+10°` meridian tracking halt (`true` by default).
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

    /// Convenience constructor for a unified LX200 Wi-Fi mount (`TCP 4030` / `9998`).
    pub fn lx200(host: impl Into<String>, port: u16) -> Self {
        Self::new(MountProtocol::Lx200, host, port)
    }

    /// Constructs a network mount config with GEM meridian safety enabled.
    pub fn new(protocol: MountProtocol, host: impl Into<String>, port: u16) -> Self {
        Self {
            protocol,
            endpoint: MountEndpoint::Network {
                host: host.into(),
                port,
            },
            gem_meridian_flip: true,
        }
    }

    /// Constructs a USB-serial mount config (`baud == 0` auto-probes protocol baud rates).
    pub fn serial(protocol: MountProtocol, device: impl Into<String>, baud: u32) -> Self {
        Self {
            protocol,
            endpoint: MountEndpoint::Serial {
                device: device.into(),
                baud,
            },
            gem_meridian_flip: true,
        }
    }

    fn same_endpoint(&self, other: &Self) -> bool {
        self.protocol == other.protocol && self.endpoint == other.endpoint
    }
}

/// High-level mount state published in [`crate::engine::EngineStateData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MountUiState {
    /// Motorized mount control is not configured.
    #[default]
    Disabled,
    /// Initial connection and protocol handshake in progress.
    Connecting,
    /// Connected, stationary, and ready to accept GoTo commands.
    Connected,
    /// Connected Class B mount awaiting its initial stationary plate solve before GoTo.
    NeedsCalibration,
    /// Executing the 2-step Class B alignment calibration probe.
    Calibrating,
    /// Stationary at the mount's mechanical or registered Zero / Home Position.
    AtZero,
    /// Mount is parked.
    Parked,
    /// Physical motors are slewing or closed-loop plate-solve centering is in progress.
    Slewing,
    /// Actively tracking the sky at sidereal rate.
    Tracking,
    /// Actively tracking the sky at sidereal rate with closed-loop auto-centering armed.
    AutoCentering,
    /// Disconnected or background-suspended; waiting to reconnect.
    Reconnecting,
}

/// Sidereal vs. lunar mount tracking rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrackingRate {
    #[default]
    Sidereal,
    Lunar,
}

/// User-facing mount warning or error notice published in [`crate::engine::EngineStateData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MountNotice {
    /// Socket connection or initial protocol handshake failed.
    ConnectionError,
    /// Mount moved off target during auto-centering or post-slew settling.
    MovedOffTarget,
    /// Slew stalled or closed-loop centering failed to converge within tolerance.
    CenteringFailed,
    /// Target altitude is outside configured mount slew limits.
    TargetAltitudeLimit,
    /// Class B EQ mount reached its past-meridian tracking safety limit.
    MeridianLimit,
    /// Auto-centering stopped because mount parked, moved to zero, or stopped tracking.
    TrackingStopped,
    /// Mount firmware or controller readiness rejected a command or sync.
    CommandRejected,
    /// Class B auto-calibration failed, timed out, or started near horizon/zenith.
    CalibrationFailed,
}

/// Snapshot of mount telemetry exposed to the UI and engine state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountTelemetry {
    /// Current high-level mount state.
    pub state: MountUiState,
    /// Connected mount model identifier reported during handshake.
    pub model: Option<String>,
    /// Concise user-facing warning or error notice.
    pub notice: Option<MountNotice>,
    /// Monotonic counter incremented each time a fresh non-null `notice` is emitted.
    pub notice_seq: u32,
    /// `true` when the mount is ready to accept GoTo commands.
    pub goto_ready: bool,
    /// `true` when the connected mount supports slewing to its stored Zero / Home Position.
    pub can_goto_zero: bool,
    /// `true` when the connected mount has home sensors supporting Search Zero / Home Position.
    pub can_search_zero: bool,
    /// `true` when the connected mount supports manually setting Zero / Home Position.
    pub can_set_zero: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SafetyEvent {
    /// Tracking safety limit (+10° GEM meridian); coarse closed-loop centering may still recover.
    Tracking(MountNotice),
    /// Active slew/flip fault (e.g. stalled multi-leg flip); aborts the GoTo immediately without centering.
    Slew(MountNotice),
}

impl SafetyEvent {
    fn notice(self) -> MountNotice {
        match self {
            SafetyEvent::Tracking(n) | SafetyEvent::Slew(n) => n,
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
    SafetyHalt(MountNotice),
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
}

/// Synchronous protocol-agnostic motorized mount driver contract.
trait MountDriver: Send {
    /// Human-readable mount model name identified during handshake.
    fn model_name(&self) -> &str;
    /// Returns `true` when the mount is operating in Alt-Az geometry (`false` for Equatorial).
    fn is_alt_az(&self) -> bool;
    /// Returns `true` when the mount has a complete sky model (`true` for Class A; post-fit for Class B).
    fn is_calibrated(&self) -> bool {
        true
    }
    /// Returns `true` when the mount can accept a GoTo (`true` for Class A; after `>= 1` solve for Class B).
    fn is_goto_ready(&self) -> bool {
        true
    }
    /// Returns `true` for Class B mounts whose sidereal tracking rates are driven by the host.
    fn requires_host_tracking(&self) -> bool {
        false
    }
    /// Returns `true` if the mount supports slewing to its stored Zero / Home Position.
    fn can_goto_zero(&self) -> bool {
        false
    }
    /// Returns `true` if the mount has home sensors supporting Search Zero / Home Position.
    fn can_search_zero(&self) -> bool {
        false
    }
    /// Returns `true` if the mount supports manually setting Zero / Home Position.
    fn can_set_zero(&self) -> bool {
        false
    }
    /// Registers the current orientation as Zero Position (`Ok(false)` if unsupported/refused).
    fn set_zero_position(&mut self) -> IoResult<bool> {
        Ok(false)
    }
    /// Starts slewing to stored Zero Position (`Ok(false)` if unsupported/refused).
    fn goto_zero_position(&mut self) -> IoResult<bool> {
        Ok(false)
    }
    /// Starts a mechanical home-sensor search for Zero Position (`Ok(false)` if unsupported/refused).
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
    /// Polls current motion flags and JNow pointing coordinates (refreshing Class B tracking rates).
    fn poll(&mut self) -> IoResult<MountRawStatus>;
    /// Commands a slew to `(ra_deg, dec_deg)` JNow (`centering` preserves current pier side; `Ok(false)` if refused).
    fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, centering: bool) -> IoResult<bool>;
    /// Syncs pointing alignment to `(ra_deg, dec_deg)` JNow, returning `Ok(Err(SyncRejection))` if rejected.
    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>>;
    /// Enables tracking.
    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome>;
    /// Stops tracking (`Ok(false)` if refused by firmware).
    fn stop_tracking(&mut self) -> IoResult<bool>;
    /// Selects sidereal vs. lunar tracking rate.
    fn set_tracking_rate(&mut self, _rate: TrackingRate) -> IoResult<()> {
        Ok(())
    }
    /// Bounded, non-cancellable emergency halt of all active mount motion.
    fn abort(&mut self) -> IoResult<()>;
    /// Unparks the mount (`Ok(false)` if refused by firmware).
    fn unpark(&mut self) -> IoResult<bool>;
    /// Seeds observer latitude/longitude (degrees, East positive) and UTC Unix timestamp (ms).
    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, utc_ms: i64) -> IoResult<()>;
    /// Relative axis slew in radians for Class B mini-calibration.
    fn jog_axes_rad(&mut self, _d_ax1: f64, _d_ax2: f64) -> IoResult<bool> {
        Ok(false)
    }
    /// Commands continuous directional manual slewing (`axis*_dir` in `-1..=1`, `speed` in `1..=9`),
    /// or stops when `(0, 0, _)` or `speed == 0`.
    fn manual_slew(&mut self, _axis1_dir: i8, _axis2_dir: i8, _speed: u8) -> IoResult<()> {
        Ok(())
    }
}

/// Exact 3D great-circle angular separation in degrees (immune to 0h/24h wrap & poles).
pub(crate) fn angular_separation_deg(
    ra1_deg: f64,
    dec1_deg: f64,
    ra2_deg: f64,
    dec2_deg: f64,
) -> f64 {
    let v1 = sph_to_unit_vec(ra1_deg.to_radians(), dec1_deg.to_radians());
    let v2 = sph_to_unit_vec(ra2_deg.to_radians(), dec2_deg.to_radians());
    v1.cross(&v2)
        .norm()
        .atan2(v1.dot(&v2).clamp(-1.0, 1.0))
        .to_degrees()
}

/// Transports `pt` by the shortest 3D rotation mapping `from` onto `to` (`R(u_from -> u_to) * u_pt`).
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

pub(crate) fn j2000_to_jnow(ra_deg: f64, dec_deg: f64, ts: &Timescale) -> (f64, f64) {
    precess_coordinates(ra_deg, dec_deg, J2000_EPOCH, current_julian_epoch(ts), ts)
}

pub(crate) fn jnow_to_j2000(ra_deg: f64, dec_deg: f64, ts: &Timescale) -> (f64, f64) {
    precess_coordinates(ra_deg, dec_deg, current_julian_epoch(ts), J2000_EPOCH, ts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_angular_separation_wrap_and_poles() {
        assert!((angular_separation_deg(359.99, 0.0, 0.01, 0.0) - 0.02).abs() < 1e-6);
        assert!((angular_separation_deg(0.0, 89.9, 180.0, 89.9) - 0.2).abs() < 1e-6);
        assert!(angular_separation_deg(123.456, -45.678, 123.456, -45.678) < 1e-9);
    }

    #[test]
    fn jnow_to_j2000_roundtrip_and_transport_sky_coord() {
        let ts = Timescale::default();
        let (ra_jnow, dec_jnow) = j2000_to_jnow(123.456, 37.89, &ts);
        let (ra_rt, dec_rt) = jnow_to_j2000(ra_jnow, dec_jnow, &ts);
        assert!(angular_separation_deg(123.456, 37.89, ra_rt, dec_rt) < 1e-4);

        // Transporting an optical center 5 deg South of target along a +30 deg RA slew preserves the 5 deg separation.
        let (c_ra, c_dec) = transport_sky_coord(100.0, 20.0, 130.0, 20.0, 100.0, 15.0);
        assert!(angular_separation_deg(130.0, 20.0, c_ra, c_dec) - 5.0 < 1e-3);
        assert!((c_dec - 15.0).abs() < 0.5);
    }
}
