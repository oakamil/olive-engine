// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Class A ASCOM Alpaca Telescope v1 Wi-Fi HTTP/JSON mount driver (default port `11111`).
//!
//! Uses a minimal blocking HTTP/1.1 keep-alive client over Olive's [`TcpConnector`] so Android
//! and iOS Wi-Fi socket binding and [`MountCancel`] work with zero extra HTTP dependencies.

use std::io::{Error, ErrorKind, Result as IoResult};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Datelike, Timelike};
use log::{debug, info, trace, warn};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use starfield::time::Timescale;

use crate::alpaca_server::OLIVE_ALPACA_UNIQUE_ID;
use crate::telescope_server::{current_julian_epoch, precess_coordinates};

use super::{
    ByteTransport, MANUAL_SLEW_MAX_SPEED, MANUAL_SLEW_MIN_SPEED, MIN_SOCKET_TIMEOUT,
    MOUNT_IO_TIMEOUT, MountCancel, MountDriver, MountRawStatus, StartTrackingOutcome,
    SyncRejection, TcpConnector, TcpTransport, TrackingRate, angular_separation_deg, cancelled_err,
    connect_tcp_stream, invalid_data, sleep_cancellable_on,
};

const ALPACA_CLIENT_ID: u32 = 42;
const CONNECT_PROP_TIMEOUT: Duration = Duration::from_secs(6);
const UNPARK_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const UNPARK_POLL_INTERVAL: Duration = Duration::from_millis(100);
const ABORT_BUDGET: Duration = Duration::from_secs(1);
const HTTP_READ_SLICE: Duration = Duration::from_millis(100);
const MAX_HTTP_HEADER_BYTES: usize = 8 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;

const ERR_INVALID_OPERATION: i32 = 1035;
const DRIVE_RATE_SIDEREAL: i32 = 0;
const DRIVE_RATE_LUNAR: i32 = 1;

/// Desired manual slew rates (deg/s) for UI speeds `1..=9` (~1x to ~1200x sidereal),
/// clamped/snapped onto each axis's advertised ASCOM `AxisRates`.
const TARGET_MANUAL_RATES_DEG_PER_SEC: [f64; 9] =
    [0.0042, 0.0083, 0.0167, 0.0333, 0.1, 0.25, 0.75, 2.0, 5.0];

#[derive(Deserialize)]
struct AlpacaEnvelope {
    #[serde(rename = "Value", default)]
    value: Option<serde_json::Value>,
    #[serde(rename = "ErrorNumber", default)]
    error_number: i32,
    #[serde(rename = "ErrorMessage", default)]
    error_message: String,
}

#[derive(Deserialize)]
struct ConfiguredDevice {
    #[serde(rename = "DeviceType", default)]
    device_type: String,
    #[serde(rename = "DeviceNumber", default)]
    device_number: u32,
    #[serde(rename = "UniqueID", default)]
    unique_id: String,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct AxisRate {
    #[serde(rename = "Minimum")]
    minimum: f64,
    #[serde(rename = "Maximum")]
    maximum: f64,
}

#[derive(Debug)]
enum AlpacaResult<T> {
    Ok(T),
    Error { number: i32, message: String },
}

struct AlpacaHttpClient {
    host: String,
    port: u16,
    host_header: String,
    connector: Option<TcpConnector>,
    stream: Option<TcpTransport>,
    rx_buf: Vec<u8>,
    tx_id: u32,
}

impl AlpacaHttpClient {
    fn new(host: &str, port: u16, connector: Option<&TcpConnector>) -> Self {
        let bare_host = host.trim_start_matches('[').trim_end_matches(']');
        let host_header = if bare_host.contains(':') {
            format!("[{}]:{}", bare_host, port)
        } else {
            format!("{}:{}", bare_host, port)
        };
        Self {
            host: bare_host.to_string(),
            port,
            host_header,
            connector: connector.cloned(),
            stream: None,
            rx_buf: Vec::new(),
            tx_id: 0,
        }
    }

    fn next_tx_id(&mut self) -> u32 {
        self.tx_id = self.tx_id.wrapping_add(1).max(1);
        self.tx_id
    }

    fn drop_stream(&mut self) {
        self.stream = None;
        self.rx_buf.clear();
    }

    fn ensure_stream(&mut self, deadline: Instant, cancel: &MountCancel) -> IoResult<bool> {
        if self.stream.is_some() {
            return Ok(true);
        }
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        if deadline.saturating_duration_since(Instant::now()).is_zero() {
            return Err(Error::new(
                ErrorKind::TimedOut,
                "Alpaca TCP connect budget expired",
            ));
        }
        let bounded = cancel.with_deadline(deadline);
        let sock =
            match connect_tcp_stream(&self.host, self.port, self.connector.as_ref(), &bounded) {
                Ok(s) => s,
                Err(e) if e.kind() == ErrorKind::Interrupted && !cancel.is_cancelled() => {
                    return Err(Error::new(
                        ErrorKind::TimedOut,
                        "Alpaca TCP connect timed out",
                    ));
                }
                Err(e) => return Err(e),
            };
        self.stream = Some(TcpTransport::new(sock));
        self.rx_buf.clear();
        Ok(false)
    }

    fn request(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&str>,
        deadline: Instant,
        cancel: &MountCancel,
    ) -> IoResult<(u16, Vec<u8>)> {
        for attempt in 0..2 {
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            let reused = self.ensure_stream(deadline, cancel)?;
            let mut rx_bytes = 0usize;
            match self.exchange_once(method, path, body, deadline, cancel, &mut rx_bytes) {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    self.drop_stream();
                    let stale_keepalive = attempt == 0
                        && reused
                        && rx_bytes == 0
                        && !cancel.is_cancelled()
                        && matches!(
                            e.kind(),
                            ErrorKind::UnexpectedEof
                                | ErrorKind::ConnectionReset
                                | ErrorKind::BrokenPipe
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::NotConnected
                        );
                    if stale_keepalive {
                        debug!("Alpaca keep-alive socket closed by peer; reconnecting");
                        continue;
                    }
                    return Err(e);
                }
            }
        }
        unreachable!()
    }

    fn exchange_once(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&str>,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<(u16, Vec<u8>)> {
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\n\
                 Host: {}\r\n\
                 Accept: application/json\r\n\
                 Content-Type: application/x-www-form-urlencoded\r\n\
                 Content-Length: {}\r\n\
                 Connection: keep-alive\r\n\r\n\
                 {b}",
                self.host_header,
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\n\
                 Host: {}\r\n\
                 Accept: application/json\r\n\
                 Connection: keep-alive\r\n\r\n",
                self.host_header
            ),
        };
        trace!("Alpaca TX: {} {}", method, path);
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(Error::new(
                ErrorKind::TimedOut,
                "Alpaca HTTP write timed out",
            ));
        }
        let stream = self.stream.as_mut().unwrap();
        let _ = stream.set_write_timeout(Some(rem.max(MIN_SOCKET_TIMEOUT)));
        stream.write_all(req.as_bytes())?;

        // Read response headers, skipping any interim 1xx status blocks (e.g. 100 Continue).
        let (status, content_length, chunked, close_after) = loop {
            let header_end = self.read_until_bytes(
                b"\r\n\r\n",
                MAX_HTTP_HEADER_BYTES,
                deadline,
                cancel,
                rx_bytes,
            )?;
            let parsed = parse_http_headers(&self.rx_buf[..header_end - 4])?;
            self.rx_buf.drain(..header_end);
            if !(100..200).contains(&parsed.0) {
                break parsed;
            }
        };

        // Drop socket immediately on non-200 so unread error bodies cannot desync keep-alive.
        if status != 200 {
            self.drop_stream();
            return Ok((status, Vec::new()));
        }

        let resp_body = if chunked {
            self.read_chunked_body(deadline, cancel, rx_bytes)?
        } else if let Some(len) = content_length {
            if len > MAX_HTTP_BODY_BYTES {
                return Err(invalid_data("Alpaca HTTP body exceeded maximum size"));
            }
            self.read_exact_body(len, deadline, cancel, rx_bytes)?
        } else {
            let out = self.read_eof_body(deadline, cancel, rx_bytes)?;
            self.drop_stream();
            return Ok((status, out));
        };

        if close_after {
            self.drop_stream();
        }
        trace!(
            "Alpaca RX ({}): {}",
            status,
            String::from_utf8_lossy(&resp_body)
        );
        Ok((status, resp_body))
    }

    fn fill_rx(
        &mut self,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<usize> {
        let mut tmp = [0u8; 2048];
        loop {
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(Error::new(
                    ErrorKind::TimedOut,
                    "Alpaca HTTP read timed out",
                ));
            }
            let slice = rem.min(HTTP_READ_SLICE).max(MIN_SOCKET_TIMEOUT);
            let stream = self.stream.as_mut().unwrap();
            match stream.read_timeout(&mut tmp, slice) {
                Ok(0) => return Ok(0),
                Ok(n) => {
                    *rx_bytes += n;
                    self.rx_buf.extend_from_slice(&tmp[..n]);
                    return Ok(n);
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                    ) => {}
                Err(e) => return Err(e),
            }
        }
    }

    fn read_until_bytes(
        &mut self,
        needle: &[u8],
        max_len: usize,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<usize> {
        loop {
            if let Some(pos) = find_subslice(&self.rx_buf, needle) {
                return Ok(pos + needle.len());
            }
            if self.rx_buf.len() >= max_len {
                return Err(invalid_data(
                    "Alpaca HTTP header/line exceeded maximum size",
                ));
            }
            if self.fill_rx(deadline, cancel, rx_bytes)? == 0 {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "Alpaca peer closed connection mid-response",
                ));
            }
        }
    }

    fn read_exact_body(
        &mut self,
        len: usize,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<Vec<u8>> {
        while self.rx_buf.len() < len {
            if self.fill_rx(deadline, cancel, rx_bytes)? == 0 {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "Alpaca peer closed connection mid-body",
                ));
            }
        }
        Ok(self.rx_buf.drain(..len).collect())
    }

    fn read_eof_body(
        &mut self,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<Vec<u8>> {
        while self.rx_buf.len() <= MAX_HTTP_BODY_BYTES {
            if self.fill_rx(deadline, cancel, rx_bytes)? == 0 {
                return Ok(std::mem::take(&mut self.rx_buf));
            }
        }
        Err(invalid_data("Alpaca HTTP body exceeded maximum size"))
    }

    fn read_chunked_body(
        &mut self,
        deadline: Instant,
        cancel: &MountCancel,
        rx_bytes: &mut usize,
    ) -> IoResult<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let line_end =
                self.read_until_bytes(b"\r\n", MAX_HTTP_HEADER_BYTES, deadline, cancel, rx_bytes)?;
            let line = std::str::from_utf8(&self.rx_buf[..line_end - 2])
                .map_err(|_| invalid_data("Non-UTF8 Alpaca chunk size"))?;
            let size_hex = line.split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .map_err(|_| invalid_data(format!("Invalid Alpaca chunk size: {:?}", size_hex)))?;
            self.rx_buf.drain(..line_end);

            if chunk_len == 0 {
                // Drain optional trailer lines up to the terminating empty CRLF.
                loop {
                    let t_end = self.read_until_bytes(
                        b"\r\n",
                        MAX_HTTP_HEADER_BYTES,
                        deadline,
                        cancel,
                        rx_bytes,
                    )?;
                    let empty = t_end == 2;
                    self.rx_buf.drain(..t_end);
                    if empty {
                        break;
                    }
                }
                return Ok(out);
            }
            if out.len().saturating_add(chunk_len) > MAX_HTTP_BODY_BYTES {
                return Err(invalid_data("Alpaca chunked body exceeded maximum size"));
            }
            let chunk_plus_crlf =
                self.read_exact_body(chunk_len + 2, deadline, cancel, rx_bytes)?;
            if &chunk_plus_crlf[chunk_len..] != b"\r\n" {
                return Err(invalid_data("Missing CRLF after Alpaca HTTP chunk"));
            }
            out.extend_from_slice(&chunk_plus_crlf[..chunk_len]);
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_http_headers(raw: &[u8]) -> IoResult<(u16, Option<usize>, bool, bool)> {
    let text = std::str::from_utf8(raw)
        .map_err(|_| invalid_data("Non-UTF8 Alpaca HTTP response headers"))?;
    let mut lines = text.split("\r\n");
    let status_line = lines
        .find(|l| !l.is_empty())
        .ok_or_else(|| invalid_data("Empty Alpaca HTTP response"))?;
    let mut parts = status_line.split_whitespace();
    let version = parts
        .next()
        .ok_or_else(|| invalid_data("Missing HTTP version"))?;
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid_data(format!("Invalid HTTP status line: {:?}", status_line)))?;
    let is_http_10 = version.eq_ignore_ascii_case("HTTP/1.0");

    let mut content_length = None;
    let mut chunked = false;
    let mut conn_close = false;
    let mut conn_keep_alive = false;

    for line in lines {
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let val = val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            let parsed: usize = val
                .parse()
                .map_err(|_| invalid_data(format!("Invalid Content-Length: {:?}", val)))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if val
                .split(',')
                .any(|t| t.trim().eq_ignore_ascii_case("chunked"))
            {
                chunked = true;
            }
        } else if name.eq_ignore_ascii_case("connection") {
            for token in val.split(',') {
                let t = token.trim();
                if t.eq_ignore_ascii_case("close") {
                    conn_close = true;
                } else if t.eq_ignore_ascii_case("keep-alive") {
                    conn_keep_alive = true;
                }
            }
        }
    }

    let close_after = conn_close || (is_http_10 && !conn_keep_alive);
    Ok((status, content_length, chunked, close_after))
}

fn parse_envelope(body: &[u8]) -> IoResult<AlpacaResult<Option<serde_json::Value>>> {
    let env: AlpacaEnvelope = serde_json::from_slice(body)
        .map_err(|e| invalid_data(format!("Invalid Alpaca JSON envelope: {}", e)))?;
    if env.error_number != 0 {
        return Ok(AlpacaResult::Error {
            number: env.error_number,
            message: env.error_message,
        });
    }
    Ok(AlpacaResult::Ok(env.value))
}

fn parse_envelope_value<T: DeserializeOwned>(body: &[u8]) -> IoResult<AlpacaResult<T>> {
    match parse_envelope(body)? {
        AlpacaResult::Ok(Some(val)) => serde_json::from_value(val)
            .map(AlpacaResult::Ok)
            .map_err(|e| invalid_data(format!("Invalid Alpaca Value payload: {}", e))),
        AlpacaResult::Ok(None) => Err(invalid_data("Alpaca JSON response missing Value")),
        AlpacaResult::Error { number, message } => Ok(AlpacaResult::Error { number, message }),
    }
}

fn wrap_ra_hours(ra_deg: f64) -> IoResult<f64> {
    if !ra_deg.is_finite() {
        return Err(Error::new(ErrorKind::InvalidInput, "Non-finite RA"));
    }
    let h = (ra_deg / 15.0).rem_euclid(24.0);
    Ok(if h == 0.0 || h >= 24.0 { 0.0 } else { h })
}

fn clamp_dec_deg(dec_deg: f64) -> IoResult<f64> {
    if !dec_deg.is_finite() {
        return Err(Error::new(ErrorKind::InvalidInput, "Non-finite Dec"));
    }
    Ok(dec_deg.clamp(-90.0, 90.0) + 0.0)
}

fn snap_axis_rate(rates: &[AxisRate], speed: u8) -> Option<f64> {
    let target = TARGET_MANUAL_RATES_DEG_PER_SEC
        [(speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED) - 1) as usize];
    let mut best: Option<(f64, f64)> = None;
    for r in rates {
        if !r.minimum.is_finite() || !r.maximum.is_finite() || r.maximum <= 0.0 {
            continue;
        }
        let lo = r.minimum.max(0.0);
        let hi = r.maximum.max(lo);
        let candidate = target.clamp(lo, hi);
        if candidate <= 0.0 {
            continue;
        }
        let dist = (target / candidate).ln().abs();
        if best.is_none_or(|(_, best_dist)| dist < best_dist) {
            best = Some((candidate, dist));
        }
    }
    best.map(|(rate, _)| rate)
}

/// Blocking client for Class A ASCOM Alpaca Telescope v1 mounts over Wi-Fi / LAN HTTP.
pub(super) struct AlpacaMount {
    http: AlpacaHttpClient,
    device_number: u32,
    timescale: Arc<Timescale>,
    cancel: MountCancel,
    model_name: String,
    is_alt_az: bool,
    mount_epoch_j: Option<f64>,
    can_park: bool,
    can_find_home: bool,
    can_set_tracking: bool,
    can_sync: bool,
    supports_lunar_rate: bool,
    axis_rates: [Vec<AxisRate>; 2],
    tracking_rate: TrackingRate,
    applied_rate: Option<TrackingRate>,
    manual_rates: [f64; 2],
}

impl AlpacaMount {
    /// Connects to an ASCOM Alpaca Telescope v1 server and probes capabilities.
    pub(super) fn connect(
        host: &str,
        port: u16,
        connector: Option<&TcpConnector>,
        timescale: Arc<Timescale>,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        let mut http = AlpacaHttpClient::new(host, port, connector);

        // 1. Discover telescope device number (fallback to 0 only if /management/ is unavailable).
        let (device_number, management_ok) = resolve_telescope_device(&mut http, &cancel)?;

        let mut mount = Self {
            http,
            device_number,
            timescale,
            cancel,
            model_name: "ASCOM Alpaca".to_string(),
            is_alt_az: false,
            mount_epoch_j: None,
            can_park: false,
            can_find_home: false,
            can_set_tracking: false,
            can_sync: false,
            supports_lunar_rate: false,
            axis_rates: [Vec::new(), Vec::new()],
            tracking_rate: TrackingRate::Sidereal,
            applied_rate: None,
            manual_rates: [0.0; 2],
        };

        // 2. Ensure backend driver is connected (without disconnecting other clients on Drop).
        if !mount.get_required::<bool>("connected")? {
            let connect_deadline = Instant::now() + CONNECT_PROP_TIMEOUT;
            if let AlpacaResult::Error { number, message } =
                mount.put_cmd_deadline("connected", "Connected=true", connect_deadline, true)?
            {
                return Err(invalid_data(format!(
                    "Alpaca failed to connect telescope ({}): {}",
                    number, message
                )));
            }
        }

        // 3. Identity & fallback self-connect guard when /management/ was unavailable.
        if let AlpacaResult::Ok(name) = mount.get_value::<String>("name", "")? {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                mount.model_name = trimmed.to_string();
            }
        }
        if !management_ok && mount.model_name.eq_ignore_ascii_case("Olive") {
            if let Ok(AlpacaResult::Ok(info)) = mount.get_value::<String>("driverinfo", "")
                && info.trim().eq_ignore_ascii_case("Olive Engine")
            {
                return Err(Error::other(
                    "Refusing to connect to Olive's own AlpacaServer",
                ));
            }
        }

        // 4. Geometry & coordinate epoch.
        if let AlpacaResult::Ok(mode) = mount.get_value::<i32>("alignmentmode", "")? {
            mount.is_alt_az = mode == 0;
        }
        if let AlpacaResult::Ok(eq_sys) = mount.get_value::<i32>("equatorialsystem", "")? {
            mount.mount_epoch_j = match eq_sys {
                2 => Some(2000.0),
                3 => Some(2050.0),
                4 => Some(1950.0),
                _ => None, // 0 = Other, 1 = Topocentric (JNow)
            };
        }

        // 5. Minimal capability probes (only properties Olive actually uses).
        mount.can_park = mount.get_optional_bool("canpark", "")?;
        mount.can_find_home = mount.get_optional_bool("canfindhome", "")?;
        mount.can_set_tracking = mount.get_optional_bool("cansettracking", "")?;
        mount.can_sync = mount.get_optional_bool("cansync", "")?;
        if let AlpacaResult::Ok(rates) = mount.get_value::<Vec<i32>>("trackingrates", "")? {
            mount.supports_lunar_rate = rates.contains(&DRIVE_RATE_LUNAR);
        }
        for axis in 0..2 {
            let q = format!("Axis={}", axis);
            if mount.get_optional_bool("canmoveaxis", &q)?
                && let AlpacaResult::Ok(rates) =
                    mount.get_value::<Vec<AxisRate>>("axisrates", &q)?
            {
                mount.axis_rates[axis] = rates
                    .into_iter()
                    .filter(|r| r.minimum.is_finite() && r.maximum.is_finite() && r.maximum > 0.0)
                    .collect();
            }
        }

        // 6. Validate live coordinate readback.
        let _ = mount.read_equatorial_jnow()?;

        info!(
            "ASCOM Alpaca handshake OK: {} (dev={}, alt_az={}, epoch={:?}, park={}, home={}, set_track={}, sync={}, lunar={}, move=[{}, {}])",
            mount.model_name,
            mount.device_number,
            mount.is_alt_az,
            mount.mount_epoch_j,
            mount.can_park,
            mount.can_find_home,
            mount.can_set_tracking,
            mount.can_sync,
            mount.supports_lunar_rate,
            !mount.axis_rates[0].is_empty(),
            !mount.axis_rates[1].is_empty(),
        );
        Ok(mount)
    }

    fn get_value<T: DeserializeOwned>(
        &mut self,
        endpoint: &str,
        extra_query: &str,
    ) -> IoResult<AlpacaResult<T>> {
        let tx = self.http.next_tx_id();
        let path = if extra_query.is_empty() {
            format!(
                "/api/v1/telescope/{}/{}?ClientID={}&ClientTransactionID={}",
                self.device_number, endpoint, ALPACA_CLIENT_ID, tx
            )
        } else {
            format!(
                "/api/v1/telescope/{}/{}?{}&ClientID={}&ClientTransactionID={}",
                self.device_number, endpoint, extra_query, ALPACA_CLIENT_ID, tx
            )
        };
        let deadline = Instant::now() + MOUNT_IO_TIMEOUT;
        let (status, body) = self
            .http
            .request("GET", &path, None, deadline, &self.cancel)?;
        if status != 200 {
            return Ok(AlpacaResult::Error {
                number: i32::from(status),
                message: format!("HTTP {}", status),
            });
        }
        parse_envelope_value(&body)
    }

    fn get_required<T: DeserializeOwned>(&mut self, endpoint: &str) -> IoResult<T> {
        match self.get_value::<T>(endpoint, "")? {
            AlpacaResult::Ok(v) => Ok(v),
            AlpacaResult::Error { number, message } => Err(invalid_data(format!(
                "Alpaca {} error ({}): {}",
                endpoint, number, message
            ))),
        }
    }

    fn get_optional_bool(&mut self, endpoint: &str, extra_query: &str) -> IoResult<bool> {
        match self.get_value::<bool>(endpoint, extra_query)? {
            AlpacaResult::Ok(v) => Ok(v),
            AlpacaResult::Error { number, message } => {
                debug!(
                    "Alpaca capability {} unavailable ({}): {}",
                    endpoint, number, message
                );
                Ok(false)
            }
        }
    }

    fn put_cmd(&mut self, endpoint: &str, params: &str) -> IoResult<AlpacaResult<()>> {
        self.put_cmd_deadline(endpoint, params, Instant::now() + MOUNT_IO_TIMEOUT, true)
    }

    fn put_cmd_deadline(
        &mut self,
        endpoint: &str,
        params: &str,
        deadline: Instant,
        cancellable: bool,
    ) -> IoResult<AlpacaResult<()>> {
        let tx = self.http.next_tx_id();
        let path = format!("/api/v1/telescope/{}/{}", self.device_number, endpoint);
        let body = if params.is_empty() {
            format!("ClientID={}&ClientTransactionID={}", ALPACA_CLIENT_ID, tx)
        } else {
            format!(
                "{}&ClientID={}&ClientTransactionID={}",
                params, ALPACA_CLIENT_ID, tx
            )
        };
        let never = MountCancel::never();
        let cancel = if cancellable { &self.cancel } else { &never };
        let (status, resp) = self
            .http
            .request("PUT", &path, Some(&body), deadline, cancel)?;
        if status != 200 {
            return Ok(AlpacaResult::Error {
                number: i32::from(status),
                message: format!("HTTP {}", status),
            });
        }
        Ok(match parse_envelope(&resp)? {
            AlpacaResult::Ok(_) => AlpacaResult::Ok(()),
            AlpacaResult::Error { number, message } => AlpacaResult::Error { number, message },
        })
    }

    fn mount_to_jnow(&self, ra_deg: f64, dec_deg: f64) -> (f64, f64) {
        match self.mount_epoch_j {
            Some(ep) => precess_coordinates(
                ra_deg,
                dec_deg,
                ep,
                current_julian_epoch(&self.timescale),
                &self.timescale,
            ),
            None => (ra_deg, dec_deg),
        }
    }

    fn jnow_to_mount(&self, ra_deg: f64, dec_deg: f64) -> (f64, f64) {
        match self.mount_epoch_j {
            Some(ep) => precess_coordinates(
                ra_deg,
                dec_deg,
                current_julian_epoch(&self.timescale),
                ep,
                &self.timescale,
            ),
            None => (ra_deg, dec_deg),
        }
    }

    fn read_equatorial_jnow(&mut self) -> IoResult<(f64, f64)> {
        let ra_h = self.get_required::<f64>("rightascension")?;
        if !ra_h.is_finite() || !(0.0..=24.0).contains(&ra_h) {
            return Err(invalid_data(format!("Alpaca RA out of range: {}", ra_h)));
        }
        let dec_deg = self.get_required::<f64>("declination")?;
        if !dec_deg.is_finite() || !(-90.0..=90.0).contains(&dec_deg) {
            return Err(invalid_data(format!(
                "Alpaca Dec out of range: {}",
                dec_deg
            )));
        }
        let ra_deg = (ra_h * 15.0).rem_euclid(360.0);
        Ok(self.mount_to_jnow(ra_deg, dec_deg))
    }

    fn stop_manual_axis(
        &mut self,
        axis: usize,
        deadline: Instant,
        cancellable: bool,
    ) -> IoResult<()> {
        if self.manual_rates[axis] == 0.0 {
            return Ok(());
        }
        let params = format!("Axis={}&Rate=0", axis);
        let res = self.put_cmd_deadline("moveaxis", &params, deadline, cancellable)?;
        self.manual_rates[axis] = 0.0;
        if let AlpacaResult::Error { number, message } = res {
            warn!(
                "Alpaca moveaxis stop (axis {}) returned error {}: {}",
                axis, number, message
            );
        }
        Ok(())
    }

    fn stop_manual_axes(&mut self) -> IoResult<()> {
        self.stop_manual_axis(0, Instant::now() + MOUNT_IO_TIMEOUT, true)?;
        self.stop_manual_axis(1, Instant::now() + MOUNT_IO_TIMEOUT, true)
    }

    fn send_tracking_rate(&mut self, rate: TrackingRate) -> IoResult<()> {
        let code = match rate {
            TrackingRate::Sidereal => DRIVE_RATE_SIDEREAL,
            TrackingRate::Lunar => DRIVE_RATE_LUNAR,
        };
        let params = format!("TrackingRate={}", code);
        match self.put_cmd("trackingrate", &params)? {
            AlpacaResult::Ok(()) => {
                self.applied_rate = Some(rate);
            }
            AlpacaResult::Error {
                number: ERR_INVALID_OPERATION,
                message,
            } => {
                debug!(
                    "Alpaca set_tracking_rate({}) deferred while untracked (1035): {}",
                    code, message
                );
            }
            AlpacaResult::Error { number, message } => {
                warn!(
                    "Alpaca set_tracking_rate({}) failed ({}): {}",
                    code, number, message
                );
            }
        }
        Ok(())
    }

    fn apply_tracking_rate_on_enable(&mut self) -> IoResult<()> {
        if !self.supports_lunar_rate {
            return Ok(());
        }
        // Re-assert Lunar unconditionally (some drivers reset to Sidereal on Tracking=true),
        // and restore Sidereal whenever a prior Lunar rate had been applied or rate is unknown.
        if self.tracking_rate == TrackingRate::Lunar
            || self.applied_rate != Some(TrackingRate::Sidereal)
        {
            self.send_tracking_rate(self.tracking_rate)?;
        }
        Ok(())
    }

    fn sync_rejection_from_readback(
        &mut self,
        ra_deg: f64,
        dec_deg: f64,
    ) -> IoResult<Result<(), SyncRejection>> {
        let (rb_ra, rb_dec) = self.read_equatorial_jnow()?;
        let offset_deg = angular_separation_deg(ra_deg, dec_deg, rb_ra, rb_dec);
        Ok(Err(SyncRejection {
            offset_deg,
            readback_jnow: (rb_ra, rb_dec),
        }))
    }
}

fn resolve_telescope_device(
    http: &mut AlpacaHttpClient,
    cancel: &MountCancel,
) -> IoResult<(u32, bool)> {
    let tx = http.next_tx_id();
    let path = format!(
        "/management/v1/configureddevices?ClientID={}&ClientTransactionID={}",
        ALPACA_CLIENT_ID, tx
    );
    let (status, body) = http.request(
        "GET",
        &path,
        None,
        Instant::now() + MOUNT_IO_TIMEOUT,
        cancel,
    )?;
    if status != 200 {
        debug!(
            "Alpaca /management/v1/configureddevices returned HTTP {}; defaulting to device 0",
            status
        );
        return Ok((0, false));
    }
    match parse_envelope_value::<Vec<ConfiguredDevice>>(&body)? {
        AlpacaResult::Ok(devices) => {
            if devices
                .iter()
                .any(|d| d.unique_id.eq_ignore_ascii_case(OLIVE_ALPACA_UNIQUE_ID))
            {
                return Err(Error::other(
                    "Refusing to connect to Olive's own AlpacaServer",
                ));
            }
            if let Some(scope) = devices
                .iter()
                .find(|d| d.device_type.eq_ignore_ascii_case("telescope"))
            {
                Ok((scope.device_number, true))
            } else {
                Err(invalid_data(
                    "Alpaca server has no configured Telescope device",
                ))
            }
        }
        AlpacaResult::Error { number, message } => {
            debug!(
                "Alpaca configureddevices error ({}): {}; defaulting to device 0",
                number, message
            );
            Ok((0, false))
        }
    }
}

impl MountDriver for AlpacaMount {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_alt_az(&self) -> bool {
        self.is_alt_az
    }

    fn poll(&mut self) -> IoResult<MountRawStatus> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let (ra_jnow_deg, dec_jnow_deg) = self.read_equatorial_jnow()?;
        let is_slewing = self.get_required::<bool>("slewing")?;
        let is_tracking = self.get_required::<bool>("tracking")?;
        if !is_tracking {
            self.applied_rate = None;
        }
        let is_parked = if self.can_park && !is_slewing {
            self.get_optional_bool("atpark", "")?
        } else {
            false
        };
        let at_zero = if self.can_find_home && !is_slewing && !is_tracking && !is_parked {
            self.get_optional_bool("athome", "")?
        } else {
            false
        };

        Ok(MountRawStatus {
            is_slewing,
            is_tracking,
            is_parked,
            at_zero,
            gps_locked: false,
            ra_jnow_deg,
            dec_jnow_deg,
            safety_notice: None,
        })
    }

    fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, _centering: bool) -> IoResult<bool> {
        self.stop_manual_axes()?;
        let (m_ra, m_dec) = self.jnow_to_mount(ra_deg, dec_deg);
        let ra_h = wrap_ra_hours(m_ra)?;
        let dec = clamp_dec_deg(m_dec)?;
        let params = format!("RightAscension={}&Declination={}", ra_h, dec);

        match self.put_cmd("slewtocoordinatesasync", &params)? {
            AlpacaResult::Ok(()) => {
                if self.supports_lunar_rate && self.applied_rate != Some(self.tracking_rate) {
                    self.send_tracking_rate(self.tracking_rate)?;
                }
                Ok(true)
            }
            AlpacaResult::Error {
                number: ERR_INVALID_OPERATION,
                message,
            } if self.can_set_tracking => {
                // ASCOM requires Tracking == true before SlewToCoordinatesAsync (enforced by OmniSim).
                debug!(
                    "Alpaca slewtocoordinatesasync returned 1035 ({}); enabling tracking and retrying once",
                    message
                );
                if let AlpacaResult::Ok(()) = self.put_cmd("tracking", "Tracking=true")? {
                    self.apply_tracking_rate_on_enable()?;
                    match self.put_cmd("slewtocoordinatesasync", &params)? {
                        AlpacaResult::Ok(()) => Ok(true),
                        AlpacaResult::Error { number, message } => {
                            warn!(
                                "Alpaca slewtocoordinatesasync rejected after enabling tracking ({}): {}",
                                number, message
                            );
                            Ok(false)
                        }
                    }
                } else {
                    Ok(false)
                }
            }
            AlpacaResult::Error { number, message } => {
                warn!(
                    "Alpaca slewtocoordinatesasync rejected ({}): {}",
                    number, message
                );
                Ok(false)
            }
        }
    }

    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>> {
        if !self.can_sync {
            return self.sync_rejection_from_readback(ra_deg, dec_deg);
        }
        let (m_ra, m_dec) = self.jnow_to_mount(ra_deg, dec_deg);
        let ra_h = wrap_ra_hours(m_ra)?;
        let dec = clamp_dec_deg(m_dec)?;
        let params = format!("RightAscension={}&Declination={}", ra_h, dec);
        match self.put_cmd("synctocoordinates", &params)? {
            AlpacaResult::Ok(()) => Ok(Ok(())),
            AlpacaResult::Error { number, message } => {
                warn!(
                    "Alpaca synctocoordinates rejected ({}): {}",
                    number, message
                );
                self.sync_rejection_from_readback(ra_deg, dec_deg)
            }
        }
    }

    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
        if !self.can_set_tracking {
            return Ok(match self.get_value::<bool>("tracking", "")? {
                AlpacaResult::Ok(true) => StartTrackingOutcome::Started,
                _ => StartTrackingOutcome::Refused,
            });
        }
        match self.put_cmd("tracking", "Tracking=true")? {
            AlpacaResult::Ok(()) => {
                self.apply_tracking_rate_on_enable()?;
                Ok(StartTrackingOutcome::Started)
            }
            AlpacaResult::Error { number, message } => {
                warn!("Alpaca start_tracking refused ({}): {}", number, message);
                Ok(StartTrackingOutcome::Refused)
            }
        }
    }

    fn stop_tracking(&mut self) -> IoResult<bool> {
        if !self.can_set_tracking {
            return Ok(false);
        }
        match self.put_cmd("tracking", "Tracking=false")? {
            AlpacaResult::Ok(()) => {
                self.applied_rate = None;
                Ok(true)
            }
            AlpacaResult::Error { number, message } => {
                warn!("Alpaca stop_tracking refused ({}): {}", number, message);
                Ok(false)
            }
        }
    }

    fn set_tracking_rate(&mut self, rate: TrackingRate) -> IoResult<()> {
        self.tracking_rate = rate;
        if !self.supports_lunar_rate || self.applied_rate == Some(rate) {
            return Ok(());
        }
        self.send_tracking_rate(rate)
    }

    fn abort(&mut self) -> IoResult<()> {
        let deadline = Instant::now() + ABORT_BUDGET;
        for axis in 0..2 {
            if self.manual_rates[axis] != 0.0 {
                if let Err(e) = self.stop_manual_axis(axis, deadline, false) {
                    self.manual_rates = [0.0; 2];
                    return Err(e);
                }
            }
        }
        match self.put_cmd_deadline("abortslew", "", deadline, false)? {
            AlpacaResult::Ok(()) => Ok(()),
            AlpacaResult::Error { number, message } => {
                warn!("Alpaca abortslew returned error {}: {}", number, message);
                Ok(())
            }
        }
    }

    fn unpark(&mut self) -> IoResult<bool> {
        if !self.can_park {
            return Ok(false);
        }
        match self.put_cmd("unpark", "")? {
            AlpacaResult::Ok(()) => {}
            AlpacaResult::Error { number, message } => {
                warn!("Alpaca unpark refused ({}): {}", number, message);
                return Ok(false);
            }
        }
        // ITelescopeV4 / Omni Simulator unpark asynchronously (Slewing=true until AtPark=false).
        let deadline = Instant::now() + UNPARK_WAIT_TIMEOUT;
        loop {
            let at_park = self.get_optional_bool("atpark", "")?;
            let slewing = match self.get_value::<bool>("slewing", "")? {
                AlpacaResult::Ok(v) => v,
                AlpacaResult::Error { .. } => false,
            };
            if !at_park && !slewing {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                warn!(
                    "Alpaca async unpark did not finish within {:?}",
                    UNPARK_WAIT_TIMEOUT
                );
                return Ok(!at_park);
            }
            sleep_cancellable_on(&self.cancel, UNPARK_POLL_INTERVAL)?;
        }
    }

    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, utc_ms: i64) -> IoResult<()> {
        if !lat_deg.is_finite()
            || !(-90.0..=90.0).contains(&lat_deg)
            || !lon_deg.is_finite()
            || !(-180.0..=180.0).contains(&lon_deg)
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Invalid observer coordinates",
            ));
        }
        let dt = DateTime::from_timestamp_millis(utc_ms)
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Invalid UTC timestamp"))?;
        for (endpoint, params) in [
            ("sitelatitude", format!("SiteLatitude={}", lat_deg + 0.0)),
            ("sitelongitude", format!("SiteLongitude={}", lon_deg + 0.0)),
            (
                "utcdate",
                format!(
                    "UTCDate={:04}-{:02}-{:02}T{:02}%3A{:02}%3A{:02}Z",
                    dt.year(),
                    dt.month(),
                    dt.day(),
                    dt.hour(),
                    dt.minute(),
                    dt.second()
                ),
            ),
        ] {
            if let AlpacaResult::Error { number, message } = self.put_cmd(endpoint, &params)? {
                debug!(
                    "Alpaca {} ignored/rejected ({}): {}",
                    endpoint, number, message
                );
            }
        }
        Ok(())
    }

    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
        let a1 = axis1_dir.clamp(-1, 1);
        let a2 = axis2_dir.clamp(-1, 1);
        if (a1 == 0 && a2 == 0) || speed == 0 {
            return self.stop_manual_axes();
        }
        let spd = speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED);
        for (axis, dir) in [(0usize, a1), (1usize, a2)] {
            if dir == 0 {
                self.stop_manual_axis(axis, Instant::now() + MOUNT_IO_TIMEOUT, true)?;
                continue;
            }
            let Some(mag) = snap_axis_rate(&self.axis_rates[axis], spd) else {
                continue;
            };
            let rate = if dir > 0 { mag } else { -mag };
            if (self.manual_rates[axis] - rate).abs() <= 1e-9 {
                continue;
            }
            let params = format!("Axis={}&Rate={}", axis, rate);
            match self.put_cmd("moveaxis", &params)? {
                AlpacaResult::Ok(()) => self.manual_rates[axis] = rate,
                AlpacaResult::Error { number, message } => {
                    warn!(
                        "Alpaca moveaxis (axis={}, rate={}) rejected ({}): {}",
                        axis, rate, number, message
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mount::MOUNT_SHUTDOWN_GRACE;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    struct MockReq {
        method: String,
        path: String,
        body: String,
    }

    struct MockResp {
        status: u16,
        body: String,
        chunked: bool,
        close: bool,
        interim_100: bool,
    }

    impl MockResp {
        fn ok_json(body: impl Into<String>) -> Self {
            Self {
                status: 200,
                body: body.into(),
                chunked: false,
                close: false,
                interim_100: false,
            }
        }
    }

    type Handler = Arc<dyn Fn(&MockReq, usize) -> MockResp + Send + Sync>;

    fn spawn_mock_alpaca(handler: Handler) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let log_srv = log.clone();

        thread::spawn(move || {
            let mut req_idx = 0usize;
            for conn in listener.incoming() {
                let Ok(mut sock) = conn else { break };
                let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 2048];
                loop {
                    let header_end = loop {
                        if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
                            break Some(p + 4);
                        }
                        match sock.read(&mut tmp) {
                            Ok(0) | Err(_) => break None,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    };
                    let Some(hend) = header_end else { break };
                    let head = String::from_utf8_lossy(&buf[..hend - 4]).to_string();
                    buf.drain(..hend);

                    let mut lines = head.split("\r\n");
                    let first = lines.next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let target = parts.next().unwrap_or("");
                    let (path, query) = target
                        .split_once('?')
                        .map_or((target.to_string(), String::new()), |(p, q)| {
                            (p.to_string(), q.to_string())
                        });
                    let mut content_len = 0usize;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    while buf.len() < content_len {
                        match sock.read(&mut tmp) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    }
                    let body = if content_len > 0 && buf.len() >= content_len {
                        let b: Vec<u8> = buf.drain(..content_len).collect();
                        String::from_utf8_lossy(&b).to_string()
                    } else {
                        String::new()
                    };

                    log_srv.lock().unwrap().push(format!(
                        "{} {}{}{}",
                        method,
                        path,
                        if query.is_empty() { "" } else { "?" },
                        if body.is_empty() { &query } else { &body }
                    ));
                    let req = MockReq { method, path, body };
                    let resp = handler(&req, req_idx);
                    req_idx += 1;

                    let mut wire = Vec::new();
                    if resp.interim_100 {
                        wire.extend_from_slice(b"HTTP/1.1 100 Continue\r\n\r\n");
                    }
                    let reason = if resp.status == 200 {
                        "OK"
                    } else {
                        "Not Found"
                    };
                    let conn_hdr = if resp.close { "close" } else { "keep-alive" };
                    if resp.chunked {
                        wire.extend_from_slice(
                            format!(
                                "HTTP/1.1 {} {}\r\nTransfer-Encoding: chunked\r\nConnection: {}\r\n\r\n\
                                 {:x};ext=1\r\n{}\r\n0\r\nX-Trailer: ok\r\n\r\n",
                                resp.status,
                                reason,
                                conn_hdr,
                                resp.body.len(),
                                resp.body
                            )
                            .as_bytes(),
                        );
                    } else {
                        wire.extend_from_slice(
                            format!(
                                "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{}",
                                resp.status,
                                reason,
                                resp.body.len(),
                                conn_hdr,
                                resp.body
                            )
                            .as_bytes(),
                        );
                    }
                    if sock.write_all(&wire).is_err() || resp.close {
                        break;
                    }
                }
            }
        });
        (port, log)
    }

    fn json_ok(val: &str) -> String {
        format!(r#"{{"Value":{},"ErrorNumber":0,"ErrorMessage":""}}"#, val)
    }

    fn json_err(num: i32, msg: &str) -> String {
        format!(
            r#"{{"Value":"","ErrorNumber":{},"ErrorMessage":"{}"}}"#,
            num, msg
        )
    }

    #[test]
    fn handshake_chunked_keepalive_slew_sync_unpark_lunar_recovery_and_site_time() {
        #[derive(Default)]
        struct Sim {
            connected: bool,
            tracking: bool,
            tracking_rate: i32,
            slewing: bool,
            parked: bool,
            unpark_polls_left: u8,
            ra_h: f64,
            dec_deg: f64,
            auto_track_on_slew: bool,
            reject_sync: bool,
        }
        let sim = Arc::new(Mutex::new(Sim {
            parked: true,
            ra_h: 6.0,
            dec_deg: 20.0,
            ..Default::default()
        }));
        let sim_h = sim.clone();

        let (port, log) = spawn_mock_alpaca(Arc::new(move |req, idx| {
            let mut s = sim_h.lock().unwrap();
            let mut resp = match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/management/v1/configureddevices") => MockResp::ok_json(json_ok(
                    r#"[{"DeviceName":"TestScope","DeviceType":"Telescope","DeviceNumber":1,"UniqueID":"ABC"}]"#,
                )),
                ("GET", "/api/v1/telescope/1/connected") => {
                    MockResp::ok_json(json_ok(if s.connected { "true" } else { "false" }))
                }
                ("PUT", "/api/v1/telescope/1/connected") => {
                    s.connected = req.body.contains("Connected=true");
                    MockResp::ok_json(json_ok("null"))
                }
                ("GET", "/api/v1/telescope/1/name") => MockResp::ok_json(json_ok(r#""OmniMock""#)),
                ("GET", "/api/v1/telescope/1/alignmentmode") => MockResp::ok_json(json_ok("2")),
                ("GET", "/api/v1/telescope/1/equatorialsystem") => MockResp::ok_json(json_ok("2")), // J2000
                ("GET", "/api/v1/telescope/1/canpark")
                | ("GET", "/api/v1/telescope/1/canfindhome")
                | ("GET", "/api/v1/telescope/1/cansettracking")
                | ("GET", "/api/v1/telescope/1/cansync")
                | ("GET", "/api/v1/telescope/1/canmoveaxis") => MockResp::ok_json(json_ok("true")),
                ("GET", "/api/v1/telescope/1/trackingrates") => MockResp::ok_json(json_ok("[0,1]")),
                ("GET", "/api/v1/telescope/1/axisrates") => MockResp::ok_json(json_ok(
                    r#"[{"Minimum":0.0042,"Maximum":0.0042},{"Minimum":0.5,"Maximum":0.5},{"Minimum":4.0,"Maximum":4.0}]"#,
                )),
                ("GET", "/api/v1/telescope/1/rightascension") => {
                    MockResp::ok_json(json_ok(&format!("{}", s.ra_h)))
                }
                ("GET", "/api/v1/telescope/1/declination") => {
                    MockResp::ok_json(json_ok(&format!("{}", s.dec_deg)))
                }
                ("GET", "/api/v1/telescope/1/slewing") => {
                    if s.unpark_polls_left > 0 {
                        s.unpark_polls_left -= 1;
                        if s.unpark_polls_left == 0 {
                            s.parked = false;
                            s.slewing = false;
                        }
                    }
                    MockResp::ok_json(json_ok(if s.slewing { "true" } else { "false" }))
                }
                ("GET", "/api/v1/telescope/1/tracking") => {
                    MockResp::ok_json(json_ok(if s.tracking { "true" } else { "false" }))
                }
                ("GET", "/api/v1/telescope/1/atpark") => {
                    MockResp::ok_json(json_ok(if s.parked { "true" } else { "false" }))
                }
                ("GET", "/api/v1/telescope/1/athome") => MockResp::ok_json(json_ok("false")),
                ("PUT", "/api/v1/telescope/1/unpark") => {
                    s.slewing = true;
                    s.unpark_polls_left = 2;
                    MockResp::ok_json(json_ok("null"))
                }
                ("PUT", "/api/v1/telescope/1/tracking") => {
                    s.tracking = req.body.contains("Tracking=true");
                    MockResp::ok_json(json_ok("null"))
                }
                ("PUT", "/api/v1/telescope/1/trackingrate") => {
                    if !s.tracking {
                        MockResp::ok_json(json_err(1035, "Tracking off"))
                    } else {
                        s.tracking_rate = if req.body.contains("TrackingRate=1") {
                            1
                        } else {
                            0
                        };
                        MockResp::ok_json(json_ok("null"))
                    }
                }
                ("PUT", "/api/v1/telescope/1/slewtocoordinatesasync") => {
                    if !s.tracking && !s.auto_track_on_slew {
                        MockResp::ok_json(json_err(1035, "Tracking must be enabled"))
                    } else {
                        if !s.tracking {
                            s.tracking = true;
                            s.tracking_rate = 0; // Firmware resets to Sidereal on auto-track
                        }
                        s.slewing = true;
                        MockResp::ok_json(json_ok("null"))
                    }
                }
                ("PUT", "/api/v1/telescope/1/synctocoordinates") => {
                    if s.reject_sync {
                        MockResp::ok_json(json_err(1025, "Sync too far"))
                    } else {
                        MockResp::ok_json(json_ok("null"))
                    }
                }
                ("PUT", "/api/v1/telescope/1/moveaxis")
                | ("PUT", "/api/v1/telescope/1/abortslew")
                | ("PUT", "/api/v1/telescope/1/sitelatitude")
                | ("PUT", "/api/v1/telescope/1/sitelongitude") => {
                    if req.path.ends_with("abortslew") {
                        s.slewing = false;
                    }
                    MockResp::ok_json(json_ok("null"))
                }
                ("PUT", "/api/v1/telescope/1/utcdate") => {
                    // Simulate FastAPI/DIY server returning HTTP 405 on optional PUT utcdate.
                    MockResp {
                        status: 405,
                        body: "method not allowed".to_string(),
                        chunked: false,
                        close: true,
                        interim_100: false,
                    }
                }
                _ => MockResp {
                    status: 404,
                    body: "not found".to_string(),
                    chunked: false,
                    close: true,
                    interim_100: false,
                },
            };
            resp.chunked = idx % 2 == 0;
            resp.close = resp.close || idx % 7 == 3;
            resp.interim_100 = idx == 2;
            resp
        }));

        let ts = Arc::new(Timescale::default());
        let mut m = AlpacaMount::connect("127.0.0.1", port, None, ts, MountCancel::never())
            .expect("Alpaca connect");
        assert_eq!(m.model_name(), "OmniMock");
        assert!(!m.is_alt_az());
        assert_eq!(m.mount_epoch_j, Some(2000.0));

        // Poll while parked, then async unpark must wait until AtPark=false && Slewing=false.
        assert!(m.poll().unwrap().is_parked);
        assert!(m.unpark().unwrap());
        let p1 = m.poll().unwrap();
        assert!(!p1.is_parked && !p1.is_slewing);
        assert!((p1.ra_jnow_deg - 90.0).abs() > 0.05 && (p1.ra_jnow_deg - 90.0).abs() < 1.0);

        // Set Lunar while untracked (returns 1035), then goto_jnow enables tracking + applies Lunar.
        m.set_tracking_rate(TrackingRate::Lunar).unwrap();
        assert!(m.goto_jnow(359.9999999, 15.0, false).unwrap());
        assert_eq!(sim.lock().unwrap().tracking_rate, 1);
        m.abort().unwrap();

        // Stop tracking, switch back to Sidereal while untracked (1035), then re-enable tracking:
        // must restore Sidereal (0) rather than staying stuck in Lunar (1).
        assert!(m.stop_tracking().unwrap());
        m.set_tracking_rate(TrackingRate::Sidereal).unwrap();
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert_eq!(sim.lock().unwrap().tracking_rate, 0);

        // Permissive driver that auto-enables Tracking=true (resetting firmware rate to Sidereal)
        // inside SlewToCoordinatesAsync without returning 1035 must still receive Lunar rate.
        assert!(m.stop_tracking().unwrap());
        sim.lock().unwrap().auto_track_on_slew = true;
        m.set_tracking_rate(TrackingRate::Lunar).unwrap();
        assert!(m.goto_jnow(120.0, 15.0, false).unwrap());
        assert_eq!(sim.lock().unwrap().tracking_rate, 1);
        m.abort().unwrap();

        // Sync OK, then SyncRejection on 1025 without disconnecting.
        assert!(m.sync_jnow(90.0, 20.0).unwrap().is_ok());
        sim.lock().unwrap().reject_sync = true;
        assert!(m.sync_jnow(100.0, 20.0).unwrap().is_err());

        // Manual slew snaps discrete rates log-wise, then stops with Rate=0.
        m.manual_slew(1, 0, 5).unwrap();
        m.manual_slew(0, 0, 0).unwrap();

        // Site/time sync percent-encodes colons and survives HTTP 405 on utcdate.
        m.sync_site_time(37.77, -122.42, 1_735_689_600_000).unwrap();
        assert!(m.poll().is_ok());

        let entries = log.lock().unwrap();
        assert!(entries.iter().any(|e| {
            e.contains("PUT /api/v1/telescope/1/utcdate")
                && e.contains("UTCDate=2025-01-01T00%3A00%3A00Z")
        }));
        assert!(entries.iter().any(|e| e.contains("Axis=0&Rate=0.5&")));
        assert!(entries.iter().any(|e| e.contains("Axis=0&Rate=0&")));
        assert!(!entries.iter().any(|e| e.contains("RightAscension=24&")));
    }

    #[test]
    fn self_connect_refused_and_no_telescope_rejected() {
        let (port1, _) = spawn_mock_alpaca(Arc::new(|req, _| {
            if req.path == "/management/v1/configureddevices" {
                MockResp::ok_json(json_ok(&format!(
                    r#"[{{"DeviceName":"Olive","DeviceType":"Telescope","DeviceNumber":0,"UniqueID":"{}"}}]"#,
                    OLIVE_ALPACA_UNIQUE_ID
                )))
            } else {
                MockResp::ok_json(json_ok("true"))
            }
        }));
        let ts = Arc::new(Timescale::default());
        let err = AlpacaMount::connect("127.0.0.1", port1, None, ts.clone(), MountCancel::never())
            .err()
            .expect("Olive AlpacaServer must be rejected");
        assert!(err.to_string().contains("Olive"));

        let (port2, _) = spawn_mock_alpaca(Arc::new(|req, _| {
            if req.path == "/management/v1/configureddevices" {
                MockResp::ok_json(json_ok(
                    r#"[{"DeviceName":"Cam","DeviceType":"Camera","DeviceNumber":0,"UniqueID":"CAM1"}]"#,
                ))
            } else {
                MockResp::ok_json(json_ok("true"))
            }
        }));
        assert!(AlpacaMount::connect("127.0.0.1", port2, None, ts, MountCancel::never()).is_err());
    }

    #[test]
    fn can_set_tracking_false_management_404_and_bounded_abort() {
        let (port, _) = spawn_mock_alpaca(Arc::new(|req, _| match req.path.as_str() {
            "/management/v1/configureddevices" | "/api/v1/telescope/0/trackingrates" => MockResp {
                status: 404,
                body: "not found".to_string(),
                chunked: false,
                close: false,
                interim_100: false,
            },
            "/api/v1/telescope/0/connected" | "/api/v1/telescope/0/tracking" => {
                MockResp::ok_json(json_ok("true"))
            }
            "/api/v1/telescope/0/name" => MockResp::ok_json(json_ok(r#""SimpleMount""#)),
            "/api/v1/telescope/0/alignmentmode" => MockResp::ok_json(json_ok("0")),
            "/api/v1/telescope/0/equatorialsystem" => MockResp::ok_json(json_ok("1")),
            "/api/v1/telescope/0/rightascension" => MockResp::ok_json(json_ok("12.0")),
            "/api/v1/telescope/0/declination" => MockResp::ok_json(json_ok("-10.0")),
            "/api/v1/telescope/0/slewing"
            | "/api/v1/telescope/0/cansettracking"
            | "/api/v1/telescope/0/canpark"
            | "/api/v1/telescope/0/canfindhome"
            | "/api/v1/telescope/0/cansync"
            | "/api/v1/telescope/0/canmoveaxis" => MockResp::ok_json(json_ok("false")),
            _ => MockResp::ok_json(json_err(1024, "N/A")),
        }));

        let ts = Arc::new(Timescale::default());
        let mut m = AlpacaMount::connect("127.0.0.1", port, None, ts, MountCancel::never())
            .expect("Fallback to device 0 after 404");
        assert!(m.is_alt_az());
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert!(!m.stop_tracking().unwrap());
        assert!(m.sync_jnow(180.0, -10.0).unwrap().is_err());

        // Simulate diagonal manual slew against a hung peer with dropped socket:
        // abort() must finish strictly within MOUNT_SHUTDOWN_GRACE (1.5s) and zero manual_rates.
        let blackhole = TcpListener::bind("127.0.0.1:0").unwrap();
        let bh_port = blackhole.local_addr().unwrap().port();
        let _accepted = thread::spawn(move || {
            if let Ok((_sock, _)) = blackhole.accept() {
                thread::sleep(Duration::from_secs(3));
            }
        });
        m.http.port = bh_port;
        m.http.drop_stream();
        m.manual_rates = [0.5, -0.5];
        let t0 = Instant::now();
        let _ = m.abort();
        assert!(
            t0.elapsed() < MOUNT_SHUTDOWN_GRACE,
            "abort() took {:?} (>= {:?})",
            t0.elapsed(),
            MOUNT_SHUTDOWN_GRACE
        );
        assert_eq!(m.manual_rates, [0.0, 0.0]);
    }

    #[test]
    fn wrap_ra_hours_boundary_and_axis_rate_snapping() {
        assert_eq!(wrap_ra_hours(-0.0).unwrap().to_string(), "0");
        assert_eq!(wrap_ra_hours(-1e-17).unwrap(), 0.0);
        assert_eq!(wrap_ra_hours(360.0).unwrap(), 0.0);
        assert!(wrap_ra_hours(359.9999999).unwrap() < 24.0);
        assert!(wrap_ra_hours(f64::NAN).is_err());
        assert_eq!(clamp_dec_deg(-0.0).unwrap().to_string(), "0");

        let continuous = [AxisRate {
            minimum: 0.0,
            maximum: 5.0,
        }];
        assert_eq!(snap_axis_rate(&continuous, 5), Some(0.1));
        assert_eq!(snap_axis_rate(&continuous, 9), Some(5.0));

        let discrete = [
            AxisRate {
                minimum: 0.0042,
                maximum: 0.0042,
            },
            AxisRate {
                minimum: 0.0333,
                maximum: 0.0333,
            },
            AxisRate {
                minimum: 0.5,
                maximum: 0.5,
            },
            AxisRate {
                minimum: 3.0,
                maximum: 3.0,
            },
        ];
        assert_eq!(snap_axis_rate(&discrete, 1), Some(0.0042));
        assert_eq!(snap_axis_rate(&discrete, 4), Some(0.0333));
        assert_eq!(snap_axis_rate(&discrete, 6), Some(0.5));
        assert_eq!(snap_axis_rate(&discrete, 9), Some(3.0));
    }

    /// Live smoke test against an externally running official ASCOM Alpaca Omni Simulator.
    ///
    /// Run with:
    /// `ALPACA_TEST_HOST=127.0.0.1 ALPACA_TEST_PORT=32323 cargo test mount::alpaca::tests::live_omni_simulator -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn live_omni_simulator_smoke_test() {
        let host = std::env::var("ALPACA_TEST_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port: u16 = std::env::var("ALPACA_TEST_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(32323);
        let ts = Arc::new(Timescale::default());
        let mut m = AlpacaMount::connect(&host, port, None, ts, MountCancel::never())
            .expect("Connect to ASCOM Alpaca Omni Simulator");
        println!(
            "Connected to {} (alt_az={}, epoch={:?}, park={}, lunar={})",
            m.model_name(),
            m.is_alt_az(),
            m.mount_epoch_j,
            m.can_park,
            m.supports_lunar_rate
        );

        let st0 = m.poll().expect("Initial poll");
        if st0.is_parked {
            assert!(m.unpark().expect("Unpark"), "OmniSim unpark should succeed");
        }
        m.sync_site_time(37.7749, -122.4194, chrono::Utc::now().timestamp_millis())
            .expect("sync_site_time");
        // Allow OmniSim's internal timer tick to recompute RA/LST after a longitude change.
        thread::sleep(Duration::from_millis(250));
        assert_eq!(
            m.start_tracking().expect("start_tracking"),
            StartTrackingOutcome::Started
        );
        m.set_tracking_rate(TrackingRate::Lunar)
            .expect("set_tracking_rate(Lunar)");
        m.set_tracking_rate(TrackingRate::Sidereal)
            .expect("set_tracking_rate(Sidereal)");

        // Slew near the current position + small offset so it is guaranteed above horizon.
        let st1 = m.poll().expect("Pre-slew poll");
        let tgt_ra = (st1.ra_jnow_deg + 3.0).rem_euclid(360.0);
        let tgt_dec = (st1.dec_jnow_deg + 2.0).clamp(-70.0, 70.0);
        println!(
            "Pre-slew ({:.4}°, {:.4}°) -> commanding GoTo ({:.4}°, {:.4}°)",
            st1.ra_jnow_deg, st1.dec_jnow_deg, tgt_ra, tgt_dec
        );
        assert!(
            m.goto_jnow(tgt_ra, tgt_dec, false).expect("goto_jnow"),
            "OmniSim GoTo should succeed"
        );
        let deadline = Instant::now() + Duration::from_secs(25);
        loop {
            let s = m.poll().expect("Slew poll");
            if !s.is_slewing {
                let err = angular_separation_deg(tgt_ra, tgt_dec, s.ra_jnow_deg, s.dec_jnow_deg);
                println!(
                    "GoTo settled at ({:.4}°, {:.4}°), err={:.4}°",
                    s.ra_jnow_deg, s.dec_jnow_deg, err
                );
                assert!(err < 0.2, "Expected convergence near target, err={err:.4}°");
                break;
            }
            assert!(Instant::now() < deadline, "OmniSim slew timed out");
            thread::sleep(Duration::from_millis(200));
        }

        // Sync slightly offset and verify accepted.
        let st2 = m.poll().expect("Post-slew poll");
        let sync_res = m
            .sync_jnow((st2.ra_jnow_deg + 0.05).rem_euclid(360.0), st2.dec_jnow_deg)
            .expect("sync_jnow I/O");
        assert!(sync_res.is_ok(), "OmniSim sync should succeed");

        // Manual slew nudge + stop.
        m.manual_slew(1, 0, 5).expect("manual_slew start");
        thread::sleep(Duration::from_millis(300));
        m.manual_slew(0, 0, 0).expect("manual_slew stop");

        // Mid-slew abort.
        let far_ra = (st2.ra_jnow_deg + 10.0).rem_euclid(360.0);
        assert!(
            m.goto_jnow(far_ra, st2.dec_jnow_deg, false)
                .expect("far goto")
        );
        thread::sleep(Duration::from_millis(200));
        m.abort().expect("abort mid-slew");
        thread::sleep(Duration::from_millis(200));
        assert!(!m.poll().expect("post-abort poll").is_slewing);
    }
}
