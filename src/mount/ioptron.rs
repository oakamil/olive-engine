// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! iOptron V2.5 & V3.10 TCP Wi-Fi mount driver (`TCP 8899`).
//!
//! Supports HAZ31, AZ Mount Pro, HAZ46/71/130, HAE/HEM, CEM, GEM, and iEQ Pro
//! mounts with automatic V2.5 vs V3.10 dialect detection via `:GLS#` length.

use std::io::{Error, ErrorKind, Read, Result as IoResult, Write};
use std::net::TcpStream;
use std::str::from_utf8;
use std::time::{Duration, Instant};

use chrono::{DateTime, Datelike, Timelike};
use log::{debug, info, trace};

use super::{
    MANUAL_SLEW_MAX_SPEED, MANUAL_SLEW_MIN_SPEED, MIN_SOCKET_TIMEOUT, MOUNT_IO_ATTEMPT_TIMEOUT,
    MOUNT_IO_TIMEOUT, MountCancel, MountDriver, MountRawStatus, StartTrackingOutcome,
    SyncRejection, TcpConnector, angular_separation_deg, cancelled_err, close_tcp_cleanly,
    connect_tcp_stream, invalid_data,
};

const J2000_NOON_UNIX_MS: i64 = 946_728_000_000;
const MOUNT_INFO_LEN: usize = 4;
const HASH_TERM: u8 = b'#';
const ACK_OK: u8 = b'1';
const ACK_REJECT: u8 = b'0';
const INITIAL_HASH_BUF_CAP: usize = 32;
const MAX_HASH_REPLY_LEN: usize = 64;

const GLS_V25_LEN: usize = 19;
const GLS_V25_GPS_IDX: usize = 13;
const GLS_V25_SYS_IDX: usize = 14;
const GLS_V310_LEN: usize = 23;
const GLS_V310_GPS_IDX: usize = 17;
const GLS_V310_SYS_IDX: usize = 18;
const GPS_LOCKED_BYTE: u8 = b'2';

const SYS_STOPPED: u8 = b'0';
const SYS_TRACKING_NO_PEC: u8 = b'1';
const SYS_SLEWING: u8 = b'2';
const SYS_GUIDING: u8 = b'3';
const SYS_MERIDIAN_FLIPPING: u8 = b'4';
const SYS_TRACKING_PEC: u8 = b'5';
const SYS_PARKED: u8 = b'6';
const SYS_AT_ZERO: u8 = b'7';

const GEC_V25_LEN: usize = 17;
const GEP_V310_LEN: usize = 20;
const EQ_DEC_LEN: usize = 9;
const GEP_V310_RA_END: usize = 18;

const CENTI_ARCSEC_PER_DEG: f64 = 360_000.0;
const RA_MS_PER_DEG: f64 = 240_000.0;
const MS_PER_DAY: u64 = 86_400_000;
const ARCSEC_PER_DEG: f64 = 3_600.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IoptronDialect {
    /// V2.5 (`:GLS#` = 19 bytes + `#`, `:GEC#` = 17 bytes + `#`, `:Sr` ms, `:MS#`).
    V25,
    /// V3.10 (`:GLS#` = 23 bytes + `#`, `:GEP#` = 20 bytes + `#`, `:SRA` 0.01", `:MS1#`).
    V310,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroSupport {
    /// Level/compass Alt-Az mounts (HAZ31/46/71/130, AZ Mount Pro): `:MH#` only.
    GotoOnly,
    /// Mechanical home-switch mounts (CEM40/60/70/120, GEM45, HEM27, HAE43/69): `:MSH#` + `:MH#`.
    HomeSensor,
    /// Sensorless mounts (HAE29, HEM15, CEM25/26, GEM28, iEQ30/45, SmartEQ, unknown): `:MH#` + `:SZP#`.
    ManualSet,
}

/// Blocking TCP client for iOptron V2.5 / V3.10 mounts.
pub(super) struct IoptronMount {
    stream: TcpStream,
    cancel: MountCancel,
    dialect: IoptronDialect,
    model_name: String,
    is_alt_az: bool,
    zero_support: ZeroSupport,
    manual_axes: [i8; 2],
    last_manual_speed: Option<u8>,
}

impl Drop for IoptronMount {
    fn drop(&mut self) {
        close_tcp_cleanly(&mut self.stream);
    }
}

impl IoptronMount {
    /// Connects to an iOptron Wi-Fi mount over TCP and performs the `:MountInfo#` + `:GLS#` handshake.
    pub(super) fn connect(
        host: &str,
        port: u16,
        connector: Option<&TcpConnector>,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        let stream = connect_tcp_stream(host, port, connector, &cancel)?;
        Self::from_stream(stream, cancel)
    }

    fn from_stream(mut stream: TcpStream, cancel: MountCancel) -> IoResult<Self> {
        let init_res = (|| -> IoResult<(IoptronDialect, String)> {
            // `:MountInfo#` returns exactly 4 ASCII digits with no `#` terminator.
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            send_raw(&mut stream, b":MountInfo#")?;
            let mut info_buf = [0u8; MOUNT_INFO_LEN];
            read_exact_cancellable(&mut stream, &mut info_buf, MOUNT_IO_TIMEOUT, &cancel)?;
            if !info_buf.iter().all(u8::is_ascii_digit) {
                return Err(invalid_data("Non-numeric :MountInfo# reply"));
            }
            let code = from_utf8(&info_buf)
                .map_err(|_| invalid_data("Non-UTF8 :MountInfo# reply"))?
                .to_string();

            // `:GLS#` returns 19 bytes + `#` (V2.5) or 23 bytes + `#` (V3.10).
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            send_raw(&mut stream, b":GLS#")?;
            let gls = read_until_hash_cancellable(&mut stream, MOUNT_IO_TIMEOUT, &cancel)?;
            let (dialect, _gps, _sys) = parse_gls(&gls)?;
            Ok((dialect, code))
        })();

        let (dialect, code) = match init_res {
            Ok(v) => v,
            Err(e) => {
                close_tcp_cleanly(&mut stream);
                return Err(e);
            }
        };
        let (model_name, is_alt_az, zero_support) = identify_model(&code);

        info!(
            "iOptron handshake OK: {} (code={}, alt_az={}, zero={:?}, dialect={:?})",
            model_name, code, is_alt_az, zero_support, dialect
        );

        Ok(Self {
            stream,
            cancel,
            dialect,
            model_name,
            is_alt_az,
            zero_support,
            manual_axes: [0, 0],
            last_manual_speed: None,
        })
    }

    fn send_action(&mut self, cmd: &str) -> IoResult<bool> {
        send_action_on(&mut self.stream, cmd, MOUNT_IO_TIMEOUT, &self.cancel)
    }

    fn require_action(&mut self, cmd: &str) -> IoResult<()> {
        if self.send_action(cmd)? {
            Ok(())
        } else {
            Err(Error::other(format!(
                "iOptron mount rejected command {}",
                cmd
            )))
        }
    }

    fn read_equatorial_jnow(&mut self) -> IoResult<(f64, f64)> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        match self.dialect {
            IoptronDialect::V25 => {
                send_raw(&mut self.stream, b":GEC#")?;
                let payload =
                    read_until_hash_cancellable(&mut self.stream, MOUNT_IO_TIMEOUT, &self.cancel)?;
                parse_gec_v25(&payload)
            }
            IoptronDialect::V310 => {
                send_raw(&mut self.stream, b":GEP#")?;
                let payload =
                    read_until_hash_cancellable(&mut self.stream, MOUNT_IO_TIMEOUT, &self.cancel)?;
                parse_gep_v310(&payload)
            }
        }
    }

    fn set_target_ra_dec_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<bool> {
        let ra_cmd = format_set_ra(self.dialect, ra_deg)?;
        if !self.send_action(&ra_cmd)? {
            return Ok(false);
        }
        let dec_cmd = format_set_dec(dec_deg)?;
        self.send_action(&dec_cmd)
    }

    fn stop_manual_axes(&mut self) -> IoResult<()> {
        if self.manual_axes != [0, 0] {
            let _ = send_action_on(&mut self.stream, ":q#", MOUNT_IO_TIMEOUT, &self.cancel)?;
            self.manual_axes = [0, 0];
        }
        Ok(())
    }

    fn stop_manual_axes_with(&mut self, timeout: Duration, cancel: &MountCancel) -> IoResult<()> {
        if self.manual_axes != [0, 0] {
            let _ = send_action_on(&mut self.stream, ":q#", timeout, cancel)?;
            self.manual_axes = [0, 0];
        }
        Ok(())
    }

    fn set_manual_axis(
        &mut self,
        axis_idx: usize,
        target: i8,
        stop_cmd: &str,
        pos_cmd: &str,
        neg_cmd: &str,
    ) -> IoResult<()> {
        let cur = self.manual_axes[axis_idx];
        if cur == target {
            return Ok(());
        }
        if cur != 0 {
            let _ = self.send_action(stop_cmd)?;
            self.manual_axes[axis_idx] = 0;
        }
        // Directional arrow commands (:me/mw/mn/ms#) produce no reply on V2.5/V3.10.
        if target > 0 {
            trace!("iOptron TX: {}", pos_cmd);
            send_raw(&mut self.stream, pos_cmd.as_bytes())?;
        } else if target < 0 {
            trace!("iOptron TX: {}", neg_cmd);
            send_raw(&mut self.stream, neg_cmd.as_bytes())?;
        }
        self.manual_axes[axis_idx] = target;
        Ok(())
    }
}

impl MountDriver for IoptronMount {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_alt_az(&self) -> bool {
        self.is_alt_az
    }

    fn can_goto_zero(&self) -> bool {
        true
    }

    fn can_search_zero(&self) -> bool {
        self.zero_support == ZeroSupport::HomeSensor
    }

    fn can_set_zero(&self) -> bool {
        self.zero_support == ZeroSupport::ManualSet
    }

    fn set_zero_position(&mut self) -> IoResult<bool> {
        if !self.can_set_zero() {
            return Ok(false);
        }
        self.stop_manual_axes()?;
        self.send_action(":SZP#")
    }

    fn goto_zero_position(&mut self) -> IoResult<bool> {
        self.stop_manual_axes()?;
        self.send_action(":MH#")
    }

    fn search_zero_position(&mut self) -> IoResult<bool> {
        if !self.can_search_zero() {
            return Ok(false);
        }
        self.stop_manual_axes()?;
        self.send_action(":MSH#")
    }

    fn poll(&mut self) -> IoResult<MountRawStatus> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        send_raw(&mut self.stream, b":GLS#")?;
        let gls = read_until_hash_cancellable(&mut self.stream, MOUNT_IO_TIMEOUT, &self.cancel)?;
        let (dialect, gps_locked, sys_status) = parse_gls(&gls)?;
        if dialect != self.dialect {
            return Err(invalid_data(format!(
                "iOptron :GLS# dialect mismatch: expected {:?}, got {:?}",
                self.dialect, dialect
            )));
        }
        let (ra_jnow_deg, dec_jnow_deg) = self.read_equatorial_jnow()?;

        Ok(MountRawStatus {
            is_slewing: matches!(sys_status, SYS_SLEWING | SYS_MERIDIAN_FLIPPING),
            is_tracking: matches!(
                sys_status,
                SYS_TRACKING_NO_PEC | SYS_GUIDING | SYS_TRACKING_PEC
            ),
            is_parked: sys_status == SYS_PARKED,
            at_zero: sys_status == SYS_AT_ZERO,
            gps_locked,
            ra_jnow_deg,
            dec_jnow_deg,
            safety_notice: None,
        })
    }

    fn goto_jnow(&mut self, ra_deg: f64, dec_deg: f64, _centering: bool) -> IoResult<bool> {
        self.stop_manual_axes()?;
        if !self.set_target_ra_dec_jnow(ra_deg, dec_deg)? {
            return Ok(false);
        }
        let cmd = match self.dialect {
            IoptronDialect::V25 => ":MS#",
            IoptronDialect::V310 => ":MS1#",
        };
        self.send_action(cmd)
    }

    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>> {
        if self.set_target_ra_dec_jnow(ra_deg, dec_deg)? && self.send_action(":CM#")? {
            // V3.10 mounts (e.g. HAZ31) update `:GEP#` asynchronously after `:CM#`.
            return Ok(Ok(()));
        }

        let (rb_ra, rb_dec) = self.read_equatorial_jnow()?;
        let offset_deg = angular_separation_deg(ra_deg, dec_deg, rb_ra, rb_dec);
        Ok(Err(SyncRejection {
            offset_deg,
            readback_jnow: (rb_ra, rb_dec),
        }))
    }

    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
        Ok(if self.send_action(":ST1#")? {
            StartTrackingOutcome::Started
        } else {
            StartTrackingOutcome::Refused
        })
    }

    fn stop_tracking(&mut self) -> IoResult<bool> {
        self.send_action(":ST0#")
    }

    fn abort(&mut self) -> IoResult<()> {
        // Bound dead-Wi-Fi abort() to <= 1.0 s (within MOUNT_SHUTDOWN_GRACE) and bypass cancellation
        // so motor halts always execute, restoring normal timeouts before returning.
        let _ = self
            .stream
            .set_write_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));
        let no_cancel = MountCancel::never();
        let res = (|| -> IoResult<()> {
            let _ = send_action_on(
                &mut self.stream,
                ":Q#",
                MOUNT_IO_ATTEMPT_TIMEOUT,
                &no_cancel,
            )?;
            self.stop_manual_axes_with(MOUNT_IO_ATTEMPT_TIMEOUT, &no_cancel)
        })();
        let _ = self.stream.set_read_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));
        let _ = self.stream.set_write_timeout(Some(MOUNT_IO_TIMEOUT));
        self.manual_axes = [0, 0];
        res
    }

    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
        let a1 = axis1_dir.clamp(-1, 1);
        let a2 = axis2_dir.clamp(-1, 1);
        if (a1 == 0 && a2 == 0) || speed == 0 {
            return self.stop_manual_axes();
        }

        let spd = speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED);
        let speed_changed = self.last_manual_speed != Some(spd);
        if speed_changed {
            // Many V2.5/V3.10 firmwares ignore `:SRn#` for already-running arrow motion.
            self.stop_manual_axes()?;
            self.require_action(&format!(":SR{}#", spd))?;
            self.last_manual_speed = Some(spd);
        }

        self.set_manual_axis(0, a1, ":qR#", ":me#", ":mw#")?;
        self.set_manual_axis(1, a2, ":qD#", ":mn#", ":ms#")
    }

    fn unpark(&mut self) -> IoResult<bool> {
        self.send_action(":MP0#")
    }

    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, utc_ms: i64) -> IoResult<()> {
        let (lon_cmd, lat_cmd) = format_site_commands(self.dialect, lat_deg, lon_deg)?;
        self.require_action(&lon_cmd)?;
        self.require_action(&lat_cmd)?;
        self.require_action(":SG+000#")?;
        self.require_action(":SDS0#")?;

        match self.dialect {
            IoptronDialect::V25 => {
                let (date_cmd, time_cmd) = format_utc_v25(utc_ms)?;
                self.require_action(&date_cmd)?;
                self.require_action(&time_cmd)?;
            }
            IoptronDialect::V310 => {
                let sut_cmd = format_sut_v310(utc_ms)?;
                self.require_action(&sut_cmd)?;
            }
        }
        Ok(())
    }
}

fn invalid_input(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, msg.into())
}

fn send_raw(stream: &mut TcpStream, bytes: &[u8]) -> IoResult<()> {
    stream.write_all(bytes)?;
    stream.flush()
}

fn send_action_on(
    stream: &mut TcpStream,
    cmd: &str,
    timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<bool> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    trace!("iOptron TX: {}", cmd);
    send_raw(stream, cmd.as_bytes())?;
    let mut reply = [0u8; 1];
    read_exact_cancellable(stream, &mut reply, timeout, cancel)?;
    trace!("iOptron RX: {:?}", reply[0] as char);
    match reply[0] {
        ACK_OK => Ok(true),
        ACK_REJECT => {
            debug!("iOptron mount rejected command {} ('0')", cmd);
            Ok(false)
        }
        other => Err(invalid_data(format!(
            "Unexpected 1-byte iOptron reply 0x{:02x} to {}",
            other, cmd
        ))),
    }
}

fn poll_read_cancellable(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
    shrunk_timeout: &mut bool,
    cancel: &MountCancel,
    timeout_msg: &'static str,
) -> IoResult<usize> {
    loop {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(Error::new(ErrorKind::TimedOut, timeout_msg));
        }
        if rem < MOUNT_IO_ATTEMPT_TIMEOUT {
            stream.set_read_timeout(Some(rem.max(MIN_SOCKET_TIMEOUT)))?;
            *shrunk_timeout = true;
        }
        match stream.read(dst) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "iOptron peer closed connection",
                ));
            }
            Ok(n) => return Ok(n),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                ) => {}
            Err(e) => return Err(e),
        }
    }
}

fn read_exact_cancellable(
    stream: &mut TcpStream,
    buf: &mut [u8],
    total_timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<()> {
    let deadline = Instant::now() + total_timeout;
    let mut read_so_far = 0usize;
    let mut shrunk_timeout = false;
    let mut res = Ok(());
    while read_so_far < buf.len() {
        match poll_read_cancellable(
            stream,
            &mut buf[read_so_far..],
            deadline,
            &mut shrunk_timeout,
            cancel,
            "iOptron fixed-length reply timed out",
        ) {
            Ok(n) => read_so_far += n,
            Err(e) => {
                res = Err(e);
                break;
            }
        }
    }
    if shrunk_timeout {
        let _ = stream.set_read_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));
    }
    res
}

fn read_until_hash_cancellable(
    stream: &mut TcpStream,
    total_timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<Vec<u8>> {
    let deadline = Instant::now() + total_timeout;
    let mut buf = Vec::with_capacity(INITIAL_HASH_BUF_CAP);
    let mut byte = [0u8; 1];
    let mut shrunk_timeout = false;
    let res = loop {
        if let Err(e) = poll_read_cancellable(
            stream,
            &mut byte,
            deadline,
            &mut shrunk_timeout,
            cancel,
            "iOptron '#' reply timed out",
        ) {
            break Err(e);
        }
        if byte[0] == HASH_TERM {
            break Ok(buf);
        }
        if buf.len() >= MAX_HASH_REPLY_LEN {
            break Err(invalid_data("iOptron '#' reply exceeded maximum length"));
        }
        buf.push(byte[0]);
    };
    if shrunk_timeout {
        let _ = stream.set_read_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));
    }
    res
}

fn identify_model(code: &str) -> (String, bool, ZeroSupport) {
    use ZeroSupport::{GotoOnly, HomeSensor, ManualSet};
    let (name, is_alt_az, zero) = match code {
        "0035" => ("HAZ31", true, GotoOnly),
        "8035" => ("HAZ31SM", true, GotoOnly),
        "0052" => ("HAZ46", true, GotoOnly),
        "8052" => ("HAZ46SM", true, GotoOnly),
        "0073" => ("HAZ71", true, GotoOnly),
        "0123" => ("HAZ130", true, GotoOnly),
        "5035" => ("AZ Mount Pro", true, GotoOnly),
        "9035" => ("AZ Mount Pro SM", true, GotoOnly),
        "8033" => ("HAE29 AA", true, ManualSet),
        "8034" => ("HAE29EC AA", true, ManualSet),
        "8050" => ("HAE43 AA", true, HomeSensor),
        "8051" => ("HAE43EC AA", true, HomeSensor),
        "8068" => ("HAE69 AA", true, HomeSensor),
        "8069" => ("HAE69EC AA", true, HomeSensor),
        "0046" | "5045" => ("iEQ45 Pro AA", true, ManualSet),
        "0013" | "0022" | "0032" | "0038" | "0055" | "0056" | "0064" | "0065" | "5010" => {
            return (format!("iOptron AA ({})", code), true, ManualSet);
        }
        "0011" => ("SmartEQ Pro+", false, ManualSet),
        "0015" => ("HEM15", false, ManualSet),
        "0025" => ("CEM25", false, ManualSet),
        "0026" => ("CEM26", false, ManualSet),
        "0027" => ("HEM27", false, HomeSensor),
        "0028" => ("GEM28", false, ManualSet),
        "0029" => ("GEM28EC", false, ManualSet),
        "0030" => ("iEQ30 Pro", false, ManualSet),
        "0033" => ("HAE29", false, ManualSet),
        "0034" => ("HAE29EC", false, ManualSet),
        "0040" => ("CEM40", false, HomeSensor),
        "0041" => ("CEM40EC", false, HomeSensor),
        "0043" => ("GEM45", false, HomeSensor),
        "0044" => ("GEM45EC", false, HomeSensor),
        "0045" => ("iEQ45 Pro", false, ManualSet),
        "0050" => ("HAE43", false, HomeSensor),
        "0051" => ("HAE43EC", false, HomeSensor),
        "0060" => ("CEM60", false, HomeSensor),
        "0061" => ("CEM60EC", false, HomeSensor),
        "0068" => ("HAE69", false, HomeSensor),
        "0069" => ("HAE69EC", false, HomeSensor),
        "0070" => ("CEM70", false, HomeSensor),
        "0071" => ("CEM70G", false, HomeSensor),
        "0072" => ("CEM70EC", false, HomeSensor),
        "0120" => ("CEM120", false, HomeSensor),
        "0121" => ("CEM120EC", false, HomeSensor),
        "0122" => ("CEM120EC2", false, HomeSensor),
        _ => return (format!("iOptron ({})", code), false, ManualSet),
    };
    (name.to_string(), is_alt_az, zero)
}

fn parse_gls(payload: &[u8]) -> IoResult<(IoptronDialect, bool, u8)> {
    match payload.len() {
        GLS_V25_LEN => {
            let (gps, sys) = (payload[GLS_V25_GPS_IDX], payload[GLS_V25_SYS_IDX]);
            validate_sys_status(sys)?;
            Ok((IoptronDialect::V25, gps == GPS_LOCKED_BYTE, sys))
        }
        GLS_V310_LEN => {
            let (gps, sys) = (payload[GLS_V310_GPS_IDX], payload[GLS_V310_SYS_IDX]);
            validate_sys_status(sys)?;
            Ok((IoptronDialect::V310, gps == GPS_LOCKED_BYTE, sys))
        }
        len => Err(invalid_data(format!(
            "Unexpected :GLS# payload length {} (expected {} or {})",
            len, GLS_V25_LEN, GLS_V310_LEN
        ))),
    }
}

fn validate_sys_status(sys: u8) -> IoResult<()> {
    if (SYS_STOPPED..=SYS_AT_ZERO).contains(&sys) {
        Ok(())
    } else {
        Err(invalid_data(format!(
            "Invalid iOptron SysStatus byte 0x{:02x}",
            sys
        )))
    }
}

fn parse_dec_centi_arcsec(bytes: &[u8]) -> IoResult<f64> {
    let dec_centi = parse_signed_ascii_i64(bytes)?;
    Ok((dec_centi as f64 / CENTI_ARCSEC_PER_DEG).clamp(-90.0, 90.0))
}

fn parse_gec_v25(payload: &[u8]) -> IoResult<(f64, f64)> {
    if payload.len() != GEC_V25_LEN {
        return Err(invalid_data(format!(
            "Expected {}-byte :GEC# payload, got {}",
            GEC_V25_LEN,
            payload.len()
        )));
    }
    let dec_deg = parse_dec_centi_arcsec(&payload[..EQ_DEC_LEN])?;
    let ra_ms = parse_unsigned_ascii_u64(&payload[EQ_DEC_LEN..GEC_V25_LEN])?;
    let ra_deg = (ra_ms as f64 / RA_MS_PER_DEG).rem_euclid(360.0);
    Ok((ra_deg, dec_deg))
}

fn parse_gep_v310(payload: &[u8]) -> IoResult<(f64, f64)> {
    if payload.len() != GEP_V310_LEN {
        return Err(invalid_data(format!(
            "Expected {}-byte :GEP# payload, got {}",
            GEP_V310_LEN,
            payload.len()
        )));
    }
    let dec_deg = parse_dec_centi_arcsec(&payload[..EQ_DEC_LEN])?;
    let ra_centi = parse_unsigned_ascii_u64(&payload[EQ_DEC_LEN..GEP_V310_RA_END])?;
    let ra_deg = (ra_centi as f64 / CENTI_ARCSEC_PER_DEG).rem_euclid(360.0);
    Ok((ra_deg, dec_deg))
}

fn parse_signed_ascii_i64(bytes: &[u8]) -> IoResult<i64> {
    let s = from_utf8(bytes).map_err(|_| invalid_data("Non-UTF8 signed field"))?;
    if !(s.starts_with('+') || s.starts_with('-')) {
        return Err(invalid_data(format!("Missing sign in field {:?}", s)));
    }
    s.parse::<i64>()
        .map_err(|_| invalid_data(format!("Invalid signed field {:?}", s)))
}

fn parse_unsigned_ascii_u64(bytes: &[u8]) -> IoResult<u64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(invalid_data("Non-digit unsigned field"));
    }
    let s = from_utf8(bytes).map_err(|_| invalid_data("Non-UTF8 unsigned field"))?;
    s.parse::<u64>()
        .map_err(|_| invalid_data(format!("Invalid unsigned field {:?}", s)))
}

fn format_signed_scaled(deg: f64, limit: f64, scale: f64) -> IoResult<(char, u64)> {
    if !deg.is_finite() {
        return Err(invalid_input("Coordinate must be finite"));
    }
    let clamped = deg.clamp(-limit, limit);
    let sign = if clamped < 0.0 { '-' } else { '+' };
    let max_mag = (limit * scale).round() as u64;
    let mag = ((clamped.abs() * scale).round() as u64).min(max_mag);
    Ok((sign, mag))
}

fn format_set_ra(dialect: IoptronDialect, ra_deg: f64) -> IoResult<String> {
    if !ra_deg.is_finite() {
        return Err(invalid_input("RA must be finite"));
    }
    let ra_norm = ra_deg.rem_euclid(360.0);
    Ok(match dialect {
        IoptronDialect::V25 => {
            let ms = ((ra_norm * RA_MS_PER_DEG).round() as u64) % MS_PER_DAY;
            format!(":Sr{:08}#", ms)
        }
        IoptronDialect::V310 => {
            let max_centi = (360.0 * CENTI_ARCSEC_PER_DEG) as u64;
            let centi = ((ra_norm * CENTI_ARCSEC_PER_DEG).round() as u64) % max_centi;
            format!(":SRA{:09}#", centi)
        }
    })
}

fn format_set_dec(dec_deg: f64) -> IoResult<String> {
    let (sign, centi) = format_signed_scaled(dec_deg, 90.0, CENTI_ARCSEC_PER_DEG)?;
    Ok(format!(":Sd{}{:08}#", sign, centi))
}

fn format_site_commands(
    dialect: IoptronDialect,
    lat_deg: f64,
    lon_deg: f64,
) -> IoResult<(String, String)> {
    match dialect {
        IoptronDialect::V25 => {
            let (lon_sign, lon_as) = format_signed_scaled(lon_deg, 180.0, ARCSEC_PER_DEG)?;
            let (lat_sign, lat_as) = format_signed_scaled(lat_deg, 90.0, ARCSEC_PER_DEG)?;
            Ok((
                format!(":Sg{}{:06}#", lon_sign, lon_as),
                format!(":St{}{:06}#", lat_sign, lat_as),
            ))
        }
        IoptronDialect::V310 => {
            let (lon_sign, lon_c) = format_signed_scaled(lon_deg, 180.0, CENTI_ARCSEC_PER_DEG)?;
            let (lat_sign, lat_c) = format_signed_scaled(lat_deg, 90.0, CENTI_ARCSEC_PER_DEG)?;
            Ok((
                format!(":SLO{}{:08}#", lon_sign, lon_c),
                format!(":SLA{}{:08}#", lat_sign, lat_c),
            ))
        }
    }
}

fn format_sut_v310(utc_ms: i64) -> IoResult<String> {
    if utc_ms < J2000_NOON_UNIX_MS {
        return Err(invalid_input(format!(
            "UTC timestamp {} precedes J2000.0 noon",
            utc_ms
        )));
    }
    let j2000_ms = (utc_ms - J2000_NOON_UNIX_MS) as u64;
    Ok(format!(":SUT{:013}#", j2000_ms))
}

fn format_utc_v25(utc_ms: i64) -> IoResult<(String, String)> {
    let dt = DateTime::from_timestamp_millis(utc_ms)
        .ok_or_else(|| invalid_input("Invalid UTC timestamp"))?;
    let yy = dt.year().rem_euclid(100);
    Ok((
        format!(":SC{:02}{:02}{:02}#", yy, dt.month(), dt.day()),
        format!(":SL{:02}{:02}{:02}#", dt.hour(), dt.minute(), dt.second()),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::CancelSignal;
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread::{sleep, spawn};

    fn format_mock_equatorial(dialect: IoptronDialect, ra_deg: f64, dec_deg: f64) -> String {
        let (sign, dec_c) = format_signed_scaled(dec_deg, 90.0, CENTI_ARCSEC_PER_DEG).unwrap();
        match dialect {
            IoptronDialect::V25 => {
                let ra_ms =
                    ((ra_deg.rem_euclid(360.0) * RA_MS_PER_DEG).round() as u64) % MS_PER_DAY;
                format!("{}{:08}{:08}#", sign, dec_c, ra_ms)
            }
            IoptronDialect::V310 => {
                let max_centi = (360.0 * CENTI_ARCSEC_PER_DEG) as u64;
                let ra_c =
                    ((ra_deg.rem_euclid(360.0) * CENTI_ARCSEC_PER_DEG).round() as u64) % max_centi;
                format!("{}{:08}{:09}10#", sign, dec_c, ra_c)
            }
        }
    }

    #[test]
    fn test_identify_model_alt_az_and_eq() {
        assert_eq!(
            identify_model("0035"),
            ("HAZ31".to_string(), true, ZeroSupport::GotoOnly)
        );
        assert_eq!(
            identify_model("8035"),
            ("HAZ31SM".to_string(), true, ZeroSupport::GotoOnly)
        );
        assert_eq!(
            identify_model("5035"),
            ("AZ Mount Pro".to_string(), true, ZeroSupport::GotoOnly)
        );
        assert_eq!(
            identify_model("8033"),
            ("HAE29 AA".to_string(), true, ZeroSupport::ManualSet)
        );
        assert_eq!(
            identify_model("0033"),
            ("HAE29".to_string(), false, ZeroSupport::ManualSet)
        );
        assert_eq!(
            identify_model("0011"),
            ("SmartEQ Pro+".to_string(), false, ZeroSupport::ManualSet)
        );
        assert_eq!(
            identify_model("0027"),
            ("HEM27".to_string(), false, ZeroSupport::HomeSensor)
        );
        assert_eq!(
            identify_model("0040"),
            ("CEM40".to_string(), false, ZeroSupport::HomeSensor)
        );
        assert_eq!(
            identify_model("0072"),
            ("CEM70EC".to_string(), false, ZeroSupport::HomeSensor)
        );
        assert_eq!(
            identify_model("0121"),
            ("CEM120EC".to_string(), false, ZeroSupport::HomeSensor)
        );
        assert_eq!(
            identify_model("0122"),
            ("CEM120EC2".to_string(), false, ZeroSupport::HomeSensor)
        );
        assert_eq!(
            identify_model("9999"),
            ("iOptron (9999)".to_string(), false, ZeroSupport::ManualSet)
        );
    }

    #[test]
    fn test_parse_gls_v25_and_v310() {
        let v25 = b"-440712459820210111";
        assert_eq!(v25.len(), 19);
        assert_eq!(parse_gls(v25).unwrap(), (IoptronDialect::V25, true, b'1'));

        let v310 = b"-4407120045982000171011";
        assert_eq!(v310.len(), 23);
        assert_eq!(
            parse_gls(v310).unwrap(),
            (IoptronDialect::V310, false, b'7')
        );

        assert!(parse_gls(b"short").is_err());
    }

    #[test]
    fn test_ra_wraparound_dec_clamping_and_nan_rejection() {
        assert_eq!(
            format_set_ra(IoptronDialect::V310, 359.9999999).unwrap(),
            ":SRA000000000#"
        );
        assert_eq!(
            format_set_ra(IoptronDialect::V25, 359.9999999).unwrap(),
            ":Sr00000000#"
        );
        assert_eq!(
            format_set_ra(IoptronDialect::V310, 180.0).unwrap(),
            ":SRA064800000#"
        );
        assert_eq!(
            format_set_ra(IoptronDialect::V25, 180.0).unwrap(),
            ":Sr43200000#"
        );
        assert!(format_set_ra(IoptronDialect::V310, f64::NAN).is_err());

        assert_eq!(format_set_dec(45.0).unwrap(), ":Sd+16200000#");
        assert_eq!(format_set_dec(-95.0).unwrap(), ":Sd-32400000#");
        assert_eq!(format_set_dec(95.0).unwrap(), ":Sd+32400000#");
        assert!(format_set_dec(f64::INFINITY).is_err());
    }

    #[test]
    fn test_parse_gec_v25_and_gep_v310() {
        let (ra, dec) = parse_gec_v25(b"+1620000043200000").unwrap();
        assert!((ra - 180.0).abs() < 1e-6);
        assert!((dec - 45.0).abs() < 1e-6);

        let (ra, dec) = parse_gep_v310(b"-1098000003240000010").unwrap();
        assert!((ra - 90.0).abs() < 1e-6);
        assert!((dec - (-30.5)).abs() < 1e-6);
    }

    #[test]
    fn test_site_and_time_formatting() {
        assert_eq!(
            format_site_commands(IoptronDialect::V25, 37.75, -122.5).unwrap(),
            (":Sg-441000#".to_string(), ":St+135900#".to_string())
        );
        assert_eq!(
            format_site_commands(IoptronDialect::V310, 37.75, -122.5).unwrap(),
            (":SLO-44100000#".to_string(), ":SLA+13590000#".to_string())
        );
        assert!(format_site_commands(IoptronDialect::V310, f64::NAN, 0.0).is_err());

        assert!(format_sut_v310(J2000_NOON_UNIX_MS - 1).is_err());
        assert_eq!(
            format_sut_v310(J2000_NOON_UNIX_MS).unwrap(),
            ":SUT0000000000000#"
        );
        assert_eq!(
            format_sut_v310(J2000_NOON_UNIX_MS + 123_456).unwrap(),
            ":SUT0000000123456#"
        );

        let (sc, sl) = format_utc_v25(J2000_NOON_UNIX_MS).unwrap();
        assert_eq!(sc, ":SC000101#");
        assert_eq!(sl, ":SL120000#");
    }

    fn spawn_mock_ioptron_server(
        dialect: IoptronDialect,
        model_code: &'static [u8; 4],
        gps_byte: u8,
        sys_byte: u8,
    ) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_clone = log.clone();

        spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut ra_deg = 10.0_f64;
            let mut dec_deg = 20.0_f64;
            let mut target_ra = 10.0_f64;
            let mut target_dec = 20.0_f64;

            loop {
                let mut cmd = Vec::new();
                let mut b = [0u8; 1];
                loop {
                    if sock.read_exact(&mut b).is_err() {
                        return;
                    }
                    cmd.push(b[0]);
                    if b[0] == b'#' {
                        break;
                    }
                }
                let cmd_str = String::from_utf8_lossy(&cmd).to_string();
                log_clone.lock().unwrap().push(cmd_str.clone());

                match cmd_str.as_str() {
                    ":MountInfo#" => sock.write_all(model_code).unwrap(),
                    ":GLS#" => {
                        let reply = match dialect {
                            IoptronDialect::V25 => {
                                format!(
                                    "-440712459820{}{}0111#",
                                    gps_byte as char, sys_byte as char
                                )
                            }
                            IoptronDialect::V310 => {
                                format!(
                                    "-4407120045982000{}{}0111#",
                                    gps_byte as char, sys_byte as char
                                )
                            }
                        };
                        sock.write_all(reply.as_bytes()).unwrap();
                    }
                    ":GEC#" | ":GEP#" => {
                        let reply = format_mock_equatorial(dialect, ra_deg, dec_deg);
                        sock.write_all(reply.as_bytes()).unwrap();
                    }
                    ":CM#" => {
                        ra_deg = target_ra;
                        dec_deg = target_dec;
                        sock.write_all(b"1").unwrap();
                    }
                    s if s.starts_with(":SRA") => {
                        target_ra = s[4..s.len() - 1].parse::<u64>().unwrap() as f64 / 360_000.0;
                        sock.write_all(b"1").unwrap();
                    }
                    s if s.starts_with(":Sr") => {
                        target_ra = s[3..s.len() - 1].parse::<u64>().unwrap() as f64 / 240_000.0;
                        sock.write_all(b"1").unwrap();
                    }
                    s if s.starts_with(":Sd") => {
                        target_dec = s[3..s.len() - 1].parse::<i64>().unwrap() as f64 / 360_000.0;
                        sock.write_all(b"1").unwrap();
                    }
                    ":mn#" | ":ms#" | ":me#" | ":mw#" => {
                        // Directional arrow commands produce no reply on iOptron V2.5/V3.10.
                    }
                    _ => sock.write_all(b"1").unwrap(),
                }
            }
        });

        (port, log)
    }

    #[test]
    fn test_tcp_roundtrip_v310_haz31() {
        let (port, log) = spawn_mock_ioptron_server(IoptronDialect::V310, b"0035", b'1', b'1');
        let mut m = IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.dialect, IoptronDialect::V310);
        assert_eq!(m.model_name(), "HAZ31");
        assert!(m.is_alt_az());

        let st = m.poll().unwrap();
        assert!(st.is_tracking);
        assert!(!st.gps_locked);
        assert!((st.ra_jnow_deg - 10.0).abs() < 1e-4);

        m.sync_site_time(37.75, -122.5, J2000_NOON_UNIX_MS + 1000)
            .unwrap();
        assert!(m.sync_jnow(120.5, 33.25).unwrap().is_ok());
        assert!(m.goto_jnow(125.0, 35.0, false).unwrap());
        assert!(m.stop_tracking().unwrap());
        m.abort().unwrap();

        let cmds = log.lock().unwrap();
        assert!(cmds.iter().any(|c| c == ":MountInfo#"));
        assert!(cmds.iter().any(|c| c == ":SG+000#"));
        assert!(cmds.iter().any(|c| c == ":SDS0#"));
        assert!(cmds.iter().any(|c| c.starts_with(":SUT")));
        assert!(cmds.iter().any(|c| c == ":MS1#"));
        assert!(cmds.iter().any(|c| c == ":ST0#"));
        assert!(cmds.iter().any(|c| c == ":Q#"));
        // Only `poll()` queries `:GEP#`; `sync_jnow()` trusts `:CM#`'s `'1'` ack.
        assert_eq!(cmds.iter().filter(|c| c.as_str() == ":GEP#").count(), 1);
    }

    #[test]
    fn test_sync_jnow_stale_readback_ack_and_explicit_rejection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let read_hash_cmd = |s: &mut TcpStream| {
                let mut buf = Vec::new();
                let mut b = [0u8; 1];
                loop {
                    s.read_exact(&mut b).unwrap();
                    buf.push(b[0]);
                    if b[0] == b'#' {
                        return String::from_utf8(buf).unwrap();
                    }
                }
            };
            assert_eq!(read_hash_cmd(&mut sock), ":MountInfo#");
            sock.write_all(b"0035").unwrap();
            assert_eq!(read_hash_cmd(&mut sock), ":GLS#");
            sock.write_all(b"-4407120045982000110111#").unwrap();

            // 1) `:CM#` replies `'1'` -> succeeds immediately without querying `:GEP#`.
            assert!(read_hash_cmd(&mut sock).starts_with(":SRA"));
            sock.write_all(b"1").unwrap();
            assert!(read_hash_cmd(&mut sock).starts_with(":Sd"));
            sock.write_all(b"1").unwrap();
            assert_eq!(read_hash_cmd(&mut sock), ":CM#");
            sock.write_all(b"1").unwrap();

            // 2) `:CM#` replies `'0'` -> queries `:GEP#` and reports `SyncRejection`.
            assert!(read_hash_cmd(&mut sock).starts_with(":SRA"));
            sock.write_all(b"1").unwrap();
            assert!(read_hash_cmd(&mut sock).starts_with(":Sd"));
            sock.write_all(b"1").unwrap();
            assert_eq!(read_hash_cmd(&mut sock), ":CM#");
            sock.write_all(b"0").unwrap();
            assert_eq!(read_hash_cmd(&mut sock), ":GEP#");
            let stale = format_mock_equatorial(IoptronDialect::V310, 10.0, 20.0);
            sock.write_all(stale.as_bytes()).unwrap();
        });

        let mut m = IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert!(m.sync_jnow(45.0, 20.0).unwrap().is_ok());

        let rej = m.sync_jnow(45.0, 20.0).unwrap().unwrap_err();
        assert!((rej.readback_jnow.0 - 10.0).abs() < 1e-4);
        assert!((rej.readback_jnow.1 - 20.0).abs() < 1e-4);
        assert!(rej.offset_deg > 30.0);
    }

    #[test]
    fn test_tcp_roundtrip_v25_az_mount_pro() {
        let (port, log) = spawn_mock_ioptron_server(IoptronDialect::V25, b"5035", b'2', b'6');
        let mut m = IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.dialect, IoptronDialect::V25);
        assert_eq!(m.model_name(), "AZ Mount Pro");
        assert!(m.is_alt_az());

        let st = m.poll().unwrap();
        assert!(st.is_parked);
        assert!(st.gps_locked);
        assert!(m.unpark().unwrap());
        assert!(m.sync_jnow(210.25, -15.5).unwrap().is_ok());
        assert!(m.goto_jnow(215.0, -10.0, false).unwrap());

        let cmds = log.lock().unwrap();
        assert!(cmds.iter().any(|c| c == ":GEC#"));
        assert!(cmds.iter().any(|c| c == ":MP0#"));
        assert!(cmds.iter().any(|c| c == ":MS#"));
    }

    #[test]
    fn test_rejects_non_numeric_mount_info() {
        let (port, _) = spawn_mock_ioptron_server(IoptronDialect::V310, b"1#\r\n", b'2', b'1');
        assert!(IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).is_err());
    }

    #[test]
    fn test_manual_slew_protocol_reversals_speed_change_and_abort() {
        let (port, log) = spawn_mock_ioptron_server(IoptronDialect::V310, b"0035", b'1', b'7');
        let mut m = IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();

        // Start East at speed 5 -> :SR5# then :me# (no reply).
        m.manual_slew(1, 0, 5).unwrap();
        // Repeating the same state is a no-op on the wire.
        m.manual_slew(1, 0, 5).unwrap();
        // Reverse Axis 1 (East -> West) -> :qR# before :mw#.
        m.manual_slew(-1, 0, 5).unwrap();
        // Change speed mid-slew (5 -> 9) and add North -> :q#, :SR9#, :mw#, :mn#.
        m.manual_slew(-1, 1, 9).unwrap();
        // Drop Axis 2 only -> :qD#.
        m.manual_slew(-1, 0, 9).unwrap();
        // Abort while manual motion is active must send BOTH :Q# and :q#!
        m.abort().unwrap();
        // Follow-up poll confirms TCP stream stayed completely synchronized.
        let _ = m.poll().unwrap();

        let cmds = log.lock().unwrap();
        let manual_seq: Vec<&str> = cmds
            .iter()
            .skip_while(|c| !c.starts_with(":SR"))
            .take_while(|c| *c != ":GLS#")
            .map(String::as_str)
            .collect();
        assert_eq!(
            manual_seq,
            vec![
                ":SR5#", ":me#", ":qR#", ":mw#", ":q#", ":SR9#", ":mw#", ":mn#", ":qD#", ":Q#",
                ":q#",
            ]
        );
    }

    #[test]
    fn test_ioptron_partial_read_across_slices_and_cancel() {
        // 1) Partial reply split across > 500 ms (slice boundary) must preserve initial bytes.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req = [0u8; 64];
            let _ = sock.read(&mut req);
            sock.write_all(b"00").unwrap();
            sleep(Duration::from_millis(620));
            sock.write_all(b"35").unwrap();
            let _ = sock.read(&mut req);
            let gls = b"+12345678+1234567812101#";
            sock.write_all(&gls[..10]).unwrap();
            sleep(Duration::from_millis(620));
            sock.write_all(&gls[10..]).unwrap();
        });
        let m = IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.model_name(), "HAZ31");
        assert_eq!(m.dialect, IoptronDialect::V310);

        // 2) Cancellation aborts a stalled read within one 500 ms slice (well below 3.0 s).
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let silent_port = silent.local_addr().unwrap().port();
        spawn(move || {
            let (_sock, _) = silent.accept().unwrap();
            sleep(Duration::from_secs(3));
        });
        let signal = Arc::new(CancelSignal::default());
        let cancel = MountCancel::from_signal(&signal);
        let signal_t = signal.clone();
        spawn(move || {
            sleep(Duration::from_millis(120));
            signal_t.request_shutdown();
        });
        let t0 = Instant::now();
        assert!(IoptronMount::connect("127.0.0.1", silent_port, None, cancel).is_err());
        assert!(
            t0.elapsed() < Duration::from_millis(900),
            "Cancelled iOptron handshake took too long: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn test_zero_position_capabilities_and_commands() {
        // 1) Verify all 3 ZeroSupport tiers (HAZ31 GotoOnly, HAE43 HomeSensor, HAE29 ManualSet)
        //    gate both capability flags and wire TX commands.
        for (code, exp_search, exp_set) in [
            (b"0035", false, false),
            (b"0050", true, false),
            (b"0033", false, true),
        ] {
            let (port, log) = spawn_mock_ioptron_server(IoptronDialect::V310, code, b'2', b'7');
            let mut m =
                IoptronMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
            assert!(m.can_goto_zero());
            assert_eq!(m.can_search_zero(), exp_search);
            assert_eq!(m.can_set_zero(), exp_set);
            assert!(m.goto_zero_position().unwrap());
            assert_eq!(m.search_zero_position().unwrap(), exp_search);
            assert_eq!(m.set_zero_position().unwrap(), exp_set);
            let cmds = log.lock().unwrap();
            assert!(cmds.iter().any(|c| c == ":MH#"));
            assert_eq!(cmds.iter().any(|c| c == ":MSH#"), exp_search);
            assert_eq!(cmds.iter().any(|c| c == ":SZP#"), exp_set);
        }

        // 2) Firmware rejection ('0') returns Ok(false) cleanly without disconnecting.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let rej_port = listener.local_addr().unwrap().port();
        spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req = [0u8; 64];
            let _ = sock.read(&mut req);
            sock.write_all(b"0033").unwrap();
            let _ = sock.read(&mut req);
            sock.write_all(b"+12345678+1234567812101#").unwrap();
            for _ in 0..2 {
                let _ = sock.read(&mut req);
                sock.write_all(b"0").unwrap();
            }
        });
        let mut rej =
            IoptronMount::connect("127.0.0.1", rej_port, None, MountCancel::never()).unwrap();
        assert!(!rej.set_zero_position().unwrap());
        assert!(!rej.goto_zero_position().unwrap());

        // 3) Verify 3-tier capability table across representative models.
        for code in [
            "0035", "8035", "0052", "8052", "0073", "0123", "5035", "9035",
        ] {
            assert_eq!(
                identify_model(code).2,
                ZeroSupport::GotoOnly,
                "Expected ZeroSupport::GotoOnly for {}",
                code
            );
        }
        for code in [
            "0027", "0040", "0041", "0043", "0044", "0050", "0051", "8050", "8051", "0060", "0061",
            "0068", "0069", "8068", "8069", "0070", "0071", "0072", "0120", "0121", "0122",
        ] {
            assert_eq!(
                identify_model(code).2,
                ZeroSupport::HomeSensor,
                "Expected ZeroSupport::HomeSensor for {}",
                code
            );
        }
        for code in [
            "0011", "0015", "0025", "0026", "0028", "0029", "0030", "0033", "0034", "8033", "8034",
            "0045", "0046", "5045", "9999",
        ] {
            assert_eq!(
                identify_model(code).2,
                ZeroSupport::ManualSet,
                "Expected ZeroSupport::ManualSet for {}",
                code
            );
        }
    }
}
