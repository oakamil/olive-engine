// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Unified Class A LX200 TCP Wi-Fi mount driver (`TCP 4030` / `9998`).
//!
//! Supports ZWO AM3/AM5(N), OnStep/OnStepX/Pegasus NYX, Meade (Classic, AutoStar #497/AudioStar,
//! AutoStar II / LX200GPS), and generic SkySafari-compatible LX200 controllers behind one shared
//! generic LX200 core with automatic `:GVP#` dialect detection.

use std::io::{Error, ErrorKind, Result as IoResult};
#[cfg(test)]
use std::net::TcpStream;
use std::str::from_utf8;
use std::thread::sleep;
use std::time::{Duration, Instant};

use chrono::{DateTime, Datelike, Timelike};
use log::{debug, info, trace, warn};

use super::net::{read_exact_cancellable, read_until_hash_cancellable};
use super::{
    ByteTransport, MANUAL_SLEW_MAX_SPEED, MANUAL_SLEW_MIN_SPEED, MOUNT_IO_ATTEMPT_TIMEOUT,
    MOUNT_IO_TIMEOUT, MountCancel, MountDriver, MountNotice, MountRawStatus, StartTrackingOutcome,
    SyncRejection, TcpConnector, TcpTransport, TrackingRate, angular_separation_deg, cancelled_err,
    connect_tcp_stream, invalid_data,
};

const GVP_TIMEOUT: Duration = Duration::from_millis(1_500);
pub(super) const PROBE_TIMEOUT: Duration = Duration::from_millis(600);
const CM_TIMEOUT: Duration = Duration::from_millis(1_000);
const MS_REASON_TIMEOUT: Duration = Duration::from_millis(500);
const ACK_FLUSH_TIMEOUT: Duration = Duration::from_millis(150);
const GW_HASH_PEEK_TIMEOUT: Duration = Duration::from_millis(100);
const SC_ONSTEP_PEEK_TIMEOUT: Duration = Duration::from_millis(250);
const SC_SECOND_TIMEOUT: Duration = Duration::from_secs(5);
const NO_REPLY_SETTLE: Duration = Duration::from_millis(50);
const SLEEP_SLICE: Duration = Duration::from_millis(10);
const ABORT_ALL_CMD: &[u8] = b":Q#:Qe#:Qw#:Qn#:Qs#";
const MEADE_SYNC_READBACK_TOL_DEG: f64 = 0.25;
/// Sky-delta threshold (`0.5'` = `30"`) for generic LX200 mounts without `:D#`:
/// safely above `:GR#`'s `15"` 1s-RA LSB while staying active down to ~10x deceleration.
const GENERIC_SLEW_DELTA_DEG: f64 = 0.5 / 60.0;
const ZWO_PARK_MIN_FW: (u32, u32, u32) = (1, 1, 9);
/// Maps Olive UI speeds `1..=9` onto ZWO/OnStep `:R<n>#` rates (`1x, 2x, 4x, 8x, 20x, 48-60x, Half, Half, Max`),
/// avoiding sub-sidereal `:R1#` (`0.5x`) and OnStepX `<=1x` NVRAM writes on speed 1.
const ZWO_ONSTEP_RATES: [u8; 9] = [2, 3, 4, 5, 6, 7, 8, 8, 9];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lx200Dialect {
    Zwo,
    OnStep,
    Meade,
}

#[derive(Debug, PartialEq, Eq)]
enum BoolReply {
    Ok,
    Rejected,
    ErrorCode(String),
}

/// Blocking client for unified LX200-compatible Wi-Fi TCP and USB-serial mounts.
pub(super) struct Lx200Mount {
    io: Box<dyn ByteTransport>,
    cancel: MountCancel,
    dialect: Lx200Dialect,
    model_name: String,
    is_alt_az: bool,
    has_park: bool,  // ZWO fw >= 1.1.9 (:Gps# / :Spu#)
    has_gw: bool,    // Meade/Generic :GW# answered
    gw_framed: bool, // :GW# ends with '#' (4 bytes vs Meade's 3 raw bytes)
    has_ack: bool,   // Meade/Generic 0x06 ACK answered
    has_d: bool,     // Meade/Generic :D# answered
    last_sky_jnow: Option<(f64, f64)>,
    tracking_rate: Option<TrackingRate>,
    manual_axes: [i8; 2],
    last_manual_speed: Option<u8>,
}

impl Lx200Mount {
    /// Connects to an LX200 Wi-Fi mount over TCP and performs dialect auto-detection.
    pub(super) fn connect(
        host: &str,
        port: u16,
        connector: Option<&TcpConnector>,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        let stream = connect_tcp_stream(host, port, connector, &cancel)?;
        Self::from_transport(
            Box::new(TcpTransport::new(stream)),
            MOUNT_IO_TIMEOUT,
            cancel,
        )
    }

    pub(super) fn from_transport(
        mut io: Box<dyn ByteTransport>,
        pre_gr_timeout: Duration,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        let product = probe_gvp(&mut *io, &cancel)?;
        if let Some(ref p) = product
            && p.eq_ignore_ascii_case(crate::telescope_server::LX200_PRODUCT_NAME)
        {
            return Err(Error::other(
                "Refusing to connect to Olive's own LX200 server",
            ));
        }

        let has_gvp = product.is_some();
        let dialect = match product.as_deref() {
            Some(p) if is_zwo_product(p) => Lx200Dialect::Zwo,
            Some(p) if is_onstep_product(p) => Lx200Dialect::OnStep,
            _ => Lx200Dialect::Meade,
        };

        let model_name = product
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "LX200".to_string());

        let mut mount = Self {
            io,
            cancel,
            dialect,
            model_name,
            is_alt_az: false,
            has_park: false,
            has_gw: false,
            gw_framed: false,
            has_ack: false,
            has_d: false,
            last_sky_jnow: None,
            tracking_rate: None,
            manual_axes: [0, 0],
            last_manual_speed: None,
        };

        // When `:GVP#` timed out, fail fast via `:GR#` before optional Meade probes so a silent
        // wrong-baud serial attempt drops out in ~2.1s rather than 6.3s.
        let pre_gr = if has_gvp {
            None
        } else {
            let gr = mount.query_hash_timeout(b":GR#", pre_gr_timeout, true)?;
            parse_ra_deg(&gr)?;
            Some(gr)
        };

        match mount.dialect {
            Lx200Dialect::Zwo => {
                if let Ok(ver) = mount.query_hash_timeout(b":GV#", PROBE_TIMEOUT, true)
                    && let Some(fw) = parse_semver3(&ver)
                {
                    mount.has_park = fw >= ZWO_PARK_MIN_FW;
                }
                let gu = mount.query_hash(b":GU#")?;
                mount.is_alt_az = gu.contains(&b'Z');
            }
            Lx200Dialect::OnStep => {
                let gu = mount.query_hash(b":GU#")?;
                let flags = onstep_gu_flags(&gu);
                mount.is_alt_az = flags.contains(&b'A') || flags.contains(&b'L');
            }
            Lx200Dialect::Meade => {
                // Probe `:D#` before `:GW#` so `:GW#` is always followed by `:GR#`/`:GD#` (`skip_leading_hash = true`).
                if mount
                    .query_hash_timeout(b":D#", PROBE_TIMEOUT, false)
                    .is_ok()
                {
                    mount.has_d = true;
                }
                if let Some((gw, framed)) = mount.probe_gw(PROBE_TIMEOUT)? {
                    mount.has_gw = true;
                    mount.gw_framed = framed;
                    mount.is_alt_az = matches!(gw[0], b'A' | b'L');
                } else if let Some(ack) = mount.probe_ack(PROBE_TIMEOUT)? {
                    if ack == b'D' {
                        return Err(invalid_data("Meade mount is in firmware downloader mode"));
                    }
                    mount.has_ack = true;
                    mount.is_alt_az = matches!(ack, b'A' | b'L');
                }
            }
        }

        // Generic precision check and coordinate link validation across all dialects.
        let gr = match pre_gr {
            Some(gr) => gr,
            None => mount.query_hash(b":GR#")?,
        };
        let mut ra = parse_ra_deg(&gr)?;
        if is_low_precision_ra(&gr) {
            mount.send_no_reply(":U#")?;
            let gr2 = mount.query_hash(b":GR#")?;
            ra = parse_ra_deg(&gr2)?;
        }
        let gd = mount.query_hash(b":GD#")?;
        let dec = parse_dec_deg(&gd)?;
        mount.last_sky_jnow = Some((ra, dec));

        info!(
            "LX200 handshake OK: {} (dialect={:?}, alt_az={}, park={}, gw={}, ack={}, d={})",
            mount.model_name,
            mount.dialect,
            mount.is_alt_az,
            mount.has_park,
            mount.has_gw,
            mount.has_ack,
            mount.has_d
        );
        Ok(mount)
    }

    fn sleep_cancellable(&self, dur: Duration) -> IoResult<()> {
        sleep_cancellable_on(&self.cancel, dur)
    }

    fn send_cmd_bytes(&mut self, bytes: &[u8]) -> IoResult<()> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        self.io.drain_rx()?;
        trace!("LX200 TX: {:?}", String::from_utf8_lossy(bytes));
        self.io.write_all(bytes)
    }

    fn send_no_reply(&mut self, cmd: &str) -> IoResult<()> {
        self.send_cmd_bytes(cmd.as_bytes())?;
        self.sleep_cancellable(NO_REPLY_SETTLE)
    }

    fn query_hash(&mut self, cmd: &[u8]) -> IoResult<Vec<u8>> {
        self.query_hash_timeout(cmd, MOUNT_IO_TIMEOUT, true)
    }

    fn query_hash_timeout(
        &mut self,
        cmd: &[u8],
        timeout: Duration,
        skip_leading_hash: bool,
    ) -> IoResult<Vec<u8>> {
        self.send_cmd_bytes(cmd)?;
        let res =
            read_until_hash_cancellable(&mut *self.io, timeout, skip_leading_hash, &self.cancel)?;
        trace!("LX200 RX: {:?}#", String::from_utf8_lossy(&res));
        Ok(res)
    }

    fn read_status_byte(&mut self, timeout: Duration) -> IoResult<u8> {
        let mut b = [0u8; 1];
        read_exact_cancellable(&mut *self.io, &mut b, timeout, &self.cancel)?;
        // Skip at most one stray delayed '#' from a prior command over a slow serial bridge.
        if b[0] == b'#' {
            read_exact_cancellable(&mut *self.io, &mut b, timeout, &self.cancel)?;
        }
        Ok(b[0])
    }

    fn send_bool_status(&mut self, cmd: &str, timeout: Duration) -> IoResult<BoolReply> {
        self.send_cmd_bytes(cmd.as_bytes())?;
        let first = self.read_status_byte(timeout)?;
        trace!("LX200 RX: {:?}", first as char);
        match first {
            b'1' => Ok(BoolReply::Ok),
            b'0' => Ok(BoolReply::Rejected),
            b'e' => {
                let code_bytes = read_until_hash_cancellable(
                    &mut *self.io,
                    MOUNT_IO_TIMEOUT,
                    false,
                    &self.cancel,
                )?;
                let code = String::from_utf8_lossy(&code_bytes).trim().to_string();
                warn!("LX200 command {} returned error e{}#", cmd, code);
                Ok(BoolReply::ErrorCode(code))
            }
            other => Err(invalid_data(format!(
                "Unexpected 1-byte LX200 reply 0x{:02x} to {}",
                other, cmd
            ))),
        }
    }

    fn send_bool(&mut self, cmd: &str) -> IoResult<bool> {
        Ok(matches!(
            self.send_bool_status(cmd, MOUNT_IO_TIMEOUT)?,
            BoolReply::Ok
        ))
    }

    fn try_site_bool(
        &mut self,
        cmd: &str,
        label: &str,
        pure_generic: bool,
    ) -> IoResult<Option<bool>> {
        let timeout = if pure_generic {
            PROBE_TIMEOUT
        } else {
            MOUNT_IO_TIMEOUT
        };
        let Some(reply) = ok_or_timeout(self.send_bool_status(cmd, timeout))? else {
            if pure_generic {
                debug!(
                    "Generic LX200 mount does not answer {}; skipping remaining site/time sync",
                    cmd
                );
                return Ok(None);
            }
            return Err(Error::new(
                ErrorKind::TimedOut,
                format!("Mount site/time command {} timed out", cmd),
            ));
        };
        let ok = matches!(reply, BoolReply::Ok);
        if !ok {
            warn!("LX200 mount rejected {} ({})", label, cmd);
        }
        Ok(Some(ok))
    }

    fn probe_gw(&mut self, timeout: Duration) -> IoResult<Option<([u8; 3], bool)>> {
        self.send_cmd_bytes(b":GW#")?;
        let mut buf = [0u8; 3];
        if ok_or_timeout(read_exact_cancellable(
            &mut *self.io,
            &mut buf,
            timeout,
            &self.cancel,
        ))?
        .is_none()
            || !is_valid_gw(&buf)
        {
            return Ok(None);
        }
        let mut trail = [0u8; 1];
        let framed = ok_or_timeout(read_exact_cancellable(
            &mut *self.io,
            &mut trail,
            GW_HASH_PEEK_TIMEOUT,
            &self.cancel,
        ))?
        .is_some()
            && trail[0] == b'#';
        Ok(Some((buf, framed)))
    }

    fn read_gw(&mut self) -> IoResult<[u8; 3]> {
        self.send_cmd_bytes(b":GW#")?;
        let mut raw = [0u8; 4];
        let len = 3 + usize::from(self.gw_framed);
        read_exact_cancellable(
            &mut *self.io,
            &mut raw[..len],
            MOUNT_IO_TIMEOUT,
            &self.cancel,
        )?;
        let buf = [raw[0], raw[1], raw[2]];
        if !is_valid_gw(&buf) {
            return Err(invalid_data(format!(
                "Invalid LX200 :GW# reply: {:?}",
                String::from_utf8_lossy(&buf)
            )));
        }
        Ok(buf)
    }

    fn read_ack(&mut self, timeout: Duration) -> IoResult<u8> {
        self.send_cmd_bytes(&[0x06])?;
        let mut b = [0u8; 1];
        read_exact_cancellable(&mut *self.io, &mut b, timeout, &self.cancel)?;
        Ok(b[0])
    }

    fn probe_ack(&mut self, timeout: Duration) -> IoResult<Option<u8>> {
        Ok(ok_or_timeout(self.read_ack(timeout))?
            .filter(|b| matches!(b, b'A' | b'P' | b'G' | b'L' | b'D')))
    }

    fn read_equatorial_jnow(&mut self) -> IoResult<(f64, f64)> {
        let gr = self.query_hash(b":GR#")?;
        let ra = parse_ra_deg(&gr)?;
        let gd = self.query_hash(b":GD#")?;
        let dec = parse_dec_deg(&gd)?;
        Ok((ra, dec))
    }

    fn set_target_ra_dec_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<bool> {
        let ra_cmd = format!(":Sr{}#", fmt_ra_hms(ra_deg)?);
        if !self.send_bool(&ra_cmd)? {
            return Ok(false);
        }
        let dec_cmd = format!(":Sd{}#", fmt_dec_dms(dec_deg)?);
        self.send_bool(&dec_cmd)
    }

    fn stop_manual_axis(&mut self, axis: usize) -> IoResult<()> {
        let cur = self.manual_axes[axis];
        if cur == 0 {
            return Ok(());
        }
        let cmd = match (axis, cur > 0) {
            (0, true) => ":Qe#",
            (0, false) => ":Qw#",
            (_, true) => ":Qn#",
            (_, false) => ":Qs#",
        };
        self.send_no_reply(cmd)?;
        self.manual_axes[axis] = 0;
        Ok(())
    }

    fn stop_manual_axes(&mut self) -> IoResult<()> {
        self.stop_manual_axis(0)?;
        self.stop_manual_axis(1)
    }

    fn send_ms_once(&mut self) -> IoResult<u8> {
        self.send_cmd_bytes(b":MS#")?;
        let b = self.read_status_byte(MOUNT_IO_TIMEOUT)?;
        trace!("LX200 :MS# RX: {:?}", b as char);
        Ok(b)
    }

    fn sync_rejection_from_readback(
        &mut self,
        ra_deg: f64,
        dec_deg: f64,
    ) -> IoResult<Result<(), SyncRejection>> {
        let (rb_ra, rb_dec) = self.read_equatorial_jnow()?;
        self.last_sky_jnow = Some((rb_ra, rb_dec));
        let offset_deg = angular_separation_deg(ra_deg, dec_deg, rb_ra, rb_dec);
        Ok(Err(SyncRejection {
            offset_deg,
            readback_jnow: (rb_ra, rb_dec),
        }))
    }
}

impl MountDriver for Lx200Mount {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_alt_az(&self) -> bool {
        self.is_alt_az
    }

    fn can_goto_zero(&self) -> bool {
        matches!(self.dialect, Lx200Dialect::Zwo | Lx200Dialect::OnStep)
    }

    fn can_set_zero(&self) -> bool {
        self.dialect == Lx200Dialect::OnStep
    }

    fn goto_zero_position(&mut self) -> IoResult<bool> {
        if !self.can_goto_zero() {
            return Ok(false);
        }
        self.stop_manual_axes()?;
        self.send_no_reply(":hC#")?;
        Ok(true)
    }

    fn set_zero_position(&mut self) -> IoResult<bool> {
        if !self.can_set_zero() {
            return Ok(false);
        }
        self.stop_manual_axes()?;
        self.send_no_reply(":hF#")?;
        Ok(true)
    }

    fn poll(&mut self) -> IoResult<MountRawStatus> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let (is_slewing, is_tracking, is_parked, at_zero, ra_jnow_deg, dec_jnow_deg) = match self
            .dialect
        {
            Lx200Dialect::Zwo => {
                let gu = self.query_hash(b":GU#")?;
                let mut is_slewing = !gu.contains(&b'N') || gu.contains(&b'h');
                let mut is_tracking = !gu.contains(&b'n');
                let mut is_parked = false;
                if self.has_park {
                    let gps = self.query_hash(b":Gps#")?;
                    match gps.first().copied() {
                        Some(b'2') => {
                            is_parked = true;
                            is_slewing = false;
                            is_tracking = false;
                        }
                        Some(b'1') => is_slewing = true,
                        _ => {}
                    }
                }
                let at_zero = gu.contains(&b'H') && !is_slewing && !is_parked && !is_tracking;
                let (ra, dec) = self.read_equatorial_jnow()?;
                (is_slewing, is_tracking, is_parked, at_zero, ra, dec)
            }
            Lx200Dialect::OnStep => {
                let gu = self.query_hash(b":GU#")?;
                let flags = onstep_gu_flags(&gu);
                let is_parked = flags.contains(&b'P');
                let is_slewing = !is_parked
                    && (!flags.contains(&b'N')
                        || flags.contains(&b'I')
                        || flags.contains(&b'h')
                        || (flags.contains(&b'g') && !flags.contains(&b'G')));
                let is_tracking = !is_parked && !flags.contains(&b'n');
                let at_zero = flags.contains(&b'H') && !is_slewing && !is_parked && !is_tracking;
                let (ra, dec) = self.read_equatorial_jnow()?;
                (is_slewing, is_tracking, is_parked, at_zero, ra, dec)
            }
            Lx200Dialect::Meade => {
                // Poll `:D#` -> `:GW#`/ACK -> `:GR#` -> `:GD#` so `:GW#` always precedes `:GR#` (`skip_leading_hash = true`).
                let mut is_slewing = if self.has_d {
                    let d = self.query_hash_timeout(b":D#", MOUNT_IO_TIMEOUT, false)?;
                    d.iter().any(|&b| b != b' ')
                } else {
                    false
                };
                let (gw_tracking, is_parked) = if self.has_gw {
                    let gw = self.read_gw()?;
                    let parked = gw[2] == b'P';
                    if parked {
                        is_slewing = false;
                    }
                    (Some(!parked && gw[1] == b'T'), parked)
                } else if self.has_ack {
                    let ack = self.read_ack(MOUNT_IO_TIMEOUT)?;
                    (Some(ack != b'L'), false)
                } else {
                    (None, false)
                };
                let (ra, dec) = self.read_equatorial_jnow()?;
                if !self.has_d && !is_parked {
                    if let Some((prev_ra, prev_dec)) = self.last_sky_jnow {
                        is_slewing = angular_separation_deg(prev_ra, prev_dec, ra, dec)
                            > GENERIC_SLEW_DELTA_DEG;
                    }
                    self.last_sky_jnow = Some((ra, dec));
                }
                let is_tracking = match gw_tracking {
                    Some(t) if self.has_gw => t,
                    Some(t) => t && !is_slewing,
                    None => !is_slewing,
                };
                (is_slewing, is_tracking, is_parked, false, ra, dec)
            }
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
        if self.dialect == Lx200Dialect::Meade {
            // Meade `:MS#` overwrites the active slew rate.
            self.last_manual_speed = None;
        }
        if !self.set_target_ra_dec_jnow(ra_deg, dec_deg)? {
            return Ok(false);
        }
        let mut reply = self.send_ms_once()?;
        if self.dialect == Lx200Dialect::OnStep && reply == b'3' {
            // OnStep standby: enable tracking and retry `:MS#` once.
            if self.send_bool(":Te#")? {
                if self.tracking_rate == Some(TrackingRate::Lunar) {
                    self.send_no_reply(":TL#")?;
                }
                reply = self.send_ms_once()?;
            }
        }
        match reply {
            b'0' => Ok(true),
            b'e' => {
                let code = read_until_hash_cancellable(
                    &mut *self.io,
                    MOUNT_IO_TIMEOUT,
                    false,
                    &self.cancel,
                )?;
                debug!(
                    "LX200 :MS# rejected with e{}#",
                    String::from_utf8_lossy(&code)
                );
                Ok(false)
            }
            other => {
                if self.dialect == Lx200Dialect::Meade {
                    let _ = ok_or_timeout(read_until_hash_cancellable(
                        &mut *self.io,
                        MS_REASON_TIMEOUT,
                        false,
                        &self.cancel,
                    ))?;
                }
                debug!("LX200 :MS# rejected with {:?}", other as char);
                Ok(false)
            }
        }
    }

    fn sync_jnow(&mut self, ra_deg: f64, dec_deg: f64) -> IoResult<Result<(), SyncRejection>> {
        if !self.set_target_ra_dec_jnow(ra_deg, dec_deg)? {
            return self.sync_rejection_from_readback(ra_deg, dec_deg);
        }
        self.send_cmd_bytes(b":CM#")?;
        let mut reply = ok_or_timeout(read_until_hash_cancellable(
            &mut *self.io,
            CM_TIMEOUT,
            true,
            &self.cancel,
        ))?;
        if reply.is_none() && self.dialect == Lx200Dialect::Meade && (self.has_gw || self.has_ack) {
            // Older AutoStar #497 buffers `:CM#`'s reply until another byte arrives;
            // `0x06` flushes `<msg>#` followed by its own 1-byte alignment ACK.
            self.io.write_all(&[0x06])?;
            reply = ok_or_timeout(read_until_hash_cancellable(
                &mut *self.io,
                MS_REASON_TIMEOUT,
                true,
                &self.cancel,
            ))?;
            if reply.is_some() {
                let mut ack = [0u8; 1];
                let _ = ok_or_timeout(read_exact_cancellable(
                    &mut *self.io,
                    &mut ack,
                    ACK_FLUSH_TIMEOUT,
                    &self.cancel,
                ))?;
            }
        }

        let rejected = match reply.as_deref() {
            None | Some(b"") | Some(b"0") => true,
            Some(r) => matches!(r[0], b'e' | b'E'),
        };
        if rejected {
            return self.sync_rejection_from_readback(ra_deg, dec_deg);
        }

        if self.dialect == Lx200Dialect::Meade {
            // Physical readback truth-check catches ignored/refused syncs across Meade & clones.
            let (rb_ra, rb_dec) = self.read_equatorial_jnow()?;
            self.last_sky_jnow = Some((rb_ra, rb_dec));
            let offset_deg = angular_separation_deg(ra_deg, dec_deg, rb_ra, rb_dec);
            if offset_deg >= MEADE_SYNC_READBACK_TOL_DEG {
                return Ok(Err(SyncRejection {
                    offset_deg,
                    readback_jnow: (rb_ra, rb_dec),
                }));
            }
        }
        Ok(Ok(()))
    }

    fn start_tracking(&mut self) -> IoResult<StartTrackingOutcome> {
        match self.dialect {
            Lx200Dialect::Zwo | Lx200Dialect::OnStep => {
                match self.send_bool_status(":Te#", MOUNT_IO_TIMEOUT)? {
                    BoolReply::Ok => {
                        if self.tracking_rate == Some(TrackingRate::Lunar) {
                            self.send_no_reply(":TL#")?;
                        }
                        Ok(StartTrackingOutcome::Started)
                    }
                    BoolReply::ErrorCode(code)
                        if self.dialect == Lx200Dialect::Zwo && code == "8" =>
                    {
                        Ok(StartTrackingOutcome::SafetyHalt(MountNotice::MeridianLimit))
                    }
                    BoolReply::Rejected | BoolReply::ErrorCode(_) => {
                        Ok(StartTrackingOutcome::Refused)
                    }
                }
            }
            Lx200Dialect::Meade => {
                if !self.has_gw && !self.has_ack {
                    // Generic LX200 without alignment telemetry: never send Meade-only `:AP#`/`:AA#`.
                    return Ok(StartTrackingOutcome::Started);
                }
                if self.has_gw {
                    let gw = self.read_gw()?;
                    if gw[2] == b'P' {
                        return Ok(StartTrackingOutcome::Refused);
                    }
                    if gw[1] == b'T' {
                        return Ok(StartTrackingOutcome::Started);
                    }
                } else if self.read_ack(MOUNT_IO_TIMEOUT)? != b'L' {
                    return Ok(StartTrackingOutcome::Started);
                }
                let cmd = if self.is_alt_az { ":AA#" } else { ":AP#" };
                self.send_no_reply(cmd)?;
                if self.tracking_rate == Some(TrackingRate::Lunar) {
                    self.send_no_reply(":TL#")?;
                }
                Ok(StartTrackingOutcome::Started)
            }
        }
    }

    fn stop_tracking(&mut self) -> IoResult<bool> {
        match self.dialect {
            Lx200Dialect::Zwo | Lx200Dialect::OnStep => self.send_bool(":Td#"),
            Lx200Dialect::Meade => Ok(false),
        }
    }

    fn set_tracking_rate(&mut self, rate: TrackingRate) -> IoResult<()> {
        if self.tracking_rate == Some(rate) {
            return Ok(());
        }
        let cmd = match rate {
            TrackingRate::Sidereal => ":TQ#",
            TrackingRate::Lunar => ":TL#",
        };
        self.send_no_reply(cmd)?;
        self.tracking_rate = Some(rate);
        Ok(())
    }

    fn abort(&mut self) -> IoResult<()> {
        let _ = self.io.set_write_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));
        let res = self.io.write_all(ABORT_ALL_CMD);
        let _ = self.io.set_write_timeout(Some(MOUNT_IO_TIMEOUT));
        self.manual_axes = [0, 0];
        if res.is_ok() {
            sleep(NO_REPLY_SETTLE);
        }
        res
    }

    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
        let a1 = axis1_dir.clamp(-1, 1);
        let a2 = axis2_dir.clamp(-1, 1);
        if (a1 == 0 && a2 == 0) || speed == 0 {
            return self.stop_manual_axes();
        }
        let spd = speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED);
        if self.last_manual_speed != Some(spd) {
            self.stop_manual_axes()?;
            match self.dialect {
                Lx200Dialect::Zwo | Lx200Dialect::OnStep => {
                    let rate = [
                        b':',
                        b'R',
                        b'0' + ZWO_ONSTEP_RATES[(spd - 1) as usize],
                        b'#',
                    ];
                    self.send_cmd_bytes(&rate)?;
                    self.sleep_cancellable(NO_REPLY_SETTLE)?;
                }
                Lx200Dialect::Meade => {
                    let rate_cmd = match spd {
                        1..=2 => ":RG#",
                        3..=4 => ":RC#",
                        5..=6 => ":RM#",
                        _ => ":RS#",
                    };
                    self.send_no_reply(rate_cmd)?;
                }
            }
            self.last_manual_speed = Some(spd);
        }

        for (axis, target, pos_cmd, neg_cmd) in
            [(0usize, a1, ":Me#", ":Mw#"), (1usize, a2, ":Mn#", ":Ms#")]
        {
            if self.manual_axes[axis] == target {
                continue;
            }
            self.stop_manual_axis(axis)?;
            if target != 0 {
                let dir_cmd = if target > 0 { pos_cmd } else { neg_cmd };
                self.send_cmd_bytes(dir_cmd.as_bytes())?;
                self.manual_axes[axis] = target;
                self.sleep_cancellable(NO_REPLY_SETTLE)?;
            }
        }
        Ok(())
    }

    fn unpark(&mut self) -> IoResult<bool> {
        match self.dialect {
            Lx200Dialect::Zwo if self.has_park => self.send_bool(":Spu#"),
            Lx200Dialect::OnStep => self.send_bool(":hR#"),
            _ => Ok(false),
        }
    }

    fn sync_site_time(&mut self, lat_deg: f64, lon_deg: f64, utc_ms: i64) -> IoResult<()> {
        let dt = DateTime::from_timestamp_millis(utc_ms)
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Invalid UTC timestamp"))?;
        let pure_generic = self.dialect == Lx200Dialect::Meade && !self.has_gw && !self.has_ack;
        self.last_sky_jnow = None;

        let lat_cmd = format!(":St{}#", fmt_site_lat_dm(lat_deg)?);
        if self
            .try_site_bool(&lat_cmd, "site latitude", pure_generic)?
            .is_none()
        {
            return Ok(());
        }
        let lon_cmd = format!(":Sg{}#", fmt_site_lon_dm(lon_deg)?);
        if self
            .try_site_bool(&lon_cmd, "site longitude", pure_generic)?
            .is_none()
        {
            return Ok(());
        }

        if self.dialect == Lx200Dialect::Meade && (self.has_gw || self.has_ack) {
            if let Ok(gc) = self.query_hash_timeout(b":Gc#", PROBE_TIMEOUT, true)
                && trim_clock_reply(&gc) == b"12"
            {
                self.send_no_reply(":H#")?;
            }
            if let Ok(gh) = self.query_hash_timeout(b":GH#", PROBE_TIMEOUT, true)
                && matches!(gh.as_slice(), b"0" | b"1")
            {
                self.send_no_reply(":SH0#")?;
            }
        }

        if self
            .try_site_bool(":SG+00#", "UTC offset", pure_generic)?
            .is_none()
        {
            return Ok(());
        }

        let time_cmd = format!(":SL{:02}:{:02}:{:02}#", dt.hour(), dt.minute(), dt.second());
        if self
            .try_site_bool(&time_cmd, "UTC time", pure_generic)?
            .is_none()
        {
            return Ok(());
        }

        let date_cmd = format!(
            ":SC{:02}/{:02}/{:02}#",
            dt.month(),
            dt.day(),
            dt.year().rem_euclid(100)
        );
        if self.try_site_bool(&date_cmd, "UTC date", pure_generic)? == Some(true) {
            // Meade and OnStep STRICT_LX200_DATE follow `'1'` with 1–2 `#`-terminated strings;
            // ZWO never emits trailing `#` strings after `:SC`.
            let first_timeout = match self.dialect {
                Lx200Dialect::Zwo => None,
                Lx200Dialect::OnStep => Some(SC_ONSTEP_PEEK_TIMEOUT),
                Lx200Dialect::Meade => Some(PROBE_TIMEOUT),
            };
            if let Some(t1) = first_timeout
                && ok_or_timeout(read_until_hash_cancellable(
                    &mut *self.io,
                    t1,
                    false,
                    &self.cancel,
                ))?
                .is_some()
            {
                let _ = ok_or_timeout(read_until_hash_cancellable(
                    &mut *self.io,
                    SC_SECOND_TIMEOUT,
                    false,
                    &self.cancel,
                ))?;
            }
        }
        Ok(())
    }
}

pub(crate) fn ok_or_timeout<T>(res: IoResult<T>) -> IoResult<Option<T>> {
    match res {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.kind() == ErrorKind::TimedOut => Ok(None),
        Err(e) => Err(e),
    }
}

pub(crate) fn sleep_cancellable_on(cancel: &MountCancel, dur: Duration) -> IoResult<()> {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        sleep(
            deadline
                .saturating_duration_since(Instant::now())
                .min(SLEEP_SLICE),
        );
    }
    Ok(())
}

pub(crate) fn probe_gvp(
    io: &mut dyn ByteTransport,
    cancel: &MountCancel,
) -> IoResult<Option<String>> {
    for attempt in 0..2 {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        io.drain_rx()?;
        io.write_all(b":GVP#")?;
        let mut first = [0u8; 1];
        if ok_or_timeout(read_exact_cancellable(io, &mut first, GVP_TIMEOUT, cancel))?.is_none() {
            return Ok(None);
        }
        // OnStepX may return a bare `'0'` or garbage on the first command after connect; retry once.
        if first[0] == b'0' || first[0] == b'#' || !first[0].is_ascii_graphic() {
            if attempt == 0 {
                sleep_cancellable_on(cancel, NO_REPLY_SETTLE)?;
                continue;
            }
            return Ok(None);
        }
        let Some(rest) =
            ok_or_timeout(read_until_hash_cancellable(io, GVP_TIMEOUT, false, cancel))?
        else {
            return Ok(None);
        };
        let mut raw = Vec::with_capacity(1 + rest.len());
        raw.push(first[0]);
        raw.extend_from_slice(&rest);
        let text = String::from_utf8_lossy(&raw)
            .trim_matches(|c: char| c.is_whitespace() || c == '\0')
            .to_string();
        return Ok((!text.is_empty()).then_some(text));
    }
    Ok(None)
}

fn is_zwo_product(p: &str) -> bool {
    let b = p.as_bytes();
    (b.len() >= 3 && b[..2].eq_ignore_ascii_case(b"AM") && b[2].is_ascii_digit())
        || p.len() >= 3 && p[..3].eq_ignore_ascii_case("ZWO")
}

fn is_onstep_product(p: &str) -> bool {
    let lower = p.to_ascii_lowercase();
    lower.starts_with("on-step") || lower.starts_with("onstep") || lower.starts_with("nyx")
}

fn parse_semver3(raw: &[u8]) -> Option<(u32, u32, u32)> {
    let s = from_utf8(raw).ok()?.trim().trim_start_matches(['v', 'V']);
    let mut parts = s.split('.').map(|p| {
        let end = p.find(|c: char| !c.is_ascii_digit()).unwrap_or(p.len());
        p[..end].parse::<u32>().ok()
    });
    Some((parts.next()??, parts.next()??, parts.next()??))
}

fn onstep_gu_flags(gu: &[u8]) -> &[u8] {
    &gu[..gu.len().saturating_sub(3)]
}

fn is_valid_gw(buf: &[u8; 3]) -> bool {
    matches!(buf[0], b'A' | b'P' | b'G' | b'L')
        && matches!(buf[1], b'T' | b'N' | b'S')
        && matches!(buf[2], b'0'..=b'3' | b'H' | b'P')
}

fn trim_clock_reply(raw: &[u8]) -> &[u8] {
    let start = raw
        .iter()
        .position(|&b| !b.is_ascii_whitespace() && b != b'(')
        .unwrap_or(raw.len());
    let end = raw
        .iter()
        .rposition(|&b| !b.is_ascii_whitespace() && b != b')')
        .map_or(start, |i| i + 1);
    &raw[start..end.max(start)]
}

fn is_low_precision_ra(raw: &[u8]) -> bool {
    let trimmed = raw.trim_ascii();
    let colons = trimmed.iter().filter(|&&b| b == b':').count();
    colons == 1 && trimmed.contains(&b'.')
}

fn split_sexagesimal_fields(raw: &[u8]) -> IoResult<(bool, [&str; 3], usize)> {
    let mut s = raw.trim_ascii();
    if s.is_empty() {
        return Err(invalid_data("Empty LX200 coordinate reply"));
    }
    let negative = match s[0] {
        b'-' => {
            s = &s[1..];
            true
        }
        b'+' => {
            s = &s[1..];
            false
        }
        _ => false,
    };

    let mut fields = [""; 3];
    let mut count = 0usize;
    let mut i = 0;
    let mut start = 0;
    while i < s.len() {
        let sep_len = if s[i..].starts_with(&[0xC2, 0xB0]) {
            2 // UTF-8 '°'
        } else if matches!(s[i], b'*' | b':' | b'\'' | b'"' | 0xDF | 0xB0 | 0xE1) {
            1
        } else {
            0
        };
        if sep_len > 0 {
            let token = from_utf8(s[start..i].trim_ascii())
                .map_err(|_| invalid_data("Non-ASCII digits in LX200 coordinate"))?;
            if count >= fields.len() {
                return Err(invalid_data("Too many LX200 coordinate fields"));
            }
            fields[count] = token;
            count += 1;
            i += sep_len;
            start = i;
        } else {
            i += 1;
        }
    }
    let tail = from_utf8(s[start..].trim_ascii())
        .map_err(|_| invalid_data("Non-ASCII digits in LX200 coordinate"))?;
    if !tail.is_empty() {
        if count >= fields.len() {
            return Err(invalid_data("Too many LX200 coordinate fields"));
        }
        fields[count] = tail;
        count += 1;
    }
    Ok((negative, fields, count))
}

fn parse_sexagesimal(raw: &[u8]) -> IoResult<(bool, f64)> {
    let (neg, fields, count) = split_sexagesimal_fields(raw)?;
    let val = match &fields[..count] {
        [a, b] => {
            let major: u32 = a
                .parse()
                .map_err(|_| invalid_data("Invalid LX200 major field"))?;
            let mins: f64 = b
                .parse()
                .map_err(|_| invalid_data("Invalid LX200 minutes field"))?;
            if !mins.is_finite() || !(0.0..60.0).contains(&mins) {
                return Err(invalid_data("LX200 minutes out of range"));
            }
            major as f64 + mins / 60.0
        }
        [a, b, c] => {
            let major: u32 = a
                .parse()
                .map_err(|_| invalid_data("Invalid LX200 major field"))?;
            let mins: u32 = b
                .parse()
                .map_err(|_| invalid_data("Invalid LX200 minutes field"))?;
            let secs: f64 = c
                .parse()
                .map_err(|_| invalid_data("Invalid LX200 seconds field"))?;
            if mins >= 60 || !secs.is_finite() || !(0.0..60.0).contains(&secs) {
                return Err(invalid_data("LX200 min/sec out of range"));
            }
            major as f64 + mins as f64 / 60.0 + secs / 3_600.0
        }
        _ => return Err(invalid_data("Unexpected LX200 coordinate field count")),
    };
    Ok((neg, val))
}

pub(crate) fn parse_ra_deg(raw: &[u8]) -> IoResult<f64> {
    let (neg, hours) = parse_sexagesimal(raw)?;
    if neg || !(0.0..=24.0).contains(&hours) {
        return Err(invalid_data("LX200 RA out of range"));
    }
    Ok((hours * 15.0).rem_euclid(360.0))
}

pub(crate) fn parse_dec_deg(raw: &[u8]) -> IoResult<f64> {
    let (neg, mag) = parse_sexagesimal(raw)?;
    if mag > 90.0 + 1e-6 {
        return Err(invalid_data("LX200 Dec out of range"));
    }
    let dec = if neg { -mag } else { mag };
    Ok(dec.clamp(-90.0, 90.0))
}

pub(crate) fn fmt_ra_hms(ra_deg: f64) -> IoResult<String> {
    if !ra_deg.is_finite() {
        return Err(Error::new(ErrorKind::InvalidInput, "Non-finite RA"));
    }
    let total_sec = (ra_deg.rem_euclid(360.0) * 240.0).round() as u64 % 86_400;
    Ok(format!(
        "{:02}:{:02}:{:02}",
        total_sec / 3_600,
        (total_sec % 3_600) / 60,
        total_sec % 60
    ))
}

pub(crate) fn fmt_dec_dms(dec_deg: f64) -> IoResult<String> {
    if !dec_deg.is_finite() {
        return Err(Error::new(ErrorKind::InvalidInput, "Non-finite Dec"));
    }
    let clamped = dec_deg.clamp(-90.0, 90.0);
    let total_sec = ((clamped.abs() * 3_600.0).round() as u64).min(90 * 3_600);
    let sign = if total_sec > 0 && clamped < 0.0 {
        '-'
    } else {
        '+'
    };
    Ok(format!(
        "{}{:02}*{:02}:{:02}",
        sign,
        total_sec / 3_600,
        (total_sec % 3_600) / 60,
        total_sec % 60
    ))
}

pub(crate) fn fmt_site_lat_dm(lat_deg: f64) -> IoResult<String> {
    if !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
        return Err(Error::new(ErrorKind::InvalidInput, "Invalid latitude"));
    }
    let total_min = ((lat_deg.abs() * 60.0).round() as u64).min(90 * 60);
    let sign = if total_min > 0 && lat_deg < 0.0 {
        '-'
    } else {
        '+'
    };
    Ok(format!(
        "{}{:02}*{:02}",
        sign,
        total_min / 60,
        total_min % 60
    ))
}

pub(crate) fn fmt_site_lon_dm(lon_deg: f64) -> IoResult<String> {
    if !lon_deg.is_finite() {
        return Err(Error::new(ErrorKind::InvalidInput, "Invalid longitude"));
    }
    // Generic LX200 site longitude is unsigned West-positive `000*00..359*59`.
    let west_deg = (-lon_deg).rem_euclid(360.0);
    let total_min = (west_deg * 60.0).round() as u64 % (360 * 60);
    Ok(format!("{:03}*{:02}", total_min / 60, total_min % 60))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    type Responder = Arc<dyn Fn(&[u8], &mut TcpStream) + Send + Sync>;

    fn spawn_mock_lx200(responder: Responder) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let log_srv = log.clone();

        thread::spawn(move || {
            let Ok((mut sock, _)) = listener.accept() else {
                return;
            };
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            let mut cmd = Vec::new();
            let mut b = [0u8; 1];
            loop {
                match sock.read(&mut b) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if cmd.is_empty() && b[0] == 0x06 {
                            log_srv.lock().unwrap().push("<ACK>".to_string());
                            responder(&[0x06], &mut sock);
                            continue;
                        }
                        cmd.push(b[0]);
                        if b[0] == b'#' {
                            log_srv
                                .lock()
                                .unwrap()
                                .push(String::from_utf8_lossy(&cmd).to_string());
                            responder(&cmd, &mut sock);
                            cmd.clear();
                        }
                    }
                }
            }
        });
        (port, log)
    }

    #[test]
    fn codec_handles_negative_zero_carries_and_degree_bytes() {
        assert_eq!(fmt_ra_hms(359.9999).unwrap(), "00:00:00");
        assert_eq!(fmt_dec_dms(-0.5).unwrap(), "-00*30:00");
        assert_eq!(fmt_site_lat_dm(-0.5).unwrap(), "-00*30");
        assert_eq!(fmt_site_lon_dm(-122.5).unwrap(), "122*30");
        assert_eq!(fmt_site_lon_dm(10.5).unwrap(), "349*30");
        assert_eq!(fmt_site_lon_dm(0.001).unwrap(), "000*00");

        assert!(
            (parse_ra_deg(b"+12:34:56.789").unwrap()
                - (12.0 + 34.0 / 60.0 + 56.789 / 3600.0) * 15.0)
                .abs()
                < 1e-4
        );
        assert!((parse_ra_deg(b"06:30.5").unwrap() - (6.5 + 0.5 / 60.0) * 15.0).abs() < 1e-4);
        assert!((parse_dec_deg(b"-12\xdf30'45").unwrap() - (-12.5125)).abs() < 1e-4);
        assert!((parse_dec_deg("-00\u{00B0}30:00".as_bytes()).unwrap() - (-0.5)).abs() < 1e-4);
    }

    #[test]
    fn zwo_am5_park_gating_ecodes_rates_and_generic_site_sync() {
        let parked = Arc::new(Mutex::new(true));
        let parked_srv = parked.clone();
        let te_meridian = Arc::new(Mutex::new(false));
        let te_srv = te_meridian.clone();

        let (port, log) = spawn_mock_lx200(Arc::new(move |cmd, s| match cmd {
            b":GVP#" => s.write_all(b"AM5#").unwrap(),
            b":GV#" => s.write_all(b"1.2.0#").unwrap(),
            b":GU#" => {
                // Parked AM5 omits 'N'; when unparked, report 'H' + tracking ('N', no 'n').
                if *parked_srv.lock().unwrap() {
                    s.write_all(b"nZ#").unwrap();
                } else {
                    s.write_all(b"NHZ#").unwrap();
                }
            }
            b":Gps#" => {
                let r = if *parked_srv.lock().unwrap() {
                    b"2#"
                } else {
                    b"0#"
                };
                s.write_all(r).unwrap();
            }
            b":Spu#" => {
                *parked_srv.lock().unwrap() = false;
                s.write_all(b"1").unwrap();
            }
            b":GR#" => s.write_all(b"02:00:00#").unwrap(),
            b":GD#" => s.write_all(b"+30*00:00#").unwrap(),
            b":MS#" => s.write_all(b"e3#").unwrap(),
            b":CM#" => s.write_all(b"e4#").unwrap(),
            b":Te#" => {
                let r: &[u8] = if *te_srv.lock().unwrap() {
                    b"e8#"
                } else {
                    b"1"
                };
                s.write_all(r).unwrap();
            }
            b":Td#" => s.write_all(b"1").unwrap(),
            c if c.starts_with(b":Sr")
                || c.starts_with(b":Sd")
                || c.starts_with(b":St")
                || c.starts_with(b":Sg")
                || c.starts_with(b":SG")
                || c.starts_with(b":SL")
                || c.starts_with(b":SC") =>
            {
                s.write_all(b"1").unwrap();
            }
            _ => {}
        }));

        let mut m = Lx200Mount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.dialect, Lx200Dialect::Zwo);
        assert!(m.is_alt_az());
        assert!(m.has_park);

        let st_parked = m.poll().unwrap();
        assert!(st_parked.is_parked);
        assert!(!st_parked.is_slewing);
        assert!(!st_parked.is_tracking);

        assert!(m.unpark().unwrap());
        let st_track = m.poll().unwrap();
        assert!(!st_track.is_parked);
        assert!(st_track.is_tracking);
        assert!(
            !st_track.at_zero,
            "'H' while tracking must not mask Tracking"
        );

        assert!(!m.goto_jnow(30.0, 30.0, false).unwrap());
        assert!(m.sync_jnow(30.0, 30.0).unwrap().is_err());

        *te_meridian.lock().unwrap() = true;
        assert_eq!(
            m.start_tracking().unwrap(),
            StartTrackingOutcome::SafetyHalt(MountNotice::MeridianLimit)
        );

        m.sync_site_time(37.75, -122.5, 1_700_000_000_000).unwrap();
        m.manual_slew(1, 0, 1).unwrap();
        m.manual_slew(1, 0, 5).unwrap();
        m.abort().unwrap();

        let cmds = log.lock().unwrap();
        assert!(cmds.iter().any(|c| c == ":St+37*45#"));
        assert!(cmds.iter().any(|c| c == ":Sg122*30#"));
        assert!(cmds.iter().any(|c| c == ":SG+00#"));
        assert!(cmds.iter().any(|c| c == ":R2#"));
        assert!(cmds.iter().any(|c| c == ":R6#"));
    }

    #[test]
    fn onstep_gvp_retry_gu_flags_standby_goto_and_strict_sc() {
        let gvp_tries = Arc::new(Mutex::new(0u8));
        let gvp_srv = gvp_tries.clone();
        let tracking = Arc::new(Mutex::new(false));
        let track_srv = tracking.clone();
        let gu_reply = Arc::new(Mutex::new(b"nNgpG00A#".to_vec()));
        let gu_srv = gu_reply.clone();

        let (port, _log) = spawn_mock_lx200(Arc::new(move |cmd, s| match cmd {
            b":GVP#" => {
                let mut n = gvp_srv.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    s.write_all(b"0").unwrap(); // bare '0' boot garbage
                } else {
                    s.write_all(b"On-Step#").unwrap();
                }
            }
            b":GU#" => s.write_all(&gu_srv.lock().unwrap()).unwrap(),
            b":GR#" => s.write_all(b"10:00:00.1234#").unwrap(),
            b":GD#" => s.write_all(b"+45*00:00.5#").unwrap(),
            b":MS#" => {
                let r = if *track_srv.lock().unwrap() {
                    b"0"
                } else {
                    b"3"
                };
                s.write_all(r).unwrap();
            }
            b":Te#" => {
                *track_srv.lock().unwrap() = true;
                s.write_all(b"1").unwrap();
            }
            b":CM#" => s.write_all(b"E5#").unwrap(),
            c if c.starts_with(b":SC") => {
                s.write_all(b"1Updating planetary data#                                #")
                    .unwrap();
            }
            c if c.starts_with(b":Sr")
                || c.starts_with(b":Sd")
                || c.starts_with(b":St")
                || c.starts_with(b":Sg")
                || c.starts_with(b":SG")
                || c.starts_with(b":SL") =>
            {
                s.write_all(b"1").unwrap();
            }
            _ => {}
        }));

        let mut m = Lx200Mount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.dialect, Lx200Dialect::OnStep);
        // Trailing 'A' is errorCode 17, NOT Alt-Az!
        assert!(!m.is_alt_az());

        // `g` without `G` in flags (Wait: `nNgpG` has `G`, so test `nNgp00A#` -> slewing!)
        *gu_reply.lock().unwrap() = b"nNgp00A#".to_vec();
        let st = m.poll().unwrap();
        assert!(
            st.is_slewing,
            "OnStep manual/handpad 'g' without 'G' must report slewing"
        );

        // Standby '3' triggers `:Te#` + retry -> succeeds!
        assert!(m.goto_jnow(150.0, 45.0, false).unwrap());
        assert!(m.sync_jnow(150.0, 45.0).unwrap().is_err());

        // `STRICT_LX200_DATE` 2-hash `:SC` must not desync the subsequent `poll()`.
        m.sync_site_time(40.0, -105.0, 1_700_000_000_000).unwrap();
        let _ = m.poll().unwrap();
    }

    #[test]
    fn meade_gw_unframed_cm_flush_land_wakeup_and_precision_upgrade() {
        let high_prec = Arc::new(Mutex::new(false));
        let hp_srv = high_prec.clone();
        let gw_state = Arc::new(Mutex::new(*b"AN0"));
        let gw_srv = gw_state.clone();
        let cm_buffered = Arc::new(Mutex::new(false));
        let cm_srv = cm_buffered.clone();

        let (port, log) = spawn_mock_lx200(Arc::new(move |cmd, s| match cmd {
            b":GVP#" => s.write_all(b"Autostar#").unwrap(),
            b":GW#" => s.write_all(&*gw_srv.lock().unwrap()).unwrap(), // 3 raw bytes, NO '#'
            b":D#" => s.write_all(b"                                #").unwrap(),
            b":U#" => *hp_srv.lock().unwrap() = true,
            b":GR#" => {
                if *hp_srv.lock().unwrap() {
                    s.write_all(b"04:00:00#").unwrap();
                } else {
                    s.write_all(b"04:00.0#").unwrap();
                }
            }
            b":GD#" => s.write_all(b"+20\xdf00'00#").unwrap(),
            b":AA#" => *gw_srv.lock().unwrap() = *b"AT1",
            b":Gc#" => s.write_all(b"(12)#").unwrap(),
            b":GH#" => s.write_all(b"1#").unwrap(),
            b":CM#" => *cm_srv.lock().unwrap() = true, // AutoStar #497 holds reply until next byte
            b"\x06" => {
                if *cm_srv.lock().unwrap() {
                    *cm_srv.lock().unwrap() = false;
                    // Real AutoStar #497 emits the buffered `:CM#` reply followed by its 1-byte ACK.
                    s.write_all(b"Coordinates matched.#A").unwrap();
                } else {
                    s.write_all(b"A").unwrap();
                }
            }
            c if c.starts_with(b":SC") => {
                s.write_all(b"1Updating Planetary Data#                              #")
                    .unwrap();
            }
            c if c.starts_with(b":Sr")
                || c.starts_with(b":Sd")
                || c.starts_with(b":St")
                || c.starts_with(b":Sg")
                || c.starts_with(b":SG")
                || c.starts_with(b":SL") =>
            {
                s.write_all(b"1").unwrap();
            }
            _ => {}
        }));

        let mut m = Lx200Mount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.dialect, Lx200Dialect::Meade);
        assert!(m.has_gw && m.has_d && m.is_alt_az());

        let st = m.poll().unwrap();
        assert!(!st.is_slewing && !st.is_tracking);

        // First start_tracking wakes stationary Alt-Az via `:AA#`; second is a quiet no-op.
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        assert!(!m.stop_tracking().unwrap());
        assert!(!m.unpark().unwrap());

        // `:CM#` held by `#497`, flushed by ACK, then rejected because readback is still 60°/20° != 90°/20°.
        assert!(m.sync_jnow(90.0, 20.0).unwrap().is_err());

        m.sync_site_time(34.0, -118.0, 1_700_000_000_000).unwrap();
        let cmds = log.lock().unwrap();
        assert_eq!(cmds.iter().filter(|c| *c == ":AA#").count(), 1);
        assert!(cmds.iter().any(|c| c == ":U#"));
        assert!(cmds.iter().any(|c| c == ":H#"));
        assert!(cmds.iter().any(|c| c == ":SH0#"));
    }

    #[test]
    fn generic_lx200_without_gw_ack_or_d_works_and_self_server_rejected() {
        let ra_reply = Arc::new(Mutex::new(b"01:00:00#".to_vec()));
        let ra_srv = ra_reply.clone();
        let (port, log) = spawn_mock_lx200(Arc::new(move |cmd, s| match cmd {
            b":GVP#" => s.write_all(b"GenericMount#").unwrap(),
            b":GR#" => s.write_all(&ra_srv.lock().unwrap()).unwrap(),
            b":GD#" => s.write_all(b"+10*00:00#").unwrap(),
            b":CM#" => s.write_all(b"No object!#").unwrap(),
            c if c.starts_with(b":Sr")
                || c.starts_with(b":Sd")
                || c.starts_with(b":St")
                || c.starts_with(b":Sg") =>
            {
                s.write_all(b"1").unwrap();
            }
            _ => {} // Ignores :GW#, 0x06, :D#, :SG, :SL, :SC
        }));

        let mut m = Lx200Mount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert!(!m.has_gw && !m.has_ack && !m.has_d);
        assert!(!m.poll().unwrap().is_slewing);

        // Sky delta > 0.5' infers slewing.
        *ra_reply.lock().unwrap() = b"01:02:00#".to_vec();
        assert!(m.poll().unwrap().is_slewing);
        assert!(!m.poll().unwrap().is_slewing);

        // start_tracking is a no-op (never sends Meade `:AP#`/`:AA#`).
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        // Ignored `:CM#` caught by physical `< 0.25°` readback; site-less generic sync stays non-fatal.
        assert!(m.sync_jnow(45.0, 10.0).unwrap().is_err());
        m.sync_site_time(34.0, -118.0, 1_700_000_000_000).unwrap();
        assert!(!m.poll().unwrap().is_slewing);
        assert!(
            !log.lock()
                .unwrap()
                .iter()
                .any(|c| c == ":AP#" || c == ":AA#")
        );

        // Self-connect to Olive's own LX200 server is rejected.
        let (self_port, _) = spawn_mock_lx200(Arc::new(|cmd, s| {
            if cmd == b":GVP#" {
                s.write_all(b"Olive#").unwrap();
            }
        }));
        assert!(Lx200Mount::connect("127.0.0.1", self_port, None, MountCancel::never()).is_err());
    }

    #[test]
    fn lx200_tracking_rate_sends_tl_and_tq() {
        let (port, log) = spawn_mock_lx200(Arc::new(|cmd, s| match cmd {
            b":GVP#" => s.write_all(b"AM5#").unwrap(),
            b":GV#" => s.write_all(b"1.6.1#").unwrap(),
            b":Gps#" => s.write_all(b"0#").unwrap(),
            b":GU#" => s.write_all(b"N#").unwrap(),
            b":GR#" => s.write_all(b"01:00:00#").unwrap(),
            b":GD#" => s.write_all(b"+10*00:00#").unwrap(),
            b":Te#" => s.write_all(b"1").unwrap(),
            _ => {}
        }));
        let mut m = Lx200Mount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        m.set_tracking_rate(TrackingRate::Sidereal).unwrap();
        m.set_tracking_rate(TrackingRate::Sidereal).unwrap(); // No-op when unchanged
        m.set_tracking_rate(TrackingRate::Lunar).unwrap();
        assert_eq!(m.start_tracking().unwrap(), StartTrackingOutcome::Started);
        m.set_tracking_rate(TrackingRate::Sidereal).unwrap();
        let cmds: Vec<String> = log.lock().unwrap().clone();
        assert_eq!(cmds.iter().filter(|c| *c == ":TL#").count(), 2);
        assert_eq!(cmds.iter().filter(|c| *c == ":TQ#").count(), 2);
    }
}
