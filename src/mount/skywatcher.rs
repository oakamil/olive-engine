// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Sky-Watcher SynScan Wi-Fi Motor Controller driver (`UDP 11880`, default `192.168.4.1`).
//!
//! Speaks the native Sky-Watcher ASCII motor-controller protocol (`:a`, `:b`, `:e`,
//! `:f`, `:F`, `:g`, `:G`, `:H`, `:I`, `:j`, `:J`, `:K`, `:M`) with 24-bit
//! little-endian hex framing, single-wire bus-echo filtering, and UDP timeout retries.

use std::f64::consts::TAU;
use std::io::{Error, ErrorKind, Result as IoResult};
use std::net::ToSocketAddrs;
use std::str::from_utf8;
use std::thread::sleep;
use std::time::{Duration, Instant};

use log::{debug, info, trace};

use super::kinematic::{
    AxisUnwrapper, ENCODER_24BIT_MASK, MIN_RATE_RAD_PER_SEC, RawAxisMount, SIDEREAL_RAD_PER_SEC,
};
use super::{
    ByteTransport, MANUAL_SLEW_MAX_SPEED, MANUAL_SLEW_MIN_SPEED, MAX_RESOLVE_ADDRS,
    MIN_SOCKET_TIMEOUT, MOUNT_IO_ATTEMPT_TIMEOUT, MOUNT_IO_MAX_ATTEMPTS, MOUNT_IO_TIMEOUT,
    MountCancel, UdpConnector, UdpTransport, bind_udp_to_addr, cancelled_err, invalid_data,
};

const STOP_POLL_MAX: usize = 60;
const STOP_POLL_DELAY: Duration = Duration::from_millis(50);
const ENCODER_ORIGIN: i64 = 0x80_0000;
const LOW_SPEED_RATE_LIMIT: f64 = 128.0 * SIDEREAL_RAD_PER_SEC;
/// 9-step logarithmic manual slew speeds (in multiples of sidereal) matching iOptron `:SR1..9#`.
const MANUAL_SPEED_MULTIPLIERS: [f64; 9] = [1.0, 2.0, 8.0, 16.0, 64.0, 128.0, 256.0, 512.0, 800.0];
const HIGH_SPEED_RAMP_MAX: u32 = 3_200;
const LOW_SPEED_RAMP_MAX: u32 = 200;
/// `1/36` revolution (`10°`) threshold above which Sky-Watcher GoTos switch from low-speed (`:G2`) to high-speed (`:G0`).
const LOW_SPEED_GOTO_REV_DIVISOR: u32 = 36;
const MIN_TIMER_TICKS: u64 = 6;
const UDP_RECV_BUF_SIZE: usize = 256;
/// Initial send + 1 packet-loss retry, each waiting a full `MOUNT_IO_TIMEOUT` (3.0 s).
const UDP_MAX_ATTEMPTS: usize = 2;
const MAX_RECV_BYTES: usize = 512;
const MAX_REPLY_FRAME_LEN: usize = 32;
const ALT_AZ_MODEL_CODE_MIN: u8 = 0x80;
const MODEL_80GT: u8 = 0x80;
const MODEL_114GT: u8 = 0x82;
const CPR_80GT: u32 = 0x16_2B97;
const CPR_114GT: u32 = 0x20_5318;

const MODE_GOTO_FAST: char = '0';
const MODE_RATE_SLOW: char = '1';
const MODE_GOTO_SLOW: char = '2';
const MODE_RATE_FAST: char = '3';
const DIR_FORWARD: char = '0';
const DIR_REVERSE: char = '1';

const HEX_U8_LEN: usize = 2;
const STATUS_HEX_LEN: usize = 3;
const VERSION_MIN_HEX_LEN: usize = 4;
const HEX_U24_LEN: usize = 6;

const STATUS_RATE_MODE: u8 = 0x01;
const STATUS_REVERSE: u8 = 0x02;
const STATUS_HIGH_SPEED: u8 = 0x04;
const STATUS_RUNNING: u8 = 0x01;
const STATUS_INITIALIZED: u8 = 0x01;

struct AxisParams {
    counts_per_rev: u32,
    timer_freq: u32,
    high_speed_ratio: u32,
    low_speed_goto_margin: u32,
    unwrapper: AxisUnwrapper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AxisStatus {
    running: bool,
    rate_mode: bool,
    forward: bool,
    high_speed: bool,
    initialized: bool,
}

/// Blocking client for Sky-Watcher SynScan Wi-Fi UDP and EQMOD/USB-serial motor controllers.
pub(super) struct SkyWatcherMount {
    io: Box<dyn ByteTransport>,
    max_attempts: usize,
    cancel: MountCancel,
    model_name: String,
    is_alt_az: bool,
    axes: [AxisParams; 2],
    last_high_speed_ticks: [Option<u32>; 2],
    needs_stop_wait: [bool; 2],
}

impl SkyWatcherMount {
    /// Connects to a Sky-Watcher SynScan Wi-Fi motor controller (`UDP 11880`) and queries axis parameters.
    pub(super) fn connect(
        host: &str,
        port: u16,
        connector: Option<&UdpConnector>,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        if let Some(connect_fn) = connector {
            return Self::from_transport(
                Box::new(UdpTransport::new(connect_fn(host, port)?)),
                UDP_MAX_ATTEMPTS,
                UDP_MAX_ATTEMPTS,
                MOUNT_IO_TIMEOUT,
                cancel,
            );
        }
        let mut last_err = None;
        for remote in (host, port).to_socket_addrs()?.take(MAX_RESOLVE_ADDRS) {
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            let socket = match bind_udp_to_addr(remote) {
                Ok(s) => s,
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };

            match Self::from_transport(
                Box::new(UdpTransport::new(socket)),
                UDP_MAX_ATTEMPTS,
                UDP_MAX_ATTEMPTS,
                MOUNT_IO_TIMEOUT,
                cancel.clone(),
            ) {
                Ok(m) => return Ok(m),
                Err(e) => {
                    if cancel.is_cancelled() {
                        return Err(e);
                    }
                    last_err = Some(e);
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| Error::new(ErrorKind::AddrNotAvailable, "No UDP address resolved")))
    }

    pub(super) fn from_transport(
        mut io: Box<dyn ByteTransport>,
        max_attempts: usize,
        probe_attempts: usize,
        probe_timeout: Duration,
        cancel: MountCancel,
    ) -> IoResult<Self> {
        let _ = io.set_write_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT));

        let ver_hex =
            talk_axis_with_timeout(&mut *io, 1, 'e', "", probe_timeout, probe_attempts, &cancel)?;
        let (model_name, is_alt_az, model_code) = identify_mount(&ver_hex)?;

        let ax1 = init_axis(&mut *io, 1, model_code, max_attempts, &cancel)?;
        let ax2 = init_axis(&mut *io, 2, model_code, max_attempts, &cancel)?;

        info!(
            "Sky-Watcher handshake OK: {} (alt_az={}, cpr=[{}, {}], freq=[{}, {}])",
            model_name,
            is_alt_az,
            ax1.counts_per_rev,
            ax2.counts_per_rev,
            ax1.timer_freq,
            ax2.timer_freq
        );

        Ok(Self {
            io,
            max_attempts,
            cancel,
            model_name,
            is_alt_az,
            axes: [ax1, ax2],
            last_high_speed_ticks: [None, None],
            needs_stop_wait: [false, false],
        })
    }

    fn talk(&mut self, axis: u8, cmd: char, params: &str) -> IoResult<String> {
        talk_axis(
            &mut *self.io,
            axis,
            cmd,
            params,
            self.max_attempts,
            &self.cancel,
        )
    }

    fn query_status(&mut self, axis: u8) -> IoResult<AxisStatus> {
        query_axis_status(&mut *self.io, axis, self.max_attempts, &self.cancel)
    }

    fn read_axis_rad(&mut self, idx: usize) -> IoResult<f64> {
        let axis_num = (idx + 1) as u8;
        let reply = self.talk(axis_num, 'j', "")?;
        let raw = decode_le24(&reply)?;
        let steps = self.axes[idx].unwrapper.update(raw);
        Ok(steps as f64 * TAU / self.axes[idx].counts_per_rev as f64)
    }

    fn wait_axis_stopped(&mut self, axis_num: u8) -> IoResult<()> {
        for _ in 0..STOP_POLL_MAX {
            if self.cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            let st = self.query_status(axis_num)?;
            if !st.running {
                return Ok(());
            }
            sleep(STOP_POLL_DELAY);
        }
        Err(Error::new(
            ErrorKind::TimedOut,
            format!("Sky-Watcher axis {} did not stop after :K", axis_num),
        ))
    }

    fn stop_axis_and_wait(&mut self, axis_num: u8) -> IoResult<()> {
        self.talk(axis_num, 'K', "")?;
        self.wait_axis_stopped(axis_num)
    }

    fn ensure_axis_stopped(&mut self, idx: usize, st: AxisStatus) -> IoResult<()> {
        if st.running {
            let axis_num = (idx + 1) as u8;
            if self.needs_stop_wait[idx] {
                self.wait_axis_stopped(axis_num)?;
            } else {
                self.stop_axis_and_wait(axis_num)?;
            }
        }
        self.last_high_speed_ticks[idx] = None;
        self.needs_stop_wait[idx] = false;
        Ok(())
    }

    fn goto_axis_rad(&mut self, idx: usize, target_rad: f64) -> IoResult<()> {
        if !target_rad.is_finite() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Target axis angle must be finite",
            ));
        }
        let axis_num = (idx + 1) as u8;
        // Stop any active tracking/slew before sampling position so coasting doesn't bias :H
        // and so an offset==0 move still halts a tracking axis.
        let st = self.query_status(axis_num)?;
        self.ensure_axis_stopped(idx, st)?;

        let _ = self.read_axis_rad(idx)?;
        let cpr = self.axes[idx].counts_per_rev;
        let target_steps = (target_rad * cpr as f64 / TAU).round() as i64;
        let offset = target_steps - self.axes[idx].unwrapper.current();
        if offset == 0 {
            return Ok(());
        }

        let abs_u64 = offset.unsigned_abs();
        if abs_u64 > ENCODER_24BIT_MASK as u64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("Sky-Watcher goto offset {} exceeds 24-bit limit", abs_u64),
            ));
        }
        let abs_off = abs_u64 as u32;
        let dir = if offset >= 0 {
            DIR_FORWARD
        } else {
            DIR_REVERSE
        };
        let high_speed = abs_off > self.axes[idx].low_speed_goto_margin;
        let mode = if high_speed {
            MODE_GOTO_FAST
        } else {
            MODE_GOTO_SLOW
        };
        let ramp_cap = if high_speed {
            HIGH_SPEED_RAMP_MAX
        } else {
            LOW_SPEED_RAMP_MAX
        };
        let ramp = abs_off.min(ramp_cap);

        self.talk(axis_num, 'G', &format!("{}{}", mode, dir))?;
        self.talk(axis_num, 'H', &encode_le24(abs_off))?;
        self.talk(axis_num, 'M', &encode_le24(ramp))?;
        self.talk(axis_num, 'J', "")?;
        Ok(())
    }

    fn set_axis_rate_rad_per_sec(
        &mut self,
        idx: usize,
        rate_rad_s: f64,
        wait_on_stop: bool,
    ) -> IoResult<()> {
        let axis_num = (idx + 1) as u8;
        if !rate_rad_s.is_finite() || rate_rad_s.abs() < MIN_RATE_RAD_PER_SEC {
            let st = self.query_status(axis_num)?;
            if wait_on_stop {
                return self.ensure_axis_stopped(idx, st);
            }
            if st.running && !self.needs_stop_wait[idx] {
                self.talk(axis_num, 'K', "")?;
                self.needs_stop_wait[idx] = true;
            } else if !st.running {
                self.needs_stop_wait[idx] = false;
            }
            self.last_high_speed_ticks[idx] = None;
            return Ok(());
        }

        let forward = rate_rad_s > 0.0;
        let abs_rate = rate_rad_s.abs();
        let high_speed = abs_rate >= LOW_SPEED_RATE_LIMIT;
        let ax = &self.axes[idx];
        let adj_rate = if high_speed {
            abs_rate / ax.high_speed_ratio as f64
        } else {
            abs_rate
        };

        let steps_per_sec = adj_rate * (ax.counts_per_rev as f64 / TAU);
        let t1_ticks = ((ax.timer_freq as f64 / steps_per_sec).round() as u64)
            .clamp(MIN_TIMER_TICKS, ENCODER_24BIT_MASK as u64) as u32;

        let st = self.query_status(axis_num)?;
        let mode_matches = !self.needs_stop_wait[idx]
            && st.running
            && st.rate_mode
            && st.forward == forward
            && st.high_speed == high_speed;

        if mode_matches && high_speed && self.last_high_speed_ticks[idx] == Some(t1_ticks) {
            return Ok(());
        }

        // Many Sky-Watcher MC firmwares only allow hot `:I` updates in low-speed (`:G1`) mode;
        // changing speed while in high-speed (`:G3`) mode or decelerating after `:K` must stop first.
        let hot_update = mode_matches && !high_speed;
        if !hot_update {
            self.ensure_axis_stopped(idx, st)?;
            let mode = if high_speed {
                MODE_RATE_FAST
            } else {
                MODE_RATE_SLOW
            };
            let dir = if forward { DIR_FORWARD } else { DIR_REVERSE };
            self.talk(axis_num, 'G', &format!("{}{}", mode, dir))?;
        }

        self.talk(axis_num, 'I', &encode_le24(t1_ticks))?;
        if !hot_update {
            self.talk(axis_num, 'J', "")?;
        }
        self.last_high_speed_ticks[idx] = high_speed.then_some(t1_ticks);
        self.needs_stop_wait[idx] = false;
        Ok(())
    }

    fn halt_and_wait_axes(&mut self) -> IoResult<()> {
        let statuses = [self.query_status(1)?, self.query_status(2)?];
        // Issue `:K` to both axes before waiting so Axis 2 never keeps coasting while Axis 1 stops.
        let mut halt_res = Ok(());
        for (idx, st) in statuses.iter().enumerate() {
            if st.running && st.rate_mode && !self.needs_stop_wait[idx] {
                let res = self.talk((idx + 1) as u8, 'K', "").map(|_| ());
                halt_res = halt_res.and(res);
            }
            if !st.running || st.rate_mode {
                self.last_high_speed_ticks[idx] = None;
            }
        }
        halt_res?;
        for (idx, st) in statuses.iter().enumerate() {
            if st.running {
                self.wait_axis_stopped((idx + 1) as u8)?;
            }
            self.needs_stop_wait[idx] = false;
        }
        Ok(())
    }

    fn send_halt_both_axes(&mut self, rounds: usize, cancellable: bool) -> IoResult<()> {
        self.last_high_speed_ticks = [None, None];
        let no_cancel = MountCancel::never();
        let cancel = if cancellable {
            &self.cancel
        } else {
            &no_cancel
        };
        let mut done = [false; 2];
        let mut last_err = [None, None];
        for _ in 0..rounds.max(1) {
            for idx in 0..2 {
                if done[idx] {
                    continue;
                }
                if cancel.is_cancelled() {
                    return Err(cancelled_err());
                }
                match talk_axis_with_timeout(
                    &mut *self.io,
                    (idx + 1) as u8,
                    'K',
                    "",
                    MOUNT_IO_ATTEMPT_TIMEOUT,
                    1,
                    cancel,
                ) {
                    Ok(_) => {
                        done[idx] = true;
                        last_err[idx] = None;
                        self.needs_stop_wait[idx] = true;
                    }
                    Err(e) => last_err[idx] = Some(e),
                }
            }
            if done[0] && done[1] {
                return Ok(());
            }
        }
        Err(last_err[0]
            .take()
            .or_else(|| last_err[1].take())
            .unwrap_or_else(|| Error::new(ErrorKind::TimedOut, "Sky-Watcher :K halt timed out")))
    }
}

impl RawAxisMount for SkyWatcherMount {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_alt_az(&self) -> bool {
        self.is_alt_az
    }

    fn read_axes_rad(&mut self) -> IoResult<(f64, f64)> {
        Ok((self.read_axis_rad(0)?, self.read_axis_rad(1)?))
    }

    fn is_slewing(&mut self) -> IoResult<bool> {
        let s1 = self.query_status(1)?;
        let s2 = self.query_status(2)?;
        Ok((s1.running && (!s1.rate_mode || s1.high_speed))
            || (s2.running && (!s2.rate_mode || s2.high_speed)))
    }

    fn goto_axes_rad(&mut self, ax1_rad: f64, ax2_rad: f64) -> IoResult<()> {
        if !(ax1_rad.is_finite() && ax2_rad.is_finite()) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Target axis angles must be finite",
            ));
        }
        self.goto_axis_rad(0, ax1_rad)?;
        self.goto_axis_rad(1, ax2_rad)
    }

    fn axis_goto_timing(&self, idx: usize) -> Option<(f64, f64)> {
        let ax = self.axes.get(idx)?;
        let step_rad = TAU / ax.counts_per_rev as f64;
        Some((step_rad, ax.low_speed_goto_margin as f64 * step_rad))
    }

    fn set_rates_rad_per_sec(&mut self, rate1: f64, rate2: f64) -> IoResult<()> {
        self.set_axis_rate_rad_per_sec(0, rate1, false)?;
        self.set_axis_rate_rad_per_sec(1, rate2, false)
    }

    fn invalidate_rate_cache(&mut self) {
        self.last_high_speed_ticks = [None, None];
    }

    fn manual_slew(&mut self, axis1_dir: i8, axis2_dir: i8, speed: u8) -> IoResult<()> {
        let a1 = axis1_dir.clamp(-1, 1);
        let a2 = axis2_dir.clamp(-1, 1);
        if (a1 == 0 && a2 == 0) || speed == 0 {
            self.send_halt_both_axes(MOUNT_IO_MAX_ATTEMPTS / 2, true)?;
            self.wait_axis_stopped(1)?;
            self.wait_axis_stopped(2)?;
            self.needs_stop_wait = [false, false];
            return Ok(());
        }

        let idx = (speed.clamp(MANUAL_SLEW_MIN_SPEED, MANUAL_SLEW_MAX_SPEED) - 1) as usize;
        let mag = MANUAL_SPEED_MULTIPLIERS[idx] * SIDEREAL_RAD_PER_SEC;
        let r1 = (a1 as f64) * mag;
        let r2 = (a2 as f64) * mag;
        self.set_axis_rate_rad_per_sec(0, r1, true)?;
        self.set_axis_rate_rad_per_sec(1, r2, true)
    }

    fn abort(&mut self) -> IoResult<()> {
        // Bound dead-Wi-Fi abort() to 1 attempt (500 ms) per axis (<= 1.0 s total) and bypass cancellation.
        self.send_halt_both_axes(1, false)
    }

    fn stop_axes(&mut self) -> IoResult<()> {
        self.set_rates_rad_per_sec(0.0, 0.0)
    }

    fn wait_until_stopped(&mut self) -> IoResult<()> {
        self.halt_and_wait_axes()
    }
}

fn is_valid_reply_payload(cmd: char, payload: &str) -> bool {
    let len = payload.len();
    let all_hex = payload.bytes().all(|b| b.is_ascii_hexdigit());
    match cmd {
        'F' | 'G' | 'H' | 'I' | 'J' | 'K' | 'M' => len == 0,
        'f' => len == STATUS_HEX_LEN && all_hex,
        'a' | 'b' | 'j' => len == HEX_U24_LEN && all_hex,
        'g' => (len == HEX_U8_LEN || len == HEX_U24_LEN) && all_hex,
        'e' => (len == VERSION_MIN_HEX_LEN || len >= HEX_U24_LEN) && all_hex,
        _ => payload.is_ascii(),
    }
}

fn is_valid_error_payload(payload: &str) -> bool {
    payload.len() <= HEX_U8_LEN && payload.bytes().all(|b| b.is_ascii_hexdigit())
}

fn talk_axis(
    io: &mut dyn ByteTransport,
    axis: u8,
    cmd: char,
    params: &str,
    max_attempts: usize,
    cancel: &MountCancel,
) -> IoResult<String> {
    talk_axis_with_timeout(
        io,
        axis,
        cmd,
        params,
        MOUNT_IO_TIMEOUT,
        max_attempts,
        cancel,
    )
}

fn talk_axis_with_timeout(
    io: &mut dyn ByteTransport,
    axis: u8,
    cmd: char,
    params: &str,
    attempt_timeout: Duration,
    max_attempts: usize,
    cancel: &MountCancel,
) -> IoResult<String> {
    let cmd_str = format!(":{}{}{}", cmd, axis, params);
    let tx = format!("{}\r", cmd_str);
    let mut buf = [0u8; UDP_RECV_BUF_SIZE];
    let mut rx_sample = Vec::new();
    let attempts = max_attempts.max(1);

    for attempt in 0..attempts {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        io.drain_rx()?;
        trace!("Sky-Watcher TX: {:?}", tx);
        io.write_all(tx.as_bytes())?;

        let deadline = Instant::now() + attempt_timeout;
        let mut frame = Vec::with_capacity(MAX_REPLY_FRAME_LEN);
        let mut recv_bytes = 0usize;
        loop {
            if cancel.is_cancelled() {
                return Err(cancelled_err());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let slice = rem.min(MOUNT_IO_ATTEMPT_TIMEOUT).max(MIN_SOCKET_TIMEOUT);
            match io.read_timeout(&mut buf, slice) {
                Ok(0) => {
                    return Err(Error::new(
                        ErrorKind::UnexpectedEof,
                        "Sky-Watcher mount disconnected",
                    ));
                }
                Ok(n) => {
                    if rx_sample.len() < 64 {
                        let take = (64 - rx_sample.len()).min(n);
                        rx_sample.extend_from_slice(&buf[..take]);
                    }
                    trace!("Sky-Watcher RX ({} B): \"{}\"", n, buf[..n].escape_ascii());
                    for &b in &buf[..n] {
                        match b {
                            b'=' | b'!' => {
                                frame.clear();
                                frame.push(b);
                            }
                            b':' => frame.clear(),
                            b'\r' | b'\n' if !frame.is_empty() => {
                                if frame[0] == b'!' {
                                    if let Ok(err_reply) = from_utf8(&frame)
                                        && is_valid_error_payload(&err_reply[1..])
                                    {
                                        if attempt > 0
                                            && cmd == 'J'
                                            && matches!(&err_reply[1..], "2" | "02")
                                        {
                                            return Ok(String::new());
                                        }
                                        debug!(
                                            "Sky-Watcher rejected {:?} with {:?}",
                                            cmd_str, err_reply
                                        );
                                        return Err(invalid_data(format!(
                                            "Sky-Watcher error reply {:?} to {:?}",
                                            err_reply, cmd_str
                                        )));
                                    }
                                } else if let Ok(payload) = from_utf8(&frame[1..])
                                    && is_valid_reply_payload(cmd, payload)
                                {
                                    return Ok(payload.to_string());
                                }
                                debug!(
                                    "Skipping unexpected Sky-Watcher frame \"{}\" for {:?}",
                                    frame.escape_ascii(),
                                    cmd_str
                                );
                                frame.clear();
                            }
                            _ if !frame.is_empty() => {
                                if frame.len() < MAX_REPLY_FRAME_LEN {
                                    frame.push(b);
                                } else {
                                    debug!(
                                        "Dropping oversized Sky-Watcher frame for {:?}",
                                        cmd_str
                                    );
                                    frame.clear();
                                }
                            }
                            _ => {}
                        }
                    }
                    recv_bytes += n;
                    if recv_bytes >= MAX_RECV_BYTES {
                        break;
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                    ) => {}
                Err(e) => return Err(e),
            }
        }
        if attempt + 1 < attempts && !cancel.is_cancelled() {
            debug!(
                "Sky-Watcher {:?} got no valid reply on attempt {}/{}; retrying",
                cmd_str,
                attempt + 1,
                attempts
            );
        }
    }
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    let msg = if rx_sample.is_empty() {
        format!("Sky-Watcher {:?} timed out (0 bytes received)", cmd_str)
    } else {
        format!(
            "Sky-Watcher {:?} timed out (rx=\"{}\")",
            cmd_str,
            rx_sample.escape_ascii()
        )
    };
    Err(Error::new(ErrorKind::TimedOut, msg))
}

fn init_axis(
    io: &mut dyn ByteTransport,
    axis: u8,
    model_code: Option<u8>,
    max_attempts: usize,
    cancel: &MountCancel,
) -> IoResult<AxisParams> {
    let raw_cpr = decode_le24(&talk_axis(io, axis, 'a', "", max_attempts, cancel)?)?;
    // MC001 80GT (0x80) and 114GT (0x82) boards misreport `:a` counts_per_rev in firmware.
    let cpr = match model_code {
        Some(MODEL_80GT) => CPR_80GT,
        Some(MODEL_114GT) => CPR_114GT,
        _ => raw_cpr,
    };
    if cpr == 0 {
        return Err(invalid_data("Sky-Watcher counts_per_rev is zero"));
    }
    let timer_freq = decode_le24(&talk_axis(io, axis, 'b', "", max_attempts, cancel)?)?;
    if timer_freq == 0 {
        return Err(invalid_data("Sky-Watcher timer_freq is zero"));
    }
    let hs_raw = talk_axis(io, axis, 'g', "", max_attempts, cancel)?;
    let high_speed_ratio = decode_u8_hex(&hs_raw)?.max(1) as u32;

    let st = query_axis_status(io, axis, max_attempts, cancel)?;
    if !st.initialized {
        debug!("Sky-Watcher axis {} uninitialized; sending :F", axis);
        talk_axis(io, axis, 'F', "", max_attempts, cancel)?;
    }

    let initial_raw = decode_le24(&talk_axis(io, axis, 'j', "", max_attempts, cancel)?)?;
    Ok(AxisParams {
        counts_per_rev: cpr,
        timer_freq,
        high_speed_ratio,
        low_speed_goto_margin: (cpr / LOW_SPEED_GOTO_REV_DIVISOR).max(HIGH_SPEED_RAMP_MAX),
        unwrapper: AxisUnwrapper::new(initial_raw, ENCODER_ORIGIN),
    })
}

fn query_axis_status(
    io: &mut dyn ByteTransport,
    axis: u8,
    max_attempts: usize,
    cancel: &MountCancel,
) -> IoResult<AxisStatus> {
    let reply = talk_axis(io, axis, 'f', "", max_attempts, cancel)?;
    parse_axis_status(&reply)
}

fn parse_axis_status(reply: &str) -> IoResult<AxisStatus> {
    let &[c0, c1, c2, ..] = reply.as_bytes() else {
        return Err(invalid_data(format!(
            "Short Sky-Watcher :f reply {:?}",
            reply
        )));
    };
    let n0 = hex_nibble(c0)?;
    let n1 = hex_nibble(c1)?;
    let n2 = hex_nibble(c2)?;
    Ok(AxisStatus {
        running: (n1 & STATUS_RUNNING) != 0,
        rate_mode: (n0 & STATUS_RATE_MODE) != 0,
        forward: (n0 & STATUS_REVERSE) == 0,
        high_speed: (n0 & STATUS_HIGH_SPEED) != 0,
        initialized: (n2 & STATUS_INITIALIZED) != 0,
    })
}

fn identify_mount(ver_hex: &str) -> IoResult<(String, bool, Option<u8>)> {
    if !ver_hex.is_ascii() {
        return Err(invalid_data("Non-ASCII Sky-Watcher :e1 reply"));
    }
    let bytes = ver_hex.as_bytes();
    if bytes.len() < VERSION_MIN_HEX_LEN {
        return Err(invalid_data(format!(
            "Short Sky-Watcher :e1 reply {:?}",
            ver_hex
        )));
    }
    if bytes.len() < HEX_U24_LEN {
        return Ok((format!("Sky-Watcher ({})", ver_hex), false, None));
    }
    let model_code = decode_u8_hex(&ver_hex[VERSION_MIN_HEX_LEN..HEX_U24_LEN])?;
    let (label, is_alt_az) = match model_code {
        0x00 => ("Sky-Watcher EQ6", false),
        0x01 => ("Sky-Watcher HEQ5", false),
        0x02 => ("Sky-Watcher EQ5", false),
        0x03 => ("Sky-Watcher EQ3", false),
        0x04 => ("Sky-Watcher EQ8", false),
        0x05 => ("Sky-Watcher AZ-EQ6", true),
        0x06 => ("Sky-Watcher AZ-EQ5", true),
        0x0A => ("Sky-Watcher Star Adventurer", false),
        0x0C => ("Sky-Watcher Star Adventurer GTi", false),
        0x20 => ("Sky-Watcher EQ8-R Pro", false),
        0x22 => ("Sky-Watcher AZ-EQ6 Pro", true),
        0x23 => ("Sky-Watcher EQ6-R Pro", false),
        0x24 => ("Sky-Watcher EQ6 Pro", false),
        0x25 => ("Sky-Watcher CQ350 Pro", false),
        0x31 => ("Sky-Watcher EQ5 Pro", false),
        0x44 => ("Sky-Watcher Wave 100i", false),
        0x45 => ("Sky-Watcher Wave 150i", false),
        MODEL_80GT => ("Sky-Watcher GT", true),
        0x81 => ("Sky-Watcher MF", true),
        MODEL_114GT => ("Sky-Watcher 114GT", true),
        0x83..=0x85 => ("Sky-Watcher AZ GoTo", true),
        0x90 => ("Sky-Watcher Dobsonian", true),
        0xA0 => ("Sky-Watcher AllView / Virtuoso", true),
        0xA2 => ("Sky-Watcher AZ-GTe", true),
        0xA5 => ("Sky-Watcher AZ-GTi", true),
        0xA6 => ("Sky-Watcher AZ-GTiX", true),
        _ => {
            return Ok((
                format!("Sky-Watcher (0x{:02X})", model_code),
                model_code >= ALT_AZ_MODEL_CODE_MIN,
                Some(model_code),
            ));
        }
    };
    Ok((label.to_string(), is_alt_az, Some(model_code)))
}

fn encode_le24(value: u32) -> String {
    let v = value & ENCODER_24BIT_MASK;
    format!(
        "{:02X}{:02X}{:02X}",
        v & 0xFF,
        (v >> 8) & 0xFF,
        (v >> 16) & 0xFF
    )
}

fn decode_le24(hex: &str) -> IoResult<u32> {
    let &[c0, c1, c2, c3, c4, c5] = hex.as_bytes() else {
        return Err(invalid_data(format!("Expected 6 hex chars, got {:?}", hex)));
    };
    let b0 = (hex_nibble(c0)? << 4) | hex_nibble(c1)?;
    let b1 = (hex_nibble(c2)? << 4) | hex_nibble(c3)?;
    let b2 = (hex_nibble(c4)? << 4) | hex_nibble(c5)?;
    Ok((b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16))
}

fn decode_u8_hex(hex: &str) -> IoResult<u8> {
    let &[hi, lo, ..] = hex.as_bytes() else {
        return Err(invalid_data(format!("Expected 2 hex chars, got {:?}", hex)));
    };
    Ok((hex_nibble(hi)? << 4) | hex_nibble(lo)?)
}

fn hex_nibble(c: u8) -> IoResult<u8> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        _ => Err(invalid_data(format!("Invalid hex char 0x{:02X}", c))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::UdpSocket;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::spawn;

    #[test]
    fn test_le24_encoding_status_and_model_codes() {
        assert_eq!(encode_le24(1_000_000), "40420F");
        assert_eq!(decode_le24("40420F").unwrap(), 1_000_000);
        assert_eq!(decode_le24("000080").unwrap(), 0x80_0000);

        let st = parse_axis_status("311").unwrap();
        assert!(st.running && st.rate_mode && !st.forward && !st.high_speed && st.initialized);
        let st2 = parse_axis_status("000").unwrap();
        assert!(!st2.running && !st2.rate_mode && st2.forward && !st2.initialized);

        assert_eq!(
            identify_mount("0305A5").unwrap(),
            ("Sky-Watcher AZ-GTi".to_string(), true, Some(0xA5))
        );
        assert_eq!(
            identify_mount("020C85").unwrap(),
            ("Sky-Watcher AZ GoTo".to_string(), true, Some(0x85))
        );
        assert_eq!(
            identify_mount("03000C").unwrap(),
            (
                "Sky-Watcher Star Adventurer GTi".to_string(),
                false,
                Some(0x0C)
            )
        );
        assert_eq!(
            identify_mount("020705").unwrap(),
            ("Sky-Watcher AZ-EQ6".to_string(), true, Some(0x05))
        );
        assert_eq!(
            identify_mount("020706").unwrap(),
            ("Sky-Watcher AZ-EQ5".to_string(), true, Some(0x06))
        );
        assert_eq!(
            identify_mount("020790").unwrap(),
            ("Sky-Watcher Dobsonian".to_string(), true, Some(0x90))
        );
        assert_eq!(
            identify_mount("02008F").unwrap(),
            ("Sky-Watcher (0x8F)".to_string(), true, Some(0x8F))
        );
        assert_eq!(
            identify_mount("02001F").unwrap(),
            ("Sky-Watcher (0x1F)".to_string(), false, Some(0x1F))
        );
        assert_eq!(
            identify_mount("0106").unwrap(),
            ("Sky-Watcher (0106)".to_string(), false, None)
        );
    }

    #[test]
    fn test_udp_roundtrip_az_gti_handshake_goto_and_tracking() {
        let srv = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = srv.local_addr().unwrap().port();
        srv.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let log_c = log.clone();
        let delay_next_k1 = Arc::new(AtomicBool::new(false));
        let delay_next_k1_c = delay_next_k1.clone();

        spawn(move || {
            let mut pos = [0x80_0000_u32, 0x80_0000_u32];
            let mut initialized = [false, false];
            let mut running = [false, false];
            let mut coast_polls = [0usize, 0usize];
            let mut rate_mode = [false, false];
            let mut forward = [true, true];
            let mut high_speed = [false, false];
            let mut pending_offset = [0_i64, 0_i64];
            let mut buf = [0u8; 64];

            while let Ok((n, peer)) = srv.recv_from(&mut buf) {
                let cmd = from_utf8(&buf[..n]).unwrap().trim_end_matches('\r');
                log_c.lock().unwrap().push(cmd.to_string());
                let b = cmd.as_bytes();
                let axis = (b[2] - b'1') as usize;
                let reply = match b[1] {
                    b'e' => "=0305A5\r".to_string(),
                    b'a' => format!("={}\r", encode_le24(2_073_600)),
                    b'b' => format!("={}\r", encode_le24(16_000_000)),
                    b'g' => "=10\r".to_string(),
                    b'F' => {
                        initialized[axis] = true;
                        "=\r".to_string()
                    }
                    b'f' => {
                        let is_running = if coast_polls[axis] > 0 {
                            coast_polls[axis] -= 1;
                            if coast_polls[axis] == 0 {
                                running[axis] = false;
                            }
                            true
                        } else {
                            running[axis]
                        };
                        let n0 = u8::from(rate_mode[axis])
                            | (u8::from(!forward[axis]) << 1)
                            | (u8::from(high_speed[axis]) << 2);
                        let n1 = u8::from(is_running);
                        let n2 = u8::from(initialized[axis]);
                        format!("={:X}{:X}{:X}\r", n0, n1, n2)
                    }
                    b'j' => format!("={}\r", encode_le24(pos[axis])),
                    b'G' => {
                        let mode = b[3];
                        rate_mode[axis] = mode == b'1' || mode == b'3';
                        high_speed[axis] = mode == b'0' || mode == b'3';
                        forward[axis] = b[4] == b'0';
                        "=\r".to_string()
                    }
                    b'I' => {
                        // Mirror real Sky-Watcher firmware: reject dynamic :I while running in :G3 high-speed!
                        if running[axis] && high_speed[axis] {
                            "!0\r".to_string()
                        } else {
                            "=\r".to_string()
                        }
                    }
                    b'H' => {
                        let mag = decode_le24(&cmd[3..9]).unwrap() as i64;
                        pending_offset[axis] = if forward[axis] { mag } else { -mag };
                        "=\r".to_string()
                    }
                    b'J' => {
                        if !rate_mode[axis] {
                            pos[axis] = ((pos[axis] as i64 + pending_offset[axis])
                                .rem_euclid(1 << 24))
                                as u32;
                            running[axis] = false;
                        } else {
                            running[axis] = true;
                        }
                        "=\r".to_string()
                    }
                    b'K' => {
                        if axis == 0 && delay_next_k1_c.swap(false, Ordering::AcqRel) {
                            sleep(Duration::from_millis(620));
                            coast_polls[0] = 1;
                        } else {
                            running[axis] = false;
                        }
                        "=\r".to_string()
                    }
                    _ => "=\r".to_string(),
                };
                srv.send_to(reply.as_bytes(), peer).unwrap();
            }
        });

        let mut m =
            SkyWatcherMount::connect("127.0.0.1", port, None, MountCancel::never()).unwrap();
        assert_eq!(m.model_name(), "Sky-Watcher AZ-GTi");
        assert!(m.is_alt_az());

        let k_count = || {
            log.lock()
                .unwrap()
                .iter()
                .filter(|c| *c == ":K1" || *c == ":K2")
                .count()
        };

        // Stationary post-connect stop_axes() must not emit any :K commands.
        m.stop_axes().unwrap();
        assert_eq!(k_count(), 0);

        let (a1, a2) = m.read_axes_rad().unwrap();
        assert!(a1.abs() < 1e-6 && a2.abs() < 1e-6);

        assert!(m.goto_axes_rad(f64::NAN, 0.0).is_err());
        assert!(m.goto_axes_rad(0.0, f64::NAN).is_err());
        let (min_step, slow_thresh) = m.axis_goto_timing(0).unwrap();
        assert!(min_step > 0.0 && slow_thresh > min_step);
        assert!(m.axis_goto_timing(2).is_none());

        let target1 = 10.0_f64.to_radians();
        let target2 = 20.0_f64.to_radians();
        m.goto_axes_rad(target1, target2).unwrap();
        assert!(!m.is_slewing().unwrap());
        let (n1, n2) = m.read_axes_rad().unwrap();
        assert!((n1 - target1).abs() < 1e-4);
        assert!((n2 - target2).abs() < 1e-4);

        m.set_rates_rad_per_sec(SIDEREAL_RAD_PER_SEC, -0.5 * SIDEREAL_RAD_PER_SEC)
            .unwrap();
        assert!(!m.is_slewing().unwrap());
        m.set_rates_rad_per_sec(1.1 * SIDEREAL_RAD_PER_SEC, -0.6 * SIDEREAL_RAD_PER_SEC)
            .unwrap();
        // Live stop_axes() while running uses the 3.0 s talk_axis budget (> 500 ms abort slice),
        // and restarting :G1 while axis 1 is still coasting waits for stop (no duplicate :K1,
        // no hot_update skipping :G110 + :J1).
        delay_next_k1.store(true, Ordering::Release);
        m.stop_axes().unwrap();
        assert!(!delay_next_k1.load(Ordering::Acquire));
        assert_eq!(k_count(), 2);
        let j1_before_restart = log.lock().unwrap().iter().filter(|c| *c == ":J1").count();
        m.set_rates_rad_per_sec(SIDEREAL_RAD_PER_SEC, -0.5 * SIDEREAL_RAD_PER_SEC)
            .unwrap();
        assert_eq!(k_count(), 2);
        assert_eq!(
            log.lock().unwrap().iter().filter(|c| *c == ":J1").count(),
            j1_before_restart + 1
        );
        // Zero-offset goto on axis 2 while tracking must still stop axis 2!
        m.goto_axes_rad(target1 + 0.1, target2).unwrap();
        // Manual slew at speed 6 (128x) must enter :G3 high-speed (reported as slewing),
        // speed 6->9 must stop first, and stop must halt cleanly.
        m.manual_slew(1, 0, 6).unwrap();
        assert!(m.is_slewing().unwrap());
        m.manual_slew(1, 0, 6).unwrap();
        m.manual_slew(1, -1, 9).unwrap();
        assert!(m.is_slewing().unwrap());
        m.manual_slew(0, 0, 0).unwrap();
        assert!(!m.is_slewing().unwrap());
        m.abort().unwrap();
        // wait_until_stopped after abort() polls :f until stopped, and stationary fast-path
        // sends no extra :K commands.
        m.wait_until_stopped().unwrap();
        let k_count_after_abort = k_count();
        m.wait_until_stopped().unwrap();
        let k_count_after_stationary = k_count();
        assert_eq!(k_count_after_stationary, k_count_after_abort);

        // Rate-mode axis running without prior abort: wait_until_stopped must issue :K first.
        m.set_rates_rad_per_sec(SIDEREAL_RAD_PER_SEC, 0.0).unwrap();
        m.wait_until_stopped().unwrap();
        assert!(k_count() > k_count_after_stationary);

        // manual_slew(0,0,0) sends :K1/:K2 unconditionally (interleaved on :K1 timeout, no gating :f).
        m.manual_slew(0, 1, 5).unwrap();
        let before_manual_stop = log.lock().unwrap().len();
        delay_next_k1.store(true, Ordering::Release);
        m.manual_slew(0, 0, 0).unwrap();
        {
            let cmds = log.lock().unwrap();
            assert_eq!(
                &cmds[before_manual_stop..before_manual_stop + 3],
                [":K1", ":K2", ":K1"]
            );
        }

        let cmds = log.lock().unwrap();
        assert!(cmds.iter().any(|c| c == ":F1"));
        assert!(cmds.iter().any(|c| c == ":F2"));
        assert!(cmds.iter().any(|c| c.starts_with(":H1")));
        assert!(cmds.iter().any(|c| c.starts_with(":I1")));
        assert!(cmds.iter().any(|c| c == ":G130"));
        assert!(cmds.iter().any(|c| c == ":G231"));
        assert!(cmds.iter().any(|c| c == ":K1"));
        assert!(cmds.iter().any(|c| c == ":K2"));
    }

    #[test]
    fn test_udp_slow_reply_without_resend_dropped_packet_retry_and_stale_filter() {
        let srv = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = srv.local_addr().unwrap().port();
        srv.set_read_timeout(Some(Duration::from_secs(2))).unwrap();

        let cli = UdpSocket::bind("127.0.0.1:0").unwrap();
        cli.connect(("127.0.0.1", port)).unwrap();
        let mut cli = UdpTransport::new(cli);

        let rx_log = Arc::new(Mutex::new(Vec::<String>::new()));
        let rx_log_c = rx_log.clone();
        let count_cmd = |c: &str| rx_log.lock().unwrap().iter().filter(|s| *s == c).count();

        let handle = spawn(move || {
            let mut buf = [0u8; 64];
            let mut j2_seen = 0usize;
            let mut start2_seen = 0usize;
            let mut start1_seen = 0usize;
            while let Ok((n, peer)) = srv.recv_from(&mut buf) {
                let cmd = from_utf8(&buf[..n]).unwrap().trim_end_matches('\r');
                rx_log_c.lock().unwrap().push(cmd.to_string());
                match cmd {
                    // 1) Slow Wi-Fi reply (> 500 ms slice, < 3.0 s attempt budget): must NOT re-send!
                    ":f2" => {
                        sleep(Duration::from_millis(620));
                        srv.send_to(b"=101\r", peer).unwrap();
                    }
                    // 2) Coalesced single-wire DC-motor bus echo + empty ack (`":F1\r=\r"`), and
                    //    power-on `0xFF` + stray `'!'` cancelled by `':'` echo + `\r\n` (`"\xff!:F2\r\n=\r\n"`).
                    ":F1" => {
                        srv.send_to(b":F1\r=\r", peer).unwrap();
                    }
                    ":F2" => {
                        srv.send_to(b"\xff!:F2\r\n=\r\n", peer).unwrap();
                    }
                    // 3) Coalesced stale 3-char `:f` reply + `:j1` echo + mid-frame fragmented 6-char `:j1` reply.
                    ":j1" => {
                        srv.send_to(b"=101\r:j1\r=404", peer).unwrap();
                        srv.send_to(b"20F\r", peer).unwrap();
                    }
                    // 4) Genuinely dropped UDP packet on attempt 1 -> single retry recovers cleanly.
                    ":j2" => {
                        j2_seen += 1;
                        if j2_seen >= 2 {
                            srv.send_to(b":j2\r=000080\r", peer).unwrap();
                        }
                    }
                    // 5) MC001 `:a1` returning `=000000\r` is overridden for 80GT/114GT and rejected for others.
                    ":a1" => {
                        srv.send_to(b":a1\r=000000\r", peer).unwrap();
                    }
                    ":b1" => {
                        srv.send_to(b"=40420F\r", peer).unwrap();
                    }
                    ":g1" => {
                        srv.send_to(b"=10\r", peer).unwrap();
                    }
                    ":f1" => {
                        srv.send_to(b"=001\r", peer).unwrap();
                    }
                    // 6) Retried `:J` treats `!2` (already running) as Ok, but still rejects `!3`.
                    ":J2" => {
                        start2_seen += 1;
                        if start2_seen >= 2 {
                            srv.send_to(b"!2\r", peer).unwrap();
                        }
                    }
                    ":J1" => {
                        start1_seen += 1;
                        if start1_seen >= 2 {
                            srv.send_to(b"!3\r", peer).unwrap();
                        }
                    }
                    // 7) Coalesced echo + bare `"!\r"` and `"!0\r"` rejections fail fast without waiting for timeout.
                    ":G130" => {
                        srv.send_to(b":G130\r!\r", peer).unwrap();
                    }
                    ":I140420F" => {
                        srv.send_to(b":I140420F\r!0\r", peer).unwrap();
                        break;
                    }
                    _ => {}
                }
            }
        });

        fn talk_udp(
            io: &mut dyn ByteTransport,
            axis: u8,
            cmd: char,
            params: &str,
        ) -> IoResult<String> {
            talk_axis(
                io,
                axis,
                cmd,
                params,
                UDP_MAX_ATTEMPTS,
                &MountCancel::never(),
            )
        }

        let st = talk_udp(&mut cli, 2, 'f', "").unwrap();
        assert_eq!(st, "101");
        assert_eq!(
            count_cmd(":f2"),
            1,
            "620ms Wi-Fi delay within 3.0s budget must not trigger a premature duplicate :f2"
        );

        assert_eq!(talk_udp(&mut cli, 1, 'F', "").unwrap(), "");
        assert_eq!(talk_udp(&mut cli, 2, 'F', "").unwrap(), "");

        let pos1 = talk_udp(&mut cli, 1, 'j', "").unwrap();
        assert_eq!(decode_le24(&pos1).unwrap(), 1_000_000);

        let pos2 = talk_axis_with_timeout(
            &mut cli,
            2,
            'j',
            "",
            Duration::from_millis(120),
            UDP_MAX_ATTEMPTS,
            &MountCancel::never(),
        )
        .unwrap();
        assert_eq!(decode_le24(&pos2).unwrap(), 0x80_0000);
        assert_eq!(
            count_cmd(":j2"),
            2,
            "Dropped UDP packet should retry once and recover"
        );

        let init_udp = |io: &mut dyn ByteTransport, code: u8| {
            init_axis(io, 1, Some(code), UDP_MAX_ATTEMPTS, &MountCancel::never())
        };
        assert_eq!(
            init_udp(&mut cli, MODEL_80GT).unwrap().counts_per_rev,
            CPR_80GT
        );
        assert_eq!(
            init_udp(&mut cli, MODEL_114GT).unwrap().counts_per_rev,
            CPR_114GT
        );
        assert_eq!(
            init_udp(&mut cli, 0x85).err().unwrap().kind(),
            ErrorKind::InvalidData
        );

        let j2_ok = talk_axis_with_timeout(
            &mut cli,
            2,
            'J',
            "",
            Duration::from_millis(60),
            UDP_MAX_ATTEMPTS,
            &MountCancel::never(),
        );
        assert_eq!(j2_ok.unwrap(), "");
        let j1_err = talk_axis_with_timeout(
            &mut cli,
            1,
            'J',
            "",
            Duration::from_millis(60),
            UDP_MAX_ATTEMPTS,
            &MountCancel::never(),
        )
        .unwrap_err();
        assert_eq!(j1_err.kind(), ErrorKind::InvalidData);

        let t0 = Instant::now();
        let bare_err = talk_udp(&mut cli, 1, 'G', "30").unwrap_err();
        assert_eq!(bare_err.kind(), ErrorKind::InvalidData);
        assert!(!bare_err.to_string().contains("\\r"));

        let err = talk_udp(&mut cli, 1, 'I', "40420F").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(!err.to_string().contains("\\r"));
        assert!(t0.elapsed() < Duration::from_millis(300));

        handle.join().unwrap();
    }
}
