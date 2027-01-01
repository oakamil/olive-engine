// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Transport-agnostic external LX200 e-finder client (`ByteTransport`).
//!
//! Connects to an external plate-solving e-finder (another Olive, Hopper, Cedar, or PiFinder),
//! polls JNow `:GR#`/`:GD#` at 10 Hz, precesses to J2000, filters unsolved/wiggling fixes, feeds
//! an optional local [`MountHandle`], and forwards standard LX200 target/sync/abort commands.

use std::collections::VecDeque;
use std::io::{Error, ErrorKind, Result as IoResult};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver as StdReceiver, RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use chrono::{Datelike, Timelike, Utc};
use log::{debug, info, warn};
use starfield::time::Timescale;

use crate::engine::{
    EngineStateData, PointingSource, RuntimeServices, ServerFdReceivers, SolvedCrop,
    SyncFailureReason, angle_diff_deg, resolve_site_location, spawn_runtime_services,
};
use crate::mount::{
    ByteTransport, CancelSignal, MOUNT_SHUTDOWN_GRACE, MountCancel, MountHandle, TcpConnector,
    TcpTransport, angular_separation_deg, close_tcp_cleanly, connect_tcp_with_timeout, fmt_dec_dms,
    fmt_ra_hms, fmt_site_lat_dm, fmt_site_lon_dm, j2000_to_jnow, jnow_to_j2000, ok_or_timeout,
    parse_dec_deg, parse_ra_deg, probe_gvp, read_exact_cancellable, read_until_hash_cancellable,
    sleep_cancellable_on,
};
use crate::telescope_server::SharedPosition;

/// 5.0 s active-session I/O and disconnect auto-stop timeout for External E-Finder.
pub const EFINDER_TIMEOUT: Duration = Duration::from_secs(5);
/// 10.0 s initial connection budget (Classic Bluetooth SPP paging + RFCOMM + encryption takes ~4–7 s).
const EFINDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const EFINDER_STATUS_CONNECT_FAILED: &str = "ConnectFailed";
pub const EFINDER_STATUS_CONNECTION_LOST: &str = "ConnectionLost";

const SITE_PUSH_TIMEOUT: Duration = Duration::from_millis(500);
const WIRE_CMD_TIMEOUT: Duration = Duration::from_millis(500);
const SC_PEEK_TIMEOUT: Duration = Duration::from_millis(250);
const CM_PEEK_TIMEOUT: Duration = Duration::from_millis(500);
const MS_REASON_PEEK_TIMEOUT: Duration = Duration::from_millis(250);
const POLL_PERIOD: Duration = Duration::from_millis(100);
const CMD_SLEEP_SLICE: Duration = Duration::from_millis(20);
const BLE_WAIT_SLICE: Duration = Duration::from_millis(100);
const INITIAL_RECONNECT_BACKOFF: Duration = Duration::from_millis(500);
const MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(2);
const LOCAL_LX200_PORT: u16 = 4030;
const EFINDER_FENCE_EXPOSURE_US: i32 = 2_500_000;

/// Transport-agnostic blocking factory that opens a [`ByteTransport`] to an external e-finder.
pub type EfinderConnector =
    Arc<dyn Fn(&MountCancel) -> IoResult<Box<dyn ByteTransport>> + Send + Sync>;

/// Wire commands forwarded from `polling_task` to the blocking e-finder worker thread.
#[derive(Clone, Copy, Debug)]
pub(crate) enum EfinderWireCmd {
    Slew(f64, f64),
    Sync(f64, f64),
    Abort,
}

#[derive(Clone, Debug)]
pub(crate) struct EfinderSnapshot {
    pub last_valid: Option<(f64, f64)>,
    pub is_fresh: bool,
    pub connected: bool,
    pub ever_connected: bool,
    pub timed_out: bool,
    pub deadline: Instant,
    pub label: String,
}

/// Shared pointing and deadline slot updated by the e-finder worker and read by `polling_task`.
pub(crate) struct EfinderShared {
    default_label: String,
    timeout: Duration,
    cancel: Arc<CancelSignal>,
    inner: Mutex<EfinderSnapshot>,
}

impl EfinderShared {
    fn new(default_label: String, connect_timeout: Duration, timeout: Duration) -> Self {
        Self {
            inner: Mutex::new(EfinderSnapshot {
                last_valid: None,
                is_fresh: false,
                connected: false,
                ever_connected: false,
                timed_out: false,
                deadline: Instant::now() + connect_timeout,
                label: default_label.clone(),
            }),
            cancel: Arc::new(CancelSignal::default()),
            timeout,
            default_label,
        }
    }

    pub(crate) fn snapshot(&self) -> EfinderSnapshot {
        self.inner.lock().unwrap().clone()
    }

    pub(crate) fn extend_deadline(&self, delta: Duration) -> EfinderSnapshot {
        let mut inner = self.inner.lock().unwrap();
        if !inner.timed_out {
            inner.deadline += delta;
        }
        inner.clone()
    }

    pub(crate) fn mark_timed_out(&self) -> EfinderSnapshot {
        let mut inner = self.inner.lock().unwrap();
        inner.connected = false;
        inner.is_fresh = false;
        inner.timed_out = true;
        self.cancel.request_shutdown();
        inner.clone()
    }

    fn remaining_time(&self) -> Option<Duration> {
        let inner = self.inner.lock().unwrap();
        (!inner.timed_out)
            .then(|| inner.deadline.checked_duration_since(Instant::now()))
            .flatten()
            .filter(|d| !d.is_zero())
    }

    fn reset_deadline(&self) {
        self.inner.lock().unwrap().deadline = Instant::now() + self.timeout;
    }

    fn mark_healthy(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.connected = true;
        inner.ever_connected = true;
        inner.deadline = Instant::now() + self.timeout;
    }

    fn set_connected(&self, connected: bool) {
        let mut inner = self.inner.lock().unwrap();
        inner.connected = connected;
        if !connected {
            inner.is_fresh = false;
        }
    }

    fn set_label(&self, label: Option<String>) {
        self.inner.lock().unwrap().label = label.unwrap_or_else(|| self.default_label.clone());
    }

    fn set_fix(&self, ra_j2000: f64, dec_j2000: f64) {
        let mut inner = self.inner.lock().unwrap();
        inner.last_valid = Some((ra_j2000, dec_j2000));
        inner.is_fresh = true;
    }

    fn set_unsolved(&self) {
        self.inner.lock().unwrap().is_fresh = false;
    }
}

/// Active external e-finder session with shared runtime services and clean shutdown support.
pub struct ExternalFinderSession {
    pub is_running: Arc<AtomicBool>,
    pub mount_handle: Arc<MountHandle>,
    shared: Arc<EfinderShared>,
    telescope_server_handle: Option<tokio::task::JoinHandle<()>>,
    alpaca_server_handle: Option<tokio::task::JoinHandle<()>>,
    polling_task_handle: Option<tokio::task::JoinHandle<()>>,
    worker: Option<JoinHandle<()>>,
}

impl ExternalFinderSession {
    fn signal_and_abort(&mut self) -> [Option<tokio::task::JoinHandle<()>>; 3] {
        self.is_running.store(false, Ordering::Release);
        self.shared.cancel.request_shutdown();
        let handles = [
            self.telescope_server_handle.take(),
            self.alpaca_server_handle.take(),
            self.polling_task_handle.take(),
        ];
        for h in handles.iter().flatten() {
            h.abort();
        }
        handles
    }

    fn join_mount_and_worker(&mut self) {
        self.mount_handle.shutdown_and_wait(MOUNT_SHUTDOWN_GRACE);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }

    pub fn shutdown(&mut self) {
        let _ = self.signal_and_abort();
        self.join_mount_and_worker();
    }

    pub async fn shutdown_async(&mut self) {
        for h in self.signal_and_abort().into_iter().flatten() {
            let _ = h.await;
        }
        self.join_mount_and_worker();
    }
}

impl Drop for ExternalFinderSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Returns `true` if connecting `(local_addr -> peer_addr)` loops back into Olive's own LX200 server.
pub(crate) fn is_self_connect(local_addr: SocketAddr, peer_addr: SocketAddr) -> bool {
    let local_ip = local_addr.ip().to_canonical();
    let peer_ip = peer_addr.ip().to_canonical();
    (local_ip == peer_ip && local_addr.port() == peer_addr.port())
        || (peer_addr.port() == LOCAL_LX200_PORT && (peer_ip == local_ip || peer_ip.is_loopback()))
}

/// Duplex byte pipe bridging callback-driven platform BLE GATT (Android/iOS) to [`ByteTransport`].
#[derive(Default)]
struct BleChannelState {
    rx: VecDeque<u8>,
    tx: VecDeque<u8>,
    connected: bool,
    closed: bool,
}

#[derive(Default)]
pub struct BleByteChannel {
    state: Mutex<BleChannelState>,
    cv: Condvar,
}

impl BleByteChannel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the platform BLE GATT link ready (NUS characteristics discovered & TX CCCD enabled).
    pub fn mark_connected(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.closed {
            st.connected = true;
            self.cv.notify_all();
        }
    }

    /// Appends notified RX bytes from the remote BLE peripheral.
    pub fn push_rx(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.closed {
            st.rx.extend(data);
            self.cv.notify_all();
        }
    }

    /// Blocks until at least 1 outgoing TX byte is queued (draining up to `max_bytes`), or returns
    /// `None` once the channel is closed. Centralizes `<= 20 B` BLE chunking for both platforms.
    pub fn pop_tx(&self, max_bytes: usize) -> Option<Vec<u8>> {
        let limit = max_bytes.max(1);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.tx.is_empty() && !st.closed {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.tx.is_empty() {
            return None;
        }
        let n = st.tx.len().min(limit);
        Some(st.tx.drain(..n).collect())
    }

    /// Closes the channel, unblocking all waiters (`wait_connected`, `read_timeout`, and `pop_tx`).
    pub fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.tx.clear();
        self.cv.notify_all();
    }

    fn wait_connected(&self, cancel: &MountCancel) -> IoResult<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if st.closed {
                return Err(Error::new(
                    ErrorKind::ConnectionAborted,
                    "BLE e-finder connection closed",
                ));
            }
            if st.connected {
                return Ok(());
            }
            if cancel.is_cancelled() {
                return Err(Error::new(ErrorKind::Interrupted, "cancelled"));
            }
            let (guard, _) = self
                .cv
                .wait_timeout(st, BLE_WAIT_SLICE)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }
}

struct BleChannelTransport(Arc<BleByteChannel>);

impl Drop for BleChannelTransport {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl ByteTransport for BleChannelTransport {
    fn write_all(&mut self, buf: &[u8]) -> IoResult<()> {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            return Err(Error::new(
                ErrorKind::ConnectionAborted,
                "BLE e-finder disconnected",
            ));
        }
        st.tx.extend(buf);
        self.0.cv.notify_all();
        Ok(())
    }

    fn read_timeout(&mut self, buf: &mut [u8], timeout: Duration) -> IoResult<usize> {
        let deadline = Instant::now() + timeout;
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.rx.is_empty() {
            if st.closed {
                return Err(Error::new(
                    ErrorKind::ConnectionAborted,
                    "BLE e-finder disconnected",
                ));
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Err(Error::new(ErrorKind::TimedOut, "BLE read timed out"));
            };
            let (guard, _) = self
                .0
                .cv
                .wait_timeout(st, rem)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
        let n = buf.len().min(st.rx.len());
        for slot in &mut buf[..n] {
            *slot = st.rx.pop_front().unwrap();
        }
        Ok(n)
    }

    fn drain_rx(&mut self) -> IoResult<()> {
        self.0
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rx
            .clear();
        Ok(())
    }

    fn supports_pipelined_poll(&self) -> bool {
        true
    }
}

/// Creates a single-shot [`EfinderConnector`] backed by a platform-driven [`BleByteChannel`].
pub fn ble_efinder_connector(channel: Arc<BleByteChannel>) -> EfinderConnector {
    Arc::new(move |cancel: &MountCancel| {
        channel.wait_connected(cancel)?;
        Ok(Box::new(BleChannelTransport(channel.clone())))
    })
}

/// Creates a TCP [`EfinderConnector`] with a 5 s connect/write socket timeout and self-connect guard.
pub fn tcp_efinder_connector(
    host: String,
    port: u16,
    tcp_connector: Option<TcpConnector>,
) -> EfinderConnector {
    Arc::new(move |cancel: &MountCancel| {
        let mut stream = if let Some(ref connect_fn) = tcp_connector {
            connect_fn(&host, port, cancel)?
        } else {
            connect_tcp_with_timeout(&host, port, EFINDER_TIMEOUT, cancel)?
        };
        let _ = stream.set_nodelay(true);
        stream.set_write_timeout(Some(EFINDER_TIMEOUT))?;
        if let (Ok(local), Ok(peer)) = (stream.local_addr(), stream.peer_addr())
            && is_self_connect(local, peer)
        {
            close_tcp_cleanly(&mut stream);
            return Err(Error::new(
                ErrorKind::AddrInUse,
                "Refusing to connect to local Olive LX200 server",
            ));
        }
        Ok(Box::new(TcpTransport::new(stream)))
    })
}

/// Strictly parses an HMS `:GR#` reply, rejecting non-HMS unsolved sentinels like `+00*00'01#`.
pub(crate) fn parse_strict_gr_deg(raw: &[u8]) -> Option<f64> {
    let s = raw.trim_ascii();
    let s = s.strip_prefix(b"+").unwrap_or(s);
    if s.is_empty()
        || !s
            .iter()
            .all(|b| b.is_ascii_digit() || matches!(b, b':' | b'.'))
    {
        return None;
    }
    parse_ra_deg(raw).ok()
}

/// Pure per-connection filter rejecting startup `(0, 0)` and alternating `±0.1°` Dec wiggles.
#[derive(Default)]
pub(crate) struct EfinderCoordFilter {
    seen_nonzero: bool,
    prev_jnow: Option<(f64, f64)>,
    prev_step_ddec: Option<f64>,
    is_wiggling: bool,
}

impl EfinderCoordFilter {
    pub(crate) fn filter(
        &mut self,
        jnow_ra: f64,
        jnow_dec: f64,
        j2000_ra: f64,
        j2000_dec: f64,
    ) -> Option<(f64, f64)> {
        if !self.seen_nonzero {
            if angular_separation_deg(jnow_ra, jnow_dec, 0.0, 0.0) < 0.02
                || angular_separation_deg(j2000_ra, j2000_dec, 0.0, 0.0) < 0.02
            {
                return None;
            }
            self.seen_nonzero = true;
        }
        if let Some((p_ra, p_dec)) = self.prev_jnow {
            let dra = angle_diff_deg(jnow_ra, p_ra);
            let ddec = jnow_dec - p_dec;
            if dra != 0.0 || ddec != 0.0 {
                self.is_wiggling = dra.abs() < 0.02
                    && (0.07..=0.13).contains(&ddec.abs())
                    && self.prev_step_ddec.is_some_and(|prev| prev * ddec < 0.0);
                self.prev_step_ddec = Some(ddec);
                self.prev_jnow = Some((jnow_ra, jnow_dec));
            }
        } else {
            self.prev_jnow = Some((jnow_ra, jnow_dec));
        }
        (!self.is_wiggling).then_some((j2000_ra, j2000_dec))
    }
}

/// Returns `true` when the local mount estimate moved `> 0.25°` while the e-finder stayed frozen (`<= 0.01°`).
pub(crate) fn is_frozen_after_slew(
    last_accepted_mount_coord: Option<(f64, f64)>,
    mount_estimate: Option<(f64, f64)>,
    last_accepted_efinder_coord: Option<(f64, f64)>,
    current_efinder_coord: (f64, f64),
) -> bool {
    let (Some((lm_ra, lm_dec)), Some((m_ra, m_dec)), Some((le_ra, le_dec))) = (
        last_accepted_mount_coord,
        mount_estimate,
        last_accepted_efinder_coord,
    ) else {
        return false;
    };
    angular_separation_deg(lm_ra, lm_dec, m_ra, m_dec) > 0.25
        && angular_separation_deg(
            le_ra,
            le_dec,
            current_efinder_coord.0,
            current_efinder_coord.1,
        ) <= 0.01
}

/// Starts External LX200 E-Finder mode, returning immediately before initial connect.
pub async fn start_external_finder(
    default_label: String,
    connector: EfinderConnector,
    engine_state: Arc<RwLock<EngineStateData>>,
    rt_handle: Option<tokio::runtime::Handle>,
    fd_receivers: Option<ServerFdReceivers>,
) -> ExternalFinderSession {
    start_external_finder_with_timeouts(
        default_label,
        connector,
        engine_state,
        rt_handle,
        fd_receivers,
        EFINDER_CONNECT_TIMEOUT,
        EFINDER_TIMEOUT,
    )
    .await
}

async fn start_external_finder_with_timeouts(
    default_label: String,
    connector: EfinderConnector,
    engine_state: Arc<RwLock<EngineStateData>>,
    rt_handle: Option<tokio::runtime::Handle>,
    fd_receivers: Option<ServerFdReceivers>,
    connect_timeout: Duration,
    timeout: Duration,
) -> ExternalFinderSession {
    if let Ok(mut st) = engine_state.write() {
        st.external_finder_label = Some(default_label.clone());
        st.solved_crop = Some(SolvedCrop::Failed);
        st.status = "Connecting".to_string();
    }

    let shared = Arc::new(EfinderShared::new(default_label, connect_timeout, timeout));
    let (cmd_tx, cmd_rx) = channel();
    let services = spawn_runtime_services(
        engine_state.clone(),
        rt_handle,
        fd_receivers,
        PointingSource::ExternalFinder {
            shared: shared.clone(),
            cmd_tx,
        },
    )
    .await;

    let RuntimeServices {
        shared_position,
        timescale,
        is_running,
        telescope_server_handle,
        alpaca_server_handle,
        polling_task_handle,
        mount_handle,
        lx200_controller: _,
    } = services;

    let worker_shared = shared.clone();
    let worker_mount = mount_handle.clone();
    let worker = Builder::new()
        .name("olive-efinder".into())
        .spawn(move || {
            run_external_finder_loop(
                connector,
                worker_shared,
                engine_state,
                shared_position,
                timescale,
                worker_mount,
                cmd_rx,
            );
        })
        .expect("Failed to spawn olive-efinder thread");

    ExternalFinderSession {
        is_running,
        mount_handle,
        shared,
        telescope_server_handle: Some(telescope_server_handle),
        alpaca_server_handle: Some(alpaca_server_handle),
        polling_task_handle: Some(polling_task_handle),
        worker: Some(worker),
    }
}

fn send_1byte_reply(
    io: &mut dyn ByteTransport,
    cmd: &str,
    timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<Option<u8>> {
    io.drain_rx()?;
    io.write_all(cmd.as_bytes())?;
    let mut b = [0u8; 1];
    Ok(ok_or_timeout(read_exact_cancellable(io, &mut b, timeout, cancel))?.map(|()| b[0]))
}

fn push_site_and_utc(
    io: &mut dyn ByteTransport,
    lat_lon: (Option<f64>, Option<f64>),
    cancel: &MountCancel,
) -> IoResult<()> {
    if let (Some(lat), Some(lon)) = lat_lon
        && lat.is_finite()
        && lon.is_finite()
        && (-90.0..=90.0).contains(&lat)
        && (-180.0..=180.0).contains(&lon)
    {
        if let Ok(lat_s) = fmt_site_lat_dm(lat)
            && send_1byte_reply(io, &format!(":St{lat_s}#"), SITE_PUSH_TIMEOUT, cancel)?.is_none()
        {
            return Ok(());
        }
        if let Ok(lon_s) = fmt_site_lon_dm(lon)
            && send_1byte_reply(io, &format!(":Sg{lon_s}#"), SITE_PUSH_TIMEOUT, cancel)?.is_none()
        {
            return Ok(());
        }
    }

    let now = Utc::now();
    if send_1byte_reply(io, ":SG+00.0#", SITE_PUSH_TIMEOUT, cancel)?.is_none() {
        return Ok(());
    }
    let time_cmd = format!(
        ":SL{:02}:{:02}:{:02}#",
        now.hour(),
        now.minute(),
        now.second()
    );
    if send_1byte_reply(io, &time_cmd, SITE_PUSH_TIMEOUT, cancel)?.is_none() {
        return Ok(());
    }
    let date_cmd = format!(
        ":SC{:02}/{:02}/{:02}#",
        now.month(),
        now.day(),
        now.year().rem_euclid(100)
    );
    if send_1byte_reply(io, &date_cmd, SITE_PUSH_TIMEOUT, cancel)? == Some(b'1')
        && ok_or_timeout(read_until_hash_cancellable(
            io,
            SC_PEEK_TIMEOUT,
            false,
            cancel,
        ))?
        .is_some()
    {
        let _ = ok_or_timeout(read_until_hash_cancellable(
            io,
            SC_PEEK_TIMEOUT,
            false,
            cancel,
        ))?;
    }
    Ok(())
}

fn send_sr_sd(
    io: &mut dyn ByteTransport,
    ra_j2000: f64,
    dec_j2000: f64,
    ts: &Timescale,
    shared: &EfinderShared,
    cancel: &MountCancel,
) -> IoResult<bool> {
    let (ra_jnow, dec_jnow) = j2000_to_jnow(ra_j2000, dec_j2000, ts);
    let sr = format!(":Sr{}#", fmt_ra_hms(ra_jnow)?);
    let Some(sr_ack) = send_1byte_reply(io, &sr, WIRE_CMD_TIMEOUT, cancel)? else {
        return Ok(false);
    };
    shared.mark_healthy();
    if sr_ack != b'1' {
        return Ok(false);
    }
    let sd = format!(":Sd{}#", fmt_dec_dms(dec_jnow)?);
    let Some(sd_ack) = send_1byte_reply(io, &sd, WIRE_CMD_TIMEOUT, cancel)? else {
        return Ok(false);
    };
    shared.mark_healthy();
    Ok(sd_ack == b'1')
}

fn bump_sync_failure(engine_state: &RwLock<EngineStateData>) {
    if let Ok(mut st) = engine_state.write() {
        st.record_sync_failure(SyncFailureReason::SolveFailed);
    }
}

fn flush_cmds_on_disconnect(
    cmd_rx: &StdReceiver<EfinderWireCmd>,
    engine_state: &RwLock<EngineStateData>,
) {
    while let Ok(cmd) = cmd_rx.try_recv() {
        if matches!(cmd, EfinderWireCmd::Sync(..)) {
            bump_sync_failure(engine_state);
        }
    }
}

fn execute_wire_cmd(
    io: &mut dyn ByteTransport,
    cmd: EfinderWireCmd,
    ts: &Timescale,
    shared: &EfinderShared,
    engine_state: &RwLock<EngineStateData>,
    cancel: &MountCancel,
) -> IoResult<bool> {
    match cmd {
        EfinderWireCmd::Slew(ra, dec) => {
            if send_sr_sd(io, ra, dec, ts, shared, cancel)?
                && let Some(status) = send_1byte_reply(io, ":MS#", WIRE_CMD_TIMEOUT, cancel)?
            {
                shared.mark_healthy();
                if status != b'0' {
                    let _ = ok_or_timeout(read_until_hash_cancellable(
                        io,
                        MS_REASON_PEEK_TIMEOUT,
                        false,
                        cancel,
                    ))?;
                }
            }
            Ok(false)
        }
        EfinderWireCmd::Sync(ra, dec) => {
            let res: IoResult<bool> = (|| {
                if !send_sr_sd(io, ra, dec, ts, shared, cancel)? {
                    return Ok(false);
                }
                io.drain_rx()?;
                io.write_all(b":CM#")?;
                let reply = ok_or_timeout(read_until_hash_cancellable(
                    io,
                    CM_PEEK_TIMEOUT,
                    false,
                    cancel,
                ))?;
                if reply.is_some() {
                    shared.mark_healthy();
                }
                Ok(reply.as_deref().is_some_and(|r| {
                    r != b"0" && !matches!(r, [b'e' | b'E', d, ..] if d.is_ascii_digit())
                }))
            })();
            match res {
                Ok(true) => Ok(true),
                Ok(false) => {
                    bump_sync_failure(engine_state);
                    Ok(false)
                }
                Err(e) => {
                    if !cancel.is_cancelled() {
                        bump_sync_failure(engine_state);
                    }
                    Err(e)
                }
            }
        }
        EfinderWireCmd::Abort => {
            io.drain_rx()?;
            io.write_all(b":Q#")?;
            Ok(false)
        }
    }
}

fn run_external_finder_loop(
    connector: EfinderConnector,
    shared: Arc<EfinderShared>,
    engine_state: Arc<RwLock<EngineStateData>>,
    shared_pos: Arc<SharedPosition>,
    timescale: Arc<Timescale>,
    mount_handle: Arc<MountHandle>,
    cmd_rx: StdReceiver<EfinderWireCmd>,
) {
    let cancel = MountCancel::from_signal(&shared.cancel);
    let timeout = shared.timeout;
    let mut backoff = INITIAL_RECONNECT_BACKOFF;
    let mut initial_connect_done = false;

    while !cancel.is_cancelled() {
        shared.set_connected(false);
        flush_cmds_on_disconnect(&cmd_rx, &engine_state);
        if shared.remaining_time().is_none() {
            shared.mark_timed_out();
            break;
        }

        let mut io = match connector(&cancel) {
            Ok(io) => {
                backoff = INITIAL_RECONNECT_BACKOFF;
                if !initial_connect_done {
                    initial_connect_done = true;
                    shared.reset_deadline();
                }
                io
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    break;
                }
                if matches!(
                    e.kind(),
                    ErrorKind::AddrInUse | ErrorKind::ConnectionAborted
                ) {
                    shared.mark_timed_out();
                    break;
                }
                let Some(rem) = shared.remaining_time() else {
                    shared.mark_timed_out();
                    break;
                };
                let wait = backoff.min(rem);
                debug!("External e-finder connect failed: {e}; retrying in {wait:?}");
                if sleep_cancellable_on(&cancel, wait).is_err() {
                    break;
                }
                backoff = (backoff * 2).min(MAX_RECONNECT_BACKOFF);
                continue;
            }
        };

        let session_res: IoResult<()> = (|| {
            let name = probe_gvp(&mut *io, &cancel)?;
            if let Some(ref label) = name {
                info!("External e-finder connected: {label}");
            }
            shared.set_label(name);
            let lat_lon = engine_state
                .read()
                .map(|st| resolve_site_location(&st, &shared_pos))
                .unwrap_or((None, None));
            push_site_and_utc(&mut *io, lat_lon, &cancel)?;

            let mut filter = EfinderCoordFilter::default();
            let mut last_fed_epoch = 0u64;
            let mut last_fed_at: Option<Instant> = None;
            let mut last_accepted_efinder: Option<(f64, f64)> = None;
            let mut last_accepted_mount: Option<(f64, f64)> = None;
            let mut last_polled: Option<(f64, f64)> = None;
            let mut pending_sync: Option<(Option<(f64, f64)>, Instant)> = None;
            let mut carried_cmd: Option<EfinderWireCmd> = None;

            while !cancel.is_cancelled() {
                let tick_start = Instant::now();

                let mut sync_cmd = None;
                let mut target_cmd = None;
                for cmd in carried_cmd.take().into_iter().chain(cmd_rx.try_iter()) {
                    match cmd {
                        EfinderWireCmd::Sync(..) => {
                            if sync_cmd.replace(cmd).is_some() {
                                bump_sync_failure(&engine_state);
                            }
                        }
                        EfinderWireCmd::Slew(..) | EfinderWireCmd::Abort => {
                            target_cmd = Some(cmd);
                        }
                    }
                }
                for cmd in sync_cmd.into_iter().chain(target_cmd) {
                    if execute_wire_cmd(&mut *io, cmd, &timescale, &shared, &engine_state, &cancel)?
                    {
                        pending_sync =
                            Some((last_polled, Instant::now() + Duration::from_millis(2500)));
                    }
                }

                io.drain_rx()?;
                let pipelined = io.supports_pipelined_poll();
                io.write_all(if pipelined { b":GR#:GD#" } else { b":GR#" })?;
                let gr = read_until_hash_cancellable(&mut *io, timeout, true, &cancel)?;
                if !pipelined {
                    io.write_all(b":GD#")?;
                }
                let gd = read_until_hash_cancellable(&mut *io, timeout, true, &cancel)?;
                shared.mark_healthy();

                if let (Some(ra_jnow), Ok(dec_jnow)) =
                    (parse_strict_gr_deg(&gr), parse_dec_deg(&gd))
                {
                    let (ra_j2000, dec_j2000) = jnow_to_j2000(ra_jnow, dec_jnow, &timescale);
                    if let Some((ra, dec)) = filter.filter(ra_jnow, dec_jnow, ra_j2000, dec_j2000) {
                        shared.set_fix(ra, dec);
                        last_polled = Some((ra, dec));
                        let sync_ready = if let Some((pre_sync, deadline)) = pending_sync {
                            let shifted = pre_sync.is_none_or(|(p_ra, p_dec)| {
                                angular_separation_deg(p_ra, p_dec, ra, dec) > 0.02
                            });
                            if shifted || Instant::now() >= deadline {
                                pending_sync = None;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if sync_ready {
                            mount_handle.notify_target_pixel_changed();
                        }
                        if mount_handle.is_enabled() && pending_sync.is_none() {
                            let (should_drop, slew_epoch) = mount_handle
                                .frame_fence(SystemTime::now(), EFINDER_FENCE_EXPOSURE_US);
                            if !should_drop {
                                let mount_est = mount_handle.active_estimate_j2000();
                                let frozen = is_frozen_after_slew(
                                    last_accepted_mount,
                                    mount_est,
                                    last_accepted_efinder,
                                    (ra, dec),
                                );
                                let due = sync_ready
                                    || slew_epoch != last_fed_epoch
                                    || last_fed_at
                                        .is_none_or(|t| t.elapsed() >= Duration::from_secs(1));
                                if !frozen && due {
                                    mount_handle.on_solved_with_center(
                                        (ra, dec),
                                        (ra, dec),
                                        slew_epoch,
                                    );
                                    last_fed_epoch = slew_epoch;
                                    last_fed_at = Some(Instant::now());
                                    last_accepted_efinder = Some((ra, dec));
                                    last_accepted_mount = mount_est.or(Some((ra, dec)));
                                }
                            }
                        }
                    } else {
                        shared.set_unsolved();
                    }
                } else {
                    shared.set_unsolved();
                }

                while !cancel.is_cancelled() {
                    let rem = POLL_PERIOD.saturating_sub(tick_start.elapsed());
                    if rem.is_zero() {
                        break;
                    }
                    match cmd_rx.recv_timeout(rem.min(CMD_SLEEP_SLICE)) {
                        Ok(cmd) => {
                            carried_cmd = Some(cmd);
                            break;
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                }
            }
            Ok(())
        })();

        drop(io);
        shared.set_connected(false);
        flush_cmds_on_disconnect(&cmd_rx, &engine_state);
        if cancel.is_cancelled() {
            break;
        }
        if matches!(&session_res, Err(e) if e.kind() == ErrorKind::ConnectionAborted) {
            shared.mark_timed_out();
            break;
        }
        let Some(rem) = shared.remaining_time() else {
            shared.mark_timed_out();
            break;
        };
        let wait = backoff.min(rem);
        if let Err(e) = session_res {
            warn!("External e-finder session ended: {e}; reconnecting in {wait:?}");
        }
        if sleep_cancellable_on(&cancel, wait).is_err() {
            break;
        }
        backoff = (backoff * 2).min(MAX_RECONNECT_BACKOFF);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use std::sync::Mutex;

    #[test]
    fn test_filter_self_connect_and_freshness_table() {
        assert!(parse_strict_gr_deg(b"+00*00'01").is_none());
        assert!(parse_strict_gr_deg(b"").is_none());
        assert!((parse_strict_gr_deg(b"12:30:00").unwrap() - 187.5).abs() < 1e-6);
        assert!((parse_strict_gr_deg(b"+06:15.0").unwrap() - 93.75).abs() < 1e-6);

        let mut f = EfinderCoordFilter::default();
        assert!(f.filter(359.99, 0.0, 359.99, 0.0).is_none());
        assert!(f.filter(0.0, 0.0, 0.01, 0.0).is_none());
        assert_eq!(f.filter(100.0, 20.0, 99.7, 20.1), Some((99.7, 20.1)));
        assert_eq!(f.filter(100.0, 20.1, 99.7, 20.2), Some((99.7, 20.2)));
        assert!(f.filter(100.0, 20.0, 99.7, 20.1).is_none());
        assert!(f.filter(100.0, 20.0, 99.7, 20.1).is_none());
        assert!(f.filter(100.0, 20.1, 99.7, 20.2).is_none());
        assert_eq!(f.filter(100.5, 22.0, 100.2, 22.1), Some((100.2, 22.1)));

        let local4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 4, 2)), 51000);
        let peer4_self = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 4, 2)), 4030);
        let peer4_other = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 4, 1)), 4030);
        let peer6_loop = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 4030);
        let peer4_ephemeral = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 45123);
        assert!(is_self_connect(local4, peer4_self));
        assert!(is_self_connect(local4, peer6_loop));
        assert!(is_self_connect(local4, local4));
        assert!(!is_self_connect(local4, peer4_other));
        assert!(!is_self_connect(local4, peer4_ephemeral));

        assert!(is_frozen_after_slew(
            Some((10.0, 20.0)),
            Some((10.5, 20.0)),
            Some((10.0, 20.0)),
            (10.005, 20.0),
        ));
        assert!(!is_frozen_after_slew(
            Some((10.0, 20.0)),
            Some((10.1, 20.0)),
            Some((10.0, 20.0)),
            (10.005, 20.0),
        ));
        assert!(!is_frozen_after_slew(
            Some((10.0, 20.0)),
            Some((10.5, 20.0)),
            Some((10.0, 20.0)),
            (10.4, 20.0),
        ));
    }

    struct MockTransport {
        tx_log: Arc<Mutex<Vec<String>>>,
        rx: VecDeque<u8>,
        handler: Box<dyn FnMut(&str, &mut VecDeque<u8>) + Send>,
    }

    impl ByteTransport for MockTransport {
        fn write_all(&mut self, buf: &[u8]) -> IoResult<()> {
            let cmd = String::from_utf8_lossy(buf).into_owned();
            self.tx_log.lock().unwrap().push(cmd.clone());
            (self.handler)(&cmd, &mut self.rx);
            Ok(())
        }

        fn read_timeout(&mut self, buf: &mut [u8], _timeout: Duration) -> IoResult<usize> {
            if self.rx.is_empty() {
                return Err(Error::new(ErrorKind::TimedOut, "mock timeout"));
            }
            let n = buf.len().min(self.rx.len());
            for slot in &mut buf[..n] {
                *slot = self.rx.pop_front().unwrap();
            }
            Ok(n)
        }

        fn drain_rx(&mut self) -> IoResult<()> {
            self.rx.clear();
            Ok(())
        }
    }

    #[tokio::test]
    async fn test_mock_efinder_handshake_poll_and_commands() {
        let tx_log = Arc::new(Mutex::new(Vec::<String>::new()));
        let tx_clone = tx_log.clone();
        let connected_once = Arc::new(AtomicBool::new(false));
        let connector: EfinderConnector = Arc::new(move |_| {
            if connected_once.swap(true, Ordering::SeqCst) {
                return Err(Error::new(ErrorKind::ConnectionRefused, "single mock"));
            }
            let log = tx_clone.clone();
            Ok(Box::new(MockTransport {
                tx_log: log,
                rx: VecDeque::new(),
                handler: Box::new(|cmd, rx| match cmd {
                    ":GVP#" => rx.extend(b"PiFinder#"),
                    ":GR#" => rx.extend(b"10:00:00#"),
                    ":GD#" => rx.extend(b"+20*30:00#"),
                    ":MS#" => rx.extend(b"0"),
                    ":CM#" => rx.extend(b"Coordinates matched.#"),
                    ":Q#" => {}
                    c if c.starts_with(":St")
                        || c.starts_with(":Sg")
                        || c.starts_with(":SG")
                        || c.starts_with(":SL")
                        || c.starts_with(":SC")
                        || c.starts_with(":Sr")
                        || c.starts_with(":Sd") =>
                    {
                        rx.extend(b"1");
                    }
                    _ => {}
                }),
            }))
        });

        let state = Arc::new(RwLock::new(EngineStateData {
            client_latitude: Some(37.77),
            client_longitude: Some(-122.42),
            ..Default::default()
        }));
        let mut session = start_external_finder(
            "192.168.4.1:4030".into(),
            connector,
            state.clone(),
            Some(tokio::runtime::Handle::current()),
            None,
        )
        .await;

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(st) = state.read()
                && st.ra.is_some()
                && st.external_finder_label.as_deref() == Some("PiFinder")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        {
            let st = state.read().unwrap();
            assert_eq!(st.external_finder_label.as_deref(), Some("PiFinder"));
            assert_eq!(st.solved_crop, Some(SolvedCrop::Full));
            assert!(st.fov.is_none());
            assert!(angular_separation_deg(st.ra.unwrap(), st.dec.unwrap(), 150.0, 20.5) < 0.6);
        }

        {
            let mut st = state.write().unwrap();
            st.requested_target_ra = Some(180.0);
            st.requested_target_dec = Some(30.0);
            st.requested_target_epoch = Some(2000.0);
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        {
            let mut st = state.write().unwrap();
            st.requested_sync = true;
            st.requested_sync_coords = Some((180.0, 30.0));
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        {
            state.write().unwrap().requested_target_clear = true;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;

        session.shutdown();

        let cmds = tx_log.lock().unwrap().clone();
        assert!(!cmds.iter().any(|c| c == ":U#" || c.contains('\x06')));
        assert!(cmds.iter().any(|c| c == ":GVP#"));
        assert!(cmds.iter().any(|c| c.starts_with(":St+37*")));
        assert!(cmds.iter().any(|c| c.starts_with(":Sg122*")));
        assert!(cmds.iter().any(|c| c == ":SG+00.0#"));
        assert!(cmds.iter().any(|c| c.starts_with(":SL")));
        assert!(cmds.iter().any(|c| c.starts_with(":SC")));
        assert!(cmds.iter().any(|c| c == ":MS#"));
        assert!(cmds.iter().any(|c| c == ":CM#"));
        assert!(cmds.iter().any(|c| c == ":Q#"));
    }

    #[tokio::test]
    async fn test_olive_to_olive_roundtrip() {
        let server_pos = Arc::new(SharedPosition::default());
        *server_pos.telescope_position.write().unwrap() = (83.633, 22.0145);
        let server_running = Arc::new(AtomicBool::new(true));
        let ts = Arc::new(Timescale::default());
        let (fd_tx, fd_rx) = tokio::sync::mpsc::channel(8);
        let mut server = crate::telescope_server::Lx200WifiTelescope::new(
            server_pos.clone(),
            server_running.clone(),
            ts,
            Some(fd_rx),
        );
        let srv_task = tokio::spawn(async move {
            use crate::telescope_server::Lx200Telescope;
            let _ = server.serve_requests().await;
        });

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let _idle_client = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let accept_fwd = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((sock, _)) = listener.accept() {
                    let _ = fd_tx.blocking_send(std::os::fd::OwnedFd::from(sock));
                }
            }
        });

        let client_state = Arc::new(RwLock::new(EngineStateData {
            client_latitude: Some(37.77),
            client_longitude: Some(-122.42),
            ..Default::default()
        }));
        let mut session = start_external_finder(
            format!("127.0.0.1:{port}"),
            tcp_efinder_connector("127.0.0.1".into(), port, None),
            client_state.clone(),
            Some(tokio::runtime::Handle::current()),
            None,
        )
        .await;

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if let Ok(st) = client_state.read()
                && st.ra.is_some()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        {
            let st = client_state.read().unwrap();
            assert!(
                angular_separation_deg(st.ra.unwrap(), st.dec.unwrap(), 83.633, 22.0145) < 0.05
            );
            assert_eq!(st.external_finder_label.as_deref(), Some("Olive"));
        }

        {
            let mut st = client_state.write().unwrap();
            st.requested_target_ra = Some(10.6847);
            st.requested_target_dec = Some(41.2687);
            st.requested_target_epoch = Some(2000.0);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if server_pos.target_op.load(Ordering::Acquire)
                == Some(crate::telescope_server::TargetOp::Slew)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            server_pos.target_op.load(Ordering::Acquire),
            Some(crate::telescope_server::TargetOp::Slew)
        );
        let t_ra = server_pos.target_ra.load(Ordering::Relaxed).unwrap();
        let t_dec = server_pos.target_dec.load(Ordering::Relaxed).unwrap();
        assert!(angular_separation_deg(t_ra, t_dec, 10.6847, 41.2687) < 0.05);

        session.shutdown();
        drop(_idle_client);
        let _ = accept_fwd.join();
        server_running.store(false, Ordering::Relaxed);
        srv_task.abort();
    }

    #[tokio::test]
    async fn test_efinder_auto_stops_and_readonly_wire_cmds() {
        let fast_timeout = Duration::from_millis(350);

        // 1. Initiation failure past budget -> ConnectFailed.
        let fail_state = Arc::new(RwLock::new(EngineStateData::default()));
        let fail_connector: EfinderConnector =
            Arc::new(|_| Err(Error::new(ErrorKind::ConnectionRefused, "unreachable")));
        let mut fail_session = start_external_finder_with_timeouts(
            "192.168.4.1:4030".into(),
            fail_connector,
            fail_state.clone(),
            Some(tokio::runtime::Handle::current()),
            None,
            fast_timeout,
            fast_timeout,
        )
        .await;
        let deadline = Instant::now() + Duration::from_secs(2);
        while fail_session.is_running.load(Ordering::Relaxed) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            fail_state.read().unwrap().status,
            EFINDER_STATUS_CONNECT_FAILED
        );
        fail_session.shutdown();

        // 2. Active session drops past budget -> ConnectionLost; read-only e-finder ignores wire cmds without dropping.
        let state = Arc::new(RwLock::new(EngineStateData::default()));
        let drop_polls = Arc::new(AtomicBool::new(false));
        let drop_flag = drop_polls.clone();
        let connector: EfinderConnector = Arc::new(move |_| {
            if drop_flag.load(Ordering::SeqCst) {
                return Err(Error::new(ErrorKind::ConnectionRefused, "dropped"));
            }
            let df = drop_flag.clone();
            Ok(Box::new(MockTransport {
                tx_log: Arc::new(Mutex::new(Vec::new())),
                rx: VecDeque::new(),
                handler: Box::new(move |cmd, rx| match cmd {
                    ":GVP#" => rx.extend(b"Olive#"),
                    ":GR#" if !df.load(Ordering::SeqCst) => rx.extend(b"10:00:00#"),
                    ":GD#" if !df.load(Ordering::SeqCst) => rx.extend(b"+20*30:00#"),
                    _ => {}
                }),
            }))
        });
        let mut session = start_external_finder_with_timeouts(
            "192.168.4.1:4030".into(),
            connector,
            state.clone(),
            Some(tokio::runtime::Handle::current()),
            None,
            Duration::from_millis(1200),
            Duration::from_millis(1200),
        )
        .await;
        let deadline = Instant::now() + Duration::from_secs(2);
        while state.read().unwrap().ra.is_none() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        {
            let mut st = state.write().unwrap();
            st.requested_target_ra = Some(100.0);
            st.requested_target_dec = Some(20.0);
            st.requested_sync = true;
            st.requested_sync_coords = Some((100.0, 20.0));
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while state.read().unwrap().sync_failure_seq == 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(session.is_running.load(Ordering::Relaxed));

        drop_polls.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(3);
        while session.is_running.load(Ordering::Relaxed) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(state.read().unwrap().status, EFINDER_STATUS_CONNECTION_LOST);
        session.shutdown();
    }

    #[tokio::test]
    async fn test_ble_byte_session_and_channel_roundtrip() {
        use crate::telescope_server::{Lx200ByteSession, Lx200Controller};

        let server_pos = Arc::new(SharedPosition::default());
        *server_pos.telescope_position.write().unwrap() = (83.633, 22.0145);
        let ts = Arc::new(Timescale::default());
        let controller = Arc::new(RwLock::new(Lx200Controller::new(server_pos.clone(), ts)));

        // Direct Lx200ByteSession checks: 19-byte :GR#:GD#, fragmented >20B :SC#/:CM#, non-sticky Stellarium.
        {
            let mut tcp_stellarium = Lx200ByteSession::new(controller.clone());
            assert_eq!(
                tcp_stellarium.feed(b"\x06").as_deref(),
                Some(b"A".as_slice())
            );
        }
        {
            let mut sess = Lx200ByteSession::new(controller.clone());
            let gr_gd = sess.feed(b":GR#:GD#").unwrap();
            assert_eq!(gr_gd.len(), 19);
            assert!(gr_gd.ends_with(b"#"));
            // Fragmented :SC# (27 B reply) and :CM# (29 B reply)
            assert_eq!(sess.feed(b":SG+00.0#").as_deref(), Some(b"1".as_slice()));
            assert_eq!(sess.feed(b":SL12:00:00#").as_deref(), Some(b"1".as_slice()));
            assert_eq!(sess.feed(b":SC12/29").as_deref(), Some(b"".as_slice()));
            assert_eq!(sess.feed(b"/26#").unwrap().len(), 27);
            assert_eq!(sess.feed(b":CM#").unwrap().len(), 29);
        }

        // End-to-end BleByteChannel <-> Lx200ByteSession roundtrip + instant ConnectionLost on close.
        let channel = Arc::new(BleByteChannel::new());
        let client_state = Arc::new(RwLock::new(EngineStateData::default()));
        let mut session = start_external_finder(
            "Olive".into(),
            ble_efinder_connector(channel.clone()),
            client_state.clone(),
            Some(tokio::runtime::Handle::current()),
            None,
        )
        .await;

        let pump_ch = channel.clone();
        let pump_ctrl = controller.clone();
        let pump = std::thread::spawn(move || {
            let mut ble_sess = Lx200ByteSession::new(pump_ctrl);
            pump_ch.mark_connected();
            while let Some(chunk) = pump_ch.pop_tx(20) {
                assert!(chunk.len() <= 20);
                if let Some(reply) = ble_sess.feed(&chunk) {
                    for piece in reply.chunks(20) {
                        pump_ch.push_rx(piece);
                    }
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if client_state.read().unwrap().ra.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        {
            let st = client_state.read().unwrap();
            assert_eq!(st.external_finder_label.as_deref(), Some("Olive"));
            assert!(
                angular_separation_deg(st.ra.unwrap(), st.dec.unwrap(), 83.633, 22.0145) < 0.05
            );
        }

        // Host severs -> immediate ConnectionLost without 5 s reconnect spin.
        channel.close();
        let deadline = Instant::now() + Duration::from_secs(1);
        while session.is_running.load(Ordering::Relaxed) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            client_state.read().unwrap().status,
            EFINDER_STATUS_CONNECTION_LOST
        );
        session.shutdown();
        let _ = pump.join();
    }
}
