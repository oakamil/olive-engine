// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

//! Cancellable TCP/UDP socket helpers and lock-free cancellation tokens for mount I/O.

use std::io::{Error, ErrorKind, Read, Result as IoResult, Write};
use std::net::{Shutdown, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use libc::{EINPROGRESS, EINTR, POLLERR, POLLHUP, POLLNVAL, POLLOUT, c_int, poll, pollfd};
use socket2::{Domain, Protocol, Socket, Type};

/// Maximum resolved addresses attempted per mount connect / reconnect cycle.
pub const MAX_RESOLVE_ADDRS: usize = 2;
/// Unified 3.0 s TCP connect timeout shared across desktop and mobile mount connectors.
pub const MOUNT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
#[cfg(unix)]
const MOUNT_CONNECT_POLL_SLICE: Duration = Duration::from_millis(150);
/// Unified 3.0 s total I/O budget across all mount protocols (matches SkySafari's default).
pub(super) const MOUNT_IO_TIMEOUT: Duration = Duration::from_secs(3);
/// Per-attempt timeout for retryable half-duplex AUX exchanges (`6 × 500 ms = 3.0 s`)
/// and single-attempt bounded `abort()` (`<= 1.0 s`).
pub(super) const MOUNT_IO_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(500);
pub(super) const MOUNT_IO_MAX_ATTEMPTS: usize =
    (MOUNT_IO_TIMEOUT.as_millis() / MOUNT_IO_ATTEMPT_TIMEOUT.as_millis()) as usize;
/// Cancel-check read slice for TCP/UDP waits (`<= 100 ms` teardown latency).
const CANCEL_READ_SLICE: Duration = Duration::from_millis(100);
/// Minimum non-zero socket timeout passed to `SO_RCVTIMEO` (POSIX treats `0` as infinite block).
pub(super) const MIN_SOCKET_TIMEOUT: Duration = Duration::from_millis(1);
const TCP_DRAIN_MAX_CHUNKS: usize = 16;
const TCP_DRAIN_BUF_SIZE: usize = 256;
const HASH_TERM: u8 = b'#';
const INITIAL_HASH_BUF_CAP: usize = 32;
const MAX_HASH_REPLY_LEN: usize = 128;

#[derive(Default)]
pub(crate) struct CancelSignal {
    shutdown_requested: AtomicBool,
    suspend_desired: AtomicBool,
    config_gen: AtomicU64,
}

impl CancelSignal {
    pub(super) fn bump_config_gen(&self) {
        self.config_gen.fetch_add(1, Ordering::SeqCst);
    }

    /// Marks shutdown requested, returning `true` if shutdown had already been requested.
    pub(crate) fn request_shutdown(&self) -> bool {
        self.shutdown_requested.swap(true, Ordering::AcqRel)
    }

    pub(super) fn set_suspend_desired(&self, desired: bool) {
        self.suspend_desired.store(desired, Ordering::Release);
    }

    pub(super) fn is_shutdown_requested(&self) -> bool {
        self.shutdown_requested.load(Ordering::Acquire)
    }

    pub(super) fn is_suspend_desired(&self) -> bool {
        self.suspend_desired.load(Ordering::Acquire)
    }
}

/// Lightweight, lock-free cancellation token checked during mount connects and blocking I/O.
#[derive(Clone, Default)]
pub struct MountCancel {
    signal: Option<(Arc<CancelSignal>, u64)>,
    deadline: Option<Instant>,
}

impl MountCancel {
    /// Returns a token that never cancels (used for bounded `abort()` and unit tests).
    pub fn never() -> Self {
        Self::default()
    }

    pub(crate) fn from_signal(signal: &Arc<CancelSignal>) -> Self {
        let expected_gen = signal.config_gen.load(Ordering::Acquire);
        Self {
            signal: Some((signal.clone(), expected_gen)),
            deadline: None,
        }
    }

    pub(super) fn with_deadline(&self, deadline: Instant) -> Self {
        Self {
            signal: self.signal.clone(),
            deadline: Some(self.deadline.map_or(deadline, |d| d.min(deadline))),
        }
    }

    /// Returns `true` when mount shutdown, background suspend, or disable/reconfigure cancelled this operation.
    pub fn is_cancelled(&self) -> bool {
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return true;
        }
        let Some((signal, expected_gen)) = &self.signal else {
            return false;
        };
        signal.is_shutdown_requested()
            || signal.is_suspend_desired()
            || signal.config_gen.load(Ordering::Acquire) != *expected_gen
    }
}

/// Blocking byte-stream (or datagram) transport shared across TCP, UDP, and USB-serial mounts.
pub trait ByteTransport: Send {
    fn write_all(&mut self, buf: &[u8]) -> IoResult<()>;
    /// Reads up to `buf.len()` bytes before `timeout`.
    /// Returns `Ok(0)` on EOF/detach and `Err(TimedOut | WouldBlock)` when no data arrives in time.
    fn read_timeout(&mut self, buf: &mut [u8], timeout: Duration) -> IoResult<usize>;
    fn drain_rx(&mut self) -> IoResult<()>;
    fn set_write_timeout(&mut self, _timeout: Option<Duration>) -> IoResult<()> {
        Ok(())
    }
    fn supports_pipelined_poll(&self) -> bool {
        false
    }
}

/// Optional platform TCP socket factory (e.g. Android `ConnectivityManager` or iOS `en0` Wi-Fi socket).
pub type TcpConnector = Arc<dyn Fn(&str, u16, &MountCancel) -> IoResult<TcpStream> + Send + Sync>;

/// Optional platform UDP socket factory (e.g. Android `TRANSPORT_WIFI` or iOS `en0` bound socket).
/// Returned `UdpSocket`s must already be `connect`ed to `(host, port)`.
pub type UdpConnector = Arc<dyn Fn(&str, u16) -> IoResult<UdpSocket> + Send + Sync>;

/// Optional platform serial transport opener (e.g. Android `UsbManager` via JNI or desktop serial).
pub type SerialConnector =
    Arc<dyn Fn(&str, u32, &MountCancel) -> IoResult<Box<dyn ByteTransport>> + Send + Sync>;

pub(crate) struct TcpTransport {
    stream: TcpStream,
    last_read_timeout: Option<Duration>,
}

impl TcpTransport {
    pub(crate) fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            last_read_timeout: None,
        }
    }
}

impl Drop for TcpTransport {
    fn drop(&mut self) {
        close_tcp_cleanly(&mut self.stream);
    }
}

impl ByteTransport for TcpTransport {
    fn write_all(&mut self, buf: &[u8]) -> IoResult<()> {
        self.stream.write_all(buf)?;
        self.stream.flush()
    }

    fn read_timeout(&mut self, buf: &mut [u8], timeout: Duration) -> IoResult<usize> {
        let clamped = timeout.max(MIN_SOCKET_TIMEOUT);
        if self.last_read_timeout != Some(clamped) {
            self.stream.set_read_timeout(Some(clamped))?;
            self.last_read_timeout = Some(clamped);
        }
        self.stream.read(buf)
    }

    fn drain_rx(&mut self) -> IoResult<()> {
        drain_tcp_stream(&mut self.stream, true)
    }

    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> IoResult<()> {
        self.stream.set_write_timeout(timeout)
    }
}

pub(super) struct UdpTransport {
    socket: UdpSocket,
    last_read_timeout: Option<Duration>,
}

impl UdpTransport {
    pub(super) fn new(socket: UdpSocket) -> Self {
        Self {
            socket,
            last_read_timeout: None,
        }
    }
}

impl ByteTransport for UdpTransport {
    fn write_all(&mut self, buf: &[u8]) -> IoResult<()> {
        self.socket.send(buf)?;
        Ok(())
    }

    fn read_timeout(&mut self, buf: &mut [u8], timeout: Duration) -> IoResult<usize> {
        let clamped = timeout.max(MIN_SOCKET_TIMEOUT);
        if self.last_read_timeout != Some(clamped) {
            self.socket.set_read_timeout(Some(clamped))?;
            self.last_read_timeout = Some(clamped);
        }
        match self.socket.recv(buf) {
            // Map 0-byte empty UDP datagrams to WouldBlock so Ok(0) uniformly signals EOF.
            Ok(0) => Err(Error::new(ErrorKind::WouldBlock, "Empty UDP datagram")),
            other => other,
        }
    }

    fn drain_rx(&mut self) -> IoResult<()> {
        if self.socket.set_nonblocking(true).is_ok() {
            let mut discard = [0u8; TCP_DRAIN_BUF_SIZE];
            while self.socket.recv(&mut discard).is_ok() {}
            let _ = self.socket.set_nonblocking(false);
        }
        Ok(())
    }

    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> IoResult<()> {
        self.socket.set_write_timeout(timeout)
    }
}

pub(super) fn invalid_data(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

/// Standard `Interrupted` I/O error returned when a [`MountCancel`] token aborts an operation.
pub fn cancelled_err() -> Error {
    Error::new(ErrorKind::Interrupted, "Mount operation cancelled")
}

fn drain_tcp_stream(stream: &mut TcpStream, eof_is_err: bool) -> IoResult<()> {
    stream.set_nonblocking(true)?;
    let res = (|| -> IoResult<()> {
        let mut discard = [0u8; TCP_DRAIN_BUF_SIZE];
        for _ in 0..TCP_DRAIN_MAX_CHUNKS {
            match stream.read(&mut discard) {
                Ok(0) if eof_is_err => {
                    return Err(Error::new(
                        ErrorKind::UnexpectedEof,
                        "Mount peer closed connection",
                    ));
                }
                Ok(0) => break,
                Ok(_) => continue,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })();
    let restore = stream.set_nonblocking(false);
    res.and(restore)
}

fn poll_read_cancellable(
    io: &mut dyn ByteTransport,
    dst: &mut [u8],
    deadline: Instant,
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
        let slice = rem.min(CANCEL_READ_SLICE).max(MIN_SOCKET_TIMEOUT);
        match io.read_timeout(dst, slice) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "Mount peer closed connection",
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

pub(crate) fn read_exact_cancellable(
    io: &mut dyn ByteTransport,
    buf: &mut [u8],
    total_timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<()> {
    let deadline = Instant::now() + total_timeout;
    let mut read_so_far = 0usize;
    while read_so_far < buf.len() {
        let n = poll_read_cancellable(
            io,
            &mut buf[read_so_far..],
            deadline,
            cancel,
            "Mount fixed-length reply timed out",
        )?;
        read_so_far += n;
    }
    Ok(())
}

pub(crate) fn read_until_hash_cancellable(
    io: &mut dyn ByteTransport,
    total_timeout: Duration,
    skip_leading_hash: bool,
    cancel: &MountCancel,
) -> IoResult<Vec<u8>> {
    let deadline = Instant::now() + total_timeout;
    let mut buf = Vec::with_capacity(INITIAL_HASH_BUF_CAP);
    let mut byte = [0u8; 1];
    let mut skipped_leading = false;
    loop {
        poll_read_cancellable(io, &mut byte, deadline, cancel, "Mount '#' reply timed out")?;
        if byte[0] == HASH_TERM {
            if skip_leading_hash && buf.is_empty() && !skipped_leading {
                skipped_leading = true;
                continue;
            }
            return Ok(buf);
        }
        if buf.len() >= MAX_HASH_REPLY_LEN {
            return Err(invalid_data("Mount '#' reply exceeded maximum length"));
        }
        buf.push(byte[0]);
    }
}

/// Non-blockingly drains unread RX bytes and shuts down a TCP stream so BSD/Darwin/Linux
/// emits a clean TCP `FIN` rather than a `RST` when the socket is dropped.
pub(crate) fn close_tcp_cleanly(stream: &mut TcpStream) {
    let _ = drain_tcp_stream(stream, false);
    let _ = stream.shutdown(Shutdown::Both);
}

/// Connects a pre-configured `socket2::Socket` to `addr` within `timeout`, aborting promptly
/// if `cancel` is triggered. Restores blocking mode before returning `Ok(())`.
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

/// Default cancellable TCP connector with a caller-specified connect timeout.
pub fn connect_tcp_with_timeout(
    host: &str,
    port: u16,
    timeout: Duration,
    cancel: &MountCancel,
) -> IoResult<TcpStream> {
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
            connect_socket_cancellable(&sock, addr, timeout, cancel)?;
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

/// Default cancellable TCP connector used by `olive-engine` and mobile fallbacks.
pub fn connect_tcp_default(host: &str, port: u16, cancel: &MountCancel) -> IoResult<TcpStream> {
    connect_tcp_with_timeout(host, port, MOUNT_CONNECT_TIMEOUT, cancel)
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

pub(super) fn bind_udp_to_addr(remote: SocketAddr) -> IoResult<UdpSocket> {
    let sock = Socket::new(
        Domain::for_address(remote),
        Type::DGRAM,
        Some(Protocol::UDP),
    )?;
    bind_and_connect_udp(sock, remote)
}

/// Default local UDP socket connector used by `olive-engine` and loopback/test fallbacks.
pub fn connect_udp_default(host: &str, port: u16) -> IoResult<UdpSocket> {
    let mut last_err = None;
    for remote in (host, port).to_socket_addrs()?.take(MAX_RESOLVE_ADDRS) {
        match bind_udp_to_addr(remote) {
            Ok(sock) => return Ok(sock),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err
        .unwrap_or_else(|| Error::new(ErrorKind::AddrNotAvailable, "No UDP address resolved")))
}

pub(super) fn connect_tcp_stream(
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
    stream.set_read_timeout(Some(MOUNT_IO_ATTEMPT_TIMEOUT))?;
    stream.set_write_timeout(Some(MOUNT_IO_TIMEOUT))?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread::{sleep, spawn};

    #[test]
    fn test_close_tcp_cleanly_emits_fin() {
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
    }
}
