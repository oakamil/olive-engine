// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.
//
// References for LX200 command set include:
//    https://www.astro.louisville.edu/software/xmtel/archive/xmtel-indi-6.0/xmtel-6.0l/support/lx200/CommandSet.html
//    https://interactiveastronomy.com/lx-200gps_telescope_protocol_2010-10.pdf
//    https://skymtn.com/mapug-astronomy/ragreiner/LX200Commands.html
//

use std::io::ErrorKind;
use std::sync::{
    RwLock,
    atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering},
};
use std::{error::Error, f64::consts::TAU, sync::Arc};

use async_trait::async_trait;
use chrono::{DateTime, Datelike, FixedOffset, Local, Utc};
use log::{debug, info, warn};
use memchr::memchr;
use nalgebra::Vector3;
use starfield::{precessionlib::compute_precession, time::Timescale};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader},
    net::TcpListener,
};

pub(crate) fn precess_coordinates(
    ra: f64,
    dec: f64,
    epoch_from_j: f64,
    epoch_to_j: f64,
    ts: &Timescale,
) -> (f64, f64) {
    let epoch_from = ts.j(epoch_from_j);
    let epoch_to = ts.j(epoch_to_j);

    let p_from = compute_precession(epoch_from.tdb());
    let p_to = compute_precession(epoch_to.tdb());

    let rot_matrix = p_to * p_from.transpose();

    let ra_rad = ra.to_radians();
    let dec_rad = dec.to_radians();

    let v_initial = Vector3::new(
        dec_rad.cos() * ra_rad.cos(),
        dec_rad.cos() * ra_rad.sin(),
        dec_rad.sin(),
    );

    let v_precessed = rot_matrix * v_initial;

    let precessed_ra = v_precessed.y.atan2(v_precessed.x).rem_euclid(TAU);
    let precessed_dec = v_precessed.z.clamp(-1.0, 1.0).asin();

    (precessed_ra.to_degrees(), precessed_dec.to_degrees())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetOp {
    Sync,
    Slew,
    Abort,
}

#[derive(Debug)]
pub struct AtomicOptionF64(AtomicU64);

impl AtomicOptionF64 {
    pub fn new(val: Option<f64>) -> Self {
        let bits = match val {
            Some(v) => v.to_bits(),
            None => f64::NAN.to_bits(),
        };
        AtomicOptionF64(AtomicU64::new(bits))
    }

    pub fn load(&self, order: Ordering) -> Option<f64> {
        let bits = self.0.load(order);
        let val = f64::from_bits(bits);
        if val.is_nan() { None } else { Some(val) }
    }

    pub fn store(&self, val: Option<f64>, order: Ordering) {
        let bits = match val {
            Some(v) => v.to_bits(),
            None => f64::NAN.to_bits(),
        };
        self.0.store(bits, order);
    }
}

#[derive(Debug)]
pub struct AtomicOptionI64(AtomicI64);

impl AtomicOptionI64 {
    pub fn new(val: Option<i64>) -> Self {
        let bits = match val {
            Some(v) => v,
            None => i64::MIN,
        };
        AtomicOptionI64(AtomicI64::new(bits))
    }

    pub fn load(&self, order: Ordering) -> Option<i64> {
        let val = self.0.load(order);
        if val == i64::MIN { None } else { Some(val) }
    }

    pub fn store(&self, val: Option<i64>, order: Ordering) {
        let bits = match val {
            Some(v) => v,
            None => i64::MIN,
        };
        self.0.store(bits, order);
    }
}

#[derive(Debug)]
pub struct AtomicTargetOp(AtomicU8);

impl AtomicTargetOp {
    const OP_NONE: u8 = 0;
    const OP_SYNC: u8 = 1;
    const OP_SLEW: u8 = 2;
    const OP_ABORT: u8 = 3;

    pub fn new(val: Option<TargetOp>) -> Self {
        AtomicTargetOp(AtomicU8::new(Self::to_u8(val)))
    }

    fn to_u8(val: Option<TargetOp>) -> u8 {
        match val {
            None => Self::OP_NONE,
            Some(TargetOp::Sync) => Self::OP_SYNC,
            Some(TargetOp::Slew) => Self::OP_SLEW,
            Some(TargetOp::Abort) => Self::OP_ABORT,
        }
    }

    fn from_u8(raw: u8) -> Option<TargetOp> {
        match raw {
            Self::OP_SYNC => Some(TargetOp::Sync),
            Self::OP_SLEW => Some(TargetOp::Slew),
            Self::OP_ABORT => Some(TargetOp::Abort),
            _ => None,
        }
    }

    pub fn load(&self, order: Ordering) -> Option<TargetOp> {
        Self::from_u8(self.0.load(order))
    }

    pub fn store(&self, val: Option<TargetOp>, order: Ordering) {
        self.0.store(Self::to_u8(val), order);
    }

    /// Atomically replaces the stored operation with `new` when it equals `current`.
    pub fn compare_exchange(
        &self,
        current: Option<TargetOp>,
        new: Option<TargetOp>,
        success: Ordering,
        failure: Ordering,
    ) -> Result<(), Option<TargetOp>> {
        self.0
            .compare_exchange(Self::to_u8(current), Self::to_u8(new), success, failure)
            .map(|_| ())
            .map_err(Self::from_u8)
    }
}

/// Atomic coordinates and synchronization commands shared between telescope servers and solving engine.
#[derive(Debug)]
pub struct SharedPosition {
    /// Commanded target Right Ascension in degrees.
    pub target_ra: AtomicOptionF64,
    /// Commanded target Declination in degrees.
    pub target_dec: AtomicOptionF64,
    /// Observer site date/time in milliseconds since UNIX epoch.
    pub site_date_ms: AtomicOptionI64,
    /// Observer site latitude in degrees [-90.0, +90.0].
    pub site_latitude: AtomicOptionF64,
    /// Observer site longitude in degrees [-180.0, +180.0].
    pub site_longitude: AtomicOptionF64,
    /// Pending telescope operation (`Sync`, `Slew`, `Abort`).
    pub target_op: AtomicTargetOp,
    /// `true` while mount is actively executing a slew.
    pub is_slewing: AtomicBool,

    /// Solved telescope coordinates `(ra, dec)` in degrees.
    pub telescope_position: RwLock<(f64, f64)>,

    /// Snapshot of position taken during RA read to prevent tearing during sequential reads.
    pub snapshot_position: RwLock<Option<(f64, f64)>>,
}

impl Default for SharedPosition {
    fn default() -> Self {
        SharedPosition {
            target_ra: AtomicOptionF64::new(None),
            target_dec: AtomicOptionF64::new(None),
            site_date_ms: AtomicOptionI64::new(None),
            site_latitude: AtomicOptionF64::new(None),
            site_longitude: AtomicOptionF64::new(None),
            target_op: AtomicTargetOp::new(None),
            is_slewing: AtomicBool::new(false),
            telescope_position: RwLock::new((0.0, 0.0)),
            snapshot_position: RwLock::new(None),
        }
    }
}

/// Abstract Meade LX200 telescope server.
#[async_trait]
pub trait Lx200Telescope {
    /// Listens for client connections and processes LX200 commands.
    async fn serve_requests(&mut self) -> Result<(), Box<dyn Error + 'static>>;
}

/// Meade LX200 Wi-Fi telescope server listening on TCP port 4030.
///
/// Implements bidirectional Meade LX200 protocol for planetarium clients
/// (SkySafari, Stellarium+, INDI) to query coordinates, synchronize orientation,
/// and execute slew commands.
pub struct Lx200WifiTelescope {
    controller: Arc<RwLock<Lx200Controller>>,
    is_running: Arc<AtomicBool>,
}

#[async_trait]
impl Lx200Telescope for Lx200WifiTelescope {
    async fn serve_requests(&mut self) -> Result<(), Box<dyn Error + 'static>> {
        let listener = TcpListener::bind("0.0.0.0:4030").await?;
        info!(
            "Running LX200 server on: {}",
            listener.local_addr().unwrap()
        );

        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    debug!("WiFi LX200 connection opened");
                    self.spawn_connection_handler(stream);
                }
                Err(e) => {
                    warn!("Failed to accept WiFi LX200 connection: {:?}", e);
                }
            }
        }
    }
}

impl Lx200WifiTelescope {
    fn spawn_connection_handler(&self, stream: tokio::net::TcpStream) {
        let _ = stream.set_nodelay(true);
        let (reader, writer) = stream.into_split();
        let controller = self.controller.clone();
        let is_running = self.is_running.clone();
        tokio::spawn(async move {
            Lx200Controller::handle_connection(controller, reader, writer, is_running).await;
            debug!("WiFi LX200 connection closed");
        });
    }

    /// Returns a reference to the shared LX200 controller.
    pub fn get_controller(&self) -> Arc<RwLock<Lx200Controller>> {
        self.controller.clone()
    }

    /// Creates a new LX200 server instance.
    pub fn new(
        shared_position: Arc<SharedPosition>,
        is_running: Arc<AtomicBool>,
        timescale: Arc<Timescale>,
    ) -> Self {
        Lx200WifiTelescope {
            controller: Arc::new(RwLock::new(Lx200Controller::new(
                shared_position,
                timescale,
            ))),
            is_running,
        }
    }
}

/// Protocol state machine and command parser for Meade LX200 communication.
#[derive(Debug)]
pub struct Lx200Controller {
    pub client_buffer: Vec<u8>,
    shared_position: Arc<SharedPosition>,
    timescale: Arc<Timescale>,

    // Pending target coordinates (in jnow_epoch) for sync/slew
    target_ra: Option<f64>,
    target_dec: Option<f64>,

    // Pending time
    // Timezone format is sHH:MM as the offset from GMT
    timezone: Option<String>,
    // Time format is HH:MM:SS
    time: Option<String>,

    // Local time, possibly provided by the client
    datetime: DateTime<FixedOffset>,

    // Current site set by the client. These values are stored here in the same
    // format provided by the client, for possible retrieval by the client.
    // Latitude format: sDD:MM where s is +/-
    latitude: String,
    // Longitude format: DDD:MM where DDD is defined as degrees west of the
    //                   Prime Meridian, from 0-359
    longitude: String,

    // Current epoch to the closest tenth of a year
    jnow_epoch: f64,

    // Stellarium seems to use J2000 epoch. If Stellarium is connected do not
    // precess.
    pub is_stellarium: bool,
}

impl Lx200Controller {
    pub fn new(shared_position: Arc<SharedPosition>, timescale: Arc<Timescale>) -> Self {
        let dt = Local::now();
        let jnow = ((dt.year() as f64 + dt.ordinal0() as f64 / 365.0) * 10.0).round() / 10.0;
        debug!("Using now epoch: {}", jnow);
        Lx200Controller {
            shared_position,
            timescale,
            datetime: dt.with_timezone(dt.offset()),
            latitude: "+00:00".to_string(),
            longitude: "000:00".to_string(),
            jnow_epoch: jnow,
            target_ra: None,
            target_dec: None,
            timezone: None,
            time: None,
            is_stellarium: false,
            client_buffer: Vec::new(),
        }
    }

    pub fn process_client_data(&mut self, data: &[u8]) -> Vec<u8> {
        let mut response = Vec::new();
        for &byte in data {
            self.client_buffer.push(byte);

            if self.client_buffer.len() == 1 && self.client_buffer[0] == 0x06 {
                self.is_stellarium = true;
                response.extend_from_slice(b"A");
                self.client_buffer.clear();
                continue;
            }
            if self.client_buffer == b"$$$" {
                self.client_buffer.clear();
                continue;
            }
            if self.client_buffer.len() > 1024 {
                self.client_buffer.clear();
                continue;
            }
            if byte == b'#' {
                if self.client_buffer.len() > 1 {
                    let cmd_buffer = self.client_buffer.clone();
                    if let Some(res) = self.process_input(&cmd_buffer) {
                        response.extend_from_slice(res.as_bytes());
                    }
                }
                self.client_buffer.clear();
            }
        }
        response
    }

    // Returns the command portion of the input string
    fn extract_command(s: &str) -> Option<&str> {
        if !s.starts_with(':') {
            return None;
        }

        for (index, c) in s.char_indices().skip(1) {
            if !c.is_alphabetic() {
                if index == 1 {
                    return None;
                }
                return Some(&s[1..index]);
            }
        }

        return Some(&s[1..]);
    }

    fn get_failure() -> String {
        "0".to_string()
    }

    fn get_success() -> String {
        "1".to_string()
    }

    fn convert_to_j2000(&self, ra: f64, dec: f64) -> (f64, f64) {
        if self.is_stellarium {
            return (ra, dec);
        }
        precess_coordinates(ra, dec, self.jnow_epoch, 2000.0, &self.timescale)
    }

    fn convert_to_jnow(&self, ra: f64, dec: f64) -> (f64, f64) {
        if self.is_stellarium {
            return (ra, dec);
        }
        precess_coordinates(ra, dec, 2000.0, self.jnow_epoch, &self.timescale)
    }

    fn get_ra(&self) -> String {
        let pos = *self.shared_position.telescope_position.read().unwrap();
        *self.shared_position.snapshot_position.write().unwrap() = Some(pos);
        let (ra, _) = self.convert_to_jnow(pos.0, pos.1);
        let (h, m, s) = Self::to_hms(ra / 15.0);
        format!("{h:02}:{m:02}:{s:02}#")
    }

    fn get_dec(&self) -> String {
        let snap = self
            .shared_position
            .snapshot_position
            .write()
            .unwrap()
            .take();
        let pos = snap.unwrap_or_else(|| *self.shared_position.telescope_position.read().unwrap());
        let dec = {
            let (_, dec) = self.convert_to_jnow(pos.0, pos.1);
            dec
        };

        let (d, m, s) = Self::to_dms(dec);
        let sign = if dec < 0.0 && (d != 0 || m != 0 || s != 0) {
            "-"
        } else {
            "+"
        };

        format!("{sign}{:02}*{m:02}'{s:02}#", d.abs())
    }

    fn set_target_ra(&mut self, cmd: &str) -> String {
        if cmd.len() < 11 {
            warn!("Unexpected ra length, cmd: {}", cmd);
            return Self::get_failure();
        }
        let hours = Self::parse_coordinates(&cmd[3..5], &cmd[6..8], &cmd[9..11]);
        match hours {
            Some(n) => {
                self.target_ra = Some(n * 15.0);
                Self::get_success()
            }
            None => Self::get_failure(),
        }
    }

    fn set_target_dec(&mut self, cmd: &str) -> String {
        if cmd.len() < 12 {
            warn!("Unexpected dec length, cmd: {}", cmd);
            return Self::get_failure();
        }
        let degrees = Self::parse_coordinates(&cmd[3..6], &cmd[7..9], &cmd[10..12]);
        match degrees {
            Some(n) => {
                self.target_dec = Some(n);
                Self::get_success()
            }
            None => Self::get_failure(),
        }
    }

    fn slew(&mut self) -> String {
        if let (Some(ra), Some(dec)) = (self.target_ra.take(), self.target_dec.take()) {
            let (j2000_ra, j2000_dec) = self.convert_to_j2000(ra, dec);
            debug!("Slewing to {}, {}", j2000_ra, j2000_dec);
            self.shared_position
                .target_ra
                .store(Some(j2000_ra), Ordering::Relaxed);
            self.shared_position
                .target_dec
                .store(Some(j2000_dec), Ordering::Relaxed);
            self.shared_position
                .target_op
                .store(Some(TargetOp::Slew), Ordering::Relaxed);
            "0".to_string()
        } else {
            "1No object#".to_string()
        }
    }

    fn sync(&mut self) -> String {
        if let (Some(ra), Some(dec)) = (self.target_ra.take(), self.target_dec.take()) {
            let (j2000_ra, j2000_dec) = self.convert_to_j2000(ra, dec);
            debug!("Syncing to {}, {}", j2000_ra, j2000_dec);
            self.shared_position
                .target_ra
                .store(Some(j2000_ra), Ordering::Relaxed);
            self.shared_position
                .target_dec
                .store(Some(j2000_dec), Ordering::Relaxed);
            self.shared_position
                .target_op
                .store(Some(TargetOp::Sync), Ordering::Relaxed);
        }
        " M31 EX GAL MAG 3.5 SZ178.0'#".to_string()
    }

    fn abort(&mut self) {
        self.shared_position
            .target_op
            .store(Some(TargetOp::Abort), Ordering::Relaxed);
        debug!("Stopping slew");
    }

    fn set_latitude(&mut self, cmd: &str) -> String {
        if cmd.len() < 9 {
            warn!("Unexpected lat length, cmd: {}", cmd);
            return Self::get_failure();
        }
        let location = Self::parse_location(&cmd[3..6], &cmd[7..9]);
        match location {
            Some(n) => {
                info!("Set observer latitude");
                self.latitude = cmd[3..9].to_string();
                self.shared_position
                    .site_latitude
                    .store(Some(n), Ordering::Relaxed);
                Self::get_success()
            }
            None => Self::get_failure(),
        }
    }

    fn set_longitude(&mut self, cmd: &str) -> String {
        if cmd.len() < 9 {
            warn!("Unexpected lon length, cmd: {}", cmd);
            return Self::get_failure();
        }
        let location = Self::parse_location(&cmd[3..6], &cmd[7..9]);
        match location {
            Some(n) => {
                self.longitude = cmd[3..9].to_string();
                let longitude = if n > 180.0 { 360.0 - n } else { -n };
                info!("Set observer longitude");
                self.shared_position
                    .site_longitude
                    .store(Some(longitude), Ordering::Relaxed);
                Self::get_success()
            }
            None => Self::get_failure(),
        }
    }

    fn set_hours_to_utc(&mut self, cmd: &str) -> String {
        if cmd.len() < 8 {
            warn!("Unexpected tz length, cmd: {}", cmd);
            return Self::get_failure();
        }
        let sign = if &cmd[3..4] == "-" { "+" } else { "-" };
        let mut timezone = format!("{}{}", sign, &cmd[4..6]);
        match &cmd[6..8] {
            ".0" => timezone.push_str("00"),
            ".2" => timezone.push_str("15"),
            ".5" => timezone.push_str("30"),
            ".8" => timezone.push_str("45"),
            _ => {
                warn!("Error parsing timezone: {}", &cmd[3..8]);
                return Self::get_failure();
            }
        }
        self.timezone = Some(timezone);
        Self::get_success()
    }

    fn set_time(&mut self, cmd: &str) -> String {
        if cmd.len() < 11 {
            warn!("Unexpected time length, cmd: {}", cmd);
            return Self::get_failure();
        }
        self.time = Some(cmd[3..11].to_string());
        Self::get_success()
    }

    fn set_date(&mut self, cmd: &str) -> String {
        if cmd.len() < 11 {
            warn!("Unexpected date length, cmd: {}", cmd);
            return Self::get_failure();
        }
        if let (Some(timezone), Some(time)) = (self.timezone.take(), self.time.take()) {
            const FMT: &str = "%z%H:%M:%S%D";
            let dtstr = timezone.clone() + &time + &cmd[3..11];
            let datetime: Result<DateTime<FixedOffset>, _> = DateTime::parse_from_str(&dtstr, FMT);
            match datetime {
                Ok(dt) => {
                    info!("Set date/time to {}", dt);
                    self.datetime = dt;
                    self.jnow_epoch =
                        ((dt.year() as f64 + dt.ordinal0() as f64 / 365.0) * 10.0).round() / 10.0;
                    self.shared_position.site_date_ms.store(
                        Some(dt.with_timezone(&Utc).timestamp_millis()),
                        Ordering::Relaxed,
                    );
                    return "1Updating Planetary Data# #".to_string();
                }
                Err(e) => {
                    warn!("Error parsing date/time: {:?}", e);
                }
            }
        }
        Self::get_failure()
    }

    fn get_hours_to_utc(&self) -> String {
        let timezone = self.datetime.format("%z").to_string();
        let sign = if &timezone[0..1] == "-" { "+" } else { "-" };
        let hours = &timezone[1..3];
        let partial = match &timezone[3..] {
            "15" => ".2",
            "30" => ".5",
            "45" => ".8",
            _ => ".0",
        };
        format!("{sign}{hours}{partial}#")
    }

    fn get_time(&self) -> String {
        self.datetime.format("%H:%M:%S#").to_string()
    }

    fn get_date(&self) -> String {
        self.datetime.format("%D#").to_string()
    }

    fn get_latitude(&self) -> String {
        format!("{0}#", self.latitude)
    }

    fn get_longitude(&self) -> String {
        format!("{0}#", self.longitude)
    }

    fn get_distance_bars(&self) -> String {
        if self.shared_position.is_slewing.load(Ordering::Relaxed) {
            "\x7f#".to_string()
        } else {
            "#".to_string()
        }
    }

    /// Converts degrees into degrees, minutes, and seconds.
    ///
    /// Note: If `deg` is in `(-1.0, 0.0)`, the returned `d` is `0` (since `i64` cannot represent `-0`).
    /// Callers formatting signed coordinates (like `get_dec`) should check `deg < 0.0` directly.
    fn to_dms(deg: f64) -> (i64, i64, i64) {
        if deg.is_nan() {
            return (0, 0, 0);
        }
        let n_abs = deg.abs();
        let mut d = n_abs.trunc() as i64;
        let d_rem = n_abs.fract() * 60.0;
        let mut m = d_rem.trunc() as i64;
        let m_rem = d_rem.fract() * 60.0;
        let mut s = m_rem.round() as i64;
        if s == 60 {
            s = 0;
            m += 1;
            if m == 60 {
                m = 0;
                d += 1;
            }
        }
        if deg < 0.0 {
            d = -d;
        }
        (d, m, s)
    }

    fn to_hms(hours: f64) -> (i64, i64, i64) {
        let (mut h, m, s) = Self::to_dms(hours.rem_euclid(24.0));
        if h == 24 {
            h = 0;
        }
        (h, m, s)
    }

    fn parse_coordinates(d: &str, m: &str, s: &str) -> Option<f64> {
        let degrees: Result<i32, _> = d.parse();
        let is_negative = match degrees {
            Err(e) => {
                warn!("Error parsing degrees: {:?}", e);
                return None;
            }
            Ok(deg) => deg < 0 || d.trim_start().starts_with('-'),
        };
        let minutes: Result<i32, _> = m.parse();
        match minutes {
            Err(e) => {
                warn!("Error parsing minutes: {:?}", e);
                return None;
            }
            Ok(_) => {}
        }
        let seconds: Result<i32, _> = s.parse();
        match seconds {
            Err(e) => {
                warn!("Error parsing seconds: {:?}", e);
                return None;
            }
            Ok(_) => {}
        }
        let deg = degrees.unwrap().abs() as f64
            + minutes.unwrap() as f64 / 60.0
            + seconds.unwrap() as f64 / 3600.00;
        Some(if is_negative { -deg } else { deg })
    }

    fn parse_location(deg: &str, min: &str) -> Option<f64> {
        Self::parse_coordinates(deg, min, "0")
    }

    async fn handle_connection<R, W>(
        controller: Arc<std::sync::RwLock<Self>>,
        reader: R,
        mut writer: W,
        is_running: Arc<std::sync::atomic::AtomicBool>,
    ) where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut buf_reader = BufReader::new(reader);
        let mut buffer = Vec::new();

        const ACK_CMD: [u8; 1] = [0x06];
        const SKY_SAFARI_INIT: [u8; 3] = [b'$', b'$', b'$'];
        const HASH: u8 = b'#';

        loop {
            if !is_running.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            buffer.clear();

            loop {
                let chunk = match tokio::time::timeout(
                    std::time::Duration::from_secs(3),
                    buf_reader.fill_buf(),
                )
                .await
                {
                    Ok(Ok(c)) => c,
                    Ok(Err(e)) => {
                        match e.kind() {
                            ErrorKind::ConnectionReset
                            | ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionAborted => {
                                debug!("Client disconnected: {:?}", e);
                            }
                            _ => {
                                warn!("Error reading from stream: {:?}", e);
                            }
                        }
                        return;
                    }
                    Err(_) => {
                        debug!("Connection timed out waiting for data");
                        return;
                    }
                };

                if chunk.is_empty() {
                    debug!("Client closed connection");
                    return;
                }

                if buffer.is_empty() {
                    if chunk[0] == ACK_CMD[0] {
                        buf_reader.consume(1);
                        debug!("Received ack command");
                        controller.write().unwrap().is_stellarium = true;
                        if let Err(e) = Self::process_output(&mut writer, "A".to_string()).await {
                            warn!("Failed to send ack response: {:?}", e);
                            return;
                        }
                        continue;
                    }
                    if chunk.len() >= 3 && &chunk[0..3] == SKY_SAFARI_INIT {
                        buf_reader.consume(3);
                        debug!("Received $$$");
                        continue;
                    }
                }

                let (found, consumed) = match memchr(HASH, chunk) {
                    Some(i) => {
                        buffer.extend_from_slice(&chunk[..=i]);
                        (true, i + 1)
                    }
                    None => {
                        buffer.extend_from_slice(chunk);
                        (false, chunk.len())
                    }
                };

                buf_reader.consume(consumed);

                if buffer.len() > 1024 {
                    warn!("Command buffer exceeded maximum size, disconnecting client");
                    return;
                }

                if found {
                    break;
                }

                if buffer == ACK_CMD {
                    debug!("Received ack command");
                    buffer.clear();
                    controller.write().unwrap().is_stellarium = true;
                    if let Err(e) = Self::process_output(&mut writer, "A".to_string()).await {
                        warn!("Failed to send ack response: {:?}", e);
                        return;
                    }
                } else if buffer == SKY_SAFARI_INIT {
                    debug!("Received $$$");
                    buffer.clear();
                }
            }

            if buffer.len() == 1 {
                continue;
            }
            let result = controller.write().unwrap().process_input(&buffer);
            match result {
                Some(res) => {
                    debug!("Writing to client: {}", res);

                    if let Err(e) = Self::process_output(&mut writer, res).await {
                        warn!("Failed to send data to client: {:?}", e);
                        return;
                    }
                }
                None => {}
            }
        }
    }

    async fn process_output<W>(writer: &mut W, output: String) -> std::io::Result<()>
    where
        W: AsyncWrite + Unpin,
    {
        writer.write_all(output.as_bytes()).await?;
        writer.flush().await?;
        Ok(())
    }

    fn process_input(&mut self, buffer: &[u8]) -> Option<String> {
        let input = String::from_utf8_lossy(&buffer);
        let in_data = input.as_ref();
        if let Some(command) = Self::extract_command(in_data) {
            match command {
                "CM" => {
                    debug!("Received sync command");
                    Some(self.sync())
                }
                "D" => {
                    debug!("Received distance bars command");
                    Some(self.get_distance_bars())
                }
                "GC" => {
                    debug!("Received get date command");
                    Some(self.get_date())
                }
                "GD" => {
                    debug!("Received get declination command");
                    Some(self.get_dec())
                }
                "GG" => {
                    debug!("Received get hours to UTC command");
                    Some(self.get_hours_to_utc())
                }
                "GL" => {
                    debug!("Received get time command");
                    Some(self.get_time())
                }
                "GR" => {
                    debug!("Received get ra command");
                    Some(self.get_ra())
                }
                "GVD" => {
                    debug!("Received get firmware date command");
                    Some("Nov 14 2025#".to_string())
                }
                "GVN" => {
                    debug!("Received get firmware version command");
                    Some("01.0#".to_string())
                }
                "GVP" => {
                    debug!("Received get product command");
                    Some("Lx200Server#".to_string())
                }
                "GVT" => {
                    debug!("Received get firmware time command");
                    Some("23:00:00#".to_string())
                }
                "GW" => {
                    debug!("Received get status command");
                    Some("AT1".to_string())
                }
                "Gg" => {
                    debug!("Received get longitude command");
                    Some(self.get_longitude())
                }
                "Gt" => {
                    debug!("Received get latitude command");
                    Some(self.get_latitude())
                }
                "MS" => {
                    debug!("Received slew to object command");
                    Some(self.slew())
                }
                "Me" | "Mn" | "Ms" | "Mw" => {
                    debug!("Received movement command");
                    None
                }
                "Q" => {
                    debug!("Received abort command");
                    self.abort();
                    None
                }
                "Qe" | "Qn" | "Qs" | "Qw" => {
                    debug!("Received stop movement command");
                    None
                }
                "RS" => {
                    debug!("Received set rate to slew command");
                    None
                }
                "SC" => {
                    debug!("Received set date command: {}", in_data);
                    Some(self.set_date(in_data))
                }
                "SG" => {
                    debug!("Received set hours to UTC command: {}", in_data);
                    Some(self.set_hours_to_utc(in_data))
                }
                "SL" => {
                    debug!("Received set time command: {}", in_data);
                    Some(self.set_time(in_data))
                }
                "Sd" => {
                    debug!("Received set declination command: {}", in_data);
                    Some(self.set_target_dec(in_data))
                }
                "Sg" => {
                    debug!("Received set longitude command: {}", in_data);
                    Some(self.set_longitude(in_data))
                }
                "Sr" => {
                    debug!("Received set ra command: {}", in_data);
                    Some(self.set_target_ra(in_data))
                }
                "St" => {
                    debug!("Received set latitude command: {}", in_data);
                    Some(self.set_latitude(in_data))
                }
                "Sw" => {
                    debug!("Received set max slew rate command: {}", in_data);
                    Some(Self::get_success())
                }
                "U" => {
                    debug!("Received precision toggle command");
                    None
                }
                _ => {
                    warn!("Unknown command: {}", in_data);
                    None
                }
            }
        } else {
            warn!("Malformed input: {}", in_data);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use chrono::TimeZone;

    use super::*;

    async fn setup_controller() -> (Lx200Controller, Arc<SharedPosition>) {
        let shared_position = Arc::new(SharedPosition::default());
        let timescale = Arc::new(Timescale::default());
        let controller = Lx200Controller::new(shared_position.clone(), timescale);
        (controller, shared_position)
    }

    // --- Utility Function Tests ---

    fn assert_approx_eq(x: f64, y: f64) {
        assert_abs_diff_eq!(x, y, epsilon = 0.0001);
    }

    #[test]
    fn test_extract_command() {
        assert_eq!(
            Lx200Controller::extract_command(":GR#").as_deref(),
            Some("GR")
        );
        assert_eq!(
            Lx200Controller::extract_command(":RS#:GR#").as_deref(),
            Some("RS")
        );
        assert_eq!(
            Lx200Controller::extract_command(":Sd+00*00:00#").as_deref(),
            Some("Sd")
        );
        assert_eq!(
            Lx200Controller::extract_command(":Sr00:00:00#").as_deref(),
            Some("Sr")
        );
        // Invalid cases - commands start with : and contain letters
        assert_eq!(Lx200Controller::extract_command(":123#"), None);
        assert_eq!(Lx200Controller::extract_command(":#"), None);
        assert_eq!(Lx200Controller::extract_command("GR#"), None);
    }

    #[test]
    fn test_to_dms() {
        assert_eq!(Lx200Controller::to_dms(0.0), (0, 0, 0));
        assert_eq!(Lx200Controller::to_dms(1.5), (1, 30, 0));
        assert_eq!(Lx200Controller::to_dms(-10.5083), (-10, 30, 30));
        assert_eq!(Lx200Controller::to_dms(23.99972), (23, 59, 59));
        // Ensure 24 degrees and -24 degrees are preserved and not wrapped to 0
        assert_eq!(Lx200Controller::to_dms(24.0), (24, 0, 0));
        assert_eq!(Lx200Controller::to_dms(24.5), (24, 30, 0));
        assert_eq!(Lx200Controller::to_dms(-24.5), (-24, 30, 0));
        assert_eq!(Lx200Controller::to_dms(89.99972), (89, 59, 59));
    }

    #[test]
    fn test_to_hms() {
        assert_eq!(Lx200Controller::to_hms(0.0), (0, 0, 0));
        assert_eq!(Lx200Controller::to_hms(1.5), (1, 30, 0));
        assert_eq!(Lx200Controller::to_hms(23.99972), (23, 59, 59));
        // Floating point math is hard
        assert_eq!(Lx200Controller::to_hms(10.1), (10, 6, 0));
        // Make sure we dont end up with 60 minutes or seconds
        assert_eq!(Lx200Controller::to_hms(23.999859), (23, 59, 59));
        // Checking 2 possible values due to floating point imprecision
        let v = Lx200Controller::to_hms(23.999861);
        assert!(v == (23, 59, 59) || v == (0, 0, 0), "Incorrect: {:?}", v);
        // Ensure 24 hours wraps to 0 hours
        assert_eq!(Lx200Controller::to_hms(23.999862), (0, 0, 0));
        assert_eq!(Lx200Controller::to_hms(24.0), (0, 0, 0));
    }

    #[test]
    fn test_parse_coordinates() {
        assert_approx_eq(
            Lx200Controller::parse_coordinates("01", "30", "00").unwrap(),
            1.5,
        );
        assert_approx_eq(
            Lx200Controller::parse_coordinates("10", "30", "30").unwrap(),
            10.5083,
        );
        assert_approx_eq(
            Lx200Controller::parse_coordinates("-15", "30", "45").unwrap(),
            -15.5125,
        );
        assert_approx_eq(
            Lx200Controller::parse_coordinates("-00", "30", "00").unwrap(),
            -0.5,
        );
        assert_approx_eq(
            Lx200Controller::parse_coordinates("+00", "30", "00").unwrap(),
            0.5,
        );
        // Invalid
        assert_eq!(Lx200Controller::parse_coordinates("xx", "30", "00"), None);
        assert_eq!(Lx200Controller::parse_coordinates("01", "xx", "00"), None);
        assert_eq!(Lx200Controller::parse_coordinates("01", "30", "xx"), None);
    }

    #[test]
    fn test_parse_location() {
        assert_eq!(Lx200Controller::parse_location("01", "30"), Some(1.5));
        assert_approx_eq(
            Lx200Controller::parse_location("+37", "46").unwrap(),
            37.7667,
        );
        assert_approx_eq(Lx200Controller::parse_location("-90", "30").unwrap(), -90.5);
        assert_eq!(Lx200Controller::parse_location("a0", "00"), None);
    }

    // --- Get RA/Dec Command Tests ---

    #[tokio::test]
    async fn test_get_ra_and_dec() {
        let (mut controller, position_arc) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;

        let ra_j2000 = 1.5 * 15.0f64;
        let dec_j2000 = 30.5f64;

        // Set position in a block to release the lock at the end
        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (ra_j2000, dec_j2000);
        }

        let result_ra = controller.process_input(b":GR#");
        assert_eq!(result_ra.as_deref(), Some("01:30:00#"));

        let result_dec = controller.process_input(b":GD#");
        assert_eq!(result_dec.as_deref(), Some("+30*30'00#"));
    }

    #[tokio::test]
    async fn test_get_dec_24_degrees() {
        let (mut controller, position_arc) = setup_controller().await;
        controller.jnow_epoch = 2000.0;

        // Verify that +24° and -24° declination are not wrapped to 0
        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (0.0, 24.5);
        }
        assert_eq!(
            controller.process_input(b":GD#").as_deref(),
            Some("+24*30'00#")
        );

        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (0.0, -24.25);
        }
        assert_eq!(
            controller.process_input(b":GD#").as_deref(),
            Some("-24*15'00#")
        );

        // Verify that negative zero degrees (e.g. -0.5°) is formatted as -00*30'00#
        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (0.0, -0.5);
        }
        assert_eq!(
            controller.process_input(b":GD#").as_deref(),
            Some("-00*30'00#")
        );
    }

    #[test]
    fn test_precess_coordinates_pole() {
        let ts = Timescale::default();
        // At exactly north celestial pole (dec = 90.0) and south celestial pole (dec = -90.0)
        let (ra_north, dec_north) = precess_coordinates(0.0, 90.0, 2000.0, 2026.5, &ts);
        assert!(!ra_north.is_nan());
        assert!(!dec_north.is_nan());
        assert!(dec_north <= 90.0 && dec_north > 89.0);

        // Round-trip back to J2000
        let (_, dec_north_back) = precess_coordinates(ra_north, dec_north, 2026.5, 2000.0, &ts);
        assert_approx_eq(dec_north_back, 90.0);

        let (ra_south, dec_south) = precess_coordinates(0.0, -90.0, 2000.0, 2026.5, &ts);
        assert!(!ra_south.is_nan());
        assert!(!dec_south.is_nan());
        assert!(dec_south >= -90.0 && dec_south < -89.0);

        let (_, dec_south_back) = precess_coordinates(ra_south, dec_south, 2026.5, 2000.0, &ts);
        assert_approx_eq(dec_south_back, -90.0);
    }

    // --- Sync/Slew Flow Tests ---

    #[tokio::test]
    async fn test_set_ra_dec_slew_abort() {
        let (mut controller, position_arc) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;

        let set_ra = controller.process_input(b":Sr10:30:00#");
        assert_eq!(set_ra.as_deref(), Some("1"));
        assert_approx_eq(controller.target_ra.unwrap(), 157.5);

        let set_dec = controller.process_input(b":Sd-15*30:00#");
        assert_eq!(set_dec.as_deref(), Some("1"));
        assert_approx_eq(controller.target_dec.unwrap(), -15.5);

        let slew_result = controller.process_input(b":MS#");
        // 0 is success for slew
        assert_eq!(slew_result.as_deref(), Some("0"));

        // Check shared position state
        {
            let locked_position = &position_arc;
            assert_approx_eq(
                locked_position
                    .target_ra
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .unwrap(),
                157.5,
            );
            assert_approx_eq(
                locked_position
                    .target_dec
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .unwrap(),
                -15.5,
            );
            assert_eq!(
                locked_position.target_op.load(Ordering::Relaxed),
                Some(TargetOp::Slew)
            );
        }

        let abort = controller.process_input(b":Q#");
        assert_eq!(abort, None);

        {
            let locked_position = &position_arc;
            assert_eq!(
                locked_position.target_op.load(Ordering::Relaxed),
                Some(TargetOp::Abort)
            );
        }

        // Slew should fail if no target
        let slew_fail_result = controller.process_input(b":MS#");
        assert_eq!(slew_fail_result.as_deref(), Some("1No object#"));
    }

    #[tokio::test]
    async fn test_set_ra_dec_sync() {
        let (mut controller, position_arc) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;

        // Even with no target we should still return canned result
        let mut sync = controller.process_input(b":CM#");
        assert_eq!(sync.as_deref(), Some(" M31 EX GAL MAG 3.5 SZ178.0'#"));

        controller.process_input(b":Sr01:00:00#");
        controller.process_input(b":Sd+20*00:00#");

        sync = controller.process_input(b":CM#");
        assert_eq!(sync.as_deref(), Some(" M31 EX GAL MAG 3.5 SZ178.0'#"));

        let locked_position = &position_arc;
        assert_approx_eq(
            locked_position
                .target_ra
                .load(std::sync::atomic::Ordering::Relaxed)
                .unwrap(),
            15.0,
        );
        assert_approx_eq(
            locked_position
                .target_dec
                .load(std::sync::atomic::Ordering::Relaxed)
                .unwrap(),
            20.0,
        );
        assert_eq!(
            locked_position.target_op.load(Ordering::Relaxed),
            Some(TargetOp::Sync)
        );
    }

    // --- Location and Date Tests ---
    #[tokio::test]
    async fn test_set_get_location() {
        let (mut controller, position_arc) = setup_controller().await;

        let set_lat_n = controller.process_input(b":St+37:46#");
        assert_eq!(set_lat_n.as_deref(), Some("1"));
        assert_eq!(controller.latitude, "+37:46");
        let lat_n = position_arc
            .site_latitude
            .load(std::sync::atomic::Ordering::Relaxed)
            .unwrap();
        assert_approx_eq(lat_n, 37.7667);

        let set_lat_s = controller.process_input(b":St-37:46#");
        assert_eq!(set_lat_s.as_deref(), Some("1"));
        assert_eq!(controller.latitude, "-37:46");
        let lat_s = position_arc
            .site_latitude
            .load(std::sync::atomic::Ordering::Relaxed)
            .unwrap();
        assert_approx_eq(lat_s, -37.7667);

        // Less than 180 is West for longitude
        let set_lon_w = controller.process_input(b":Sg122:25#");
        assert_eq!(set_lon_w.as_deref(), Some("1"));
        assert_eq!(controller.longitude, "122:25");
        let lon_w = position_arc
            .site_longitude
            .load(std::sync::atomic::Ordering::Relaxed)
            .unwrap();
        assert_approx_eq(lon_w, -122.4167);

        // Longitude values are > 180 for East
        let set_lon_e = controller.process_input(b":Sg300:00#");
        assert_eq!(set_lon_e.as_deref(), Some("1"));
        assert_eq!(controller.longitude, "300:00");
        let lon_e = position_arc
            .site_longitude
            .load(std::sync::atomic::Ordering::Relaxed)
            .unwrap();
        // 360 - 300 = 60.0
        assert_approx_eq(lon_e, 60.0);

        let get_lat_result = controller.process_input(b":Gt#");
        assert_eq!(get_lat_result.as_deref(), Some("-37:46#"));
        let get_lon_result = controller.process_input(b":Gg#");
        assert_eq!(get_lon_result.as_deref(), Some("300:00#"));
    }

    #[tokio::test]
    async fn test_set_get_date_time_timezone() {
        let (mut controller, position_arc) = setup_controller().await;

        // Since LX200 protocol involves passing hours to UTC, flip the sign
        let set_time_to_utc = controller.process_input(b":SG+08.0#");
        assert_eq!(set_time_to_utc.as_deref(), Some("1"));
        assert_eq!(controller.timezone, Some("-0800".to_string()));

        let set_time = controller.process_input(b":SL10:30:00#");
        assert_eq!(set_time.as_deref(), Some("1"));
        assert_eq!(controller.time, Some("10:30:00".to_string()));

        let set_date = controller.process_input(b":SC11/15/25#");
        assert_eq!(set_date.as_deref(), Some("1Updating Planetary Data# #"));

        // Pending time and timezone should be consumed
        assert!(controller.timezone.is_none());
        assert!(controller.time.is_none());

        // Check the controllers time
        let expected_dt = FixedOffset::west_opt(8 * 3600)
            .unwrap()
            .with_ymd_and_hms(2025, 11, 15, 10, 30, 0)
            .unwrap();
        assert_eq!(controller.datetime, expected_dt);

        // Check the SharedPositions time
        {
            let locked_position = &position_arc;
            assert_eq!(
                locked_position
                    .site_date_ms
                    .load(std::sync::atomic::Ordering::Relaxed),
                Some(expected_dt.timestamp_millis())
            );
        }

        assert_eq!(
            controller.process_input(b":GL#").as_deref(),
            Some("10:30:00#")
        );
        assert_eq!(
            controller.process_input(b":GC#").as_deref(),
            Some("11/15/25#")
        );
        // Sign flip here as well to match the LX200 protocol
        assert_eq!(controller.process_input(b":GG#").as_deref(), Some("+08.0#"));
    }

    // --- Tests for Remaining Get Commands ---

    #[tokio::test]
    async fn test_canned_get_commands() {
        let (mut controller, _) = setup_controller().await;
        // Firmware date should be something like "Nov 14 2025#"
        assert_eq!(controller.process_input(b":GVD#").unwrap().len(), 12);
        // Firmware version should be something like "01.0#"
        assert_eq!(controller.process_input(b":GVN#").unwrap().len(), 5);
        // Model shouldnt change
        assert_eq!(
            controller.process_input(b":GVP#").as_deref(),
            Some("Lx200Server#")
        );
        // Firmware time should be something like "23:00:00#"
        assert_eq!(controller.process_input(b":GVT#").unwrap().len(), 9);
        // Status command indicates A for Alt-Az, T for tracking state, and 1
        // for 1-star aligned
        assert_eq!(controller.process_input(b":GW#").as_deref(), Some("AT1"));
    }

    // --- Special Case Tests ---

    #[tokio::test]
    async fn test_get_distance_bars() {
        let (mut controller, position_arc) = setup_controller().await;

        // Set position in a block to release the lock at the end
        {
            let locked_position = &position_arc;
            locked_position
                .target_op
                .store(None, std::sync::atomic::Ordering::Relaxed);
        }
        assert_eq!(controller.process_input(b":D#").as_deref(), Some("#"));

        // Set position in a block to release the lock at the end
        {
            let locked_position = &position_arc;
            locked_position
                .is_slewing
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        assert_eq!(controller.process_input(b":D#").as_deref(), Some("\x7f#"));
    }

    #[tokio::test]
    async fn test_handle_connection_ack() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (controller, _) = setup_controller().await;
        let controller_arc = Arc::new(RwLock::new(controller));
        let (client, server) = tokio::io::duplex(1024);
        let (server_read, server_write) = tokio::io::split(server);
        let (mut client_read, mut client_write) = tokio::io::split(client);

        let server_handle = tokio::spawn(async move {
            let is_running = Arc::new(std::sync::atomic::AtomicBool::new(true));
            Lx200Controller::handle_connection(
                controller_arc.clone(),
                server_read,
                server_write,
                is_running,
            )
            .await;
            controller_arc
        });

        client_write.write_all(b"\x06").await.unwrap();

        let mut buf = [0; 64];
        let len = client_read.read(&mut buf).await.unwrap();
        assert_eq!(&buf[..len], b"A");

        // Shut down the client write half so the server sees EOF and exits
        client_write.shutdown().await.unwrap();

        let controller_res = server_handle.await.unwrap();
        assert!(controller_res.read().unwrap().is_stellarium);
    }

    #[tokio::test]
    async fn test_process_input_leading_hash() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (mut controller, _) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;
        let controller_arc = Arc::new(RwLock::new(controller));

        let (client, server) = tokio::io::duplex(1024);
        let (server_read, server_write) = tokio::io::split(server);
        let (mut client_read, mut client_write) = tokio::io::split(client);

        let server_handle = tokio::spawn(async move {
            let is_running = Arc::new(std::sync::atomic::AtomicBool::new(true));
            Lx200Controller::handle_connection(
                controller_arc,
                server_read,
                server_write,
                is_running,
            )
            .await;
        });

        // Stellarium sends a leading #
        client_write.write_all(b"#:GR#").await.unwrap();

        let mut buf = [0; 64];
        let len = client_read.read(&mut buf).await.unwrap();
        assert_eq!(&buf[..len], b"00:00:00#");

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_process_input_fragmented_command() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (mut controller, _) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;
        let controller_arc = Arc::new(RwLock::new(controller));

        let (client, server) = tokio::io::duplex(1024);
        let (server_read, server_write) = tokio::io::split(server);
        let (mut client_read, mut client_write) = tokio::io::split(client);

        let server_handle = tokio::spawn(async move {
            let is_running = Arc::new(std::sync::atomic::AtomicBool::new(true));
            Lx200Controller::handle_connection(
                controller_arc,
                server_read,
                server_write,
                is_running,
            )
            .await;
        });

        // Send the first fragment of the command
        client_write.write_all(b"#:G").await.unwrap();

        // Yield execution to give the server task a chance to process the first
        // fragment
        tokio::task::yield_now().await;

        let mut buf = [0; 64];
        // Verify that no data is returned yet
        {
            let mut read_fut = std::pin::pin!(client_read.read(&mut buf));
            let is_pending = std::future::poll_fn(|cx| {
                std::task::Poll::Ready(
                    std::future::Future::poll(read_fut.as_mut(), cx).is_pending(),
                )
            })
            .await;
            assert!(is_pending);
        } // Drop read_fut to allow reading again and checking the buffer

        assert_eq!(buf, [0; 64]);

        // Send the rest of the command
        client_write.write_all(b"R#").await.unwrap();
        let len = client_read.read(&mut buf).await.unwrap();
        assert_eq!(&buf[..len], b"00:00:00#");

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_process_input_multiple_commands() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (mut controller, position_arc) = setup_controller().await;
        // Set epoch to J2000 for no change
        controller.jnow_epoch = 2000.0;
        let controller_arc = Arc::new(RwLock::new(controller));

        // Set position in a block to release the lock at the end
        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (0.0, 0.0);
        }

        let (client, server) = tokio::io::duplex(1024);
        let (server_read, server_write) = tokio::io::split(server);
        let (mut client_read, mut client_write) = tokio::io::split(client);

        let server_handle = tokio::spawn(async move {
            let is_running = Arc::new(std::sync::atomic::AtomicBool::new(true));
            Lx200Controller::handle_connection(
                controller_arc,
                server_read,
                server_write,
                is_running,
            )
            .await;
        });

        // SkySafari in Bluetooth mode sets slew rate and gets RA together
        client_write.write_all(b":RS#:GR#").await.unwrap();
        let mut buf = [0; 64];
        let mut len = client_read.read(&mut buf).await.unwrap();
        assert_eq!(&buf[..len], b"00:00:00#");

        // Make sure 2 commands that need responses get a concatenated response
        client_write.write_all(b":GR#:GD#").await.unwrap();
        buf = [0; 64];
        len = client_read.read(&mut buf).await.unwrap();
        assert_eq!(&buf[..len], b"00:00:00#+00*00'00#");

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_stellarium_mode_no_precess() {
        let (mut controller, position_arc) = setup_controller().await;
        controller.jnow_epoch = 2026.0;
        // Toggle is_stellarium directly as the ack command is tested separately
        controller.is_stellarium = true;

        // Use 10h RA (150 degrees) and +45d Dec
        let internal_ra = 150.0f64;
        let internal_dec = 45.0f64;
        // Set position in a block to release the lock at the end
        {
            let locked_position = &position_arc;
            *locked_position.telescope_position.write().unwrap() = (internal_ra, internal_dec);
        }

        // Ensure no precessing for telescope position
        let ra_result = controller.process_input(b":GR#");
        assert_eq!(ra_result.as_deref(), Some("10:00:00#"));
        let dec_result = controller.process_input(b":GD#");
        assert_eq!(dec_result.as_deref(), Some("+45*00'00#"));

        // Target: 20h RA (300 degrees), -30d Dec
        let set_ra_res = controller.process_input(b":Sr20:00:00#");
        assert_eq!(set_ra_res.as_deref(), Some("1"));
        let set_dec_res = controller.process_input(b":Sd-30*00:00#");
        assert_eq!(set_dec_res.as_deref(), Some("1"));
        let slew_res = controller.process_input(b":MS#");
        assert_eq!(slew_res.as_deref(), Some("0"));

        // Check the SharedPositions time
        // Ensure no precessing for target
        {
            let locked_position = &position_arc;
            assert_eq!(
                locked_position
                    .target_op
                    .load(std::sync::atomic::Ordering::Relaxed),
                Some(TargetOp::Slew)
            );
            assert_approx_eq(
                locked_position
                    .target_ra
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .unwrap(),
                300.0,
            );
            assert_approx_eq(
                locked_position
                    .target_dec
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .unwrap(),
                -30.0,
            );
        }
    }
}
