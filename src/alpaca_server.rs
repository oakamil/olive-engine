// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

use std::error::Error;
use std::io::Error as IoError;
use std::net::{Ipv6Addr, SocketAddr, TcpStream as StdTcpStream, UdpSocket as StdUdpSocket};
use std::os::fd::OwnedFd;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, AtomicU32, Ordering},
};
use std::time::Duration;

use axum::{
    Json, Router,
    body::Body,
    extract::{Form, Path, Query, State, rejection::FormRejection},
    http::{
        HeaderMap, StatusCode, Uri,
        header::{CONTENT_LENGTH, TRANSFER_ENCODING},
    },
    response::{IntoResponse, Response},
    routing::get,
};
use chrono::{SecondsFormat, Utc};
use hyper::{Request as HyperRequest, body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::TokioIo;
use log::{debug, error, info};
use serde::Serialize;
use socket2::{Domain, Protocol, SockAddr, Socket, Type};
use starfield::time::Timescale;
use tokio::{
    net::{TcpListener, TcpStream, UdpSocket},
    sync::{Mutex, mpsc::Receiver},
    task::JoinSet,
    time::timeout,
};
use tower::ServiceExt;

use crate::engine::{EngineStateData, resolve_site_location};
use crate::telescope_server::{AtomicOptionF64, SharedPosition, TargetOp};

const ALPACA_PORT: u16 = 11111;
const DISCOVERY_PORT: u16 = 32227;
const ALPACA_MCAST_V6: Ipv6Addr = Ipv6Addr::new(0xff12, 0, 0, 0, 0, 0, 0x00a1, 0x9aca);
pub(crate) const OLIVE_ALPACA_UNIQUE_ID: &str = "7B228B0A-5A0D-48E0-8025-E93C355EBE28";

const ERR_NOT_IMPLEMENTED: i32 = 1024;
const ERR_INVALID_VALUE: i32 = 1025;
const ERR_VALUE_NOT_SET: i32 = 1026;
const ERR_ACTION_NOT_IMPLEMENTED: i32 = 1036;

static SERVER_TX: AtomicU32 = AtomicU32::new(1);

fn next_server_tx() -> u32 {
    SERVER_TX.fetch_add(1, Ordering::Relaxed)
}

fn wrap_hours(hours: f64) -> f64 {
    let wrapped = hours.rem_euclid(24.0);
    if wrapped >= 24.0 { 0.0 } else { wrapped }
}

fn bad_request(msg: &'static str) -> Response {
    (StatusCode::BAD_REQUEST, msg).into_response()
}

/// ASCOM Alpaca telescope driver server.
///
/// Implements:
/// - ASCOM Alpaca Discovery Protocol on UDP port 32227.
/// - ASCOM Alpaca Telescope v1 REST API on HTTP port 11111 (`/api/v1/telescope/0/...`).
#[derive(Clone)]
pub struct AlpacaServer {
    shared_position: Arc<SharedPosition>,
    engine_state: Arc<RwLock<EngineStateData>>,
    timescale: Arc<Timescale>,
    is_running: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    target_ra: Arc<AtomicOptionF64>,
    target_dec: Arc<AtomicOptionF64>,
    fd_receiver: Arc<Mutex<Option<Receiver<OwnedFd>>>>,
}

impl AlpacaServer {
    /// Creates a new ASCOM Alpaca server instance.
    pub fn new(
        shared_position: Arc<SharedPosition>,
        engine_state: Arc<RwLock<EngineStateData>>,
        timescale: Arc<Timescale>,
        is_running: Arc<AtomicBool>,
        fd_receiver: Option<Receiver<OwnedFd>>,
    ) -> Self {
        Self {
            shared_position,
            engine_state,
            timescale,
            is_running,
            connected: Arc::new(AtomicBool::new(true)),
            target_ra: Arc::new(AtomicOptionF64::new(None)),
            target_dec: Arc::new(AtomicOptionF64::new(None)),
            fd_receiver: Arc::new(Mutex::new(fd_receiver)),
        }
    }

    fn router(&self) -> Router {
        Router::new()
            .route("/management/*path", get(management_handler))
            .route(
                "/api/v1/:dtype/:dnum/:method",
                get(handle_get).put(handle_put),
            )
            .fallback(|uri: Uri| async move {
                let lower = uri.path().to_ascii_lowercase();
                if lower.starts_with("/api/") || lower.starts_with("/management/") {
                    (
                        StatusCode::BAD_REQUEST,
                        format!("Invalid Alpaca path: {}", uri),
                    )
                } else {
                    debug!("Alpaca REST API 404 Not Found: {}", uri);
                    (StatusCode::NOT_FOUND, format!("No route for {}", uri))
                }
            })
            .with_state(self.clone())
    }

    fn spawn_http_connection(tasks: &mut JoinSet<()>, app: &Router, stream: TcpStream) {
        while tasks.try_join_next().is_some() {}
        let io = TokioIo::new(stream);
        let app_clone = app.clone();
        tasks.spawn(async move {
            let hyper_service = service_fn(move |req: HyperRequest<Incoming>| {
                debug!("Alpaca HTTP Request: {} {}", req.method(), req.uri());
                let req = req.map(Body::new);
                app_clone.clone().oneshot(req)
            });
            if let Err(err) = http1::Builder::new()
                .serve_connection(io, hyper_service)
                .await
            {
                error!("Alpaca serve_connection error: {}", err);
            }
        });
    }

    /// Spawns the UDP discovery listener and HTTP REST server (aborted together on drop).
    pub async fn serve_requests(&self) -> Result<(), Box<dyn Error + 'static>> {
        let mut tasks = JoinSet::new();
        let discovery_running = self.is_running.clone();
        tasks.spawn(async move {
            if let Err(e) = run_discovery_server(discovery_running).await {
                error!("Alpaca discovery server error: {}", e);
            }
        });

        let app = self.router();
        let fd_receiver_opt = self.fd_receiver.lock().await.take();

        if let Some(mut rx) = fd_receiver_opt {
            debug!("Running Alpaca REST API via Kotlin FDs");
            while let Some(fd) = rx.recv().await {
                let std_stream = StdTcpStream::from(fd);
                if let Err(e) = std_stream.set_nonblocking(true) {
                    error!("Failed to set FD nonblocking: {}", e);
                    continue;
                }
                if let Ok(stream) = TcpStream::from_std(std_stream) {
                    Self::spawn_http_connection(&mut tasks, &app, stream);
                }
            }
            while tasks.join_next().await.is_some() {}
        } else {
            let listener = bind_dual_stack_tcp(ALPACA_PORT)?;
            info!(
                "Running Alpaca REST API on: {:?}",
                listener.local_addr().ok()
            );
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => Self::spawn_http_connection(&mut tasks, &app, stream),
                    Err(e) => error!("Alpaca accept error: {}", e),
                }
            }
        }

        Ok(())
    }

    fn site_location(&self) -> (Option<f64>, Option<f64>) {
        if let Ok(state) = self.engine_state.read() {
            resolve_site_location(&state, &self.shared_position)
        } else {
            (
                self.shared_position.site_latitude.load(Ordering::Relaxed),
                self.shared_position.site_longitude.load(Ordering::Relaxed),
            )
        }
    }

    fn dispatch_target_op(&self, ra_deg: f64, dec_deg: f64, op: TargetOp) {
        self.shared_position
            .target_ra
            .store(Some(ra_deg), Ordering::Relaxed);
        self.shared_position
            .target_dec
            .store(Some(dec_deg), Ordering::Relaxed);
        self.shared_position
            .target_op
            .store(Some(op), Ordering::Release);
    }
}

fn bind_dual_stack_tcp(port: u16) -> Result<TcpListener, IoError> {
    let bind_v6 = || -> Result<TcpListener, IoError> {
        let sock = Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP))?;
        sock.set_reuse_address(true)?;
        sock.set_only_v6(false)?;
        sock.bind(&SockAddr::from(SocketAddr::from((
            Ipv6Addr::UNSPECIFIED,
            port,
        ))))?;
        sock.listen(128)?;
        sock.set_nonblocking(true)?;
        TcpListener::from_std(sock.into())
    };
    bind_v6().or_else(|_| {
        let sock = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
        sock.set_reuse_address(true)?;
        sock.bind(&SockAddr::from(SocketAddr::from(([0, 0, 0, 0], port))))?;
        sock.listen(128)?;
        sock.set_nonblocking(true)?;
        TcpListener::from_std(sock.into())
    })
}

fn bind_discovery_udp(port: u16) -> Result<UdpSocket, IoError> {
    let bind_v6 = || -> Result<UdpSocket, IoError> {
        let sock = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
        sock.set_reuse_address(true)?;
        sock.set_broadcast(true)?;
        sock.set_only_v6(false)?;
        sock.bind(&SockAddr::from(SocketAddr::from((
            Ipv6Addr::UNSPECIFIED,
            port,
        ))))?;
        let _ = sock.join_multicast_v6(&ALPACA_MCAST_V6, 0);
        sock.set_nonblocking(true)?;
        let std_sock: StdUdpSocket = sock.into();
        UdpSocket::from_std(std_sock)
    };
    bind_v6().or_else(|_| {
        let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        sock.set_reuse_address(true)?;
        sock.set_broadcast(true)?;
        sock.bind(&SockAddr::from(SocketAddr::from(([0, 0, 0, 0], port))))?;
        sock.set_nonblocking(true)?;
        let std_sock: StdUdpSocket = sock.into();
        UdpSocket::from_std(std_sock)
    })
}

async fn run_discovery_server(is_running: Arc<AtomicBool>) -> Result<(), Box<dyn Error + 'static>> {
    let socket = bind_discovery_udp(DISCOVERY_PORT)?;
    info!(
        "Running Alpaca Discovery Server on UDP port {}",
        DISCOVERY_PORT
    );

    let mut buf = [0u8; 1024];

    loop {
        if !is_running.load(Ordering::Relaxed) {
            break;
        }

        match timeout(Duration::from_secs(1), socket.recv_from(&mut buf)).await {
            Ok(Ok((len, addr))) => {
                let msg = String::from_utf8_lossy(&buf[..len]);
                debug!("Alpaca UDP Discovery Received: {} from {}", msg, addr);
                if msg.to_lowercase().contains("alpacadiscovery1") {
                    let response = format!("{{\"AlpacaPort\": {}}}", ALPACA_PORT);
                    if let Err(e) = socket.send_to(response.as_bytes(), addr).await {
                        error!("Failed to send Alpaca discovery response: {}", e);
                    }
                }
            }
            Ok(Err(e)) => {
                error!("Alpaca discovery recv error: {}", e);
            }
            Err(_) => {}
        }
    }

    Ok(())
}

#[derive(Serialize)]
struct AlpacaResponse<T> {
    #[serde(rename = "ClientTransactionID")]
    client_transaction_id: u32,
    #[serde(rename = "ServerTransactionID")]
    server_transaction_id: u32,
    #[serde(rename = "ErrorNumber")]
    error_number: i32,
    #[serde(rename = "ErrorMessage")]
    error_message: String,
    #[serde(rename = "Value", skip_serializing_if = "Option::is_none")]
    value: Option<T>,
}

impl<T> AlpacaResponse<T> {
    fn success(client_transaction_id: u32, value: Option<T>) -> Self {
        Self {
            client_transaction_id,
            server_transaction_id: next_server_tx(),
            error_number: 0,
            error_message: String::new(),
            value,
        }
    }

    fn error(client_transaction_id: u32, error_number: i32, msg: &str) -> Self {
        Self {
            client_transaction_id,
            server_transaction_id: next_server_tx(),
            error_number,
            error_message: msg.to_string(),
            value: None,
        }
    }
}

fn alpaca_ok<T: Serialize>(client_tx: u32, value: T) -> Response {
    Json(AlpacaResponse::success(client_tx, Some(value))).into_response()
}

fn alpaca_ok_empty(client_tx: u32) -> Response {
    Json(AlpacaResponse::<()>::success(client_tx, None)).into_response()
}

fn alpaca_err(client_tx: u32, code: i32, msg: &str) -> Response {
    Json(AlpacaResponse::<()>::error(client_tx, code, msg)).into_response()
}

fn find_ci<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn find_exact<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn parse_client_tx(pairs: &[(String, String)], case_sensitive: bool) -> Result<u32, &'static str> {
    let lookup = if case_sensitive { find_exact } else { find_ci };
    if let Some(v) = lookup(pairs, "ClientID") {
        v.parse::<u32>().map_err(|_| "Invalid ClientID")?;
    }
    match lookup(pairs, "ClientTransactionID") {
        Some(v) => v.parse::<u32>().map_err(|_| "Invalid ClientTransactionID"),
        None => Ok(0),
    }
}

fn parse_alpaca_bool(s: &str) -> Option<bool> {
    if s.eq_ignore_ascii_case("true") {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_f64_exact(pairs: &[(String, String)], key: &str) -> Result<f64, &'static str> {
    find_exact(pairs, key)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .ok_or("Missing or invalid numeric parameter")
}

#[derive(Serialize)]
struct ServerDescription {
    #[serde(rename = "ServerName")]
    server_name: String,
    #[serde(rename = "Manufacturer")]
    manufacturer: String,
    #[serde(rename = "ManufacturerVersion")]
    manufacturer_version: String,
    #[serde(rename = "Location")]
    location: String,
}

#[derive(Serialize)]
struct Device {
    #[serde(rename = "DeviceName")]
    device_name: String,
    #[serde(rename = "DeviceType")]
    device_type: String,
    #[serde(rename = "DeviceNumber")]
    device_number: u32,
    #[serde(rename = "UniqueID")]
    unique_id: String,
}

async fn management_handler(
    Path(path): Path<String>,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Response {
    let client_tx = match parse_client_tx(&pairs, false) {
        Ok(id) => id,
        Err(msg) => return bad_request(msg),
    };
    match path.as_str() {
        "apiversions" => alpaca_ok(client_tx, vec![1]),
        "v1/description" => alpaca_ok(
            client_tx,
            ServerDescription {
                server_name: "Olive".to_string(),
                manufacturer: "Omair Kamil".to_string(),
                manufacturer_version: "1.0".to_string(),
                location: "Unknown".to_string(),
            },
        ),
        "v1/configureddevices" => alpaca_ok(
            client_tx,
            vec![Device {
                device_name: "Olive".to_string(),
                device_type: "Telescope".to_string(),
                device_number: 0,
                unique_id: OLIVE_ALPACA_UNIQUE_ID.to_string(),
            }],
        ),
        _ => bad_request("Invalid management path"),
    }
}

#[derive(Clone, Copy)]
pub enum AlignmentMode {
    AltAz = 0,
    Polar = 1,
    GermanPolar = 2,
}

#[derive(Clone, Copy)]
pub enum EquatorialSystem {
    Other = 0,
    Topocentric = 1,
    J2000 = 2,
}

async fn handle_get(
    State(server): State<AlpacaServer>,
    Path((dtype, dnum, method)): Path<(String, String, String)>,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Response {
    if dtype != "telescope" || dnum != "0" {
        return bad_request("Invalid device type or number");
    }
    let client_tx = match parse_client_tx(&pairs, false) {
        Ok(id) => id,
        Err(msg) => return bad_request(msg),
    };

    match method.as_str() {
        "connected" => alpaca_ok(client_tx, server.connected.load(Ordering::Relaxed)),
        "name" => alpaca_ok(client_tx, "Olive"),
        "description" => alpaca_ok(client_tx, "Olive Telescope Server"),
        "driverinfo" => alpaca_ok(client_tx, "Olive Engine"),
        "driverversion" => alpaca_ok(client_tx, "1.0"),
        "interfaceversion" => alpaca_ok(client_tx, 3),
        "supportedactions" => alpaca_ok(client_tx, Vec::<String>::new()),
        "equatorialsystem" => alpaca_ok(client_tx, EquatorialSystem::J2000 as i32),
        "alignmentmode" => alpaca_ok(client_tx, AlignmentMode::Polar as i32),
        "canslewasync" | "cansync" | "tracking" => alpaca_ok(client_tx, true),
        "athome"
        | "atpark"
        | "canfindhome"
        | "canpark"
        | "canpulseguide"
        | "cansetdeclinationrate"
        | "cansetguiderates"
        | "cansetpark"
        | "cansetpierside"
        | "cansetrightascensionrate"
        | "cansettracking"
        | "canslew"
        | "canslewaltaz"
        | "canslewaltazasync"
        | "cansyncaltaz"
        | "canunpark" => alpaca_ok(client_tx, false),
        "canmoveaxis" | "axisrates" => {
            let Some(axis) = find_ci(&pairs, "Axis").and_then(|v| v.parse::<i32>().ok()) else {
                return bad_request("Missing or invalid Axis");
            };
            if !(0..=2).contains(&axis) {
                return alpaca_err(client_tx, ERR_INVALID_VALUE, "Invalid axis");
            }
            if method == "canmoveaxis" {
                alpaca_ok(client_tx, false)
            } else {
                alpaca_ok(client_tx, Vec::<()>::new())
            }
        }
        "rightascension" => {
            let pos = *server.shared_position.telescope_position.read().unwrap();
            *server.shared_position.snapshot_position.write().unwrap() = Some(pos);
            alpaca_ok(client_tx, wrap_hours(pos.0 / 15.0))
        }
        "declination" => {
            let snap = server
                .shared_position
                .snapshot_position
                .write()
                .unwrap()
                .take();
            let pos =
                snap.unwrap_or_else(|| *server.shared_position.telescope_position.read().unwrap());
            alpaca_ok(client_tx, pos.1)
        }
        "targetrightascension" => {
            if let Some(ra_deg) = server.target_ra.load(Ordering::Relaxed) {
                alpaca_ok(client_tx, ra_deg / 15.0)
            } else {
                alpaca_err(client_tx, ERR_VALUE_NOT_SET, "Target RA not set")
            }
        }
        "targetdeclination" => {
            if let Some(dec_deg) = server.target_dec.load(Ordering::Relaxed) {
                alpaca_ok(client_tx, dec_deg)
            } else {
                alpaca_err(client_tx, ERR_VALUE_NOT_SET, "Target Dec not set")
            }
        }
        "slewing" => alpaca_ok(
            client_tx,
            server.shared_position.is_slewing.load(Ordering::Relaxed),
        ),
        "sitelatitude" => alpaca_ok(client_tx, server.site_location().0.unwrap_or(0.0)),
        "sitelongitude" => alpaca_ok(client_tx, server.site_location().1.unwrap_or(0.0)),
        "siteelevation" | "rightascensionrate" | "declinationrate" => alpaca_ok(client_tx, 0.0),
        "siderealtime" => {
            let lon = server.site_location().1.unwrap_or(0.0);
            let lst = wrap_hours(server.timescale.from_datetime(Utc::now()).gast() + lon / 15.0);
            alpaca_ok(client_tx, lst)
        }
        "trackingrate" => alpaca_ok(client_tx, 0),
        "trackingrates" => alpaca_ok(client_tx, vec![0]),
        "utcdate" => alpaca_ok(
            client_tx,
            Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
        ),
        "altitude"
        | "azimuth"
        | "aperturearea"
        | "aperturediameter"
        | "focallength"
        | "sideofpier"
        | "destinationsideofpier"
        | "doesrefraction"
        | "guideratedeclination"
        | "guideraterightascension"
        | "ispulseguiding"
        | "slewsettletime" => alpaca_err(client_tx, ERR_NOT_IMPLEMENTED, "Not implemented"),
        _ => bad_request("Unknown Alpaca GET method"),
    }
}

async fn handle_put(
    State(server): State<AlpacaServer>,
    Path((dtype, dnum, method)): Path<(String, String, String)>,
    headers: HeaderMap,
    params: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    if dtype != "telescope" || dnum != "0" {
        return bad_request("Invalid device type or number");
    }
    let pairs = match params {
        Ok(Form(p)) => p,
        Err(FormRejection::InvalidFormContentType(_))
            if headers.get(CONTENT_LENGTH).is_none_or(|v| v == "0")
                && headers.get(TRANSFER_ENCODING).is_none() =>
        {
            Vec::new()
        }
        Err(_) => return bad_request("Invalid form body"),
    };
    let client_tx = match parse_client_tx(&pairs, true) {
        Ok(id) => id,
        Err(msg) => return bad_request(msg),
    };

    match method.as_str() {
        "connected" => {
            let Some(val) = find_exact(&pairs, "Connected").and_then(parse_alpaca_bool) else {
                return bad_request("Missing or invalid Connected");
            };
            server.connected.store(val, Ordering::Relaxed);
            if !val {
                server.target_ra.store(None, Ordering::Relaxed);
                server.target_dec.store(None, Ordering::Relaxed);
            }
            alpaca_ok_empty(client_tx)
        }
        "targetrightascension" => {
            let ra_hours = match parse_f64_exact(&pairs, "TargetRightAscension") {
                Ok(v) => v,
                Err(msg) => return bad_request(msg),
            };
            if !(0.0..24.0).contains(&ra_hours) {
                return alpaca_err(client_tx, ERR_INVALID_VALUE, "RA must be in [0, 24)");
            }
            server
                .target_ra
                .store(Some(ra_hours * 15.0), Ordering::Relaxed);
            alpaca_ok_empty(client_tx)
        }
        "targetdeclination" => {
            let dec_deg = match parse_f64_exact(&pairs, "TargetDeclination") {
                Ok(v) => v,
                Err(msg) => return bad_request(msg),
            };
            if !(-90.0..=90.0).contains(&dec_deg) {
                return alpaca_err(client_tx, ERR_INVALID_VALUE, "Dec must be in [-90, 90]");
            }
            server.target_dec.store(Some(dec_deg), Ordering::Relaxed);
            alpaca_ok_empty(client_tx)
        }
        "slewtocoordinatesasync" | "synctocoordinates" => {
            let (ra_hours, dec_deg) = match (
                parse_f64_exact(&pairs, "RightAscension"),
                parse_f64_exact(&pairs, "Declination"),
            ) {
                (Ok(ra), Ok(dec)) => (ra, dec),
                (Err(msg), _) | (_, Err(msg)) => return bad_request(msg),
            };
            if !(0.0..24.0).contains(&ra_hours) || !(-90.0..=90.0).contains(&dec_deg) {
                return alpaca_err(client_tx, ERR_INVALID_VALUE, "Coordinates out of range");
            }
            let ra_deg = ra_hours * 15.0;
            let op = if method == "slewtocoordinatesasync" {
                info!("Slew to RA: {}, Dec: {}", ra_hours, dec_deg);
                TargetOp::Slew
            } else {
                info!("Sync to RA: {}, Dec: {}", ra_hours, dec_deg);
                TargetOp::Sync
            };
            server.target_ra.store(Some(ra_deg), Ordering::Relaxed);
            server.target_dec.store(Some(dec_deg), Ordering::Relaxed);
            server.dispatch_target_op(ra_deg, dec_deg, op);
            alpaca_ok_empty(client_tx)
        }
        "slewtotargetasync" | "synctotarget" => {
            let (Some(ra_deg), Some(dec_deg)) = (
                server.target_ra.load(Ordering::Relaxed),
                server.target_dec.load(Ordering::Relaxed),
            ) else {
                return alpaca_err(client_tx, ERR_VALUE_NOT_SET, "Target coordinates not set");
            };
            let op = if method == "slewtotargetasync" {
                info!("Slew to target RA: {}, Dec: {}", ra_deg / 15.0, dec_deg);
                TargetOp::Slew
            } else {
                info!("Sync to target RA: {}, Dec: {}", ra_deg / 15.0, dec_deg);
                TargetOp::Sync
            };
            server.dispatch_target_op(ra_deg, dec_deg, op);
            alpaca_ok_empty(client_tx)
        }
        "abortslew" => {
            info!("Abort slew");
            server
                .shared_position
                .target_op
                .store(Some(TargetOp::Abort), Ordering::Relaxed);
            alpaca_ok_empty(client_tx)
        }
        "action" => {
            if find_exact(&pairs, "Action").is_none() || find_exact(&pairs, "Parameters").is_none()
            {
                return bad_request("Missing Action or Parameters");
            }
            alpaca_err(
                client_tx,
                ERR_ACTION_NOT_IMPLEMENTED,
                "Action not supported",
            )
        }
        "commandblind"
        | "commandbool"
        | "commandstring"
        | "declinationrate"
        | "doesrefraction"
        | "findhome"
        | "guideratedeclination"
        | "guideraterightascension"
        | "moveaxis"
        | "park"
        | "pulseguide"
        | "rightascensionrate"
        | "setpark"
        | "sideofpier"
        | "siteelevation"
        | "sitelatitude"
        | "sitelongitude"
        | "slewsettletime"
        | "slewtoaltaz"
        | "slewtoaltazasync"
        | "slewtocoordinates"
        | "slewtotarget"
        | "synctoaltaz"
        | "tracking"
        | "trackingrate"
        | "unpark"
        | "utcdate" => alpaca_err(client_tx, ERR_NOT_IMPLEMENTED, "Not implemented"),
        _ => bad_request("Unknown Alpaca PUT method"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::to_bytes, http::Request};
    use serde_json::{Value, json};

    fn test_server() -> (Router, Arc<SharedPosition>, Arc<RwLock<EngineStateData>>) {
        let shared = Arc::new(SharedPosition::default());
        let state = Arc::new(RwLock::new(EngineStateData::default()));
        let server = AlpacaServer::new(
            shared.clone(),
            state.clone(),
            Arc::new(Timescale::default()),
            Arc::new(AtomicBool::new(true)),
            None,
        );
        (server.router(), shared, state)
    }

    async fn req(app: &Router, method: &str, uri: &str, body: Option<&str>) -> (StatusCode, Value) {
        let mut b = Request::builder().method(method).uri(uri);
        let req_body = match body {
            Some(form) => {
                b = b.header("content-type", "application/x-www-form-urlencoded");
                Body::from(form.to_string())
            }
            None => Body::empty(),
        };
        let resp = app
            .clone()
            .oneshot(b.body(req_body).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn get_t(app: &Router, path: &str) -> (StatusCode, Value) {
        req(app, "GET", &format!("/api/v1/telescope/0/{path}"), None).await
    }

    async fn put_t(app: &Router, path: &str, body: Option<&str>) -> (StatusCode, Value) {
        req(app, "PUT", &format!("/api/v1/telescope/0/{path}"), body).await
    }

    #[tokio::test]
    async fn test_telescope_conformance_get_and_put() {
        let (app, shared_pos, _) = test_server();

        let (s, j1) = get_t(&app, "atpark?ClientID=1&ClientTransactionID=10").await;
        assert_eq!(
            (s, &j1["Value"], &j1["ClientTransactionID"]),
            (StatusCode::OK, &json!(false), &json!(10))
        );
        let tx1 = j1["ServerTransactionID"].as_u64().unwrap();
        assert!(tx1 >= 1);

        for (ep, expected) in [
            ("equatorialsystem", json!(2)),
            ("axisrates?Axis=0", json!([])),
            ("trackingrates", json!([0])),
            ("tracking", json!(true)),
        ] {
            let (_, j) = get_t(&app, ep).await;
            assert_eq!(j["Value"], expected, "{ep}");
            assert!(j["ServerTransactionID"].as_u64().unwrap() > tx1);
        }

        assert_eq!(
            get_t(&app, "axisrates?Axis=3").await.1["ErrorNumber"],
            ERR_INVALID_VALUE
        );
        assert_eq!(
            get_t(&app, "ispulseguiding").await.1["ErrorNumber"],
            ERR_NOT_IMPLEMENTED
        );
        assert_eq!(
            put_t(&app, "tracking", Some("Tracking=False")).await.1["ErrorNumber"],
            ERR_NOT_IMPLEMENTED
        );

        // Connected toggles case-insensitively; unset target reads & slews return 1026
        assert_eq!(
            put_t(&app, "connected", Some("Connected=False")).await.0,
            StatusCode::OK
        );
        assert_eq!(get_t(&app, "connected").await.1["Value"], false);
        assert_eq!(
            put_t(&app, "connected", Some("Connected=True")).await.0,
            StatusCode::OK
        );
        assert_eq!(get_t(&app, "connected").await.1["Value"], true);
        assert_eq!(
            get_t(&app, "targetrightascension").await.1["ErrorNumber"],
            ERR_VALUE_NOT_SET
        );
        assert_eq!(
            put_t(&app, "slewtotargetasync", None).await.1["ErrorNumber"],
            ERR_VALUE_NOT_SET
        );

        // Target write -> SlewToTargetAsync -> SyncToCoordinates updates target -> disconnect clears
        assert_eq!(
            put_t(
                &app,
                "targetrightascension",
                Some("TargetRightAscension=12.5")
            )
            .await
            .1["ErrorNumber"],
            0
        );
        assert_eq!(
            put_t(&app, "targetdeclination", Some("TargetDeclination=-30.25"))
                .await
                .1["ErrorNumber"],
            0
        );
        assert_eq!(get_t(&app, "targetrightascension").await.1["Value"], 12.5);
        assert_eq!(
            put_t(&app, "slewtotargetasync", None).await.1["ErrorNumber"],
            0
        );
        assert_eq!(
            shared_pos.target_op.load(Ordering::Acquire),
            Some(TargetOp::Slew)
        );

        assert_eq!(
            put_t(
                &app,
                "synctocoordinates",
                Some("RightAscension=3.0&Declination=10.0")
            )
            .await
            .1["ErrorNumber"],
            0
        );
        assert_eq!(
            shared_pos.target_op.load(Ordering::Acquire),
            Some(TargetOp::Sync)
        );
        assert_eq!(get_t(&app, "targetrightascension").await.1["Value"], 3.0);

        assert_eq!(
            put_t(&app, "connected", Some("Connected=False")).await.0,
            StatusCode::OK
        );
        assert_eq!(
            get_t(&app, "targetrightascension").await.1["ErrorNumber"],
            ERR_VALUE_NOT_SET
        );
        assert_eq!(
            put_t(
                &app,
                "slewtocoordinatesasync",
                Some("RightAscension=24.0&Declination=0.0")
            )
            .await
            .1["ErrorNumber"],
            ERR_INVALID_VALUE
        );
    }

    #[tokio::test]
    async fn test_site_coordinates_and_sidereal_time() {
        let (app, shared_pos, engine_state) = test_server();

        assert_eq!(get_t(&app, "sitelatitude").await.1["Value"], 0.0);
        assert_eq!(get_t(&app, "sitelongitude").await.1["Value"], 0.0);
        assert!(
            (0.0..24.0).contains(
                &get_t(&app, "siderealtime").await.1["Value"]
                    .as_f64()
                    .unwrap()
            )
        );

        shared_pos
            .site_latitude
            .store(Some(34.05), Ordering::Relaxed);
        shared_pos
            .site_longitude
            .store(Some(-118.25), Ordering::Relaxed);
        assert_eq!(get_t(&app, "sitelatitude").await.1["Value"], 34.05);
        assert_eq!(get_t(&app, "sitelongitude").await.1["Value"], -118.25);

        {
            let mut st = engine_state.write().unwrap();
            st.client_latitude = Some(37.77);
            st.client_longitude = Some(-122.42);
        }
        assert_eq!(get_t(&app, "sitelatitude").await.1["Value"], 37.77);
        assert_eq!(get_t(&app, "sitelongitude").await.1["Value"], -122.42);
    }

    #[tokio::test]
    async fn test_protocol_and_url_strictness() {
        let (app, _, _) = test_server();

        let (s, j) = req(
            &app,
            "GET",
            "/management/v1/configureddevices?clienttransactionid=42",
            None,
        )
        .await;
        assert_eq!(
            (s, &j["ClientTransactionID"], &j["Value"][0]["DeviceName"]),
            (StatusCode::OK, &json!(42), &json!("Olive"))
        );

        // Wrong-case PUT ClientTransactionID is ignored (0); wrong-case PUT field -> 400
        let (s, j) = put_t(&app, "abortslew", Some("clienttransactionid=67890")).await;
        assert_eq!((s, &j["ClientTransactionID"]), (StatusCode::OK, &json!(0)));
        assert_eq!(
            put_t(
                &app,
                "targetrightascension",
                Some("targetrightascension=12.0")
            )
            .await
            .0,
            StatusCode::BAD_REQUEST
        );

        // Non-empty wrong-Content-Type body on parameterless PUT -> 400
        let bad_put = Request::builder()
            .method("PUT")
            .uri("/api/v1/telescope/0/abortslew")
            .header("content-type", "text/plain")
            .header("content-length", "11")
            .body(Body::from("ClientID=-1"))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bad_put).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );

        for uri in [
            "/api/v1/telescope/0/atpark?ClientID=-1",
            "/api/v1/telescope/1/atpark",
            "/api/v1/TELESCOPE/0/atpark",
            "/api/v1/telescope/0/bogus",
        ] {
            assert_eq!(
                req(&app, "GET", uri, None).await.0,
                StatusCode::BAD_REQUEST,
                "{uri}"
            );
        }
    }
}
