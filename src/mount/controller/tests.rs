// Copyright (c) 2026 Omair Kamil
// See LICENSE.md in the repository root for license terms.

use std::io::{Error, ErrorKind, Read, Result as IoResult};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{sleep, spawn};
use std::time::{Duration, Instant, SystemTime};

use chrono::Utc;
use nalgebra::{Matrix3, Rotation3};
use starfield::time::Timescale;

use super::super::kinematic::{KinematicMount, RawAxisMount};
use super::super::net::{MOUNT_CONNECT_TIMEOUT, MOUNT_IO_TIMEOUT, MountCancel, cancelled_err};
use super::super::sky_model::{earth_vec_to_jnow, sph_to_unit_vec, unit_vec_to_sph_deg};
use super::super::{
    MountConfig, MountDriver, MountNotice, MountRawStatus, MountUiState, StartTrackingOutcome,
    SyncRejection, TrackingRate, angular_separation_deg, j2000_to_jnow, jnow_to_j2000,
    transport_sky_coord,
};
use super::solve::{
    GOTO_CENTERING_TOLERANCE_DEG, MAX_CENTERING_PASSES, TARGET_LOCK_CONFIRM_SOLVES,
};
use super::{ControllerTimings, DriverFactory, MountHandle};

const WAIT_TIMEOUT: Duration = Duration::from_secs(2);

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
    tracking_rates: Vec<TrackingRate>,
    site_sync_calls: usize,
    set_zero_calls: usize,
    goto_zero_calls: usize,
    search_zero_calls: usize,
    manual_slew_calls: Vec<(i8, i8, u8)>,
    fail_next_manual_slew: bool,
    block_poll_until_cancel: bool,
    in_blocked_poll: bool,
    driver_dropped: bool,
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
            tracking_rates: Vec::new(),
            site_sync_calls: 0,
            set_zero_calls: 0,
            goto_zero_calls: 0,
            search_zero_calls: 0,
            manual_slew_calls: Vec::new(),
            fail_next_manual_slew: false,
            block_poll_until_cancel: false,
            in_blocked_poll: false,
            driver_dropped: false,
        }))
    }
}

struct MockMountDriver {
    shared: Arc<Mutex<MockMountState>>,
    cancel: MountCancel,
}

impl Drop for MockMountDriver {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.lock() {
            st.driver_dropped = true;
        }
    }
}

impl MockMountDriver {
    fn start_zero_slew(&mut self, is_search: bool) -> IoResult<bool> {
        let mut st = self.shared.lock().unwrap();
        if is_search {
            st.search_zero_calls += 1;
        } else {
            st.goto_zero_calls += 1;
        }
        if !st.zero_accepts {
            return Ok(false);
        }
        st.status.is_tracking = false;
        st.status.at_zero = st.slew_polls_remaining == 0 && st.homing_finishes_at_zero;
        st.status.is_slewing = st.slew_polls_remaining > 0;
        Ok(true)
    }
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
        self.start_zero_slew(false)
    }

    fn search_zero_position(&mut self) -> IoResult<bool> {
        self.start_zero_slew(true)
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
        if st.status.is_slewing && st.slew_polls_remaining > 0 {
            st.slew_polls_remaining -= 1;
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

    fn set_tracking_rate(&mut self, rate: TrackingRate) -> IoResult<()> {
        self.shared.lock().unwrap().tracking_rates.push(rate);
        Ok(())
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
        if st.fail_next_manual_slew {
            st.fail_next_manual_slew = false;
            return Err(Error::new(
                ErrorKind::TimedOut,
                "simulated manual slew I/O error",
            ));
        }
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
}

impl TestMount {
    fn stop(self) {
        drop(self);
    }

    fn state(&self) -> MountUiState {
        self.handle.telemetry().state
    }

    fn notice(&self) -> Option<MountNotice> {
        self.handle.telemetry().notice
    }

    fn notice_seq(&self) -> u32 {
        self.handle.telemetry().notice_seq
    }

    fn solve_at(&self, ra_j2000: f64, dec_j2000: f64) {
        self.handle
            .on_solved(ra_j2000, dec_j2000, self.handle.slew_epoch());
    }

    fn is_centering_ready(&self) -> bool {
        self.state() == MountUiState::Slewing
            && !self.handle.is_physically_slewing()
            && self.handle.wants_solve()
    }

    fn wait_state(&self, expected: MountUiState) {
        wait_for(|| self.state() == expected);
    }

    fn wait_centering_ready(&self) {
        wait_for(|| self.is_centering_ready());
    }

    fn wait_tracking_settled(&self) {
        wait_for(|| {
            !self.handle.is_goto_active()
                && matches!(
                    self.state(),
                    MountUiState::Tracking | MountUiState::AutoCentering
                )
                && !self.handle.is_physically_slewing()
        });
    }
}

impl Drop for TestMount {
    fn drop(&mut self) {
        assert!(self.handle.shutdown_and_wait(WAIT_TIMEOUT));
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
    let mock_factory = mock;
    let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _serial, _ts, cancel| {
        Ok(Box::new(MockMountDriver {
            shared: mock_factory.clone(),
            cancel: cancel.clone(),
        }))
    });
    let handle = MountHandle::start_internal(ts, None, factory, timings);
    handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
    wait_for(|| handle.telemetry().model.is_some());
    TestMount { handle }
}

fn wait_until(cond: impl Fn() -> bool, timeout: Duration) {
    let start = Instant::now();
    while !cond() {
        assert!(start.elapsed() < timeout, "Timed out waiting for condition");
        sleep(Duration::from_millis(5));
    }
}

fn wait_for(cond: impl Fn() -> bool) {
    wait_until(cond, WAIT_TIMEOUT);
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

    tm.wait_centering_ready();
    assert!(!handle.is_physically_slewing());
    assert!(handle.is_goto_active());

    // Stale pre-GoTo solve must be ignored.
    handle.on_solved(100.0, 20.0, pre_goto_epoch);
    sleep(Duration::from_millis(20));
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 0);
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 1);

    // Fresh post-stop solve with 1.0 deg error triggers sync + fine re-GoTo, which then
    // verifies landing before completing into AutoCentering.
    let post_stop_epoch = handle.slew_epoch();
    handle.on_solved(151.0, 30.0, post_stop_epoch);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 2
            && tm.is_centering_ready()
            && handle.slew_epoch() != post_stop_epoch
    });
    tm.solve_at(150.0, 30.0);

    tm.wait_tracking_settled();
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 2);

    tm.stop();
}

#[test]
fn test_delayed_post_slew_solve_tracks_open_loop_and_completes_large_correction() {
    let mock = MockMountState::idle_tracking(true, 50.0, 10.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;

    mock.lock().unwrap().slew_polls_remaining = 1;
    handle.goto(60.0, 15.0);
    tm.wait_centering_ready();
    assert!(mock.lock().unwrap().status.is_tracking);

    // Remain in Slewing (open-loop tracking, auto-centering not yet armed) well past min_solve_timeout
    // while plate solving is unavailable (e.g. camera cap closed or clouds).
    sleep(fast_timings().min_solve_timeout + Duration::from_millis(40));
    assert_eq!(tm.state(), MountUiState::Slewing);
    assert!(handle.is_goto_active());
    assert!(!handle.is_target_lock_armed());
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 1);

    // Once solving recovers ~10° off target, sync and execute the correction slew onto target,
    // arming Target Lock only after centering actually completes.
    tm.solve_at(70.0, 15.0);
    wait_for(|| mock.lock().unwrap().goto_calls.len() == 2 && tm.is_centering_ready());
    assert!(!handle.is_target_lock_armed());

    tm.solve_at(60.0, 15.0);
    wait_for(|| tm.state() == MountUiState::AutoCentering && handle.is_target_lock_armed());
    assert!(!handle.is_goto_active());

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
    wait_for(|| tm.notice().is_some());
    assert_eq!(mock.lock().unwrap().start_tracking_calls, 1);
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);

    for _ in 0..5 {
        handle.on_solved(20.0, 20.0, ep);
    }
    sleep(Duration::from_millis(30));
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);

    handle.notify_target_pixel_changed();
    handle.on_solved_with_center((25.0, 20.0), (20.0, 20.0), ep);
    wait_for(|| !handle.wants_solve());
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 1);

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
    assert_eq!(tm.state(), MountUiState::AtZero);

    tm.solve_at(10.0, 37.0);
    sleep(Duration::from_millis(30));
    assert_eq!(mock.lock().unwrap().sync_calls.len(), 0);

    mock.lock().unwrap().slew_polls_remaining = 1;
    handle.goto(80.0, 25.0);
    tm.wait_centering_ready();
    let ep = handle.slew_epoch();
    handle.on_solved(82.0, 25.0, ep);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 2
            && tm.is_centering_ready()
            && handle.slew_epoch() != ep
    });
    tm.solve_at(80.0, 25.0);
    tm.wait_tracking_settled();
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
    assert_eq!(tm.state(), MountUiState::Tracking);
    assert!(!handle.frame_fence(SystemTime::now(), 500_000).0);

    mock.lock().unwrap().slew_polls_remaining = 100;
    handle.goto(45.0, 45.0);
    tm.wait_state(MountUiState::Slewing);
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
    let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _serial, _ts, cancel| {
        Ok(Box::new(MockMountDriver {
            shared: mock_factory.clone(),
            cancel: cancel.clone(),
        }))
    });
    let handle = MountHandle::start_internal(ts, None, factory, fast_timings());
    let tm = TestMount { handle };

    // configure(Some) immediately followed by goto() must NOT drop the GoTo.
    mock.lock().unwrap().slew_polls_remaining = 2;
    tm.handle
        .configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
    tm.handle.goto(70.0, 20.0);
    wait_for(|| mock.lock().unwrap().goto_calls.len() == 1);

    // Wait until settled, then issue goto() immediately followed by abort():
    // cmd_seq bumps in abort(), so the superseded GoTo never commands motors.
    tm.handle.abort();
    wait_for(|| !tm.handle.is_physically_slewing() && !tm.handle.is_abort_pending());
    let gotos_before = mock.lock().unwrap().goto_calls.len();
    tm.handle.goto(90.0, 30.0);
    tm.handle.abort();
    wait_for(|| !tm.handle.is_abort_pending() && !tm.handle.is_physically_slewing());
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
    wait_for(|| !handle.is_goto_active() && tm.notice().is_some());
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);
    assert_eq!(tm.notice(), Some(MountNotice::TargetAltitudeLimit));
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
    tm.wait_state(MountUiState::Slewing);

    handle.goto(40.0, 25.0);
    wait_for(|| mock.lock().unwrap().goto_calls.len() == 2);
    assert_eq!(mock.lock().unwrap().abort_calls, 1);

    mock.lock().unwrap().goto_accepts = false;
    handle.goto(50.0, 30.0);
    wait_for(|| !handle.is_goto_active() && tm.notice().is_some());
    assert_eq!(tm.notice(), Some(MountNotice::CommandRejected));

    {
        let mut st = mock.lock().unwrap();
        st.goto_accepts = true;
        st.slew_polls_remaining = 1;
    }
    handle.goto(60.0, 30.0);
    tm.wait_centering_ready();
    {
        let mut st = mock.lock().unwrap();
        st.status.is_slewing = true;
        st.slew_polls_remaining = 10;
    }
    wait_for(|| !handle.is_goto_active() && tm.state() == MountUiState::Slewing);

    let aborts_before = mock.lock().unwrap().abort_calls;
    handle.configure(None);
    wait_for(|| mock.lock().unwrap().abort_calls == aborts_before + 1);
    assert_eq!(tm.state(), MountUiState::Disabled);

    tm.stop();
}

#[test]
fn test_silent_axis_pole_guard_altaz_vs_eq() {
    let mock_aa = MockMountState::idle_tracking(true, 0.0, 80.0);
    let tm_aa = start_mock_controller(mock_aa.clone(), fast_timings());
    tm_aa.handle.set_site_location(Some(45.0), Some(0.0));
    tm_aa.solve_at(37.95, 89.26);
    wait_for(|| mock_aa.lock().unwrap().sync_calls.len() == 1);
    assert!(tm_aa.notice().is_none());
    tm_aa.stop();

    let mock_eq = MockMountState::idle_tracking(false, 0.0, 80.0);
    let tm_eq = start_mock_controller(mock_eq.clone(), fast_timings());
    tm_eq.solve_at(37.95, 89.26);
    sleep(Duration::from_millis(30));
    assert_eq!(mock_eq.lock().unwrap().sync_calls.len(), 0);
    assert!(tm_eq.notice().is_none());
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
    jnow_to_j2000(ra_jnow, dec_jnow, ts)
}

fn drive_sim_calibration(handle: &MountHandle, sim: &Arc<Mutex<SimRawState>>, ts: &Timescale) {
    let base_gotos = sim.lock().unwrap().goto_count;
    for step in 0..3 {
        wait_for(|| {
            sim.lock().unwrap().goto_count == base_gotos + step
                && handle.telemetry().state == MountUiState::Calibrating
                && !handle.is_physically_slewing()
                && handle.wants_solve()
        });
        let (ra, dec) = solve_sim_j2000(sim, ts);
        handle.on_solved(ra, dec, handle.slew_epoch());
    }
}

fn simulate_class_b_drop(sim: &Arc<Mutex<SimRawState>>, tm: &TestMount) {
    {
        let mut s = sim.lock().unwrap();
        s.fail_connects_remaining = 1;
        s.fail_next_poll = true;
    }
    tm.wait_state(MountUiState::Reconnecting);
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
    let factory: DriverFactory = Box::new(move |cfg, _conn, _udp, _serial, ts_ref, _cancel| {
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
    let handle = MountHandle::start_internal(ts.clone(), None, factory, fast_timings());
    let tm = TestMount { handle };
    if let Some((lat, lon)) = site {
        tm.handle.set_site_location(Some(lat), Some(lon));
    }
    tm.handle
        .configure(Some(MountConfig::skywatcher("127.0.0.1", 11880)));
    tm.wait_state(MountUiState::NeedsCalibration);
    (ts, sim, tm)
}

#[test]
fn test_class_b_single_solve_unlocks_goto_auto_probes_and_chains_slew() {
    let rot = *Rotation3::from_euler_angles(0.5, -0.3, 1.1).matrix();
    let (ts, sim, tm) = start_sim_class_b(0.4, 0.7, rot, None, 2);
    assert!(!tm.handle.telemetry().goto_ready);

    // Before ANY plate solve, Class B mount MUST reject GoTo.
    tm.handle.goto(120.0, 25.0);
    wait_for(|| !tm.handle.is_goto_active() && tm.notice().is_some());
    assert_eq!(sim.lock().unwrap().goto_count, 0);
    assert_eq!(tm.notice(), Some(MountNotice::CommandRejected));

    // A single stationary plate solve unlocks GoTo WITHOUT moving motors!
    let (ra0, dec0) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra0, dec0);
    wait_for(|| tm.handle.telemetry().goto_ready && tm.state() == MountUiState::Connected);
    assert_eq!(sim.lock().unwrap().goto_count, 0);

    // First GoTo automatically runs the 2-hop probe and chains straight into slewing to target!
    let (tgt_a_ra, tgt_a_dec) = ((ra0 + 8.0).rem_euclid(360.0), dec0);
    let (tgt_b_ra, tgt_b_dec) = (
        (ra0 + 14.0).rem_euclid(360.0),
        (dec0 + 4.0).clamp(-70.0, 70.0),
    );
    tm.handle.goto(tgt_a_ra, tgt_a_dec);
    wait_for(|| tm.state() == MountUiState::Calibrating && !tm.handle.is_physically_slewing());
    assert!(tm.handle.is_goto_active());

    // Deliver initial probe solve -> triggers Axis-2-first jog (goto_count == 1).
    tm.solve_at(ra0, dec0);
    wait_for(|| sim.lock().unwrap().goto_count == 1 && !tm.handle.is_physically_slewing());

    // Mid-probe retargeting updates pending target without aborting calibration or wedging epoch!
    tm.handle.goto(tgt_b_ra, tgt_b_dec);
    wait_for(|| !tm.handle.is_physically_slewing());

    let (ra1, dec1) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra1, dec1);
    wait_for(|| sim.lock().unwrap().goto_count == 2 && !tm.handle.is_physically_slewing());

    // Final probe solve fits the sky model and immediately chains coarse GoTo -> tgt_b (goto_count == 3)!
    let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra2, dec2);
    wait_for(|| sim.lock().unwrap().goto_count == 3 && tm.is_centering_ready());

    // Post-slew solve confirms we landed on tgt_b (the retargeted destination) -> AutoCentering!
    let (landed_ra, landed_dec) = solve_sim_j2000(&sim, &ts);
    assert!(
        angular_separation_deg(tgt_b_ra, tgt_b_dec, landed_ra, landed_dec) < 0.25,
        "Chained GoTo did not land on retargeted destination"
    );
    tm.solve_at(landed_ra, landed_dec);
    tm.wait_tracking_settled();
    wait_for(|| sim.lock().unwrap().rate_updates >= 1);

    tm.stop();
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
    tm.solve_at(ra0, dec0);
    wait_for(|| tm.handle.telemetry().goto_ready);

    // Pick an Eastern target (HA = -3h, Dec = +40°) and a Western target (HA = +3h, Dec = +40°)
    // to verify BOTH unflipped East GoTo AND counterweight-down meridian flip to West!
    let lst_deg = (ts.from_datetime(Utc::now()).gast() * 15.0 - 122.0).rem_euclid(360.0);
    let east_ra = (lst_deg + 45.0).rem_euclid(360.0);
    let west_ra = (lst_deg - 45.0).rem_euclid(360.0);
    tm.handle.goto(east_ra, 40.0);
    drive_sim_calibration(&tm.handle, &sim, &ts);

    // Final probe solve fits EQ model across the pole and chains straight into East GoTo!
    wait_for(|| sim.lock().unwrap().goto_count == 3 && tm.is_centering_ready());
    let (land_ra, land_dec) = solve_sim_j2000(&sim, &ts);
    assert!(
        angular_separation_deg(east_ra, 40.0, land_ra, land_dec) < 0.25,
        "Polaris EQ auto-probe GoTo missed East target"
    );
    let east_ax2_deg = sim.lock().unwrap().ax2.to_degrees();
    tm.solve_at(land_ra, land_dec);
    tm.wait_tracking_settled();

    // Now GoTo West (HA = +3h) MUST meridian-flip pier side across the North Pole!
    tm.handle.goto(west_ra, 40.0);
    wait_for(|| sim.lock().unwrap().goto_count == 4 && tm.is_centering_ready());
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
    drive_sim_calibration(&tm2.handle, &sim2, &ts2);
    wait_for(|| tm2.handle.telemetry().goto_ready && tm2.state() == MountUiState::Tracking);
    tm2.stop();
}

#[test]
fn test_set_tracking_class_a_and_class_b_probe_return() {
    // 1) Class A: stop_tracking -> Connected (and background solves do NOT re-enable tracking!),
    //    start_tracking -> Tracking, and `abort()` followed immediately by `set_tracking(false)`
    //    still executes the abort.
    let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
    let tm_a = start_mock_controller(mock.clone(), fast_timings());
    assert_eq!(tm_a.state(), MountUiState::Tracking);

    tm_a.handle.set_tracking(false);
    wait_for(|| {
        mock.lock().unwrap().stop_tracking_calls == 1 && tm_a.state() == MountUiState::Connected
    });
    // Background solve while tracking is paused must NOT silently turn tracking back on!
    tm_a.solve_at(105.0, 25.0);
    sleep(Duration::from_millis(25));
    assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
    assert_eq!(tm_a.state(), MountUiState::Connected);

    tm_a.handle.set_tracking(true);
    wait_for(|| {
        mock.lock().unwrap().start_tracking_calls == 1 && tm_a.state() == MountUiState::Tracking
    });

    // `abort()` followed immediately by `set_tracking(false)` must NOT drop the abort.
    mock.lock().unwrap().slew_polls_remaining = 50;
    tm_a.handle.goto(130.0, 30.0);
    tm_a.wait_state(MountUiState::Slewing);
    tm_a.handle.abort();
    tm_a.handle.set_tracking(false);
    wait_for(|| mock.lock().unwrap().abort_calls == 1 && !tm_a.handle.is_physically_slewing());
    tm_a.stop();

    // 2) Class B (uncalibrated, manually aimed): 1 plate solve + set_tracking(true)
    //    runs the 2-hop probe AND returns straight back to the aimed coordinate + tracks!
    let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.9).matrix();
    let (ts, sim, tm_b) = start_sim_class_b(0.6, 0.75, rot, None, 1);

    // Before any solve, set_tracking(true) refuses cleanly without moving motors.
    tm_b.handle.set_tracking(true);
    wait_for(|| tm_b.notice().is_some());
    assert_eq!(sim.lock().unwrap().goto_count, 0);

    // Single solve at aimed position unlocks tracking.
    let (aim_ra, aim_dec) = solve_sim_j2000(&sim, &ts);
    tm_b.solve_at(aim_ra, aim_dec);
    wait_for(|| tm_b.handle.telemetry().goto_ready);

    // Enabling tracking probes and chains GoTo right back to `(aim_ra, aim_dec)`!
    tm_b.handle.set_tracking(true);
    drive_sim_calibration(&tm_b.handle, &sim, &ts);
    wait_for(|| sim.lock().unwrap().goto_count == 3 && tm_b.is_centering_ready());
    let (ret_ra, ret_dec) = solve_sim_j2000(&sim, &ts);
    assert!(
        angular_separation_deg(aim_ra, aim_dec, ret_ra, ret_dec) < 0.25,
        "Class B set_tracking(true) did not return to original aimed position"
    );
    tm_b.solve_at(ret_ra, ret_dec);
    tm_b.wait_tracking_settled();

    // Stopping & restarting tracking keeps the calibrated sky model intact!
    tm_b.handle.set_tracking(false);
    tm_b.wait_state(MountUiState::Connected);
    let rates_before = sim.lock().unwrap().rate_updates;
    tm_b.handle.set_tracking(true);
    wait_for(|| {
        tm_b.state() == MountUiState::Tracking && sim.lock().unwrap().rate_updates > rates_before
    });
    assert_eq!(sim.lock().unwrap().goto_count, 3);

    tm_b.stop();
}

#[test]
fn test_manual_slew_presolve_deadman_tracking_preservation_and_interrupts() {
    // 1) Class A: tracking before manual nudge -> auto-resumes tracking on release;
    //    heartbeat renewals stay idempotent on the wire; dead-man timeout auto-stops!
    let mock = MockMountState::idle_tracking(true, 100.0, 30.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    tm.wait_state(MountUiState::Tracking);

    let epoch_before = tm.handle.slew_epoch();
    tm.handle.manual_slew(1, 0, 5);
    wait_for(|| {
        tm.state() == MountUiState::Slewing
            && mock.lock().unwrap().manual_slew_calls == vec![(1, 0, 5)]
    });
    assert!(tm.handle.is_physically_slewing());
    assert!(tm.handle.slew_epoch() > epoch_before);

    // Renewing the same hold past deadman (120ms) keeps slewing with ZERO extra wire calls!
    for _ in 0..5 {
        sleep(Duration::from_millis(35));
        tm.handle.manual_slew(1, 0, 5);
    }
    assert_eq!(tm.state(), MountUiState::Slewing);
    assert_eq!(mock.lock().unwrap().manual_slew_calls, vec![(1, 0, 5)]);

    // Stop renewing -> dead-man fires automatically, clears fence, and resumes Tracking!
    tm.wait_tracking_settled();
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
    tm.wait_state(MountUiState::Parked);
    tm.handle.manual_slew(0, 1, 9);
    tm.wait_state(MountUiState::Slewing);
    assert_eq!(mock.lock().unwrap().unpark_calls, 1);
    tm.handle.stop_manual_slew();
    wait_for(|| tm.state() == MountUiState::Connected && !tm.handle.is_physically_slewing());
    // Feed a plate solve far from mount coords — tracking_paused must keep tracking OFF!
    tm.solve_at(150.0, 45.0);
    sleep(Duration::from_millis(50));
    assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
    assert_eq!(tm.state(), MountUiState::Connected);

    // 3) Manual slew interrupting an active GoTo aborts the GoTo and maintains sidereal tracking.
    {
        let mut st = mock.lock().unwrap();
        st.slew_polls_remaining = 50;
        st.abort_calls = 0;
        st.start_tracking_calls = 0;
    }
    tm.handle.goto(120.0, 20.0);
    wait_for(|| tm.state() == MountUiState::Slewing && tm.handle.is_goto_active());
    tm.handle.manual_slew(-1, 0, 7);
    wait_for(|| !tm.handle.is_goto_active() && mock.lock().unwrap().abort_calls >= 1);
    tm.handle.stop_manual_slew();
    tm.wait_tracking_settled();
    assert!(mock.lock().unwrap().start_tracking_calls >= 1);

    // 3b) Manual slew start I/O error calls driver.abort() before disconnecting to prevent runaway.
    let aborts_before_err = mock.lock().unwrap().abort_calls;
    mock.lock().unwrap().fail_next_manual_slew = true;
    tm.handle.manual_slew(0, 1, 5);
    wait_for(|| mock.lock().unwrap().abort_calls > aborts_before_err);
    tm.stop();

    // 4) Class B with ZERO plate solves (uncalibrated strain-wave mount pointing at a tree):
    //    manual slew works immediately pre-solve, moves axes, stops cleanly, and the very
    //    next plate solve unlocks goto_ready without moving motors or starting tracking!
    let rot = *Rotation3::from_euler_angles(0.4, -0.2, 0.9).matrix();
    let (ts, sim, tm_b) = start_sim_class_b(0.2, 0.3, rot, None, 1);
    assert!(!tm_b.handle.telemetry().goto_ready);
    assert_eq!(tm_b.state(), MountUiState::NeedsCalibration);

    tm_b.handle.manual_slew(1, 1, 8);
    wait_for(|| {
        tm_b.state() == MountUiState::Slewing
            && sim.lock().unwrap().ax1 > 0.2
            && sim.lock().unwrap().ax2 > 0.3
    });
    tm_b.handle.stop_manual_slew();
    wait_for(|| {
        tm_b.state() == MountUiState::NeedsCalibration && !tm_b.handle.is_physically_slewing()
    });
    assert_eq!(sim.lock().unwrap().rate_updates, 0);

    // Now solve the newly pointed clear patch of sky -> unlocks GoTo immediately!
    let (ra, dec) = solve_sim_j2000(&sim, &ts);
    tm_b.solve_at(ra, dec);
    wait_for(|| tm_b.handle.telemetry().goto_ready && tm_b.state() == MountUiState::Connected);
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

    let seq_before_low = tm.notice_seq();
    handle.goto(0.0, 5.0);
    wait_for(|| !handle.is_goto_active() && tm.notice_seq() > seq_before_low);
    assert_eq!(tm.notice(), Some(MountNotice::TargetAltitudeLimit));
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);

    let seq_before_high = tm.notice_seq();
    handle.goto(0.0, 85.0);
    wait_for(|| !handle.is_goto_active() && tm.notice_seq() > seq_before_high);
    assert_eq!(tm.notice(), Some(MountNotice::TargetAltitudeLimit));
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 0);

    // Negative lower limit allows below-horizon GoTo when explicitly requested by user.
    handle.set_slew_limits(-10.0, 90.0);
    handle.goto(0.0, -5.0);
    wait_for(|| mock.lock().unwrap().goto_calls.len() == 1);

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
        tm.solve_at(ra, dec);
        if a1 > 0.5 {
            break;
        }
        sleep(Duration::from_millis(1_050));
    }
    tm.wait_state(MountUiState::Tracking);

    // 1) Transient drop + 1 failed reconnect attempt + Reconnect cmd during backoff + 2nd drop
    //    before verification solve: model stays preserved, goto_ready stays false until verified,
    //    then 1 matching solve verifies & auto-resumes Tracking with zero re-probing!
    simulate_class_b_drop(&sim, &tm);
    // Trigger MountCmd::Reconnect while driver is None during backoff (must not wipe saved model).
    tm.handle.set_udp_connector(None);
    tm.wait_state(MountUiState::NeedsCalibration);
    assert!(!tm.handle.telemetry().goto_ready);

    // Trigger a 2nd Wi-Fi drop BEFORE the verification solve arrives!
    simulate_class_b_drop(&sim, &tm);
    tm.wait_state(MountUiState::NeedsCalibration);

    // 1 matching stationary plate solve verifies the restored model and auto-resumes Tracking!
    let (ra_v, dec_v) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra_v, dec_v);
    wait_for(|| tm.handle.telemetry().goto_ready && tm.state() == MountUiState::Tracking);

    // Next GoTo goes directly to target (1 goto, 0 calibration jogs).
    let before_gotos = sim.lock().unwrap().goto_count;
    tm.handle.goto(
        (ra_v + 6.0).rem_euclid(360.0),
        (dec_v + 2.0).clamp(-70.0, 70.0),
    );
    wait_for(|| sim.lock().unwrap().goto_count == before_gotos + 1 && tm.is_centering_ready());
    let (land_ra, land_dec) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(land_ra, land_dec);
    tm.wait_tracking_settled();
    assert!(tm.handle.is_target_lock_armed());

    // 2) Clutch slip (+4° great-circle shift) while disconnected resets model to Sample #0 -> Connected.
    simulate_class_b_drop(&sim, &tm);
    tm.wait_state(MountUiState::NeedsCalibration);
    let (slip_ra, slip_dec) = solve_sim_j2000(&sim, &ts);
    let shifted_dec = if slip_dec > 0.0 {
        slip_dec - 4.0
    } else {
        slip_dec + 4.0
    };
    tm.solve_at(slip_ra, shifted_dec);
    wait_for(|| tm.handle.telemetry().goto_ready && tm.state() == MountUiState::Connected);
    assert!(!tm.handle.is_target_lock_armed());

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
    tm.solve_at(ra0, dec0);
    wait_for(|| tm.handle.telemetry().goto_ready);

    let tgt_ra = (ra0 + 20.0).rem_euclid(360.0);
    tm.handle.goto(tgt_ra, 50.0);
    wait_for(|| tm.state() == MountUiState::Calibrating && !tm.handle.is_physically_slewing());
    // Initial solve -> small +2.5° probe (goto_count == 1, ax2 == 84.5° < 90°!).
    tm.solve_at(ra0, dec0);
    wait_for(|| sim.lock().unwrap().goto_count == 1 && !tm.handle.is_physically_slewing());
    assert!((sim.lock().unwrap().ax2.to_degrees() - 84.5).abs() < 0.2);

    // Moved toward zenith -> triggers -7.5° retreat (goto_count == 2, ax2 == 77.0°!).
    let (ra1, dec1) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra1, dec1);
    wait_for(|| sim.lock().unwrap().goto_count == 2 && !tm.handle.is_physically_slewing());
    assert!((sim.lock().unwrap().ax2.to_degrees() - 77.0).abs() < 0.2);

    // Safe altitude -> scaled Axis-1 jog (goto_count == 3), then final solve -> GoTo (goto_count == 4)!
    let (ra2, dec2) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra2, dec2);
    wait_for(|| sim.lock().unwrap().goto_count == 3 && !tm.handle.is_physically_slewing());
    assert!(sim.lock().unwrap().ax1.to_degrees() > 25.0);

    let (ra3, dec3) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra3, dec3);
    wait_for(|| sim.lock().unwrap().goto_count == 4 && tm.is_centering_ready());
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
    tm2.solve_at(r88, d88);
    wait_for(|| tm2.handle.telemetry().goto_ready);
    tm2.handle.goto(tgt_ra, 50.0);
    wait_for(|| tm2.state() == MountUiState::Calibrating && !tm2.handle.is_physically_slewing());
    tm2.solve_at(r88, d88);
    wait_for(|| !tm2.handle.is_goto_active() && tm2.notice().is_some());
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
    tm.wait_centering_ready();
    let ep0 = handle.slew_epoch();
    handle.on_solved(150.55, 30.0, ep0);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 2
            && tm.is_centering_ready()
            && handle.slew_epoch() != ep0
    });
    // Pass 1 had 0.0° sky motion due to reversal deadband -> must issue Pass 2!
    let ep1 = handle.slew_epoch();
    handle.on_solved(150.55, 30.0, ep1);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 3
            && tm.is_centering_ready()
            && handle.slew_epoch() != ep1
    });
    // Pass 2 lands within 1.0' (0.01°) -> finishes cleanly into AutoCentering!
    tm.solve_at(150.01, 30.0);
    tm.wait_tracking_settled();
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 3);

    // 2) Mechanical floor stall on Pass 2 (0.20° -> 0.19°, >= 85%) exits early without Pass 3.
    mock.lock().unwrap().goto_calls.clear();
    mock.lock().unwrap().slew_polls_remaining = 1;
    handle.goto(160.0, 30.0);
    tm.wait_centering_ready();
    let e0 = handle.slew_epoch();
    handle.on_solved(160.40, 30.0, e0);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 2
            && tm.is_centering_ready()
            && handle.slew_epoch() != e0
    });
    let e1 = handle.slew_epoch();
    handle.on_solved(160.20, 30.0, e1);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == 3
            && tm.is_centering_ready()
            && handle.slew_epoch() != e1
    });
    // Pass 2 barely improves (0.20° -> 0.19°): stall guard finishes without launching Pass 3!
    tm.solve_at(160.19, 30.0);
    tm.wait_tracking_settled();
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

    {
        let mut st = mock.lock().unwrap();
        st.slew_polls_remaining = 1;
        st.status.ra_jnow_deg = target_ra_jnow;
        st.status.dec_jnow_deg = target_dec_jnow;
    }
    handle.goto(target_j2000.0, target_j2000.1);
    tm.wait_centering_ready();

    // Drive closed-loop passes (Coarse + up to MAX_CENTERING_PASSES fine passes + final solve).
    let max_gotos = MAX_CENTERING_PASSES as usize + 2;
    for expected_gotos in 2..=max_gotos {
        let (rb_ra, rb_dec) = {
            let st = mock.lock().unwrap();
            (st.status.ra_jnow_deg, st.status.dec_jnow_deg)
        };
        let u_true = rot_err.transpose() * sph_to_unit_vec(rb_ra.to_radians(), rb_dec.to_radians());
        let (true_ra_jnow, true_dec_jnow) = unit_vec_to_sph_deg(u_true);
        let (true_ra_j2000, true_dec_j2000) = jnow_to_j2000(true_ra_jnow, true_dec_jnow, &ts);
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
        wait_for(|| {
            mock.lock().unwrap().goto_calls.len() == expected_gotos
                && tm.is_centering_ready()
                && handle.slew_epoch() != ep
        });
        // Update simulated mount readback to the commanded offset GoTo coordinate.
        let mut st = mock.lock().unwrap();
        let last_cmd = *st.goto_calls.last().unwrap();
        st.status.ra_jnow_deg = last_cmd.0;
        st.status.dec_jnow_deg = last_cmd.1;
    }

    tm.wait_tracking_settled();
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
fn test_shutdown_and_wait_cancels_stalled_handshake() {
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let silent_port = silent.local_addr().unwrap().port();
    let accepted = Arc::new(AtomicBool::new(false));
    let accepted_c = accepted.clone();
    let _srv = spawn(move || {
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
    wait_for(|| accepted.load(Ordering::Acquire));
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
    tm.wait_state(MountUiState::Tracking);
    let aborts_before = sim.lock().unwrap().abort_calls;

    // 1) Suspend while Class B tracking: halts host tracking, preserves model, stops reconnects.
    let ep = handle.begin_suspend();
    assert_ne!(ep, 0);
    assert!(handle.wait_until_suspended(ep, Duration::from_secs(1)));
    assert!(
        sim.lock().unwrap().abort_calls > aborts_before,
        "Suspend must halt Class B host tracking"
    );
    assert_eq!(tm.state(), MountUiState::Reconnecting);
    assert_eq!(tm.notice(), None);
    // Zero reconnect attempts while suspended.
    sleep(Duration::from_millis(80));
    assert_eq!(tm.state(), MountUiState::Reconnecting);

    // Configure(Some) arriving while suspended must NOT reconnect in background.
    handle.configure(Some(MountConfig::skywatcher("127.0.0.1", 11880)));
    sleep(Duration::from_millis(60));
    assert_eq!(tm.state(), MountUiState::Reconnecting);

    // 2) Resume: reconnects, restores saved sky model, and auto-resumes Tracking on 1st solve!
    handle.resume_connection();
    tm.wait_state(MountUiState::NeedsCalibration);
    let (ra_j2000, dec_j2000) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra_j2000, dec_j2000);
    tm.wait_state(MountUiState::Tracking);

    // 3) Rapid < 1s bg->fg race: begin_suspend immediately followed by resume_connection
    //    must never leave the mount stranded suspended!
    let ep2 = handle.begin_suspend();
    handle.resume_connection();
    assert!(handle.wait_until_suspended(ep2, Duration::from_millis(200)));
    wait_for(|| {
        matches!(
            tm.state(),
            MountUiState::Tracking | MountUiState::NeedsCalibration
        )
    });

    tm.stop();
}

#[test]
fn test_reconnect_exponential_backoff_and_reset() {
    let attempts = Arc::new(Mutex::new(Vec::<Instant>::new()));
    let attempts_f = attempts.clone();
    let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _serial, _ts, _cancel| {
        attempts_f.lock().unwrap().push(Instant::now());
        Err(Error::new(
            ErrorKind::ConnectionRefused,
            "simulated offline mount",
        ))
    });
    let mut timings = fast_timings();
    timings.reconnect_backoff = Duration::from_millis(40);
    let ts = Arc::new(Timescale::default());
    let handle = MountHandle::start_internal(ts, None, factory, timings);
    let tm = TestMount { handle };

    tm.handle
        .configure(Some(MountConfig::celestron_aux("127.0.0.1", 2000)));
    wait_for(|| attempts.lock().unwrap().len() >= 4);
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
fn test_auto_centering_drift_confirmations_jump_disarm_and_align_reanchor() {
    let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;
    handle.set_site_location(Some(89.99), Some(0.0));

    // 1) Initial GoTo converges within 1' -> AutoCentering arms and keeps wants_solve == true.
    handle.goto(100.0, 20.0);
    tm.wait_centering_ready();
    tm.solve_at(100.0, 20.0);
    tm.wait_state(MountUiState::AutoCentering);
    assert!(handle.wants_solve());
    assert!(handle.is_target_lock_armed());
    assert_eq!(handle.active_target_j2000(), Some((100.0, 20.0)));
    let gotos_after_initial = mock.lock().unwrap().goto_calls.len();

    // Rejected below-horizon GoTo while AutoCentering preserves (100.0, 20.0) in active_target_j2000.
    handle.goto(0.0, -5.0);
    wait_for(|| {
        tm.notice() == Some(MountNotice::TargetAltitudeLimit)
            && handle.active_target_j2000() == Some((100.0, 20.0))
    });
    assert_eq!(tm.state(), MountUiState::AutoCentering);

    // Wait past fast cooldown (40 ms).
    sleep(Duration::from_millis(60));

    // 2) Drift <= 3.0' is ignored; 2 solves > 3.0' are not enough (needs 3).
    let ep = handle.slew_epoch();
    handle.on_solved(100.04, 20.0, ep); // 2.4' <= 3.0'
    handle.on_solved(100.12, 20.0, ep); // 7.2' (confirm 1/3)
    handle.on_solved(100.12, 20.0, ep); // 7.2' (confirm 2/3)
    sleep(Duration::from_millis(40));
    assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_after_initial);

    // 3) 3rd solve > 3.0' triggers fine recenter bump and re-arms AutoCentering on convergence.
    handle.on_solved(100.12, 20.0, ep);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() > gotos_after_initial && tm.is_centering_ready()
    });
    tm.solve_at(100.0, 20.0);
    tm.wait_state(MountUiState::AutoCentering);
    assert!(handle.is_target_lock_armed());
    let gotos_after_recenter = mock.lock().unwrap().goto_calls.len();

    // 4) 3 consecutive > 2.0° solves (manual clutch push) disarm AutoCentering -> Tracking
    //    without slewing, clear active_target_j2000, and surface notice while syncing.
    sleep(Duration::from_millis(60));
    let syncs_before_jump = mock.lock().unwrap().sync_calls.len();
    let ep2 = handle.slew_epoch();
    for _ in 0..3 {
        handle.on_solved(105.0, 20.0, ep2);
    }
    wait_for(|| !handle.is_target_lock_armed() && handle.active_target_j2000().is_none());
    wait_for(|| mock.lock().unwrap().sync_calls.len() > syncs_before_jump);
    assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_after_recenter);
    assert_eq!(tm.state(), MountUiState::Tracking);
    assert_eq!(tm.notice(), Some(MountNotice::MovedOffTarget));

    // 5) Clear target and Abort during active GoTo slews halt cleanly with no error notice and keep tracking.
    for (ra, use_clear) in [(110.0, true), (115.0, false)] {
        {
            let mut st = mock.lock().unwrap();
            st.slew_polls_remaining = 50;
            st.abort_calls = 0;
        }
        handle.goto(ra, 25.0);
        wait_for(|| tm.state() == MountUiState::Slewing && handle.is_goto_active());
        if use_clear {
            handle.clear_target();
        } else {
            handle.abort();
        }
        tm.wait_tracking_settled();
        assert!(mock.lock().unwrap().abort_calls >= 1);
        assert!(!handle.is_target_lock_armed());
        assert_eq!(handle.active_target_j2000(), None);
        assert_eq!(tm.notice(), None);
    }

    // 6) TargetPixelChanged keeps AutoCentering armed without syncing or moving motors, preserves
    //    catalog active_target_j2000 while re-anchoring onto the aligned eyepiece coordinate
    //    (even > 2.0° from camera center), and slews camera center with the offset on drift.
    handle.goto(120.0, 20.0);
    tm.wait_centering_ready();
    tm.solve_at(120.0, 20.0);
    tm.wait_state(MountUiState::AutoCentering);
    let gotos_before_align = mock.lock().unwrap().goto_calls.len();
    let syncs_before_align = mock.lock().unwrap().sync_calls.len();
    handle.notify_target_pixel_changed();
    handle.on_solved_with_center((124.0, 20.0), (120.0, 20.0), handle.slew_epoch());
    sleep(Duration::from_millis(30));
    assert_eq!(mock.lock().unwrap().sync_calls.len(), syncs_before_align);
    assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_before_align);
    assert_eq!(tm.state(), MountUiState::AutoCentering);
    assert_eq!(handle.active_target_j2000(), Some((120.0, 20.0)));

    sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
    let ep_drift = handle.slew_epoch();
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        handle.on_solved_with_center((124.2, 20.0), (120.2, 20.0), ep_drift);
    }
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() == gotos_before_align + 1 && tm.is_centering_ready()
    });
    assert!((mock.lock().unwrap().goto_calls.last().unwrap().0 - 120.0).abs() < 1.0);
    handle.on_solved_with_center((124.0, 20.0), (120.0, 20.0), handle.slew_epoch());
    tm.wait_state(MountUiState::AutoCentering);

    tm.stop();
}

#[test]
fn test_target_lock_stall_recovery_rejection_disarm_and_syncless_fallback() {
    // 1) A stalled GoTo (> 3.0' residual) still enforces the 3.0' threshold after cooldown + 3
    //    solves (recovering once backlash clears), while an explicit command rejection disarms.
    let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;
    handle.goto(100.0, 20.0);
    loop {
        tm.wait_centering_ready();
        let prev = mock.lock().unwrap().goto_calls.len();
        tm.solve_at(100.1, 20.0); // ~5.6' stuck error
        wait_for(|| {
            tm.state() == MountUiState::AutoCentering
                || (mock.lock().unwrap().goto_calls.len() > prev && tm.is_centering_ready())
        });
        if tm.state() == MountUiState::AutoCentering {
            break;
        }
    }
    assert!(handle.is_target_lock_armed());
    let gotos_after_stall = mock.lock().unwrap().goto_calls.len();
    sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
    let ep = handle.slew_epoch();
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        handle.on_solved(100.1, 20.0, ep);
    }
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() > gotos_after_stall && tm.is_centering_ready()
    });
    tm.solve_at(100.0, 20.0);
    tm.wait_state(MountUiState::AutoCentering);

    mock.lock().unwrap().goto_accepts = false;
    sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
    let ep_rej = handle.slew_epoch();
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        handle.on_solved(100.1, 20.0, ep_rej);
    }
    wait_for(|| {
        tm.state() == MountUiState::Tracking
            && !handle.is_target_lock_armed()
            && tm.notice() == Some(MountNotice::CommandRejected)
    });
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
    tm2.wait_centering_ready();
    // Pass 0 off by 0.2° triggers sync rejection + syncless offset fine GoTo.
    tm2.solve_at(100.2, 20.0);
    wait_for(|| mock2.lock().unwrap().goto_calls.len() >= 2 && tm2.is_centering_ready());
    // Converge -> AutoCentering arms despite sync_rejected == true.
    tm2.solve_at(100.0, 20.0);
    tm2.wait_state(MountUiState::AutoCentering);
    assert!(h2.is_target_lock_armed());
    let gotos_before = mock2.lock().unwrap().goto_calls.len();

    sleep(Duration::from_millis(60));
    let ep = h2.slew_epoch();
    for _ in 0..3 {
        h2.on_solved(100.12, 20.0, ep);
    }
    wait_for(|| mock2.lock().unwrap().goto_calls.len() > gotos_before);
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
    tm.wait_state(MountUiState::AtZero);
    assert_eq!(tm.notice(), None);
    assert_eq!(mock.lock().unwrap().set_zero_calls, 1);
    assert!(mock.lock().unwrap().stop_tracking_calls >= 1);

    // 2) Search Zero Position started while already AtZero slews and finishes cleanly at AtZero (goto_active=false).
    mock.lock().unwrap().slew_polls_remaining = 4;
    handle.search_zero_position();
    tm.wait_state(MountUiState::Slewing);
    assert!(!handle.is_goto_active());
    // Clearing celestial target while Homing must NOT abort Homing.
    handle.clear_target();
    wait_for(|| tm.state() == MountUiState::AtZero && !handle.is_physically_slewing());
    assert_eq!(tm.notice(), None);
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
    tm.wait_state(MountUiState::Slewing);
    handle.abort();
    wait_for(|| tm.state() == MountUiState::Connected && !handle.is_physically_slewing());
    assert_eq!(mock.lock().unwrap().start_tracking_calls, 0);
    assert!(mock.lock().unwrap().stop_tracking_calls >= 1);

    // 4) Parked mount refuses Set Zero Position with clear notice.
    mock.lock().unwrap().status.is_parked = true;
    tm.wait_state(MountUiState::Parked);
    let seq_before_park = tm.notice_seq();
    handle.set_zero_position();
    wait_for(|| {
        tm.notice_seq() > seq_before_park && tm.notice() == Some(MountNotice::CommandRejected)
    });

    // 5) Sensorless mount rejects Search Zero Position while preserving telemetry capabilities.
    {
        let mut st = mock.lock().unwrap();
        st.status.is_parked = false;
        st.can_search_zero = false;
    }
    wait_for(|| tm.state() != MountUiState::Parked);
    let search_before = mock.lock().unwrap().search_zero_calls;
    let seq_before_search = tm.notice_seq();
    handle.search_zero_position();
    wait_for(|| {
        tm.notice_seq() > seq_before_search && tm.notice() == Some(MountNotice::CommandRejected)
    });
    assert_eq!(mock.lock().unwrap().search_zero_calls, search_before);

    // 6) GotoOnly mount (e.g. HAZ31) rejects Set Zero Position without calling driver.
    mock.lock().unwrap().can_set_zero = false;
    let set_before = mock.lock().unwrap().set_zero_calls;
    let seq_before_set = tm.notice_seq();
    handle.set_zero_position();
    wait_for(|| {
        tm.notice_seq() > seq_before_set && tm.notice() == Some(MountNotice::CommandRejected)
    });
    assert_eq!(mock.lock().unwrap().set_zero_calls, set_before);

    tm.stop();
}

#[test]
fn test_target_lock_preserved_across_set_tracking_tap_manual_slew_and_abort_fence() {
    let mock = MockMountState::idle_tracking(false, 100.0, 20.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;

    let arm_at = |ra: f64| {
        handle.goto(ra, 20.0);
        tm.wait_centering_ready();
        tm.solve_at(ra, 20.0);
        tm.wait_state(MountUiState::AutoCentering);
    };
    let assert_drift_recenters_to = |ra: f64| {
        assert!(handle.is_target_lock_armed());
        let gotos_before = mock.lock().unwrap().goto_calls.len();
        let ep = handle.slew_epoch();
        for _ in 0..3 {
            handle.on_solved(ra + 0.12, 20.0, ep);
        }
        wait_for(|| mock.lock().unwrap().goto_calls.len() > gotos_before);
        tm.wait_centering_ready();
        tm.solve_at(ra, 20.0);
        tm.wait_state(MountUiState::AutoCentering);
    };
    let verify_relocked_at = |ra: f64| {
        assert!(handle.is_target_lock_armed());
        let syncs_before = mock.lock().unwrap().sync_calls.len();
        tm.solve_at(ra, 20.0);
        wait_for(|| mock.lock().unwrap().sync_calls.len() > syncs_before);
        sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
        assert_drift_recenters_to(ra);
    };
    arm_at(100.0);

    // 1) Idempotent set_tracking(true) while already tracking must preserve Target Lock seq.
    handle.set_tracking(true);
    sleep(Duration::from_millis(80));
    assert_drift_recenters_to(100.0);

    // 2) App & hand-controller movements (including > 2° slews) re-lock onto the settled sky
    //    position, and clear_target() / tracking-stop disarm both post-relock and mid-movement.
    handle.manual_slew(1, 0, 5);
    wait_for(|| tm.state() == MountUiState::Slewing);
    handle.stop_manual_slew();
    tm.wait_tracking_settled();
    verify_relocked_at(100.3);

    let set_hc = |slewing: bool| {
        let mut st = mock.lock().unwrap();
        st.slew_polls_remaining = if slewing { usize::MAX } else { 0 };
        st.status.at_zero = false;
        st.status.is_slewing = slewing;
        st.status.is_tracking = !slewing;
    };
    set_hc(true);
    tm.wait_state(MountUiState::Slewing);
    sleep(fast_timings().poll_interval_slewing * 2);
    set_hc(false);
    tm.wait_tracking_settled();
    verify_relocked_at(105.0);

    handle.clear_target();
    wait_for(|| !handle.is_target_lock_armed());

    arm_at(105.0);
    set_hc(true);
    tm.wait_state(MountUiState::Slewing);
    handle.clear_target();
    set_hc(false);
    tm.wait_tracking_settled();
    tm.solve_at(105.2, 20.0);
    assert!(!handle.is_target_lock_armed());

    // Transient `!is_tracking` poll (e.g. V3.10 `:GLS#` SYS_STOPPED settle) and `abort()` during
    // `ManualSlewing` preserve auto-centering, whereas > 2° drift while stopped disarms cleanly.
    arm_at(100.8);
    handle.manual_slew(1, 0, 5);
    tm.wait_state(MountUiState::Slewing);
    handle.abort();
    tm.wait_tracking_settled();
    mock.lock().unwrap().status.is_tracking = false;
    tm.wait_state(MountUiState::Connected);
    assert!(handle.is_target_lock_armed());
    mock.lock().unwrap().status.is_tracking = true;
    tm.wait_state(MountUiState::AutoCentering);
    verify_relocked_at(101.2);

    mock.lock().unwrap().status.is_tracking = false;
    tm.wait_state(MountUiState::Connected);
    let start_calls_before = mock.lock().unwrap().start_tracking_calls;
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        tm.solve_at(106.0, 20.0);
    }
    wait_for(|| !handle.is_target_lock_armed() && handle.active_target_j2000().is_none());
    assert_eq!(
        mock.lock().unwrap().start_tracking_calls,
        start_calls_before
    );
    mock.lock().unwrap().status.is_tracking = true;

    // Manual slew interrupting an unreached coarse GoTo disarms instead of re-anchoring mid-slew.
    mock.lock().unwrap().slew_polls_remaining = 50;
    handle.goto(130.0, 20.0);
    tm.wait_state(MountUiState::Slewing);
    handle.manual_slew(1, 0, 5);
    wait_for(|| !handle.is_goto_active() && handle.active_target_j2000().is_none());
    handle.stop_manual_slew();
    tm.wait_tracking_settled();
    assert_eq!(tm.state(), MountUiState::Tracking);

    // 3) Aborting an active slew must keep `frame_fence` (physically_slewing) raised while
    //    `start_tracking()` settles deceleration (e.g. Class B `wait_until_stopped()`).
    {
        let mut st = mock.lock().unwrap();
        st.slew_polls_remaining = 50;
        st.start_tracking_calls = 0;
        st.start_tracking_delay = Duration::from_millis(120);
    }
    handle.goto(110.0, 25.0);
    tm.wait_state(MountUiState::Slewing);
    handle.abort();
    wait_for(|| mock.lock().unwrap().start_tracking_calls >= 1);
    assert!(handle.is_physically_slewing());
    tm.wait_tracking_settled();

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
        wait_for(|| {
            mock.lock().unwrap().goto_calls.len() == expected_gotos && tm.is_centering_ready()
        });
        tm.solve_at(100.0 + err, 20.0);
    }

    tm.wait_tracking_settled();
    assert_eq!(mock.lock().unwrap().goto_calls.len(), 6);
    assert!(handle.is_target_lock_armed());
    tm.stop();
}

#[test]
fn test_class_b_physical_move_resets_cleanly_in_idle_and_mid_goto() {
    let rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.9).matrix();
    let (ts, sim, tm) = start_sim_class_b(0.5, 0.6, rot, None, 1);
    let handle = &tm.handle;

    handle.calibrate();
    drive_sim_calibration(handle, &sim, &ts);
    tm.wait_state(MountUiState::Tracking);

    // 1) Arm Target Lock on current target, then physically rotate the mount 15° (clutch slip).
    let (ra_fin, dec_fin) = solve_sim_j2000(&sim, &ts);
    handle.goto(ra_fin, dec_fin);
    tm.wait_centering_ready();
    let (ra_land, dec_land) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(ra_land, dec_land);
    wait_for(|| tm.state() == MountUiState::AutoCentering && handle.is_target_lock_armed());

    // 1a) 5° off-center target_pixel alignment must NOT reset GimbalSkyModel or stop GoTo, must
    //     center a subsequent GoTo on the off-center eyepiece, and must recenter a 1° tripod bump.
    let ep_from_ctr = |c: (f64, f64)| transport_sky_coord(0.0, 0.0, c.0, c.1, 0.0, 5.0);
    let solve_off_center = |epoch: u64| {
        let ctr = solve_sim_j2000(&sim, &ts);
        let ep = ep_from_ctr(ctr);
        handle.on_solved_with_center(ep, ctr, epoch);
        ep
    };
    let gotos_before_align = sim.lock().unwrap().goto_count;
    handle.notify_target_pixel_changed();
    let ep0 = solve_off_center(handle.slew_epoch());
    sleep(Duration::from_millis(30));
    assert_eq!(tm.state(), MountUiState::AutoCentering);
    assert_eq!(tm.notice(), None);
    assert_eq!(sim.lock().unwrap().goto_count, gotos_before_align);

    let off_tgt = ((ep0.0 + 6.0).rem_euclid(360.0), ep0.1.clamp(-60.0, 60.0));
    let assert_converges_off_center = || {
        loop {
            tm.wait_centering_ready();
            let prev = sim.lock().unwrap().goto_count;
            solve_off_center(handle.slew_epoch());
            wait_for(|| {
                tm.state() == MountUiState::AutoCentering
                    || (sim.lock().unwrap().goto_count > prev && tm.is_centering_ready())
            });
            if tm.state() == MountUiState::AutoCentering {
                break;
            }
        }
        let ep = ep_from_ctr(solve_sim_j2000(&sim, &ts));
        assert!(angular_separation_deg(ep.0, ep.1, off_tgt.0, off_tgt.1) < 1.0 / 60.0);
    };

    handle.goto(off_tgt.0, off_tgt.1);
    assert_converges_off_center();

    // 1.0° tripod-leg shift (encoders stationary) -> AutoCentering recenters eyepiece < 1'.
    sim.lock().unwrap().rot =
        *Rotation3::from_euler_angles(0.4, -0.25, 0.9 + 1.0_f64.to_radians()).matrix();
    sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
    let gotos_before_bump = sim.lock().unwrap().goto_count;
    let bump_epoch = handle.slew_epoch();
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        solve_off_center(bump_epoch);
    }
    wait_for(|| sim.lock().unwrap().goto_count > gotos_before_bump);
    assert_converges_off_center();

    let moved_rot = *Rotation3::from_euler_angles(0.4, -0.25, 0.9 + 15.0_f64.to_radians()).matrix();
    sim.lock().unwrap().rot = moved_rot;
    let (moved_ra, moved_dec) = solve_sim_j2000(&sim, &ts);
    let ep = handle.slew_epoch();
    for _ in 0..3 {
        handle.on_solved(moved_ra, moved_dec, ep);
    }
    wait_for(|| {
        tm.state() == MountUiState::Connected
            && handle.telemetry().goto_ready
            && tm.notice() == Some(MountNotice::MovedOffTarget)
    });

    // 2) Next GoTo automatically re-calibrates on the moved orientation and enters Centering.
    let tgt = (
        (moved_ra + 8.0).rem_euclid(360.0),
        moved_dec.clamp(-60.0, 60.0),
    );
    handle.goto(tgt.0, tgt.1);
    drive_sim_calibration(handle, &sim, &ts);
    tm.wait_centering_ready();

    // 3) Simulate a clutch slip mid-GoTo (before post-stop centering solve): controller must
    //    chain directly into auto-recalibration without ever showing a sync rejection notice!
    let moved_rot_2 =
        *Rotation3::from_euler_angles(0.4, -0.25, 0.9 + 35.0_f64.to_radians()).matrix();
    sim.lock().unwrap().rot = moved_rot_2;
    let (slipped_ra, slipped_dec) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(slipped_ra, slipped_dec);
    wait_for(|| tm.state() == MountUiState::Calibrating && handle.is_goto_active());
    assert_eq!(tm.notice(), None);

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

    let factory: DriverFactory = Box::new(move |cfg, _conn, _udp, _serial, _ts, cancel| {
        let port = match cfg.endpoint {
            super::super::MountEndpoint::Network { port, .. } => port,
            _ => 0,
        };
        if port == 9999 {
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
        if port == 8900 {
            connect_b_factory.fetch_add(1, Ordering::AcqRel);
        }
        Ok(Box::new(MockMountDriver {
            shared: mock_factory.clone(),
            cancel: cancel.clone(),
        }))
    });

    let handle = MountHandle::start_internal(ts, None, factory, fast_timings());
    let tm = TestMount { handle };
    let handle = &tm.handle;

    // 1) Disconnect (`configure(None)`) while `poll()` is blocked mid-slew must cancel `poll()`,
    //    route to `Teardown` (not `Reconnect`), and invoke `driver.abort()` before dropping!
    handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
    tm.wait_state(MountUiState::Tracking);
    mock.lock().unwrap().slew_polls_remaining = 50;
    handle.goto(60.0, 20.0);
    tm.wait_state(MountUiState::Slewing);
    mock.lock().unwrap().block_poll_until_cancel = true;
    wait_for(|| mock.lock().unwrap().in_blocked_poll);

    let t0 = Instant::now();
    handle.configure(None);
    wait_until(
        || {
            !mock.lock().unwrap().in_blocked_poll
                && mock.lock().unwrap().abort_calls == 1
                && tm.state() == MountUiState::Disabled
        },
        Duration::from_secs(1),
    );
    assert!(t0.elapsed() < Duration::from_millis(400));
    mock.lock().unwrap().block_poll_until_cancel = false;

    // 2) Switching endpoint while stuck in a 3s connect on `port = 9999` cancels promptly
    //    and connects `port = 8900` without waiting out the 3s timeout.
    handle.configure(Some(MountConfig::ioptron("127.0.0.1", 9999)));
    wait_for(|| in_slow_connect.load(Ordering::Acquire));
    let t_switch = Instant::now();
    handle.configure(Some(MountConfig::ioptron("127.0.0.1", 8900)));
    wait_until(
        || tm.state() == MountUiState::Tracking,
        Duration::from_secs(1),
    );
    assert!(t_switch.elapsed() < Duration::from_millis(400));
    assert_eq!(connect_b_calls.load(Ordering::Acquire), 1);

    // 3) Same-endpoint live config update (`gem_meridian_flip`) must NOT bump `config_gen`
    //    or trigger a reconnect.
    let mut live_cfg = MountConfig::ioptron("127.0.0.1", 8900);
    live_cfg.gem_meridian_flip = false;
    handle.configure(Some(live_cfg));
    sleep(Duration::from_millis(50));
    assert_eq!(connect_b_calls.load(Ordering::Acquire), 1);
    assert_eq!(tm.state(), MountUiState::Tracking);

    // 4) `shutdown()` is idempotent across repeated calls (e.g. `stop_engine_locked` + `Engine::drop`).
    assert!(handle.shutdown_and_wait(Duration::from_secs(1)));
    let (_, seq_after_first) = handle.telemetry_with_seq();
    handle.shutdown();
    let (_, seq_after_second) = handle.telemetry_with_seq();
    assert_eq!(seq_after_first, seq_after_second);
}

#[test]
fn active_estimate_tracks_slew_without_snapback_and_handles_class_a_offset() {
    const EXACT_TOL_DEG: f64 = 0.05;
    const OFFSET_TOL_DEG: f64 = 0.25;

    let ts = Arc::new(Timescale::default());
    let mock = MockMountState::idle_tracking(true, 100.0, 20.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;
    tm.wait_state(MountUiState::Tracking);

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
    tm.wait_state(MountUiState::Slewing);
    wait_for(|| {
        handle
            .active_estimate_j2000()
            .is_some_and(|(ra, dec)| angular_separation_deg(ra, dec, 120.0, 35.0) < EXACT_TOL_DEG)
    });
    tm.wait_centering_ready();
    let post_stop_est = handle
        .active_estimate_j2000()
        .expect("estimate must persist post-stop");
    assert!(angular_separation_deg(post_stop_est.0, post_stop_est.1, 120.0, 35.0) < EXACT_TOL_DEG);

    tm.solve_at(120.0, 35.0);
    assert!(handle.active_estimate_j2000().is_none());
    tm.wait_state(MountUiState::AutoCentering);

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
    tm.wait_centering_ready();
    let ep1 = handle.slew_epoch();
    let gotos_before = mock.lock().unwrap().goto_calls.len();
    handle.on_solved(140.0, 25.0, ep1);
    wait_for(|| {
        mock.lock().unwrap().goto_calls.len() > gotos_before
            && tm.is_centering_ready()
            && handle.slew_epoch() > ep1
    });
    let fine_cmd = *mock.lock().unwrap().goto_calls.last().unwrap();
    {
        let mut st = mock.lock().unwrap();
        st.status.ra_jnow_deg = fine_cmd.0;
        st.status.dec_jnow_deg = fine_cmd.1;
    }
    wait_for(|| {
        handle
            .active_estimate_j2000()
            .is_some_and(|(ra, dec)| angular_separation_deg(ra, dec, 140.0, 30.0) < OFFSET_TOL_DEG)
    });
    tm.solve_at(140.0, 30.0);
    tm.wait_state(MountUiState::AutoCentering);

    let (ra3_jnow, dec3_jnow) = j2000_to_jnow(160.0, 30.0, &ts);
    {
        let mut st = mock.lock().unwrap();
        st.slew_polls_remaining = 3;
        st.status.ra_jnow_deg = ra3_jnow;
        st.status.dec_jnow_deg = dec3_jnow;
    }
    handle.goto(160.0, 30.0);
    tm.wait_state(MountUiState::Slewing);
    let (exp_ra3, exp_dec3) = transport_sky_coord(140.0, 30.0, 140.0, 25.0, 160.0, 30.0);
    wait_for(|| {
        handle.active_estimate_j2000().is_some_and(|(ra, dec)| {
            angular_separation_deg(ra, dec, exp_ra3, exp_dec3) < OFFSET_TOL_DEG
        })
    });
}

#[test]
fn class_b_uncalibrated_suppresses_active_estimate() {
    let (_ts, _sim, tm) = start_sim_class_b(0.4, 0.7, Matrix3::identity(), None, 2);
    tm.handle.mark_slew_started();
    sleep(fast_timings().poll_interval_idle * 3);
    assert!(tm.handle.active_estimate_j2000().is_none());
}

#[test]
fn test_reconnect_mid_centering_rearms_target_lock_and_disarms_when_far_or_cleared() {
    let rot = *Rotation3::from_euler_angles(0.35, -0.2, 0.7).matrix();
    let (ts, sim, tm) = start_sim_class_b(0.5, 0.5, rot, None, 2);
    let handle = &tm.handle;
    handle.calibrate();
    drive_sim_calibration(handle, &sim, &ts);
    tm.wait_state(MountUiState::Tracking);

    // 1) Mid-centering poll failure (~0.48° residual) -> reconnect -> Solve #1 verifies
    //    restored sky model, resumes tracking, re-arms Target Lock, and recenters after cooldown.
    let (cur_ra, cur_dec) = solve_sim_j2000(&sim, &ts);
    let tgt_ra = (cur_ra + 8.0).rem_euclid(360.0);
    let tgt_dec = (cur_dec - 3.0).clamp(-70.0, 70.0);
    handle.goto(tgt_ra, tgt_dec);
    tm.wait_state(MountUiState::Slewing);
    sim.lock().unwrap().ax2 += 0.48_f64.to_radians();
    simulate_class_b_drop(&sim, &tm);
    tm.wait_state(MountUiState::NeedsCalibration);

    let (off_ra, off_dec) = solve_sim_j2000(&sim, &ts);
    let sep_before = angular_separation_deg(off_ra, off_dec, tgt_ra, tgt_dec);
    assert!(sep_before > 0.3 && sep_before < 0.7);
    tm.solve_at(off_ra, off_dec);
    wait_for(|| tm.state() == MountUiState::AutoCentering && handle.is_target_lock_armed());

    sleep(fast_timings().target_lock_cooldown + Duration::from_millis(20));
    let gotos_before_lock = sim.lock().unwrap().goto_count;
    let ep_lock = handle.slew_epoch();
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        handle.on_solved(off_ra, off_dec, ep_lock);
    }
    wait_for(|| sim.lock().unwrap().goto_count > gotos_before_lock && tm.is_centering_ready());
    let (centered_ra, centered_dec) = solve_sim_j2000(&sim, &ts);
    assert!(angular_separation_deg(centered_ra, centered_dec, tgt_ra, tgt_dec) < 0.02);
    tm.solve_at(centered_ra, centered_dec);
    tm.wait_state(MountUiState::AutoCentering);

    // 2) clear_target() or abort_if_active() during reconnect prevents Target Lock re-arm.
    simulate_class_b_drop(&sim, &tm);
    handle.abort_if_active();
    tm.wait_state(MountUiState::NeedsCalibration);
    let (v_ra, v_dec) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(v_ra, v_dec);
    tm.wait_state(MountUiState::Tracking);
    assert!(!handle.is_target_lock_armed());

    // 3) Disconnect > 2.0° from target disarms Target Lock with zero surprise slews.
    let far_tgt_ra = (v_ra + 15.0).rem_euclid(360.0);
    let (base_ax1, base_ax2) = {
        let s = sim.lock().unwrap();
        (s.ax1, s.ax2)
    };
    handle.goto(far_tgt_ra, v_dec);
    tm.wait_state(MountUiState::Slewing);
    {
        let mut s = sim.lock().unwrap();
        s.ax1 = base_ax1 + 1.0_f64.to_radians();
        s.ax2 = base_ax2;
    }
    simulate_class_b_drop(&sim, &tm);
    tm.wait_state(MountUiState::NeedsCalibration);
    let gotos_after_drop = sim.lock().unwrap().goto_count;
    let (short_ra, short_dec) = solve_sim_j2000(&sim, &ts);
    tm.solve_at(short_ra, short_dec);
    tm.wait_state(MountUiState::Tracking);
    assert!(!handle.is_target_lock_armed());
    assert_eq!(sim.lock().unwrap().goto_count, gotos_after_drop);

    tm.stop();
}

#[test]
fn test_dormant_handle_spawns_no_worker_and_drop_tears_down_active_worker() {
    let ts = Arc::new(Timescale::default());
    let dormant = MountHandle::start(ts.clone(), None);
    assert!(!dormant.is_worker_spawned());
    assert!(!dormant.is_enabled());

    // Push-To / unconfigured lifecycle calls must remain 100% dormant (zero background threads).
    assert!(!dormant.is_goto_active());
    assert!(!dormant.is_physically_slewing());
    assert_eq!(dormant.telemetry().state, MountUiState::Disabled);
    assert!(!dormant.telemetry().goto_ready);
    dormant.goto(10.0, 20.0);
    assert!(!dormant.is_goto_active());
    dormant.configure(None);
    dormant.clear_target();
    dormant.abort_if_active();
    assert_eq!(dormant.frame_fence(SystemTime::now(), 100_000), (false, 0));
    dormant.on_solved(120.0, 30.0, 0);
    let ep = dormant.begin_suspend();
    assert_eq!(ep, 0);
    assert!(dormant.wait_until_suspended(ep, WAIT_TIMEOUT));
    dormant.resume_connection();
    assert!(!dormant.is_worker_spawned());
    assert!(dormant.shutdown_and_wait(WAIT_TIMEOUT));
    assert!(!dormant.is_worker_spawned());

    // Once configured, dropping the last Arc<MountHandle> without calling shutdown() must
    // automatically cancel/abort active motion and exit the worker thread.
    let mock = MockMountState::idle_tracking(true, 45.0, 20.0);
    let mock_factory = mock.clone();
    let factory: DriverFactory = Box::new(move |_cfg, _conn, _udp, _serial, _ts, cancel| {
        Ok(Box::new(MockMountDriver {
            shared: mock_factory.clone(),
            cancel: cancel.clone(),
        }))
    });
    let active = MountHandle::start_internal(ts, None, factory, fast_timings());
    assert!(!active.is_worker_spawned());
    active.configure(Some(MountConfig::ioptron("127.0.0.1", 8899)));
    assert!(active.is_worker_spawned());
    wait_for(|| active.telemetry().state == MountUiState::Tracking);

    mock.lock().unwrap().slew_polls_remaining = 50;
    active.goto(90.0, 25.0);
    wait_for(|| active.telemetry().state == MountUiState::Slewing);
    mock.lock().unwrap().block_poll_until_cancel = true;
    wait_for(|| mock.lock().unwrap().in_blocked_poll);

    drop(active);
    wait_for(|| mock.lock().unwrap().driver_dropped);
    assert_eq!(mock.lock().unwrap().abort_calls, 1);
}

#[test]
fn test_lunar_goto_tracks_without_auto_centering_and_persists_across_manual_and_stop() {
    let mock = MockMountState::idle_tracking(true, 45.0, 20.0);
    let tm = start_mock_controller(mock.clone(), fast_timings());
    let handle = &tm.handle;
    tm.wait_state(MountUiState::Tracking);

    // 1) Lunar GoTo switches rate to Lunar, runs initial centering, and finishes in Tracking
    //    (not AutoCentering) while keeping the Moon target card visible.
    handle.goto_with_rate(100.0, 20.0, TrackingRate::Lunar);
    tm.wait_centering_ready();
    tm.solve_at(100.0, 20.0);
    tm.wait_state(MountUiState::Tracking);
    assert!(!handle.is_target_lock_armed());
    assert!(!handle.wants_solve());
    assert_eq!(handle.active_target_j2000(), Some((100.0, 20.0)));
    assert_eq!(
        mock.lock().unwrap().tracking_rates,
        vec![TrackingRate::Sidereal, TrackingRate::Lunar]
    );

    // 2) Manual crater panning preserves Lunar rate and target card; drift solves never recenter.
    let gotos_after_center = mock.lock().unwrap().goto_calls.len();
    handle.manual_slew(1, 0, 4);
    tm.wait_state(MountUiState::Slewing);
    handle.stop_manual_slew();
    tm.wait_tracking_settled();
    assert_eq!(handle.active_target_j2000(), Some((100.0, 20.0)));
    assert_eq!(
        mock.lock().unwrap().tracking_rates,
        vec![TrackingRate::Sidereal, TrackingRate::Lunar]
    );
    for _ in 0..TARGET_LOCK_CONFIRM_SOLVES {
        tm.solve_at(100.3, 20.0);
    }
    assert_eq!(mock.lock().unwrap().goto_calls.len(), gotos_after_center);
    assert_eq!(tm.state(), MountUiState::Tracking);

    // 3) Stop clears target card while maintaining Lunar rate; next normal GoTo restores Sidereal.
    handle.clear_target();
    wait_for(|| handle.active_target_j2000().is_none());
    assert_eq!(
        mock.lock().unwrap().tracking_rates,
        vec![TrackingRate::Sidereal, TrackingRate::Lunar]
    );

    handle.goto(120.0, 25.0);
    tm.wait_centering_ready();
    tm.solve_at(120.0, 25.0);
    tm.wait_state(MountUiState::AutoCentering);
    assert_eq!(
        mock.lock().unwrap().tracking_rates,
        vec![
            TrackingRate::Sidereal,
            TrackingRate::Lunar,
            TrackingRate::Sidereal
        ]
    );
}

#[test]
fn test_serial_baud_auto_probe_falls_back_to_second_baud() {
    use std::collections::VecDeque;

    struct BaudMock {
        baud: u32,
        rx: VecDeque<u8>,
    }

    impl super::super::ByteTransport for BaudMock {
        fn write_all(&mut self, buf: &[u8]) -> IoResult<()> {
            if self.baud != 9_600 {
                // Wrong baud: garbled bytes -> InvalidData on `:MountInfo#`.
                self.rx.extend(b"????");
            } else if buf == b":MountInfo#" {
                self.rx.extend(b"5035");
            } else if buf == b":GLS#" {
                self.rx.extend(b"+000000+00000021000#");
            }
            Ok(())
        }

        fn read_timeout(&mut self, buf: &mut [u8], _timeout: Duration) -> IoResult<usize> {
            let n = buf.len().min(self.rx.len());
            if n == 0 {
                return Err(Error::new(ErrorKind::TimedOut, "baud mock timeout"));
            }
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

    let tried = Arc::new(Mutex::new(Vec::<u32>::new()));
    let tried_c = tried.clone();
    let serial_conn: super::super::SerialConnector = Arc::new(move |_dev, baud, _cancel| {
        tried_c.lock().unwrap().push(baud);
        Ok(Box::new(BaudMock {
            baud,
            rx: VecDeque::new(),
        }))
    });
    let cfg = MountConfig::serial(super::super::MountProtocol::Ioptron, "0403:6001", 0);
    let ts = Arc::new(Timescale::default());
    let driver = super::default_driver_factory(
        &cfg,
        None,
        None,
        Some(&serial_conn),
        &ts,
        &MountCancel::never(),
    )
    .unwrap();
    assert_eq!(*tried.lock().unwrap(), vec![115_200, 9_600]);
    assert_eq!(driver.model_name(), "AZ Mount Pro");
}
