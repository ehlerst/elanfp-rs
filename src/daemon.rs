//! D-Bus daemon exposing `net.reactivated.Fprint` (fprintd's API) for the
//! ELAN 04f3:0903 sensor, so KDE lock screen, GNOME Settings, `pam_fprintd`,
//! and `fprintd-*` tools work unmodified.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use futures_lite::StreamExt;
use tokio::sync::mpsc;
use tracing::{error, info, warn};
use zbus::message::Header;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::{OwnedObjectPath, Value};
use zbus::{Connection, DBusError, interface};

use crate::image::FloatImage;
use crate::matcher::{NO_MATCH, extract, find_match};
use crate::sensor::{FrameSource, MIN_CALIBRATION_FW, Sensor, SensorError};
use crate::template::{
    ENROLL_TOUCHES, Enroller, FINGERS, MIN_KEYPOINTS, Store, Template, VERIFY_COVERAGE,
    VERIFY_MAX_FRAMES, VERIFY_MAX_SECONDS, VERIFY_SPACING, VerifyResult, learn_touch,
};
use crate::touch::FingerTracker;

pub const BUS_NAME: &str = "net.reactivated.Fprint";
pub const MANAGER_PATH: &str = "/net/reactivated/Fprint/Manager";
pub const DEVICE_PATH: &str = "/net/reactivated/Fprint/Device/0";
pub const DEVICE_IFACE: &str = "net.reactivated.Fprint.Device";

const POLKIT_VERIFY: &str = "net.reactivated.fprint.device.verify";
const POLKIT_ENROLL: &str = "net.reactivated.fprint.device.enroll";
const POLKIT_SETUSERNAME: &str = "net.reactivated.fprint.device.setusername";

const LEARN_SECONDS: f64 = 0.8;
const POLL_SECONDS: f64 = 0.2;

#[derive(Debug, DBusError)]
#[zbus(prefix = "net.reactivated.Fprint.Error")]
pub enum FprintError {
    #[zbus(error)]
    ZBus(zbus::Error),
    PermissionDenied(String),
    NoEnrolledPrints(String),
    AlreadyInUse(String),
    ClaimDevice(String),
    InvalidFingername(String),
    NoActionInProgress(String),
    Internal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    None,
    Verify,
    Enroll,
}

#[derive(Debug)]
enum WorkerEvent {
    Finger { present: bool, needed: bool },
    Status { status: String, done: bool },
    Finished { id: u64 },
}

struct WorkerHandle {
    id: u64,
    cancel: Arc<AtomicBool>,
    deadline: Arc<Mutex<Option<Instant>>>,
    join: Option<thread::JoinHandle<()>>,
}

impl WorkerHandle {
    fn cancel_now(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }

    fn finish_within(&self, secs: f64) {
        let mut dl = self.deadline.lock().unwrap();
        *dl = Some(Instant::now() + Duration::from_secs_f64(secs));
    }
}

struct SharedState {
    claim: Option<(String, String)>, // (bus_name, username)
    action: Action,
    worker: Option<WorkerHandle>,
    next_worker_id: u64,
    finger_present: bool,
    finger_needed: bool,
    last_call: Instant,
}

impl SharedState {
    fn new() -> Self {
        Self {
            claim: None,
            action: Action::None,
            worker: None,
            next_worker_id: 1,
            finger_present: false,
            finger_needed: false,
            last_call: Instant::now(),
        }
    }

    fn idle_seconds(&mut self) -> f64 {
        if self.claim.is_some() || self.worker.is_some() {
            self.last_call = Instant::now();
        }
        self.last_call.elapsed().as_secs_f64()
    }

    fn stop_worker(&mut self, grace_secs: f64) {
        self.action = Action::None;
        if let Some(mut w) = self.worker.take() {
            if grace_secs > 0.0 {
                w.finish_within(grace_secs);
                self.worker = Some(w);
            } else {
                w.cancel_now();
                self.finger_present = false;
                self.finger_needed = false;
            }
        }
    }

    fn release(&mut self, grace_secs: f64) {
        self.stop_worker(grace_secs);
        self.claim = None;
    }
}

// ---- Unix user lookup ----------------------------------------------------

fn username_for_uid(uid: u32) -> Option<String> {
    // SAFETY: getpwuid returns pointer to static passwd or null; we immediately copy the string.
    unsafe {
        let pw = libc::getpwuid(uid);
        if pw.is_null() || (*pw).pw_name.is_null() {
            return None;
        }
        CStr::from_ptr((*pw).pw_name)
            .to_str()
            .ok()
            .map(|s| s.to_string())
    }
}

fn canonical_username(name: &str) -> Option<String> {
    let c = CString::new(name).ok()?;
    // SAFETY: getpwnam reads NUL-terminated string, returns static passwd or null.
    unsafe {
        let pw = libc::getpwnam(c.as_ptr());
        if pw.is_null() || (*pw).pw_name.is_null() {
            return None;
        }
        CStr::from_ptr((*pw).pw_name)
            .to_str()
            .ok()
            .map(|s| s.to_string())
    }
}

// ---- D-Bus helpers -------------------------------------------------------

async fn caller_username(conn: &Connection, sender: &str) -> Result<String, FprintError> {
    let reply = conn
        .call_method(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            Some("org.freedesktop.DBus"),
            "GetConnectionUnixUser",
            &(sender,),
        )
        .await
        .map_err(|e| FprintError::PermissionDenied(format!("cannot get caller uid: {e}")))?;
    let uid: u32 = reply
        .body()
        .deserialize()
        .map_err(|e| FprintError::Internal(e.to_string()))?;
    username_for_uid(uid)
        .ok_or_else(|| FprintError::PermissionDenied(format!("unknown uid {uid}")))
}

async fn resolve_user(
    conn: &Connection,
    sender: &str,
    username: &str,
) -> Result<(String, bool), FprintError> {
    let caller = caller_username(conn, sender).await?;
    let resolved = if username.is_empty() || username == caller {
        caller.clone()
    } else {
        canonical_username(username)
            .ok_or_else(|| FprintError::PermissionDenied("No such user".into()))?
    };
    if resolved.contains('/') || resolved.starts_with('.') {
        return Err(FprintError::PermissionDenied("Invalid username".into()));
    }
    let other = resolved != caller;
    Ok((resolved, other))
}

async fn check_polkit_action(conn: &Connection, sender: &str, action: &str) -> bool {
    let mut subject_details: HashMap<&str, Value<'_>> = HashMap::new();
    subject_details.insert("name", Value::from(sender));
    let subject = ("system-bus-name", subject_details);
    let details: HashMap<&str, &str> = HashMap::new();
    let flags: u32 = 1; // AllowUserInteraction

    let res = conn
        .call_method(
            Some("org.freedesktop.PolicyKit1"),
            "/org/freedesktop/PolicyKit1/Authority",
            Some("org.freedesktop.PolicyKit1.Authority"),
            "CheckAuthorization",
            &(subject, action, details, flags, ""),
        )
        .await;

    match res {
        Ok(msg) => {
            let body: Result<(bool, bool, HashMap<String, String>), _> = msg.body().deserialize();
            match body {
                Ok((is_authorized, _, _)) => is_authorized,
                Err(e) => {
                    error!("polkit deserialize error: {e}");
                    false
                }
            }
        }
        Err(e) => {
            error!("polkit check failed for {action}: {e}");
            false
        }
    }
}

async fn authorize(
    conn: &Connection,
    use_polkit: bool,
    sender: &str,
    any_of: &[&str],
    other_user: bool,
) -> Result<(), FprintError> {
    if !use_polkit {
        if other_user {
            return Err(FprintError::PermissionDenied("Not authorized".into()));
        }
        return Ok(());
    }
    if other_user && !check_polkit_action(conn, sender, POLKIT_SETUSERNAME).await {
        return Err(FprintError::PermissionDenied("Not authorized".into()));
    }
    for action in any_of {
        if check_polkit_action(conn, sender, action).await {
            return Ok(());
        }
    }
    Err(FprintError::PermissionDenied("Not authorized".into()))
}

// ---- Sensor worker threads -----------------------------------------------

fn is_cancelled(cancel: &AtomicBool, deadline: &Mutex<Option<Instant>>) -> bool {
    if cancel.load(Ordering::SeqCst) {
        return true;
    }
    if let Some(dl) = *deadline.lock().unwrap() {
        if Instant::now() >= dl {
            return true;
        }
    }
    false
}

fn open_tracker_with_retry(
    cancel: &AtomicBool,
    deadline: &Mutex<Option<Instant>>,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
    remove_status: &str,
    cached_bg: &Arc<Mutex<Option<FloatImage>>>,
) -> Result<Option<FingerTracker<Sensor>>, SensorError> {
    let mut sensor_opt = Some(Sensor::open()?);
    let mut told = false;
    loop {
        if is_cancelled(cancel, deadline) {
            return Ok(None);
        }
        let mut s = match sensor_opt.take() {
            Some(s) => s,
            None => Sensor::open()?,
        };

        // On fw < 0x0138 (no firmware calibration), reuse the cached bare
        // background if we have one, and verify the sensor is actually bare
        // before starting so retries don't poison the background while a finger
        // is still resting on the sensor.
        if s.info.fw_version < MIN_CALIBRATION_FW {
            let cached = cached_bg.lock().unwrap().clone();
            if let Some(bg) = cached {
                if bg.width == s.info.width && bg.height == s.info.height {
                    let probe = s.read_frame()?;
                    let bg_mean: f64 =
                        bg.data.iter().map(|&v| v as f64).sum::<f64>() / bg.data.len() as f64;
                    if probe.mean() > bg_mean + 400.0 {
                        if !told {
                            let _ = tx.send(WorkerEvent::Status {
                                status: remove_status.into(),
                                done: false,
                            });
                            told = true;
                        }
                        sensor_opt = Some(s);
                        thread::sleep(Duration::from_millis(200));
                        continue;
                    }
                    return Ok(Some(FingerTracker::with_background(s, bg)));
                }
            }
        }

        match FingerTracker::new(s) {
            Ok(tracker) => {
                *cached_bg.lock().unwrap() = Some(tracker.background());
                return Ok(Some(tracker));
            }
            Err(SensorError::Calibration { .. }) => {
                if !told {
                    let _ = tx.send(WorkerEvent::Status {
                        status: remove_status.into(),
                        done: false,
                    });
                    told = true;
                }
                thread::sleep(Duration::from_millis(300));
            }
            Err(e) => return Err(e),
        }
    }
}

fn spawn_verify_worker(
    id: u64,
    tx: mpsc::UnboundedSender<WorkerEvent>,
    templates: HashMap<String, Template>,
    store: Store,
    user: String,
    cached_bg: Arc<Mutex<Option<FloatImage>>>,
) -> WorkerHandle {
    let cancel = Arc::new(AtomicBool::new(false));
    let deadline: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let c2 = cancel.clone();
    let d2 = deadline.clone();

    let join = thread::spawn(move || {
        let run = || -> Result<(), SensorError> {
            let Some(mut tracker) = open_tracker_with_retry(
                &c2,
                &d2,
                &tx,
                "verify-remove-and-retry",
                &cached_bg,
            )?
            else {
                return Ok(());
            };

            let mut templates = templates;
            loop {
                if is_cancelled(&c2, &d2) {
                    return Ok(());
                }
                let _ = tx.send(WorkerEvent::Finger {
                    present: false,
                    needed: true,
                });
                while !tracker.wait_down(Some(POLL_SECONDS))? {
                    if is_cancelled(&c2, &d2) {
                        return Ok(());
                    }
                }
                let _ = tx.send(WorkerEvent::Finger {
                    present: true,
                    needed: false,
                });

                let mut tried = 0usize;
                let mut best = NO_MATCH;
                let mut start_t: Option<f64> = None;
                let mut last_t: Option<f64> = None;
                let mut matched_finger: Option<(String, VerifyResult)> = None;
                let mut rest_frames = Vec::new();

                tracker.for_each_touch_frame(|frame| {
                    if is_cancelled(&c2, &d2) {
                        return false;
                    }
                    if let Some((_, vr)) = matched_finger {
                        if vr.teaches() {
                            rest_frames.push(frame);
                            return true;
                        }
                        return false;
                    }

                    let st = *start_t.get_or_insert(frame.time);
                    if frame.time - st > VERIFY_MAX_SECONDS || tried >= VERIFY_MAX_FRAMES {
                        return false;
                    }
                    if frame.coverage < VERIFY_COVERAGE {
                        return true;
                    }
                    if let Some(lt) = last_t {
                        if frame.time - lt < VERIFY_SPACING {
                            return true;
                        }
                    }

                    let features = extract(&frame.signal);
                    if features.len() < MIN_KEYPOINTS / 2 {
                        return true;
                    }
                    tried += 1;
                    last_t = Some(frame.time);

                    for (finger, template) in &templates {
                        let m = find_match(
                            &features,
                            template.frames.iter().chain(template.learned.iter()),
                        );
                        if m.is_better_than(&best) {
                            best = m;
                        }
                        if m.accepted() {
                            let _ = tx.send(WorkerEvent::Status {
                                status: "verify-match".into(),
                                done: true,
                            });
                            info!(
                                "match with {finger}: {} points, ridge agreement {:.2}, frame {tried}",
                                m.inliers, m.correlation
                            );
                            let vr = VerifyResult {
                                matched: true,
                                m,
                                frames_tried: tried,
                            };
                            if vr.teaches() {
                                *d2.lock().unwrap() =
                                    Some(Instant::now() + Duration::from_secs_f64(LEARN_SECONDS));
                            }
                            matched_finger = Some((finger.clone(), vr));
                            return vr.teaches();
                        }
                    }
                    true
                })?;

                if let Some((finger, vr)) = matched_finger {
                    if vr.teaches() && !rest_frames.is_empty() {
                        if let Some(tmpl) = templates.get_mut(&finger) {
                            let added = learn_touch(&rest_frames, tmpl, vr);
                            if added > 0 {
                                if let Err(e) = store.save(&user, &finger, tmpl) {
                                    warn!("failed saving learned template: {e}");
                                } else {
                                    info!(
                                        "learned {added} frames for {finger} ({} enrolled + {} learned)",
                                        tmpl.frames.len(),
                                        tmpl.learned.len()
                                    );
                                }
                            }
                        }
                    }
                    return Ok(());
                }

                if is_cancelled(&c2, &d2) {
                    return Ok(());
                }

                if tried > 0 {
                    let _ = tx.send(WorkerEvent::Status {
                        status: "verify-no-match".into(),
                        done: true,
                    });
                    info!(
                        "no match in {tried} frames: best {} points, ridge agreement {:.2}",
                        best.inliers, best.correlation
                    );
                    return Ok(());
                }

                info!("touch too light or too brief, not counted");
                let _ = tx.send(WorkerEvent::Status {
                    status: "verify-retry-scan".into(),
                    done: false,
                });
                let _ = tracker.wait_up(Some(2.0));
            }
        };

        if let Err(e) = run() {
            error!("verify sensor error: {e}");
            if !c2.load(Ordering::SeqCst) {
                let _ = tx.send(WorkerEvent::Status {
                    status: "verify-disconnected".into(),
                    done: true,
                });
            }
        }
        let _ = tx.send(WorkerEvent::Finger {
            present: false,
            needed: false,
        });
        let _ = tx.send(WorkerEvent::Finished { id });
    });

    WorkerHandle {
        id,
        cancel,
        deadline,
        join: Some(join),
    }
}

fn spawn_enroll_worker(
    id: u64,
    tx: mpsc::UnboundedSender<WorkerEvent>,
    store: Store,
    user: String,
    finger: String,
    cached_bg: Arc<Mutex<Option<FloatImage>>>,
) -> WorkerHandle {
    let cancel = Arc::new(AtomicBool::new(false));
    let deadline: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let c2 = cancel.clone();
    let d2 = deadline.clone();

    let join = thread::spawn(move || {
        let run = || -> Result<(), SensorError> {
            let Some(mut tracker) = open_tracker_with_retry(
                &c2,
                &d2,
                &tx,
                "enroll-remove-and-retry",
                &cached_bg,
            )?
            else {
                return Ok(());
            };

            let mut enroller = Enroller::new();
            while enroller.touches < ENROLL_TOUCHES {
                if is_cancelled(&c2, &d2) {
                    return Ok(());
                }
                let _ = tx.send(WorkerEvent::Finger {
                    present: false,
                    needed: true,
                });
                while !tracker.wait_down(Some(POLL_SECONDS))? {
                    if is_cancelled(&c2, &d2) {
                        return Ok(());
                    }
                }
                let _ = tx.send(WorkerEvent::Finger {
                    present: true,
                    needed: false,
                });

                let mut frames = Vec::new();
                tracker.for_each_touch_frame(|frame| {
                    if is_cancelled(&c2, &d2) {
                        return false;
                    }
                    frames.push(frame);
                    true
                })?;

                if is_cancelled(&c2, &d2) {
                    return Ok(());
                }

                let res = enroller.add_touch(&frames);
                if res.kept == 0 {
                    info!(
                        "enroll touch {}/{ENROLL_TOUCHES}: not used ({})",
                        enroller.touches, res.reason
                    );
                    let _ = tx.send(WorkerEvent::Status {
                        status: "enroll-retry-scan".into(),
                        done: false,
                    });
                } else {
                    info!(
                        "enroll touch {}/{ENROLL_TOUCHES}: kept {} frames",
                        enroller.touches, res.kept
                    );
                    if enroller.touches < ENROLL_TOUCHES {
                        let _ = tx.send(WorkerEvent::Status {
                            status: "enroll-stage-passed".into(),
                            done: false,
                        });
                    }
                }
            }

            if let Err(e) = store.save(&user, &finger, &enroller.template) {
                error!("cannot store template: {e}");
                let _ = tx.send(WorkerEvent::Status {
                    status: "enroll-failed".into(),
                    done: true,
                });
                return Ok(());
            }
            let _ = tx.send(WorkerEvent::Status {
                status: "enroll-completed".into(),
                done: true,
            });
            Ok(())
        };

        if let Err(e) = run() {
            error!("enroll sensor error: {e}");
            if !c2.load(Ordering::SeqCst) {
                let _ = tx.send(WorkerEvent::Status {
                    status: "enroll-disconnected".into(),
                    done: true,
                });
            }
        }
        let _ = tx.send(WorkerEvent::Finger {
            present: false,
            needed: false,
        });
        let _ = tx.send(WorkerEvent::Finished { id });
    });

    WorkerHandle {
        id,
        cancel,
        deadline,
        join: Some(join),
    }
}

// ---- D-Bus Interfaces ----------------------------------------------------

struct ManagerIface;

#[interface(name = "net.reactivated.Fprint.Manager")]
impl ManagerIface {
    async fn get_devices(&self) -> Vec<OwnedObjectPath> {
        vec![OwnedObjectPath::try_from(DEVICE_PATH).unwrap()]
    }

    async fn get_default_device(&self) -> OwnedObjectPath {
        OwnedObjectPath::try_from(DEVICE_PATH).unwrap()
    }
}

struct DeviceIface {
    conn: Connection,
    store: Store,
    use_polkit: bool,
    state: Arc<Mutex<SharedState>>,
    cached_bg: Arc<Mutex<Option<FloatImage>>>,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

impl DeviceIface {
    fn sender_of(header: &Header<'_>) -> Result<String, FprintError> {
        header
            .sender()
            .map(|s| s.to_string())
            .ok_or_else(|| FprintError::PermissionDenied("missing D-Bus sender".into()))
    }

    fn claimed_user(&self, sender: &str) -> Result<String, FprintError> {
        let st = self.state.lock().unwrap();
        match &st.claim {
            Some((owner, user)) if owner == sender => Ok(user.clone()),
            _ => Err(FprintError::ClaimDevice(
                "Device was not claimed before use".into(),
            )),
        }
    }

    fn touch_activity(&self) {
        self.state.lock().unwrap().last_call = Instant::now();
    }
}

#[interface(name = "net.reactivated.Fprint.Device")]
impl DeviceIface {
    async fn list_enrolled_fingers(
        &self,
        #[zbus(header)] header: Header<'_>,
        username: &str,
    ) -> Result<Vec<String>, FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let (user, other) = resolve_user(&self.conn, &sender, username).await?;
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_VERIFY], other).await?;
        let fingers = self.store.fingers(&user);
        if fingers.is_empty() {
            return Err(FprintError::NoEnrolledPrints(
                "Failed to discover prints".into(),
            ));
        }
        Ok(fingers)
    }

    async fn delete_enrolled_fingers(
        &self,
        #[zbus(header)] header: Header<'_>,
        username: &str,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let (user, other) = resolve_user(&self.conn, &sender, username).await?;
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_ENROLL], other).await?;
        {
            let mut st = self.state.lock().unwrap();
            if let Some((owner, _)) = &st.claim {
                if owner != &sender {
                    return Err(FprintError::AlreadyInUse(
                        "Device was already claimed".into(),
                    ));
                }
            }
            st.stop_worker(0.0);
        }
        self.store
            .delete(&user, None)
            .map_err(|e| FprintError::Internal(e.to_string()))
    }

    async fn delete_enrolled_fingers2(
        &self,
        #[zbus(header)] header: Header<'_>,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let user = self.claimed_user(&sender)?;
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_ENROLL], false).await?;
        self.state.lock().unwrap().stop_worker(0.0);
        self.store
            .delete(&user, None)
            .map_err(|e| FprintError::Internal(e.to_string()))
    }

    async fn delete_enrolled_finger(
        &self,
        #[zbus(header)] header: Header<'_>,
        finger_name: &str,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let user = self.claimed_user(&sender)?;
        if !FINGERS.contains(&finger_name) {
            return Err(FprintError::InvalidFingername("Invalid finger name".into()));
        }
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_ENROLL], false).await?;
        if !self.store.fingers(&user).iter().any(|f| f == finger_name) {
            return Err(FprintError::NoEnrolledPrints(
                "Fingerprint is not enrolled".into(),
            ));
        }
        self.state.lock().unwrap().stop_worker(0.0);
        self.store
            .delete(&user, Some(finger_name))
            .map_err(|e| FprintError::Internal(e.to_string()))
    }

    async fn claim(
        &self,
        #[zbus(header)] header: Header<'_>,
        username: &str,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let (user, other) = resolve_user(&self.conn, &sender, username).await?;
        authorize(
            &self.conn,
            self.use_polkit,
            &sender,
            &[POLKIT_VERIFY, POLKIT_ENROLL],
            other,
        )
        .await?;
        let mut st = self.state.lock().unwrap();
        if st.claim.is_some() {
            return Err(FprintError::AlreadyInUse(
                "Device was already claimed".into(),
            ));
        }
        st.claim = Some((sender, user));
        Ok(())
    }

    async fn release(&self, #[zbus(header)] header: Header<'_>) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let _ = self.claimed_user(&sender)?;
        let mut st = self.state.lock().unwrap();
        let learning = st.action == Action::None && st.worker.is_some();
        st.release(if learning { LEARN_SECONDS } else { 0.0 });
        Ok(())
    }

    async fn verify_start(
        &self,
        #[zbus(header)] header: Header<'_>,
        finger_name: &str,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let user = self.claimed_user(&sender)?;
        if self.state.lock().unwrap().action != Action::None {
            return Err(FprintError::AlreadyInUse(
                "Another operation is already in progress".into(),
            ));
        }
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_VERIFY], false).await?;

        let mut templates = self.store.load(&user);
        if finger_name != "any" {
            if !FINGERS.contains(&finger_name) {
                return Err(FprintError::InvalidFingername("Invalid finger name".into()));
            }
            templates.retain(|k, _| k == finger_name);
        }
        if templates.is_empty() {
            return Err(FprintError::NoEnrolledPrints(
                "No fingerprints enrolled".into(),
            ));
        }
        let selected = if templates.len() == 1 {
            templates.keys().next().unwrap().clone()
        } else {
            "any".to_string()
        };

        let worker_id = {
            let mut st = self.state.lock().unwrap();
            match &st.claim {
                Some((owner, _)) if owner == &sender => {}
                _ => {
                    return Err(FprintError::ClaimDevice(
                        "Device was not claimed before use".into(),
                    ));
                }
            }
            if st.action != Action::None {
                return Err(FprintError::AlreadyInUse(
                    "Another operation is already in progress".into(),
                ));
            }
            st.stop_worker(0.0);
            let id = st.next_worker_id;
            st.next_worker_id += 1;
            st.action = Action::Verify;
            id
        };

        // Emit VerifyFingerSelected and start the sensor worker *after* VerifyStart
        // returns its D-Bus reply; pam_fprintd ignores VerifyFingerSelected if it
        // arrives before the VerifyStart reply (which breaks kscreenlocker).
        let conn = self.conn.clone();
        let state = self.state.clone();
        let cached_bg = self.cached_bg.clone();
        let tx = self.tx.clone();
        let store = self.store.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            {
                let mut st = state.lock().unwrap();
                if st.action != Action::Verify {
                    return;
                }
                let worker =
                    spawn_verify_worker(worker_id, tx, templates, store, user, cached_bg);
                st.worker = Some(worker);
            }
            let _ = conn
                .emit_signal(
                    Some(sender.as_str()),
                    DEVICE_PATH,
                    DEVICE_IFACE,
                    "VerifyFingerSelected",
                    &(selected,),
                )
                .await;
        });
        Ok(())
    }

    async fn verify_stop(&self, #[zbus(header)] header: Header<'_>) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let _ = self.claimed_user(&sender)?;
        let mut st = self.state.lock().unwrap();
        if st.action != Action::Verify {
            return Err(FprintError::NoActionInProgress(
                "No verification in progress".into(),
            ));
        }
        st.stop_worker(LEARN_SECONDS);
        Ok(())
    }

    async fn enroll_start(
        &self,
        #[zbus(header)] header: Header<'_>,
        finger_name: &str,
    ) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let user = self.claimed_user(&sender)?;
        if !FINGERS.contains(&finger_name) {
            return Err(FprintError::InvalidFingername("Invalid finger name".into()));
        }
        if self.state.lock().unwrap().action != Action::None {
            return Err(FprintError::AlreadyInUse(
                "Another operation is already in progress".into(),
            ));
        }
        authorize(&self.conn, self.use_polkit, &sender, &[POLKIT_ENROLL], false).await?;

        let mut st = self.state.lock().unwrap();
        match &st.claim {
            Some((owner, _)) if owner == &sender => {}
            _ => {
                return Err(FprintError::ClaimDevice(
                    "Device was not claimed before use".into(),
                ));
            }
        }
        if st.action != Action::None {
            return Err(FprintError::AlreadyInUse(
                "Another operation is already in progress".into(),
            ));
        }
        st.stop_worker(0.0);
        let id = st.next_worker_id;
        st.next_worker_id += 1;
        let worker = spawn_enroll_worker(
            id,
            self.tx.clone(),
            self.store.clone(),
            user,
            finger_name.to_string(),
            self.cached_bg.clone(),
        );
        st.worker = Some(worker);
        st.action = Action::Enroll;
        Ok(())
    }

    async fn enroll_stop(&self, #[zbus(header)] header: Header<'_>) -> Result<(), FprintError> {
        self.touch_activity();
        let sender = Self::sender_of(&header)?;
        let _ = self.claimed_user(&sender)?;
        let mut st = self.state.lock().unwrap();
        if st.action != Action::Enroll {
            return Err(FprintError::NoActionInProgress(
                "No enrollment in progress".into(),
            ));
        }
        st.stop_worker(0.0);
        Ok(())
    }

    #[zbus(signal)]
    async fn verify_finger_selected(
        emitter: &SignalEmitter<'_>,
        finger_name: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn verify_status(
        emitter: &SignalEmitter<'_>,
        result: &str,
        done: bool,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn enroll_status(
        emitter: &SignalEmitter<'_>,
        result: &str,
        done: bool,
    ) -> zbus::Result<()>;

    #[zbus(property, name = "name")]
    async fn name(&self) -> String {
        "ELAN Fingerprint Sensor (elanfp-rs)".to_string()
    }

    #[zbus(property, name = "num-enroll-stages")]
    async fn num_enroll_stages(&self) -> i32 {
        ENROLL_TOUCHES as i32
    }

    #[zbus(property, name = "scan-type")]
    async fn scan_type(&self) -> String {
        "press".to_string()
    }

    #[zbus(property, name = "finger-present")]
    async fn finger_present(&self) -> bool {
        self.state.lock().unwrap().finger_present
    }

    #[zbus(property, name = "finger-needed")]
    async fn finger_needed(&self) -> bool {
        self.state.lock().unwrap().finger_needed
    }
}

pub async fn run_daemon(
    session_bus: bool,
    idle_exit_secs: f64,
    state_dir: PathBuf,
) -> anyhow::Result<()> {
    // Restrictive umask & state directory permissions (0700)
    // SAFETY: umask is always safe.
    unsafe {
        libc::umask(0o077);
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&state_dir)?;

    let conn = if session_bus {
        Connection::session().await?
    } else {
        Connection::system().await?
    };

    let state = Arc::new(Mutex::new(SharedState::new()));
    let cached_bg = Arc::new(Mutex::new(None));
    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();

    let device_iface = DeviceIface {
        conn: conn.clone(),
        store: Store::new(&state_dir),
        use_polkit: !session_bus,
        state: state.clone(),
        cached_bg,
        tx,
    };

    conn.object_server().at(MANAGER_PATH, ManagerIface).await?;
    conn.object_server().at(DEVICE_PATH, device_iface).await?;
    conn.request_name(BUS_NAME).await?;

    info!(
        "serving {BUS_NAME} on {} bus, templates in {}",
        if session_bus { "session" } else { "system" },
        state_dir.display()
    );

    // Watch for claiming client disconnect via NameOwnerChanged
    let dbus_proxy = zbus::fdo::DBusProxy::new(&conn).await?;
    let mut name_changes = dbus_proxy.receive_name_owner_changed().await?;
    let state_watch = state.clone();
    tokio::spawn(async move {
        while let Some(sig) = name_changes.next().await {
            if let Ok(args) = sig.args() {
                if args.new_owner().is_none() {
                    let mut st = state_watch.lock().unwrap();
                    let lost_owner = st
                        .claim
                        .as_ref()
                        .map(|(owner, _)| owner == args.name().as_str())
                        .unwrap_or(false);
                    if lost_owner {
                        info!("claiming client {} disconnected, releasing", args.name());
                        st.release(0.0);
                    }
                }
            }
        }
    });

    // Worker event pump -> D-Bus signals & property updates
    let conn_ev = conn.clone();
    let state_ev = state.clone();
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Finished { id } => {
                    let mut st = state_ev.lock().unwrap();
                    if st.worker.as_ref().map(|w| w.id) == Some(id) {
                        st.worker = None;
                    }
                }
                WorkerEvent::Finger { present, needed } => {
                    let changed = {
                        let mut st = state_ev.lock().unwrap();
                        let mut c: HashMap<&str, Value<'_>> = HashMap::new();
                        if st.finger_present != present {
                            st.finger_present = present;
                            c.insert("finger-present", Value::from(present));
                        }
                        if st.finger_needed != needed {
                            st.finger_needed = needed;
                            c.insert("finger-needed", Value::from(needed));
                        }
                        c
                    };
                    if !changed.is_empty() {
                        let invalidated: Vec<&str> = Vec::new();
                        let _ = conn_ev
                            .emit_signal(
                                None::<&str>,
                                DEVICE_PATH,
                                "org.freedesktop.DBus.Properties",
                                "PropertiesChanged",
                                &(DEVICE_IFACE, changed, invalidated),
                            )
                            .await;
                    }
                }
                WorkerEvent::Status { status, done } => {
                    let target = {
                        let st = state_ev.lock().unwrap();
                        let sig_name = match st.action {
                            Action::Verify => Some("VerifyStatus"),
                            Action::Enroll => Some("EnrollStatus"),
                            Action::None => None,
                        };
                        sig_name.and_then(|s| st.claim.as_ref().map(|(owner, _)| (owner.clone(), s)))
                    };
                    if let Some((owner, sig_name)) = target {
                        info!("-> {sig_name}: {status} {}", if done { "(done)" } else { "" });
                        let _ = conn_ev
                            .emit_signal(
                                Some(owner.as_str()),
                                DEVICE_PATH,
                                DEVICE_IFACE,
                                sig_name,
                                &(status, done),
                            )
                            .await;
                    }
                }
            }
        }
    });

    // Main wait loop: Ctrl-C / SIGTERM or idle timeout
    let mut idle_tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("received interrupt, shutting down");
                break;
            }
            _ = idle_tick.tick(), if idle_exit_secs > 0.0 => {
                let idle = state.lock().unwrap().idle_seconds();
                if idle >= idle_exit_secs {
                    info!("unused for {idle_exit_secs:.0}s, exiting");
                    break;
                }
            }
        }
    }

    state.lock().unwrap().stop_worker(0.0);
    Ok(())
}
