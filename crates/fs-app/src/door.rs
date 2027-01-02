//! The door: the one way another process on this machine talks to the
//! application.
//!
//! * Length-prefixed binary frames on `127.0.0.1`, deliberately not HTTP, so a
//!   web page cannot reach it by cross-site request or DNS rebinding.
//! * A fresh 128-bit token per run, compared in constant time.
//! * The grants are read again for every request.
//! * There is no verb that types or pastes. A recording started through the
//!   door turns the microphone indicator on first, and is bounded in time.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fs_core::{DoorCapability, DoorRequest, DoorResponse, FsError, SecretText};
use fs_settings::{McpGrants, Settings};
use log::{debug, warn};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::files::is_supported_audio;
use crate::util::{constant_time_eq, random_token};

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 256 * 1024;
pub const DEFAULT_DICTATION_MS: u64 = 30_000;
pub const MAX_DICTATION_MS: u64 = 120_000;
const MIN_DICTATION_MS: u64 = 100;
pub const MAX_HISTORY_RESULTS: u32 = 50;
const MAX_STATS_DAYS: u32 = 365;
const MAX_SPEAK_CHARS: usize = 4_000;
const MAX_NAME_CHARS: usize = 500;
const MAX_CONNECTIONS: usize = 8;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest a client waits: a long file takes a while.
const REPLY_TIMEOUT: Duration = Duration::from_secs(600);
/// The error code of a request whose backend call panicked.
const BACKEND_PANIC: &str = "door.backend_panic";
/// Links followed in one path before it is taken for a loop.
const MAX_LINK_HOPS: usize = 32;

fn default_history_limit() -> u32 {
    10
}

fn default_stats_days() -> u32 {
    30
}

/// Everything the door can be asked. A superset of [`DoorRequest`] with the
/// same wire form.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DoorVerb {
    Ping,
    Status,
    Explain,
    ListModels,
    ModelSelect {
        model_id: String,
    },
    TranscribeFile {
        path: String,
        #[serde(default)]
        language: Option<String>,
    },
    ReadHistory {
        #[serde(default)]
        query: Option<String>,
        #[serde(default = "default_history_limit")]
        limit: u32,
    },
    Stats {
        #[serde(default = "default_stats_days")]
        days: u32,
    },
    /// Records until the speaker stops or the time runs out, and returns the
    /// text.
    DictateOnce {
        #[serde(default)]
        max_duration_ms: Option<u64>,
    },
    DictateStart {
        #[serde(default)]
        max_duration_ms: Option<u64>,
    },
    DictateStop,
    DictateCancel,
    Speak {
        text: String,
        #[serde(default)]
        voice: Option<String>,
    },
    StopSpeaking,
}

impl From<DoorRequest> for DoorVerb {
    fn from(request: DoorRequest) -> Self {
        match request {
            DoorRequest::Ping => Self::Ping,
            DoorRequest::Status => Self::Status,
            DoorRequest::ListModels => Self::ListModels,
            DoorRequest::TranscribeFile { path, language } => {
                Self::TranscribeFile { path, language }
            }
            DoorRequest::DictateOnce { max_duration_ms } => Self::DictateOnce { max_duration_ms },
            DoorRequest::ReadHistory { query, limit } => Self::ReadHistory { query, limit },
        }
    }
}

/// What the user has allowed, as of now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorGrants {
    /// The master switch.
    pub enabled: bool,
    pub grants: McpGrants,
    /// Neither has a stored setting yet, so both stay off unless the
    /// application says otherwise.
    pub model_select: bool,
    pub speak: bool,
}

impl DoorGrants {
    #[must_use]
    pub fn from_settings(settings: &Settings) -> Self {
        Self {
            enabled: settings.app.mcp_enabled,
            grants: settings.app.mcp_grants,
            model_select: false,
            speak: false,
        }
    }

    fn allows(&self, verb: &DoorVerb) -> bool {
        self.enabled
            && match verb {
                DoorVerb::Ping => true,
                DoorVerb::Status | DoorVerb::Explain | DoorVerb::ListModels => {
                    self.grants.get_status
                }
                DoorVerb::ReadHistory { .. } | DoorVerb::Stats { .. } => self.grants.read_history,
                DoorVerb::TranscribeFile { .. } => self.grants.transcribe_file,
                DoorVerb::DictateOnce { .. } | DoorVerb::DictateStart { .. } => {
                    self.grants.start_recording
                }
                DoorVerb::DictateStop | DoorVerb::DictateCancel => self.grants.stop_recording,
                DoorVerb::ModelSelect { .. } => self.model_select,
                DoorVerb::Speak { .. } | DoorVerb::StopSpeaking => self.speak,
            }
    }
}

fn capability(verb: &DoorVerb) -> Option<DoorCapability> {
    match verb {
        DoorVerb::Status | DoorVerb::Explain => Some(DoorCapability::Status),
        DoorVerb::ListModels => Some(DoorCapability::ListModels),
        DoorVerb::ReadHistory { .. } | DoorVerb::Stats { .. } => Some(DoorCapability::ReadHistory),
        DoorVerb::TranscribeFile { .. } => Some(DoorCapability::TranscribeFile),
        DoorVerb::DictateOnce { .. } | DoorVerb::DictateStart { .. } => {
            Some(DoorCapability::DictateOnce)
        }
        _ => None,
    }
}

/// The application behind the door. It receives only requests that were
/// authenticated, granted and bounded.
pub trait DoorBackend: Send + Sync {
    /// Read on every request.
    fn grants(&self) -> DoorGrants;

    /// Shows or hides the visible "microphone is on" indicator.
    ///
    /// # Errors
    /// When it cannot be shown; nothing is recorded then.
    fn set_mic_indicator(&self, on: bool) -> Result<(), FsError>;

    /// `DictateOnce` blocks until the take is done or cancelled and must stop
    /// at its `max_duration_ms`.
    ///
    /// # Errors
    /// Why the request could not be carried out.
    fn perform(&self, verb: &DoorVerb) -> Result<Value, FsError>;
}

/// Whether a link's target leaves this machine or names a device. Verbatim
/// targets are local only when they name a drive or a volume.
fn remote_target(target: &str) -> bool {
    let target = target.replace('/', "\\");
    match target
        .strip_prefix("\\\\?\\")
        .or_else(|| target.strip_prefix("\\??\\"))
    {
        Some(rest) => !(rest.as_bytes().get(1) == Some(&b':') || rest.starts_with("Volume{")),
        None => target.starts_with("\\\\"),
    }
}

/// Follows the links of `path` one step at a time and refuses a remote target
/// before anything opens it: resolving the path as a whole would already have
/// contacted the server.
fn refuse_remote_links(path: &Path) -> Result<(), FsError> {
    let parts = |path: &Path| -> VecDeque<OsString> {
        path.components()
            .map(|c| c.as_os_str().to_owned())
            .collect()
    };
    let mut rest = parts(path);
    let mut walked = PathBuf::new();
    let mut hops = 0;
    while let Some(part) = rest.pop_front() {
        walked.push(part);
        // Fails for everything that is not a link.
        let Ok(target) = std::fs::read_link(&walked) else {
            continue;
        };
        if remote_target(&target.to_string_lossy()) {
            return Err(FsError::new(
                "door.path",
                "network and device paths are not allowed",
            ));
        }
        hops += 1;
        if hops > MAX_LINK_HOPS {
            return Err(FsError::new("door.path", "too many links"));
        }
        // A relative target starts where the link is. The result may hold
        // links of its own, so it is walked from the start.
        walked.pop();
        let mut next = parts(&walked.join(target));
        next.append(&mut rest);
        rest = next;
        walked = PathBuf::new();
    }
    Ok(())
}

/// Accepts an absolute path to a local audio file. UNC and device paths are
/// refused before anything touches them: opening one would send the user's
/// network credentials to whoever the path names.
///
/// # Errors
/// Why the path is not acceptable.
pub fn checked_audio_path(raw: &str) -> Result<PathBuf, FsError> {
    let refuse = |why: &str| Err(FsError::new("door.path", why.to_owned()));
    let network = |path: &str| {
        let slashes = path.replace('/', "\\");
        slashes.starts_with("\\\\") || slashes.starts_with("\\??\\")
    };
    if raw.is_empty() || raw.contains('\0') {
        return refuse("the path is empty or malformed");
    }
    if network(raw) {
        return refuse("network and device paths are not allowed");
    }
    let path = Path::new(raw);
    if !path.is_absolute() {
        return refuse("the path must be absolute");
    }
    // `C:\file.txt:stream.wav` names an alternate data stream.
    if cfg!(windows) && raw.get(2..).is_some_and(|rest| rest.contains(':')) {
        return refuse("alternate data streams are not allowed");
    }
    if !is_supported_audio(path) {
        return refuse("not a supported audio file");
    }
    // Links and mapped drives can still lead to a share.
    refuse_remote_links(path)?;
    let resolved = std::fs::canonicalize(path)
        .map_err(|e| FsError::from_io("door.path", "the file cannot be read", e))?;
    let text = resolved
        .to_str()
        .ok_or_else(|| FsError::new("door.path", "the path is not valid Unicode"))?;
    let local = text.strip_prefix("\\\\?\\").unwrap_or(text);
    if local.starts_with("UNC\\") || network(local) {
        return refuse("network and device paths are not allowed");
    }
    let local = PathBuf::from(local);
    if !is_supported_audio(&local) || !local.is_file() {
        return refuse("not a supported audio file");
    }
    Ok(local)
}

fn short(text: &str, limit: usize, what: &str) -> Result<(), FsError> {
    if text.chars().count() > limit {
        return Err(FsError::new("door.too_long", format!("{what} is too long")));
    }
    Ok(())
}

/// Applies the limits to a request's arguments.
fn bounded(verb: DoorVerb) -> Result<DoorVerb, FsError> {
    let duration = |ms: Option<u64>| {
        Some(
            ms.unwrap_or(DEFAULT_DICTATION_MS)
                .clamp(MIN_DICTATION_MS, MAX_DICTATION_MS),
        )
    };
    Ok(match verb {
        DoorVerb::TranscribeFile { path, language } => {
            if let Some(language) = &language {
                short(language, 16, "the language")?;
            }
            let path = checked_audio_path(&path)?;
            DoorVerb::TranscribeFile {
                path: path.to_string_lossy().into_owned(),
                language,
            }
        }
        DoorVerb::ReadHistory { query, limit } => {
            if let Some(query) = &query {
                short(query, MAX_NAME_CHARS, "the query")?;
            }
            DoorVerb::ReadHistory {
                query,
                limit: limit.clamp(1, MAX_HISTORY_RESULTS),
            }
        }
        DoorVerb::Stats { days } => DoorVerb::Stats {
            days: days.clamp(1, MAX_STATS_DAYS),
        },
        DoorVerb::DictateOnce { max_duration_ms } => DoorVerb::DictateOnce {
            max_duration_ms: duration(max_duration_ms),
        },
        DoorVerb::DictateStart { max_duration_ms } => DoorVerb::DictateStart {
            max_duration_ms: duration(max_duration_ms),
        },
        DoorVerb::ModelSelect { model_id } => {
            short(&model_id, MAX_NAME_CHARS, "the model id")?;
            DoorVerb::ModelSelect { model_id }
        }
        DoorVerb::Speak { text, voice } => {
            short(&text, MAX_SPEAK_CHARS, "the text")?;
            if let Some(voice) = &voice {
                short(voice, MAX_NAME_CHARS, "the voice")?;
            }
            DoorVerb::Speak { text, voice }
        }
        other => other,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dictation {
    Idle,
    /// Starting or being stopped. Nothing else may start, and the indicator
    /// may be on.
    Busy,
    /// A `DictateOnce` is blocked in the backend; only its own thread ends it.
    Once(u64),
    /// A started recording waiting for stop, cancel or its time limit.
    Session(u64),
}

struct Microphone {
    state: Dictation,
    next_id: u64,
}

/// Request handling, shared by every connection.
struct Door {
    backend: Arc<dyn DoorBackend>,
    microphone: Mutex<Microphone>,
    changed: Condvar,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs a backend call, turning a panic into an error: a request thread that
/// unwound would leave the microphone reserved for good.
fn guarded<T>(call: impl FnOnce() -> Result<T, FsError>) -> Result<T, FsError> {
    panic::catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| {
        Err(FsError::new(
            BACKEND_PANIC,
            "the application failed while carrying out the request",
        ))
    })
}

impl Door {
    fn new(backend: Arc<dyn DoorBackend>) -> Self {
        Self {
            backend,
            microphone: Mutex::new(Microphone {
                state: Dictation::Idle,
                next_id: 0,
            }),
            changed: Condvar::new(),
        }
    }

    fn handle(self: &Arc<Self>, verb: DoorVerb) -> DoorResponse {
        let grants = self.backend.grants();
        if !grants.allows(&verb) {
            return DoorResponse::Denied {
                reason: if grants.enabled {
                    "not allowed by the user's settings".to_owned()
                } else {
                    "remote control is switched off in the settings".to_owned()
                },
                required_capability: capability(&verb),
            };
        }
        let result = bounded(verb).and_then(|verb| match verb {
            DoorVerb::Ping => Ok(json!({ "protocol_version": PROTOCOL_VERSION })),
            DoorVerb::DictateOnce { max_duration_ms } => self.dictate_once(&verb, max_duration_ms),
            DoorVerb::DictateStart { max_duration_ms } => {
                self.dictate_start(&verb, max_duration_ms)
            }
            DoorVerb::DictateStop | DoorVerb::DictateCancel => self.dictate_end(&verb),
            _ => self.perform(&verb),
        });
        match result {
            Ok(payload) => DoorResponse::Ok { payload },
            Err(e) => DoorResponse::Error {
                code: e.code().to_owned(),
                message: e.message().to_owned(),
                remedy: e.remedy().map(str::to_owned),
            },
        }
    }

    fn perform(&self, verb: &DoorVerb) -> Result<Value, FsError> {
        guarded(|| self.backend.perform(verb))
    }

    fn indicator(&self, on: bool) -> Result<(), FsError> {
        guarded(|| self.backend.set_mic_indicator(on))
    }

    /// A start that panicked may have opened the microphone all the same.
    fn cancel_if_panicked(&self, result: &Result<Value, FsError>) {
        if result.as_ref().is_err_and(|e| e.code() == BACKEND_PANIC) {
            self.cancel_backend();
        }
    }

    /// Reserves the microphone and shows the indicator.
    fn reserve(&self) -> Result<u64, FsError> {
        let id = {
            let mut microphone = lock(&self.microphone);
            if microphone.state != Dictation::Idle {
                return Err(FsError::new("door.busy", "a recording is already running"));
            }
            microphone.next_id += 1;
            microphone.state = Dictation::Busy;
            microphone.next_id
        };
        if let Err(e) = self.indicator(true) {
            self.finish(id);
            return Err(e);
        }
        Ok(id)
    }

    fn set(&self, state: Dictation) {
        lock(&self.microphone).state = state;
        self.changed.notify_all();
    }

    /// Calls `expired` if the state is still `watched` after `limit`. One
    /// short-lived thread per door recording.
    fn watch(
        self: &Arc<Self>,
        watched: Dictation,
        limit: Duration,
        expired: impl FnOnce(&Self) + Send + 'static,
    ) {
        let door = Arc::clone(self);
        std::thread::spawn(move || {
            let guard = lock(&door.microphone);
            let (guard, waited) = door
                .changed
                .wait_timeout_while(guard, limit, |m| m.state == watched)
                .unwrap_or_else(PoisonError::into_inner);
            drop(guard);
            if waited.timed_out() {
                warn!("A recording started through the door reached its time limit");
                expired(&door);
            }
        });
    }

    fn cancel_backend(&self) {
        if let Err(e) = self.perform(&DoorVerb::DictateCancel) {
            warn!("Could not cancel the recording: {e}");
        }
    }

    /// Takes over ending session `id`; only one caller succeeds.
    fn claim(&self, id: u64) -> bool {
        let mut microphone = lock(&self.microphone);
        let mine = microphone.state == Dictation::Session(id);
        if mine {
            microphone.state = Dictation::Busy;
            self.changed.notify_all();
        }
        mine
    }

    /// Hides the indicator and frees the microphone.
    fn finish(&self, id: u64) {
        if let Err(e) = self.indicator(false) {
            warn!("Could not hide the microphone indicator: {e}");
        }
        debug!("Door recording {id} ended");
        self.set(Dictation::Idle);
    }

    fn dictate_once(
        self: &Arc<Self>,
        verb: &DoorVerb,
        max_ms: Option<u64>,
    ) -> Result<Value, FsError> {
        // The backend stops at the limit itself; this is the backstop.
        let limit =
            Duration::from_millis(max_ms.unwrap_or(DEFAULT_DICTATION_MS)) + Duration::from_secs(5);
        let id = self.reserve()?;
        self.set(Dictation::Once(id));
        self.watch(Dictation::Once(id), limit, Self::cancel_backend);
        let result = self.perform(verb);
        self.cancel_if_panicked(&result);
        // Only now is it certain that nothing records, so only now does the
        // indicator go off.
        self.finish(id);
        result
    }

    fn dictate_start(
        self: &Arc<Self>,
        verb: &DoorVerb,
        max_ms: Option<u64>,
    ) -> Result<Value, FsError> {
        let id = self.reserve()?;
        // Stays `Busy` until the backend has started, so a stop cannot overtake
        // the start and leave a recording without its indicator.
        let result = self.perform(verb);
        if result.is_err() {
            self.cancel_if_panicked(&result);
            self.finish(id);
            return result;
        }
        self.set(Dictation::Session(id));
        let limit = Duration::from_millis(max_ms.unwrap_or(DEFAULT_DICTATION_MS));
        self.watch(Dictation::Session(id), limit, move |door| {
            if door.claim(id) {
                door.cancel_backend();
                door.finish(id);
            }
        });
        result
    }

    /// Stop or cancel, only for a recording the door itself started.
    fn dictate_end(&self, verb: &DoorVerb) -> Result<Value, FsError> {
        let not_recording = || {
            FsError::new(
                "door.not_recording",
                "no recording started through the door is running",
            )
        };
        let state = lock(&self.microphone).state;
        let id = match state {
            // The blocked call returns by itself and cleans up.
            Dictation::Once(_) => return self.perform(verb),
            Dictation::Session(id) if self.claim(id) => id,
            _ => return Err(not_recording()),
        };
        let result = self.perform(verb);
        if result.is_err()
            && *verb == DoorVerb::DictateStop
            && let Err(e) = self.perform(&DoorVerb::DictateCancel)
        {
            warn!("Could not cancel after a failed stop: {e}");
        }
        self.finish(id);
        result
    }

    /// Ends whatever the door is recording.
    fn shut(&self) {
        let _ = self.dictate_end(&DoorVerb::DictateCancel);
    }
}

#[derive(Serialize, Deserialize)]
struct Envelope {
    token: String,
    request: DoorVerb,
}

fn write_frame(stream: &mut TcpStream, body: &[u8]) -> io::Result<()> {
    let length = u32::try_from(body.len()).map_err(|_| io::ErrorKind::InvalidData)?;
    stream.write_all(&length.to_be_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// `read_exact` with one deadline for the whole buffer, so a peer cannot hold
/// a connection by sending a byte at a time.
fn read_by(stream: &mut TcpStream, buffer: &mut [u8], deadline: Instant) -> io::Result<()> {
    let mut filled = 0;
    while filled < buffer.len() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left))?;
        match stream.read(&mut buffer[filled..]) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => filled += read,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_frame(stream: &mut TcpStream, limit: usize, deadline: Instant) -> io::Result<Vec<u8>> {
    let mut length = [0_u8; 4];
    read_by(stream, &mut length, deadline)?;
    let length = u32::from_be_bytes(length) as usize;
    // An HTTP request line reads as a length far over the limit.
    if length > limit {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut body = vec![0; length];
    read_by(stream, &mut body, deadline)?;
    Ok(body)
}

fn encode(response: &DoorResponse) -> Vec<u8> {
    let body = serde_json::to_vec(response).unwrap_or_default();
    if body.len() <= MAX_RESPONSE_BYTES && !body.is_empty() {
        return body;
    }
    serde_json::to_vec(&DoorResponse::Error {
        code: "door.too_large".to_owned(),
        message: "the result is too large to send".to_owned(),
        remedy: Some("Ask for less".to_owned()),
    })
    .unwrap_or_default()
}

/// One request, one reply, then the connection closes.
fn serve_connection(door: &Arc<Door>, token: &SecretText, mut stream: TcpStream) -> io::Result<()> {
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let body = read_frame(&mut stream, MAX_REQUEST_BYTES, Instant::now() + IO_TIMEOUT)?;
    let response = match serde_json::from_slice::<Envelope>(&body) {
        Ok(envelope) if constant_time_eq(envelope.token.as_bytes(), token.expose().as_bytes()) => {
            door.handle(envelope.request)
        }
        Ok(_) => DoorResponse::Denied {
            reason: "wrong token".to_owned(),
            required_capability: None,
        },
        // Says nothing to a peer that has not shown the token.
        Err(_) => return Err(io::ErrorKind::InvalidData.into()),
    };
    write_frame(&mut stream, &encode(&response))
}

/// One of the [`MAX_CONNECTIONS`], given back even if its thread unwinds.
struct Connection(Arc<AtomicUsize>);

impl Drop for Connection {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The listening door. Dropping it closes it.
pub struct DoorServer {
    door: Arc<Door>,
    address: SocketAddr,
    token: SecretText,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl DoorServer {
    /// Listens on a free loopback port with a fresh token. One thread waits for
    /// connections; each request gets its own.
    ///
    /// # Errors
    /// When no port can be opened or the system has no randomness to offer.
    pub fn start(backend: Arc<dyn DoorBackend>) -> Result<Self, FsError> {
        let token = SecretText::new(random_token()?);
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .map_err(|e| FsError::from_io("door.bind", "could not listen", e))?;
        let address = listener
            .local_addr()
            .map_err(|e| FsError::from_io("door.bind", "could not listen", e))?;
        let door = Arc::new(Door::new(backend));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let door = Arc::clone(&door);
            let stop = Arc::clone(&stop);
            let token = token.clone();
            let active = Arc::new(AtomicUsize::new(0));
            std::thread::Builder::new()
                .name("fs-door".to_owned())
                .spawn(move || {
                    for stream in listener.incoming() {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let Ok(stream) = stream else {
                            std::thread::sleep(Duration::from_millis(100));
                            continue;
                        };
                        if active.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
                            active.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        let connection = Connection(Arc::clone(&active));
                        let door = Arc::clone(&door);
                        let token = token.clone();
                        std::thread::spawn(move || {
                            let _connection = connection;
                            if let Err(e) = serve_connection(&door, &token, stream) {
                                debug!("Door connection dropped: {e}");
                            }
                        });
                    }
                })
                .map_err(|e| FsError::from_io("door.thread", "could not start", e))?
        };
        Ok(Self {
            door,
            address,
            token,
            stop,
            thread: Some(thread),
        })
    }

    #[must_use]
    pub fn address(&self) -> SocketAddr {
        self.address
    }

    #[must_use]
    pub fn token(&self) -> &SecretText {
        &self.token
    }

    #[must_use]
    pub fn client(&self) -> DoorClient {
        DoorClient {
            address: self.address,
            token: self.token.clone(),
        }
    }

    /// Writes the file a local client reads to find this door. It is removed
    /// when the guard is dropped.
    ///
    /// # Errors
    /// When the file cannot be written privately.
    pub fn publish(&self, path: &Path) -> Result<DiscoveryGuard, FsError> {
        let discovery = Discovery {
            pid: std::process::id(),
            address: self.address.to_string(),
            token: self.token.expose().to_owned(),
            protocol_version: PROTOCOL_VERSION,
        };
        let failed = |e| FsError::from_io("door.discovery", "could not publish the door", e);
        let body = serde_json::to_vec(&discovery)
            .map_err(|e| FsError::new("door.discovery", e.to_string()))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        let temporary = path.with_extension(format!("tmp-{}", discovery.pid));
        let _ = std::fs::remove_file(&temporary);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary).map_err(failed)?;
        file.write_all(&body).map_err(failed)?;
        drop(file);
        std::fs::rename(&temporary, path).map_err(failed)?;
        Ok(DiscoveryGuard {
            path: path.to_path_buf(),
            token: self.token.clone(),
        })
    }
}

impl Drop for DoorServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Wakes the accept loop so it sees the flag.
        let woke = TcpStream::connect_timeout(&self.address, Duration::from_secs(1)).is_ok();
        if let Some(thread) = self.thread.take()
            && woke
        {
            let _ = thread.join();
        }
        self.door.shut();
    }
}

#[derive(Serialize, Deserialize)]
struct Discovery {
    pid: u32,
    address: String,
    token: String,
    protocol_version: u32,
}

/// Removes the discovery file, unless a newer door has replaced it.
pub struct DiscoveryGuard {
    path: PathBuf,
    token: SecretText,
}

impl Drop for DiscoveryGuard {
    fn drop(&mut self) {
        let ours = std::fs::read(&self.path)
            .ok()
            .and_then(|body| serde_json::from_slice::<Discovery>(&body).ok())
            .is_some_and(|d| d.token == self.token.expose());
        if ours {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// The calling side.
#[derive(Clone)]
pub struct DoorClient {
    address: SocketAddr,
    token: SecretText,
}

impl DoorClient {
    /// Reads the discovery file a running application published.
    ///
    /// # Errors
    /// When there is none, it is damaged, or it points off this machine.
    pub fn from_discovery(path: &Path) -> Result<Self, FsError> {
        let not_running = || {
            FsError::new("door.unavailable", "the application is not reachable")
                .with_remedy("Start it and switch remote control on in the settings")
        };
        let body = std::fs::read(path).map_err(|_| not_running())?;
        let discovery: Discovery = serde_json::from_slice(&body).map_err(|_| not_running())?;
        let address: SocketAddr = discovery.address.parse().map_err(|_| not_running())?;
        if !address.ip().is_loopback() || discovery.protocol_version != PROTOCOL_VERSION {
            return Err(not_running());
        }
        Ok(Self {
            address,
            token: SecretText::new(discovery.token),
        })
    }

    /// Sends one request and waits for the reply.
    ///
    /// # Errors
    /// When the door cannot be reached or the reply is unreadable. A refusal is
    /// a reply, not an error.
    pub fn call(&self, verb: DoorVerb) -> Result<DoorResponse, FsError> {
        let failed =
            |e| FsError::from_io("door.unavailable", "the application is not reachable", e);
        let mut stream = TcpStream::connect_timeout(&self.address, IO_TIMEOUT).map_err(failed)?;
        stream.set_write_timeout(Some(IO_TIMEOUT)).map_err(failed)?;
        let body = serde_json::to_vec(&Envelope {
            token: self.token.expose().to_owned(),
            request: verb,
        })
        .map_err(|e| FsError::new("door.request", e.to_string()))?;
        if body.len() > MAX_REQUEST_BYTES {
            return Err(FsError::new("door.too_long", "the request is too large"));
        }
        write_frame(&mut stream, &body).map_err(failed)?;
        let reply = read_frame(
            &mut stream,
            MAX_RESPONSE_BYTES,
            Instant::now() + REPLY_TIMEOUT,
        )
        .map_err(failed)?;
        serde_json::from_slice(&reply).map_err(|e| FsError::new("door.reply", e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TempDir;

    #[derive(Default)]
    struct Fake {
        grants: Mutex<DoorGrants>,
        log: Mutex<Vec<String>>,
        no_indicator: AtomicBool,
        panic_in_grants: AtomicBool,
        panic_in_dictate: AtomicBool,
        panic_in_status: AtomicBool,
    }

    impl Fake {
        fn log(&self) -> Vec<String> {
            lock(&self.log).clone()
        }
    }

    impl DoorBackend for Fake {
        fn grants(&self) -> DoorGrants {
            assert!(!self.panic_in_grants.load(Ordering::Relaxed), "grants");
            *lock(&self.grants)
        }

        fn set_mic_indicator(&self, on: bool) -> Result<(), FsError> {
            if on && self.no_indicator.load(Ordering::Relaxed) {
                return Err(FsError::new("ui.indicator", "no indicator"));
            }
            lock(&self.log).push(format!("indicator {on}"));
            Ok(())
        }

        fn perform(&self, verb: &DoorVerb) -> Result<Value, FsError> {
            lock(&self.log).push(format!("{verb:?}"));
            match verb {
                DoorVerb::Status => {
                    assert!(!self.panic_in_status.load(Ordering::Relaxed), "status");
                }
                DoorVerb::DictateStart { .. } | DoorVerb::DictateOnce { .. } => {
                    assert!(!self.panic_in_dictate.load(Ordering::Relaxed), "dictate");
                }
                _ => {}
            }
            Ok(json!({ "done": true }))
        }
    }

    fn everything() -> DoorGrants {
        DoorGrants {
            enabled: true,
            grants: McpGrants {
                start_recording: true,
                stop_recording: true,
                get_status: true,
                read_history: true,
                transcribe_file: true,
            },
            model_select: true,
            speak: true,
        }
    }

    fn open(grants: DoorGrants) -> (Arc<Fake>, DoorServer) {
        let fake = Arc::new(Fake::default());
        *lock(&fake.grants) = grants;
        let server = DoorServer::start(fake.clone()).unwrap();
        (fake, server)
    }

    fn denied(response: &DoorResponse) -> bool {
        matches!(response, DoorResponse::Denied { .. })
    }

    fn code(response: &DoorResponse) -> &str {
        match response {
            DoorResponse::Error { code, .. } => code,
            _ => "",
        }
    }

    #[test]
    fn a_wrong_token_reaches_nothing() {
        let (fake, server) = open(everything());
        let intruder = DoorClient {
            address: server.address(),
            token: SecretText::new("0".repeat(32)),
        };
        assert!(denied(&intruder.call(DoorVerb::Status).unwrap()));
        assert!(fake.log().is_empty());
        assert_eq!(server.token().expose().len(), 32);
    }

    #[test]
    fn http_gets_no_answer() {
        let (fake, server) = open(everything());
        let mut stream = TcpStream::connect(server.address()).unwrap();
        stream
            .write_all(b"POST / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut reply = Vec::new();
        // Closed or reset; either way not a byte of answer.
        let _ = stream.read_to_end(&mut reply);
        assert!(reply.is_empty());
        assert!(fake.log().is_empty());
    }

    #[test]
    fn grants_are_read_on_every_request() {
        let (fake, server) = open(DoorGrants {
            enabled: true,
            ..DoorGrants::default()
        });
        let client = server.client();
        let refused = client.call(DoorVerb::Status).unwrap();
        assert_eq!(
            refused,
            DoorResponse::Denied {
                reason: "not allowed by the user's settings".to_owned(),
                required_capability: Some(DoorCapability::Status),
            }
        );
        lock(&fake.grants).grants.get_status = true;
        assert!(!denied(&client.call(DoorVerb::Status).unwrap()));
        lock(&fake.grants).enabled = false;
        assert!(denied(&client.call(DoorVerb::Status).unwrap()));
        assert!(denied(&client.call(DoorVerb::Ping).unwrap()));
        assert_eq!(fake.log().len(), 1);
    }

    #[test]
    fn network_and_relative_paths_are_refused() {
        for path in [
            r"\\server\share\a.wav",
            "//server/share/a.wav",
            r"\/server\share\a.wav",
            r"\\?\UNC\server\share\a.wav",
            r"\\.\pipe\a.wav",
            r"\??\UNC\server\share\a.wav",
            "a.wav",
            "",
        ] {
            assert!(checked_audio_path(path).is_err(), "{path}");
        }
        let dir = TempDir::new("door-path");
        let audio = dir.path().join("a.wav");
        let other = dir.path().join("a.txt");
        std::fs::write(&audio, b"x").unwrap();
        std::fs::write(&other, b"x").unwrap();
        assert!(checked_audio_path(audio.to_str().unwrap()).is_ok());
        assert!(checked_audio_path(other.to_str().unwrap()).is_err());

        let (fake, server) = open(everything());
        let response = server
            .client()
            .call(DoorVerb::TranscribeFile {
                path: r"\\evil\share\a.wav".to_owned(),
                language: None,
            })
            .unwrap();
        assert_eq!(code(&response), "door.path");
        assert!(fake.log().is_empty());
    }

    #[test]
    fn dictation_shows_the_indicator_first() {
        let (fake, server) = open(everything());
        let client = server.client();
        let stop = client.call(DoorVerb::DictateStop).unwrap();
        assert_eq!(code(&stop), "door.not_recording");

        client
            .call(DoorVerb::DictateStart {
                max_duration_ms: Some(u64::MAX),
            })
            .unwrap();
        let again = client
            .call(DoorVerb::DictateOnce {
                max_duration_ms: None,
            })
            .unwrap();
        assert_eq!(code(&again), "door.busy");
        client.call(DoorVerb::DictateStop).unwrap();
        assert_eq!(
            fake.log(),
            [
                "indicator true",
                "DictateStart { max_duration_ms: Some(120000) }",
                "DictateStop",
                "indicator false",
            ]
        );
    }

    #[test]
    fn no_indicator_means_no_recording() {
        let (fake, server) = open(everything());
        fake.no_indicator.store(true, Ordering::Relaxed);
        let response = server
            .client()
            .call(DoorVerb::DictateStart {
                max_duration_ms: None,
            })
            .unwrap();
        assert_eq!(code(&response), "ui.indicator");
        assert!(!fake.log().iter().any(|l| l.starts_with("Dictate")));
    }

    #[test]
    fn a_panicking_backend_does_not_disable_the_door() {
        let (fake, server) = open(everything());
        let client = server.client();

        fake.panic_in_status.store(true, Ordering::Relaxed);
        for _ in 0..=MAX_CONNECTIONS {
            let response = client.call(DoorVerb::Status).unwrap();
            assert_eq!(code(&response), BACKEND_PANIC);
        }

        fake.panic_in_dictate.store(true, Ordering::Relaxed);
        for verb in [
            DoorVerb::DictateStart {
                max_duration_ms: None,
            },
            DoorVerb::DictateOnce {
                max_duration_ms: None,
            },
        ] {
            // Not "door.busy": the reservation was given back.
            assert_eq!(code(&client.call(verb).unwrap()), BACKEND_PANIC);
            let log = fake.log();
            assert_eq!(
                log[log.len() - 2..],
                ["DictateCancel", "indicator false"],
                "{log:?}"
            );
        }

        // Even a panic that takes the connection's thread down frees its slot.
        fake.panic_in_grants.store(true, Ordering::Relaxed);
        for _ in 0..=MAX_CONNECTIONS {
            assert!(client.call(DoorVerb::Ping).is_err());
        }
        fake.panic_in_grants.store(false, Ordering::Relaxed);
        // The last thread may still be unwinding.
        let deadline = Instant::now() + Duration::from_secs(5);
        while client.call(DoorVerb::Ping).is_err() {
            assert!(Instant::now() < deadline, "the door stayed shut");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn link_targets_off_this_machine_are_recognised() {
        for target in [
            r"\\server\share\a.wav",
            "//server/share/a.wav",
            r"\\?\UNC\server\share\a.wav",
            r"\??\UNC\server\share\a.wav",
            r"\\?\GLOBALROOT\Device\Mup\server\share",
            r"\\.\pipe\a.wav",
        ] {
            assert!(remote_target(target), "{target}");
        }
        for target in [
            r"C:\music\a.wav",
            r"\\?\C:\music\a.wav",
            r"\??\Volume{01234567-89ab-cdef-0123-456789abcdef}\a.wav",
            r"..\a.wav",
            "/home/me/a.wav",
        ] {
            assert!(!remote_target(target), "{target}");
        }
    }

    #[test]
    fn a_recording_is_cancelled_at_its_limit() {
        let (fake, server) = open(everything());
        server
            .client()
            .call(DoorVerb::DictateStart {
                max_duration_ms: Some(100),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while fake.log().last().map(String::as_str) != Some("indicator false") {
            assert!(Instant::now() < deadline, "{:?}", fake.log());
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(fake.log().contains(&"DictateCancel".to_owned()));
    }

    #[test]
    fn the_discovery_file_leads_back_and_is_removed() {
        let (_fake, server) = open(everything());
        let dir = TempDir::new("door-discovery");
        let path = dir.path().join("door.json");
        let guard = server.publish(&path).unwrap();
        let client = DoorClient::from_discovery(&path).unwrap();
        assert!(!denied(&client.call(DoorVerb::Ping).unwrap()));
        drop(guard);
        assert!(!path.exists());
    }

    #[test]
    fn core_requests_have_the_same_wire_form() {
        let request = DoorRequest::ReadHistory {
            query: Some("x".to_owned()),
            limit: 3,
        };
        let wire = serde_json::to_string(&request).unwrap();
        assert_eq!(
            serde_json::from_str::<DoorVerb>(&wire).unwrap(),
            DoorVerb::from(request)
        );
    }
}
