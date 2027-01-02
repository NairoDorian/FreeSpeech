//! Supervised local `llama-server` process manager.
//!
//! The supervisor hardens the child it starts:
//! - a fresh random API key per launch, passed in `LLAMA_API_KEY` and never on
//!   the command line (other processes can read command lines);
//! - every inherited `LLAMA_*` variable removed, so the environment cannot
//!   reconfigure it;
//! - bound to `127.0.0.1`, no web UI, CORS limited to `localhost`;
//! - stopped after an idle period so it does not hold VRAM;
//! - always stopped with the supervisor, whatever `stop_on_exit` says. The key
//!   exists only in this process, so a server left running would keep the port
//!   locked behind a key that no later launch can recover.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use fs_core::{FsError, SecretText, redact_secrets, sanitize_control_bytes};
use fs_settings::LlamaSettings;
use log::{info, warn};

use super::http::cancelled_error;
use crate::util::{loopback_port, random_token};

/// Lines of server output kept.
pub const LOG_CAPACITY: usize = 400;
pub(crate) const MAX_LOG_LINE_CHARS: usize = 2000;
/// A few GB of model from a cold disk take a while.
pub(crate) const START_TIMEOUT: Duration = Duration::from_secs(180);
pub(crate) const HEALTH_POLL: Duration = Duration::from_millis(300);
pub(crate) const MONITOR_POLL: Duration = Duration::from_secs(1);
/// How long an unused server keeps its VRAM.
pub const DEFAULT_IDLE_STOP: Duration = Duration::from_secs(10 * 60);

/// The server binary's file name on this platform.
pub const SERVER_EXE: &str = if cfg!(windows) {
    "llama-server.exe"
} else {
    "llama-server"
};

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the platform layer adds to a launch (a job object, extra `PATH`).
/// The console window is already suppressed.
pub trait SpawnHook: Send + Sync {
    fn prepare(&self, _command: &mut Command) {}
    fn spawned(&self, _child: &Child) {}
}

/// A [`SpawnHook`] that adds nothing.
pub struct NoSpawnHook;

impl SpawnHook for NoSpawnHook {}

/// Flags the supervisor owns; user-supplied ones are dropped.
const OWNED_VALUE_FLAGS: [&str; 4] = ["--api-key", "--api-key-file", "--host", "--port"];
const OWNED_SWITCHES: [&str; 2] = ["--webui", "--no-webui"];

fn without_owned_flags(args: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut skip_value = false;
    for arg in args {
        if skip_value {
            skip_value = false;
            continue;
        }
        let (flag, assigned) = match arg.split_once('=') {
            Some((flag, _)) => (flag, true),
            None => (arg.as_str(), false),
        };
        // llama.cpp reads `--api_key` as `--api-key`.
        let flag = if flag.starts_with("--") {
            flag.replace('_', "-")
        } else {
            flag.to_owned()
        };
        if OWNED_VALUE_FLAGS.contains(&flag.as_str()) {
            skip_value = !assigned;
            continue;
        }
        if OWNED_SWITCHES.contains(&flag.as_str()) {
            continue;
        }
        out.push(arg);
    }
    out
}

/// Splits a free-form argument string, honouring double quotes.
#[must_use]
pub fn split_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    for c in input.chars() {
        match c {
            '"' => in_quotes = !in_quotes,
            c if c.is_whitespace() && !in_quotes => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn trim_float(v: f32) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() {
        "0".into()
    } else {
        s.to_owned()
    }
}

fn set_path(value: Option<&String>) -> Option<&str> {
    value.map(|s| s.trim()).filter(|s| !s.is_empty())
}

fn existing_file<'a>(path: &'a str, what: &str) -> Result<&'a str, FsError> {
    if Path::new(path).is_file() {
        Ok(path)
    } else {
        Err(
            FsError::new("llm.file_missing", format!("{what} not found: {path}"))
                .with_remedy("Pick the file again on the Local LLM page"),
        )
    }
}

fn model_args(settings: &LlamaSettings) -> Result<Vec<String>, FsError> {
    if let Some(custom) = set_path(settings.custom_args.as_ref()) {
        return Ok(split_args(custom));
    }
    let model = set_path(settings.model_path.as_ref())
        .ok_or_else(|| FsError::new("llm.no_model", "no model file is selected"))?;
    let mut args: Vec<String> = vec![
        "-m".into(),
        existing_file(model, "Model file")?.into(),
        "-c".into(),
        settings.context_size.to_string(),
        "--parallel".into(),
        "1".into(),
        "--cache-prompt".into(),
        "--flash-attn".into(),
        if settings.flash_attn { "on" } else { "off" }.into(),
        "--no-context-shift".into(),
        "-ngl".into(),
        settings.gpu_layers.to_string(),
        "--threads".into(),
        settings.threads.to_string(),
        "--jinja".into(),
        "--temp".into(),
        trim_float(settings.temperature),
        "--top-p".into(),
        trim_float(settings.top_p),
        "--top-k".into(),
        settings.top_k.to_string(),
        "--min-p".into(),
        trim_float(settings.min_p),
        "--reasoning".into(),
        if settings.reasoning { "on" } else { "off" }.into(),
    ];
    if let Some(draft) = set_path(settings.draft_model_path.as_ref()) {
        args.extend([
            "--model-draft".into(),
            existing_file(draft, "Draft model file")?.into(),
            "--spec-type".into(),
            "draft-mtp".into(),
            "--spec-draft-n-max".into(),
            settings.spec_draft_n_max.to_string(),
        ]);
    }
    if settings.mmproj_enabled
        && let Some(mmproj) = set_path(settings.mmproj_path.as_ref())
    {
        args.extend([
            "--mmproj".into(),
            existing_file(mmproj, "mmproj file")?.into(),
        ]);
    }
    args.extend(["--alias".into(), settings.alias.clone(), "--metrics".into()]);
    args.extend(split_args(&settings.extra_args));
    Ok(args)
}

/// The full command line after the executable. The address, port and web UI are
/// always the supervisor's, whatever the custom or extra arguments say.
///
/// # Errors
/// No model selected, or a selected file is missing.
pub fn build_args(settings: &LlamaSettings) -> Result<Vec<String>, FsError> {
    let mut args = without_owned_flags(model_args(settings)?);
    args.extend([
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        settings.port.to_string(),
        "--no-webui".into(),
    ]);
    Ok(args)
}

/// The child's environment: ours without any `LLAMA_*` (compared without case,
/// as Windows does), plus the variables the supervisor sets.
#[must_use]
pub fn child_environment(
    inherited: impl IntoIterator<Item = (OsString, OsString)>,
    api_key: &SecretText,
    attn_rot_disable: bool,
) -> Vec<(OsString, OsString)> {
    let mut env: Vec<(OsString, OsString)> = inherited
        .into_iter()
        .filter(|(name, _)| {
            !name
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with("LLAMA_")
        })
        .collect();
    let mut set = |name: &str, value: &str| env.push((name.into(), value.into()));
    set("LLAMA_API_KEY", api_key.expose());
    set("LLAMA_ARG_CACHE_RAM", "1024");
    set("LLAMA_ARG_CORS_ORIGINS", "localhost");
    if attn_rot_disable {
        set("LLAMA_ATTN_ROT_DISABLE", "1");
    }
    env
}

/// The server binary under the configured folder, or one level down (releases
/// sometimes unpack into a nested folder).
#[must_use]
pub fn resolve_server_exe(settings: &LlamaSettings) -> Option<PathBuf> {
    let dir = PathBuf::from(set_path(settings.server_dir.as_ref())?);
    let direct = dir.join(SERVER_EXE);
    if direct.is_file() {
        return Some(direct);
    }
    std::fs::read_dir(&dir).ok()?.flatten().find_map(|entry| {
        let candidate = entry.path().join(SERVER_EXE);
        candidate.is_file().then_some(candidate)
    })
}

/// `GET /health` over a plain socket; the server answers 503 while loading.
fn health_ok(port: u16) -> bool {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    // Windows reports a refused loopback connect only after about a second.
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(1000)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut head = [0_u8; 12];
    stream.read_exact(&mut head).is_ok() && (head == *b"HTTP/1.1 200" || head == *b"HTTP/1.0 200")
}

pub(crate) type Logs = Arc<Mutex<VecDeque<String>>>;

pub(crate) fn push_log(logs: &Logs, line: &str, secret: &str) {
    let clean = sanitize_control_bytes(line.trim_end());
    if clean.trim().is_empty() {
        return;
    }
    let mut text = redact_secrets(&clean).into_owned();
    if !secret.is_empty() {
        text = text.replace(secret, "[REDACTED]");
    }
    let text: String = text.chars().take(MAX_LOG_LINE_CHARS).collect();
    let mut logs = lock(logs);
    if logs.len() >= LOG_CAPACITY {
        logs.pop_front();
    }
    logs.push_back(text);
}

pub(crate) fn pump(source: impl Read, logs: &Logs, secret: &SecretText) {
    let mut reader = BufReader::new(source);
    let mut line = Vec::new();
    loop {
        line.clear();
        // Bounded per line: a server that never sends a newline cannot grow us.
        match (&mut reader).take(8192).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => push_log(logs, &String::from_utf8_lossy(&line), secret.expose()),
        }
    }
}

/// Where a supervised local server is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlamaStatus {
    Stopped,
    Starting,
    Ready,
    /// It did not come up, or it exited.
    Failed(String),
}

/// Generic status alias shared across local LLM supervisors (`llama-server`, `litert-lm`).
pub type ServerStatus = LlamaStatus;

struct Running {
    child: Child,
    api_key: SecretText,
    port: u16,
    exe: PathBuf,
    args: Vec<String>,
    ready: bool,
}

struct State {
    running: Option<Running>,
    failure: Option<String>,
    last_used: Instant,
    leases: usize,
    idle_stop: Option<Duration>,
    generation: u64,
}

impl State {
    /// Kills the child and retires its monitor thread.
    fn kill(&mut self) {
        self.generation += 1;
        if let Some(mut running) = self.running.take() {
            let _ = running.child.kill();
            let _ = running.child.wait();
        }
    }

    /// Notices a child that exited by itself.
    fn reap(&mut self, logs: &Logs) {
        let Some(running) = self.running.as_mut() else {
            return;
        };
        let how = match running.child.try_wait() {
            Ok(None) => return,
            Ok(Some(status)) => status.to_string(),
            Err(e) => format!("unknown ({e})"),
        };
        let tail: Vec<String> = lock(logs).iter().rev().take(6).rev().cloned().collect();
        self.failure = Some(format!("llama-server exited: {how}\n{}", tail.join("\n")));
        warn!("llama-server exited ({how})");
        self.running = None;
    }
}

struct Inner {
    state: Mutex<State>,
    logs: Logs,
    hook: Box<dyn SpawnHook>,
    /// Serializes starts so two callers cannot spawn twice.
    lifecycle: Mutex<()>,
}

/// Keeps the server alive for one request and carries its key.
pub struct LlamaLease {
    inner: Arc<Inner>,
    api_key: SecretText,
}

impl LlamaLease {
    #[must_use]
    pub fn api_key(&self) -> &SecretText {
        &self.api_key
    }
}

impl Drop for LlamaLease {
    fn drop(&mut self) {
        let mut state = lock(&self.inner.state);
        state.leases = state.leases.saturating_sub(1);
        state.last_used = Instant::now();
    }
}

/// Starts, watches and stops one `llama-server`.
pub struct LlamaSupervisor {
    inner: Arc<Inner>,
}

/// Stops the child even when `stop_on_exit` is off: its `LLAMA_API_KEY` is
/// random per launch and held only in memory, so a new process could neither
/// use a surviving server nor take its port. Here rather than on `Inner`, so
/// that a lease still held by an unfinished request cannot keep it alive.
impl Drop for LlamaSupervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

impl LlamaSupervisor {
    #[must_use]
    pub fn new(hook: Box<dyn SpawnHook>) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    running: None,
                    failure: None,
                    last_used: Instant::now(),
                    leases: 0,
                    idle_stop: Some(DEFAULT_IDLE_STOP),
                    generation: 0,
                }),
                logs: Arc::default(),
                hook,
                lifecycle: Mutex::new(()),
            }),
        }
    }

    /// `None` keeps the server loaded until it is stopped.
    pub fn set_idle_stop(&self, idle_stop: Option<Duration>) {
        lock(&self.inner.state).idle_stop = idle_stop;
    }

    /// The captured output, oldest first.
    #[must_use]
    pub fn logs(&self) -> Vec<String> {
        lock(&self.inner.logs).iter().cloned().collect()
    }

    #[must_use]
    pub fn status(&self) -> LlamaStatus {
        let mut state = lock(&self.inner.state);
        state.reap(&self.inner.logs);
        match (&state.running, &state.failure) {
            (Some(running), _) if running.ready => LlamaStatus::Ready,
            (Some(_), _) => LlamaStatus::Starting,
            (None, Some(failure)) => LlamaStatus::Failed(failure.clone()),
            (None, None) => LlamaStatus::Stopped,
        }
    }

    pub fn stop(&self) {
        let _lifecycle = lock(&self.inner.lifecycle);
        let mut state = lock(&self.inner.state);
        state.failure = None;
        state.kill();
    }

    /// Spawns the server without waiting for it. A server already running with
    /// the same command line is left alone.
    ///
    /// # Errors
    /// No executable or model, the port is taken, or the spawn failed.
    pub fn start(&self, settings: &LlamaSettings) -> Result<(), FsError> {
        let _lifecycle = lock(&self.inner.lifecycle);
        let exe = resolve_server_exe(settings).ok_or_else(|| {
            FsError::new("llm.no_server", "no llama-server executable is configured")
                .with_remedy("Install a release or pick the folder that contains llama-server")
        })?;
        let args = build_args(settings)?;
        {
            let mut state = lock(&self.inner.state);
            state.reap(&self.inner.logs);
            if let Some(running) = &state.running
                && running.exe == exe
                && running.args == args
            {
                return Ok(());
            }
            state.kill();
            state.failure = None;
        }
        // Whoever holds the port would receive the transcripts meant for ours.
        if TcpListener::bind((Ipv4Addr::LOCALHOST, settings.port)).is_err() {
            return Err(FsError::new(
                "llm.port_in_use",
                format!("port {} is already in use", settings.port),
            )
            .with_remedy("Stop the other server or choose another port"));
        }

        let api_key = SecretText::new(random_token()?);
        let mut command = Command::new(&exe);
        command
            .args(&args)
            .env_clear()
            .envs(child_environment(
                std::env::vars_os(),
                &api_key,
                settings.attn_rot_disable,
            ))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(dir) = exe.parent() {
            command.current_dir(dir);
        }
        self.inner.hook.prepare(&mut command);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            // CREATE_NO_WINDOW
            command.creation_flags(0x0800_0000);
        }

        lock(&self.inner.logs).clear();
        push_log(
            &self.inner.logs,
            &format!("$ {} {}", exe.display(), args.join(" ")),
            api_key.expose(),
        );
        let mut child = command.spawn().map_err(|e| {
            FsError::from_io("llm.spawn", format!("could not start {}", exe.display()), e)
        })?;
        self.inner.hook.spawned(&child);

        let pipes: [Option<Box<dyn Read + Send>>; 2] = [
            child
                .stdout
                .take()
                .map(|p| Box::new(p) as Box<dyn Read + Send>),
            child
                .stderr
                .take()
                .map(|p| Box::new(p) as Box<dyn Read + Send>),
        ];
        for pipe in pipes.into_iter().flatten() {
            let logs = Arc::clone(&self.inner.logs);
            let secret = api_key.clone();
            if let Err(e) = std::thread::Builder::new()
                .name("llama-log".into())
                .spawn(move || pump(pipe, &logs, &secret))
            {
                let _ = child.kill();
                let _ = child.wait();
                return Err(FsError::from_io(
                    "llm.thread",
                    "could not read its output",
                    e,
                ));
            }
        }

        info!(
            "llama-server started (pid {}) on port {}",
            child.id(),
            settings.port
        );
        let generation = {
            let mut state = lock(&self.inner.state);
            state.generation += 1;
            state.last_used = Instant::now();
            state.running = Some(Running {
                child,
                api_key,
                port: settings.port,
                exe,
                args,
                ready: false,
            });
            state.generation
        };
        let weak = Arc::downgrade(&self.inner);
        if let Err(e) = std::thread::Builder::new()
            .name("llama-monitor".into())
            .spawn(move || monitor(&weak, generation))
        {
            lock(&self.inner.state).kill();
            return Err(FsError::from_io(
                "llm.thread",
                "could not watch the server",
                e,
            ));
        }
        Ok(())
    }

    /// Waits until the started server answers `/health`.
    ///
    /// # Errors
    /// It exited, did not answer in time, was never started, or `cancel` was set.
    pub fn wait_ready(&self, timeout: Duration, cancel: &AtomicBool) -> Result<(), FsError> {
        let started = Instant::now();
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(cancelled_error());
            }
            let port = {
                let mut state = lock(&self.inner.state);
                state.reap(&self.inner.logs);
                match &state.running {
                    Some(running) if running.ready => return Ok(()),
                    Some(running) => running.port,
                    None => {
                        let why = state
                            .failure
                            .clone()
                            .unwrap_or_else(|| "llama-server is not running".to_owned());
                        return Err(FsError::new("llm.server_failed", why));
                    }
                }
            };
            // The probe blocks, so it runs without the lock.
            if health_ok(port) {
                if let Some(running) = lock(&self.inner.state).running.as_mut() {
                    running.ready = true;
                }
                continue;
            }
            if started.elapsed() >= timeout {
                let why = format!("no answer within {}s", timeout.as_secs());
                let mut state = lock(&self.inner.state);
                state.kill();
                state.failure = Some(why.clone());
                return Err(FsError::new("llm.server_timeout", why));
            }
            std::thread::sleep(HEALTH_POLL);
        }
    }

    /// Before a request to `base_url`: when it is the supervised server, brings
    /// it up and returns a lease carrying its key. Returns `None` for any other
    /// endpoint, and for a server somebody else started on that port, which is
    /// then used with the configured key.
    ///
    /// # Errors
    /// The server could not be started.
    pub fn ensure_ready_for_provider(
        &self,
        settings: &LlamaSettings,
        base_url: &str,
        cancel: &AtomicBool,
    ) -> Result<Option<LlamaLease>, FsError> {
        if loopback_port(base_url) != Some(settings.port) {
            return Ok(None);
        }
        let ours = {
            let mut state = lock(&self.inner.state);
            state.reap(&self.inner.logs);
            state
                .running
                .as_ref()
                .is_some_and(|r| r.port == settings.port)
        };
        if !ours && (!settings.start_on_demand || health_ok(settings.port)) {
            return Ok(None);
        }
        if !ours {
            self.start(settings)?;
        }
        // Lease before waiting so the idle stop cannot slip in between.
        let lease = {
            let mut state = lock(&self.inner.state);
            let api_key = state
                .running
                .as_ref()
                .map(|r| r.api_key.clone())
                .ok_or_else(|| FsError::new("llm.server_failed", "llama-server stopped"))?;
            state.leases += 1;
            LlamaLease {
                inner: Arc::clone(&self.inner),
                api_key,
            }
        };
        self.wait_ready(START_TIMEOUT, cancel)?;
        Ok(Some(lease))
    }
}

/// Watches one launch for exit and idleness; ends when it is replaced.
fn monitor(inner: &Weak<Inner>, generation: u64) {
    loop {
        std::thread::sleep(MONITOR_POLL);
        let Some(inner) = inner.upgrade() else {
            return;
        };
        let mut state = lock(&inner.state);
        if state.generation != generation {
            return;
        }
        state.reap(&inner.logs);
        if state.running.is_none() {
            return;
        }
        let idle = state.leases == 0
            && state
                .idle_stop
                .is_some_and(|limit| state.last_used.elapsed() >= limit);
        if idle {
            info!("llama-server stopped after being idle");
            state.kill();
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TempDir;

    fn env(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs
            .iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v)))
            .collect()
    }

    #[test]
    fn inherited_llama_variables_are_removed_in_any_case() {
        let inherited = env(&[
            ("PATH", "x"),
            ("LLAMA_ARG_HOST", "0.0.0.0"),
            ("llama_api_key", "stolen"),
            ("Llama_Arg_Port", "1"),
            ("HF_TOKEN", "kept"),
        ]);
        let child = child_environment(inherited, &SecretText::new("fresh"), false);
        let get = |name: &str| -> Vec<String> {
            child
                .iter()
                .filter(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case(name))
                .map(|(_, v)| v.to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(get("LLAMA_API_KEY"), ["fresh"]);
        assert!(get("LLAMA_ARG_HOST").is_empty());
        assert!(get("LLAMA_ARG_PORT").is_empty());
        assert!(get("LLAMA_ATTN_ROT_DISABLE").is_empty());
        assert_eq!(get("LLAMA_ARG_CACHE_RAM"), ["1024"]);
        assert_eq!(get("LLAMA_ARG_CORS_ORIGINS"), ["localhost"]);
        assert_eq!(get("PATH"), ["x"]);
        assert_eq!(get("HF_TOKEN"), ["kept"]);
    }

    #[test]
    fn custom_arguments_cannot_take_over_the_address_or_key() {
        let settings = LlamaSettings {
            custom_args: Some(
                r#"-m "C:\a b\m.gguf" --host 0.0.0.0 --api-key leaked --port=1 --webui -c 4"#
                    .to_owned(),
            ),
            port: 18080,
            ..LlamaSettings::default()
        };
        assert_eq!(
            build_args(&settings).unwrap(),
            [
                "-m",
                "C:\\a b\\m.gguf",
                "-c",
                "4",
                "--host",
                "127.0.0.1",
                "--port",
                "18080",
                "--no-webui"
            ]
        );
    }

    #[test]
    fn underscore_spellings_of_owned_flags_are_dropped_too() {
        let args = split_args(
            r"--api_key leaked --api_key=leaked --api_key_file k.txt --no_webui -m C:\a_b\m.gguf --ctx_size 4",
        );
        assert_eq!(
            without_owned_flags(args),
            ["-m", r"C:\a_b\m.gguf", "--ctx_size", "4"]
        );
    }

    #[test]
    fn default_arguments_name_the_model_and_no_key() {
        let dir = TempDir::new("llama-args");
        let model = dir.path().join("model.gguf");
        std::fs::write(&model, b"x").unwrap();
        let mut settings = LlamaSettings {
            model_path: Some(model.to_string_lossy().into_owned()),
            ..LlamaSettings::default()
        };
        let args = build_args(&settings).unwrap();
        assert_eq!(args[0], "-m");
        assert!(args.contains(&"--no-webui".to_owned()));
        assert!(!args.iter().any(|a| a.contains("api-key")));
        settings.model_path = Some(dir.path().join("gone.gguf").to_string_lossy().into_owned());
        assert_eq!(
            build_args(&settings).unwrap_err().code(),
            "llm.file_missing"
        );
    }

    #[test]
    fn the_log_ring_is_bounded_and_redacts_the_key() {
        let logs = Logs::default();
        for i in 0..LOG_CAPACITY + 5 {
            push_log(&logs, &format!("line {i} key=s3cr3t\r\n"), "s3cr3t");
        }
        let logs = lock(&logs);
        assert_eq!(logs.len(), LOG_CAPACITY);
        assert!(logs.front().unwrap().starts_with("line 5 "));
        assert!(!logs.iter().any(|l| l.contains("s3cr3t")));
    }

    #[test]
    fn other_endpoints_never_start_the_server() {
        let supervisor = LlamaSupervisor::new(Box::new(NoSpawnHook));
        let settings = LlamaSettings {
            port: 18080,
            start_on_demand: true,
            ..LlamaSettings::default()
        };
        let lease = supervisor
            .ensure_ready_for_provider(
                &settings,
                "https://api.example.com/v1",
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(lease.is_none());
        assert_eq!(supervisor.status(), LlamaStatus::Stopped);
    }
}
