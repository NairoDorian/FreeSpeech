//! Local LiteRT-LM backend for Gemma 4 desktop accelerators.
//!
//! Supervises `litert-lm serve` bound strictly to `127.0.0.1:<port>` for
//! OpenAI-compatible inference across NVIDIA TensorRT-RTX, Vulkan, DirectX 12,
//! Intel OpenVINO NPU, Apple Core ML, and XNNPACK CPU, with optional MTP
//! speculative decoding and an automatic `litert-lm run` stdin fallback.

use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use fs_core::{FsError, SecretText, redact_secrets, sanitize_control_bytes};
use fs_settings::{DEFAULT_LITERT_MODEL_FILE, LiteRtBackend, LiteRtSettings};
use log::{info, warn};

use super::http::{
    ApiFormat, CANCEL_POLL, LLM_STEP_TIMEOUT, LlmEndpoint, MAX_REPLY_BYTES, cancelled_error,
};
use super::llama::{
    DEFAULT_IDLE_STOP, HEALTH_POLL, Logs, MONITOR_POLL, NoSpawnHook, START_TIMEOUT, ServerStatus,
    SpawnHook, lock, pump, push_log,
};
use crate::validator::PromptPair;

const MAX_STDERR_BYTES: u64 = 64 * 1024;

/// The `litert-lm` executable file name on this platform.
pub const LITERT_EXE: &str = if cfg!(windows) {
    "litert-lm.exe"
} else {
    "litert-lm"
};

/// A curated Gemma 4 `.litertlm` model preset for desktop inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4Preset {
    pub id: &'static str,
    pub repo: &'static str,
    pub filename: &'static str,
    pub approx_size_gb: &'static str,
    pub description: &'static str,
    pub recommended: bool,
}

/// Curated Gemma 4 `.litertlm` catalog ordered from fastest edge model to flagship.
pub const GEMMA4_PRESETS: &[Gemma4Preset] = &[
    Gemma4Preset {
        id: "gemma-4-E2B-it",
        repo: "litert-community/gemma-4-E2B-it-litert-lm",
        filename: "gemma-4-E2B-it.litertlm",
        approx_size_gb: "~2.3 GB",
        description: "Fast edge cleanup and Multi-STT merge",
        recommended: false,
    },
    Gemma4Preset {
        id: "gemma-4-E4B-it",
        repo: "litert-community/gemma-4-E4B-it-litert-lm",
        filename: "gemma-4-E4B-it.litertlm",
        approx_size_gb: "~3.5 GB",
        description: "Recommended default desktop brain",
        recommended: true,
    },
    Gemma4Preset {
        id: "gemma-4-12B-it",
        repo: "litert-community/gemma-4-12B-it-litert-lm",
        filename: "gemma-4-12B-it.litertlm",
        approx_size_gb: "~7.5 GB",
        description: "High-accuracy reasoning and Multi-STT merge",
        recommended: false,
    },
    Gemma4Preset {
        id: "gemma-4-26B-A4B-it",
        repo: "litert-community/gemma-4-26B-A4B-it-litert-lm",
        filename: "gemma-4-26B-A4B-it.litertlm",
        approx_size_gb: "~16.9 GB",
        description: "MoE flagship quality (16+ GB VRAM)",
        recommended: false,
    },
];

/// Looks up a curated Gemma 4 preset by its model ID (ASCII case-insensitive).
#[must_use]
pub fn find_gemma4_preset(id: &str) -> Option<&'static Gemma4Preset> {
    let trimmed = id.trim();
    GEMMA4_PRESETS.iter().find(|preset| {
        preset.id.eq_ignore_ascii_case(trimmed)
            || (trimmed.eq_ignore_ascii_case("gemma-4-26B-it") && preset.id == "gemma-4-26B-A4B-it")
    })
}

/// Maps a [`LiteRtBackend`] setting to the real `litert-lm 0.21+` `--backend` /
/// `config.json` enum (`"cpu" | "gpu" | "npu"`).
///
/// - [`LiteRtBackend::Auto`] returns `None` (omitted so `litert-lm` chooses its
///   own default — `litert-lm` rejects `"auto"` as an invalid enum value).
/// - [`LiteRtBackend::TensorRtRtx`] maps to `Some("npu")` per Google AI Edge's
///   TensorRT-RTX dispatch architecture (`ai-edge-litert-sdk-nvidia`), whereas
///   `"gpu"` selects LiteRT's ML Drift WebGPU/D3D12 delegate.
#[must_use]
pub fn backend_cli_flag(backend: LiteRtBackend) -> Option<&'static str> {
    match backend {
        LiteRtBackend::Auto => None,
        LiteRtBackend::TensorRtRtx | LiteRtBackend::OpenVinoNpu | LiteRtBackend::CoreMl => {
            Some("npu")
        }
        LiteRtBackend::Gpu | LiteRtBackend::Vulkan | LiteRtBackend::DirectX12 => Some("gpu"),
        LiteRtBackend::Cpu => Some("cpu"),
    }
}

/// Optional vendor accelerator hint paired with [`backend_cli_flag`].
#[must_use]
pub fn backend_accelerator_hint(backend: LiteRtBackend) -> Option<&'static str> {
    match backend {
        LiteRtBackend::TensorRtRtx => Some("tensorrt_rtx"),
        LiteRtBackend::Vulkan => Some("vulkan"),
        LiteRtBackend::DirectX12 => Some("directx12"),
        LiteRtBackend::OpenVinoNpu => Some("openvino_npu"),
        LiteRtBackend::CoreMl => Some("coreml"),
        LiteRtBackend::Auto | LiteRtBackend::Gpu | LiteRtBackend::Cpu => None,
    }
}

fn probe_binary_in(
    configured: &str,
    exe_name: &str,
    path_env: Option<&OsStr>,
    fallback_candidates: &[PathBuf],
) -> Option<PathBuf> {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let explicit = PathBuf::from(trimmed);
        if explicit.is_file() {
            return Some(explicit);
        }
        let nested = explicit.join(exe_name);
        if nested.is_file() {
            return Some(nested);
        }
    }
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    fallback_candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
}

fn default_litert_install_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            let base = PathBuf::from(local_app_data);
            dirs.push(
                base.join("FreeSpeech")
                    .join("litert-venv")
                    .join("Scripts")
                    .join(LITERT_EXE),
            );
            dirs.push(base.join("litert-lm").join(LITERT_EXE));
            dirs.push(base.join("litert-lm").join("bin").join(LITERT_EXE));
            dirs.push(base.join("Programs").join("litert-lm").join(LITERT_EXE));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            let home = PathBuf::from(profile);
            dirs.push(home.join(".local").join("bin").join(LITERT_EXE));
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            let home = PathBuf::from(home);
            dirs.push(home.join(".local").join("bin").join(LITERT_EXE));
            dirs.push(home.join(".litert-lm").join("bin").join(LITERT_EXE));
        }
        dirs.push(PathBuf::from("/usr/local/bin").join(LITERT_EXE));
        dirs.push(PathBuf::from("/opt/homebrew/bin").join(LITERT_EXE));
    }
    dirs
}

/// Locates `litert-lm` by checking the explicit path first, then `PATH`, then
/// common per-user installation directories.
#[must_use]
pub fn probe_litert_binary(configured: &str) -> Option<PathBuf> {
    let path_env = std::env::var_os("PATH");
    let candidates = default_litert_install_candidates();
    probe_binary_in(configured, LITERT_EXE, path_env.as_deref(), &candidates)
}

fn model_target(settings: &LiteRtSettings) -> String {
    if let Some(path) = settings
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return path.to_owned();
    }
    let file = settings.model_file.trim();
    if !file.is_empty() {
        return file.to_owned();
    }
    let repo = settings.model_repo.trim();
    if !repo.is_empty() {
        return repo.to_owned();
    }
    DEFAULT_LITERT_MODEL_FILE.to_owned()
}

fn model_display_id(settings: &LiteRtSettings) -> String {
    // `litert-lm serve` resolves `model` via `Model.from_model_reference`:
    // an explicit on-disk `.litertlm` path works directly, while an imported
    // model is addressed by its registered ID (the file stem).
    if let Some(path) = settings
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return path.to_owned();
    }
    let target = model_target(settings);
    if let Some(stem) = Path::new(&target)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
    {
        return stem.to_owned();
    }
    target
}

/// Builds the JSON configuration document consumed by `litert-lm serve --config <file>`.
///
/// Matches `litert-lm 0.21+`'s `config_schema.json`:
/// - `default.backend`: `"cpu" | "gpu" | "npu"` (omitted when `Auto`)
/// - `default.cache`: `"disk"` (caches compiled TensorRT-RTX / WebGPU artifacts)
/// - `default.thinking`: `false` (avoids chain-of-thought latency during dictation cleanup)
/// - `default.speculative_decoding`: `"adaptive"` when enabled, `"off"` otherwise
/// - `default.max_num_tokens`: included only when `>= 1024` (KV cache budget)
#[must_use]
pub fn build_litert_config_json(settings: &LiteRtSettings) -> String {
    let mut default_cfg = serde_json::Map::new();
    if let Some(backend) = backend_cli_flag(settings.backend) {
        default_cfg.insert(
            "backend".to_owned(),
            serde_json::Value::String(backend.to_owned()),
        );
    }
    default_cfg.insert(
        "cache".to_owned(),
        serde_json::Value::String("disk".to_owned()),
    );
    default_cfg.insert("thinking".to_owned(), serde_json::Value::Bool(false));
    default_cfg.insert(
        "speculative_decoding".to_owned(),
        serde_json::Value::String(
            if settings.speculative_decoding {
                "adaptive"
            } else {
                "off"
            }
            .to_owned(),
        ),
    );
    if settings.max_tokens >= 1024 {
        default_cfg.insert(
            "max_num_tokens".to_owned(),
            serde_json::Value::Number(settings.max_tokens.into()),
        );
    }
    let mut root = serde_json::Map::new();
    root.insert("default".to_owned(), serde_json::Value::Object(default_cfg));
    serde_json::to_string_pretty(&serde_json::Value::Object(root))
        .unwrap_or_else(|_| r#"{"default":{"cache":"disk","thinking":false}}"#.to_owned())
}

fn supervisor_config_path(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!(
        "freespeech-litert-{}-{port}.json",
        std::process::id()
    ))
}

/// Pure command-line builder for `litert-lm serve` bound strictly to `127.0.0.1:<port>`.
///
/// `litert-lm 0.21+` reads backend, cache, thinking, and speculative-decoding
/// preferences from `--config <file>` rather than CLI flags on `serve`.
#[must_use]
pub fn build_serve_args(
    _settings: &LiteRtSettings,
    port: u16,
    config_path: &Path,
) -> Vec<OsString> {
    vec![
        OsString::from("serve"),
        OsString::from("--config"),
        config_path.as_os_str().to_os_string(),
        OsString::from("--host"),
        OsString::from("127.0.0.1"),
        OsString::from("--port"),
        OsString::from(port.to_string()),
    ]
}

/// Pure command-line builder for `litert-lm run` (one-shot piped stdin mode).
///
/// User transcripts are never placed in argv; they are piped strictly on stdin.
#[must_use]
pub fn build_run_args(settings: &LiteRtSettings) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![OsString::from("run")];
    if let Some(backend) = backend_cli_flag(settings.backend) {
        args.push(OsString::from(format!("--backend={backend}")));
    }
    args.push(OsString::from("--cache=disk"));
    args.push(OsString::from("--thinking=false"));
    if settings.speculative_decoding {
        args.push(OsString::from("--speculative-decoding=adaptive"));
    }
    if settings.max_tokens >= 1024 {
        args.push(OsString::from("--max-num-tokens"));
        args.push(OsString::from(settings.max_tokens.to_string()));
    }
    args.push(OsString::from(model_display_id(settings)));
    args
}

/// Downloads and registers a curated Gemma 4 preset via `litert-lm import`.
///
/// Runs `litert-lm import --from-huggingface-repo=<repo> <filename> <id>` so the
/// model lands in LiteRT-LM's local registry and is immediately served by
/// `litert-lm serve` under `preset.id`.
///
/// # Errors
/// `llm.cancelled`, `llm.litert_not_found`, `llm.spawn`, `llm.litert_failed`.
pub fn import_preset_via_cli(
    settings: &LiteRtSettings,
    preset: &Gemma4Preset,
    cancel: &AtomicBool,
) -> Result<String, FsError> {
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled_error());
    }
    let exe =
        probe_litert_binary(settings.binary_path.as_deref().unwrap_or("")).ok_or_else(|| {
            FsError::new("llm.litert_not_found", "litert-lm executable was not found")
                .with_remedy("Install litert-lm or set its binary path in LiteRT-LM settings")
        })?;
    let mut command = Command::new(&exe);
    command
        .arg("import")
        .arg(format!("--from-huggingface-repo={}", preset.repo))
        .arg(preset.filename)
        .arg(preset.id)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        command.creation_flags(0x0800_0000);
    }
    let mut child = command.spawn().map_err(|e| {
        FsError::from_io("llm.spawn", format!("could not start {}", exe.display()), e)
    })?;
    let stderr_pipe = child.stderr.take();
    let stderr_thread = std::thread::Builder::new()
        .name("litert-import-err".into())
        .spawn(move || {
            let mut kept = Vec::new();
            if let Some(mut pipe) = stderr_pipe {
                let mut buf = [0_u8; 4096];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let room = (MAX_STDERR_BYTES as usize).saturating_sub(kept.len());
                    if room > 0 {
                        kept.extend_from_slice(&buf[..n.min(room)]);
                    }
                }
            }
            kept
        })
        .ok();
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(cancelled_error());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => std::thread::sleep(CANCEL_POLL),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(FsError::from_io(
                    "llm.litert_failed",
                    "failed waiting for litert-lm import",
                    e,
                ));
            }
        }
    };
    let stderr_bytes = stderr_thread
        .and_then(|t| t.join().ok())
        .unwrap_or_default();
    if !status.success() {
        let raw_err = String::from_utf8_lossy(&stderr_bytes);
        let clean = sanitize_control_bytes(raw_err.trim());
        let redacted = redact_secrets(&clean);
        let preview: String = redacted.chars().take(300).collect();
        let msg = if preview.is_empty() {
            format!("litert-lm import exited with {status}")
        } else {
            format!("litert-lm import exited with {status}: {preview}")
        };
        return Err(FsError::new("llm.litert_failed", msg));
    }
    Ok(preset.id.to_owned())
}

/// Validates and safely imports a local Gemma 4 / LiteRT model file into
/// `models_dir/litert/<filename>` without allowing path traversal.
///
/// Supported extensions: `.litertlm`, `.task`, `.gguf`.
///
/// # Errors
/// `llm.invalid_path`, `llm.invalid_extension`, `llm.file_missing`,
/// `llm.empty_model`, `llm.import_failed`.
pub fn import_gemma_model(source_file: &Path, models_dir: &Path) -> Result<PathBuf, FsError> {
    if source_file
        .components()
        .any(|c| matches!(c, Component::ParentDir))
        || models_dir
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(FsError::new(
            "llm.invalid_path",
            "model paths must not contain parent-directory traversal (`..`)",
        ));
    }

    let file_name = source_file
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|n| {
            !n.is_empty()
                && !n.contains('/')
                && !n.contains('\\')
                && !n.contains('\0')
                && !n.contains("..")
        })
        .ok_or_else(|| FsError::new("llm.invalid_path", "invalid model filename"))?;

    let ext = Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("litertlm" | "task" | "gguf")) {
        return Err(FsError::new(
            "llm.invalid_extension",
            format!("unsupported model file extension for `{file_name}`"),
        )
        .with_remedy("Select a .litertlm, .task, or .gguf model file"));
    }

    if !source_file.is_file() {
        return Err(FsError::new(
            "llm.file_missing",
            format!("model file not found: {}", source_file.display()),
        ));
    }

    let meta = std::fs::metadata(source_file)
        .map_err(|e| FsError::from_io("llm.file_missing", "could not inspect model file", e))?;
    if meta.len() == 0 {
        return Err(FsError::new(
            "llm.empty_model",
            format!("model file is empty: {}", source_file.display()),
        ));
    }

    let target_dir = models_dir.join("litert");
    std::fs::create_dir_all(&target_dir).map_err(|e| {
        FsError::from_io(
            "llm.import_failed",
            "could not create litert models directory",
            e,
        )
    })?;

    let dest = target_dir.join(file_name);
    if let Ok(dest_meta) = std::fs::symlink_metadata(&dest)
        && dest_meta.file_type().is_symlink()
    {
        return Err(FsError::new(
            "llm.invalid_path",
            format!("refusing to overwrite symlink at {}", dest.display()),
        ));
    }
    if let (Ok(src_canon), Ok(dst_canon)) = (
        std::fs::canonicalize(source_file),
        std::fs::canonicalize(&dest),
    ) && src_canon == dst_canon
    {
        return Ok(dest);
    }

    std::fs::copy(source_file, &dest).map_err(|e| {
        FsError::from_io(
            "llm.import_failed",
            format!("could not copy model to {}", dest.display()),
            e,
        )
    })?;
    Ok(dest)
}

enum ProbeResult {
    Ok,
    NotReady,
    Unreachable,
}

fn probe_http_path(port: u16, path: &str) -> ProbeResult {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(1000)) else {
        return ProbeResult::Unreachable;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return ProbeResult::NotReady;
    }
    let mut head = [0_u8; 12];
    if stream.read_exact(&mut head).is_ok()
        && (head == *b"HTTP/1.1 200" || head == *b"HTTP/1.0 200")
    {
        ProbeResult::Ok
    } else {
        ProbeResult::NotReady
    }
}

fn litert_health_ok(port: u16) -> bool {
    match probe_http_path(port, "/v1/models") {
        ProbeResult::Ok => true,
        ProbeResult::Unreachable => false,
        ProbeResult::NotReady => matches!(probe_http_path(port, "/health"), ProbeResult::Ok),
    }
}

struct RunningLiteRt {
    child: Child,
    port: u16,
    exe: PathBuf,
    args: Vec<OsString>,
    config_json: String,
    config_path: PathBuf,
    ready: bool,
}

struct LiteRtState {
    running: Option<RunningLiteRt>,
    failure: Option<String>,
    last_used: Instant,
    idle_stop: Option<Duration>,
    generation: u64,
    in_flight: usize,
}

/// Active-request lease preventing idle VRAM reclaim while a LiteRT completion is in flight.
pub struct LiteRtLease {
    inner: Arc<LiteRtInner>,
}

impl Drop for LiteRtLease {
    fn drop(&mut self) {
        let mut state = lock(&self.inner.state);
        state.in_flight = state.in_flight.saturating_sub(1);
        state.last_used = Instant::now();
    }
}

impl LiteRtState {
    fn kill(&mut self) {
        self.generation += 1;
        if let Some(mut running) = self.running.take() {
            let _ = running.child.kill();
            let _ = running.child.wait();
            let _ = std::fs::remove_file(&running.config_path);
        }
    }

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
        self.failure = Some(format!("litert-lm exited: {how}\n{}", tail.join("\n")));
        warn!("litert-lm exited ({how})");
        self.running = None;
    }
}

struct LiteRtInner {
    state: Mutex<LiteRtState>,
    logs: Logs,
    hook: Box<dyn SpawnHook>,
    lifecycle: Mutex<()>,
}

/// Starts, health-polls, idle-reclaims, and stops one local `litert-lm serve` process.
pub struct LiteRtSupervisor {
    inner: Arc<LiteRtInner>,
}

impl Default for LiteRtSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LiteRtSupervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

impl LiteRtSupervisor {
    /// Creates a supervisor using [`NoSpawnHook`] and [`DEFAULT_IDLE_STOP`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hook(Box::new(NoSpawnHook))
    }

    /// Creates a supervisor with a platform [`SpawnHook`] (such as a Windows Job Object).
    #[must_use]
    pub fn with_hook(hook: Box<dyn SpawnHook>) -> Self {
        Self {
            inner: Arc::new(LiteRtInner {
                state: Mutex::new(LiteRtState {
                    running: None,
                    failure: None,
                    last_used: Instant::now(),
                    idle_stop: Some(DEFAULT_IDLE_STOP),
                    generation: 0,
                    in_flight: 0,
                }),
                logs: Arc::default(),
                hook,
                lifecycle: Mutex::new(()),
            }),
        }
    }

    /// Overrides the idle VRAM timeout (`None` disables automatic idle stop).
    pub fn set_idle_stop(&self, idle_stop: Option<Duration>) {
        lock(&self.inner.state).idle_stop = idle_stop;
    }

    /// Current status of the supervised `litert-lm` server.
    #[must_use]
    pub fn status(&self) -> ServerStatus {
        let mut state = lock(&self.inner.state);
        state.reap(&self.inner.logs);
        match (&state.running, &state.failure) {
            (Some(running), _) if running.ready => ServerStatus::Ready,
            (Some(_), _) => ServerStatus::Starting,
            (None, Some(failure)) => ServerStatus::Failed(failure.clone()),
            (None, None) => ServerStatus::Stopped,
        }
    }

    /// Bounded, redacted server output lines, oldest first.
    #[must_use]
    pub fn logs(&self) -> Vec<String> {
        lock(&self.inner.logs).iter().cloned().collect()
    }

    /// Stops any supervised `litert-lm` child immediately.
    pub fn stop(&self) {
        let _lifecycle = lock(&self.inner.lifecycle);
        let mut state = lock(&self.inner.state);
        state.failure = None;
        state.kill();
    }

    /// Reclaims idle VRAM when `now` is at least `idle_stop` past the last request
    /// and no completion lease is currently active.
    pub fn idle_tick(&self, now: Instant) {
        let mut state = lock(&self.inner.state);
        state.reap(&self.inner.logs);
        if state.running.is_none() || state.in_flight > 0 {
            return;
        }
        let idle = state
            .idle_stop
            .is_some_and(|limit| now.saturating_duration_since(state.last_used) >= limit);
        if idle {
            info!("litert-lm stopped after being idle");
            state.kill();
        }
    }

    /// Ensures `litert-lm serve` is running and returns both the endpoint and an
    /// active-request [`LiteRtLease`] so idle stop cannot terminate the server mid-request.
    ///
    /// # Errors
    /// Same as [`Self::ensure_running`].
    pub fn ensure_running_leased(
        &self,
        settings: &LiteRtSettings,
        cancel: &AtomicBool,
    ) -> Result<(LlmEndpoint, LiteRtLease), FsError> {
        {
            let mut state = lock(&self.inner.state);
            state.in_flight += 1;
            state.last_used = Instant::now();
        }
        let lease = LiteRtLease {
            inner: Arc::clone(&self.inner),
        };
        let endpoint = self.ensure_running(settings, cancel)?;
        Ok((endpoint, lease))
    }

    /// Ensures `litert-lm serve` is running and healthy on `127.0.0.1:<port>`,
    /// returning an OpenAI-compatible [`LlmEndpoint`].
    ///
    /// # Errors
    /// `llm.cancelled`, `llm.litert_not_found`, `llm.server_stopped`,
    /// `llm.port_in_use`, `llm.spawn`, `llm.thread`, `llm.server_failed`,
    /// `llm.server_timeout`.
    pub fn ensure_running(
        &self,
        settings: &LiteRtSettings,
        cancel: &AtomicBool,
    ) -> Result<LlmEndpoint, FsError> {
        if cancel.load(Ordering::Acquire) {
            return Err(cancelled_error());
        }

        let endpoint = LlmEndpoint {
            base_url: format!("http://127.0.0.1:{}/v1", settings.port),
            model: model_display_id(settings),
            api_key: SecretText::default(),
            format: ApiFormat::OpenAi,
        };

        let idle_stop = (settings.idle_timeout_secs > 0)
            .then(|| Duration::from_secs(settings.idle_timeout_secs));
        {
            let mut state = lock(&self.inner.state);
            state.idle_stop = idle_stop;
            state.last_used = Instant::now();
        }

        let config_path = supervisor_config_path(settings.port);
        let config_json = build_litert_config_json(settings);
        let args = build_serve_args(settings, settings.port, &config_path);
        let configured_bin = settings.binary_path.as_deref().unwrap_or("");

        // Fast path: already running under us or externally on the target port.
        {
            let _lifecycle = lock(&self.inner.lifecycle);
            let exe = probe_litert_binary(configured_bin);
            let mut state = lock(&self.inner.state);
            state.reap(&self.inner.logs);

            if let Some(running) = &state.running
                && running.port == settings.port
                && running.args == args
                && running.config_json == config_json
                && exe.as_deref().is_none_or(|e| e == running.exe.as_path())
            {
                state.last_used = Instant::now();
            } else {
                drop(state);
                if litert_health_ok(settings.port) {
                    return Ok(endpoint);
                }
                if !settings.start_on_demand {
                    return Err(FsError::new(
                        "llm.server_stopped",
                        "litert-lm server is not running and start-on-demand is disabled",
                    ));
                }
                let exe = exe.ok_or_else(|| {
                    FsError::new("llm.litert_not_found", "litert-lm executable was not found")
                        .with_remedy(
                            "Install litert-lm or set its binary path in LiteRT-LM settings",
                        )
                })?;

                {
                    let mut state = lock(&self.inner.state);
                    state.kill();
                    state.failure = None;
                }

                if TcpListener::bind((Ipv4Addr::LOCALHOST, settings.port)).is_err() {
                    return Err(FsError::new(
                        "llm.port_in_use",
                        format!("port {} is already in use", settings.port),
                    )
                    .with_remedy("Stop the other server or choose another LiteRT-LM port"));
                }

                std::fs::write(&config_path, &config_json).map_err(|e| {
                    FsError::from_io(
                        "llm.spawn",
                        format!("could not write LiteRT config {}", config_path.display()),
                        e,
                    )
                })?;

                self.spawn_locked(&exe, &args, config_json, config_path, settings)?;
            }
        }

        self.wait_ready(START_TIMEOUT, cancel)?;
        lock(&self.inner.state).last_used = Instant::now();
        Ok(endpoint)
    }

    fn spawn_locked(
        &self,
        exe: &Path,
        args: &[OsString],
        config_json: String,
        config_path: PathBuf,
        settings: &LiteRtSettings,
    ) -> Result<(), FsError> {
        let mut command = Command::new(exe);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(hint) = backend_accelerator_hint(settings.backend) {
            command.env("LITERT_ACCELERATOR_HINT", hint);
        }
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

        let display_args: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        lock(&self.inner.logs).clear();
        push_log(
            &self.inner.logs,
            &format!("$ {} {}", exe.display(), display_args.join(" ")),
            "",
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
            let secret = SecretText::default();
            if let Err(e) = std::thread::Builder::new()
                .name("litert-log".into())
                .spawn(move || pump(pipe, &logs, &secret))
            {
                let _ = child.kill();
                let _ = child.wait();
                return Err(FsError::from_io(
                    "llm.thread",
                    "could not read litert-lm output",
                    e,
                ));
            }
        }

        info!(
            "litert-lm started (pid {}) on port {}",
            child.id(),
            settings.port
        );
        let generation = {
            let mut state = lock(&self.inner.state);
            state.generation += 1;
            state.last_used = Instant::now();
            state.running = Some(RunningLiteRt {
                child,
                port: settings.port,
                exe: exe.to_path_buf(),
                args: args.to_vec(),
                config_json,
                config_path,
                ready: false,
            });
            state.generation
        };

        let weak = Arc::downgrade(&self.inner);
        if let Err(e) = std::thread::Builder::new()
            .name("litert-monitor".into())
            .spawn(move || monitor_litert(&weak, generation))
        {
            lock(&self.inner.state).kill();
            return Err(FsError::from_io(
                "llm.thread",
                "could not watch litert-lm",
                e,
            ));
        }
        Ok(())
    }

    fn wait_ready(&self, timeout: Duration, cancel: &AtomicBool) -> Result<(), FsError> {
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
                            .unwrap_or_else(|| "litert-lm is not running".to_owned());
                        return Err(FsError::new("llm.server_failed", why));
                    }
                }
            };
            if litert_health_ok(port) {
                if let Some(running) = lock(&self.inner.state).running.as_mut() {
                    running.ready = true;
                }
                continue;
            }
            if started.elapsed() >= timeout {
                let why = format!("litert-lm did not answer within {}s", timeout.as_secs());
                let mut state = lock(&self.inner.state);
                state.kill();
                state.failure = Some(why.clone());
                return Err(FsError::new("llm.server_timeout", why));
            }
            std::thread::sleep(HEALTH_POLL);
        }
    }
}

fn monitor_litert(inner: &Weak<LiteRtInner>, generation: u64) {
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
        if state.in_flight > 0 {
            continue;
        }
        let idle = state
            .idle_stop
            .is_some_and(|limit| state.last_used.elapsed() >= limit);
        if idle {
            info!("litert-lm stopped after being idle");
            state.kill();
            return;
        }
    }
}

fn format_stdin_prompt(prompt: &PromptPair) -> String {
    if prompt.system.trim().is_empty() {
        prompt.user.clone()
    } else {
        format!("{}\n\n{}", prompt.system.trim(), prompt.user)
    }
}

/// Runs `litert-lm run` in one-shot mode with the prompt piped strictly over stdin
/// (never on argv) as a fallback when `litert-lm serve` is unavailable.
///
/// # Errors
/// `llm.cancelled`, `llm.litert_not_found`, `llm.spawn`, `llm.thread`,
/// `llm.timeout`, `llm.litert_failed`, `llm.empty`.
pub fn run_one_shot(
    settings: &LiteRtSettings,
    prompt: &PromptPair,
    cancel: &AtomicBool,
) -> Result<String, FsError> {
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled_error());
    }
    let exe =
        probe_litert_binary(settings.binary_path.as_deref().unwrap_or("")).ok_or_else(|| {
            FsError::new("llm.litert_not_found", "litert-lm executable was not found")
                .with_remedy("Install litert-lm or set its binary path in LiteRT-LM settings")
        })?;

    let args = build_run_args(settings);
    let mut command = Command::new(&exe);
    command
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(hint) = backend_accelerator_hint(settings.backend) {
        command.env("LITERT_ACCELERATOR_HINT", hint);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        // CREATE_NO_WINDOW
        command.creation_flags(0x0800_0000);
    }

    let mut child = command.spawn().map_err(|e| {
        FsError::from_io("llm.spawn", format!("could not start {}", exe.display()), e)
    })?;

    let stdin_bytes = format_stdin_prompt(prompt).into_bytes();
    if let Some(mut stdin) = child.stdin.take()
        && let Err(e) = std::thread::Builder::new()
            .name("litert-stdin".into())
            .spawn(move || {
                let _ = stdin.write_all(&stdin_bytes);
            })
    {
        let _ = child.kill();
        let _ = child.wait();
        return Err(FsError::from_io(
            "llm.thread",
            "could not write litert-lm stdin",
            e,
        ));
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::Builder::new()
        .name("litert-stdout".into())
        .spawn(move || {
            let mut out = Vec::new();
            if let Some(pipe) = stdout_pipe {
                let _ = pipe.take(MAX_REPLY_BYTES).read_to_end(&mut out);
            }
            out
        })
        .map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            FsError::from_io("llm.thread", "could not read litert-lm stdout", e)
        })?;

    let stderr_thread = std::thread::Builder::new()
        .name("litert-stderr".into())
        .spawn(move || {
            let mut out = Vec::new();
            if let Some(pipe) = stderr_pipe {
                let _ = pipe.take(MAX_STDERR_BYTES).read_to_end(&mut out);
            }
            out
        })
        .map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            FsError::from_io("llm.thread", "could not read litert-lm stderr", e)
        })?;

    let started = Instant::now();
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(cancelled_error());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= LLM_STEP_TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(FsError::new(
                        "llm.timeout",
                        format!(
                            "litert-lm run timed out after {}s",
                            LLM_STEP_TIMEOUT.as_secs()
                        ),
                    ));
                }
                std::thread::sleep(CANCEL_POLL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(FsError::from_io(
                    "llm.litert_failed",
                    "failed waiting for litert-lm",
                    e,
                ));
            }
        }
    };

    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();

    if !status.success() {
        let raw_err = String::from_utf8_lossy(&stderr_bytes);
        let clean = sanitize_control_bytes(raw_err.trim());
        let redacted = redact_secrets(&clean);
        let preview: String = redacted.chars().take(300).collect();
        let msg = if preview.is_empty() {
            format!("litert-lm exited with {status}")
        } else {
            format!("litert-lm exited with {status}: {preview}")
        };
        return Err(FsError::new("llm.litert_failed", msg));
    }

    let reply = String::from_utf8_lossy(&stdout_bytes).trim().to_owned();
    if reply.is_empty() {
        return Err(FsError::new("llm.empty", "litert-lm returned no text"));
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::llm::llama::LOG_CAPACITY;
    use crate::util::TempDir;

    fn as_strings(args: Vec<OsString>) -> Vec<String> {
        args.into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn gemma4_presets_catalog_is_complete_and_unique() {
        assert_eq!(GEMMA4_PRESETS.len(), 4);
        let mut ids = HashSet::new();
        let mut recommended_count = 0;
        for preset in GEMMA4_PRESETS {
            assert!(ids.insert(preset.id), "duplicate preset id {}", preset.id);
            assert!(preset.repo.starts_with("litert-community/"));
            assert!(preset.filename.ends_with(".litertlm"));
            assert!(!preset.approx_size_gb.is_empty());
            assert!(!preset.description.is_empty());
            if preset.recommended {
                recommended_count += 1;
            }
        }
        assert_eq!(recommended_count, 1);
        let default_preset = find_gemma4_preset("gemma-4-E4B-it").expect("E4B preset");
        assert!(default_preset.recommended);
        assert_eq!(default_preset.filename, DEFAULT_LITERT_MODEL_FILE);
    }

    #[test]
    fn backend_flags_cover_all_variants() {
        let cases = [
            (LiteRtBackend::Auto, None, None),
            (LiteRtBackend::Gpu, Some("gpu"), None),
            (
                LiteRtBackend::TensorRtRtx,
                Some("npu"),
                Some("tensorrt_rtx"),
            ),
            (LiteRtBackend::Vulkan, Some("gpu"), Some("vulkan")),
            (LiteRtBackend::DirectX12, Some("gpu"), Some("directx12")),
            (
                LiteRtBackend::OpenVinoNpu,
                Some("npu"),
                Some("openvino_npu"),
            ),
            (LiteRtBackend::CoreMl, Some("npu"), Some("coreml")),
            (LiteRtBackend::Cpu, Some("cpu"), None),
        ];
        let cfg_path = Path::new("/tmp/litert-test.json");
        for (backend, expected_flag, expected_hint) in cases {
            assert_eq!(backend_cli_flag(backend), expected_flag);
            assert_eq!(backend_accelerator_hint(backend), expected_hint);

            let settings = LiteRtSettings {
                backend,
                speculative_decoding: true,
                max_tokens: 4096,
                model_path: Some("/models/gemma-4-E4B-it.litertlm".to_owned()),
                ..LiteRtSettings::default()
            };
            let cfg: serde_json::Value =
                serde_json::from_str(&build_litert_config_json(&settings)).unwrap();
            assert_eq!(
                cfg["default"].get("backend").and_then(|v| v.as_str()),
                expected_flag
            );
            assert_eq!(cfg["default"]["cache"], "disk");
            assert_eq!(cfg["default"]["thinking"], false);
            assert_eq!(cfg["default"]["speculative_decoding"], "adaptive");
            assert_eq!(cfg["default"]["max_num_tokens"], 4096);

            let serve = as_strings(build_serve_args(&settings, 18081, cfg_path));
            assert_eq!(serve[0], "serve");
            assert!(serve.contains(&"--config".to_owned()));
            assert!(serve.contains(&"--host".to_owned()));
            assert!(serve.contains(&"127.0.0.1".to_owned()));
            assert!(serve.contains(&"--port".to_owned()));
            assert!(serve.contains(&"18081".to_owned()));
            assert!(!serve.iter().any(|a| a.starts_with("--backend")));

            let run = as_strings(build_run_args(&settings));
            assert_eq!(run[0], "run");
            if let Some(flag) = expected_flag {
                assert!(run.contains(&format!("--backend={flag}")));
            } else {
                assert!(!run.iter().any(|a| a.starts_with("--backend")));
            }
            assert!(run.contains(&"--cache=disk".to_owned()));
            assert!(run.contains(&"--thinking=false".to_owned()));
            assert!(run.contains(&"--speculative-decoding=adaptive".to_owned()));
            assert!(run.contains(&"--max-num-tokens".to_owned()));
            assert!(!run.contains(&"--port".to_owned()));
            assert_eq!(
                run.last().map(String::as_str),
                Some("/models/gemma-4-E4B-it.litertlm")
            );
        }
    }

    #[test]
    fn speculative_decoding_flag_omitted_when_disabled() {
        let settings = LiteRtSettings {
            backend: LiteRtBackend::Cpu,
            speculative_decoding: false,
            max_tokens: 512,
            ..LiteRtSettings::default()
        };
        let cfg: serde_json::Value =
            serde_json::from_str(&build_litert_config_json(&settings)).unwrap();
        assert_eq!(cfg["default"]["speculative_decoding"], "off");
        assert!(cfg["default"].get("max_num_tokens").is_none());
        let run = as_strings(build_run_args(&settings));
        assert!(!run.iter().any(|a| a.contains("speculative-decoding")));
        assert!(!run.iter().any(|a| a.contains("max-num-tokens")));
    }

    #[test]
    fn probe_binary_prefers_explicit_then_path_then_fallback() {
        let dir = TempDir::new("litert-probe");
        let explicit_dir = dir.path().join("explicit");
        let path_dir = dir.path().join("inpath");
        let fallback_dir = dir.path().join("fallback");
        std::fs::create_dir_all(&explicit_dir).unwrap();
        std::fs::create_dir_all(&path_dir).unwrap();
        std::fs::create_dir_all(&fallback_dir).unwrap();

        let explicit_bin = explicit_dir.join(LITERT_EXE);
        let path_bin = path_dir.join(LITERT_EXE);
        let fallback_bin = fallback_dir.join(LITERT_EXE);
        std::fs::write(&explicit_bin, b"bin").unwrap();
        std::fs::write(&path_bin, b"bin").unwrap();
        std::fs::write(&fallback_bin, b"bin").unwrap();

        let path_env = std::env::join_paths([&path_dir]).unwrap();
        assert_eq!(
            probe_binary_in(
                explicit_bin.to_str().unwrap(),
                LITERT_EXE,
                Some(path_env.as_os_str()),
                std::slice::from_ref(&fallback_bin),
            ),
            Some(explicit_bin)
        );
        assert_eq!(
            probe_binary_in(
                "",
                LITERT_EXE,
                Some(path_env.as_os_str()),
                std::slice::from_ref(&fallback_bin),
            ),
            Some(path_bin)
        );
        assert_eq!(
            probe_binary_in("", LITERT_EXE, None, std::slice::from_ref(&fallback_bin)),
            Some(fallback_bin)
        );
    }

    #[test]
    fn import_gemma_model_validates_extension_size_and_rejects_traversal() {
        let dir = TempDir::new("litert-import");
        let models_dir = dir.path().join("models");

        // Reject parent-directory traversal
        let traversal = dir.path().join("..").join("escape.litertlm");
        assert_eq!(
            import_gemma_model(&traversal, &models_dir)
                .unwrap_err()
                .code(),
            "llm.invalid_path"
        );

        // Reject unsupported extension
        let bad_ext = dir.path().join("notes.txt");
        std::fs::write(&bad_ext, b"hello").unwrap();
        assert_eq!(
            import_gemma_model(&bad_ext, &models_dir)
                .unwrap_err()
                .code(),
            "llm.invalid_extension"
        );

        // Reject empty file
        let empty = dir.path().join("empty.litertlm");
        std::fs::write(&empty, b"").unwrap();
        assert_eq!(
            import_gemma_model(&empty, &models_dir).unwrap_err().code(),
            "llm.empty_model"
        );

        // Accept valid .litertlm file
        let valid = dir.path().join("gemma-4-E4B-it.litertlm");
        std::fs::write(&valid, b"litert-payload").unwrap();
        let imported = import_gemma_model(&valid, &models_dir).unwrap();
        assert_eq!(
            imported,
            models_dir.join("litert").join("gemma-4-E4B-it.litertlm")
        );
        assert_eq!(std::fs::read(&imported).unwrap(), b"litert-payload");
    }

    #[test]
    fn supervisor_starts_stopped_and_redacts_logs() {
        let supervisor = LiteRtSupervisor::new();
        assert_eq!(supervisor.status(), ServerStatus::Stopped);
        assert!(supervisor.logs().is_empty());

        for i in 0..LOG_CAPACITY + 3 {
            push_log(
                &supervisor.inner.logs,
                &format!("litert line {i} Authorization: Bearer secretToken123456\x07\r\n"),
                "",
            );
        }
        let logs = supervisor.logs();
        assert_eq!(logs.len(), LOG_CAPACITY);
        assert!(logs[0].starts_with("litert line 3 "));
        assert!(!logs.iter().any(|l| l.contains("secretToken123456")));
        assert!(!logs.iter().any(|l| l.contains('\x07')));

        // Idle tick on a stopped supervisor is a clean no-op.
        supervisor.idle_tick(Instant::now() + DEFAULT_IDLE_STOP);
        assert_eq!(supervisor.status(), ServerStatus::Stopped);
    }

    #[test]
    fn run_one_shot_respects_pre_cancellation() {
        let settings = LiteRtSettings::default();
        let prompt = PromptPair {
            system: "clean".to_owned(),
            user: "hello".to_owned(),
        };
        let cancel = AtomicBool::new(true);
        let err = run_one_shot(&settings, &prompt, &cancel).unwrap_err();
        assert_eq!(err.code(), "llm.cancelled");
    }
}
