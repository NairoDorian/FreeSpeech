//! Day-1 Text-to-Speech (`TtsEngine`) seam backed by `audiocpp` dynamic loading
//! when `--features tts` is enabled, or a clean structured stub when disabled.
//!
//! Coexistence rules (`C:/Users/Z/Downloads/PROJECTS/audiocpp-rs/docs/coexistence.md`):
//! - `audiocpp` is ALWAYS loaded as a dynamic shared library from an isolated
//!   `<app_data>/tts-runtime/` directory so its ggml symbols stay private and
//!   never collide with `transcribe-cpp`'s ggml.
//! - Once loaded, the dynamic library path is fixed for the process lifetime
//!   (`OnceLock`); installing or switching to a different library path flags
//!   `restart_required` and emits a user-facing [`Notice`].
//! - `AbiMismatch` produces a structured [`Notice`] telling the user to update
//!   the runtime inside `tts-runtime/`.
//! - A [`HalfDuplexHook`] pauses capture VAD while TTS synthesis/playback is
//!   active so the app never transcribes its own voice.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use fs_core::{
    FsError, Notice, NoticeSeverity, NoticeSource, Result, TtsEngine, TtsOutput, TtsRequest,
};
use serde::{Deserialize, Serialize};

/// Isolated directory under `<app_data>` holding the dynamic `audiocpp` runtime.
pub const TTS_RUNTIME_DIR: &str = "tts-runtime";

/// Platform-specific shared library filename inside [`TTS_RUNTIME_DIR`].
pub const AUDIOCPP_LIB_FILENAME: &str = if cfg!(windows) {
    "audiocpp.dll"
} else if cfg!(target_os = "macos") {
    "libaudiocpp.dylib"
} else {
    "libaudiocpp.so"
};

/// Resolves the canonical dynamic `audiocpp` library path under `app_data_dir`,
/// checking `AUDIOCPP_LIB_PATH` / `AUDIOCPP_LIB` env overrides first, then
/// `<app_data_dir>/tts-runtime/<lib>`, then beside the running executable.
#[must_use]
pub fn tts_runtime_library_path(app_data_dir: &Path) -> PathBuf {
    for env_key in ["AUDIOCPP_LIB_PATH", "AUDIOCPP_LIB"] {
        if let Some(val) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(val);
            if p.is_file() {
                return p;
            }
        }
    }
    let isolated = app_data_dir
        .join(TTS_RUNTIME_DIR)
        .join(AUDIOCPP_LIB_FILENAME);
    if isolated.is_file() {
        return isolated;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(AUDIOCPP_LIB_FILENAME);
        if sibling.is_file() {
            return sibling;
        }
    }
    isolated
}

/// Dynamic model option metadata surfaced from `audiocpp::Model::options()`
/// so settings UIs require zero per-family hardcoding.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsOptionDescriptor {
    pub name: String,
    pub value_name: String,
    pub description: String,
    pub default_value: String,
    pub min_value: String,
    pub max_value: String,
    pub required: bool,
}

/// Runtime loader status for the Settings UI and diagnostic strip.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsRuntimeStatus {
    pub feature_enabled: bool,
    pub library_loaded: bool,
    pub loaded_path: Option<PathBuf>,
    pub abi_version: Option<String>,
    pub restart_required: bool,
    pub notice: Option<Notice>,
}

/// Shared ref-counted half-duplex VAD pause hook.
///
/// Audio capture checks [`Self::is_vad_paused`] before passing frames into the
/// speech gate / STT stream while one or more TTS synthesis/playback guards
/// are active. Overlapping guards never resume VAD early.
#[derive(Clone, Debug, Default)]
pub struct HalfDuplexHook {
    pause_count: Arc<AtomicUsize>,
}

impl HalfDuplexHook {
    /// Creates a new hook starting unpaused.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether capture VAD should currently suppress microphone input.
    #[must_use]
    pub fn is_vad_paused(&self) -> bool {
        self.pause_count.load(Ordering::Acquire) > 0
    }

    /// Returns the number of currently active pause guards.
    #[must_use]
    pub fn active_guards(&self) -> usize {
        self.pause_count.load(Ordering::Acquire)
    }

    /// Acquires an RAII guard that pauses capture VAD until all active guards drop.
    #[must_use]
    pub fn pause_vad(&self) -> HalfDuplexGuard {
        self.pause_count.fetch_add(1, Ordering::AcqRel);
        HalfDuplexGuard {
            pause_count: Arc::clone(&self.pause_count),
        }
    }
}

/// RAII guard restoring capture VAD when the last active guard drops.
#[derive(Debug)]
pub struct HalfDuplexGuard {
    pause_count: Arc<AtomicUsize>,
}

impl Drop for HalfDuplexGuard {
    fn drop(&mut self) {
        self.pause_count.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Identity of a dynamically loaded runtime library: canonical path plus
/// on-disk size and mtime so an in-place upgrade triggers `restart_required`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RuntimeIdentity {
    canonical_path: PathBuf,
    size_bytes: Option<u64>,
    modified: Option<SystemTime>,
}

impl RuntimeIdentity {
    #[cfg_attr(not(feature = "tts"), allow(dead_code))]
    fn probe(path: &Path) -> Self {
        let canonical_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let meta = std::fs::metadata(&canonical_path).ok();
        let size_bytes = meta.as_ref().map(|m| m.len());
        let modified = meta.and_then(|m| m.modified().ok());
        Self {
            canonical_path,
            size_bytes,
            modified,
        }
    }
}

/// Process-wide record of the first dynamically loaded `audiocpp` library.
static LOADED_RUNTIME: OnceLock<RuntimeIdentity> = OnceLock::new();
/// Set when a caller requests switching to a different/updated runtime after load.
static RESTART_REQUIRED: AtomicBool = AtomicBool::new(false);

/// Builds the standard restart-required notice when the `OnceLock` runtime path
/// is already bound in this process.
#[must_use]
pub fn restart_required_notice(requested: &Path, active: &Path) -> Notice {
    Notice::new(
        NoticeSource::Engine,
        "engine.tts_restart_required",
        NoticeSeverity::Warning,
        format!(
            "TTS runtime is already loaded from {}; restart to switch to {}",
            active.display(),
            requested.display()
        ),
    )
    .with_remedy("Restart the application to activate the updated tts-runtime library")
}

/// Builds the standard ABI-mismatch notice when `tts-runtime/` holds an
/// incompatible `audiocpp` shared library.
#[must_use]
pub fn abi_mismatch_notice(detail: impl Into<String>) -> Notice {
    Notice::new(
        NoticeSource::Engine,
        "engine.tts_abi_mismatch",
        NoticeSeverity::Error,
        format!("Incompatible TTS runtime ABI: {}", detail.into()),
    )
    .with_remedy(format!(
        "Update {AUDIOCPP_LIB_FILENAME} inside the {TTS_RUNTIME_DIR}/ folder to a compatible build"
    ))
}

/// Stub [`TtsEngine`] used when `--features tts` is not compiled in or no voice
/// model is loaded yet.
#[derive(Clone, Debug)]
pub struct StubTtsEngine {
    voice_id: String,
    half_duplex: HalfDuplexHook,
}

impl Default for StubTtsEngine {
    fn default() -> Self {
        Self::new("stub", HalfDuplexHook::new())
    }
}

impl StubTtsEngine {
    /// Creates a stub engine reporting `voice_id`.
    #[must_use]
    pub fn new(voice_id: impl Into<String>, half_duplex: HalfDuplexHook) -> Self {
        Self {
            voice_id: voice_id.into(),
            half_duplex,
        }
    }

    /// Accesses the shared half-duplex VAD pause hook.
    #[must_use]
    pub fn half_duplex(&self) -> &HalfDuplexHook {
        &self.half_duplex
    }

    /// Stub models declare no runtime options.
    #[must_use]
    pub fn request_options(&self) -> Vec<TtsOptionDescriptor> {
        Vec::new()
    }
}

impl TtsEngine for StubTtsEngine {
    fn voice_id(&self) -> &str {
        &self.voice_id
    }

    fn synthesize(&self, _request: &TtsRequest) -> Result<TtsOutput> {
        Err(FsError::new(
            "engine.tts_disabled",
            "TTS engine is unavailable (compiled without the `tts` feature or no model loaded)",
        )
        .with_remedy(format!(
            "Enable the `tts` feature and place {AUDIOCPP_LIB_FILENAME} in {TTS_RUNTIME_DIR}/"
        )))
    }
}

// ---------------------------------------------------------------------------
// Feature-gated `audiocpp` dynamic loader implementation
// ---------------------------------------------------------------------------

#[cfg(feature = "tts")]
mod dynamic_impl {
    use super::*;
    use std::sync::{Mutex, PoisonError};

    use audiocpp::{
        Backend, BackendKind, CancelHandle, Mode, Model, ModelConfig, OptionScope, Options,
        Registry, Request, ResultData, Session, Status, Task,
    };

    use crate::backend::{BackendPreference, ComputeBudgetManager};

    /// Loads `audiocpp` dynamically from `<app_data_dir>/tts-runtime/` (or an
    /// explicit library path), checks C ABI compatibility, routes logs to `log`,
    /// and records the path in the process-wide `OnceLock`.
    pub fn load_tts_runtime(library_path: &Path) -> Result<TtsRuntimeStatus> {
        let requested = RuntimeIdentity::probe(library_path);
        if let Some(existing) = LOADED_RUNTIME.get() {
            if *existing != requested {
                RESTART_REQUIRED.store(true, Ordering::Release);
                let notice =
                    restart_required_notice(&requested.canonical_path, &existing.canonical_path);
                return Ok(TtsRuntimeStatus {
                    feature_enabled: true,
                    library_loaded: true,
                    loaded_path: Some(existing.canonical_path.clone()),
                    abi_version: audiocpp::try_abi_version().ok().map(|v| v.to_string()),
                    restart_required: true,
                    notice: Some(notice),
                });
            }
            return Ok(runtime_status());
        }

        match audiocpp::load_library(library_path) {
            Ok(abi) => {
                let _ = LOADED_RUNTIME.set(requested);
                audiocpp::logging::route_to_log();
                log::info!(
                    "Loaded dynamic audiocpp runtime from {} (C ABI {abi})",
                    library_path.display()
                );
                Ok(TtsRuntimeStatus {
                    feature_enabled: true,
                    library_loaded: true,
                    loaded_path: Some(library_path.to_path_buf()),
                    abi_version: Some(abi.to_string()),
                    restart_required: false,
                    notice: None,
                })
            }
            Err(err) if err.status() == Status::AbiMismatch => {
                let notice = abi_mismatch_notice(err.to_string());
                Ok(TtsRuntimeStatus {
                    feature_enabled: true,
                    library_loaded: false,
                    loaded_path: None,
                    abi_version: None,
                    restart_required: false,
                    notice: Some(notice),
                })
            }
            Err(err)
                if err.status() == Status::InvalidArgument
                    && err.message().to_ascii_lowercase().contains("already loaded") =>
            {
                RESTART_REQUIRED.store(true, Ordering::Release);
                let active = audiocpp::loaded_library_path()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("<already loaded>"));
                let notice = restart_required_notice(&requested.canonical_path, &active);
                Ok(TtsRuntimeStatus {
                    feature_enabled: true,
                    library_loaded: true,
                    loaded_path: Some(active),
                    abi_version: audiocpp::try_abi_version().ok().map(|v| v.to_string()),
                    restart_required: true,
                    notice: Some(notice),
                })
            }
            Err(err) => Err(FsError::new(
                "engine.tts_runtime_load",
                format!(
                    "failed to load dynamic audiocpp library {}: {err}",
                    library_path.display()
                ),
            )
            .with_remedy(format!(
                "Ensure {AUDIOCPP_LIB_FILENAME} and its dependencies exist inside {TTS_RUNTIME_DIR}/"
            ))),
        }
    }

    /// Queries the current dynamic TTS runtime status.
    #[must_use]
    pub fn runtime_status() -> TtsRuntimeStatus {
        let loaded = audiocpp::is_library_loaded();
        let loaded_path = LOADED_RUNTIME
            .get()
            .map(|id| id.canonical_path.clone())
            .or_else(|| audiocpp::loaded_library_path().map(Path::to_path_buf));
        let restart_required = RESTART_REQUIRED.load(Ordering::Acquire);
        TtsRuntimeStatus {
            feature_enabled: true,
            library_loaded: loaded,
            loaded_path,
            abi_version: if loaded {
                audiocpp::try_abi_version().ok().map(|v| v.to_string())
            } else {
                None
            },
            restart_required,
            notice: None,
        }
    }

    fn map_backend(pref: BackendPreference, threads: usize) -> Backend {
        let kind = match pref {
            BackendPreference::Auto => BackendKind::Best,
            BackendPreference::Cuda => BackendKind::Cuda,
            BackendPreference::Vulkan
            | BackendPreference::VulkanNvidia
            | BackendPreference::VulkanIntel => BackendKind::Vulkan,
            BackendPreference::Metal => BackendKind::Metal,
            BackendPreference::Rocm => BackendKind::Hip,
            BackendPreference::Cpu => BackendKind::Cpu,
        };
        Backend::new(kind).threads(i32::try_from(threads.max(1)).unwrap_or(1))
    }

    /// Live `audiocpp` dynamic TTS engine implementing [`TtsEngine`].
    pub struct AudioCppTtsEngine {
        voice_id: String,
        family: String,
        request_options: Vec<TtsOptionDescriptor>,
        session: Mutex<Session>,
        cancel_handle: CancelHandle,
        half_duplex: HalfDuplexHook,
    }

    impl std::fmt::Debug for AudioCppTtsEngine {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AudioCppTtsEngine")
                .field("voice_id", &self.voice_id)
                .field("family", &self.family)
                .finish_non_exhaustive()
        }
    }

    impl AudioCppTtsEngine {
        /// Loads the dynamic library from `app_data_dir/tts-runtime/`, opens
        /// `model_path`, reads dynamic `model.options(OptionScope::Request)`,
        /// and keeps one warm TTS session sized to the explicit TTS thread
        /// budget from [`ComputeBudgetManager`].
        pub fn load(
            app_data_dir: &Path,
            model_path: &Path,
            family_hint: Option<&str>,
            default_voice_id: impl Into<String>,
            backend: BackendPreference,
            budget: &ComputeBudgetManager,
            half_duplex: HalfDuplexHook,
        ) -> Result<Self> {
            let lib_path = tts_runtime_library_path(app_data_dir);
            let status = load_tts_runtime(&lib_path)?;
            if status.restart_required {
                let notice = status.notice.unwrap_or_else(|| {
                    restart_required_notice(
                        &lib_path,
                        status.loaded_path.as_deref().unwrap_or(&lib_path),
                    )
                });
                let mut err = FsError::new(notice.code.as_str().to_owned(), notice.message);
                if let Some(remedy) = notice.remedy {
                    err = err.with_remedy(remedy);
                }
                return Err(err);
            }
            if !status.library_loaded {
                if let Some(notice) = status.notice {
                    let mut err = FsError::new(notice.code.as_str().to_owned(), notice.message);
                    if let Some(remedy) = notice.remedy {
                        err = err.with_remedy(remedy);
                    }
                    return Err(err);
                }
                return Err(FsError::new(
                    "engine.tts_runtime_unavailable",
                    format!("TTS runtime library is not loaded ({})", lib_path.display()),
                ));
            }

            let registry = Registry::new().map_err(|err| {
                let code = if err.status() == Status::AbiMismatch {
                    "engine.tts_abi_mismatch"
                } else {
                    "engine.tts_registry"
                };
                FsError::new(code, format!("failed to create audiocpp registry: {err}"))
            })?;

            let config = match family_hint {
                Some(family) if !family.is_empty() => ModelConfig::family(family),
                _ => ModelConfig::default(),
            };
            let model =
                Model::load(&registry, model_path, &config, &Options::new()).map_err(|err| {
                    FsError::new(
                        "engine.tts_model_load",
                        format!("failed to load TTS model {}: {err}", model_path.display()),
                    )
                })?;

            let request_options: Vec<TtsOptionDescriptor> = model
                .options(OptionScope::Request)
                .into_iter()
                .map(|o| TtsOptionDescriptor {
                    name: o.name,
                    value_name: o.value_name,
                    description: o.description,
                    default_value: o.default_value,
                    min_value: o.min_value,
                    max_value: o.max_value,
                    required: o.required,
                })
                .collect();

            let tts_threads = budget.split_threads(1, true).tts_threads.max(1);
            let backend_cfg = map_backend(backend, tts_threads);
            let session = model
                .session(&Task::Tts, Mode::Offline, &backend_cfg, &Options::new())
                .map_err(|err| {
                    FsError::new(
                        "engine.tts_session",
                        format!("failed to open audiocpp TTS session: {err}"),
                    )
                })?;

            let cancel_handle = session.cancel_handle();
            Ok(Self {
                voice_id: default_voice_id.into(),
                family: model.family(),
                request_options,
                session: Mutex::new(session),
                cancel_handle,
                half_duplex,
            })
        }

        /// Requests cancellation of an in-flight offline TTS synthesis (C ABI 0.8+).
        pub fn cancel(&self) -> Result<()> {
            self.cancel_handle.cancel().map_err(|err| {
                FsError::new(
                    "engine.tts_cancel",
                    format!("audiocpp cancel failed: {err}"),
                )
            })
        }

        /// Dynamic request options declared by the loaded TTS model spec.
        #[must_use]
        pub fn request_options(&self) -> &[TtsOptionDescriptor] {
            &self.request_options
        }

        /// Model family reported by `audiocpp`.
        #[must_use]
        pub fn family(&self) -> &str {
            &self.family
        }

        /// Shared half-duplex VAD pause hook.
        #[must_use]
        pub fn half_duplex(&self) -> &HalfDuplexHook {
            &self.half_duplex
        }
    }

    impl TtsEngine for AudioCppTtsEngine {
        fn voice_id(&self) -> &str {
            &self.voice_id
        }

        fn synthesize(&self, request: &TtsRequest) -> Result<TtsOutput> {
            let _vad_pause = self.half_duplex.pause_vad();
            let mut req = Request::try_new().map_err(|err| {
                FsError::new(
                    "engine.tts_request",
                    format!("cannot create TTS request: {err}"),
                )
            })?;
            req.text(&request.text).map_err(|err| {
                FsError::new("engine.tts_request", format!("invalid TTS text: {err}"))
            })?;
            let voice = request
                .voice
                .as_deref()
                .filter(|v| !v.is_empty())
                .unwrap_or(&self.voice_id);
            if !voice.is_empty() {
                req.voice_id(voice).map_err(|err| {
                    FsError::new(
                        "engine.tts_request",
                        format!("invalid voice_id '{voice}': {err}"),
                    )
                })?;
            }
            if request.speed.is_finite()
                && request.speed > 0.0
                && (request.speed - 1.0).abs() > 1e-3
            {
                req.speaking_rate(request.speed).map_err(|err| {
                    FsError::new(
                        "engine.tts_request",
                        format!("invalid speaking_rate {}: {err}", request.speed),
                    )
                })?;
            }

            let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
            let result = session.run(&req).map_err(|err| {
                FsError::new(
                    "engine.tts_run",
                    format!("audiocpp synthesis failed: {err}"),
                )
            })?;
            let audio = result.audio().ok_or_else(|| {
                FsError::new("engine.tts_no_audio", "TTS model returned no audio buffer")
            })?;
            let channels = usize::from(audio.channels.max(1));
            let samples = if channels == 1 {
                audio.samples.to_vec()
            } else {
                audio
                    .samples
                    .chunks_exact(channels)
                    .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                    .collect()
            };
            Ok(TtsOutput {
                samples,
                sample_rate: audio.sample_rate,
            })
        }
    }
}

#[cfg(feature = "tts")]
pub use dynamic_impl::{AudioCppTtsEngine, load_tts_runtime, runtime_status};

#[cfg(not(feature = "tts"))]
/// Returns the disabled TTS runtime status when compiled without `--features tts`.
#[must_use]
pub fn runtime_status() -> TtsRuntimeStatus {
    TtsRuntimeStatus {
        feature_enabled: false,
        library_loaded: false,
        loaded_path: LOADED_RUNTIME.get().map(|id| id.canonical_path.clone()),
        abi_version: None,
        restart_required: RESTART_REQUIRED.load(Ordering::Acquire),
        notice: None,
    }
}

#[cfg(not(feature = "tts"))]
/// No-op loader returning a structured disabled error when compiled without `--features tts`.
pub fn load_tts_runtime(_library_path: &Path) -> Result<TtsRuntimeStatus> {
    Err(FsError::new(
        "engine.tts_disabled",
        "TTS support is not compiled into this build (enable `--features tts`)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_duplex_guard_is_ref_counted_for_overlapping_guards() {
        let hook = HalfDuplexHook::new();
        assert!(!hook.is_vad_paused());
        assert_eq!(hook.active_guards(), 0);
        let g1 = hook.pause_vad();
        assert!(hook.is_vad_paused());
        assert_eq!(hook.active_guards(), 1);
        {
            let _g2 = hook.pause_vad();
            assert!(hook.is_vad_paused());
            assert_eq!(hook.active_guards(), 2);
        }
        // First guard is still held, so VAD remains paused.
        assert!(hook.is_vad_paused());
        assert_eq!(hook.active_guards(), 1);
        drop(g1);
        assert!(!hook.is_vad_paused());
        assert_eq!(hook.active_guards(), 0);
    }

    #[test]
    fn stub_tts_engine_returns_structured_error_and_notices_have_codes() {
        let stub = StubTtsEngine::default();
        assert_eq!(stub.voice_id(), "stub");
        assert!(stub.request_options().is_empty());
        let err = stub
            .synthesize(&TtsRequest {
                text: "hello".to_owned(),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err.code(), "engine.tts_disabled");

        let abi = abi_mismatch_notice("found 0.2.0, need 0.4.0+");
        assert_eq!(abi.code.as_str(), "engine.tts_abi_mismatch");
        assert_eq!(abi.severity, NoticeSeverity::Error);

        let restart = restart_required_notice(Path::new("new.dll"), Path::new("old.dll"));
        assert_eq!(restart.code.as_str(), "engine.tts_restart_required");
        assert_eq!(restart.severity, NoticeSeverity::Warning);
    }
}
