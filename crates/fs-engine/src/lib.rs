//! Layer 4 inference engine crate for the pure-Rust GPUI workspace.
//!
//! Sole crate importing `transcribe-cpp` (and optional dynamic `audiocpp`
//! behind `--features tts`). Zero `gpui-kit` dependency.
//!
//! Modules:
//! - [`vad_denoise`]: `EarshotVadGate` (`FrameVad`) & `RnnoiseDenoiser` (`FrameDenoiser`)
//! - [`backend`]: device discovery, backend resolution, CPU fallback ledger, `ComputeBudgetManager`
//! - [`streaming`]: native streaming latency, UTF-8 prefix reconciliation, live vocabulary, bounded `StreamHandle`
//! - [`multi_stt`]: parallel Multi-STT runner (primary + 1..=8 extras) with bounded concurrency
//! - [`language_id`]: pure `LanguagePolicy` + VoxLingua107 ECAPA CPU detector
//! - [`gpu_addons`]: CUDA 13 per-SM add-on status, SHA-256 install, Windows `LoadLibraryExW` preload
//! - [`worker_ipc`]: length-prefixed JSON IPC seam for crash-isolated child inference
//! - [`tts`]: Day-1 `TtsEngine` dynamic `audiocpp` / stub adapter

pub mod backend;
pub mod gpu_addons;
pub mod language_id;
pub mod multi_stt;
pub mod streaming;
pub mod tts;
pub mod vad_denoise;
pub mod worker_ipc;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use fs_core::{FailureLedger, FsError, Result, SttEngine, SttOptions, SttOutput, TranscriptToken};
use log::{info, warn};
use transcribe_cpp::{
    ErrorKind, Feature, Model, ModelOptions, RunOptions, Session, SessionOptions, Transcript,
};

use crate::backend::{BackendPreference, BackendResolver, ComputeBudgetManager};
use crate::streaming::{StreamConfig, StreamHandle, StreamSnapshot, vocabulary_for_batch};

pub use backend::{
    BackendPreference as EngineBackendPreference, BackendResolver as EngineBackendResolver,
    ComputeBudgetManager as EngineComputeBudgetManager, ComputeDevice, ComputeDeviceType,
    ThreadBudget, TranscribeVramProbe, VramProbe, VramSnapshot, describe_compute_devices,
    init_transcribe_backend, init_transcribe_backend_with, list_compute_devices, runs_on_cpu_only,
};
pub use language_id::{
    DETECTOR, DETECTOR_LABELS, DetectFallback, LangIdDetector, LanguageDecision,
    LanguageDetectionMode, LanguagePolicy, LanguageSource, LanguageStatus, ModelLanguageProfile,
    RunLanguagePlan, cpp_translation_task, plan_run_languages, spoken_language_allowlist,
};
pub use multi_stt::{
    DEFAULT_MAX_CONCURRENCY, MAX_EXTRA_MODELS, MultiSttCandidate, MultiSttRequest, MultiSttResult,
    MultiSttRunner, MultiSttSlotConfig,
};
pub use streaming::{
    DEFAULT_FINALIZE_TIMEOUT, DEFAULT_STREAM_QUEUE_CAPACITY, LatencyPoint, NativeStreamingLatency,
    NativeStreamingLatencyKind, NativeStreamingLatencyPreset, R2T2_CHUNK_MS_DEFAULT,
    R2T2_CHUNK_MS_MAX, R2T2_CHUNK_MS_MIN, StreamFinalized, final_stream_text, latency_point,
    native_streaming_latency_kind, r2t2_chunk_ms_is_valid, reconcile_stream_display,
    stream_decodes_with_vocabulary, stream_extension_for, vocabulary_for_stream,
};
pub use tts::{
    AUDIOCPP_LIB_FILENAME, HalfDuplexGuard, HalfDuplexHook, StubTtsEngine, TTS_RUNTIME_DIR,
    TtsOptionDescriptor, TtsRuntimeStatus, tts_runtime_library_path,
};
pub use vad_denoise::{
    DenoiseControls, DenoiseParams, EarshotVadGate, MAX_DENOISE_VAD_GRACE_MS,
    RNNOISE_FRAME_SAMPLES, RNNOISE_SAMPLE_RATE, RnnoiseDenoiser, VAD_FRAME_SAMPLES,
    VAD_OFFLINE_HANGOVER_MS, VAD_ONSET_MS, VAD_PREROLL_MS, VAD_SAMPLE_RATE,
    VAD_STREAMING_HANGOVER_MS, VadGateOutput, VadTailReport, score_frames,
};
pub use worker_ipc::{
    DEFAULT_WORKER_TIMEOUT, IsolatedWorkerClient, MAGIC_PCM_FRAME, MAX_WORKER_FRAME_BYTES,
    WORKER_PROTOCOL_VERSION, WorkerRequest, WorkerResponse, read_frame, read_request_frame,
    serve_worker_loop, write_frame, write_request_frame,
};

/// Configuration for loading a [`TranscribeEngine`] instance.
#[derive(Clone, Debug)]
pub struct TranscribeEngineConfig {
    pub model_id: String,
    pub model_path: PathBuf,
    pub global_backend: BackendPreference,
    pub per_model_backend: Option<BackendPreference>,
    pub preferred_gpu_key: Option<String>,
    pub spoken_languages: Vec<String>,
    pub tts_active: bool,
}

impl TranscribeEngineConfig {
    /// Creates a default auto-backend configuration for `model_id` at `model_path`.
    #[must_use]
    pub fn new(model_id: impl Into<String>, model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_id: model_id.into(),
            model_path: model_path.into(),
            global_backend: BackendPreference::Auto,
            per_model_backend: None,
            preferred_gpu_key: None,
            spoken_languages: Vec::new(),
            tts_active: false,
        }
    }
}

struct LoadedInner {
    model: Model,
    session: Session,
    backend_used: String,
    arch: String,
}

/// Primary `transcribe-cpp` facade implementing [`SttEngine`].
///
/// Keeps a warm `Model` + `Session`, partitions CPU threads via
/// [`ComputeBudgetManager`], recovers automatically on `ErrorKind::Backend`
/// (one same-backend reload, then session CPU fallback logged into
/// [`FailureLedger`]), and supports opening bounded live [`StreamHandle`]s.
pub struct TranscribeEngine {
    config: TranscribeEngineConfig,
    resolver: BackendResolver,
    budget: ComputeBudgetManager,
    inner: Mutex<Option<LoadedInner>>,
}

impl std::fmt::Debug for TranscribeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranscribeEngine")
            .field("model_id", &self.config.model_id)
            .field("model_path", &self.config.model_path)
            .finish_non_exhaustive()
    }
}

impl TranscribeEngine {
    /// Loads a model and opens its warm session according to `config`.
    pub fn load(
        config: TranscribeEngineConfig,
        resolver: BackendResolver,
        budget: ComputeBudgetManager,
    ) -> Result<Self> {
        let loaded = Self::open_inner(&config, &resolver, &budget)?;
        Ok(Self {
            config,
            resolver,
            budget,
            inner: Mutex::new(Some(loaded)),
        })
    }

    /// Convenience constructor with default [`BackendResolver`] and [`ComputeBudgetManager`].
    pub fn load_default(
        model_id: impl Into<String>,
        model_path: impl AsRef<Path>,
        ledger: Arc<FailureLedger>,
    ) -> Result<Self> {
        Self::load(
            TranscribeEngineConfig::new(model_id, model_path.as_ref()),
            BackendResolver::new(ledger),
            ComputeBudgetManager::default(),
        )
    }

    fn open_inner(
        config: &TranscribeEngineConfig,
        resolver: &BackendResolver,
        budget: &ComputeBudgetManager,
    ) -> Result<LoadedInner> {
        let resolved = resolver.resolve(
            &config.model_id,
            config.global_backend,
            config.per_model_backend,
            config.preferred_gpu_key.as_deref(),
        );
        let model = Model::load_with(
            &config.model_path,
            &ModelOptions {
                backend: resolved.backend,
                device: resolved.device,
                ..Default::default()
            },
        )
        .map_err(|err| {
            resolver.ledger().record(
                "engine.model_load",
                format!("model={}: {err}", config.model_id),
            );
            FsError::new(
                "engine.model_load",
                format!(
                    "failed to load model '{}' ({}): {err}",
                    config.model_id,
                    config.model_path.display()
                ),
            )
        })?;
        let n_threads = budget
            .split_threads(1, config.tts_active)
            .stt_threads_per_slot;
        let session = model
            .session_with(&SessionOptions {
                n_threads: i32::try_from(n_threads.clamp(1, 512)).unwrap_or(1),
                ..SessionOptions::default()
            })
            .map_err(|err| {
                FsError::new(
                    "engine.session_init",
                    format!("failed to open session for '{}': {err}", config.model_id),
                )
            })?;
        let backend_used = model.backend();
        let arch = model.arch();
        info!(
            "Loaded STT model '{}' (arch={arch}, backend={backend_used}, threads={n_threads})",
            config.model_id
        );
        Ok(LoadedInner {
            model,
            session,
            backend_used,
            arch,
        })
    }

    /// Returns the runtime backend string currently hosting this model (e.g. `"cuda"`, `"vulkan"`, `"cpu"`).
    #[must_use]
    pub fn backend_used(&self) -> String {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|l| l.backend_used.clone())
            .unwrap_or_default()
    }

    /// Returns the loaded model's architecture string (e.g. `"parakeet"`, `"tinyasr"`, `"whisper"`).
    #[must_use]
    pub fn arch(&self) -> String {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|l| l.arch.clone())
            .unwrap_or_default()
    }

    /// Opens a bounded live [`StreamHandle`] sharing this loaded model's weights.
    pub fn start_stream(
        &self,
        mut stream_config: StreamConfig,
        on_update: impl FnMut(StreamSnapshot) + Send + 'static,
    ) -> Result<StreamHandle> {
        let model = {
            let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard
                .as_ref()
                .ok_or_else(|| {
                    FsError::new("engine.not_loaded", "STT model is not currently loaded")
                })?
                .model
                .clone()
        };
        if stream_config.n_threads.is_none() {
            stream_config.n_threads = Some(
                self.budget
                    .split_threads(1, self.config.tts_active)
                    .stt_threads_per_slot,
            );
        }
        StreamHandle::start(model, stream_config, on_update)
    }

    fn run_once(
        loaded: &mut LoadedInner,
        samples_16khz: &[f32],
        options: &SttOptions,
        spoken_languages: &[String],
    ) -> std::result::Result<(Transcript, Vec<String>), transcribe_cpp::Error> {
        let caps = loaded.model.capabilities().ok();
        let model_langs = caps.as_ref().map(|c| c.languages.as_slice()).unwrap_or(&[]);
        let supports_translate = caps.as_ref().is_some_and(|c| c.supports_translate);
        let plan = plan_run_languages(
            options.translate_to_english,
            options.language.as_deref(),
            model_langs,
            supports_translate,
            spoken_languages,
            loaded.model.supports(Feature::LanguageAllowlist),
        );
        let vocabulary = vocabulary_for_batch(&loaded.model, &options.custom_words);
        let run_opts = RunOptions {
            task: plan.task,
            language: plan.language,
            target_language: plan.target_language,
            allowed_languages: plan.allowed_languages,
            vocabulary: vocabulary.clone(),
            ..RunOptions::default()
        };
        match loaded.session.run(samples_16khz, &run_opts) {
            Ok(transcript) => Ok((transcript, vocabulary)),
            Err(err) => {
                if let Some(partial) = recovered_partial(&err) {
                    warn!(
                        "STT decode stopped early ({:?}); keeping usable partial transcript",
                        err.kind()
                    );
                    Ok((partial.clone(), vocabulary))
                } else {
                    Err(err)
                }
            }
        }
    }
}

impl SttEngine for TranscribeEngine {
    fn model_id(&self) -> &str {
        &self.config.model_id
    }

    fn transcribe(&self, samples_16khz: &[f32], options: &SttOptions) -> Result<SttOutput> {
        if samples_16khz.is_empty() {
            return Ok(SttOutput::default());
        }
        let started = Instant::now();
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(Self::open_inner(
                &self.config,
                &self.resolver,
                &self.budget,
            )?);
        }

        let loaded = guard.as_mut().ok_or_else(|| {
            FsError::new("engine.not_loaded", "STT model is not currently loaded")
        })?;
        let first = Self::run_once(
            loaded,
            samples_16khz,
            options,
            &self.config.spoken_languages,
        );
        let first_backend = loaded.backend_used.clone();

        let (transcript, vocabulary) = match first {
            Ok(ok) => {
                if !first_backend.eq_ignore_ascii_case("cpu") {
                    self.resolver.record_gpu_success(&self.config.model_id);
                }
                ok
            }
            Err(err)
                if err.kind() == ErrorKind::Backend
                    && !first_backend.eq_ignore_ascii_case("cpu") =>
            {
                let msg = err.to_string();
                let fell_back =
                    self.resolver
                        .record_gpu_failure(&self.config.model_id, &first_backend, &msg);
                warn!(
                    "STT model '{}' hit backend error on {first_backend}: {msg}; dropping & reloading{}",
                    self.config.model_id,
                    if fell_back { " on CPU" } else { "" }
                );
                // Drop the old engine BEFORE reloading so VRAM is never doubled.
                *guard = None;
                let reloaded = match Self::open_inner(&self.config, &self.resolver, &self.budget) {
                    Ok(engine) => engine,
                    Err(reload_err) => {
                        self.resolver.mark_cpu_fallback(
                            &self.config.model_id,
                            &first_backend,
                            &reload_err.to_string(),
                        );
                        Self::open_inner(&self.config, &self.resolver, &self.budget)?
                    }
                };
                *guard = Some(reloaded);
                let retry_loaded = guard.as_mut().ok_or_else(|| {
                    FsError::new("engine.not_loaded", "STT model failed to reload")
                })?;
                let retry_backend = retry_loaded.backend_used.clone();
                match Self::run_once(
                    retry_loaded,
                    samples_16khz,
                    options,
                    &self.config.spoken_languages,
                ) {
                    Ok(ok) => ok,
                    Err(retry_err)
                        if retry_err.kind() == ErrorKind::Backend
                            && !retry_backend.eq_ignore_ascii_case("cpu") =>
                    {
                        self.resolver.mark_cpu_fallback(
                            &self.config.model_id,
                            &retry_backend,
                            &retry_err.to_string(),
                        );
                        // Drop the failed GPU engine before CPU fallback load.
                        *guard = None;
                        let cpu_engine =
                            Self::open_inner(&self.config, &self.resolver, &self.budget)?;
                        *guard = Some(cpu_engine);
                        let cpu_loaded = guard.as_mut().ok_or_else(|| {
                            FsError::new("engine.not_loaded", "CPU fallback failed to load")
                        })?;
                        Self::run_once(
                            cpu_loaded,
                            samples_16khz,
                            options,
                            &self.config.spoken_languages,
                        )
                        .map_err(|cpu_err| {
                            self.resolver.ledger().record(
                                "engine.cpu_retry",
                                format!("model={}: {cpu_err}", self.config.model_id),
                            );
                            FsError::new(
                                "engine.stt_run",
                                format!("CPU fallback transcription failed: {cpu_err}"),
                            )
                        })?
                    }
                    Err(retry_err) => {
                        self.resolver.ledger().record(
                            "engine.stt_retry",
                            format!("model={}: {retry_err}", self.config.model_id),
                        );
                        return Err(FsError::new(
                            "engine.stt_run",
                            format!("transcription retry failed: {retry_err}"),
                        ));
                    }
                }
            }
            Err(err) => {
                self.resolver.ledger().record(
                    "engine.stt_run",
                    format!("model={}: {err}", self.config.model_id),
                );
                return Err(FsError::new(
                    "engine.stt_run",
                    format!("transcription failed: {err}"),
                ));
            }
        };

        let text = fs_core::drop_vocabulary_echo(transcript.text.clone(), &vocabulary);
        let tokens = tokens_from_transcript(&transcript);
        Ok(SttOutput {
            text,
            detected_language: transcript.language,
            tokens,
            compute_ms: started.elapsed().as_millis() as u64,
        })
    }
}

/// Keeps partial text produced before hitting generation budget or repetition cut.
fn recovered_partial(err: &transcribe_cpp::Error) -> Option<&Transcript> {
    match err.kind() {
        ErrorKind::OutputTruncated | ErrorKind::OutputRepetition => {
            err.partial().filter(|t| !t.text.trim().is_empty())
        }
        _ => None,
    }
}

/// Converts `transcribe_cpp::Transcript` token rows into `fs_core::TranscriptToken`
/// entries carrying normalized confidence (`0.0..=1.0`) for Visible Doubt UI.
#[must_use]
pub fn tokens_from_transcript(transcript: &Transcript) -> Vec<TranscriptToken> {
    transcript
        .tokens
        .iter()
        .map(|tok| TranscriptToken {
            text: tok.text.clone(),
            confidence: tok.p.is_finite().then_some(tok.p.clamp(0.0, 1.0)),
            start_ms: (tok.t0_ms >= 0).then_some(tok.t0_ms as u64),
            end_ms: (tok.t1_ms >= 0).then_some(tok.t1_ms as u64),
        })
        .collect()
}

/// Splits `samples` into contiguous `(start, end)` ranges of at most `max_len`
/// samples, moving each cut back to the quietest `quiet_window` inside the
/// trailing `search` samples before the hard boundary.
///
/// Shared by batch File Transcription and gapless Live Mode so long recordings
/// bound per-call memory and compute while avoiding mid-word splits.
#[must_use]
pub fn segment_boundaries(
    samples: &[f32],
    max_len: usize,
    search: usize,
    quiet_window: usize,
) -> Vec<(usize, usize)> {
    let len = samples.len();
    let mut ranges = Vec::new();
    if len == 0 {
        return ranges;
    }
    let max_len = max_len.max(1);
    let quiet_window = quiet_window.max(1);
    let mut start = 0usize;
    while start < len {
        let hard_end = (start + max_len).min(len);
        if hard_end == len {
            ranges.push((start, len));
            break;
        }
        let search_from = hard_end.saturating_sub(search).max(start + 1);
        let mut best_end = hard_end;
        if hard_end > search_from + quiet_window {
            let mut best_rms = f32::INFINITY;
            let mut pos = search_from;
            while pos + quiet_window <= hard_end {
                let window = &samples[pos..pos + quiet_window];
                let rms = (window.iter().map(|s| s * s).sum::<f32>() / quiet_window as f32).sqrt();
                // `<=` prefers the latest equally quiet window to keep segments long.
                if rms <= best_rms {
                    best_rms = rms;
                    best_end = pos + quiet_window / 2;
                }
                pos += quiet_window;
            }
        }
        ranges.push((start, best_end));
        start = best_end;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_boundaries_handles_empty_short_and_quiet_cuts() {
        assert!(segment_boundaries(&[], 1_000, 200, 20).is_empty());

        let short = vec![0.3f32; 500];
        assert_eq!(segment_boundaries(&short, 1_000, 200, 20), vec![(0, 500)]);

        // Build a 2,500-sample loud signal with a silent pause at 820..880.
        let mut audio = vec![0.6f32; 2_500];
        for s in &mut audio[820..880] {
            *s = 0.0;
        }
        let ranges = segment_boundaries(&audio, 1_000, 300, 40);
        assert!(ranges.len() >= 3);
        // First cut lands inside the silent pause rather than at hard_end (1000).
        let (s0, e0) = ranges[0];
        assert_eq!(s0, 0);
        assert!(
            (820..=880).contains(&e0),
            "expected cut inside quiet pause 820..=880, got {e0}"
        );
        // Contiguous, full coverage, and every segment respects max_len.
        let mut cursor = 0;
        for (start, end) in ranges {
            assert_eq!(start, cursor);
            assert!(end > start);
            assert!(end - start <= 1_000);
            cursor = end;
        }
        assert_eq!(cursor, audio.len());
    }

    #[test]
    fn tokens_from_transcript_maps_confidence_and_timestamps() {
        let transcript = Transcript {
            text: "hi there".to_owned(),
            tokens: vec![
                transcribe_cpp::Token {
                    id: 1,
                    p: 0.87,
                    t0_ms: 100,
                    t1_ms: 250,
                    seg_index: 0,
                    word_index: 0,
                    text: "hi".to_owned(),
                },
                transcribe_cpp::Token {
                    id: 2,
                    p: f32::NAN,
                    t0_ms: -1,
                    t1_ms: -1,
                    seg_index: 0,
                    word_index: 1,
                    text: " there".to_owned(),
                },
            ],
            ..Transcript::default()
        };
        let mapped = tokens_from_transcript(&transcript);
        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped[0].text, "hi");
        assert_eq!(mapped[0].confidence, Some(0.87));
        assert_eq!(mapped[0].start_ms, Some(100));
        assert_eq!(mapped[0].end_ms, Some(250));

        assert_eq!(mapped[1].text, " there");
        assert_eq!(mapped[1].confidence, None);
        assert_eq!(mapped[1].start_ms, None);
        assert_eq!(mapped[1].end_ms, None);
    }
}
