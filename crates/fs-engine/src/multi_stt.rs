//! Parallel Multi-STT runner: primary model plus 1..=8 extra models with
//! bounded concurrency, per-slot overrides, TinyASR CPU-only handling, shared
//! per-utterance VoxLingua107 language detection, and confidence tokens for
//! Visible Doubt UI highlighting.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

use fs_core::{FsError, Result, TranscriptToken};
use log::warn;
use serde::{Deserialize, Serialize};
use transcribe_cpp::{
    Backend, ErrorKind, Feature, Model, ModelOptions, RunOptions, SessionOptions,
};

use crate::backend::{BackendPreference, BackendResolver, ComputeBudgetManager};
use crate::language_id::{
    DETECTOR_LABELS, IdentifyError, LangIdDetector, LanguageDecision, LanguageDetectionMode,
    LanguagePolicy, LanguageSource, ModelLanguageProfile, plan_run_languages, speech_head,
    window_samples,
};
use crate::streaming::{NativeStreamingLatency, vocabulary_for_batch};
use crate::{recovered_partial, tokens_from_transcript};

/// Maximum number of extra Multi-STT slots alongside the primary model.
pub const MAX_EXTRA_MODELS: usize = 8;

/// Default maximum concurrent model decodes running in parallel.
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

/// Configuration for one slot (primary = 0, extras = 1..=8).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiSttSlotConfig {
    /// Positional slot index (`0` = primary, `1..=8` = extra).
    pub slot_index: usize,
    pub model_id: String,
    pub model_path: PathBuf,
    /// Optional per-slot language code or `"auto"`.
    pub language_override: Option<String>,
    /// Optional per-slot translate-to-English override.
    pub translate_to_english: Option<bool>,
    /// Optional per-slot native streaming latency override.
    pub latency_override: Option<NativeStreamingLatency>,
    /// Optional per-slot backend override (TinyASR always resolves to CPU).
    pub backend_override: Option<BackendPreference>,
    /// Supported language codes from catalog or GGUF probe.
    pub supported_languages: Vec<String>,
    /// Whether this model performs native audio language detection.
    pub supports_language_detection: bool,
    /// Whether this model supports translation to English.
    pub supports_translation: bool,
}

/// Shared utterance-level options for one Multi-STT run.
#[derive(Clone, Debug)]
pub struct MultiSttRequest {
    /// Mono 16 kHz PCM shared across every slot with zero per-slot copies.
    pub samples_16khz: Arc<[f32]>,
    pub default_language: String,
    pub spoken_languages: Vec<String>,
    pub language_detection_mode: LanguageDetectionMode,
    pub language_detection_window_secs: u32,
    pub detector_model_path: Option<PathBuf>,
    pub default_translate_to_english: bool,
    pub custom_words: Vec<String>,
    pub global_backend: BackendPreference,
    pub preferred_gpu_key: Option<String>,
    /// Whether TTS is concurrently active (used to partition CPU threads).
    pub tts_active: bool,
}

/// Structured output for one Multi-STT slot, carrying per-token confidences
/// for Visible Doubt UI rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiSttCandidate {
    pub slot_index: usize,
    pub model_id: String,
    pub backend_used: String,
    pub text: String,
    pub detected_language: Option<String>,
    pub language_source: LanguageSource,
    pub tokens: Vec<TranscriptToken>,
    pub compute_ms: u64,
    /// Present when this slot failed to load or decode; positional slot order
    /// is always preserved so downstream `${output2}` templates never shift.
    pub error: Option<String>,
}

/// Aggregated Multi-STT run output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiSttResult {
    pub primary: MultiSttCandidate,
    pub extras: Vec<MultiSttCandidate>,
    pub total_wall_ms: u64,
}

/// Lightweight counting semaphore enforcing bounded Multi-STT concurrency.
#[derive(Debug)]
struct ConcurrencyGate {
    state: Mutex<usize>,
    cvar: Condvar,
}

impl ConcurrencyGate {
    fn new(permits: usize) -> Self {
        Self {
            state: Mutex::new(permits.max(1)),
            cvar: Condvar::new(),
        }
    }

    fn acquire(&self) -> ConcurrencyPermit<'_> {
        let mut avail = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while *avail == 0 {
            avail = self
                .cvar
                .wait(avail)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *avail -= 1;
        ConcurrencyPermit { gate: self }
    }
}

struct ConcurrencyPermit<'a> {
    gate: &'a ConcurrencyGate,
}

impl Drop for ConcurrencyPermit<'_> {
    fn drop(&mut self) {
        let mut avail = self
            .gate
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *avail += 1;
        self.gate.cvar.notify_one();
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    model_id: String,
    resolved_backend: String,
    gpu_key: Option<String>,
}

struct CachedModel {
    path: PathBuf,
    model: Model,
    backend_used: String,
}

/// Parallel Multi-STT coordinator owning a bounded model cache, per-id load
/// locks, backend resolver, thread-budget manager, and shared utterance
/// language detector.
pub struct MultiSttRunner {
    resolver: BackendResolver,
    budget: ComputeBudgetManager,
    lang_detector: Arc<LangIdDetector>,
    cache: Mutex<HashMap<CacheKey, Arc<CachedModel>>>,
    load_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    max_concurrency: usize,
}

impl std::fmt::Debug for MultiSttRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiSttRunner")
            .field("max_concurrency", &self.max_concurrency)
            .finish_non_exhaustive()
    }
}

impl MultiSttRunner {
    /// Creates a Multi-STT runner with bounded concurrency (`1..=9`).
    #[must_use]
    pub fn new(
        resolver: BackendResolver,
        budget: ComputeBudgetManager,
        lang_detector: Arc<LangIdDetector>,
        max_concurrency: usize,
    ) -> Self {
        Self {
            resolver,
            budget,
            lang_detector,
            cache: Mutex::new(HashMap::new()),
            load_locks: Mutex::new(HashMap::new()),
            max_concurrency: max_concurrency.clamp(1, MAX_EXTRA_MODELS + 1),
        }
    }

    /// Evicts all cached entries for `model_id`.
    pub fn unload_model(&self, model_id: &str) {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|k, _| k.model_id != model_id);
    }

    /// Evicts all cached models and requests non-blocking detector unload.
    pub fn unload_all(&self) {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.load_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.lang_detector.unload();
    }

    fn load_lock_for(&self, model_id: &str) -> Arc<Mutex<()>> {
        let mut locks = self
            .load_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(
            locks
                .entry(model_id.to_owned())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    /// Runs `primary` and up to [`MAX_EXTRA_MODELS`] `extras` in parallel with
    /// bounded concurrency, preserving positional order and sharing one
    /// VoxLingua107 language-detection pass across slots when needed.
    pub fn run(
        &self,
        primary: &MultiSttSlotConfig,
        extras: &[MultiSttSlotConfig],
        request: &MultiSttRequest,
    ) -> Result<MultiSttResult> {
        if extras.len() > MAX_EXTRA_MODELS {
            return Err(FsError::new(
                "engine.multi_stt_limit",
                format!(
                    "Multi-STT supports at most {MAX_EXTRA_MODELS} extra models, got {}",
                    extras.len()
                ),
            ));
        }

        let started = Instant::now();
        let active_slots = 1 + extras.len();
        let active_ids: HashSet<&str> = std::iter::once(primary.model_id.as_str())
            .chain(extras.iter().map(|s| s.model_id.as_str()))
            .collect();
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|k, _| active_ids.contains(k.model_id.as_str()));

        let threads_per_slot = self
            .budget
            .split_threads(active_slots, request.tts_active)
            .stt_threads_per_slot;

        // Pre-compute voiced speech head once if any slot's language policy needs it.
        let any_needs_detector = std::iter::once(primary)
            .chain(extras.iter())
            .any(|slot| self.slot_policy(slot, request).detects());
        let shared_speech: Option<Vec<f32>> = if any_needs_detector
            && request
                .detector_model_path
                .as_deref()
                .is_some_and(std::path::Path::is_file)
        {
            let max_samples = window_samples(request.language_detection_window_secs);
            Some(speech_head(&request.samples_16khz, max_samples))
        } else {
            None
        };

        let gate = ConcurrencyGate::new(self.max_concurrency);
        let mut all_slots: Vec<&MultiSttSlotConfig> = Vec::with_capacity(active_slots);
        all_slots.push(primary);
        all_slots.extend(extras.iter());

        let candidates: Vec<MultiSttCandidate> = std::thread::scope(|scope| {
            let handles: Vec<_> = all_slots
                .into_iter()
                .map(|slot| {
                    let gate = &gate;
                    let shared_speech = shared_speech.as_deref();
                    scope.spawn(move || {
                        let _permit = gate.acquire();
                        self.run_slot(slot, request, shared_speech, threads_per_slot)
                    })
                })
                .collect();

            handles
                .into_iter()
                .enumerate()
                .map(|(idx, handle)| match handle.join() {
                    Ok(candidate) => candidate,
                    Err(_) => {
                        let model_id = if idx == 0 {
                            primary.model_id.clone()
                        } else {
                            extras[idx - 1].model_id.clone()
                        };
                        self.resolver.ledger().record(
                            "multi_stt.panic",
                            format!("slot={idx} model={model_id} panicked"),
                        );
                        MultiSttCandidate {
                            slot_index: idx,
                            model_id,
                            backend_used: String::new(),
                            text: String::new(),
                            detected_language: None,
                            language_source: LanguageSource::Fallback,
                            tokens: Vec::new(),
                            compute_ms: 0,
                            error: Some("slot worker panicked".to_owned()),
                        }
                    }
                })
                .collect()
        });

        let mut iter = candidates.into_iter();
        let primary_candidate = iter
            .next()
            .ok_or_else(|| FsError::new("engine.multi_stt_empty", "missing primary slot result"))?;
        let extra_candidates: Vec<MultiSttCandidate> = iter.collect();

        Ok(MultiSttResult {
            primary: primary_candidate,
            extras: extra_candidates,
            total_wall_ms: started.elapsed().as_millis() as u64,
        })
    }

    fn slot_policy(&self, slot: &MultiSttSlotConfig, request: &MultiSttRequest) -> LanguagePolicy {
        let intent = slot
            .language_override
            .as_deref()
            .unwrap_or(&request.default_language);
        let profile = ModelLanguageProfile {
            languages: &slot.supported_languages,
            detects: slot.supports_language_detection,
            streaming: false,
        };
        LanguagePolicy::resolve(
            intent,
            &request.spoken_languages,
            &profile,
            request.language_detection_mode,
            DETECTOR_LABELS,
        )
    }

    fn load_or_get(
        &self,
        slot: &MultiSttSlotConfig,
        request: &MultiSttRequest,
    ) -> Result<Arc<CachedModel>> {
        let resolved = self.resolver.resolve(
            &slot.model_id,
            request.global_backend,
            slot.backend_override,
            request.preferred_gpu_key.as_deref(),
        );
        let key = CacheKey {
            model_id: slot.model_id.clone(),
            resolved_backend: backend_key(resolved.backend),
            gpu_key: resolved.device.as_ref().map(|d| d.name.clone()),
        };

        // Fast path: already cached for this exact (model_id, backend, device).
        // CPU-fallback entries stay cached once `backend_used` is `"cpu"`.
        if let Some(existing) = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
            && existing.path == slot.model_path
            && (!self.resolver.is_cpu_fallback(&slot.model_id)
                || existing.backend_used.eq_ignore_ascii_case("cpu"))
        {
            return Ok(existing);
        }

        // Per-model load lock prevents concurrent slots from double-loading.
        let load_lock = self.load_lock_for(&slot.model_id);
        let _guard = load_lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
            && existing.path == slot.model_path
            && (!self.resolver.is_cpu_fallback(&slot.model_id)
                || existing.backend_used.eq_ignore_ascii_case("cpu"))
        {
            return Ok(existing);
        }

        let model = Model::load_with(
            &slot.model_path,
            &ModelOptions {
                backend: resolved.backend,
                device: resolved.device,
                ..Default::default()
            },
        )
        .map_err(|err| {
            self.resolver.ledger().record(
                "multi_stt.load",
                format!("slot={} model={}: {err}", slot.slot_index, slot.model_id),
            );
            FsError::new(
                "engine.model_load",
                format!("failed to load model '{}': {err}", slot.model_id),
            )
        })?;
        let backend_used = model.backend();
        let entry = Arc::new(CachedModel {
            path: slot.model_path.clone(),
            model,
            backend_used,
        });
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Arc::clone(&entry));
        Ok(entry)
    }

    fn run_slot(
        &self,
        slot: &MultiSttSlotConfig,
        request: &MultiSttRequest,
        shared_speech: Option<&[f32]>,
        threads_per_slot: usize,
    ) -> MultiSttCandidate {
        let started = Instant::now();
        let policy = self.slot_policy(slot, request);
        let decision: LanguageDecision = policy.decide(shared_speech, |speech, allowed| {
            let Some(detector_path) = request.detector_model_path.as_deref() else {
                return Err(IdentifyError::Missing);
            };
            if !detector_path.is_file() {
                return Err(IdentifyError::Missing);
            }
            self.lang_detector
                .identify(detector_path, speech, allowed)
                .map_err(IdentifyError::Failed)
        });

        let cached = match self.load_or_get(slot, request) {
            Ok(m) => m,
            Err(err) => {
                return MultiSttCandidate {
                    slot_index: slot.slot_index,
                    model_id: slot.model_id.clone(),
                    backend_used: String::new(),
                    text: String::new(),
                    detected_language: decision.language,
                    language_source: decision.source,
                    tokens: Vec::new(),
                    compute_ms: started.elapsed().as_millis() as u64,
                    error: Some(err.to_string()),
                };
            }
        };

        let run_once = |entry: &CachedModel| -> std::result::Result<
            transcribe_cpp::Transcript,
            transcribe_cpp::Error,
        > {
            let mut session = entry.model.session_with(&SessionOptions {
                n_threads: i32::try_from(threads_per_slot.clamp(1, 512)).unwrap_or(1),
                ..SessionOptions::default()
            })?;
            let translate = slot
                .translate_to_english
                .unwrap_or(request.default_translate_to_english);
            let caps = entry.model.capabilities().ok();
            let model_langs = caps
                .as_ref()
                .map(|c| c.languages.as_slice())
                .unwrap_or(slot.supported_languages.as_slice());
            let supports_translate = caps
                .as_ref()
                .map(|c| c.supports_translate)
                .unwrap_or(slot.supports_translation);
            let plan = plan_run_languages(
                translate,
                decision.language.as_deref(),
                model_langs,
                supports_translate,
                &request.spoken_languages,
                entry.model.supports(Feature::LanguageAllowlist),
            );
            let vocabulary = vocabulary_for_batch(&entry.model, &request.custom_words);
            let opts = RunOptions {
                task: plan.task,
                language: plan.language,
                target_language: plan.target_language,
                allowed_languages: plan.allowed_languages,
                vocabulary,
                ..RunOptions::default()
            };
            match session.run(&request.samples_16khz, &opts) {
                Ok(t) => Ok(t),
                Err(err) => {
                    if let Some(partial) = recovered_partial(&err) {
                        warn!(
                            "Multi-STT slot {} ('{}') stopped early ({:?}); keeping usable partial",
                            slot.slot_index,
                            slot.model_id,
                            err.kind()
                        );
                        Ok(partial.clone())
                    } else {
                        Err(err)
                    }
                }
            }
        };

        let (outcome, backend_used, active_model) = match run_once(&cached) {
            Ok(t) => {
                if !cached.backend_used.eq_ignore_ascii_case("cpu") {
                    self.resolver.record_gpu_success(&slot.model_id);
                }
                (Ok(t), cached.backend_used.clone(), Arc::clone(&cached))
            }
            Err(err)
                if err.kind() == ErrorKind::Backend
                    && !cached.backend_used.eq_ignore_ascii_case("cpu") =>
            {
                let failed_backend = cached.backend_used.clone();
                self.resolver
                    .record_gpu_failure(&slot.model_id, &failed_backend, &err.to_string());
                warn!(
                    "Multi-STT slot {} ('{}') hit backend error on {failed_backend}: {err}; reloading once before CPU fallback",
                    slot.slot_index, slot.model_id
                );
                self.unload_model(&slot.model_id);
                drop(cached);
                match self.load_or_get(slot, request) {
                    Ok(reloaded) => match run_once(&reloaded) {
                        Ok(t) => {
                            let used = reloaded.backend_used.clone();
                            (Ok(t), used, reloaded)
                        }
                        Err(retry_err)
                            if retry_err.kind() == ErrorKind::Backend
                                && !reloaded.backend_used.eq_ignore_ascii_case("cpu") =>
                        {
                            self.resolver.mark_cpu_fallback(
                                &slot.model_id,
                                &reloaded.backend_used,
                                &retry_err.to_string(),
                            );
                            self.unload_model(&slot.model_id);
                            drop(reloaded);
                            match self.load_or_get(slot, request) {
                                Ok(cpu_entry) => {
                                    let res = run_once(&cpu_entry);
                                    if let Err(ref cpu_err) = res {
                                        self.resolver.ledger().record(
                                            "multi_stt.cpu_retry",
                                            format!(
                                                "slot={} model={}: {cpu_err}",
                                                slot.slot_index, slot.model_id
                                            ),
                                        );
                                    }
                                    let used = cpu_entry.backend_used.clone();
                                    (res, used, cpu_entry)
                                }
                                Err(load_err) => {
                                    return MultiSttCandidate {
                                        slot_index: slot.slot_index,
                                        model_id: slot.model_id.clone(),
                                        backend_used: failed_backend,
                                        text: String::new(),
                                        detected_language: decision.language,
                                        language_source: decision.source,
                                        tokens: Vec::new(),
                                        compute_ms: started.elapsed().as_millis() as u64,
                                        error: Some(load_err.to_string()),
                                    };
                                }
                            }
                        }
                        Err(retry_err) => {
                            self.resolver.ledger().record(
                                "multi_stt.retry",
                                format!(
                                    "slot={} model={}: {retry_err}",
                                    slot.slot_index, slot.model_id
                                ),
                            );
                            let used = reloaded.backend_used.clone();
                            (Err(retry_err), used, reloaded)
                        }
                    },
                    Err(load_err) => {
                        return MultiSttCandidate {
                            slot_index: slot.slot_index,
                            model_id: slot.model_id.clone(),
                            backend_used: failed_backend,
                            text: String::new(),
                            detected_language: decision.language,
                            language_source: decision.source,
                            tokens: Vec::new(),
                            compute_ms: started.elapsed().as_millis() as u64,
                            error: Some(load_err.to_string()),
                        };
                    }
                }
            }
            Err(err) => {
                let used = cached.backend_used.clone();
                (Err(err), used, cached)
            }
        };

        match outcome {
            Ok(transcript) => {
                let vocabulary = vocabulary_for_batch(&active_model.model, &request.custom_words);
                let text = fs_core::drop_vocabulary_echo(transcript.text.clone(), &vocabulary);
                let detected_language = decision.language.or_else(|| transcript.language.clone());
                let tokens = tokens_from_transcript(&transcript);
                MultiSttCandidate {
                    slot_index: slot.slot_index,
                    model_id: slot.model_id.clone(),
                    backend_used,
                    text,
                    detected_language,
                    language_source: decision.source,
                    tokens,
                    compute_ms: started.elapsed().as_millis() as u64,
                    error: None,
                }
            }
            Err(err) => MultiSttCandidate {
                slot_index: slot.slot_index,
                model_id: slot.model_id.clone(),
                backend_used,
                text: String::new(),
                detected_language: decision.language,
                language_source: decision.source,
                tokens: Vec::new(),
                compute_ms: started.elapsed().as_millis() as u64,
                error: Some(err.to_string()),
            },
        }
    }
}

fn backend_key(backend: Backend) -> String {
    match backend {
        Backend::Auto => "auto",
        Backend::Cpu => "cpu",
        Backend::CpuAccel => "cpu_accel",
        Backend::Metal => "metal",
        Backend::Vulkan => "vulkan",
        Backend::Cuda => "cuda",
        Backend::Rocm => "rocm",
    }
    .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrency_gate_bounds_in_flight_permits() {
        let gate = Arc::new(ConcurrencyGate::new(2));
        let p1 = gate.acquire();
        let p2 = gate.acquire();
        assert_eq!(*gate.state.lock().unwrap(), 0);
        drop(p1);
        assert_eq!(*gate.state.lock().unwrap(), 1);
        drop(p2);
        assert_eq!(*gate.state.lock().unwrap(), 2);
    }

    #[test]
    fn runner_rejects_more_than_eight_extra_models() {
        let runner = MultiSttRunner::new(
            BackendResolver::default(),
            ComputeBudgetManager::new(8),
            Arc::new(LangIdDetector::new()),
            DEFAULT_MAX_CONCURRENCY,
        );
        let mk_slot = |idx: usize| MultiSttSlotConfig {
            slot_index: idx,
            model_id: format!("model-{idx}"),
            model_path: PathBuf::from("missing.gguf"),
            language_override: None,
            translate_to_english: None,
            latency_override: None,
            backend_override: None,
            supported_languages: vec!["en".to_owned()],
            supports_language_detection: false,
            supports_translation: false,
        };
        let primary = mk_slot(0);
        let extras: Vec<_> = (1..=9).map(mk_slot).collect();
        let req = MultiSttRequest {
            samples_16khz: Arc::from(vec![0.0f32; 160]),
            default_language: "en".to_owned(),
            spoken_languages: vec!["en".to_owned()],
            language_detection_mode: LanguageDetectionMode::WhenNeeded,
            language_detection_window_secs: 5,
            detector_model_path: None,
            default_translate_to_english: false,
            custom_words: Vec::new(),
            global_backend: BackendPreference::Cpu,
            preferred_gpu_key: None,
            tts_active: false,
        };
        let err = runner.run(&primary, &extras, &req).unwrap_err();
        assert_eq!(err.code(), "engine.multi_stt_limit");
    }
}
