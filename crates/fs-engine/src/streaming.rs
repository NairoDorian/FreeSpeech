//! Live streaming transcription, native latency extensions, UTF-8 prefix
//! reconciliation, live custom vocabulary support (Parakeet/Nemotron/TinyASR),
//! and bounded `StreamHandle` audio feeding (`Arc<[f32]>`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use fs_core::{FailureLedger, FsError, Result, TranscriptToken};
use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use transcribe_cpp::{
    CancelToken, CommitPolicy, ErrorKind, ExtSlot, Feature, Model, ParakeetBufferedStreamOptions,
    ParakeetStreamOptions, R2T2StreamOptions, RunOptions, SessionOptions, StreamExtension,
    StreamOptions, StreamText, sys,
};

use crate::language_id::plan_run_languages;
use crate::tokens_from_transcript;

/// Default bounded capacity sized for ~30 seconds of 16 ms Earshot frames
/// (`30_000 / 16 = 1_875` frames). Prevents unbounded memory growth while
/// tolerating temporary inference stalls.
pub const DEFAULT_STREAM_QUEUE_CAPACITY: usize = 1_875;

/// Maximum time [`StreamHandle::finalize`] waits for the worker to drain.
pub const DEFAULT_FINALIZE_TIMEOUT: Duration = Duration::from_secs(30);

/// Inclusive bounds of Confucius4-R2T2 native streaming chunk size (ms).
pub const R2T2_CHUNK_MS_MIN: u32 = 80;
pub const R2T2_CHUNK_MS_MAX: u32 = 2_000;
/// Native default chunk size for Confucius4-R2T2 (ms).
pub const R2T2_CHUNK_MS_DEFAULT: u32 = 320;

/// Encoder frame duration for FastConformer streaming variants (10 ms hop x 8x).
const FASTCONFORMER_FRAME_MS: u32 = 80;

/// Validates whether `ms` lies within Confucius4-R2T2's accepted range.
#[must_use]
pub const fn r2t2_chunk_ms_is_valid(ms: u32) -> bool {
    ms >= R2T2_CHUNK_MS_MIN && ms <= R2T2_CHUNK_MS_MAX
}

/// Which native streaming latency extension family a model supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeStreamingLatencyKind {
    ParakeetBuffered,
    #[serde(rename = "nemotron_3_5_cache_aware")]
    Nemotron35CacheAware,
    NemotronSpeechCacheAware,
    #[serde(rename = "r2t2_chunk_ms")]
    R2T2ChunkMs,
}

/// User-facing discrete latency tier for FastConformer / Parakeet streaming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeStreamingLatencyPreset {
    Fastest,
    Fast,
    Balanced,
    #[default]
    Accurate,
}

/// Unified native streaming latency configuration for one model slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeStreamingLatency {
    pub kind: Option<NativeStreamingLatencyKind>,
    pub preset: NativeStreamingLatencyPreset,
    pub r2t2_chunk_ms: u32,
}

impl Default for NativeStreamingLatency {
    fn default() -> Self {
        Self {
            kind: None,
            preset: NativeStreamingLatencyPreset::Accurate,
            r2t2_chunk_ms: R2T2_CHUNK_MS_DEFAULT,
        }
    }
}

impl NativeStreamingLatency {
    /// Creates a latency configuration inferring `kind` from `model_id`.
    #[must_use]
    pub fn for_model_id(
        model_id: &str,
        preset: NativeStreamingLatencyPreset,
        r2t2_chunk_ms: u32,
    ) -> Self {
        Self {
            kind: native_streaming_latency_kind(model_id),
            preset,
            r2t2_chunk_ms,
        }
    }

    /// Millisecond interpretation of this latency setting, when a kind applies.
    #[must_use]
    pub fn latency_point(&self) -> Option<LatencyPoint> {
        self.kind
            .map(|kind| latency_point(kind, self.preset, self.r2t2_chunk_ms))
    }

    /// Resolves the `transcribe_cpp::StreamExtension` accepted by `model`.
    #[must_use]
    pub fn resolve_extension(&self, model: &Model, model_id: &str) -> Option<StreamExtension> {
        stream_extension_for(model, model_id, self.kind, self.preset, self.r2t2_chunk_ms)
    }
}

/// Millisecond breakdown of one trained latency operating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyPoint {
    pub latency_ms: u32,
    pub lookahead_ms: u32,
}

/// Infers the native streaming latency family from a catalog or filename hint.
#[must_use]
pub fn native_streaming_latency_kind(hint: &str) -> Option<NativeStreamingLatencyKind> {
    let hint = hint.to_ascii_lowercase();
    if hint.contains("confucius4-r2t2") || hint.contains("r2t2-") {
        Some(NativeStreamingLatencyKind::R2T2ChunkMs)
    } else if hint.contains("parakeet-unified") || hint.contains("nemotron-labs-unified-asr") {
        Some(NativeStreamingLatencyKind::ParakeetBuffered)
    } else if hint.contains("nemotron-3.5-asr-streaming") {
        Some(NativeStreamingLatencyKind::Nemotron35CacheAware)
    } else if hint.contains("nemotron-speech-streaming") {
        Some(NativeStreamingLatencyKind::NemotronSpeechCacheAware)
    } else {
        None
    }
}

const fn nemotron_right_frames(
    kind: NativeStreamingLatencyKind,
    preset: NativeStreamingLatencyPreset,
) -> u32 {
    match preset {
        NativeStreamingLatencyPreset::Fastest => 0,
        NativeStreamingLatencyPreset::Fast => match kind {
            NativeStreamingLatencyKind::NemotronSpeechCacheAware => 1,
            _ => 3,
        },
        NativeStreamingLatencyPreset::Balanced => 6,
        NativeStreamingLatencyPreset::Accurate => 13,
    }
}

const fn parakeet_buffered_chunk_right_ms(preset: NativeStreamingLatencyPreset) -> (u32, u32) {
    match preset {
        NativeStreamingLatencyPreset::Fastest => (160, 160),
        NativeStreamingLatencyPreset::Fast => (160, 320),
        NativeStreamingLatencyPreset::Balanced => (560, 560),
        NativeStreamingLatencyPreset::Accurate => (1_040, 1_040),
    }
}

/// Computes the millisecond latency and lookahead of a family/preset/chunk pair.
#[must_use]
pub fn latency_point(
    kind: NativeStreamingLatencyKind,
    preset: NativeStreamingLatencyPreset,
    chunk_ms: u32,
) -> LatencyPoint {
    match kind {
        NativeStreamingLatencyKind::R2T2ChunkMs => LatencyPoint {
            latency_ms: if r2t2_chunk_ms_is_valid(chunk_ms) {
                chunk_ms
            } else {
                R2T2_CHUNK_MS_DEFAULT
            },
            lookahead_ms: 0,
        },
        NativeStreamingLatencyKind::ParakeetBuffered => {
            let (chunk, right) = parakeet_buffered_chunk_right_ms(preset);
            LatencyPoint {
                latency_ms: chunk + right,
                lookahead_ms: right,
            }
        }
        NativeStreamingLatencyKind::Nemotron35CacheAware
        | NativeStreamingLatencyKind::NemotronSpeechCacheAware => {
            let right = nemotron_right_frames(kind, preset);
            LatencyPoint {
                latency_ms: (right + 1) * FASTCONFORMER_FRAME_MS,
                lookahead_ms: right * FASTCONFORMER_FRAME_MS,
            }
        }
    }
}

fn extension_for_preset(
    kind: NativeStreamingLatencyKind,
    preset: NativeStreamingLatencyPreset,
) -> Option<(u32, StreamExtension)> {
    if preset == NativeStreamingLatencyPreset::Accurate {
        return None;
    }
    match kind {
        NativeStreamingLatencyKind::R2T2ChunkMs => None,
        NativeStreamingLatencyKind::ParakeetBuffered => {
            let (chunk_ms, right_ms) = parakeet_buffered_chunk_right_ms(preset);
            Some((
                sys::TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM,
                StreamExtension::ParakeetBuffered(ParakeetBufferedStreamOptions {
                    left_ms: Some(5_600),
                    chunk_ms: Some(chunk_ms as i32),
                    right_ms: Some(right_ms as i32),
                }),
            ))
        }
        NativeStreamingLatencyKind::Nemotron35CacheAware
        | NativeStreamingLatencyKind::NemotronSpeechCacheAware => Some((
            sys::TRANSCRIBE_EXT_KIND_PARAKEET_STREAM,
            StreamExtension::ParakeetStream(ParakeetStreamOptions {
                att_context_right: Some(nemotron_right_frames(kind, preset) as i32),
            }),
        )),
    }
}

/// Resolves the native [`StreamExtension`] for any streaming model family,
/// validating against `model.accepts_ext(...)`.
#[must_use]
pub fn stream_extension_for(
    model: &Model,
    model_id: &str,
    kind: Option<NativeStreamingLatencyKind>,
    preset: NativeStreamingLatencyPreset,
    chunk_ms: u32,
) -> Option<StreamExtension> {
    let kind = kind?;
    match kind {
        NativeStreamingLatencyKind::R2T2ChunkMs => {
            if !model.accepts_ext(ExtSlot::Stream, sys::TRANSCRIBE_EXT_KIND_R2T2_STREAM) {
                warn!(
                    "R2T2 chunk size {chunk_ms} ms ignored for '{model_id}': runtime rejected ext {:#x}",
                    sys::TRANSCRIBE_EXT_KIND_R2T2_STREAM
                );
                return None;
            }
            if !r2t2_chunk_ms_is_valid(chunk_ms) {
                error!(
                    "R2T2 chunk size {chunk_ms} ms for '{model_id}' is outside {R2T2_CHUNK_MS_MIN}..={R2T2_CHUNK_MS_MAX}; using native default {R2T2_CHUNK_MS_DEFAULT} ms"
                );
                return None;
            }
            info!("R2T2 streaming chunk size: resolved={chunk_ms} ms for '{model_id}'");
            Some(StreamExtension::R2T2(R2T2StreamOptions {
                chunk_size_ms: Some(chunk_ms),
            }))
        }
        preset_kind => {
            let (ext_kind, ext) = extension_for_preset(preset_kind, preset)?;
            if model.accepts_ext(ExtSlot::Stream, ext_kind) {
                Some(ext)
            } else {
                warn!(
                    "Native streaming latency preset {preset:?} ignored for '{model_id}': runtime rejected ext {ext_kind:#x}"
                );
                None
            }
        }
    }
}

/// Families whose live streams decode with `RunOptions::vocabulary`:
/// Parakeet/Nemotron (same `parakeet` arch since engine `0ca4c37`) and TinyASR
/// (since 0.11.0 / engine `3cac337f`).
///
/// R2T2's streaming ticks still decode without `RunOptions::vocabulary`, so
/// sending custom words there would disable fuzzy post-correction for words
/// the stream never saw.
#[must_use]
pub fn stream_decodes_with_vocabulary(arch: &str) -> bool {
    matches!(arch, "parakeet" | "tinyasr")
}

/// Filters `custom_words` for a live stream, returning non-empty trimmed words
/// only when `model` advertises [`Feature::Vocabulary`] and its architecture
/// decodes live streams with vocabulary ([`stream_decodes_with_vocabulary`]).
#[must_use]
pub fn vocabulary_for_stream(model: &Model, custom_words: &[String]) -> Vec<String> {
    if !(model.supports(Feature::Vocabulary) && stream_decodes_with_vocabulary(&model.arch())) {
        return Vec::new();
    }
    clean_custom_words(custom_words)
}

/// Filters `custom_words` for an offline batch run when `model` advertises
/// [`Feature::Vocabulary`].
#[must_use]
pub fn vocabulary_for_batch(model: &Model, custom_words: &[String]) -> Vec<String> {
    if !model.supports(Feature::Vocabulary) {
        return Vec::new();
    }
    clean_custom_words(custom_words)
}

fn clean_custom_words(custom_words: &[String]) -> Vec<String> {
    custom_words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Reconciles `(committed, tentative)` against the engine's authoritative
/// `full` hypothesis.
///
/// On the normal path `full` starts with `committed` and the pair passes
/// through untouched. If a re-attending model revises an earlier byte so
/// append-only `committed` diverges from `full`, splits `full` at the longest
/// common UTF-8 char-aligned prefix with `committed` so the overlay and direct
/// writer always show the full hypothesis without a seam glitch or dropped tail.
#[must_use]
pub fn reconcile_stream_display<'a>(
    committed: &'a str,
    tentative: &'a str,
    full: &'a str,
) -> (&'a str, &'a str) {
    if full.starts_with(committed) {
        return (committed, tentative);
    }
    let common_bytes: usize = committed
        .chars()
        .zip(full.chars())
        .take_while(|(a, b)| a == b)
        .map(|(c, _)| c.len_utf8())
        .sum();
    (&full[..common_bytes], &full[common_bytes..])
}

/// Authoritative finalized text of a completed stream.
///
/// Always reads `StreamText::full`, never `StreamText::display()`, because
/// `committed` can freeze on an earlier revision while `finalize()` clears
/// `tentative`.
#[must_use]
pub fn final_stream_text(text: &StreamText) -> &str {
    &text.full
}

/// Parameters for opening a [`StreamHandle`] on a loaded [`Model`].
#[derive(Clone, Debug)]
pub struct StreamConfig {
    pub model_id: String,
    pub language: Option<String>,
    pub allowed_languages: Vec<String>,
    pub translate_to_english: bool,
    pub custom_words: Vec<String>,
    pub latency: NativeStreamingLatency,
    pub n_threads: Option<usize>,
    pub queue_capacity: usize,
    pub finalize_timeout: Duration,
    pub ledger: Arc<FailureLedger>,
}

impl StreamConfig {
    /// Creates a stream configuration with bounded ~30 s queue defaults.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        Self::with_ledger(model_id, Arc::new(FailureLedger::new()))
    }

    /// Creates a stream configuration wired to a shared [`FailureLedger`].
    #[must_use]
    pub fn with_ledger(model_id: impl Into<String>, ledger: Arc<FailureLedger>) -> Self {
        Self {
            model_id: model_id.into(),
            language: None,
            allowed_languages: Vec::new(),
            translate_to_english: false,
            custom_words: Vec::new(),
            latency: NativeStreamingLatency::default(),
            n_threads: None,
            queue_capacity: DEFAULT_STREAM_QUEUE_CAPACITY,
            finalize_timeout: DEFAULT_FINALIZE_TIMEOUT,
            ledger,
        }
    }
}

/// Incremental text snapshot emitted by [`StreamHandle`]'s worker thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamSnapshot {
    pub committed: String,
    pub tentative: String,
    pub full: String,
    pub revision: i32,
    pub is_final: bool,
}

/// Finalized result returned by [`StreamHandle::finalize`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamFinalized {
    pub text: String,
    pub detected_language: Option<String>,
    pub tokens: Vec<TranscriptToken>,
    /// True when the stream itself used `RunOptions::vocabulary` natively.
    pub used_native_vocabulary: bool,
    /// True when the stream terminated due to `ErrorKind::Backend` (caller
    /// should recover via batch transcription / CPU fallback).
    pub backend_failed: bool,
}

enum StreamCmd {
    Feed(Arc<[f32]>),
    Finalize(SyncSender<Result<StreamFinalized>>),
    Cancel,
}

/// Bounded, non-blocking handle to an active native streaming session.
///
/// Audio chunks are shared as `Arc<[f32]>` across a bounded `sync_channel`
/// (never an unbounded `mpsc::channel`), and native `StreamOptions` always
/// sets `enable_vad: false` so capture remains the single VAD owner.
pub struct StreamHandle {
    tx: Option<SyncSender<StreamCmd>>,
    cancel_token: CancelToken,
    model_id: String,
    ledger: Arc<FailureLedger>,
    finalize_timeout: Duration,
    healthy: Arc<AtomicBool>,
    backend_failed: Arc<AtomicBool>,
    overflowed: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for StreamHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamHandle")
            .field("healthy", &self.is_healthy())
            .field("backend_failed", &self.backend_failed())
            .finish_non_exhaustive()
    }
}

impl StreamHandle {
    /// Spawns a dedicated streaming worker thread owning one `Session` and one
    /// active `transcribe_cpp::Stream`.
    pub fn start(
        model: Model,
        config: StreamConfig,
        mut on_update: impl FnMut(StreamSnapshot) + Send + 'static,
    ) -> Result<Self> {
        let queue_capacity = config.queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<StreamCmd>(queue_capacity);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let cancel_token = CancelToken::new();
        let worker_cancel = cancel_token.clone();
        let healthy = Arc::new(AtomicBool::new(true));
        let worker_healthy = Arc::clone(&healthy);
        let backend_failed = Arc::new(AtomicBool::new(false));
        let worker_backend_failed = Arc::clone(&backend_failed);
        let overflowed = Arc::new(AtomicBool::new(false));
        let model_id = config.model_id.clone();
        let finalize_timeout = config.finalize_timeout;
        let ledger = Arc::clone(&config.ledger);
        let worker_ledger = Arc::clone(&config.ledger);

        let worker = thread::Builder::new()
            .name(format!("fs-stream-{}", config.model_id))
            .spawn(move || {
                let mut session_opts = SessionOptions::default();
                if let Some(threads) = config.n_threads {
                    session_opts.n_threads = i32::try_from(threads.clamp(1, 512)).unwrap_or(1);
                }
                let mut session = match model.session_with(&session_opts) {
                    Ok(s) => s,
                    Err(err) => {
                        worker_healthy.store(false, Ordering::Release);
                        worker_ledger.record(
                            "stream.session",
                            format!("model={}: {err}", config.model_id),
                        );
                        let _ = ready_tx.send(Err(FsError::new(
                            "engine.stream_session",
                            format!("failed to open stream session: {err}"),
                        )));
                        return;
                    }
                };
                session.set_cancel_token(&worker_cancel);

                let caps = model.capabilities().ok();
                let model_langs = caps.as_ref().map(|c| c.languages.as_slice()).unwrap_or(&[]);
                let supports_translate = caps.as_ref().is_some_and(|c| c.supports_translate);
                let plan = plan_run_languages(
                    config.translate_to_english,
                    config.language.as_deref(),
                    model_langs,
                    supports_translate,
                    &config.allowed_languages,
                    model.supports(Feature::LanguageAllowlist),
                );
                let vocabulary = vocabulary_for_stream(&model, &config.custom_words);
                let used_native_vocabulary = !vocabulary.is_empty();
                let run_opts = RunOptions {
                    task: plan.task,
                    language: plan.language,
                    target_language: plan.target_language,
                    allowed_languages: plan.allowed_languages,
                    vocabulary,
                    ..RunOptions::default()
                };

                let stream_opts = StreamOptions {
                    commit_policy: CommitPolicy::Auto,
                    family: config.latency.resolve_extension(&model, &config.model_id),
                    // Capture owns Earshot VAD once; never double-gate inside ASR streams.
                    enable_vad: false,
                    ..StreamOptions::default()
                };

                let mut stream = match session.stream(&run_opts, &stream_opts) {
                    Ok(s) => s,
                    Err(err) => {
                        worker_healthy.store(false, Ordering::Release);
                        worker_ledger
                            .record("stream.begin", format!("model={}: {err}", config.model_id));
                        let _ = ready_tx.send(Err(FsError::new(
                            "engine.stream_begin",
                            format!("failed to start native stream: {err}"),
                        )));
                        return;
                    }
                };

                let _ = ready_tx.send(Ok(()));

                let mut last_error: Option<String> = None;
                let mut deferred: Option<StreamCmd> = None;
                loop {
                    let cmd = match deferred.take() {
                        Some(next) => next,
                        None => match rx.recv() {
                            Ok(next) => next,
                            Err(_) => break,
                        },
                    };
                    match cmd {
                        StreamCmd::Feed(first_pcm) => {
                            if !worker_healthy.load(Ordering::Acquire) {
                                continue;
                            }
                            // Coalesce any queued audio chunks into one feed call
                            // so decoder lag stays bounded at ~1 tick instead of
                            // growing linearly across the utterance.
                            let mut coalesced = Vec::with_capacity(first_pcm.len());
                            coalesced.extend_from_slice(&first_pcm);
                            loop {
                                match rx.try_recv() {
                                    Ok(StreamCmd::Feed(more)) => {
                                        coalesced.extend_from_slice(&more);
                                    }
                                    Ok(other) => {
                                        deferred = Some(other);
                                        break;
                                    }
                                    Err(_) => break,
                                }
                            }
                            if coalesced.is_empty() {
                                continue;
                            }
                            match stream.feed(&coalesced) {
                                Ok(update) => {
                                    if update.result_changed
                                        || update.committed_changed
                                        || update.tentative_changed
                                    {
                                        let text = stream.text();
                                        let (committed, tentative) = reconcile_stream_display(
                                            &text.committed,
                                            &text.tentative,
                                            &text.full,
                                        );
                                        let committed = committed.to_owned();
                                        let tentative = tentative.to_owned();
                                        on_update(StreamSnapshot {
                                            committed,
                                            tentative,
                                            full: text.full,
                                            revision: update.revision,
                                            is_final: update.is_final,
                                        });
                                    }
                                }
                                Err(err) => {
                                    let msg = err.to_string();
                                    worker_healthy.store(false, Ordering::Release);
                                    let is_backend = err.kind() == ErrorKind::Backend;
                                    if is_backend {
                                        worker_backend_failed.store(true, Ordering::Release);
                                    }
                                    worker_ledger.record(
                                        if is_backend {
                                            "stream.backend"
                                        } else {
                                            "stream.feed"
                                        },
                                        format!("model={}: {msg}", config.model_id),
                                    );
                                    last_error = Some(msg);
                                    warn!(
                                        "Live stream feed failed for '{}': {err}",
                                        config.model_id
                                    );
                                }
                            }
                        }
                        StreamCmd::Finalize(reply) => {
                            if !worker_healthy.load(Ordering::Acquire) {
                                let is_backend = worker_backend_failed.load(Ordering::Acquire);
                                let detail = last_error
                                    .take()
                                    .unwrap_or_else(|| "stream entered failed state".to_owned());
                                let _ = reply.send(Err(FsError::new(
                                    if is_backend {
                                        "engine.stream_backend"
                                    } else {
                                        "engine.stream_failed"
                                    },
                                    format!("live stream failed before finalize: {detail}"),
                                )));
                                break;
                            }
                            match stream.finalize() {
                                Ok(update) => {
                                    let text = stream.text();
                                    let full = final_stream_text(&text).to_owned();
                                    let transcript = stream.snapshot();
                                    on_update(StreamSnapshot {
                                        committed: full.clone(),
                                        tentative: String::new(),
                                        full: full.clone(),
                                        revision: update.revision,
                                        is_final: true,
                                    });
                                    let _ = reply.send(Ok(StreamFinalized {
                                        text: full,
                                        detected_language: transcript.language.clone(),
                                        tokens: tokens_from_transcript(&transcript),
                                        used_native_vocabulary,
                                        backend_failed: false,
                                    }));
                                }
                                Err(err) => {
                                    worker_healthy.store(false, Ordering::Release);
                                    let is_backend = err.kind() == ErrorKind::Backend;
                                    if is_backend {
                                        worker_backend_failed.store(true, Ordering::Release);
                                    }
                                    worker_ledger.record(
                                        if is_backend {
                                            "stream.backend"
                                        } else {
                                            "stream.finalize"
                                        },
                                        format!("model={}: {err}", config.model_id),
                                    );
                                    let _ = reply.send(Err(FsError::new(
                                        if is_backend {
                                            "engine.stream_backend"
                                        } else {
                                            "engine.stream_finalize"
                                        },
                                        format!("native stream finalize failed: {err}"),
                                    )));
                                }
                            }
                            break;
                        }
                        StreamCmd::Cancel => {
                            stream.reset();
                            break;
                        }
                    }
                }
            })
            .map_err(|err| {
                FsError::from_io(
                    "engine.stream_spawn",
                    "failed to spawn streaming worker thread",
                    err,
                )
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                cancel_token,
                model_id,
                ledger,
                finalize_timeout,
                healthy,
                backend_failed,
                overflowed,
                worker: Some(worker),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(FsError::new(
                    "engine.stream_init_closed",
                    "streaming worker exited before signaling readiness",
                ))
            }
        }
    }

    /// Attempts to enqueue `pcm` without blocking the audio capture thread.
    /// Returns `engine.stream_backpressure` if the bounded queue is full.
    pub fn try_feed(&self, pcm: Arc<[f32]>) -> Result<()> {
        let Some(tx) = &self.tx else {
            return Err(FsError::new(
                "engine.stream_closed",
                "cannot feed a closed stream",
            ));
        };
        match tx.try_send(StreamCmd::Feed(pcm)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                if !self.overflowed.swap(true, Ordering::AcqRel) {
                    self.healthy.store(false, Ordering::Release);
                    self.ledger.record(
                        "stream.overflow",
                        format!("model={}: bounded audio queue overflowed", self.model_id),
                    );
                }
                Err(FsError::new(
                    "engine.stream_backpressure",
                    "streaming audio queue is full; stream marked failed so batch fallback runs at stop",
                ))
            }
            Err(TrySendError::Disconnected(_)) => Err(FsError::new(
                "engine.stream_disconnected",
                "streaming worker exited unexpectedly",
            )),
        }
    }

    /// Enqueues `pcm`, waiting for bounded queue capacity if necessary.
    pub fn feed(&self, pcm: Arc<[f32]>) -> Result<()> {
        let Some(tx) = &self.tx else {
            return Err(FsError::new(
                "engine.stream_closed",
                "cannot feed a closed stream",
            ));
        };
        tx.send(StreamCmd::Feed(pcm)).map_err(|_| {
            FsError::new(
                "engine.stream_disconnected",
                "streaming worker exited unexpectedly",
            )
        })
    }

    /// Whether the underlying stream has not encountered a terminal error.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    /// Whether the stream encountered `ErrorKind::Backend` and should trigger
    /// batch/CPU fallback at stop.
    #[must_use]
    pub fn backend_failed(&self) -> bool {
        self.backend_failed.load(Ordering::Acquire)
    }

    /// Flushes buffered audio and returns the authoritative final transcript.
    pub fn finalize(mut self) -> Result<StreamFinalized> {
        let Some(tx) = self.tx.take() else {
            return Err(FsError::new(
                "engine.stream_closed",
                "stream already finalized or cancelled",
            ));
        };
        if self.overflowed.load(Ordering::Acquire) {
            self.cancel_token.cancel();
            let _ = tx.try_send(StreamCmd::Cancel);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            return Err(FsError::new(
                "engine.stream_overflow",
                "streaming audio queue overflowed; recover via batch transcription",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(StreamCmd::Finalize(reply_tx)).map_err(|_| {
            self.ledger.record(
                "stream.disconnected",
                format!("model={}: worker exited before finalize", self.model_id),
            );
            FsError::new(
                "engine.stream_disconnected",
                "streaming worker exited before finalize",
            )
        })?;
        let outcome = match reply_rx.recv_timeout(self.finalize_timeout) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => {
                self.healthy.store(false, Ordering::Release);
                self.cancel_token.cancel();
                self.ledger.record(
                    "stream.finalize_timeout",
                    format!(
                        "model={}: finalize timed out after {:?}",
                        self.model_id, self.finalize_timeout
                    ),
                );
                Err(FsError::new(
                    "engine.stream_timeout",
                    format!(
                        "streaming finalize timed out after {:?}",
                        self.finalize_timeout
                    ),
                ))
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.ledger.record(
                    "stream.disconnected",
                    format!("model={}: worker dropped finalize response", self.model_id),
                );
                Err(FsError::new(
                    "engine.stream_disconnected",
                    "streaming worker dropped finalize response",
                ))
            }
        };
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        outcome
    }

    /// Aborts any in-flight native decode and shuts down the worker cleanly.
    pub fn cancel(mut self) {
        self.cancel_inner();
    }

    fn cancel_inner(&mut self) {
        self.cancel_token.cancel();
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(StreamCmd::Cancel);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        self.cancel_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconcile_stream_display_preserves_normal_prefix() {
        let (committed, tentative) = reconcile_stream_display("Hello ", "world", "Hello world");
        assert_eq!(committed, "Hello ");
        assert_eq!(tentative, "world");
    }

    #[test]
    fn reconcile_stream_display_recovers_from_diverged_utf8_and_cjk() {
        // Multi-byte UTF-8 (accented Latin + CJK) where re-attending revised a character.
        let (c1, t1) = reconcile_stream_display("Café noir", "", "Café crème brûlée");
        assert_eq!(c1, "Café ");
        assert_eq!(t1, "crème brûlée");
        assert_eq!(format!("{c1}{t1}"), "Café crème brûlée");

        let (c2, t2) = reconcile_stream_display("今天天气真好", "啊", "今天天色很晚了");
        assert_eq!(c2, "今天天");
        assert_eq!(t2, "色很晚了");
        assert_eq!(format!("{c2}{t2}"), "今天天色很晚了");

        // Total divergence falls back cleanly to empty committed + full tentative.
        let (c3, t3) = reconcile_stream_display("foo", "bar", "baz qux");
        assert_eq!(c3, "");
        assert_eq!(t3, "baz qux");
    }

    #[test]
    fn final_stream_text_uses_authoritative_full_not_frozen_committed() {
        let st = StreamText {
            full: "First sentence. Second sentence.".to_owned(),
            committed: "First sentence.".to_owned(),
            tentative: String::new(),
        };
        assert_eq!(final_stream_text(&st), "First sentence. Second sentence.");
    }

    #[test]
    fn stream_vocabulary_and_latency_contracts_hold() {
        assert!(stream_decodes_with_vocabulary("parakeet"));
        assert!(stream_decodes_with_vocabulary("tinyasr"));
        assert!(!stream_decodes_with_vocabulary("qwen3_asr"));
        assert!(!stream_decodes_with_vocabulary("whisper"));

        assert_eq!(
            native_streaming_latency_kind("NairoDorian/Confucius4-R2T2-1.7B-GGUF"),
            Some(NativeStreamingLatencyKind::R2T2ChunkMs)
        );
        assert_eq!(
            native_streaming_latency_kind("nvidia/nemotron-3.5-asr-streaming-0.6b"),
            Some(NativeStreamingLatencyKind::Nemotron35CacheAware)
        );
        assert_eq!(
            native_streaming_latency_kind("nvidia/parakeet-unified-0.6b"),
            Some(NativeStreamingLatencyKind::ParakeetBuffered)
        );

        assert!(r2t2_chunk_ms_is_valid(R2T2_CHUNK_MS_MIN));
        assert!(r2t2_chunk_ms_is_valid(R2T2_CHUNK_MS_MAX));
        assert!(!r2t2_chunk_ms_is_valid(R2T2_CHUNK_MS_MIN - 1));
        assert!(!r2t2_chunk_ms_is_valid(R2T2_CHUNK_MS_MAX + 1));

        let p = latency_point(
            NativeStreamingLatencyKind::Nemotron35CacheAware,
            NativeStreamingLatencyPreset::Fast,
            0,
        );
        assert_eq!(
            p,
            LatencyPoint {
                latency_ms: 320,
                lookahead_ms: 240
            }
        );
    }
}
