//! One take, from captured audio to delivered text:
//! speech gate → recognizers → text filters → merge → cleanup or
//! post-processing → History → user hook → Recall / Markdown / insertion.
//!
//! Every language-model step is optional and falls back to what was said,
//! raising a structured notice so failures are never silent.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fs_core::{
    FailureLedger, FsError, LatencyReceipt, Notice, NoticeSeverity, NoticeSource,
    OutputLanguageEvidence, SttEngine, SttOptions, SttOutput, apply_chinese_script,
    apply_custom_words, drop_vocabulary_echo, identity, normalize_transcription_output,
    remove_filler_words,
};
use fs_settings::{Accelerator, AfterInsert, InsertMethod, Settings};
use fs_store::{
    HistoryStore, LanguageSource, MultiSttCandidate, NewHistoryEntry, NewStatisticsRun,
    StatisticsRunOrigin, StatisticsRunStatus, append_to_markdown_file, catalog, runs_on_cpu_only,
    save_transcription_any,
};
use log::{debug, error, warn};

use super::{CapturedTake, Desktop};
use crate::coordinator::TakeKind;
use crate::hook::{HOOK_TIMEOUT, run_transcription_hook};
use crate::llm::Completion;
use crate::notices::NoticeManager;
use crate::validator::{
    build_cleanup_request, build_merge_request, clean_llm_output, validate_merge_output,
};

/// Takes with less speech than this never reach a recognizer: models invent
/// text from silence, and it would be typed into the user's document.
pub const MIN_SPEECH_MS_TO_TRANSCRIBE: u64 = 200;

/// Default fuzzy word-correction threshold passed to [`apply_custom_words`]
/// (matches legacy `default_word_correction_threshold`).
pub const DEFAULT_WORD_CORRECTION_THRESHOLD: f64 = 0.18;

/// Standalone bracketed/parenthesized non-speech artifacts emitted by ASR
/// models when given noise or silence. Matched whole-string only so valid
/// short utterances ("Yes.", "No.", "Ok.", "Hi") are never swallowed.
const NON_SPEECH_HALLUCINATIONS: &[&str] = &[
    "[blank_audio]",
    "[silence]",
    "[no_speech]",
    "[inaudible]",
    "[music]",
    "[noise]",
    "[applause]",
    "[laughter]",
    "(blank audio)",
    "(silence)",
    "(no speech)",
    "(inaudible)",
    "(music)",
    "(applause)",
    "(laughter)",
    "<|nospeech|>",
    "<|silence|>",
];

/// A Multi-STT model beside the primary one.
#[derive(Clone)]
pub struct ExtraEngine {
    /// Index into `settings.multi_stt.extra_models` (slot 0 is "Model 2").
    pub slot: usize,
    pub engine: Arc<dyn SttEngine>,
}

/// The loaded recognizers.
#[derive(Clone)]
pub struct Engines {
    pub primary: Arc<dyn SttEngine>,
    pub extras: Vec<ExtraEngine>,
}

/// What the pipeline talks to.
pub struct Services {
    pub desktop: Arc<dyn Desktop>,
    /// Automatic cleanup of every dictation.
    pub cleanup: Option<Arc<dyn Completion>>,
    /// The provider behind the explicit post-processing prompts.
    pub post_process: Option<Arc<dyn Completion>>,
    /// Merges Multi-STT candidates.
    pub merge: Option<Arc<dyn Completion>>,
    pub history: Option<HistoryStore>,
    /// Holds `hooks/` and, by default, `recall/`.
    pub app_data: PathBuf,
    pub notices: Arc<NoticeManager>,
    pub ledger: Arc<FailureLedger>,
}

/// Everything decided before processing starts.
#[derive(Clone)]
pub struct TakeContext {
    pub kind: TakeKind,
    pub settings: Arc<Settings>,
    pub engines: Engines,
    /// Executable name of the target application, for `[apps."…"]` rules.
    pub app: Option<String>,
    pub cancel: Arc<AtomicBool>,
}

/// Where the text went.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Destination {
    /// Into the target application.
    Inserted,
    /// Into a Recall note.
    Recall,
    /// Nowhere: insertion is switched off, or the hook returned nothing.
    Kept,
    /// Insertion failed; the text is in History and a notice is up.
    InsertFailed,
}

/// A finished take.
#[derive(Clone, Debug, PartialEq)]
pub struct Delivery {
    /// The primary recognizer's text after filtering.
    pub transcript: String,
    /// What was delivered.
    pub text: String,
    pub destination: Destination,
    pub method: InsertMethod,
    pub receipt: LatencyReceipt,
    pub history_id: Option<i32>,
    /// The application the take's `[apps."…"]` rules were chosen for.
    pub app: Option<String>,
    /// The application that had focus when the text was inserted; `None` when
    /// nothing was inserted or it is unknown.
    pub inserted_into: Option<String>,
    /// What followed the text, by the rules of this take.
    pub after_insert: AfterInsert,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TakeOutcome {
    NoSpeech,
    Cancelled,
    Delivered(Delivery),
}

/// Language and translate overrides of one recognizer.
struct Slot<'a> {
    language: Option<&'a str>,
    translate: bool,
}

/// Canonical mode string stored in `transcription_history.mode`.
#[must_use]
pub const fn mode_label(kind: TakeKind) -> &'static str {
    match kind {
        TakeKind::Dictate => "dictate",
        TakeKind::PostProcess => "post_process",
        TakeKind::MultiStt => "multi_stt",
        TakeKind::Recall => "recall",
    }
}

/// Infers a non-empty engine/architecture name for `model_id` from the bundled
/// catalog or common family hints.
#[must_use]
pub fn engine_for_model(model_id: &str) -> String {
    let trimmed = model_id.trim();
    if let Some(arch) = catalog()
        .iter()
        .find(|m| {
            trimmed == m.id
                || trimmed
                    .strip_prefix(&m.id)
                    .is_some_and(|rest| rest.starts_with('/'))
        })
        .and_then(|m| m.caps.architecture.as_deref())
        .filter(|a| !a.trim().is_empty())
    {
        return arch.to_owned();
    }
    let lower = trimmed.to_ascii_lowercase();
    for (needle, name) in [
        ("whisper", "whisper"),
        ("parakeet", "parakeet"),
        ("nemotron", "parakeet"),
        ("canary", "canary"),
        ("qwen", "qwen3_asr"),
        ("cohere", "cohere"),
        ("voxtral", "voxtral"),
        ("granite", "granite"),
        ("moonshine", "moonshine"),
        ("sensevoice", "sensevoice"),
        ("gigaam", "gigaam"),
        ("tinyasr", "tinyasr"),
    ] {
        if lower.contains(needle) {
            return name.to_owned();
        }
    }
    "transcribe-cpp".to_owned()
}

/// Infers the active compute backend string for `model_id` from `settings`.
#[must_use]
pub fn backend_for_model(settings: &Settings, model_id: &str) -> String {
    if runs_on_cpu_only(model_id) {
        return "cpu".to_owned();
    }
    let accel = settings
        .recognition
        .per_model_backends
        .get(model_id)
        .copied()
        .unwrap_or(settings.recognition.accelerator);
    match accel {
        Accelerator::Auto => "auto",
        Accelerator::Cuda => "cuda",
        Accelerator::Vulkan => "vulkan",
        Accelerator::Metal => "metal",
        Accelerator::Cpu => "cpu",
    }
    .to_owned()
}

/// Human-readable label of the currently selected post-processing prompt.
#[must_use]
pub fn selected_post_process_prompt_label(settings: &Settings) -> Option<String> {
    let selected = settings.text.post_process_selected_prompt_id.as_deref()?;
    let trimmed = selected.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(prompt) = settings
        .text
        .post_process_prompts
        .iter()
        .find(|p| p.id == trimmed)
    {
        if !prompt.name.trim().is_empty() {
            return Some(prompt.name.clone());
        }
        return Some(prompt.id.clone());
    }
    Some(trimmed.to_owned())
}

/// Resolves the language option and [`LanguageSource`] for a take or slot.
///
/// Policy (P0-4):
/// - An explicit non-`"auto"` language is passed through directly (`Selected`).
/// - When `"auto"` (or empty) is requested and `settings.recognition.spoken_languages`
///   names exactly one valid language, that sole language is pinned directly
///   (`Selected`) so models without native LID never run unconstrained.
/// - Otherwise `None` is returned so the engine runs auto-detection (with
///   `spoken_languages` acting as the engine's allowlist when 2+ are configured).
#[must_use]
pub fn resolve_language_intent(
    settings: &Settings,
    slot_language: Option<&str>,
) -> (Option<String>, Option<LanguageSource>) {
    let raw = slot_language
        .unwrap_or(settings.recognition.selected_language.as_str())
        .trim();
    if !raw.is_empty() && !raw.eq_ignore_ascii_case("auto") {
        return (Some(raw.to_owned()), Some(LanguageSource::Selected));
    }
    let mut spoken = Vec::new();
    for code in &settings.recognition.spoken_languages {
        let code = code.trim();
        if code.is_empty() || code.eq_ignore_ascii_case("auto") {
            continue;
        }
        if !spoken
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(code))
        {
            spoken.push(code.to_owned());
        }
    }
    if spoken.len() == 1 {
        return (spoken.into_iter().next(), Some(LanguageSource::Selected));
    }
    (None, None)
}

/// Builds [`SttOptions`] honoring the auto-detection, spoken-languages,
/// translation, and custom-words settings.
#[must_use]
pub fn build_stt_options(
    settings: &Settings,
    slot_language: Option<&str>,
    translate: bool,
) -> SttOptions {
    let (language, _) = resolve_language_intent(settings, slot_language);
    SttOptions {
        language,
        translate_to_english: translate,
        custom_words: settings.recognition.custom_words.clone(),
    }
}

fn stt_options(settings: &Settings, slot: &Slot<'_>) -> SttOptions {
    build_stt_options(settings, slot.language, slot.translate)
}

/// Strips standalone non-speech hallucination artifacts (e.g. `[BLANK_AUDIO]`,
/// `(silence)`, punctuation-only noise) without swallowing valid short
/// utterances such as `"Yes."`, `"No."`, `"Ok"`, or `"5"`.
#[must_use]
pub fn filter_non_speech_hallucination(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "";
    }
    if !trimmed.chars().any(char::is_alphanumeric) {
        return "";
    }
    let lower = trimmed.to_ascii_lowercase();
    if NON_SPEECH_HALLUCINATIONS.contains(&lower.as_str()) {
        return "";
    }
    trimmed
}

fn evidence(options: &SttOptions, output: &SttOutput) -> OutputLanguageEvidence {
    if options.translate_to_english {
        OutputLanguageEvidence::TranslatedToEnglish
    } else if let Some(language) = &options.language {
        OutputLanguageEvidence::UserSelected(language.clone())
    } else if let Some(language) = &output.detected_language {
        OutputLanguageEvidence::ModelDetected(language.clone())
    } else {
        OutputLanguageEvidence::Unknown
    }
}

fn chinese_script(settings: &Settings) -> fs_core::ChineseScript {
    use fs_settings::ChineseScript as Setting;
    match settings.recognition.chinese_script {
        Setting::Off => fs_core::ChineseScript::AsTranscribed,
        Setting::Simplified => fs_core::ChineseScript::Simplified,
        Setting::TraditionalTw => fs_core::ChineseScript::TraditionalTw,
        Setting::TraditionalHk => fs_core::ChineseScript::TraditionalHk,
    }
}

/// The deterministic text filters, the same for every recognizer.
fn filter_text(
    settings: &Settings,
    options: &SttOptions,
    output: &SttOutput,
    remove_fillers: bool,
) -> String {
    let evidence = evidence(options, output);
    let text = drop_vocabulary_echo(output.text.clone(), &options.custom_words);
    let text = filter_non_speech_hallucination(&text);
    let text = if options.custom_words.is_empty() || text.is_empty() {
        text.to_owned()
    } else {
        apply_custom_words(
            text,
            &options.custom_words,
            DEFAULT_WORD_CORRECTION_THRESHOLD,
        )
    };
    let text = remove_filler_words(&text, &evidence, &None, remove_fillers);
    let text = normalize_transcription_output(&text);
    let text = filter_non_speech_hallucination(&text).to_owned();
    apply_chinese_script(&text, &evidence, chinese_script(settings)).unwrap_or(text)
}

/// One recognizer's answer.
struct Heard {
    model_id: String,
    result: Result<(String, Option<String>), FsError>,
    latency_ms: u64,
}

fn hear(
    engine: &dyn SttEngine,
    settings: &Settings,
    slot: &Slot<'_>,
    samples: &[f32],
    remove_fillers: bool,
) -> Heard {
    let options = stt_options(settings, slot);
    let started = Instant::now();
    let result = engine.transcribe(samples, &options).map(|output| {
        let text = filter_text(settings, &options, &output, remove_fillers);
        (text, output.detected_language)
    });
    Heard {
        model_id: engine.model_id().to_owned(),
        result,
        latency_ms: millis(started),
    }
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The recognizers' texts for one piece of audio.
pub struct Transcripts {
    /// Primary first, then one entry per configured Multi-STT slot so that
    /// `${outputN}` keeps meaning "Model N"; an empty slot is an empty string.
    pub texts: Vec<String>,
    pub detected_language: Option<String>,
    pub candidates: Vec<MultiSttCandidate>,
}

impl Transcripts {
    /// The primary recognizer's text.
    #[must_use]
    pub fn primary(&self) -> &str {
        self.texts.first().map_or("", String::as_str)
    }

    /// The primary text, or the first other one when the primary heard nothing.
    #[must_use]
    pub fn first_heard(&self) -> &str {
        self.texts
            .iter()
            .map(String::as_str)
            .find(|t| !t.is_empty())
            .unwrap_or("")
    }
}

/// Runs the primary recognizer and, in parallel, the extra ones.
///
/// # Errors
/// When the primary recognizer fails. An extra one failing costs only its
/// opinion.
pub fn transcribe_all(
    settings: &Settings,
    engines: &Engines,
    multi: bool,
    samples: &[f32],
    remove_fillers: bool,
    ledger: &FailureLedger,
) -> Result<Transcripts, FsError> {
    let primary_slot = Slot {
        language: None,
        translate: settings.recognition.translate_to_english,
    };
    let extras: &[ExtraEngine] = if multi { &engines.extras } else { &[] };

    let (primary, others) = std::thread::scope(|scope| {
        let handles: Vec<_> = extras
            .iter()
            .map(|extra| {
                let configured = settings.multi_stt.extra_models.get(extra.slot);
                let slot = Slot {
                    language: configured.and_then(|m| m.language.as_deref()),
                    translate: configured.is_some_and(|m| m.translate),
                };
                let engine = Arc::clone(&extra.engine);
                let handle = scope
                    .spawn(move || hear(engine.as_ref(), settings, &slot, samples, remove_fillers));
                (extra.slot, handle)
            })
            .collect();
        let primary = hear(
            engines.primary.as_ref(),
            settings,
            &primary_slot,
            samples,
            remove_fillers,
        );
        let others: Vec<(usize, Option<Heard>)> = handles
            .into_iter()
            .map(|(slot, handle)| (slot, handle.join().ok()))
            .collect();
        (primary, others)
    });

    let (primary_text, detected_language) = primary.result?;
    let width = others.iter().map(|(slot, _)| slot + 2).max().unwrap_or(1);
    let mut texts = vec![String::new(); width];
    texts[0] = primary_text.clone();
    let mut candidates = Vec::new();
    if !others.is_empty() {
        let primary_engine = engine_for_model(&primary.model_id);
        candidates.push(MultiSttCandidate {
            model_id: primary.model_id,
            engine: Some(primary_engine),
            text: primary_text,
            latency_ms: Some(primary.latency_ms as f64),
            error: None,
            selected: true,
        });
    }
    for (slot, heard) in others {
        let Some(heard) = heard else {
            ledger.record("multi-stt", format!("model {} panicked", slot + 2));
            candidates.push(MultiSttCandidate {
                model_id: format!("slot-{}", slot + 2),
                engine: None,
                text: String::new(),
                latency_ms: None,
                error: Some(format!("model {} panicked", slot + 2)),
                selected: false,
            });
            continue;
        };
        let (text, error) = match heard.result {
            Ok((text, _)) => (text, None),
            Err(e) => {
                ledger.record("multi-stt", &e);
                (String::new(), Some(e.to_string()))
            }
        };
        texts[slot + 1] = text.clone();
        let extra_engine = engine_for_model(&heard.model_id);
        candidates.push(MultiSttCandidate {
            model_id: heard.model_id,
            engine: Some(extra_engine),
            text,
            latency_ms: Some(heard.latency_ms as f64),
            error,
            selected: false,
        });
    }
    Ok(Transcripts {
        texts,
        detected_language,
        candidates,
    })
}

fn raise_warning(
    notices: &NoticeManager,
    source: NoticeSource,
    code: &'static str,
    message: String,
    remedy: Option<&'static str>,
) {
    let mut notice = Notice::new(
        source,
        Cow::Borrowed(code),
        NoticeSeverity::Warning,
        message,
    );
    if let Some(remedy) = remedy {
        notice = notice.with_remedy(remedy);
    }
    notices.raise(notice);
}

/// Records and surfaces a GPU-to-CPU fallback so the user is told why
/// transcription switched to CPU (P0-8).
pub fn notify_gpu_fallback(services: &Services, model_id: &str, from_backend: &str, reason: &str) {
    services.ledger.record(
        "gpu-fallback",
        format!("{model_id} fell back from {from_backend} to cpu: {reason}"),
    );
    raise_warning(
        &services.notices,
        NoticeSource::Engine,
        "engine.gpu_fallback",
        format!("Model {model_id} fell back from {from_backend} to CPU: {reason}"),
        Some("Check available VRAM or select CPU in Models settings"),
    );
}

/// Merges several recognizers' texts, raising a warning notice whenever the
/// merge skips, fails, or falls back to the raw transcript. Returns
/// `(final_text, llm_merge_succeeded)`.
#[must_use]
pub fn merge_transcripts_with_notices(
    settings: &Settings,
    merge: Option<&Arc<dyn Completion>>,
    transcripts: &Transcripts,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
    notices: &NoticeManager,
) -> (String, bool) {
    // The primary can be empty while another model heard the words.
    let fallback = transcripts.first_heard();
    let has_others = transcripts.texts.iter().skip(1).any(|t| !t.is_empty());
    if !has_others {
        return (fallback.to_owned(), false);
    }
    let Some(merge) = merge else {
        ledger.record("merge", "no merge LLM provider configured");
        raise_warning(
            notices,
            NoticeSource::App,
            "llm.merge_provider_missing",
            "Multi-STT merge skipped: no LLM provider is configured; using raw transcript"
                .to_owned(),
            Some("Configure a post-processing / merge provider in Models & LLM settings"),
        );
        return (fallback.to_owned(), false);
    };
    let candidates: Vec<&str> = transcripts.texts.iter().map(String::as_str).collect();
    let vocabulary = &settings.recognition.custom_words;
    let template = settings
        .multi_stt
        .merge_prompt
        .as_ref()
        .map(|p| p.prompt.as_str());
    let prompt = build_merge_request(&candidates, vocabulary, template);
    match merge.complete(&prompt, cancel) {
        Ok(raw) => match validate_merge_output(&raw, &candidates, vocabulary) {
            Ok(text) => {
                notices.clear_matching(NoticeSource::App, Some("llm.merge_failed"));
                notices.clear_matching(NoticeSource::App, Some("llm.merge_provider_missing"));
                let finalized = if vocabulary.is_empty() {
                    text
                } else {
                    apply_custom_words(&text, vocabulary, DEFAULT_WORD_CORRECTION_THRESHOLD)
                };
                (finalized, true)
            }
            Err(rejection) => {
                debug!("merge: reply rejected ({rejection})");
                ledger.record("merge", rejection);
                raise_warning(
                    notices,
                    NoticeSource::App,
                    "llm.merge_failed",
                    format!("Multi-STT merge fell back to raw transcript: {rejection}"),
                    None,
                );
                (fallback.to_owned(), false)
            }
        },
        Err(e) => {
            ledger.record("merge", &e);
            raise_warning(
                notices,
                NoticeSource::App,
                "llm.merge_failed",
                format!("Multi-STT merge failed ({e}); using raw transcript"),
                Some("Check the LLM provider connection or API key"),
            );
            (fallback.to_owned(), false)
        }
    }
}

/// Merges several recognizers' texts. Without a merge provider, or when none of
/// the others heard anything, the primary text stands; if the primary heard
/// nothing, the first other text does.
#[must_use]
pub fn merge_transcripts(
    settings: &Settings,
    merge: Option<&Arc<dyn Completion>>,
    transcripts: &Transcripts,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
) -> String {
    let local_notices = NoticeManager::new();
    merge_transcripts_with_notices(settings, merge, transcripts, cancel, ledger, &local_notices).0
}

/// Runs the selected post-processing prompt, raising a warning notice whenever
/// the provider or prompt is missing, the call fails, or the reply is empty.
#[must_use]
pub fn post_process_with_notices(
    settings: &Settings,
    provider: Option<&Arc<dyn Completion>>,
    text: &str,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
    notices: &NoticeManager,
) -> Option<String> {
    let Some(provider) = provider else {
        ledger.record("post-process", "no post-processing provider configured");
        raise_warning(
            notices,
            NoticeSource::App,
            "llm.provider_missing",
            "Post-processing skipped: no LLM provider is configured; using raw transcript"
                .to_owned(),
            Some("Configure a post-processing provider in Models & LLM settings"),
        );
        return None;
    };
    let prompt = settings
        .text
        .post_process_selected_prompt_id
        .as_deref()
        .and_then(|selected| {
            settings
                .text
                .post_process_prompts
                .iter()
                .find(|p| p.id == selected)
        });
    let Some(prompt) = prompt else {
        ledger.record("post-process", "no post-processing prompt selected");
        raise_warning(
            notices,
            NoticeSource::App,
            "llm.prompt_missing",
            "Post-processing skipped: no prompt is selected; using raw transcript".to_owned(),
            Some("Select a post-processing prompt in settings"),
        );
        return None;
    };
    let request = build_cleanup_request(
        text,
        &settings.recognition.custom_words,
        Some(&prompt.prompt),
    );
    match provider.complete(&request, cancel) {
        Ok(reply) => {
            let cleaned = clean_llm_output(&reply, &[text]);
            if cleaned.is_empty() {
                ledger.record("post-process", "the model returned nothing");
                raise_warning(
                    notices,
                    NoticeSource::App,
                    "llm.post_process_empty",
                    "Post-processing returned empty output; using raw transcript".to_owned(),
                    None,
                );
                None
            } else {
                notices.clear_matching(NoticeSource::App, Some("llm.provider_missing"));
                notices.clear_matching(NoticeSource::App, Some("llm.prompt_missing"));
                notices.clear_matching(NoticeSource::App, Some("llm.post_process_empty"));
                notices.clear_matching(NoticeSource::App, Some("llm.post_process_failed"));
                Some(cleaned)
            }
        }
        Err(e) => {
            ledger.record("post-process", &e);
            raise_warning(
                notices,
                NoticeSource::App,
                "llm.post_process_failed",
                format!("Post-processing failed ({e}); using raw transcript"),
                Some("Check the LLM provider connection or API key"),
            );
            None
        }
    }
}

/// Runs the selected post-processing prompt. Only the reply's wrapping is
/// cleaned: the prompt may ask for a translation or a summary, which the merge
/// validator would reject by design.
#[must_use]
pub fn post_process(
    settings: &Settings,
    provider: Option<&Arc<dyn Completion>>,
    text: &str,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
) -> Option<String> {
    let local_notices = NoticeManager::new();
    post_process_with_notices(settings, provider, text, cancel, ledger, &local_notices)
}

/// Automatic cleanup, held to the validator: it may tidy, not rewrite.
/// Surfaces failures and validator rejections as warning notices.
fn clean_up(
    settings: &Settings,
    provider: &Arc<dyn Completion>,
    text: &str,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
    notices: &NoticeManager,
) -> (String, bool) {
    let vocabulary = &settings.recognition.custom_words;
    let request = build_cleanup_request(text, vocabulary, Some(&settings.text.cleanup_prompt));
    match provider.complete(&request, cancel) {
        Ok(raw) => match validate_merge_output(&raw, &[text], vocabulary) {
            Ok(cleaned) => {
                notices.clear_matching(NoticeSource::App, Some("llm.cleanup_failed"));
                notices.clear_matching(NoticeSource::App, Some("llm.cleanup_provider_missing"));
                (cleaned, true)
            }
            Err(rejection) => {
                debug!("cleanup: reply rejected ({rejection})");
                ledger.record("cleanup", rejection);
                raise_warning(
                    notices,
                    NoticeSource::App,
                    "llm.cleanup_failed",
                    format!("Automatic cleanup fell back to raw transcript: {rejection}"),
                    None,
                );
                (text.to_owned(), false)
            }
        },
        Err(e) => {
            ledger.record("cleanup", &e);
            raise_warning(
                notices,
                NoticeSource::App,
                "llm.cleanup_failed",
                format!("Automatic cleanup failed ({e}); using raw transcript"),
                Some("Check the cleanup LLM endpoint settings"),
            );
            (text.to_owned(), false)
        }
    }
}

fn raise(services: &Services, source: NoticeSource, code: &'static str, message: String) {
    services.notices.raise(Notice::new(
        source,
        Cow::Borrowed(code),
        NoticeSeverity::Error,
        message,
    ));
}

struct SavedRecording {
    file_name: String,
    sample_rate: u32,
    path: PathBuf,
}

fn save_recording_wav(services: &Services, take: &CapturedTake) -> Option<SavedRecording> {
    let history = services.history.as_ref()?;
    let now = chrono::Utc::now().timestamp_millis();
    let file_name = identity::recording_file_name(now);
    let path = history.recordings_dir().join(&file_name);
    let (written, sample_rate) = match &take.raw {
        Some(raw) => (
            fs_audio::save_raw_wav_file(
                &path,
                &raw.raw_samples,
                raw.native_sample_rate,
                raw.native_sample_format,
            ),
            raw.native_sample_rate,
        ),
        None => (
            fs_audio::save_wav_file(&path, &take.samples),
            fs_audio::WHISPER_SAMPLE_RATE,
        ),
    };
    if let Err(e) = written {
        error!("Could not save the recording: {e}");
        services.ledger.record("history", &e);
        return None;
    }
    Some(SavedRecording {
        file_name,
        sample_rate,
        path,
    })
}

/// What one take wrote to History.
struct Record<'a> {
    text: &'a str,
    post_processed: Option<&'a str>,
    post_process_prompt: Option<String>,
    post_process_requested: bool,
    transcribe_ms: u64,
    llm_duration_ms: Option<u64>,
    candidates: Vec<MultiSttCandidate>,
    extra_models: Vec<String>,
    language: Option<String>,
    language_source: Option<LanguageSource>,
    latency_receipt: Option<LatencyReceipt>,
}

/// Writes the History row for a previously saved recording. Failures are
/// reported, never fatal: delivering the text matters more.
fn save_history_entry(
    services: &Services,
    context: &TakeContext,
    take: &CapturedTake,
    saved_wav: Option<&SavedRecording>,
    record: Record<'_>,
) -> Option<i32> {
    let history = services.history.as_ref()?;
    let wav = saved_wav?;
    let primary_id = context.engines.primary.model_id();
    let visible = record.post_processed.unwrap_or(record.text);
    let word_count = i32::try_from(visible.split_whitespace().count()).ok();
    let entry = NewHistoryEntry {
        file_name: wav.file_name.clone(),
        transcription_text: record.text.to_owned(),
        post_processed_text: record.post_processed.map(str::to_owned),
        post_process_prompt: record.post_process_prompt,
        post_process_requested: record.post_process_requested,
        model_id: (!primary_id.is_empty()).then(|| primary_id.to_owned()),
        engine: Some(engine_for_model(primary_id)),
        audio_duration_ms: Some(audio_ms(take) as f64),
        speech_duration_ms: Some(take.speech_ms as f64),
        sample_rate_hz: i32::try_from(wav.sample_rate).ok(),
        word_count,
        transcription_latency_ms: Some(record.transcribe_ms as f64),
        post_processing_latency_ms: record.llm_duration_ms.map(|ms| ms as f64),
        language: record.language,
        language_source: record.language_source,
        mode: Some(mode_label(context.kind).to_owned()),
        extra_models: (!record.extra_models.is_empty()).then_some(record.extra_models),
        latency_receipt: record.latency_receipt,
        multi_stt_candidates: (!record.candidates.is_empty()).then_some(record.candidates),
        ..NewHistoryEntry::default()
    };
    match history.save_entry(&entry) {
        Ok(saved) => Some(saved.id),
        Err(e) => {
            error!("Could not write the History row: {e}");
            services.ledger.record("history", &e);
            None
        }
    }
}

fn audio_ms(take: &CapturedTake) -> u64 {
    take.samples.len() as u64 * 1000 / u64::from(fs_audio::WHISPER_SAMPLE_RATE)
}

struct StatsInput {
    status: StatisticsRunStatus,
    words: usize,
    transcribe_ms: u64,
    llm_duration_ms: Option<u64>,
    post_processing_requested: bool,
    history_id: Option<i32>,
}

fn record_statistics(
    services: &Services,
    context: &TakeContext,
    take: &CapturedTake,
    stats: StatsInput,
) {
    let Some(history) = &services.history else {
        return;
    };
    let completed = chrono::Utc::now().timestamp_millis();
    let audio = i64::try_from(audio_ms(take)).unwrap_or(i64::MAX);
    let primary_id = context.engines.primary.model_id();
    // SQLite CHECK constraints require latency samples ONLY on successful runs
    // and stop-relative post_processing_latency_ms >= transcription_latency_ms.
    let is_success = stats.status == StatisticsRunStatus::Success && stats.words > 0;
    let effective_status = if stats.status == StatisticsRunStatus::Success && stats.words == 0 {
        StatisticsRunStatus::Empty
    } else {
        stats.status
    };
    let transcription_latency_ms = is_success
        .then(|| i64::try_from(stats.transcribe_ms).ok())
        .flatten();
    let post_processing_requested =
        stats.post_processing_requested || stats.llm_duration_ms.is_some();
    let post_processing_latency_ms = if is_success && post_processing_requested {
        stats
            .llm_duration_ms
            .and_then(|llm_ms| i64::try_from(stats.transcribe_ms.saturating_add(llm_ms)).ok())
    } else {
        None
    };
    let run = NewStatisticsRun {
        started_at_ms: completed.saturating_sub(audio),
        completed_at_ms: completed,
        status: effective_status,
        origin: StatisticsRunOrigin::Normal,
        model_id: (!primary_id.is_empty()).then(|| primary_id.to_owned()),
        engine: Some(engine_for_model(primary_id)),
        backend: Some(backend_for_model(&context.settings, primary_id)),
        audio_duration_ms: Some(audio),
        sample_rate_hz: Some(i64::from(fs_audio::WHISPER_SAMPLE_RATE)),
        word_count: i64::try_from(stats.words).ok(),
        transcription_latency_ms,
        post_processing_latency_ms,
        post_processing_requested,
        measurement_version: 1,
        word_count_version: 1,
        source_history_id: stats.history_id.map(i64::from),
    };
    if let Err(e) = history.record_statistics(&run) {
        warn!("Could not record statistics: {e}");
    }
}

/// The whole path of one take.
///
/// # Errors
/// When the primary recognizer fails. The recording is still saved to History,
/// so it can be transcribed again.
pub fn run(
    services: &Services,
    context: &TakeContext,
    take: &CapturedTake,
) -> Result<TakeOutcome, FsError> {
    let cancelled = || context.cancel.load(Ordering::Acquire);
    if cancelled() {
        record_statistics(
            services,
            context,
            take,
            StatsInput {
                status: StatisticsRunStatus::Cancelled,
                words: 0,
                transcribe_ms: 0,
                llm_duration_ms: None,
                post_processing_requested: context.kind == TakeKind::PostProcess,
                history_id: None,
            },
        );
        return Ok(TakeOutcome::Cancelled);
    }
    if take.input_silent {
        raise(
            services,
            NoticeSource::Audio,
            "audio.silent_input",
            "The microphone sent only silence".to_owned(),
        );
    }
    if take.samples.is_empty() || take.speech_ms < MIN_SPEECH_MS_TO_TRANSCRIBE {
        record_statistics(
            services,
            context,
            take,
            StatsInput {
                status: StatisticsRunStatus::Empty,
                words: 0,
                transcribe_ms: 0,
                llm_duration_ms: None,
                post_processing_requested: context.kind == TakeKind::PostProcess,
                history_id: None,
            },
        );
        return Ok(TakeOutcome::NoSpeech);
    }
    let settings = &context.settings;
    let rule = settings.resolve_text_for_app(context.app.as_deref());
    let extra_models: Vec<String> = if context.kind == TakeKind::MultiStt {
        context
            .engines
            .extras
            .iter()
            .map(|e| e.engine.model_id().to_owned())
            .collect()
    } else {
        Vec::new()
    };

    let started = Instant::now();
    let transcripts = match transcribe_all(
        settings,
        &context.engines,
        context.kind == TakeKind::MultiStt,
        &take.samples,
        rule.remove_fillers,
        &services.ledger,
    ) {
        Ok(transcripts) => transcripts,
        Err(e) => {
            let transcribe_ms = millis(started);
            let saved_wav = save_recording_wav(services, take);
            let history_id = save_history_entry(
                services,
                context,
                take,
                saved_wav.as_ref(),
                Record {
                    text: "",
                    post_processed: None,
                    post_process_prompt: None,
                    post_process_requested: context.kind == TakeKind::PostProcess,
                    transcribe_ms,
                    llm_duration_ms: None,
                    candidates: Vec::new(),
                    extra_models,
                    language: None,
                    language_source: None,
                    latency_receipt: None,
                },
            );
            record_statistics(
                services,
                context,
                take,
                StatsInput {
                    status: StatisticsRunStatus::Failed,
                    words: 0,
                    transcribe_ms,
                    llm_duration_ms: None,
                    post_processing_requested: context.kind == TakeKind::PostProcess,
                    history_id,
                },
            );
            raise(
                services,
                NoticeSource::Engine,
                "engine.transcription_failed",
                format!("Transcription failed: {e}"),
            );
            return Err(e);
        }
    };
    let transcribe_ms = millis(started);
    services
        .notices
        .clear_matching(NoticeSource::Engine, Some("engine.transcription_failed"));
    services
        .notices
        .clear_matching(NoticeSource::Engine, Some("multi_stt.extra_failed"));

    // Surface all Multi-STT extra model failures as non-fatal warnings (P0-8).
    let extra_failures: Vec<String> = transcripts
        .candidates
        .iter()
        .filter_map(|c| {
            c.error
                .as_deref()
                .map(|err| format!("{}: {err}", c.model_id))
        })
        .collect();
    if !extra_failures.is_empty() {
        raise_warning(
            &services.notices,
            NoticeSource::Engine,
            "multi_stt.extra_failed",
            format!("Multi-STT model failure: {}", extra_failures.join("; ")),
            None,
        );
    }

    if cancelled() {
        record_statistics(
            services,
            context,
            take,
            StatsInput {
                status: StatisticsRunStatus::Cancelled,
                words: 0,
                transcribe_ms,
                llm_duration_ms: None,
                post_processing_requested: context.kind == TakeKind::PostProcess,
                history_id: None,
            },
        );
        return Ok(TakeOutcome::Cancelled);
    }

    let merge_started = Instant::now();
    let (merged, merge_succeeded) = if context.kind == TakeKind::MultiStt {
        merge_transcripts_with_notices(
            settings,
            services.merge.as_ref(),
            &transcripts,
            &context.cancel,
            &services.ledger,
            &services.notices,
        )
    } else {
        (transcripts.primary().to_owned(), false)
    };
    let merge_ms = merge_succeeded.then(|| millis(merge_started));

    let llm_started = Instant::now();
    let mut prompt_label: Option<String> = None;
    let mut llm_step_ms: Option<u64> = None;
    let processed = if merged.is_empty() {
        None
    } else if context.kind == TakeKind::PostProcess {
        prompt_label = selected_post_process_prompt_label(settings);
        let result = post_process_with_notices(
            settings,
            services.post_process.as_ref(),
            &merged,
            &context.cancel,
            &services.ledger,
            &services.notices,
        );
        if result.is_some() {
            llm_step_ms = Some(millis(llm_started));
        }
        result
    } else if rule.cleanup_enabled {
        if let Some(provider) = &services.cleanup {
            let (cleaned, succeeded) = clean_up(
                settings,
                provider,
                &merged,
                &context.cancel,
                &services.ledger,
                &services.notices,
            );
            if succeeded {
                llm_step_ms = Some(millis(llm_started));
                prompt_label = Some("cleanup".to_owned());
            }
            (cleaned != merged).then_some(cleaned)
        } else {
            services
                .ledger
                .record("cleanup", "cleanup enabled but no endpoint configured");
            raise_warning(
                &services.notices,
                NoticeSource::App,
                "llm.cleanup_provider_missing",
                "Automatic cleanup skipped: no cleanup LLM endpoint is configured; using raw transcript"
                    .to_owned(),
                Some("Configure a cleanup endpoint or disable automatic cleanup"),
            );
            None
        }
    } else {
        None
    };

    if prompt_label.is_none() && merge_succeeded {
        prompt_label = settings.multi_stt.merge_prompt.as_ref().map(|p| {
            if p.name.trim().is_empty() {
                p.id.clone()
            } else {
                p.name.clone()
            }
        });
    }
    let llm_duration_ms = match (merge_ms, llm_step_ms) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    if cancelled() {
        record_statistics(
            services,
            context,
            take,
            StatsInput {
                status: StatisticsRunStatus::Cancelled,
                words: 0,
                transcribe_ms,
                llm_duration_ms,
                post_processing_requested: context.kind == TakeKind::PostProcess
                    || llm_duration_ms.is_some(),
                history_id: None,
            },
        );
        return Ok(TakeOutcome::Cancelled);
    }

    let mut text = processed.clone().unwrap_or_else(|| merged.clone());
    let (resolved_lang, resolved_source) = resolve_language_intent(settings, None);
    let language_source = match (&resolved_lang, &transcripts.detected_language) {
        (Some(_), _) => resolved_source.or(Some(LanguageSource::Selected)),
        (None, Some(_)) => Some(LanguageSource::Detected),
        (None, None) => None,
    };
    let language = resolved_lang.or_else(|| transcripts.detected_language.clone());
    let words = text.split_whitespace().count();

    // Write WAV first so Recall can attach it and History can save with the
    // complete LatencyReceipt (including paste_ms) after delivery.
    let saved_wav = save_recording_wav(services, take);
    let raw_for_history = if context.kind == TakeKind::MultiStt {
        transcripts.first_heard()
    } else {
        merged.as_str()
    };
    let post_processed_for_history = processed.as_deref().or_else(|| {
        (context.kind == TakeKind::MultiStt && merge_succeeded).then_some(merged.as_str())
    });

    if text.is_empty() {
        let receipt =
            LatencyReceipt::from_timings(take.first_sample_ms, take.speech_ms, transcribe_ms, 0, 0);
        let history_id = save_history_entry(
            services,
            context,
            take,
            saved_wav.as_ref(),
            Record {
                text: raw_for_history,
                post_processed: post_processed_for_history,
                post_process_prompt: prompt_label,
                post_process_requested: context.kind == TakeKind::PostProcess || merge_succeeded,
                transcribe_ms,
                llm_duration_ms,
                candidates: transcripts.candidates.clone(),
                extra_models,
                language,
                language_source,
                latency_receipt: Some(receipt),
            },
        );
        record_statistics(
            services,
            context,
            take,
            StatsInput {
                status: StatisticsRunStatus::Empty,
                words: 0,
                transcribe_ms,
                llm_duration_ms,
                post_processing_requested: context.kind == TakeKind::PostProcess || merge_succeeded,
                history_id,
            },
        );
        return Ok(TakeOutcome::NoSpeech);
    }

    let paste_started = Instant::now();
    let mut inserted_into = None;
    let destination = if context.kind == TakeKind::Recall {
        let root = settings
            .recall
            .output_dir
            .as_ref()
            .map_or_else(|| services.app_data.join("recall"), PathBuf::from);
        match save_transcription_any(
            &root,
            &text,
            None,
            Some(context.engines.primary.model_id().to_owned()),
            None,
            &[],
            saved_wav.as_ref().map(|w| w.path.as_path()),
        ) {
            Ok(_) => Destination::Recall,
            Err(e) => {
                raise(services, NoticeSource::App, "recall.save_failed", e);
                Destination::InsertFailed
            }
        }
    } else {
        // The hook sees only text that is about to be inserted.
        if rule.insert_method != InsertMethod::None
            && rule.insert_method != InsertMethod::DirectStreaming
        {
            text = run_transcription_hook(
                &services.app_data,
                text,
                HOOK_TIMEOUT,
                &context.cancel,
                &services.ledger,
            );
        }
        if cancelled() {
            record_statistics(
                services,
                context,
                take,
                StatsInput {
                    status: StatisticsRunStatus::Cancelled,
                    words: 0,
                    transcribe_ms,
                    llm_duration_ms,
                    post_processing_requested: context.kind == TakeKind::PostProcess
                        || llm_duration_ms.is_some(),
                    history_id: None,
                },
            );
            return Ok(TakeOutcome::Cancelled);
        }
        if let Some(path) = settings.text.append_markdown_path.as_deref()
            && let Err(e) = append_to_markdown_file(Path::new(path), &text, "\n\n")
        {
            raise(services, NoticeSource::App, "markdown.append_failed", e);
        }
        if text.is_empty() || rule.insert_method == InsertMethod::None {
            Destination::Kept
        } else {
            // Focus may have moved since the recording stopped.
            let target = services.desktop.foreground_app();
            match services
                .desktop
                .insert(&text, rule.insert_method, rule.after_insert)
            {
                Ok(()) => {
                    inserted_into = target;
                    services.notices.clear(NoticeSource::Platform);
                    Destination::Inserted
                }
                Err(e) => {
                    services.notices.raise(Notice::from_error(
                        NoticeSource::Platform,
                        NoticeSeverity::Error,
                        &e,
                    ));
                    Destination::InsertFailed
                }
            }
        }
    };
    let paste_ms = millis(paste_started);

    let receipt = LatencyReceipt::from_timings(
        take.first_sample_ms,
        take.speech_ms,
        transcribe_ms,
        paste_ms,
        words,
    );
    let post_process_requested = context.kind == TakeKind::PostProcess
        || (context.kind == TakeKind::MultiStt && merge_succeeded);
    let history_id = save_history_entry(
        services,
        context,
        take,
        saved_wav.as_ref(),
        Record {
            text: raw_for_history,
            post_processed: post_processed_for_history,
            post_process_prompt: prompt_label,
            post_process_requested,
            transcribe_ms,
            llm_duration_ms,
            candidates: transcripts.candidates.clone(),
            extra_models,
            language,
            language_source,
            latency_receipt: Some(receipt),
        },
    );
    record_statistics(
        services,
        context,
        take,
        StatsInput {
            status: if words == 0 {
                StatisticsRunStatus::Empty
            } else {
                StatisticsRunStatus::Success
            },
            words,
            transcribe_ms,
            llm_duration_ms,
            post_processing_requested: post_process_requested || llm_duration_ms.is_some(),
            history_id,
        },
    );

    Ok(TakeOutcome::Delivered(Delivery {
        transcript: transcripts.primary().to_owned(),
        receipt,
        text,
        destination,
        method: rule.insert_method,
        history_id,
        app: context.app.clone(),
        inserted_into,
        after_insert: rule.after_insert,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use fs_settings::HistoryRetention;
    use fs_store::StatisticsRange;

    use super::*;
    use crate::session::testing::{FakeDesktop, FakeEngine, services};
    use crate::util::TempDir;
    use crate::validator::PromptPair;

    struct FailingLlm(&'static str);

    impl Completion for FailingLlm {
        fn complete(&self, _: &PromptPair, _: &Arc<AtomicBool>) -> Result<String, FsError> {
            Err(FsError::new("llm.http", self.0))
        }
    }

    struct StaticLlm(&'static str);

    impl Completion for StaticLlm {
        fn complete(&self, _: &PromptPair, _: &Arc<AtomicBool>) -> Result<String, FsError> {
            Ok(self.0.to_owned())
        }
    }

    struct CapturingEngine {
        id: &'static str,
        output: &'static str,
        seen: Mutex<Vec<SttOptions>>,
    }

    impl CapturingEngine {
        fn new(id: &'static str, output: &'static str) -> Self {
            Self {
                id,
                output,
                seen: Mutex::new(Vec::new()),
            }
        }
    }

    impl SttEngine for CapturingEngine {
        fn model_id(&self) -> &str {
            self.id
        }

        fn transcribe(&self, _: &[f32], options: &SttOptions) -> fs_core::Result<SttOutput> {
            self.seen.lock().unwrap().push(options.clone());
            Ok(SttOutput {
                text: self.output.to_owned(),
                ..SttOutput::default()
            })
        }
    }

    fn take() -> CapturedTake {
        CapturedTake {
            samples: vec![0.1; 16_000],
            speech_ms: 1000,
            ..CapturedTake::default()
        }
    }

    fn context(kind: TakeKind, settings: Settings, engines: Engines) -> TakeContext {
        TakeContext {
            kind,
            settings: Arc::new(settings),
            engines,
            app: None,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn retention_never_still_saves_history() {
        let dir = TempDir::new("history-never");
        let history =
            HistoryStore::open(dir.path().join("history.db"), dir.path().join("recordings"))
                .unwrap();
        let mut services = services(dir.path(), Arc::new(FakeDesktop::default()));
        services.history = Some(history.clone());
        let mut settings = Settings::default();
        settings.app.history_retention = HistoryRetention::Never;
        let engines = Engines {
            primary: Arc::new(FakeEngine("hello world")),
            extras: Vec::new(),
        };
        let context = context(TakeKind::Dictate, settings, engines);
        let TakeOutcome::Delivered(delivery) = run(&services, &context, &take()).unwrap() else {
            panic!("expected text");
        };
        assert!(delivery.history_id.is_some());
        let entries = history.get_entries(None, None).unwrap().entries;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].mode.as_deref(), Some("dictate"));
        assert!(entries[0].engine.is_some());
        assert!(entries[0].latency_receipt.is_some());
    }

    #[test]
    fn an_extra_model_is_heard_when_the_primary_is_not() {
        let dir = TempDir::new("multi-fallback");
        let services = services(dir.path(), Arc::new(FakeDesktop::default()));
        let engines = Engines {
            primary: Arc::new(FakeEngine("")),
            extras: vec![ExtraEngine {
                slot: 0,
                engine: Arc::new(FakeEngine("only the second heard this")),
            }],
        };
        let context = context(TakeKind::MultiStt, Settings::default(), engines);
        let TakeOutcome::Delivered(delivery) = run(&services, &context, &take()).unwrap() else {
            panic!("expected text");
        };
        assert!(
            delivery.text.to_lowercase().contains("second heard"),
            "{}",
            delivery.text
        );
    }

    #[test]
    fn custom_words_apply_in_single_and_multi_stt_with_punctuation_and_case() {
        let dir = TempDir::new("custom-words");
        let mut services = services(dir.path(), Arc::new(FakeDesktop::default()));
        let mut settings = Settings::default();
        settings.recognition.custom_words = vec![
            "ZeroTier".to_owned(),
            "R&D".to_owned(),
            "ChargeBee".to_owned(),
        ];

        // Single-STT: case-insensitive exact + multi-word + punctuation preservation.
        let engines = Engines {
            primary: Arc::new(FakeEngine("send zerotier, to R and D for charge bee!")),
            extras: Vec::new(),
        };
        let ctx = context(TakeKind::Dictate, settings.clone(), engines);
        let TakeOutcome::Delivered(delivery) = run(&services, &ctx, &take()).unwrap() else {
            panic!("expected text");
        };
        assert_eq!(delivery.text, "send ZeroTier, to R&D for ChargeBee!");

        // Multi-STT: merge output also receives custom-word normalization.
        services.merge = Some(Arc::new(StaticLlm("using zerotier with R and D.")));
        let multi_engines = Engines {
            primary: Arc::new(FakeEngine("using zerotier with R and D.")),
            extras: vec![ExtraEngine {
                slot: 0,
                engine: Arc::new(FakeEngine("using zerotier with R and D.")),
            }],
        };
        let ctx_multi = context(TakeKind::MultiStt, settings, multi_engines);
        let TakeOutcome::Delivered(multi_delivery) = run(&services, &ctx_multi, &take()).unwrap()
        else {
            panic!("expected text");
        };
        assert_eq!(multi_delivery.text, "using ZeroTier with R&D.");
    }

    #[test]
    fn language_policy_handles_auto_single_spoken_explicit_and_translate() {
        // Default "auto" with no spoken languages -> None.
        let mut settings = Settings::default();
        let opts = build_stt_options(&settings, None, false);
        assert_eq!(opts.language, None);
        assert!(!opts.translate_to_english);

        // "auto" with a single spoken language -> pins that language for non-LID models.
        settings.recognition.spoken_languages = vec!["fr".to_owned()];
        let (lang, src) = resolve_language_intent(&settings, None);
        assert_eq!(lang.as_deref(), Some("fr"));
        assert_eq!(src, Some(LanguageSource::Selected));

        // "auto" with 2+ spoken languages -> stays None (engine allowlist handles it).
        settings.recognition.spoken_languages = vec!["fr".to_owned(), "en".to_owned()];
        let (lang, src) = resolve_language_intent(&settings, None);
        assert_eq!(lang, None);
        assert_eq!(src, None);

        // Explicit language + translate_to_english flows to SttEngine::transcribe.
        settings.recognition.selected_language = "de".to_owned();
        settings.recognition.translate_to_english = true;
        let capturing = Arc::new(CapturingEngine::new("whisper-large-v3", "hello from de"));
        let engines = Engines {
            primary: capturing.clone(),
            extras: Vec::new(),
        };
        let dir = TempDir::new("lang-policy");
        let services = services(dir.path(), Arc::new(FakeDesktop::default()));
        let ctx = context(TakeKind::Dictate, settings, engines);
        let TakeOutcome::Delivered(_) = run(&services, &ctx, &take()).unwrap() else {
            panic!("expected delivered");
        };
        let recorded = capturing.seen.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].language.as_deref(), Some("de"));
        assert!(recorded[0].translate_to_english);
    }

    #[test]
    fn non_speech_hallucinations_filtered_without_swallowing_short_words() {
        assert_eq!(filter_non_speech_hallucination("[BLANK_AUDIO]"), "");
        assert_eq!(filter_non_speech_hallucination("  (Silence) "), "");
        assert_eq!(filter_non_speech_hallucination("... ♪"), "");
        assert_eq!(filter_non_speech_hallucination("Yes."), "Yes.");
        assert_eq!(filter_non_speech_hallucination("No"), "No");
        assert_eq!(filter_non_speech_hallucination("Ok"), "Ok");
        assert_eq!(filter_non_speech_hallucination("5"), "5");
    }

    #[test]
    fn failed_post_process_and_merge_raise_warning_notices_and_fallback_to_raw() {
        let dir = TempDir::new("llm-notices");
        let mut svc = services(dir.path(), Arc::new(FakeDesktop::default()));
        svc.post_process = Some(Arc::new(FailingLlm("502 bad gateway")));
        svc.merge = Some(Arc::new(FailingLlm("timeout")));

        let mut settings = Settings::default();
        settings.text.post_process_selected_prompt_id = Some("default_clean_punctuate".to_owned());

        // Post-processing failure falls back to raw transcript AND raises a Warning notice.
        let engines = Engines {
            primary: Arc::new(FakeEngine("raw dictated words")),
            extras: Vec::new(),
        };
        let ctx = context(TakeKind::PostProcess, settings.clone(), engines);
        let TakeOutcome::Delivered(delivery) = run(&svc, &ctx, &take()).unwrap() else {
            panic!("expected delivered fallback");
        };
        assert_eq!(delivery.text, "raw dictated words");
        let active = svc.notices.active();
        assert!(
            active.iter().any(|n| n.source == NoticeSource::App
                && n.severity == NoticeSeverity::Warning
                && n.code.as_str() == "llm.post_process_failed"),
            "{active:?}"
        );

        // Multi-STT merge failure falls back to primary transcript AND raises a Warning notice.
        let multi_engines = Engines {
            primary: Arc::new(FakeEngine("primary raw words")),
            extras: vec![ExtraEngine {
                slot: 0,
                engine: Arc::new(FakeEngine("secondary raw words")),
            }],
        };
        let ctx_multi = context(TakeKind::MultiStt, settings, multi_engines);
        let TakeOutcome::Delivered(multi_delivery) = run(&svc, &ctx_multi, &take()).unwrap() else {
            panic!("expected delivered fallback");
        };
        assert_eq!(multi_delivery.text, "primary raw words");
        let active = svc.notices.active();
        assert!(
            active.iter().any(|n| n.source == NoticeSource::App
                && n.severity == NoticeSeverity::Warning
                && n.code.as_str() == "llm.merge_failed"),
            "{active:?}"
        );

        // GPU fallback notice helper records in ledger and raises Engine warning notice.
        notify_gpu_fallback(&svc, "whisper-large", "cuda", "out of memory");
        assert!(
            svc.notices
                .active()
                .iter()
                .any(|n| n.source == NoticeSource::Engine
                    && n.severity == NoticeSeverity::Warning
                    && n.code.as_str() == "engine.gpu_fallback")
        );
    }

    #[test]
    fn rich_history_and_statistics_populate_mode_engine_prompt_extras_and_cancelled() {
        let dir = TempDir::new("rich-history");
        let history =
            HistoryStore::open(dir.path().join("history.db"), dir.path().join("recordings"))
                .unwrap();
        let mut svc = services(dir.path(), Arc::new(FakeDesktop::default()));
        svc.history = Some(history.clone());
        svc.merge = Some(Arc::new(StaticLlm("Hello merged world.")));

        let mut settings = Settings::default();
        settings.recognition.accelerator = Accelerator::Cuda;

        let engines = Engines {
            primary: Arc::new(CapturingEngine::new("whisper-large", "hello merged world")),
            extras: vec![ExtraEngine {
                slot: 0,
                engine: Arc::new(CapturingEngine::new("parakeet-tdt", "hello merged world")),
            }],
        };
        let ctx = context(TakeKind::MultiStt, settings.clone(), engines.clone());
        let TakeOutcome::Delivered(delivery) = run(&svc, &ctx, &take()).unwrap() else {
            panic!("expected delivered");
        };
        let entry = history
            .get_entry_by_id(delivery.history_id.unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(entry.mode.as_deref(), Some("multi_stt"));
        assert_eq!(entry.engine.as_deref(), Some("whisper"));
        assert_eq!(entry.extra_models, Some(vec!["parakeet-tdt".to_owned()]));
        assert_eq!(
            entry.post_process_prompt.as_deref(),
            Some("Merge and Clean")
        );
        assert!(entry.post_processing_latency_ms.is_some());
        assert!(entry.latency_receipt.is_some());

        // Statistics recorded the successful run with engine, backend, and stop-relative LLM ms.
        let now_ms = chrono::Utc::now().timestamp_millis() as f64;
        let summary = history
            .summarize_statistics(StatisticsRange {
                start_ms: 0.0,
                end_ms: now_ms + 60_000.0,
            })
            .unwrap();
        assert_eq!(summary.transcription_count, 1);
        assert_eq!(summary.by_model_backend.len(), 1);
        assert_eq!(summary.by_model_backend[0].backend, "cuda");
        assert_eq!(summary.post_processing_latency.sample_count, 1);

        // Cancelled take records a Cancelled statistics run cleanly without failing CHECKs.
        let cancel_ctx = TakeContext {
            kind: TakeKind::Dictate,
            settings: Arc::new(settings),
            engines,
            app: None,
            cancel: Arc::new(AtomicBool::new(true)),
        };
        assert_eq!(
            run(&svc, &cancel_ctx, &take()).unwrap(),
            TakeOutcome::Cancelled
        );
    }
}
