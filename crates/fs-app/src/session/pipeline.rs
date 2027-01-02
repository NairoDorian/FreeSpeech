//! One take, from captured audio to delivered text:
//! speech gate → recognizers → text filters → merge → cleanup or
//! post-processing → History → user hook → Recall / Markdown / insertion.
//!
//! Every language-model step is optional and falls back to what was said.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fs_core::{
    FailureLedger, FsError, LatencyReceipt, Notice, NoticeSeverity, NoticeSource,
    OutputLanguageEvidence, SttEngine, SttOptions, SttOutput, apply_chinese_script,
    drop_vocabulary_echo, identity, normalize_transcription_output, remove_filler_words,
};
use fs_settings::{AfterInsert, InsertMethod, Settings};
use fs_store::{
    HistoryStore, LanguageSource, MultiSttCandidate, NewHistoryEntry, NewStatisticsRun,
    StatisticsRunOrigin, StatisticsRunStatus, append_to_markdown_file, save_transcription_any,
};
use log::{error, warn};

use super::{CapturedTake, Desktop};
use crate::coordinator::TakeKind;
use crate::hook::{HOOK_TIMEOUT, run_transcription_hook};
use crate::llm::Completion;
use crate::notices::NoticeManager;
use crate::validator::{
    accept_or_fallback, build_cleanup_request, build_merge_request, clean_llm_output,
};

/// Takes with less speech than this never reach a recognizer: models invent
/// text from silence, and it would be typed into the user's document.
pub const MIN_SPEECH_MS_TO_TRANSCRIBE: u64 = 200;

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

fn stt_options(settings: &Settings, slot: &Slot<'_>) -> SttOptions {
    let language = slot
        .language
        .unwrap_or(settings.recognition.selected_language.as_str());
    SttOptions {
        language: (!language.is_empty() && language != "auto").then(|| language.to_owned()),
        translate_to_english: slot.translate,
        custom_words: settings.recognition.custom_words.clone(),
    }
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
    let text = remove_filler_words(&text, &evidence, &None, remove_fillers);
    let text = normalize_transcription_output(&text);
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
        candidates.push(MultiSttCandidate {
            model_id: primary.model_id,
            engine: None,
            text: primary_text,
            latency_ms: Some(primary.latency_ms as f64),
            error: None,
            selected: true,
        });
    }
    for (slot, heard) in others {
        let Some(heard) = heard else {
            ledger.record("multi-stt", format!("model {} panicked", slot + 2));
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
        candidates.push(MultiSttCandidate {
            model_id: heard.model_id,
            engine: None,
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
    // The primary can be empty while another model heard the words.
    let fallback = transcripts.first_heard();
    let has_others = transcripts.texts.iter().skip(1).any(|t| !t.is_empty());
    let Some(merge) = merge.filter(|_| has_others) else {
        return fallback.to_owned();
    };
    let candidates: Vec<&str> = transcripts.texts.iter().map(String::as_str).collect();
    let vocabulary = &settings.recognition.custom_words;
    let template = settings
        .multi_stt
        .merge_prompt
        .as_ref()
        .map(|p| p.prompt.as_str());
    let prompt = build_merge_request(&candidates, vocabulary, template);
    accept_or_fallback(
        merge.complete(&prompt, cancel),
        fallback,
        &candidates,
        vocabulary,
        "merge",
        ledger,
    )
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
    let provider = provider?;
    let selected = settings.text.post_process_selected_prompt_id.as_deref()?;
    let prompt = settings
        .text
        .post_process_prompts
        .iter()
        .find(|p| p.id == selected)?;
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
                None
            } else {
                Some(cleaned)
            }
        }
        Err(e) => {
            ledger.record("post-process", &e);
            None
        }
    }
}

/// Automatic cleanup, held to the validator: it may tidy, not rewrite.
fn clean_up(
    settings: &Settings,
    provider: &Arc<dyn Completion>,
    text: &str,
    cancel: &Arc<AtomicBool>,
    ledger: &FailureLedger,
) -> String {
    let vocabulary = &settings.recognition.custom_words;
    let request = build_cleanup_request(text, vocabulary, Some(&settings.text.cleanup_prompt));
    accept_or_fallback(
        provider.complete(&request, cancel),
        text,
        &[text],
        vocabulary,
        "cleanup",
        ledger,
    )
}

fn raise(services: &Services, source: NoticeSource, code: &'static str, message: String) {
    services.notices.raise(Notice::new(
        source,
        Cow::Borrowed(code),
        NoticeSeverity::Error,
        message,
    ));
}

/// What one take wrote to History.
struct Record<'a> {
    text: &'a str,
    post_processed: Option<&'a str>,
    post_process_requested: bool,
    transcribe_ms: u64,
    post_process_ms: Option<u64>,
    candidates: Vec<MultiSttCandidate>,
    language: Option<String>,
    language_source: Option<LanguageSource>,
}

/// Writes the recording and its History row. Failures are reported, never
/// fatal: delivering the text matters more.
fn save_history(
    services: &Services,
    context: &TakeContext,
    take: &CapturedTake,
    record: Record<'_>,
) -> (Option<i32>, Option<PathBuf>) {
    let Some(history) = &services.history else {
        return (None, None);
    };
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
        return (None, None);
    }
    let entry = NewHistoryEntry {
        file_name,
        transcription_text: record.text.to_owned(),
        post_processed_text: record.post_processed.map(str::to_owned),
        post_process_requested: record.post_process_requested,
        model_id: Some(context.engines.primary.model_id().to_owned()),
        audio_duration_ms: Some(audio_ms(take) as f64),
        speech_duration_ms: Some(take.speech_ms as f64),
        sample_rate_hz: i32::try_from(sample_rate).ok(),
        word_count: i32::try_from(record.text.split_whitespace().count()).ok(),
        transcription_latency_ms: Some(record.transcribe_ms as f64),
        post_processing_latency_ms: record.post_process_ms.map(|ms| ms as f64),
        multi_stt_candidates: (!record.candidates.is_empty()).then_some(record.candidates),
        language: record.language,
        language_source: record.language_source,
        ..NewHistoryEntry::default()
    };
    let id = match history.save_entry(&entry) {
        Ok(saved) => Some(saved.id),
        Err(e) => {
            error!("Could not write the History row: {e}");
            services.ledger.record("history", &e);
            None
        }
    };
    (id, Some(path))
}

fn audio_ms(take: &CapturedTake) -> u64 {
    take.samples.len() as u64 * 1000 / u64::from(fs_audio::WHISPER_SAMPLE_RATE)
}

fn record_statistics(
    services: &Services,
    context: &TakeContext,
    take: &CapturedTake,
    status: StatisticsRunStatus,
    words: usize,
    transcribe_ms: u64,
    history_id: Option<i32>,
) {
    let Some(history) = &services.history else {
        return;
    };
    let completed = chrono::Utc::now().timestamp_millis();
    let audio = i64::try_from(audio_ms(take)).unwrap_or(i64::MAX);
    // The store refuses a latency sample on a run that did not succeed.
    let latency = i64::try_from(transcribe_ms)
        .ok()
        .filter(|_| status == StatisticsRunStatus::Success);
    let run = NewStatisticsRun {
        started_at_ms: completed.saturating_sub(audio),
        completed_at_ms: completed,
        status,
        origin: StatisticsRunOrigin::Normal,
        model_id: Some(context.engines.primary.model_id().to_owned()),
        engine: None,
        backend: None,
        audio_duration_ms: Some(audio),
        sample_rate_hz: Some(i64::from(fs_audio::WHISPER_SAMPLE_RATE)),
        word_count: i64::try_from(words).ok(),
        transcription_latency_ms: latency,
        post_processing_latency_ms: None,
        post_processing_requested: context.kind == TakeKind::PostProcess,
        measurement_version: 1,
        word_count_version: 1,
        source_history_id: history_id.map(i64::from),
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
        return Ok(TakeOutcome::NoSpeech);
    }
    let settings = &context.settings;
    let rule = settings.resolve_text_for_app(context.app.as_deref());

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
            let (history_id, _) = save_history(
                services,
                context,
                take,
                Record {
                    text: "",
                    post_processed: None,
                    post_process_requested: context.kind == TakeKind::PostProcess,
                    transcribe_ms,
                    post_process_ms: None,
                    candidates: Vec::new(),
                    language: None,
                    language_source: None,
                },
            );
            record_statistics(
                services,
                context,
                take,
                StatisticsRunStatus::Failed,
                0,
                transcribe_ms,
                history_id,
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
    services.notices.clear(NoticeSource::Engine);
    if cancelled() {
        return Ok(TakeOutcome::Cancelled);
    }

    let merged = if context.kind == TakeKind::MultiStt {
        merge_transcripts(
            settings,
            services.merge.as_ref(),
            &transcripts,
            &context.cancel,
            &services.ledger,
        )
    } else {
        transcripts.primary().to_owned()
    };

    let llm_started = Instant::now();
    let processed = if merged.is_empty() {
        None
    } else if context.kind == TakeKind::PostProcess {
        post_process(
            settings,
            services.post_process.as_ref(),
            &merged,
            &context.cancel,
            &services.ledger,
        )
    } else if rule.cleanup_enabled
        && let Some(provider) = &services.cleanup
    {
        let cleaned = clean_up(
            settings,
            provider,
            &merged,
            &context.cancel,
            &services.ledger,
        );
        (cleaned != merged).then_some(cleaned)
    } else {
        None
    };
    let post_process_ms = processed.is_some().then(|| millis(llm_started));
    if cancelled() {
        return Ok(TakeOutcome::Cancelled);
    }
    let mut text = processed.clone().unwrap_or_else(|| merged.clone());

    let selected = (settings.recognition.selected_language != "auto")
        .then(|| settings.recognition.selected_language.clone());
    let language_source = match (&selected, &transcripts.detected_language) {
        (Some(_), _) => Some(LanguageSource::Selected),
        (None, Some(_)) => Some(LanguageSource::Detected),
        (None, None) => None,
    };
    let language = selected.or_else(|| transcripts.detected_language.clone());
    let words = text.split_whitespace().count();
    let (history_id, recording) = save_history(
        services,
        context,
        take,
        Record {
            text: &merged,
            post_processed: processed.as_deref(),
            post_process_requested: context.kind == TakeKind::PostProcess,
            transcribe_ms,
            post_process_ms,
            candidates: transcripts.candidates.clone(),
            language,
            language_source,
        },
    );
    record_statistics(
        services,
        context,
        take,
        if text.is_empty() {
            StatisticsRunStatus::Empty
        } else {
            StatisticsRunStatus::Success
        },
        words,
        transcribe_ms,
        history_id,
    );
    if text.is_empty() {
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
            recording.as_deref(),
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

    Ok(TakeOutcome::Delivered(Delivery {
        transcript: transcripts.primary().to_owned(),
        receipt: LatencyReceipt::from_timings(
            take.first_sample_ms,
            take.speech_ms,
            transcribe_ms,
            millis(paste_started),
            words,
        ),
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
    use fs_settings::HistoryRetention;

    use super::*;
    use crate::session::testing::{FakeDesktop, FakeEngine, services};
    use crate::util::TempDir;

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
        assert_eq!(history.get_entries(None, None).unwrap().entries.len(), 1);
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
}
