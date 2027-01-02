//! `daemon`: dictation without a window. One thread owns the [`AppRuntime`] and
//! is fed by a single channel: global hotkeys, later launches, the door, the
//! signal handler and the worker that processes a take.
//!
//! Threads besides the audio, paste and door threads their crates start: two
//! forwarders (hotkeys, later launches), one signal thread and one worker per
//! take. The loop wakes once a second when idle, and ten times a second only
//! while a door dictation waits for the speaker to stop.

use std::io::{self, IsTerminal as _, Write as _};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use fs_app::coordinator::{InputEdge, Stage, TakeKind};
use fs_app::door::{DoorBackend, DoorGrants, DoorServer, DoorVerb};
use fs_app::llm::{
    Completion, LlamaSupervisor, LlmClient, LlmEndpoint, NoSpawnHook, ProviderCompletion, SpawnHook,
};
use fs_app::notices::NoticeManager;
use fs_app::session::pipeline::{
    Engines, ExtraEngine, MIN_SPEECH_MS_TO_TRANSCRIBE, Services, TakeOutcome, transcribe_all,
};
use fs_app::session::{AppRuntime, Desktop, PendingTake, RecorderCapture, RuntimeEvent};
use fs_core::{FailureLedger, FsError, identity};
use fs_platform::hotkey::{HotkeyActionEvent, HotkeyService, binding};
use fs_platform::job_object::ProcessJob;
use fs_platform::paste::{
    ClipboardHandling, PasteMethod, PasteOptions, PasteOutcome, PasteRequest, PasteWorker,
};
use fs_platform::single_instance::{Launch, LaunchCommand, acquire_or_forward};
use fs_settings::{AfterInsert, InsertMethod, LlamaSettings, Settings};
use fs_store::{HistoryStore, StatisticsRange};
use log::{info, warn};
use serde_json::{Value, json};

use crate::commands::{model_rows, print_line, read_audio};
use crate::engine_adapter::{
    Profile, load_engine, load_settings_readonly, recorder, resolve_model, with_language,
};

const IDLE_TICK: Duration = Duration::from_secs(1);
const LISTENING_TICK: Duration = Duration::from_millis(100);
/// Silence after speech that ends a door dictation.
const END_OF_SPEECH_MS: u64 = 1_500;
/// How long shutdown waits for a take that is still being processed.
const DRAIN_LIMIT: Duration = Duration::from_secs(10);
/// Windows gives ~5 s after `CTRL_CLOSE_EVENT` before terminating the process.
const CONSOLE_CLOSE_DRAIN_LIMIT: Duration = Duration::from_secs(4);

#[derive(Debug, Default)]
pub struct Options {
    pub model: Option<String>,
    pub language: Option<String>,
}

type Reply = mpsc::Sender<Result<Value, FsError>>;

enum Event {
    Hotkey(HotkeyActionEvent),
    Launch(LaunchCommand),
    Door { verb: DoorVerb, reply: Reply },
    Processed(Result<TakeOutcome, FsError>),
    Shutdown(&'static str),
}

// ---------------------------------------------------------------------------
// Desktop
// ---------------------------------------------------------------------------

fn paste_options(
    method: InsertMethod,
    after: AfterInsert,
    delay_before: Duration,
    delay_after: Duration,
) -> PasteOptions {
    let (method, clipboard_handling) = match method {
        InsertMethod::PasteRestore => (PasteMethod::CtrlV, ClipboardHandling::DontModify),
        InsertMethod::PasteKeep => (PasteMethod::CtrlV, ClipboardHandling::CopyToClipboard),
        // The daemon inserts the finished text only, so streaming types it whole.
        InsertMethod::Type | InsertMethod::DirectStreaming => {
            (PasteMethod::Direct, ClipboardHandling::DontModify)
        }
        InsertMethod::None => (PasteMethod::None, ClipboardHandling::DontModify),
    };
    PasteOptions {
        method,
        clipboard_handling,
        delay_before,
        delay_after,
        append_trailing_space: after == AfterInsert::Space,
        append_trailing_newline: after == AfterInsert::Newline,
        auto_submit: after == AfterInsert::Enter,
        ..PasteOptions::default()
    }
}

fn paste_result(outcome: PasteOutcome) -> Result<(), FsError> {
    let (code, message) = match outcome {
        PasteOutcome::Pasted { .. } | PasteOutcome::CopiedToClipboard | PasteOutcome::Skipped => {
            return Ok(());
        }
        PasteOutcome::ElevatedTargetFallbackToClipboard => (
            "platform.elevated",
            "the focused window runs as administrator; the text is on the clipboard".to_owned(),
        ),
        PasteOutcome::ElevatedTarget => (
            "platform.elevated",
            "the focused window runs as administrator; nothing was typed".to_owned(),
        ),
        PasteOutcome::CorrectionFallbackToClipboard => (
            "platform.correction",
            "the text could not be replaced; the correction is on the clipboard".to_owned(),
        ),
        PasteOutcome::ModifiersHeld => (
            "platform.modifiers",
            "a modifier key is held down; nothing was typed".to_owned(),
        ),
        PasteOutcome::Failed(reason) => ("platform.paste", reason),
    };
    Err(FsError::new(code, message))
}

struct PasteDesktop {
    worker: PasteWorker,
    delay_before: Duration,
    delay_after: Duration,
}

impl Desktop for PasteDesktop {
    fn foreground_app(&self) -> Option<String> {
        fs_platform::paste::foreground_app_name()
    }

    fn insert(&self, text: &str, method: InsertMethod, after: AfterInsert) -> Result<(), FsError> {
        let options = paste_options(method, after, self.delay_before, self.delay_after);
        let request = PasteRequest {
            text: text.to_owned(),
            options,
        };
        paste_result(self.worker.submit(request).wait())
    }

    fn replace(
        &self,
        previous: &str,
        text: &str,
        _method: InsertMethod,
        after: AfterInsert,
    ) -> Result<(), FsError> {
        let trailer = usize::from(matches!(after, AfterInsert::Space | AfterInsert::Newline));
        let erase = previous.chars().count() + trailer;
        paste_result(self.worker.fix_last_take_replace(erase, text).wait())
    }
}

// ---------------------------------------------------------------------------
// Services
// ---------------------------------------------------------------------------

/// Ties a spawned `llama-server` to this process's lifetime.
struct JobHook(ProcessJob);

impl SpawnHook for JobHook {
    fn spawned(&self, child: &Child) {
        if let Err(error) = self.0.assign_child(child) {
            warn!("llama-server may outlive the daemon: {error:#}");
        }
    }
}

fn llama_supervisor() -> Arc<LlamaSupervisor> {
    let hook: Box<dyn SpawnHook> = match ProcessJob::new() {
        Ok(job) => Box::new(JobHook(job)),
        Err(error) => {
            warn!("No job object for child processes: {error:#}");
            Box::new(NoSpawnHook)
        }
    };
    Arc::new(LlamaSupervisor::new(hook))
}

fn completion(
    endpoint: Option<LlmEndpoint>,
    llama: &Arc<LlamaSupervisor>,
    settings: &LlamaSettings,
) -> Option<Arc<dyn Completion>> {
    endpoint.map(|endpoint| {
        Arc::new(ProviderCompletion {
            client: LlmClient::new(),
            endpoint,
            llama: Some((Arc::clone(llama), settings.clone())),
        }) as Arc<dyn Completion>
    })
}

fn services(profile: &Profile, ledger: Arc<FailureLedger>) -> Result<Services> {
    let settings = &profile.settings;
    let text = &settings.text;
    let llama = llama_supervisor();
    let notices = Arc::new(NoticeManager::new());
    notices.subscribe(|update| {
        if let Some(notice) = &update.raised {
            warn!("{}: {}", notice.code.as_str(), notice.message);
            if let Some(remedy) = &notice.remedy {
                warn!("hint: {remedy}");
            }
        }
    });
    let history = HistoryStore::open(profile.paths.history_db(), profile.paths.recordings())
        .inspect_err(|error| warn!("History is unavailable: {error}"))
        .ok();
    let desktop = PasteDesktop {
        worker: PasteWorker::start().context("cannot start the paste worker")?,
        delay_before: Duration::from_millis(u64::from(text.paste_delay_ms)),
        delay_after: Duration::from_millis(u64::from(text.paste_delay_after_ms)),
    };
    let post_process = completion(
        LlmEndpoint::from_text_settings(text),
        &llama,
        &settings.llama,
    );
    Ok(Services {
        desktop: Arc::new(desktop),
        cleanup: completion(LlmEndpoint::for_cleanup(text), &llama, &settings.llama),
        merge: post_process.clone(),
        post_process,
        history,
        app_data: profile.paths.data.clone(),
        notices,
        ledger,
    })
}

/// The primary model, and the Multi-STT extras when that mode is on. An extra
/// that fails to load costs only its opinion.
fn load_engines(
    settings: &Settings,
    requested: Option<&str>,
    models_dir: &Path,
    ledger: &Arc<FailureLedger>,
) -> Result<Engines> {
    let model = resolve_model(requested, settings, models_dir)?;
    let primary = load_engine(settings, &model, ledger)?;
    info!("Model {} ready on {}", model.id, primary.backend_used());
    let mut extras = Vec::new();
    if settings.multi_stt.enabled {
        for (slot, extra) in settings.multi_stt.extra_models.iter().enumerate() {
            let Some(id) = extra.model_id.as_deref().filter(|id| !id.trim().is_empty()) else {
                continue;
            };
            let loaded = resolve_model(Some(id), settings, models_dir)
                .and_then(|model| load_engine(settings, &model, ledger));
            match loaded {
                Ok(engine) => extras.push(ExtraEngine {
                    slot,
                    engine: Arc::new(engine),
                }),
                Err(error) => warn!("Model {}: {error:#}", slot + 2),
            }
        }
    }
    Ok(Engines {
        primary: Arc::new(primary),
        extras,
    })
}

// ---------------------------------------------------------------------------
// Door
// ---------------------------------------------------------------------------

fn stopping() -> FsError {
    FsError::new("daemon.stopping", "the daemon is shutting down")
}

fn not_recording() -> FsError {
    FsError::new(
        "door.not_recording",
        "no recording started through the door is running",
    )
}

fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_millis() as f64)
}

fn json_value(value: impl serde::Serialize) -> Result<Value, FsError> {
    serde_json::to_value(value).map_err(|e| FsError::new("daemon.encode", e.to_string()))
}

/// The door's answer for a finished take.
fn door_result(result: &Result<TakeOutcome, FsError>) -> Result<Value, FsError> {
    match result {
        Ok(TakeOutcome::Delivered(delivery)) => Ok(json!({
            "text": delivery.text,
            "history_id": delivery.history_id,
            "receipt": delivery.receipt,
        })),
        Ok(TakeOutcome::NoSpeech) => Ok(json!({ "text": "" })),
        Ok(TakeOutcome::Cancelled) => Err(FsError::new(
            "door.cancelled",
            "the recording was cancelled",
        )),
        Err(e) => Err(FsError::new(e.code().to_owned(), e.message().to_owned())),
    }
}

/// `settings` for a take whose text goes back over the door: nothing is typed
/// or pasted, whatever the per-application rules say.
fn return_only(settings: &Settings) -> Settings {
    let mut quiet = settings.clone();
    quiet.text.insert_method = InsertMethod::None;
    quiet.apps.clear();
    quiet
}

struct Door {
    events: mpsc::Sender<Event>,
    services: Arc<Services>,
    engines: Engines,
    settings: Arc<Settings>,
    settings_path: PathBuf,
    models_dir: PathBuf,
}

impl Door {
    /// Hands a request to the runtime thread and waits for its answer.
    fn ask(&self, verb: &DoorVerb) -> Result<Value, FsError> {
        let (reply, answer) = mpsc::channel();
        self.events
            .send(Event::Door {
                verb: verb.clone(),
                reply,
            })
            .map_err(|_| stopping())?;
        answer.recv().map_err(|_| stopping())?
    }

    fn history(&self) -> Result<&HistoryStore, FsError> {
        self.services
            .history
            .as_ref()
            .ok_or_else(|| FsError::new("history.unavailable", "History is unavailable"))
    }

    fn transcribe_file(&self, path: &Path, language: Option<&str>) -> Result<Value, FsError> {
        let samples = read_audio(path).map_err(|e| FsError::new("door.audio", format!("{e:#}")))?;
        let settings = with_language((*self.settings).clone(), language);
        let transcripts = transcribe_all(
            &settings,
            &self.engines,
            false,
            &samples,
            settings.text.remove_fillers,
            &self.services.ledger,
        )?;
        Ok(json!({
            "text": transcripts.primary(),
            "language": transcripts.detected_language,
        }))
    }
}

impl DoorBackend for Door {
    fn grants(&self) -> DoorGrants {
        // Read each time without writing `.corrupt.*` copies, so revoking access takes effect at once.
        let loaded = load_settings_readonly(&self.settings_path);
        if loaded.read_failed || loaded.was_corrupt {
            DoorGrants::default()
        } else {
            DoorGrants::from_settings(&loaded.settings)
        }
    }

    fn set_mic_indicator(&self, on: bool) -> Result<(), FsError> {
        let mut stderr = io::stderr();
        // A headless process can only show the indicator on a terminal.
        if on && !stderr.is_terminal() {
            return Err(FsError::new(
                "door.no_indicator",
                "the daemon has no terminal to show that the microphone is on",
            )
            .with_remedy("Run the daemon in a terminal"));
        }
        let state = if on { "ON" } else { "off" };
        writeln!(stderr, "* Microphone {state} (requested over the door)")
            .map_err(|e| FsError::from_io("door.no_indicator", "cannot show the indicator", e))
    }

    fn perform(&self, verb: &DoorVerb) -> Result<Value, FsError> {
        match verb {
            DoorVerb::Ping => Ok(json!({})),
            DoorVerb::Status
            | DoorVerb::Explain
            | DoorVerb::DictateOnce { .. }
            | DoorVerb::DictateStart { .. }
            | DoorVerb::DictateStop
            | DoorVerb::DictateCancel => self.ask(verb),
            DoorVerb::ListModels => json_value(model_rows(&self.models_dir, false)),
            DoorVerb::ReadHistory { query, limit } => {
                match query.as_deref().filter(|q| !q.trim().is_empty()) {
                    Some(query) => json_value(self.history()?.search_entries(query, *limit)?),
                    None => json_value(self.history()?.get_entries(None, Some(*limit))?.entries),
                }
            }
            DoorVerb::Stats { days } => {
                let end_ms = unix_ms();
                let start_ms = (end_ms - f64::from(*days) * 86_400_000.0).max(0.0);
                let range = StatisticsRange { start_ms, end_ms };
                json_value(self.history()?.summarize_statistics(range)?)
            }
            DoorVerb::TranscribeFile { path, language } => {
                self.transcribe_file(Path::new(path), language.as_deref())
            }
            DoorVerb::ModelSelect { .. } | DoorVerb::Speak { .. } | DoorVerb::StopSpeaking => {
                Err(FsError::new(
                    "door.unsupported",
                    "the headless daemon does not support this request",
                ))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Speech watch
// ---------------------------------------------------------------------------

/// What the recorder last reported about speech. Written from the audio thread,
/// so it is atomics only.
struct SpeechWatch {
    epoch: Instant,
    speaking: AtomicBool,
    speech_ms: AtomicU64,
    reported_ms: AtomicU64,
}

impl SpeechWatch {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            speaking: AtomicBool::new(false),
            speech_ms: AtomicU64::new(0),
            reported_ms: AtomicU64::new(0),
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn record(&self, speaking: bool, speech_ms: u64, now_ms: u64) {
        self.speech_ms.store(speech_ms, Ordering::Relaxed);
        self.reported_ms.store(now_ms, Ordering::Relaxed);
        self.speaking.store(speaking, Ordering::Release);
    }

    fn reset(&self) {
        self.record(false, 0, 0);
    }

    /// Whether enough was said and it has been quiet since.
    fn speaker_stopped(&self, now_ms: u64) -> bool {
        !self.speaking.load(Ordering::Acquire)
            && self.speech_ms.load(Ordering::Relaxed) >= MIN_SPEECH_MS_TO_TRANSCRIBE
            && now_ms.saturating_sub(self.reported_ms.load(Ordering::Relaxed)) >= END_OF_SPEECH_MS
    }
}

// ---------------------------------------------------------------------------
// The runtime thread
// ---------------------------------------------------------------------------

/// A recording the door started.
struct DoorTake {
    /// Who waits for the text. `None` for a started session nobody has
    /// stopped yet.
    reply: Option<Reply>,
    /// When a one-shot dictation ends even if the speaker does not.
    auto_stop: Option<Instant>,
}

struct Daemon {
    runtime: AppRuntime,
    hotkeys: HotkeyService,
    events: mpsc::Sender<Event>,
    watch: Arc<SpeechWatch>,
    model: String,
    cancel_bound: bool,
    door_take: Option<DoorTake>,
    /// Who waits for the take a worker is processing.
    processing_reply: Option<Reply>,
}

impl Daemon {
    fn edge(&self, kind: TakeKind, pressed: bool) -> InputEdge {
        let settings = self.runtime.settings();
        let mode = settings.input.activation;
        let hold = Duration::from_millis(u64::from(settings.advanced.hold_threshold_ms));
        if pressed {
            InputEdge::press(kind, mode, hold)
        } else {
            InputEdge::release(kind, mode, hold)
        }
    }

    fn input(&mut self, edge: InputEdge) {
        if let Some(event) = self.runtime.handle_input(edge, Instant::now()) {
            self.on_runtime(event);
        }
    }

    fn cancel(&mut self) {
        if let Some(event) = self.runtime.cancel() {
            self.on_runtime(event);
        }
    }

    fn on_runtime(&mut self, event: RuntimeEvent) {
        match event {
            RuntimeEvent::Recording(kind) => info!("Recording ({kind:?})"),
            RuntimeEvent::Process(pending) => self.process(*pending),
            RuntimeEvent::Cancelled(kind) => {
                info!("Cancelled ({kind:?})");
                self.fail_door_take("door.cancelled", "the recording was cancelled");
            }
            RuntimeEvent::Refused(kind, owner) => {
                warn!("{kind:?} refused: the microphone belongs to {owner:?}");
                self.fail_door_take("door.busy", "the microphone is in use");
            }
            RuntimeEvent::StartFailed(kind) => {
                warn!("Could not start recording ({kind:?})");
                self.fail_door_take("door.start_failed", "the recording could not start");
            }
        }
    }

    fn fail_door_take(&mut self, code: &'static str, message: &'static str) {
        if let Some(reply) = self.door_take.take().and_then(|take| take.reply) {
            let _ = reply.send(Err(FsError::new(code, message)));
        }
    }

    /// Runs a stopped take on its own thread, so hotkeys stay responsive.
    fn process(&mut self, mut pending: PendingTake) {
        if let Some(take) = self.door_take.take() {
            pending.context.settings = Arc::new(return_only(&pending.context.settings));
            self.processing_reply = take.reply;
        }
        info!("Processing");
        let services = Arc::clone(self.runtime.services());
        let events = self.events.clone();
        let spawned = thread::Builder::new()
            .name("cli-take".to_owned())
            .spawn(move || {
                // A panic must still report, or the daemon never records again.
                let result = panic::catch_unwind(AssertUnwindSafe(|| pending.run(&services)))
                    .unwrap_or_else(|_| {
                        Err(FsError::new("daemon.take_panic", "processing failed"))
                    });
                let _ = events.send(Event::Processed(result));
            });
        if let Err(error) = spawned {
            warn!("Could not start a worker: {error}");
            let failed = Err(FsError::new("daemon.worker", "no worker thread"));
            let _ = self.events.send(Event::Processed(failed));
        }
    }

    fn processed(&mut self, result: &Result<TakeOutcome, FsError>) {
        match result {
            Ok(TakeOutcome::Delivered(delivery)) => info!(
                "Delivered {} characters ({:?}, {} ms)",
                delivery.text.chars().count(),
                delivery.destination,
                delivery.receipt.transcribe_ms
            ),
            Ok(outcome) => info!("{outcome:?}"),
            Err(error) => warn!("Take failed: {error}"),
        }
        if let Some(reply) = self.processing_reply.take() {
            let _ = reply.send(door_result(result));
        }
        if let Some(event) = self.runtime.finish_take(result, Instant::now()) {
            self.on_runtime(event);
        }
    }

    fn hotkey(&mut self, event: &HotkeyActionEvent) {
        let kind = match event.binding_id.as_str() {
            binding::CANCEL => {
                if event.pressed {
                    self.cancel();
                }
                return;
            }
            binding::TRANSCRIBE => TakeKind::Dictate,
            binding::TRANSCRIBE_WITH_POST_PROCESS => TakeKind::PostProcess,
            binding::MULTI_STT_TRANSCRIBE => TakeKind::MultiStt,
            _ => return,
        };
        self.trigger(self.edge(kind, event.pressed));
    }

    /// A dictation edge from the user. A door recording is not theirs to stop
    /// by accident; the cancel key still ends it.
    fn trigger(&mut self, edge: InputEdge) {
        if self.door_take.is_some() {
            if edge.pressed {
                warn!("Ignored: a recording requested over the door is running");
            }
            return;
        }
        self.input(edge);
    }

    fn launch(&mut self, command: LaunchCommand) {
        match command {
            LaunchCommand::Toggle => self.trigger(InputEdge::external(TakeKind::Dictate)),
            LaunchCommand::TogglePostProcess => {
                self.trigger(InputEdge::external(TakeKind::PostProcess));
            }
            LaunchCommand::Cancel => self.cancel(),
            LaunchCommand::OpenSettings => info!("The daemon has no settings window"),
            LaunchCommand::TranscribeFile(path) => self.transcribe_file(path),
        }
    }

    fn transcribe_file(&self, path: PathBuf) {
        let Some(engines) = self.runtime.engines().cloned() else {
            return;
        };
        let settings = Arc::clone(self.runtime.settings());
        let ledger = Arc::clone(&self.runtime.services().ledger);
        let spawned = thread::Builder::new()
            .name("cli-file".to_owned())
            .spawn(move || {
                let heard = read_audio(&path).and_then(|samples| {
                    Ok(transcribe_all(
                        &settings,
                        &engines,
                        false,
                        &samples,
                        settings.text.remove_fillers,
                        &ledger,
                    )?)
                });
                match heard {
                    Ok(transcripts) => print_line(transcripts.primary()),
                    Err(error) => warn!("{}: {error:#}", path.display()),
                }
            });
        if let Err(error) = spawned {
            warn!("Could not transcribe the file: {error}");
        }
    }

    fn status(&self) -> Value {
        let stage = match self.runtime.stage() {
            Stage::Idle => "idle",
            Stage::Recording(_) => "recording",
            Stage::Processing(_) => "processing",
        };
        json!({
            "name": identity::NAME,
            "version": env!("CARGO_PKG_VERSION"),
            "headless": true,
            "stage": stage,
            "model": self.model,
            "hotkeys": format!("{:?}", self.hotkeys.backend()),
        })
    }

    fn door(&mut self, verb: DoorVerb, reply: Reply) {
        let answer = match verb {
            DoorVerb::Status => Ok(self.status()),
            DoorVerb::Explain => json_value(self.runtime.services().notices.active())
                .map(|notices| json!({ "status": self.status(), "notices": notices })),
            DoorVerb::DictateOnce { max_duration_ms } => {
                let limit = Duration::from_millis(
                    max_duration_ms.unwrap_or(fs_app::door::DEFAULT_DICTATION_MS),
                );
                return self.door_record(Some(limit), reply);
            }
            DoorVerb::DictateStart { .. } => return self.door_record(None, reply),
            DoorVerb::DictateStop => return self.door_stop(reply),
            DoorVerb::DictateCancel => {
                // Never cancels a take the user started.
                if self.door_take.is_some() || self.processing_reply.is_some() {
                    self.cancel();
                    Ok(json!({ "cancelled": true }))
                } else {
                    Err(not_recording())
                }
            }
            _ => Err(FsError::new("door.unsupported", "unsupported request")),
        };
        let _ = reply.send(answer);
    }

    fn door_record(&mut self, once: Option<Duration>, reply: Reply) {
        if self.runtime.stage() != Stage::Idle {
            let busy = FsError::new("door.busy", "a recording is already running");
            let _ = reply.send(Err(busy));
            return;
        }
        self.watch.reset();
        let now = Instant::now();
        let event = self
            .runtime
            .handle_input(InputEdge::external(TakeKind::Dictate), now);
        if !matches!(event, Some(RuntimeEvent::Recording(_))) {
            let failed = FsError::new("door.start_failed", "the recording could not start");
            let _ = reply.send(Err(failed));
        } else if let Some(limit) = once {
            self.door_take = Some(DoorTake {
                reply: Some(reply),
                auto_stop: Some(now + limit),
            });
        } else {
            self.door_take = Some(DoorTake {
                reply: None,
                auto_stop: None,
            });
            let _ = reply.send(Ok(json!({ "recording": true })));
        }
        if let Some(event) = event {
            self.on_runtime(event);
        }
    }

    fn door_stop(&mut self, reply: Reply) {
        let Some(take) = &mut self.door_take else {
            let _ = reply.send(Err(not_recording()));
            return;
        };
        if take.reply.is_none() {
            take.reply = Some(reply);
        } else {
            // A one-shot dictation: its own caller gets the text.
            let _ = reply.send(Ok(json!({ "stopped": true })));
        }
        self.stop_door_take();
    }

    fn stop_door_take(&mut self) {
        if let Some(take) = &mut self.door_take {
            take.auto_stop = None;
        }
        self.input(InputEdge::external(TakeKind::Dictate));
    }

    /// Ends a one-shot dictation when the speaker or the time is done.
    fn check_door_dictation(&mut self) {
        let Some(limit) = self.door_take.as_ref().and_then(|take| take.auto_stop) else {
            return;
        };
        if Instant::now() >= limit || self.watch.speaker_stopped(self.watch.now_ms()) {
            self.stop_door_take();
        }
    }

    /// The cancel key is bound only while there is something to cancel: bound
    /// for good, its default (Escape) would be lost to every other program.
    fn sync_cancel_key(&mut self) {
        let wanted = self.runtime.stage() != Stage::Idle;
        if wanted == self.cancel_bound {
            return;
        }
        self.cancel_bound = wanted;
        if wanted {
            let hotkey = self.runtime.settings().input.cancel_hotkey.clone();
            if let Err(error) = self.hotkeys.update(binding::CANCEL, &hotkey) {
                warn!("Cancel hotkey: {error}");
            }
        } else {
            self.hotkeys.unregister(binding::CANCEL);
        }
    }

    fn wait(&self) -> Duration {
        let listening = self
            .door_take
            .as_ref()
            .is_some_and(|take| take.auto_stop.is_some());
        let tick = if listening { LISTENING_TICK } else { IDLE_TICK };
        self.runtime.next_deadline().map_or(tick, |deadline| {
            tick.min(deadline.saturating_duration_since(Instant::now()))
        })
    }

    /// Runs until a shutdown is requested; returns why.
    fn serve(&mut self, events: &mpsc::Receiver<Event>) -> &'static str {
        loop {
            match events.recv_timeout(self.wait()) {
                Ok(Event::Hotkey(event)) => self.hotkey(&event),
                Ok(Event::Launch(command)) => self.launch(command),
                Ok(Event::Door { verb, reply }) => self.door(verb, reply),
                Ok(Event::Processed(result)) => self.processed(&result),
                Ok(Event::Shutdown(reason)) => return reason,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                // Unreachable while `self` holds a sender.
                Err(mpsc::RecvTimeoutError::Disconnected) => return "event channel closed",
            }
            if let Some(event) = self.runtime.on_deadline(Instant::now()) {
                self.on_runtime(event);
            }
            self.check_door_dictation();
            self.runtime.idle_tick(Instant::now());
            self.sync_cancel_key();
        }
    }

    /// Abandons an active recording and waits briefly for a take already being processed.
    fn drain(&mut self, events: &mpsc::Receiver<Event>, reason: &str) {
        if matches!(self.runtime.stage(), Stage::Recording(_)) {
            self.cancel();
        }
        let limit = if reason == "console closed" {
            CONSOLE_CLOSE_DRAIN_LIMIT
        } else {
            DRAIN_LIMIT
        };
        let deadline = Instant::now() + limit;
        while matches!(self.runtime.stage(), Stage::Processing(_)) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                warn!("A take was still being processed at shutdown");
                break;
            }
            match events.recv_timeout(left) {
                Ok(Event::Processed(result)) => self.processed(&result),
                Ok(_) => {}
                Err(_) => {
                    warn!("A take was still being processed at shutdown");
                    break;
                }
            }
        }
        if self.runtime.stage() != Stage::Idle {
            self.cancel();
        }
        self.sync_cancel_key();
    }
}

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

fn forward(
    name: &str,
    events: mpsc::Sender<Event>,
    mut next: impl FnMut() -> Option<Event> + Send + 'static,
) -> Result<()> {
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            while let Some(event) = next() {
                if events.send(event).is_err() {
                    break;
                }
            }
        })?;
    Ok(())
}

#[cfg(unix)]
async fn shutdown_signal() -> io::Result<&'static str> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    Ok(tokio::select! {
        _ = interrupt.recv() => "interrupt",
        _ = terminate.recv() => "terminate",
    })
}

#[cfg(windows)]
async fn shutdown_signal() -> io::Result<&'static str> {
    use tokio::signal::windows::{ctrl_break, ctrl_c, ctrl_close};
    let mut interrupt = ctrl_c()?;
    let mut break_key = ctrl_break()?;
    let mut close = ctrl_close()?;
    Ok(tokio::select! {
        _ = interrupt.recv() => "Ctrl+C",
        _ = break_key.recv() => "Ctrl+Break",
        _ = close.recv() => "console closed",
    })
}

/// The first signal asks for a clean shutdown; a second one exits at once.
fn watch_signals(events: mpsc::Sender<Event>) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("cannot start the signal handler")?;
    thread::Builder::new()
        .name("cli-signals".to_owned())
        .spawn(move || {
            runtime.block_on(async {
                match shutdown_signal().await {
                    Ok(reason) => {
                        let _ = events.send(Event::Shutdown(reason));
                    }
                    Err(error) => {
                        warn!("Signals are not handled: {error}");
                        return;
                    }
                }
                if shutdown_signal().await.is_ok() {
                    std::process::exit(130);
                }
            });
        })?;
    Ok(())
}

fn bind_hotkeys(hotkeys: &HotkeyService, settings: &Settings) {
    let input = &settings.input;
    let multi = input
        .multi_stt_hotkey
        .as_deref()
        .filter(|_| settings.multi_stt.enabled);
    for (id, hotkey) in [
        (binding::TRANSCRIBE, Some(input.hotkey.as_str())),
        (
            binding::TRANSCRIBE_WITH_POST_PROCESS,
            input.post_process_hotkey.as_deref(),
        ),
        (binding::MULTI_STT_TRANSCRIBE, multi),
    ] {
        let Some(hotkey) = hotkey.filter(|h| !h.trim().is_empty()) else {
            continue;
        };
        match hotkeys.register(id, hotkey) {
            Ok(bound) => info!("{id}: {bound}"),
            Err(error) => warn!("{id}: {error}"),
        }
    }
}

pub fn run(options: Options) -> Result<()> {
    let primary = match acquire_or_forward(&[])? {
        Launch::Primary(primary) => primary,
        Launch::Forwarded => {
            bail!("{} is already running", identity::NAME);
        }
    };
    let mut profile = Profile::load()?;
    profile.settings = with_language(profile.settings, options.language.as_deref());
    let settings = Arc::new(profile.settings.clone());
    let models_dir = profile.paths.models();
    let ledger = Arc::new(FailureLedger::new());
    let services = Arc::new(services(&profile, Arc::clone(&ledger))?);
    let engines = load_engines(&settings, options.model.as_deref(), &models_dir, &ledger)?;
    let model = engines.primary.model_id().to_owned();

    let watch = Arc::new(SpeechWatch::new());
    let heard = Arc::clone(&watch);
    let capture = RecorderCapture::new(recorder(&settings).with_speech_activity_callback(
        move |activity| heard.record(activity.speaking, activity.speech_ms, heard.now_ms()),
    ));
    let mut runtime = AppRuntime::new(
        Arc::clone(&settings),
        Arc::clone(&services),
        Box::new(capture),
    );
    runtime.set_engines(Some(engines.clone()));
    // Opens the microphone now when pre-roll asks for it.
    if let Err(error) = runtime.set_settings(Arc::clone(&settings)) {
        warn!("Microphone: {error}");
    }

    let (events, inbox) = mpsc::channel();
    let hotkeys = HotkeyService::start().unwrap_or_else(|error| {
        warn!("Global hotkeys are unavailable: {error}");
        HotkeyService::without_backend()
    });
    bind_hotkeys(&hotkeys, &settings);
    let keys = hotkeys.events();
    forward("cli-hotkeys", events.clone(), move || {
        keys.recv_blocking().ok().map(Event::Hotkey)
    })?;
    let launches = primary.commands();
    forward("cli-launches", events.clone(), move || {
        launches.recv_blocking().ok().map(Event::Launch)
    })?;
    watch_signals(events.clone())?;

    let backend = Arc::new(Door {
        events: events.clone(),
        services: Arc::clone(&services),
        engines,
        settings: Arc::clone(&settings),
        settings_path: profile.paths.settings_toml(),
        models_dir,
    });
    let door = DoorServer::start(backend)
        .and_then(|server| {
            let guard = server.publish(&profile.paths.door_discovery())?;
            Ok((guard, server))
        })
        .inspect_err(|error| warn!("Other programs cannot reach the daemon: {error}"))
        .ok();

    let mut daemon = Daemon {
        runtime,
        hotkeys,
        events,
        watch,
        model,
        cancel_bound: false,
        door_take: None,
        processing_reply: None,
    };
    info!("{} daemon ready; press Ctrl+C to stop", identity::NAME);
    let reason = daemon.serve(&inbox);
    info!("Shutting down ({reason})");
    daemon.drain(&inbox, reason);
    // Dropping the inbox first releases every door request still waiting, so
    // the server can stop without this thread having to answer it.
    drop(inbox);
    drop(daemon);
    drop(door);
    drop(primary);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(method: InsertMethod, after: AfterInsert) -> PasteOptions {
        paste_options(
            method,
            after,
            Duration::from_millis(1),
            Duration::from_millis(2),
        )
    }

    #[test]
    fn insert_settings_map_to_paste_options() {
        let restore = options(InsertMethod::PasteRestore, AfterInsert::Nothing);
        assert_eq!(restore.method, PasteMethod::CtrlV);
        assert_eq!(restore.clipboard_handling, ClipboardHandling::DontModify);
        assert_eq!(restore.delay_before, Duration::from_millis(1));
        assert_eq!(restore.delay_after, Duration::from_millis(2));
        assert!(!restore.auto_submit && !restore.append_trailing_space);

        let keep = options(InsertMethod::PasteKeep, AfterInsert::Space);
        assert_eq!(keep.clipboard_handling, ClipboardHandling::CopyToClipboard);
        assert!(keep.append_trailing_space);

        let typed = options(InsertMethod::Type, AfterInsert::Newline);
        assert_eq!(typed.method, PasteMethod::Direct);
        assert!(typed.append_trailing_newline);

        let streaming = options(InsertMethod::DirectStreaming, AfterInsert::Enter);
        assert_eq!(streaming.method, PasteMethod::Direct);
        assert!(streaming.auto_submit);

        let none = options(InsertMethod::None, AfterInsert::Nothing);
        assert_eq!(none.method, PasteMethod::None);
    }

    #[test]
    fn paste_outcomes_become_errors_only_when_nothing_arrived() {
        assert!(paste_result(PasteOutcome::Pasted { chars: 3 }).is_ok());
        assert!(paste_result(PasteOutcome::CopiedToClipboard).is_ok());
        assert!(paste_result(PasteOutcome::Skipped).is_ok());
        let elevated = paste_result(PasteOutcome::ElevatedTargetFallbackToClipboard);
        assert_eq!(elevated.unwrap_err().code(), "platform.elevated");
        let failed = paste_result(PasteOutcome::Failed("no display".to_owned()));
        assert_eq!(failed.unwrap_err().message(), "no display");
    }

    #[test]
    fn a_door_take_returns_text_and_never_types_it() {
        let mut settings = Settings::default();
        settings.text.insert_method = InsertMethod::Type;
        settings
            .apps
            .insert("Code.exe".to_owned(), Default::default());
        let quiet = return_only(&settings);
        let rule = quiet.resolve_text_for_app(Some("Code.exe"));
        assert_eq!(rule.insert_method, InsertMethod::None);
        assert!(quiet.apps.is_empty());

        let silent = door_result(&Ok(TakeOutcome::NoSpeech)).unwrap();
        assert_eq!(silent["text"], "");
        let cancelled = door_result(&Ok(TakeOutcome::Cancelled)).unwrap_err();
        assert_eq!(cancelled.code(), "door.cancelled");
        let failed = door_result(&Err(FsError::new("engine.stt_run", "boom"))).unwrap_err();
        assert_eq!(failed.code(), "engine.stt_run");
    }

    #[test]
    fn a_dictation_ends_after_speech_and_then_quiet() {
        let watch = SpeechWatch::new();
        assert!(!watch.speaker_stopped(10_000), "nothing was said");
        watch.record(true, 900, 1_000);
        assert!(!watch.speaker_stopped(10_000), "still speaking");
        watch.record(false, 900, 2_000);
        assert!(!watch.speaker_stopped(2_000 + END_OF_SPEECH_MS - 1));
        assert!(watch.speaker_stopped(2_000 + END_OF_SPEECH_MS));
        watch.reset();
        assert!(!watch.speaker_stopped(20_000));
    }
}
