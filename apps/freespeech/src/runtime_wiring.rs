//! The application without its windows: settings, history, models, microphone,
//! hotkeys, paste, `llama-server` and the door, all driven from one `runtime`
//! thread.
//!
//! The shell sends [`RuntimeCommand`]s through [`Runtime`] and gets
//! [`UiEvent`]s back. Nothing here waits for the UI thread, and the UI thread
//! never waits for anything here except at shutdown. Transcription, model
//! loading and file jobs each get a short-lived thread of their own.

pub mod audio;
pub mod desktop;
pub mod door;
pub mod engines;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use fs_app::coordinator::{ExclusiveOwner, InputEdge, Stage, TakeKind};
use fs_app::door::{DiscoveryGuard, DoorServer};
use fs_app::llm::{
    Completion, LlamaSupervisor, LlmClient, LlmEndpoint, ProviderCompletion, SpawnHook,
};
use fs_app::notices::{NoticeManager, NoticeUpdate};
use fs_app::session::files::{FileJob, FileTranscriptionQueue, WavDecoder};
use fs_app::session::pipeline::{Delivery, Engines, Services, TakeOutcome};
use fs_app::session::{AppRuntime, Desktop, PendingTake, RecorderCapture, RuntimeEvent};
use fs_core::{FailureLedger, FsError, Notice, NoticeSeverity, NoticeSource};
use fs_platform::hotkey::{HotkeyActionEvent, HotkeyBackend, HotkeyService, binding};
use fs_platform::job_object::ProcessJob;
use fs_platform::paste::PasteWorker;
use fs_platform::paths::AppPaths;
use fs_settings::{HistoryRetention, InsertMethod, Settings};
use fs_store::{
    DEFAULT_WRITER_QUEUE_CAPACITY, HistoryStore, HistoryWriter, RecordingRetentionPeriod,
};

use audio::{ScopeTap, TapOwner, build_recorder};
use desktop::{PasteDesktop, SettingsCell};
use door::AppDoor;
use engines::{EngineLoader, EngineSelection};

/// How often an idle runtime looks whether the microphone may close.
const IDLE_TICK: Duration = Duration::from_secs(2);

/* ───────────────────────── Settings ───────────────────────── */

/// The settings as they were found at startup.
pub struct LoadedSettings {
    pub settings: Settings,
    pub path: PathBuf,
    /// Off when the file could not be read or migrated: writing now would
    /// replace settings that are still there.
    pub may_save: bool,
    /// Off unless these are really the user's settings: a default must never
    /// decide which recordings are deleted.
    may_prune: bool,
    problem: Option<String>,
}

/// Reads the settings, importing the previous app's store on the first start.
/// That store stays where it is.
pub fn load_settings(paths: &AppPaths, ledger: &FailureLedger) -> LoadedSettings {
    let path = paths.settings_toml();
    let mut problem = None;
    match fs_settings::migrate_legacy_file(&paths.legacy_settings_json(), &path) {
        Ok(Some(report)) => log::info!(
            "Imported the previous settings; {} old keys have no successor",
            report.ignored_keys.len()
        ),
        Ok(None) => {}
        Err(e) => {
            let why = format!("The previous settings could not be imported: {e:#}");
            log::error!("{why}");
            ledger.record("settings-migration", &why);
            problem = Some(why);
        }
    }
    let imported = problem.is_none();
    let loaded = fs_settings::load(&path);
    for warning in &loaded.warnings {
        log::warn!("Settings: {warning}");
    }
    if loaded.was_corrupt || loaded.read_failed {
        problem = Some("The settings file is damaged or unreadable; using defaults".to_owned());
    }
    LoadedSettings {
        settings: loaded.settings,
        path,
        may_save: imported && !loaded.read_failed,
        may_prune: imported && !loaded.read_failed && !loaded.was_corrupt,
        problem,
    }
}

/// The store's retention periods are coarser than the settings'. Each one maps
/// to a period that is at least as long, so nothing is deleted early.
fn retention_period(retention: HistoryRetention) -> RecordingRetentionPeriod {
    match retention {
        HistoryRetention::Never => RecordingRetentionPeriod::Never,
        HistoryRetention::PreserveLimit => RecordingRetentionPeriod::PreserveLimit,
        HistoryRetention::Days3 => RecordingRetentionPeriod::Days3,
        HistoryRetention::Weeks2 => RecordingRetentionPeriod::Weeks2,
        HistoryRetention::Months1 | HistoryRetention::Months3 => RecordingRetentionPeriod::Months3,
        HistoryRetention::Days(days) => match days {
            0..=3 => RecordingRetentionPeriod::Days3,
            4..=14 => RecordingRetentionPeriod::Weeks2,
            15..=90 => RecordingRetentionPeriod::Months3,
            _ => RecordingRetentionPeriod::Never,
        },
    }
}

/* ───────────────────────── Messages ───────────────────────── */

/// How a take ended.
pub enum TakeEnd {
    Delivered(Box<Delivery>),
    /// Nothing was said.
    Nothing,
    Cancelled,
    /// A notice says why.
    Failed,
}

/// Whether there is a recognizer to dictate with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelState {
    NotSelected,
    Loading,
    Ready(String),
    Failed,
}

/// What the shell shows.
pub enum UiEvent {
    Recording(TakeKind),
    Processing,
    Ended(TakeEnd),
    Notice(NoticeUpdate),
    Model(ModelState),
    /// The door wants the "microphone is on" indicator on screen, or no longer.
    Indicator {
        on: bool,
        shown: mpsc::Sender<bool>,
    },
}

/// Delivers an event to the shell from any thread, without blocking.
pub type UiSink = Arc<dyn Fn(UiEvent) + Send + Sync>;

type TakeResult = Result<TakeOutcome, FsError>;
type TextReply = mpsc::Sender<Result<String, FsError>>;

/// Everything the runtime thread reacts to.
pub enum RuntimeCommand {
    Hotkey(HotkeyActionEvent),
    /// A trigger with no key behind it: the tray, a button, a second launch.
    External(TakeKind),
    Cancel,
    TakeDone(Box<TakeResult>),
    SetSettings(Arc<Settings>),
    EnginesLoaded {
        generation: u64,
        result: Result<Option<Engines>, FsError>,
    },
    DoorStart {
        limit: Duration,
        started: mpsc::Sender<Result<(), FsError>>,
        text: TextReply,
    },
    DoorStop,
    DoorCancel,
    Status(mpsc::Sender<serde_json::Value>),
    Claim(mpsc::Sender<Result<FileLease, FsError>>),
    Release,
    TranscribeFile(PathBuf),
    DeleteHistory(i32),
    UnloadModel,
    Shutdown,
}

/// The right to use the recognizers for files. No dictation starts while one
/// exists; dropping it gives them back.
pub struct FileLease {
    pub settings: Arc<Settings>,
    pub engines: Engines,
    pub services: Arc<Services>,
    /// Set by the cancel hotkey.
    pub cancel: Arc<AtomicBool>,
    commands: mpsc::Sender<RuntimeCommand>,
}

impl Drop for FileLease {
    fn drop(&mut self) {
        let _ = self.commands.send(RuntimeCommand::Release);
    }
}

fn cancelled() -> FsError {
    FsError::new("app.cancelled", "The recording was cancelled")
}

/// Runs `job`, turning a panic into an error and a notice: a worker that dies
/// silently would leave the app waiting for its result.
fn guarded<T>(
    notices: &NoticeManager,
    what: &str,
    job: impl FnOnce() -> Result<T, FsError>,
) -> Result<T, FsError> {
    catch_unwind(AssertUnwindSafe(job)).unwrap_or_else(|_| {
        let error = FsError::new("app.panic", format!("{what} failed unexpectedly"));
        log::error!("{error}");
        notices.raise(Notice::from_error(
            NoticeSource::App,
            NoticeSeverity::Error,
            &error,
        ));
        Err(error)
    })
}

/* ───────────────────────── Handle ───────────────────────── */

/// The shell's end of the runtime.
pub struct Runtime {
    commands: mpsc::Sender<RuntimeCommand>,
    thread: Option<JoinHandle<()>>,
    hotkeys: HotkeyService,
    settings: Arc<SettingsCell>,
    notices: Arc<NoticeManager>,
}

impl Runtime {
    /// Starts the runtime thread and the global hotkeys. Opening the history
    /// and loading models happen there, so this returns quickly.
    pub fn start(
        loaded: &LoadedSettings,
        paths: AppPaths,
        tap: Arc<ScopeTap>,
        ledger: Arc<FailureLedger>,
        ui: UiSink,
    ) -> anyhow::Result<Self> {
        let current = Arc::new(loaded.settings.clone());
        let settings = Arc::new(SettingsCell::new(Arc::clone(&current)));
        let notices = Arc::new(NoticeManager::new());
        let notice_ui = Arc::clone(&ui);
        notices.subscribe(move |update| notice_ui(UiEvent::Notice(update.clone())));
        if let Some(problem) = &loaded.problem {
            notices.raise(Notice::new(
                NoticeSource::Settings,
                "settings.unreadable",
                NoticeSeverity::Warning,
                problem.clone(),
            ));
        }

        let paste = PasteWorker::start().context("could not start the paste thread")?;
        let (commands, inbox) = mpsc::channel();
        let hotkeys = start_hotkeys(&notices, &ledger);
        bind_hotkeys(&hotkeys, &current, &notices);
        forward_hotkeys(&hotkeys, commands.clone())?;

        let boot = Boot {
            settings: Arc::clone(&settings),
            may_prune: loaded.may_prune,
            paths,
            tap,
            ledger,
            notices: Arc::clone(&notices),
            desktop: Arc::new(PasteDesktop::new(paste, Arc::clone(&settings))),
            commands: commands.clone(),
            ui,
        };
        let thread = std::thread::Builder::new()
            .name("runtime".to_owned())
            .spawn(move || boot.into_worker().run(&inbox))
            .context("could not start the runtime thread")?;
        Ok(Self {
            commands,
            thread: Some(thread),
            hotkeys,
            settings,
            notices,
        })
    }

    fn send(&self, command: RuntimeCommand) {
        if self.commands.send(command).is_err() {
            log::error!("The runtime thread is gone");
        }
    }

    /// Starts or stops a take.
    pub fn toggle(&self, kind: TakeKind) {
        self.send(RuntimeCommand::External(kind));
    }

    /// Cancels the current take or file job.
    pub fn cancel(&self) {
        self.send(RuntimeCommand::Cancel);
    }

    pub fn transcribe_file(&self, path: PathBuf) {
        self.send(RuntimeCommand::TranscribeFile(path));
    }

    pub fn delete_history(&self, id: i32) {
        self.send(RuntimeCommand::DeleteHistory(id));
    }

    /// Unloads the active speech engines to release memory when idle.
    pub fn unload_model(&self) {
        self.send(RuntimeCommand::UnloadModel);
    }

    /// Applies changed settings. Saving them is the caller's job.
    pub fn set_settings(&self, settings: Arc<Settings>) {
        if self.settings.get().input != settings.input {
            bind_hotkeys(&self.hotkeys, &settings, &self.notices);
        }
        self.settings.set(Arc::clone(&settings));
        self.send(RuntimeCommand::SetSettings(settings));
    }

    /// The cancel key is Escape by default, so it is taken from other
    /// applications only while there is something to cancel.
    pub fn bind_cancel(&self, on: bool) {
        if on {
            let hotkey = &self.settings.get().input.cancel_hotkey;
            if let Err(e) = self.hotkeys.update(binding::CANCEL, hotkey) {
                log::warn!("The cancel shortcut is not available: {e}");
            }
        } else {
            self.hotkeys.unregister(binding::CANCEL);
        }
    }

    pub fn hotkeys(&self) -> &HotkeyService {
        &self.hotkeys
    }

    pub fn notices(&self) -> &NoticeManager {
        &self.notices
    }
}

impl Drop for Runtime {
    /// Waits for the thread, so the microphone is closed, `llama-server` is
    /// stopped and the history is written out.
    fn drop(&mut self) {
        let _ = self.commands.send(RuntimeCommand::Shutdown);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!("The runtime thread panicked");
        }
    }
}

fn start_hotkeys(notices: &NoticeManager, ledger: &FailureLedger) -> HotkeyService {
    let unavailable = |why: &str| {
        ledger.record("hotkeys", why);
        notices.raise(
            Notice::new(
                NoticeSource::Platform,
                "hotkeys.unavailable",
                NoticeSeverity::Error,
                "Global shortcuts are not available",
            )
            .with_remedy("Use the tray icon, or allow access to the keyboard and restart"),
        );
    };
    match HotkeyService::start() {
        Ok(service) => {
            if let HotkeyBackend::Unavailable(why) = service.backend() {
                unavailable(&why);
            }
            service
        }
        Err(e) => {
            unavailable(&e.to_string());
            HotkeyService::without_backend()
        }
    }
}

/// The dictation shortcuts; an empty one stays unbound.
fn bind_hotkeys(hotkeys: &HotkeyService, settings: &Settings, notices: &NoticeManager) {
    let input = &settings.input;
    let multi_stt = input
        .multi_stt_hotkey
        .as_deref()
        .filter(|_| settings.multi_stt.enabled);
    let wanted = [
        (binding::TRANSCRIBE, Some(input.hotkey.as_str())),
        (
            binding::TRANSCRIBE_WITH_POST_PROCESS,
            input.post_process_hotkey.as_deref(),
        ),
        (binding::MULTI_STT_TRANSCRIBE, multi_stt),
    ];
    for (id, hotkey) in wanted {
        if let Err(e) = hotkeys.update(id, hotkey.unwrap_or("")) {
            log::warn!("Shortcut {id}: {e}");
            notices.raise(
                Notice::new(
                    NoticeSource::Platform,
                    "hotkeys.rejected",
                    NoticeSeverity::Warning,
                    format!("A shortcut cannot be used: {e}"),
                )
                .with_remedy("Choose another shortcut in the settings"),
            );
        }
    }
}

/// One thread that sleeps until a hotkey is pressed. It ends with the service.
fn forward_hotkeys(
    hotkeys: &HotkeyService,
    commands: mpsc::Sender<RuntimeCommand>,
) -> anyhow::Result<()> {
    let events = hotkeys.events();
    std::thread::Builder::new()
        .name("hotkey-forward".to_owned())
        .spawn(move || {
            while let Ok(event) = events.recv_blocking() {
                if commands.send(RuntimeCommand::Hotkey(event)).is_err() {
                    break;
                }
            }
        })
        .map(drop)
        .context("could not start the hotkey thread")
}

/* ───────────────────────── Boot ───────────────────────── */

/// Ties `llama-server` to this process, so it cannot outlive a crash.
struct JobHook(Option<ProcessJob>);

impl JobHook {
    fn new() -> Self {
        Self(
            ProcessJob::new()
                .inspect_err(|e| log::warn!("No process job for llama-server: {e:#}"))
                .ok(),
        )
    }
}

impl SpawnHook for JobHook {
    fn spawned(&self, child: &Child) {
        if let Some(job) = &self.0
            && let Err(e) = job.assign_child(child)
        {
            log::warn!("llama-server could outlive a crash of this app: {e:#}");
        }
    }
}

/// What the runtime thread builds itself from.
struct Boot {
    settings: Arc<SettingsCell>,
    may_prune: bool,
    paths: AppPaths,
    tap: Arc<ScopeTap>,
    ledger: Arc<FailureLedger>,
    notices: Arc<NoticeManager>,
    desktop: Arc<dyn Desktop>,
    commands: mpsc::Sender<RuntimeCommand>,
    ui: UiSink,
}

impl Boot {
    fn into_worker(self) -> Worker {
        let settings = self.settings.get();
        let history = self.open_history();
        let writer = history.as_ref().and_then(|store| {
            store
                .spawn_writer(DEFAULT_WRITER_QUEUE_CAPACITY)
                .inspect_err(|e| {
                    log::error!("The history writer did not start: {e}");
                    self.ledger.record("history-writer", e);
                })
                .ok()
        });
        let llama = Arc::new(LlamaSupervisor::new(Box::new(JobHook::new())));
        let provider = |endpoint: Option<LlmEndpoint>| -> Option<Arc<dyn Completion>> {
            Some(Arc::new(ProviderCompletion {
                client: LlmClient::new(),
                endpoint: endpoint?,
                llama: Some((Arc::clone(&llama), settings.llama.clone())),
            }))
        };
        let services = Arc::new(Services {
            desktop: Arc::clone(&self.desktop),
            cleanup: provider(LlmEndpoint::for_cleanup(&settings.text)),
            post_process: provider(LlmEndpoint::from_text_settings(&settings.text)),
            merge: provider(LlmEndpoint::from_text_settings(&settings.text)),
            history,
            app_data: self.paths.data.clone(),
            notices: Arc::clone(&self.notices),
            ledger: Arc::clone(&self.ledger),
        });
        if settings.llama.autostart {
            autostart_llama(
                Arc::clone(&llama),
                Arc::clone(&settings),
                Arc::clone(&self.ledger),
            );
        }

        let recorder = build_recorder(&settings, &self.tap, TapOwner::Dictation, &self.ledger);
        let runtime = AppRuntime::new(
            Arc::clone(&settings),
            services,
            Box::new(RecorderCapture::new(recorder)),
        );
        let loader = EngineLoader::new(
            self.paths.models(),
            self.paths.data.clone(),
            Arc::clone(&self.ledger),
        );
        Worker {
            runtime,
            commands: self.commands,
            ui: self.ui,
            tap: self.tap,
            settings: self.settings,
            load: Arc::new(move |selection: &EngineSelection| loader.load(selection)),
            selection: None,
            generation: 0,
            loading: false,
            engine_notice: None,
            door_take: None,
            door: None,
            waiting_files: Vec::new(),
            file_cancel: Arc::new(AtomicBool::new(false)),
            writer,
            may_prune: self.may_prune,
            paths: self.paths,
            _llama: Some(llama),
        }
    }

    /// Dictation works without a history, so a broken one is only reported.
    fn open_history(&self) -> Option<HistoryStore> {
        HistoryStore::open(self.paths.history_db(), self.paths.recordings())
            .inspect_err(|e| {
                log::error!("The history cannot be opened: {e}");
                self.ledger.record("history", e);
                self.notices.raise(Notice::from_error(
                    NoticeSource::App,
                    NoticeSeverity::Error,
                    e,
                ));
            })
            .ok()
    }
}

/// Starting the server reads the disk, so it gets a thread of its own.
fn autostart_llama(
    llama: Arc<LlamaSupervisor>,
    settings: Arc<Settings>,
    ledger: Arc<FailureLedger>,
) {
    let spawned = std::thread::Builder::new()
        .name("llama-start".to_owned())
        .spawn(move || {
            if let Err(e) = llama.start(&settings.llama) {
                log::warn!("llama-server did not start: {e}");
                ledger.record("llama-server", &e);
            }
        });
    if let Err(e) = spawned {
        log::warn!("llama-server did not start: {e}");
    }
}

/* ───────────────────────── Runtime thread ───────────────────────── */

type LoadEngines = Arc<dyn Fn(&EngineSelection) -> Result<Option<Engines>, FsError> + Send + Sync>;

/// A recording the door asked for. Its text goes to the caller, not into the
/// focused window.
struct DoorTake {
    text: TextReply,
    /// When it is stopped if the caller does not; `None` once it was.
    stop_at: Option<Instant>,
}

struct Worker {
    runtime: AppRuntime,
    commands: mpsc::Sender<RuntimeCommand>,
    ui: UiSink,
    tap: Arc<ScopeTap>,
    settings: Arc<SettingsCell>,
    load: LoadEngines,
    /// What is loaded or being loaded; `None` asks for a new attempt.
    selection: Option<EngineSelection>,
    generation: u64,
    loading: bool,
    /// Why there are no recognizers, shown when a take is asked for anyway.
    engine_notice: Option<Notice>,
    door_take: Option<DoorTake>,
    /// The guard goes first, so no client finds a door that is closing.
    door: Option<(DiscoveryGuard, DoorServer)>,
    /// Files that arrived before the model was ready.
    waiting_files: Vec<PathBuf>,
    file_cancel: Arc<AtomicBool>,
    writer: Option<HistoryWriter>,
    may_prune: bool,
    paths: AppPaths,
    /// The server stops with the last handle, and not every setup has a
    /// provider that holds one.
    _llama: Option<Arc<LlamaSupervisor>>,
}

impl Worker {
    fn run(mut self, inbox: &mpsc::Receiver<RuntimeCommand>) {
        self.apply_settings(self.settings.get());
        self.prune();
        loop {
            let door_stop = self.door_take.as_ref().and_then(|take| take.stop_at);
            let wait = [self.runtime.next_deadline(), door_stop]
                .into_iter()
                .flatten()
                .min()
                .map_or(IDLE_TICK, |at| {
                    at.saturating_duration_since(Instant::now()).min(IDLE_TICK)
                });
            match inbox.recv_timeout(wait) {
                Ok(RuntimeCommand::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Ok(command) => self.on_command(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            self.on_time(Instant::now());
        }
        // Only cancel an active recording; let an in-flight transcription finish
        // briefly so history and WAV persistence are never discarded on quit.
        if matches!(self.runtime.stage(), Stage::Recording(_)) {
            self.cancel();
        }
        let drain_deadline = Instant::now() + Duration::from_secs(5);
        while matches!(self.runtime.stage(), Stage::Processing(_)) {
            let left = drain_deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                log::warn!("A take was still being processed at shutdown");
                self.cancel();
                break;
            }
            match inbox.recv_timeout(left) {
                Ok(RuntimeCommand::TakeDone(result)) => self.take_done(*result),
                Ok(_) => {}
                Err(_) => {
                    self.cancel();
                    break;
                }
            }
        }
        // A door request waiting for its text gets an error instead.
        self.door_take = None;
        self.door = None;
        if let Some(writer) = self.writer.take() {
            writer.shutdown();
        }
    }

    fn emit(&self, event: UiEvent) {
        (self.ui)(event);
    }

    fn notices(&self) -> &NoticeManager {
        &self.runtime.services().notices
    }

    fn on_time(&mut self, now: Instant) {
        let event = self.runtime.on_deadline(now);
        self.react(event);
        if self
            .door_take
            .as_ref()
            .and_then(|take| take.stop_at)
            .is_some_and(|at| now >= at)
        {
            self.stop_door_take();
        }
        self.runtime.idle_tick(now);
    }

    fn on_command(&mut self, command: RuntimeCommand) {
        match command {
            RuntimeCommand::Hotkey(event) => self.on_hotkey(&event),
            RuntimeCommand::External(kind) => self.input(InputEdge::external(kind)),
            RuntimeCommand::Cancel => self.cancel(),
            RuntimeCommand::TakeDone(result) => self.take_done(*result),
            RuntimeCommand::SetSettings(settings) => self.apply_settings(settings),
            RuntimeCommand::EnginesLoaded { generation, result } => {
                self.engines_loaded(generation, result);
            }
            RuntimeCommand::DoorStart {
                limit,
                started,
                text,
            } => {
                let _ = started.send(self.start_door_take(limit, text));
            }
            RuntimeCommand::DoorStop => self.stop_door_take(),
            RuntimeCommand::DoorCancel => {
                // Never the user's own dictation.
                if self.door_take.is_some() {
                    let event = self.runtime.cancel();
                    self.react(event);
                }
            }
            RuntimeCommand::Status(reply) => {
                let _ = reply.send(self.status());
            }
            RuntimeCommand::Claim(reply) => {
                // An answer nobody waits for drops the lease, which releases it.
                let _ = reply.send(self.claim_files());
            }
            RuntimeCommand::Release => {
                self.runtime.release(ExclusiveOwner::FileTranscription);
                self.sync_engines();
            }
            RuntimeCommand::TranscribeFile(path) => {
                if self.loading {
                    self.waiting_files.push(path);
                } else {
                    self.transcribe_files(vec![path]);
                }
            }
            RuntimeCommand::DeleteHistory(id) => {
                if let Some(writer) = &self.writer
                    && let Err(e) = writer.delete_entry(id, Duration::from_secs(2))
                {
                    log::warn!("Delete history entry {id} failed: {e}");
                }
            }
            RuntimeCommand::UnloadModel => {
                if matches!(self.runtime.stage(), Stage::Idle) {
                    self.generation += 1;
                    self.loading = false;
                    self.selection = None;
                    self.runtime.set_engines(None);
                    self.emit(UiEvent::Model(ModelState::NotSelected));
                } else {
                    log::debug!("Ignoring unload_model while runtime is busy");
                }
            }
            // Handled by the loop.
            RuntimeCommand::Shutdown => {}
        }
    }

    /* ── Input ── */

    fn on_hotkey(&mut self, event: &HotkeyActionEvent) {
        let kind = match event.binding_id.as_str() {
            binding::TRANSCRIBE => TakeKind::Dictate,
            binding::TRANSCRIBE_WITH_POST_PROCESS => TakeKind::PostProcess,
            binding::MULTI_STT_TRANSCRIBE => TakeKind::MultiStt,
            binding::CANCEL => {
                if event.pressed {
                    self.cancel();
                }
                return;
            }
            other => {
                log::debug!("No action for the shortcut {other}");
                return;
            }
        };
        let settings = self.runtime.settings();
        let mode = settings.input.activation;
        let hold = Duration::from_millis(u64::from(settings.advanced.hold_threshold_ms));
        self.input(if event.pressed {
            InputEdge::press(kind, mode, hold)
        } else {
            InputEdge::release(kind, mode, hold)
        });
    }

    fn input(&mut self, edge: InputEdge) {
        let event = self.runtime.handle_input(edge, Instant::now());
        self.react(event);
    }

    fn cancel(&mut self) {
        self.file_cancel.store(true, Ordering::Release);
        let event = self.runtime.cancel();
        self.react(event);
    }

    fn react(&mut self, event: Option<RuntimeEvent>) {
        match event {
            None => {}
            Some(RuntimeEvent::Recording(kind)) => {
                self.tap.set_dictating(true);
                self.emit(UiEvent::Recording(kind));
            }
            Some(RuntimeEvent::Process(pending)) => {
                self.tap.set_dictating(false);
                self.emit(UiEvent::Processing);
                self.run_take(*pending);
            }
            Some(RuntimeEvent::Cancelled(_)) => {
                self.tap.set_dictating(false);
                self.answer_door(Err(cancelled()));
                self.emit(UiEvent::Ended(TakeEnd::Cancelled));
            }
            Some(RuntimeEvent::Refused(_, _)) => {
                self.notices().raise(Notice::new(
                    NoticeSource::App,
                    "app.busy",
                    NoticeSeverity::Warning,
                    "Files are being transcribed; dictation is available afterwards",
                ));
            }
            Some(RuntimeEvent::StartFailed(_)) => {
                self.explain_missing_engines();
                self.emit(UiEvent::Ended(TakeEnd::Failed));
            }
        }
    }

    /// Replaces the generic "no model" notice with the real reason, and tries a
    /// failed load again: the file may be there by now.
    fn explain_missing_engines(&mut self) {
        if self.runtime.engines().is_some() {
            return;
        }
        if let Some(notice) = self.engine_notice.clone() {
            self.notices().clear(NoticeSource::Engine);
            self.notices().raise(notice);
        }
        if !self.loading {
            self.selection = None;
            self.sync_engines();
        }
    }

    /* ── Takes ── */

    fn run_take(&mut self, mut pending: PendingTake) {
        if let Some(door) = &mut self.door_take {
            door.stop_at = None;
            pending.context.settings = without_insertion(&pending.context.settings);
        }
        let services = Arc::clone(self.runtime.services());
        let commands = self.commands.clone();
        let spawned = std::thread::Builder::new()
            .name("take".to_owned())
            .spawn(move || {
                let result = guarded(&services.notices, "Transcription", || {
                    pending.run(&services)
                });
                let _ = commands.send(RuntimeCommand::TakeDone(Box::new(result)));
            });
        if let Err(e) = spawned {
            let error = FsError::from_io("app.thread", "Could not start the transcription", e);
            self.notices().raise(Notice::from_error(
                NoticeSource::App,
                NoticeSeverity::Error,
                &error,
            ));
            let _ = self
                .commands
                .send(RuntimeCommand::TakeDone(Box::new(Err(error))));
        }
    }

    fn take_done(&mut self, result: TakeResult) {
        let next = self.runtime.finish_take(&result, Instant::now());
        self.answer_door(match &result {
            Ok(TakeOutcome::Delivered(delivery)) => Ok(delivery.text.clone()),
            Ok(TakeOutcome::NoSpeech) => Ok(String::new()),
            Ok(TakeOutcome::Cancelled) => Err(cancelled()),
            Err(e) => Err(FsError::new(e.code().to_owned(), e.message())),
        });
        self.emit(UiEvent::Ended(match result {
            Ok(TakeOutcome::Delivered(delivery)) => {
                if delivery.history_id.is_some() {
                    self.prune();
                }
                TakeEnd::Delivered(Box::new(delivery))
            }
            Ok(TakeOutcome::NoSpeech) => TakeEnd::Nothing,
            Ok(TakeOutcome::Cancelled) => TakeEnd::Cancelled,
            // The pipeline raised the notice.
            Err(_) => TakeEnd::Failed,
        }));
        self.react(next);
        self.sync_engines();
    }

    fn prune(&self) {
        let Some(writer) = self.writer.as_ref().filter(|_| self.may_prune) else {
            return;
        };
        let app = &self.runtime.settings().app;
        let period = retention_period(app.history_retention);
        if let Err(e) = writer.try_prune_retention(period, app.history_limit) {
            log::warn!("Old recordings were not removed: {e}");
        }
    }

    /* ── Door ── */

    fn start_door_take(&mut self, limit: Duration, text: TextReply) -> Result<(), FsError> {
        if self.runtime.stage() != Stage::Idle {
            return Err(FsError::new("door.busy", "a dictation is already running"));
        }
        let now = Instant::now();
        let event = self
            .runtime
            .handle_input(InputEdge::external(TakeKind::Dictate), now);
        let started = matches!(event, Some(RuntimeEvent::Recording(_)));
        if started {
            self.door_take = Some(DoorTake {
                text,
                stop_at: Some(now + limit),
            });
        }
        self.react(event);
        if started {
            return Ok(());
        }
        let why = self.notices().headline().map_or_else(
            || "the recording could not start".to_owned(),
            |notice| notice.message,
        );
        Err(FsError::new("door.not_started", why))
    }

    fn stop_door_take(&mut self) {
        let Some(take) = &mut self.door_take else {
            return;
        };
        take.stop_at = None;
        if matches!(self.runtime.stage(), Stage::Recording(_)) {
            self.input(InputEdge::external(TakeKind::Dictate));
        }
    }

    fn answer_door(&mut self, text: Result<String, FsError>) {
        if let Some(take) = self.door_take.take() {
            let _ = take.text.send(text);
        }
    }

    /// Opens or closes the door to match the settings.
    fn sync_door(&mut self) {
        let wanted = self.runtime.settings().app.mcp_enabled;
        if !wanted {
            self.door = None;
        } else if self.door.is_none() {
            self.door = self
                .open_door()
                .inspect_err(|e| {
                    log::error!("The door did not open: {e}");
                    self.notices().raise(Notice::from_error(
                        NoticeSource::Door,
                        NoticeSeverity::Error,
                        e,
                    ));
                })
                .ok();
        }
    }

    fn open_door(&self) -> Result<(DiscoveryGuard, DoorServer), FsError> {
        let server = DoorServer::start(Arc::new(AppDoor::new(
            self.commands.clone(),
            Arc::clone(&self.settings),
            Arc::clone(&self.ui),
            Arc::clone(&self.tap),
            Arc::clone(self.runtime.services()),
            self.paths.models(),
        )))?;
        let guard = server.publish(&self.paths.door_discovery())?;
        log::info!("The door listens on {}", server.address());
        Ok((guard, server))
    }

    fn status(&self) -> serde_json::Value {
        let stage = match self.runtime.stage() {
            Stage::Idle if self.runtime.exclusive_owner().is_some() => "transcribing_files",
            Stage::Idle => "idle",
            Stage::Recording(_) => "recording",
            Stage::Processing(_) => "transcribing",
        };
        serde_json::json!({
            "stage": stage,
            "model": self.runtime.engines().map(|e| e.primary.model_id().to_owned()),
            "model_loading": self.loading,
            "notice": self.notices().headline().map(|n| n.message),
        })
    }

    /* ── Settings and models ── */

    fn apply_settings(&mut self, settings: Arc<Settings>) {
        self.tap.apply_settings(&settings);
        if let Err(e) = self.runtime.set_settings(settings) {
            self.notices().raise(Notice::from_error(
                NoticeSource::Audio,
                NoticeSeverity::Error,
                &e,
            ));
        }
        self.sync_engines();
        self.sync_door();
    }

    /// Loads other models when the settings ask for them, but never while the
    /// current ones are needed.
    fn sync_engines(&mut self) {
        if self.runtime.stage() != Stage::Idle || self.runtime.exclusive_owner().is_some() {
            return;
        }
        let wanted = EngineSelection::new(self.runtime.settings());
        if self.selection.as_ref() == Some(&wanted) {
            return;
        }
        // Frees the old models' memory before the new ones need it.
        self.runtime.set_engines(None);
        self.generation += 1;
        self.loading = true;
        self.engine_notice = Some(Notice::new(
            NoticeSource::Engine,
            "engine.loading",
            NoticeSeverity::Info,
            "The speech model is still loading",
        ));
        self.emit(UiEvent::Model(ModelState::Loading));
        self.selection = Some(wanted.clone());

        let generation = self.generation;
        let load = Arc::clone(&self.load);
        let notices = Arc::clone(&self.runtime.services().notices);
        let commands = self.commands.clone();
        let spawned = std::thread::Builder::new()
            .name("engine-load".to_owned())
            .spawn(move || {
                let result = guarded(&notices, "Loading the speech model", || load(&wanted));
                let _ = commands.send(RuntimeCommand::EnginesLoaded { generation, result });
            });
        if let Err(e) = spawned {
            let error = FsError::from_io("app.thread", "Could not load the speech model", e);
            self.engines_loaded(generation, Err(error));
        }
    }

    fn engines_loaded(&mut self, generation: u64, result: Result<Option<Engines>, FsError>) {
        if generation != self.generation {
            // The settings changed while this was loading.
            return;
        }
        self.loading = false;
        self.engine_notice = None;
        let state = match result {
            Ok(Some(engines)) => {
                self.notices().clear(NoticeSource::Engine);
                let id = engines.primary.model_id().to_owned();
                self.runtime.set_engines(Some(engines));
                ModelState::Ready(id)
            }
            Ok(None) => ModelState::NotSelected,
            Err(e) => {
                log::error!("The speech model did not load: {e}");
                let notice = Notice::from_error(NoticeSource::Engine, NoticeSeverity::Error, &e);
                self.notices().clear(NoticeSource::Engine);
                self.notices().raise(notice.clone());
                self.engine_notice = Some(notice);
                ModelState::Failed
            }
        };
        self.emit(UiEvent::Model(state));
        let files = std::mem::take(&mut self.waiting_files);
        if !files.is_empty() {
            self.transcribe_files(files);
        }
    }

    /* ── Files ── */

    fn claim_files(&mut self) -> Result<FileLease, FsError> {
        let engines = self.runtime.engines().cloned().ok_or_else(|| {
            let why = if self.loading {
                "The speech model is still loading"
            } else {
                "No speech model is loaded"
            };
            FsError::new("engine.no_model", why)
        })?;
        self.runtime
            .claim(ExclusiveOwner::FileTranscription)
            .map_err(|e| FsError::new("app.busy", e.to_string()))?;
        self.file_cancel = Arc::new(AtomicBool::new(false));
        Ok(FileLease {
            settings: Arc::clone(self.runtime.settings()),
            engines,
            services: Arc::clone(self.runtime.services()),
            cancel: Arc::clone(&self.file_cancel),
            commands: self.commands.clone(),
        })
    }

    fn transcribe_files(&mut self, paths: Vec<PathBuf>) {
        let started = self.claim_files().and_then(|lease| {
            std::thread::Builder::new()
                .name("files".to_owned())
                .spawn(move || {
                    let _ = guarded(&lease.services.notices, "File transcription", || {
                        run_files(&lease, &paths);
                        Ok(())
                    });
                })
                .map_err(|e| {
                    FsError::from_io("app.thread", "Could not start the file transcription", e)
                })
        });
        if let Err(e) = started {
            self.notices().raise(Notice::from_error(
                NoticeSource::App,
                NoticeSeverity::Error,
                &e,
            ));
        }
    }
}

fn run_files(lease: &FileLease, paths: &[PathBuf]) {
    let subfolders = lease.settings.file_transcription.include_subfolders;
    let mut queue = FileTranscriptionQueue::new();
    let found: usize = paths.iter().map(|path| queue.add(path, subfolders)).sum();
    let notices = &lease.services.notices;
    if found == 0 {
        notices.raise(Notice::new(
            NoticeSource::App,
            "file.none",
            NoticeSeverity::Warning,
            "There is no supported audio file at this path",
        ));
        return;
    }
    let job = FileJob {
        services: &lease.services,
        settings: &lease.settings,
        engines: &lease.engines,
        decoder: &WavDecoder,
        cancel: &lease.cancel,
    };
    let done = queue.run(&job, &mut |progress| {
        log::debug!(
            "File job: {:?}, segment {} of {}",
            progress.status,
            progress.segment,
            progress.segments
        );
    });
    // A failed file raised its own notice.
    if done > 0 {
        notices.raise(Notice::new(
            NoticeSource::App,
            "file.done",
            NoticeSeverity::Info,
            format!("Transcribed {done} of {found} files"),
        ));
    }
}

/// The same settings, except that the text only goes back to the caller.
fn without_insertion(settings: &Settings) -> Arc<Settings> {
    let mut settings = settings.clone();
    settings.text.insert_method = InsertMethod::None;
    settings.text.append_markdown_path = None;
    for rule in settings.apps.values_mut() {
        rule.insert_method = None;
    }
    Arc::new(settings)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Mutex;

    use fs_app::session::{Capture, CapturedTake};
    use fs_core::{SttEngine, SttOptions, SttOutput};
    use fs_settings::AfterInsert;

    use super::*;

    struct FakeEngine;

    impl SttEngine for FakeEngine {
        fn model_id(&self) -> &str {
            "fake"
        }

        fn transcribe(&self, _: &[f32], _: &SttOptions) -> fs_core::Result<SttOutput> {
            Ok(SttOutput {
                text: "hello world".to_owned(),
                ..SttOutput::default()
            })
        }
    }

    struct FakeCapture;

    impl Capture for FakeCapture {
        fn start(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn stop(&mut self) -> Result<CapturedTake, FsError> {
            Ok(CapturedTake {
                samples: vec![0.1; 16_000],
                speech_ms: 1000,
                ..CapturedTake::default()
            })
        }

        fn cancel(&mut self) {}

        fn start_stream(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn drain_stream(&mut self, _: &mut Vec<f32>) {}

        fn stop_stream(&mut self, _: &mut Vec<f32>) {}

        fn apply_settings(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn close_if_idle(&mut self, _: &Settings, _: Instant) {}
    }

    #[derive(Default)]
    struct FakeDesktop(Mutex<Vec<String>>);

    impl Desktop for FakeDesktop {
        fn foreground_app(&self) -> Option<String> {
            None
        }

        fn insert(&self, text: &str, _: InsertMethod, _: AfterInsert) -> Result<(), FsError> {
            self.0.lock().expect("not poisoned").push(text.to_owned());
            Ok(())
        }

        fn replace(
            &self,
            _: &str,
            _: &str,
            _: InsertMethod,
            _: AfterInsert,
        ) -> Result<(), FsError> {
            Ok(())
        }
    }

    struct Bench {
        worker: Worker,
        inbox: mpsc::Receiver<RuntimeCommand>,
        desktop: Arc<FakeDesktop>,
        seen: Arc<Mutex<Vec<&'static str>>>,
    }

    fn name(event: &UiEvent) -> &'static str {
        match event {
            UiEvent::Recording(_) => "recording",
            UiEvent::Processing => "processing",
            UiEvent::Ended(TakeEnd::Delivered(_)) => "delivered",
            UiEvent::Ended(TakeEnd::Nothing) => "nothing",
            UiEvent::Ended(TakeEnd::Cancelled) => "cancelled",
            UiEvent::Ended(TakeEnd::Failed) => "failed",
            UiEvent::Notice(_) => "notice",
            UiEvent::Model(_) => "model",
            UiEvent::Indicator { .. } => "indicator",
        }
    }

    impl Bench {
        /// A worker whose model loads when `load` says so.
        fn new(load: LoadEngines) -> Self {
            let settings = Arc::new(Settings::default());
            let desktop = Arc::new(FakeDesktop::default());
            let services = Arc::new(Services {
                desktop: desktop.clone(),
                cleanup: None,
                post_process: None,
                merge: None,
                history: None,
                app_data: PathBuf::from("missing"),
                notices: Arc::new(NoticeManager::new()),
                ledger: Arc::new(FailureLedger::new()),
            });
            let (commands, inbox) = mpsc::channel();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let ui_seen = Arc::clone(&seen);
            let worker = Worker {
                runtime: AppRuntime::new(Arc::clone(&settings), services, Box::new(FakeCapture)),
                commands,
                ui: Arc::new(move |event: UiEvent| {
                    ui_seen.lock().expect("not poisoned").push(name(&event));
                }),
                tap: Arc::new(ScopeTap::new(&settings)),
                settings: Arc::new(SettingsCell::new(settings)),
                load,
                selection: None,
                generation: 0,
                loading: false,
                engine_notice: None,
                door_take: None,
                door: None,
                waiting_files: Vec::new(),
                file_cancel: Arc::new(AtomicBool::new(false)),
                writer: None,
                may_prune: false,
                paths: AppPaths::portable(Path::new("missing")),
                _llama: None,
            };
            Self {
                worker,
                inbox,
                desktop,
                seen,
            }
        }

        fn ready() -> Self {
            let mut bench = Self::new(Arc::new(|_: &EngineSelection| {
                Ok(Some(Engines {
                    primary: Arc::new(FakeEngine),
                    extras: Vec::new(),
                }))
            }));
            bench.worker.sync_engines();
            bench.pump();
            bench.seen.lock().expect("not poisoned").clear();
            bench
        }

        /// Handles the next message a worker thread sends.
        fn pump(&mut self) {
            let command = self
                .inbox
                .recv_timeout(Duration::from_secs(10))
                .expect("a worker answers");
            self.worker.on_command(command);
        }

        fn seen(&self) -> Vec<&'static str> {
            self.seen.lock().expect("not poisoned").clone()
        }

        fn inserted(&self) -> Vec<String> {
            self.desktop.0.lock().expect("not poisoned").clone()
        }

        fn toggle(&mut self) {
            self.worker
                .on_command(RuntimeCommand::External(TakeKind::Dictate));
        }
    }

    #[test]
    fn a_dictation_runs_from_trigger_to_insertion() {
        let mut bench = Bench::ready();
        bench.toggle();
        assert_eq!(bench.seen(), ["recording"]);
        bench.toggle();
        bench.pump();
        assert_eq!(bench.seen(), ["recording", "processing", "delivered"]);
        assert_eq!(bench.inserted().len(), 1);
    }

    #[test]
    fn cancelling_inserts_nothing() {
        let mut bench = Bench::ready();
        bench.toggle();
        bench.worker.on_command(RuntimeCommand::Cancel);
        assert_eq!(bench.seen(), ["recording", "cancelled"]);
        assert!(bench.inserted().is_empty());
        assert_eq!(bench.worker.runtime.stage(), Stage::Idle);
    }

    #[test]
    fn a_door_dictation_answers_the_caller_and_types_nothing() {
        let mut bench = Bench::ready();
        let (started, has_started) = mpsc::channel();
        let (text, answer) = mpsc::channel();
        bench.worker.on_command(RuntimeCommand::DoorStart {
            limit: Duration::from_secs(30),
            started,
            text,
        });
        assert!(has_started.recv().expect("answered").is_ok());
        bench.worker.on_command(RuntimeCommand::DoorStop);
        bench.pump();
        let text = answer.recv().expect("answered").expect("heard");
        assert!(text.to_lowercase().contains("hello world"), "{text}");
        assert!(bench.inserted().is_empty());
        assert!(bench.worker.door_take.is_none());
    }

    #[test]
    fn the_door_cannot_cancel_the_users_own_dictation() {
        let mut bench = Bench::ready();
        bench.toggle();
        bench.worker.on_command(RuntimeCommand::DoorCancel);
        assert!(matches!(bench.worker.runtime.stage(), Stage::Recording(_)));
        let (started, has_started) = mpsc::channel();
        bench.worker.on_command(RuntimeCommand::DoorStart {
            limit: Duration::from_secs(30),
            started,
            text: mpsc::channel().0,
        });
        let refused = has_started.recv().expect("answered").expect_err("busy");
        assert_eq!(refused.code(), "door.busy");
    }

    #[test]
    fn a_take_during_loading_says_that_it_is_loading() {
        let (release, wait) = mpsc::channel::<()>();
        let wait = Mutex::new(wait);
        let mut bench = Bench::new(Arc::new(move |_: &EngineSelection| {
            let _ = wait.lock().expect("not poisoned").recv();
            Ok(None)
        }));
        bench.worker.sync_engines();
        bench.toggle();
        let headline = bench.worker.notices().headline().expect("a notice is up");
        assert_eq!(headline.code.as_str(), "engine.loading");
        release.send(()).expect("the loader waits");
        bench.pump();
        assert!(!bench.worker.loading);
    }

    #[test]
    fn a_failed_load_is_explained_and_tried_again() {
        let mut bench = Bench::new(Arc::new(|_: &EngineSelection| {
            Err(FsError::new("engine.model_missing", "not downloaded"))
        }));
        bench.worker.sync_engines();
        bench.pump();
        let code = |bench: &Bench| {
            let headline = bench.worker.notices().headline().expect("a notice is up");
            headline.code.as_str().to_owned()
        };
        assert_eq!(code(&bench), "engine.model_missing");
        bench.toggle();
        assert_eq!(code(&bench), "engine.model_missing");
        assert!(bench.worker.loading, "a second attempt is running");
    }

    #[test]
    fn a_file_lease_keeps_dictation_out_until_it_is_dropped() {
        let mut bench = Bench::ready();
        let (reply, answer) = mpsc::channel();
        bench.worker.on_command(RuntimeCommand::Claim(reply));
        let lease = answer.recv().expect("answered").expect("claimed");
        bench.toggle();
        assert_eq!(bench.worker.runtime.stage(), Stage::Idle);
        drop(lease);
        bench.pump();
        bench.toggle();
        assert!(matches!(bench.worker.runtime.stage(), Stage::Recording(_)));
    }

    #[test]
    fn no_recording_is_deleted_earlier_than_asked() {
        use RecordingRetentionPeriod as Period;
        let cases = [
            (HistoryRetention::Months1, Period::Months3),
            (HistoryRetention::Days(1), Period::Days3),
            (HistoryRetention::Days(4), Period::Weeks2),
            (HistoryRetention::Days(15), Period::Months3),
            (HistoryRetention::Days(91), Period::Never),
        ];
        for (setting, period) in cases {
            assert_eq!(retention_period(setting), period);
        }
    }

    #[test]
    fn a_first_start_uses_defaults_and_may_save_them() {
        let paths = AppPaths::portable(Path::new("this-folder-does-not-exist"));
        let loaded = load_settings(&paths, &FailureLedger::new());
        assert_eq!(loaded.settings, Settings::default());
        assert!(loaded.may_save && loaded.may_prune);
        assert!(loaded.problem.is_none());
    }
}
