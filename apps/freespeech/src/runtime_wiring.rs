//! The application without its windows: settings, history, models, microphone,
//! hotkeys, paste, `llama-server` and the door, all driven from one `runtime`
//! thread.
//!
//! The shell sends [`RuntimeCommand`]s through [`Runtime`] and gets
//! [`UiEvent`]s back. Nothing here waits for the UI thread, and the UI thread
//! never waits for anything here except at shutdown. Transcription, model
//! loading and file jobs each get a short-lived thread of their own.

pub mod audio;
pub mod brain;
pub mod desktop;
pub mod door;
pub mod engines;
pub mod live;
pub mod typing;
pub mod voice;

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use fs_app::coordinator::{ExclusiveOwner, InputEdge, Stage, TakeKind};
use fs_app::door::{DiscoveryGuard, DoorServer};
use fs_app::llm::LlamaSupervisor;
use fs_app::notices::{NoticeManager, NoticeUpdate};
use fs_app::session::files::{
    AudioDecoder as _, FileJob, FileProgress, FileTranscriptionQueue, WavDecoder,
    segment_boundaries,
};
use fs_app::session::live_mode::LiveModeSnapshot;
use fs_app::session::pipeline::{Delivery, Engines, Services, TakeOutcome, transcribe_all};
use fs_app::session::streaming::{LiveStreamSnapshot, MultiSttSlotStatus};
use fs_app::session::{AppRuntime, Desktop, PendingTake, RecorderCapture, RuntimeEvent};
use fs_audio::AudioPlayer;
use fs_core::{FailureLedger, FsError, Notice, NoticeSeverity, NoticeSource};
use fs_platform::hotkey::{HotkeyActionEvent, HotkeyBackend, HotkeyService, binding};
use fs_platform::paste::PasteWorker;
use fs_platform::paths::AppPaths;
use fs_settings::{HistoryRetention, InsertMethod, Settings};
use fs_store::{
    DEFAULT_WRITER_QUEUE_CAPACITY, HistoryStore, HistoryWriter, RecordingRetentionPeriod,
};

use audio::{ScopeTap, TapOwner, build_recorder, voice_detector};
use brain::Brain;
use desktop::{PasteDesktop, SettingsCell};
use door::AppDoor;
use engines::{EngineLoader, EngineSelection, StreamSource};
use live::{LIVE_TICK, LiveSession, Preview, take_snapshot};
use typing::{TypedDesktop, Typing, Typist};
use voice::Voice;

use crate::models;

/// How often an idle runtime looks whether the microphone may close.
const IDLE_TICK: Duration = Duration::from_secs(2);

/// How long a local model server may take to load its model.
pub const LLAMA_START: Duration = Duration::from_secs(180);

/// How long quitting waits for texts that are still being written.
const DRAIN: Duration = Duration::from_secs(5);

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

/// Opens the history. The first time may upgrade the database, which two
/// threads must not do at once, so they take turns.
pub fn open_history(paths: &AppPaths) -> Result<HistoryStore, FsError> {
    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    HistoryStore::open(paths.history_db(), paths.recordings())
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
    /// What was heard of the current take so far, at most 30 times a second.
    Live(Box<LiveStreamSnapshot>),
    /// A Live Mode session started, moved on or ended.
    LiveSession(Box<LiveModeSnapshot>),
    File(FileProgress),
    /// No file job is running any more.
    FilesEnded,
    /// The last take was corrected where it had been inserted.
    Fixed {
        before: String,
        after: String,
        /// Words that now belong in the dictionary.
        learned: Vec<String>,
    },
    /// The shortcut for correcting the last take was pressed.
    FixRequested,
    /// The last take could not be corrected in place; a notice says why.
    FixFailed(String),
    /// The text of a history entry changed.
    HistoryChanged,
    /// The app started or stopped speaking on someone else's request.
    Speaking(bool),
    /// An agent picked this downloaded model to dictate with.
    ModelSelected(String),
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
    TranscribeFiles(Vec<PathBuf>),
    CancelFiles,
    DeleteHistory(i32),
    /// Transcribes the recording of a history entry again.
    RetryHistory {
        id: i32,
        recording: PathBuf,
    },
    UnloadModel,
    /// What a preview heard of take number `take` so far.
    PreviewText {
        take: u64,
        committed: String,
        partial: String,
    },
    StartLiveMode,
    StopLiveMode,
    ExportLiveMode(PathBuf),
    /// A Live Mode segment was transcribed.
    SegmentText {
        session: u64,
        seq: u64,
        text: String,
    },
    /// The last take should have read this.
    FixLastTake(String),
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
    desktop: Arc<dyn Desktop>,
    brain: Brain,
    voice: Arc<Voice>,
    player: Arc<AudioPlayer>,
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
        let paste = Arc::new(PasteDesktop::new(paste, Arc::clone(&settings)));
        let typist = Typist::new(paste.clone());
        let desktop: Arc<dyn Desktop> = paste;
        let brain = Brain::new();
        let player = Arc::new(AudioPlayer::new());
        let voice = Arc::new(Voice::new(
            paths.data.clone(),
            Arc::clone(&settings),
            Arc::clone(&player),
            Arc::clone(tap.speaking()),
        ));

        let boot = Boot {
            settings: Arc::clone(&settings),
            may_prune: loaded.may_prune,
            paths,
            tap,
            ledger,
            notices: Arc::clone(&notices),
            desktop: Arc::clone(&desktop),
            typist,
            commands: commands.clone(),
            ui,
            brain: brain.clone(),
            voice: Arc::clone(&voice),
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
            desktop,
            brain,
            voice,
            player,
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

    /// Transcribes files and folders as one job.
    pub fn transcribe_files(&self, paths: Vec<PathBuf>) {
        self.send(RuntimeCommand::TranscribeFiles(paths));
    }

    pub fn cancel_files(&self) {
        self.send(RuntimeCommand::CancelFiles);
    }

    pub fn delete_history(&self, id: i32) {
        self.send(RuntimeCommand::DeleteHistory(id));
    }

    pub fn retry_history(&self, id: i32, recording: PathBuf) {
        self.send(RuntimeCommand::RetryHistory { id, recording });
    }

    pub fn start_live_mode(&self) {
        self.send(RuntimeCommand::StartLiveMode);
    }

    pub fn stop_live_mode(&self) {
        self.send(RuntimeCommand::StopLiveMode);
    }

    pub fn export_live_mode(&self, target: PathBuf) {
        self.send(RuntimeCommand::ExportLiveMode(target));
    }

    /// Replaces the last take where it was inserted. Its application must have
    /// the focus again by now.
    pub fn fix_last_take(&self, replacement: String) {
        self.send(RuntimeCommand::FixLastTake(replacement));
    }

    /// Inserts text like a take would. It blocks, so call it from a worker
    /// thread.
    pub fn desktop(&self) -> &Arc<dyn Desktop> {
        &self.desktop
    }

    pub fn brain(&self) -> &Brain {
        &self.brain
    }

    pub fn voice(&self) -> &Arc<Voice> {
        &self.voice
    }

    pub fn player(&self) -> &Arc<AudioPlayer> {
        &self.player
    }

    /// Unloads the active speech engines to release memory when idle.
    pub fn unload_model(&self) {
        self.send(RuntimeCommand::UnloadModel);
    }

    /// Applies changed settings. Saving them is the caller's job.
    pub fn set_settings(&self, settings: Arc<Settings>) {
        let previous = self.settings.get();
        if previous.input != settings.input
            || previous.multi_stt.enabled != settings.multi_stt.enabled
        {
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

    pub fn notices(&self) -> &Arc<NoticeManager> {
        &self.notices
    }
}

impl Drop for Runtime {
    /// Waits for the thread, so the microphone is closed, `llama-server` is
    /// stopped and the history is written out.
    fn drop(&mut self) {
        self.voice.stop();
        self.player.stop();
        let _ = self.commands.send(RuntimeCommand::Shutdown);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!("The runtime thread panicked");
        }
        self.brain.llama.stop();
        self.brain.litert.stop();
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
        (binding::LIVE_MODE, input.live_mode_hotkey.as_deref()),
        (
            binding::FIX_LAST_TAKE,
            input.fix_last_take_hotkey.as_deref(),
        ),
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

/// What the runtime thread builds itself from.
struct Boot {
    settings: Arc<SettingsCell>,
    may_prune: bool,
    paths: AppPaths,
    tap: Arc<ScopeTap>,
    ledger: Arc<FailureLedger>,
    notices: Arc<NoticeManager>,
    desktop: Arc<dyn Desktop>,
    typist: Typist,
    commands: mpsc::Sender<RuntimeCommand>,
    ui: UiSink,
    brain: Brain,
    voice: Arc<Voice>,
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
        // Each take resolves its providers again from its own settings; see
        // `Worker::services_for`.
        let services = Arc::new(Services {
            desktop: Arc::clone(&self.desktop),
            cleanup: self.brain.completion(&settings, true),
            post_process: self.brain.completion(&settings, false),
            merge: self.brain.completion(&settings, false),
            history,
            app_data: self.paths.data.clone(),
            notices: Arc::clone(&self.notices),
            ledger: Arc::clone(&self.ledger),
        });
        if settings.llama.autostart {
            autostart_llama(
                Arc::clone(&self.brain.llama),
                Arc::clone(&settings),
                Arc::clone(&self.ledger),
            );
        }

        let recorder = build_recorder(&settings, &self.tap, TapOwner::Dictation, &self.ledger);
        let mut runtime = AppRuntime::new(
            Arc::clone(&settings),
            services,
            Box::new(RecorderCapture::new(recorder)),
        );
        let live_ui = Arc::clone(&self.ui);
        runtime.set_live_stream_sink(Some(Arc::new(move |snapshot: LiveStreamSnapshot| {
            live_ui(UiEvent::Live(Box::new(snapshot)));
        })));
        let loader = EngineLoader::new(
            self.paths.models(),
            self.paths.data.clone(),
            Arc::clone(&self.ledger),
        );
        let stream_source = loader.stream_source();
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
            waiting: VecDeque::new(),
            live_waiting: false,
            file_cancel: Arc::new(AtomicBool::new(false)),
            writer,
            may_prune: self.may_prune,
            paths: self.paths,
            brain: Some(self.brain),
            voice: Some(self.voice),
            unloaded: false,
            take: CurrentTake::default(),
            stream_source: Some(stream_source),
            typist: Some(self.typist),
            live: None,
            live_count: 0,
            last_entry: None,
        }
    }

    /// Dictation works without a history, so a broken one is only reported.
    fn open_history(&self) -> Option<HistoryStore> {
        open_history(&self.paths)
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
            // Waiting is what notices that the server became ready.
            let started = llama
                .start(&settings.llama)
                .and_then(|()| llama.wait_ready(LLAMA_START, &AtomicBool::new(false)));
            if let Err(e) = started {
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

/// A job that needs the recognizers to itself.
enum FileWork {
    Transcribe(Vec<PathBuf>),
    Retry { id: i32, recording: PathBuf },
}

/// What was heard of the take in progress, for the overlay.
struct CurrentTake {
    /// Counts the takes, so a late preview text can be told from a current one.
    number: u64,
    kind: TakeKind,
    started: Instant,
    recording: bool,
    committed: String,
    partial: String,
    preview: Option<Preview>,
    /// Types what the preview hears, until the take's own thread has the text.
    typing: Option<Typing>,
}

impl Default for CurrentTake {
    fn default() -> Self {
        Self {
            number: 0,
            kind: TakeKind::Dictate,
            started: Instant::now(),
            recording: false,
            committed: String::new(),
            partial: String::new(),
            preview: None,
            typing: None,
        }
    }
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
    /// Jobs that arrived before the recognizers were ready or free.
    waiting: VecDeque<FileWork>,
    /// Live Mode was asked for while the model was loading.
    live_waiting: bool,
    file_cancel: Arc<AtomicBool>,
    writer: Option<HistoryWriter>,
    may_prune: bool,
    paths: AppPaths,
    brain: Option<Brain>,
    voice: Option<Arc<Voice>>,
    /// The selected model was dropped to free its memory. It is loaded again
    /// when a take needs it.
    unloaded: bool,
    take: CurrentTake,
    stream_source: Option<Arc<StreamSource>>,
    typist: Option<Typist>,
    /// The Live Mode session that is running, or the last one, which can still
    /// be exported.
    live: Option<LiveSession>,
    live_count: u64,
    /// The history entry of the take that can still be corrected in place.
    last_entry: Option<i32>,
}

impl Worker {
    fn run(mut self, inbox: &mpsc::Receiver<RuntimeCommand>) {
        self.apply_settings(self.settings.get());
        self.prune();
        loop {
            let longest = if self.is_live() { LIVE_TICK } else { IDLE_TICK };
            let door_stop = self.door_take.as_ref().and_then(|take| take.stop_at);
            let wait = [self.runtime.next_deadline(), door_stop]
                .into_iter()
                .flatten()
                .min()
                .map_or(longest, |at| {
                    at.saturating_duration_since(Instant::now()).min(longest)
                });
            match inbox.recv_timeout(wait) {
                Ok(RuntimeCommand::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Ok(command) => self.on_command(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(brain) = &self.brain {
                        brain.litert.idle_tick(Instant::now());
                    }
                }
            }
            self.on_time(Instant::now());
        }
        self.drain(inbox);
        // A door request waiting for its text gets an error instead.
        self.door_take = None;
        self.door = None;
        if let Some(writer) = self.writer.take() {
            writer.shutdown();
        }
    }

    /// Only an active recording is cancelled at the end. Texts that are on their
    /// way get a moment, so quitting never discards what was already said.
    fn drain(&mut self, inbox: &mpsc::Receiver<RuntimeCommand>) {
        self.waiting.clear();
        if matches!(self.runtime.stage(), Stage::Recording(_)) {
            self.cancel();
        }
        self.file_cancel.store(true, Ordering::Release);
        self.stop_live();
        let deadline = Instant::now() + DRAIN;
        while matches!(self.runtime.stage(), Stage::Processing(_))
            || self.live.as_ref().is_some_and(LiveSession::is_finishing)
        {
            match inbox.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(
                    command @ (RuntimeCommand::TakeDone(_)
                    | RuntimeCommand::SegmentText { .. }
                    | RuntimeCommand::EnginesLoaded { .. }),
                ) => self.on_command(command),
                Ok(_) => {}
                Err(_) => {
                    log::warn!("A recording was still being transcribed at shutdown");
                    self.cancel();
                    break;
                }
            }
        }
    }

    fn emit(&self, event: UiEvent) {
        (self.ui)(event);
    }

    fn notices(&self) -> &NoticeManager {
        &self.runtime.services().notices
    }

    fn report(&self, source: NoticeSource, error: &FsError) {
        self.notices()
            .raise(Notice::from_error(source, NoticeSeverity::Error, error));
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
        if self.is_live() {
            self.pump_live(now);
        }
        self.runtime.idle_tick(now);
        if self.runtime.take_unloaded_on_idle() {
            self.unloaded = true;
            self.emit(UiEvent::Model(ModelState::NotSelected));
        }
        self.start_waiting();
    }

    fn on_command(&mut self, command: RuntimeCommand) {
        match command {
            RuntimeCommand::Hotkey(event) => self.on_hotkey(&event),
            RuntimeCommand::External(kind) => {
                self.wake();
                self.input(InputEdge::external(kind));
            }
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
                self.wake();
                // An answer nobody waits for drops the lease, which releases it.
                let _ = reply.send(self.claim_files());
            }
            RuntimeCommand::Release => {
                self.runtime.release(ExclusiveOwner::FileTranscription);
                self.sync_engines();
            }
            RuntimeCommand::TranscribeFiles(paths) => {
                self.queue_work(FileWork::Transcribe(paths));
            }
            RuntimeCommand::RetryHistory { id, recording } => {
                self.queue_work(FileWork::Retry { id, recording });
            }
            RuntimeCommand::CancelFiles => {
                self.file_cancel.store(true, Ordering::Release);
                self.waiting
                    .retain(|work| !matches!(work, FileWork::Transcribe(_)));
                // A running job says so itself once it stopped.
                if self.runtime.exclusive_owner() != Some(ExclusiveOwner::FileTranscription) {
                    self.emit(UiEvent::FilesEnded);
                }
            }
            RuntimeCommand::PreviewText {
                take,
                committed,
                partial,
            } => {
                if take == self.take.number && self.take.recording {
                    if let Some(typing) = &self.take.typing {
                        // The two halves of one text, cut anywhere.
                        typing.heard(format!("{committed}{partial}"));
                    }
                    self.take.committed = committed;
                    self.take.partial = partial;
                    self.show_take(&MultiSttSlotStatus::Pending, false);
                }
            }
            RuntimeCommand::StartLiveMode => self.start_live(),
            RuntimeCommand::StopLiveMode => self.stop_live(),
            RuntimeCommand::ExportLiveMode(target) => self.export_live(&target),
            RuntimeCommand::SegmentText { session, seq, text } => {
                self.segment_text(session, seq, &text);
            }
            RuntimeCommand::FixLastTake(text) => self.fix_last_take(text),
            RuntimeCommand::DeleteHistory(id) => {
                if let Some(writer) = &self.writer
                    && let Err(e) = writer.delete_entry(id, Duration::from_secs(2))
                {
                    log::warn!("Delete history entry {id} failed: {e}");
                }
            }
            RuntimeCommand::UnloadModel => self.unload(),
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
            binding::LIVE_MODE => {
                if event.pressed && self.is_live() {
                    self.stop_live();
                } else if event.pressed {
                    self.start_live();
                }
                return;
            }
            binding::FIX_LAST_TAKE => {
                if event.pressed {
                    self.emit(UiEvent::FixRequested);
                }
                return;
            }
            other => {
                log::debug!("No action for the shortcut {other}");
                return;
            }
        };
        if event.pressed {
            self.wake();
        }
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
            None => {
                // Stopped before the model was ready: the recording waits for it.
                if self.take.recording && self.runtime.has_deferred_take() {
                    self.recording_stopped();
                    self.emit(UiEvent::Processing);
                }
            }
            Some(RuntimeEvent::Recording(kind)) => {
                self.tap.set_dictating(true);
                self.take = CurrentTake {
                    number: self.take.number + 1,
                    kind,
                    recording: true,
                    ..CurrentTake::default()
                };
                self.emit(UiEvent::Recording(kind));
                self.start_preview();
                if self.loading {
                    self.show_engine_notice();
                }
            }
            Some(RuntimeEvent::Process(pending)) => {
                if self.take.recording {
                    self.recording_stopped();
                    self.emit(UiEvent::Processing);
                }
                self.run_take(*pending);
            }
            Some(RuntimeEvent::Cancelled(_)) => {
                self.recording_stopped();
                // While a take is processed, its own thread does this.
                if let Some(typing) = self.take.typing.take() {
                    typing.erase();
                }
                self.answer_door(Err(cancelled()));
                self.emit(UiEvent::Ended(TakeEnd::Cancelled));
            }
            Some(RuntimeEvent::Refused(_, owner)) => {
                let why = match owner {
                    ExclusiveOwner::FileTranscription => {
                        "Files are being transcribed; dictation is available afterwards"
                    }
                    ExclusiveOwner::LiveMode => "Live Mode is running; stop it to dictate",
                };
                self.notices().raise(Notice::new(
                    NoticeSource::App,
                    "app.busy",
                    NoticeSeverity::Warning,
                    why,
                ));
            }
            Some(RuntimeEvent::StartFailed(_)) => {
                self.explain_missing_engines();
                self.emit(UiEvent::Ended(TakeEnd::Failed));
            }
        }
    }

    /// The microphone is closed; the preview has nothing more to hear.
    fn recording_stopped(&mut self) {
        self.tap.set_dictating(false);
        self.take.recording = false;
        self.take.preview = None;
    }

    /// Replaces any other notice about the recognizers with the known reason.
    fn show_engine_notice(&self) {
        if let Some(notice) = self.engine_notice.clone() {
            self.notices().clear(NoticeSource::Engine);
            self.notices().raise(notice);
        }
    }

    /// Replaces the generic "no model" notice with the real reason, and tries a
    /// failed load again: the file may be there by now.
    fn explain_missing_engines(&mut self) {
        if self.runtime.engines().is_some() {
            return;
        }
        self.show_engine_notice();
        if !self.loading {
            self.reload();
        }
    }

    /* ── Takes ── */

    fn run_take(&mut self, mut pending: PendingTake) {
        if let Some(door) = &mut self.door_take {
            door.stop_at = None;
            pending.context.settings = without_insertion(&pending.context.settings);
        }
        if pending.context.kind == TakeKind::MultiStt {
            self.show_take(&MultiSttSlotStatus::Streaming, true);
        }
        // Another provider picked since the last take is used from this one on.
        let services = match &self.brain {
            Some(brain) => brain.services(self.runtime.services(), &pending.context.settings),
            None => Arc::clone(self.runtime.services()),
        };
        let typed = self
            .take
            .typing
            .take()
            .map(|typing| Arc::new(TypedDesktop::new(Arc::clone(&services.desktop), typing)));
        let services = match &typed {
            Some(typed) => with_desktop(&services, typed.clone()),
            None => services,
        };
        let commands = self.commands.clone();
        let spawned = std::thread::Builder::new()
            .name("take".to_owned())
            .spawn(move || {
                let result = guarded(&services.notices, "Transcription", || {
                    pending.run(&services)
                });
                // After an error, what was typed is all there is, so it stays.
                if let Some(typed) = &typed
                    && matches!(result, Ok(TakeOutcome::Cancelled | TakeOutcome::NoSpeech))
                {
                    typed.erase();
                }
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

    /// Shows the text while it is being spoken, when the model can do that.
    fn start_preview(&mut self) {
        if self.take.kind == TakeKind::MultiStt {
            self.show_take(&MultiSttSlotStatus::Pending, true);
        }
        let (Some(source), Some(engines)) = (&self.stream_source, self.runtime.engines()) else {
            return;
        };
        let model_id = engines.primary.model_id();
        if !models::can_stream(model_id) {
            return;
        }
        let Some(engine) = source.get() else {
            return;
        };
        let started = Preview::start(
            engine,
            model_id,
            Arc::clone(self.tap.chunks()),
            self.runtime.settings(),
            &self.runtime.services().ledger,
            self.take.number,
            self.commands.clone(),
        );
        match started {
            Ok(preview) => {
                self.take.preview = Some(preview);
                self.start_typing();
            }
            Err(e) => log::warn!("No live preview for this take: {e}"),
        }
    }

    /// Types the preview into the focused application, if the user wants that
    /// there. Only a plain dictation: what the other kinds insert is another
    /// text than the one that is heard, and the door's goes to its caller.
    fn start_typing(&mut self) {
        let Some(typist) = &self.typist else {
            return;
        };
        if self.take.kind != TakeKind::Dictate || self.door_take.is_some() {
            return;
        }
        let app = self.runtime.services().desktop.foreground_app();
        let rule = self.runtime.settings().resolve_text_for_app(app.as_deref());
        if rule.insert_method != InsertMethod::DirectStreaming {
            return;
        }
        match typist.start(app) {
            Ok(typing) => self.take.typing = Some(typing),
            Err(e) => log::warn!("This take is not typed live: {e}"),
        }
    }

    fn show_take(&mut self, status: &MultiSttSlotStatus, now: bool) {
        let snapshot = take_snapshot(
            self.take.kind,
            self.runtime.engines(),
            self.take.committed.clone(),
            self.take.partial.clone(),
            self.take.started.elapsed(),
            status,
        );
        self.runtime
            .emit_live_snapshot(snapshot, now, Instant::now());
    }

    /// Corrects the last take where it was inserted, and in the history.
    fn fix_last_take(&mut self, text: String) {
        let before = self.runtime.last_take().unwrap_or_default().to_owned();
        match self.runtime.fix_last_take(&text, Instant::now()) {
            Ok(learned) => {
                let history = self.runtime.services().history.as_ref();
                if let (Some(history), Some(id)) = (history, self.last_entry)
                    && let Err(e) = history.update_entry_text(id, &text, None)
                {
                    log::warn!("The correction is not in the history: {e}");
                }
                self.emit(UiEvent::Fixed {
                    before,
                    after: text,
                    learned: learned.into_iter().map(|fix| fix.meant).collect(),
                });
            }
            Err(e) => {
                self.report(NoticeSource::App, &e);
                self.emit(UiEvent::FixFailed(text));
            }
        }
    }

    fn take_done(&mut self, result: TakeResult) {
        // Only an inserted take can be corrected; the runtime knows which was.
        if let Ok(TakeOutcome::Delivered(delivery)) = &result {
            self.last_entry = delivery.history_id;
        }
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
        self.wake();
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
        let door = AppDoor::new(
            self.commands.clone(),
            Arc::clone(&self.settings),
            Arc::clone(&self.ui),
            Arc::clone(&self.tap),
            Arc::clone(self.runtime.services()),
            self.paths.models(),
        );
        let server = DoorServer::start(Arc::new(door.with_voice(self.voice.clone())))?;
        let guard = server.publish(&self.paths.door_discovery())?;
        log::info!("The door listens on {}", server.address());
        Ok((guard, server))
    }

    fn status(&self) -> serde_json::Value {
        let stage = match self.runtime.stage() {
            Stage::Idle => match self.runtime.exclusive_owner() {
                Some(ExclusiveOwner::FileTranscription) => "transcribing_files",
                Some(ExclusiveOwner::LiveMode) => "live",
                None => "idle",
            },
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
        // A dictation may start now; it is transcribed once the model is ready.
        self.runtime.set_model_loading(true);
        self.generation += 1;
        self.loading = true;
        self.unloaded = false;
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
        let (engines, state) = match result {
            Ok(Some(engines)) => {
                let id = engines.primary.model_id().to_owned();
                (Some(engines), ModelState::Ready(id))
            }
            Ok(None) => (None, ModelState::NotSelected),
            Err(e) => {
                log::error!("The speech model did not load: {e}");
                let notice = Notice::from_error(NoticeSource::Engine, NoticeSeverity::Error, &e);
                self.engine_notice = Some(notice);
                (None, ModelState::Failed)
            }
        };
        let event = self.runtime.finish_model_loading(engines);
        // Something was recorded, or still is, that no model will transcribe.
        let recording = matches!(self.runtime.stage(), Stage::Recording(_));
        let lost = self.runtime.engines().is_none() && (event.is_some() || recording);
        self.notices().clear(NoticeSource::Engine);
        if self.engine_notice.is_some() {
            self.show_engine_notice();
        } else if lost {
            self.notices().raise(
                Notice::new(
                    NoticeSource::Engine,
                    "engine.no_model",
                    NoticeSeverity::Error,
                    "No speech model is selected, so the recording was not transcribed",
                )
                .with_remedy("Pick a model in the settings"),
            );
        }
        self.emit(UiEvent::Model(state));
        self.react(event);
        if lost && recording {
            let event = self.runtime.cancel();
            self.react(event);
        }
        self.start_waiting();
    }

    /// Loads the selected models again.
    fn reload(&mut self) {
        self.selection = None;
        self.sync_engines();
    }

    /// Something is about to need the model that was dropped while idle.
    fn wake(&mut self) {
        if self.unloaded {
            self.reload();
        }
    }

    /// Frees the models' memory until something needs them again.
    fn unload(&mut self) {
        if self.runtime.stage() != Stage::Idle || self.runtime.exclusive_owner().is_some() {
            log::debug!("The model is in use and stays loaded");
            return;
        }
        // What is being loaded is not wanted any more.
        self.generation += 1;
        self.loading = false;
        self.engine_notice = None;
        self.runtime.set_engines(None);
        self.runtime.set_model_loading(false);
        self.unloaded = self
            .selection
            .as_ref()
            .is_some_and(EngineSelection::names_a_model);
        self.emit(UiEvent::Model(ModelState::NotSelected));
    }

    fn engines(&self) -> Result<Engines, FsError> {
        self.runtime.engines().cloned().ok_or_else(|| {
            let why = self.engine_notice.as_ref().map_or_else(
                || "No speech model is loaded".to_owned(),
                |notice| notice.message.clone(),
            );
            FsError::new("engine.no_model", why)
        })
    }

    /* ── Live Mode ── */

    fn is_live(&self) -> bool {
        self.live.as_ref().is_some_and(LiveSession::is_recording)
    }

    fn start_live(&mut self) {
        if self.is_live() {
            return;
        }
        if self.runtime.engines().is_none() && !self.loading {
            self.reload();
        }
        if self.loading {
            self.live_waiting = true;
        } else {
            self.begin_live();
        }
    }

    fn begin_live(&mut self) {
        if let Err(e) = self.try_begin_live() {
            self.report(NoticeSource::App, &e);
        }
        self.show_live(Instant::now());
    }

    fn try_begin_live(&mut self) -> Result<(), FsError> {
        if self.live.as_ref().is_some_and(LiveSession::is_finishing) {
            return Err(FsError::new(
                "live.finishing",
                "The last session is still being written",
            ));
        }
        let engines = self.engines()?;
        let settings = Arc::clone(self.runtime.settings());
        let ledger = Arc::clone(&self.runtime.services().ledger);
        let detector = settings
            .input
            .vad_enabled
            .then(|| voice_detector(settings.input.vad_threshold, &ledger));
        self.runtime.start_live_mode(detector)?;
        self.live_count += 1;
        let commands = self.commands.clone();
        match LiveSession::start(self.live_count, settings, engines, ledger, commands) {
            Ok(session) => {
                self.tap.set_dictating(true);
                self.live = Some(session);
                Ok(())
            }
            Err(e) => {
                let _ = self.runtime.stop_live_mode();
                Err(FsError::from_io(
                    "app.thread",
                    "Could not start Live Mode",
                    e,
                ))
            }
        }
    }

    /// Writes what was heard and hands complete segments to the recognizer.
    fn pump_live(&mut self, now: Instant) {
        loop {
            match self.runtime.pump_live() {
                Ok(Some(segment)) => {
                    if let Some(live) = &mut self.live {
                        live.transcribe(segment);
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    self.report(NoticeSource::App, &e);
                    self.stop_live();
                    return;
                }
            }
        }
        if self.live.as_mut().is_some_and(|live| live.is_due(now)) {
            self.show_live(now);
        }
    }

    fn stop_live(&mut self) {
        self.live_waiting = false;
        self.tap.set_dictating(false);
        let Some(live) = self.live.as_mut().filter(|live| live.is_recording()) else {
            return;
        };
        match self.runtime.stop_live_mode() {
            Ok(Some((session, last))) => live.stop(session, last),
            Ok(None) => live.abandon(),
            Err(e) => {
                live.abandon();
                self.report(NoticeSource::App, &e);
            }
        }
        self.show_live(Instant::now());
        self.sync_engines();
    }

    fn segment_text(&mut self, session: u64, seq: u64, text: &str) {
        let Some(live) = self.live.as_mut().filter(|live| live.id == session) else {
            return;
        };
        if let Err(e) = live.complete(self.runtime.live_mode(), seq, text) {
            self.report(NoticeSource::App, &e);
        }
        self.show_live(Instant::now());
    }

    fn show_live(&self, now: Instant) {
        let mut snapshot = self.runtime.live_mode_snapshot(now);
        if !snapshot.active
            && let Some(stopped) = self.live.as_ref().and_then(|live| live.snapshot(now))
        {
            snapshot = stopped;
        }
        self.emit(UiEvent::LiveSession(Box::new(snapshot)));
    }

    fn export_live(&mut self, target: &Path) {
        let exported = match &self.live {
            Some(live) if !live.is_recording() => live.export(target),
            _ => self.runtime.export_live_markdown(target),
        };
        match exported {
            Ok(path) => {
                self.notices().raise(Notice::new(
                    NoticeSource::App,
                    "live.exported",
                    NoticeSeverity::Info,
                    format!("The session was exported to {}", path.display()),
                ));
            }
            Err(e) => self.report(NoticeSource::App, &e),
        }
    }

    /* ── Files ── */

    fn queue_work(&mut self, work: FileWork) {
        if self.runtime.engines().is_none() && !self.loading {
            self.reload();
        }
        self.waiting.push_back(work);
        self.start_waiting();
    }

    /// Starts what waited for the recognizers, once they are there and free.
    fn start_waiting(&mut self) {
        if self.loading {
            return;
        }
        if std::mem::take(&mut self.live_waiting) {
            self.begin_live();
        }
        while self.runtime.stage() == Stage::Idle
            && self.runtime.exclusive_owner().is_none()
            && let Some(work) = self.waiting.pop_front()
        {
            self.start_work(work);
        }
    }

    fn claim_files(&mut self) -> Result<FileLease, FsError> {
        let engines = self.engines()?;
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

    fn start_work(&mut self, work: FileWork) {
        let is_queue = matches!(work, FileWork::Transcribe(_));
        let ui = Arc::clone(&self.ui);
        let started = self.claim_files().and_then(|lease| {
            std::thread::Builder::new()
                .name("files".to_owned())
                .spawn(move || {
                    let _ = guarded(&lease.services.notices, "File transcription", || {
                        work.run(&lease, &ui);
                        Ok(())
                    });
                    if is_queue {
                        ui(UiEvent::FilesEnded);
                    }
                })
                .map_err(|e| {
                    FsError::from_io("app.thread", "Could not start the file transcription", e)
                })
        });
        if let Err(e) = started {
            self.report(NoticeSource::App, &e);
            if is_queue {
                self.emit(UiEvent::FilesEnded);
            }
        }
    }
}

impl FileWork {
    fn run(&self, lease: &FileLease, ui: &UiSink) {
        match self {
            Self::Transcribe(paths) => run_files(lease, paths, ui),
            Self::Retry { id, recording } => match retry(lease, *id, recording) {
                Ok(()) => ui(UiEvent::HistoryChanged),
                Err(e) if e.code() == cancelled().code() => {}
                Err(e) => {
                    lease.services.notices.raise(Notice::from_error(
                        NoticeSource::App,
                        NoticeSeverity::Error,
                        &e,
                    ));
                }
            },
        }
    }
}

/// Transcribes a saved recording again and replaces the entry's text.
fn retry(lease: &FileLease, id: i32, recording: &Path) -> Result<(), FsError> {
    let history = lease
        .services
        .history
        .as_ref()
        .ok_or_else(|| FsError::new("history.unavailable", "The history is not available"))?;
    let samples = WavDecoder.decode_16k_mono(recording)?;
    let text = transcribe_samples(lease, &lease.settings, &samples)?;
    if text.is_empty() {
        return Err(FsError::new(
            "history.nothing_heard",
            "Nothing was heard in this recording; its text was kept",
        ));
    }
    history.update_entry_text(id, &text, None)?;
    Ok(())
}

/// The text of a recording of any length, decoded in pieces that are cut at
/// quiet places.
fn transcribe_samples(
    lease: &FileLease,
    settings: &Settings,
    samples: &[f32],
) -> Result<String, FsError> {
    let rate = fs_audio::WHISPER_SAMPLE_RATE as usize;
    let minutes = settings.file_transcription.max_segment_minutes.max(1) as usize;
    let mut text = String::new();
    for (start, end) in segment_boundaries(samples, minutes * 60 * rate, 20 * rate, rate / 10) {
        if lease.cancel.load(Ordering::Acquire) {
            return Err(cancelled());
        }
        let heard = transcribe_all(
            settings,
            &lease.engines,
            false,
            &samples[start..end],
            settings.text.remove_fillers,
            &lease.services.ledger,
        )?;
        let heard = heard.primary().trim();
        if !text.is_empty() && !heard.is_empty() {
            text.push(' ');
        }
        text.push_str(heard);
    }
    Ok(text)
}

fn run_files(lease: &FileLease, paths: &[PathBuf], ui: &UiSink) {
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
        ui(UiEvent::File(progress));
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

/// The same services, except that the text goes to `desktop`.
fn with_desktop(services: &Services, desktop: Arc<dyn Desktop>) -> Arc<Services> {
    Arc::new(Services {
        desktop,
        cleanup: services.cleanup.clone(),
        post_process: services.post_process.clone(),
        merge: services.merge.clone(),
        history: services.history.clone(),
        app_data: services.app_data.clone(),
        notices: Arc::clone(&services.notices),
        ledger: Arc::clone(&services.ledger),
    })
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
    use fs_app::session::{Capture, CapturedTake};
    use fs_core::{SttEngine, SttOptions, SttOutput};
    use fs_settings::AfterInsert;

    use super::typing::testing::FakeKeys;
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
            UiEvent::Live(_) => "live",
            UiEvent::LiveSession(_) => "live session",
            UiEvent::File(_) => "file",
            UiEvent::FilesEnded => "files ended",
            UiEvent::Fixed { .. } => "fixed",
            UiEvent::FixRequested => "fix requested",
            UiEvent::FixFailed(_) => "fix failed",
            UiEvent::HistoryChanged => "history",
            UiEvent::Speaking(_) => "speaking",
            UiEvent::ModelSelected(_) => "model selected",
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
                waiting: VecDeque::new(),
                live_waiting: false,
                file_cancel: Arc::new(AtomicBool::new(false)),
                writer: None,
                may_prune: false,
                paths: AppPaths::portable(Path::new("missing")),
                brain: None,
                voice: None,
                unloaded: false,
                take: CurrentTake::default(),
                stream_source: None,
                typist: None,
                live: None,
                live_count: 0,
                last_entry: None,
            };
            Self {
                worker,
                inbox,
                desktop,
                seen,
            }
        }

        fn ready() -> Self {
            let mut bench = Self::new(Arc::new(|_: &EngineSelection| Ok(Some(fake_engines()))));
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

        /// Lets dictations type while they are spoken, into the document that
        /// is returned.
        fn types_live(&mut self) -> Arc<FakeKeys> {
            let keys = Arc::new(FakeKeys::default());
            self.worker.typist = Some(Typist::new(keys.clone()));
            let mut settings = Settings::default();
            settings.text.insert_method = InsertMethod::DirectStreaming;
            self.worker
                .on_command(RuntimeCommand::SetSettings(Arc::new(settings)));
            keys
        }

        /// What the live preview does when it hears `text`. There is no model
        /// to stream with here, so it is also what starts the typing.
        fn hears(&mut self, committed: &str, partial: &str) {
            if self.worker.take.typing.is_none() {
                self.worker.start_typing();
            }
            self.worker.on_command(RuntimeCommand::PreviewText {
                take: self.worker.take.number,
                committed: committed.to_owned(),
                partial: partial.to_owned(),
            });
        }
    }

    #[test]
    fn a_dictation_typed_live_ends_as_the_final_text() {
        let mut bench = Bench::ready();
        let keys = bench.types_live();
        bench.toggle();
        bench.hears("hello", " wor");
        keys.expect("hello wor");
        bench.hears("hello wort", "h");
        keys.expect("hello worth");
        bench.toggle();
        assert!(bench.worker.take.typing.is_none(), "the take has it now");
        bench.pump();
        assert_eq!(bench.seen().last(), Some(&"delivered"));
        let typed = keys.document().text.to_lowercase();
        assert_eq!(typed.matches("hello").count(), 1, "{typed}");
        assert!(typed.contains("hello world"), "{typed}");
        assert!(bench.inserted().is_empty(), "nothing is inserted twice");
    }

    #[test]
    fn a_cancelled_dictation_leaves_nothing_behind() {
        let mut bench = Bench::ready();
        let keys = bench.types_live();
        bench.toggle();
        bench.hears("hello", "");
        keys.expect("hello");
        bench.worker.on_command(RuntimeCommand::Cancel);
        keys.expect("");
        // The next take starts from nothing.
        bench.toggle();
        bench.hears("again", "");
        keys.expect("again");
        assert!(bench.inserted().is_empty());
    }

    #[test]
    fn only_a_plain_dictation_that_should_be_typed_live_is() {
        let typing = |bench: &mut Bench| {
            bench.hears("hello", "");
            bench.worker.take.typing.is_some()
        };
        let mut bench = Bench::ready();
        let _keys = bench.types_live();
        bench
            .worker
            .on_command(RuntimeCommand::External(TakeKind::PostProcess));
        assert!(!typing(&mut bench), "its text is another one");

        let mut bench = Bench::ready();
        let _keys = bench.types_live();
        let (started, _has_started) = mpsc::channel();
        bench.worker.on_command(RuntimeCommand::DoorStart {
            limit: Duration::from_secs(30),
            started,
            text: mpsc::channel().0,
        });
        assert!(!typing(&mut bench), "the caller gets the text");

        let mut bench = Bench::ready();
        let _keys = bench.types_live();
        bench
            .worker
            .on_command(RuntimeCommand::SetSettings(Arc::new(Settings::default())));
        bench.toggle();
        assert!(!typing(&mut bench), "the text is pasted at the end");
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
        // No model came of it, so nothing goes on recording for nobody.
        assert_eq!(bench.worker.runtime.stage(), Stage::Idle);
        let headline = bench.worker.notices().headline().expect("a notice is up");
        assert_eq!(headline.code.as_str(), "engine.no_model");
    }

    fn fake_engines() -> Engines {
        Engines {
            primary: Arc::new(FakeEngine),
            extras: Vec::new(),
        }
    }

    #[test]
    fn what_was_said_while_the_model_loaded_is_transcribed_afterwards() {
        let (release, wait) = mpsc::channel::<()>();
        let wait = Mutex::new(wait);
        let mut bench = Bench::new(Arc::new(move |_: &EngineSelection| {
            let _ = wait.lock().expect("not poisoned").recv();
            Ok(Some(fake_engines()))
        }));
        bench.worker.sync_engines();
        bench.toggle();
        bench.toggle();
        assert!(bench.worker.runtime.has_deferred_take());
        assert_eq!(bench.seen().last(), Some(&"processing"));
        assert!(bench.inserted().is_empty());
        release.send(()).expect("the loader waits");
        bench.pump();
        bench.pump();
        assert_eq!(bench.inserted().len(), 1);
        let processing = bench.seen().iter().filter(|e| **e == "processing").count();
        assert_eq!(processing, 1, "the overlay hears of it once");
    }

    #[test]
    fn an_unloaded_model_comes_back_with_the_next_take() {
        let mut bench = Bench::ready();
        // Something has to be selected for it to come back.
        let mut settings = Settings::default();
        settings.recognition.model = "publisher/repo/model.gguf".to_owned();
        bench
            .worker
            .on_command(RuntimeCommand::SetSettings(Arc::new(settings)));
        bench.pump();
        bench.worker.on_command(RuntimeCommand::UnloadModel);
        assert!(bench.worker.runtime.engines().is_none());
        // Anything else does not bring it back.
        bench.worker.on_time(Instant::now());
        bench.worker.sync_engines();
        assert!(!bench.worker.loading);
        bench.toggle();
        assert!(matches!(bench.worker.runtime.stage(), Stage::Recording(_)));
        bench.pump();
        assert!(bench.worker.runtime.engines().is_some());
        bench.toggle();
        bench.pump();
        assert_eq!(bench.inserted().len(), 1);
    }

    #[test]
    fn a_file_job_always_says_that_it_ended() {
        let mut bench = Bench::ready();
        let missing = vec![PathBuf::from("missing.wav")];
        bench
            .worker
            .on_command(RuntimeCommand::TranscribeFiles(missing.clone()));
        bench.pump();
        assert!(bench.seen().contains(&"files ended"));
        // Also when there is no model to run it with.
        let mut bench = Bench::new(Arc::new(|_: &EngineSelection| Ok(None)));
        bench
            .worker
            .on_command(RuntimeCommand::TranscribeFiles(missing));
        bench.pump();
        assert!(bench.seen().contains(&"files ended"));
        assert!(bench.worker.waiting.is_empty());
    }

    #[test]
    fn a_late_preview_text_is_not_shown_for_the_next_take() {
        let mut bench = Bench::ready();
        let preview = |take, text: &str| RuntimeCommand::PreviewText {
            take,
            committed: text.to_owned(),
            partial: String::new(),
        };
        bench.toggle();
        let first = bench.worker.take.number;
        bench.worker.on_command(preview(first, "one"));
        assert_eq!(bench.worker.take.committed, "one");
        bench.worker.on_command(RuntimeCommand::Cancel);
        bench.worker.on_command(preview(first, "one two"));
        assert_eq!(bench.worker.take.committed, "one");
        bench.toggle();
        bench.worker.on_command(preview(first, "one two"));
        assert!(bench.worker.take.committed.is_empty());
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
