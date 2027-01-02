//! The shell: one foreground task that owns the windows, the tray icon and the
//! [`Runtime`], and reacts to one queue of [`ShellEvent`]s.
//!
//! Views, the tray, other launches, worker threads and the runtime only ever
//! push an event. So every window change happens here, between GPUI updates,
//! where native Win32/Cocoa calls are allowed (see [`crate::overlay_window`])
//! and where updating [`UltimateShellView`] can never re-enter its own update
//! closure.
//!
//! - [`commands`]: every command of the main window
//! - [`services`]: models, language-model servers, the voice, updates
//! - [`vault`]: the Recall notes
//! - [`library`]: the blocking reads behind what is shown
//!
//! [`UltimateShellView`]: fs_ui::shell::UltimateShellView

mod commands;
mod library;
mod services;
mod vault;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use fs_app::coordinator::TakeKind;
use fs_app::notices::NoticeUpdate;
use fs_app::session::live_mode::LiveModeSnapshot;
use fs_app::session::streaming::{LiveStreamSnapshot, MultiSttSlotSnapshot, MultiSttSlotStatus};
use fs_core::{FailureLedger, FsError, Notice, NoticeSeverity, NoticeSource};
use fs_platform::media_mute::SystemAudioMuteGuard;
use fs_platform::paths::AppPaths;
use fs_platform::single_instance::LaunchCommand;
use fs_platform::tray::{TrayAction, TrayBridge, TrayStatus};
use fs_settings::{OverlayAnchor, OverlayMode, Settings, UpdateChannel};
use fs_store::HistoryStore;
use fs_ui::shell::{
    BuildDiagnosticsSnapshot, CommandSink, DictationPhase, DoorStatusSnapshot, LiveSessionSnapshot,
    ReleaseChannel, ShellCommand, ShellSnapshot, UpdateState, UpdateStatusSnapshot, WorkspaceId,
};
use fs_ui::{
    FftReader, NoticeCard, OverlayActions, OverlayCard, OverlayOptions, OverlayPhase, ScopeReader,
    SlotStatus, SttSlot, ThemeTokens, ViewAction, apply_theme_with_appearance, share_fft_reader,
    share_scope_reader,
};
use gpui_kit::{App, AsyncApp, SharedString, Task, Window};

use crate::lifecycle::{
    Lifecycle, OVERLAY_KEEP_WARM, OVERLAY_KEEP_WARM_HEADLESS, OverlaySlot, WindowingState,
};
use crate::main_window::{MainParts, MainWindow, is_dark, watch_appearance};
use crate::overlay_window::{OverlayWindow, anchor};
use crate::probe::{self, CpuProbe, LayoutProbe};
use crate::runtime_wiring::audio::{Monitor, ScopeDemand, ScopeTap, ScopeWorker};
use crate::runtime_wiring::{
    LoadedSettings, ModelState, Runtime, TakeEnd, UiEvent, UiSink, open_history,
};

/// How long a delivered take stays on screen.
const LINGER: Duration = Duration::from_millis(1500);
/// How long a notice stays on screen. It remains in the main window and tray.
const NOTICE_HOLD: Duration = Duration::from_secs(4);
/// How long the pictures run on after the audio stops, so they can fall to rest.
const SETTLE: Duration = Duration::from_secs(3);
/// A slider sends dozens of changes; the file is written once they stop.
const SAVE_DELAY: Duration = Duration::from_millis(400);
/// Windows cuts a tray tooltip at 127 UTF-16 units.
const TOOLTIP_CHARS: usize = 110;

/// Why the app ended by itself.
pub enum Failure {
    /// No window could be opened; worth one more try without DirectComposition.
    Graphics(String),
    Startup(String),
    /// Nothing went wrong: the user wants this installed now.
    Update(Box<library::PendingUpdate>),
}

pub type FailureSlot = Rc<RefCell<Option<Failure>>>;

/// What `main` found out before there was a window system.
pub struct Start {
    pub loaded: LoadedSettings,
    pub paths: AppPaths,
    pub ledger: Arc<FailureLedger>,
    pub cpu: CpuProbe,
    /// What this launch itself was asked to do.
    pub commands: Vec<LaunchCommand>,
    /// What later launches ask for.
    pub launches: async_channel::Receiver<LaunchCommand>,
    pub open_main: bool,
    pub headless: bool,
    pub tray: bool,
}

/// Runs the app until it is asked to quit.
pub fn launch(cx: &mut App, start: Start, failure: FailureSlot) {
    let dark = is_dark(cx.window_appearance());
    let tokens = apply_theme_with_appearance(&start.loaded.settings, dark, cx);
    cx.spawn(async move |cx| {
        let (events, inbox) = async_channel::unbounded();
        let (open_main, commands) = (start.open_main, start.commands.clone());
        let result = match Shell::start(cx, start, tokens, dark, Events(events)) {
            Ok(shell) => shell.run(cx, &inbox, open_main, commands).await,
            Err(e) => Err(Failure::Startup(format!("{e:#}"))),
        };
        if let Err(why) = result {
            *failure.borrow_mut() = Some(why);
        }
        cx.update(|cx| cx.quit());
    })
    .detach();
}

type Change = Box<dyn FnOnce(&mut Shell, &mut AsyncApp) + Send>;

enum ShellEvent {
    Ui(UiEvent),
    Tray(TrayAction),
    Launch(LaunchCommand),
    /// A command emitted by the main window of this generation.
    Shell(u64, Box<ShellCommand>),
    /// What a worker found out, or something that was put off.
    Change(Change),
    /// The main window closed.
    MainClosed(u64),
    OverlayStop,
    OverlayCancel,
    OverlayDismiss,
    /// The overlay's grip was pressed.
    OverlayDrag,
    /// A setting changed how or where the overlay is shown.
    OverlayChanged,
    MonitorFailed(FsError),
    HideDue(u64),
    SettleDue(u64),
    SaveDue(u64),
    OverlayIdle(u64),
}

/// The way into the shell, from any thread and without waiting.
#[derive(Clone)]
struct Events(async_channel::Sender<ShellEvent>);

impl Events {
    /// Returns `false` once the shell is gone.
    fn send(&self, event: ShellEvent) -> bool {
        self.0.try_send(event).is_ok()
    }

    fn post(&self, change: impl FnOnce(&mut Shell, &mut AsyncApp) + Send + 'static) {
        self.send(ShellEvent::Change(Box::new(change)));
    }
}

/// Passes everything from `from` on to the shell.
fn forward<T: 'static>(
    cx: &AsyncApp,
    from: async_channel::Receiver<T>,
    to: Events,
    wrap: fn(T) -> ShellEvent,
) {
    cx.spawn(async move |_| {
        while let Ok(value) = from.recv().await {
            if !to.send(wrap(value)) {
                break;
            }
        }
    })
    .detach();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TakeStage {
    Idle,
    Recording(TakeKind),
    Processing,
}

/// Every reason the overlay can have to be on screen.
#[derive(Default)]
struct OverlayReasons {
    pinned: bool,
    /// The door records: the user must see it whatever the overlay setting says.
    indicator: bool,
    in_take: bool,
    lingering: bool,
    notice: Option<Notice>,
}

impl OverlayReasons {
    /// The card to show, or `None` for no overlay.
    fn card(&self, mode: &OverlayMode) -> Option<OverlayCard> {
        let asked_for = self.pinned || self.indicator;
        let base = match mode {
            OverlayMode::Off => return asked_for.then_some(OverlayCard::Minimal),
            OverlayMode::Pill => OverlayCard::Minimal,
            OverlayMode::Live => OverlayCard::Live,
        };
        if let Some(notice) = &self.notice {
            return Some(OverlayCard::Notice(Box::new(NoticeCard {
                notice: notice.clone(),
                action: None,
            })));
        }
        (asked_for || self.in_take || self.lingering).then_some(base)
    }
}

/// One line about what the app is doing.
fn status_line(stage: TakeStage, model: &ModelState, notice: Option<&Notice>) -> String {
    match (stage, notice, model) {
        (TakeStage::Recording(_), _, _) => "Recording".to_owned(),
        (TakeStage::Processing, _, _) => "Transcribing".to_owned(),
        (TakeStage::Idle, Some(notice), _) => notice.message.clone(),
        (TakeStage::Idle, None, ModelState::NotSelected) => "No speech model selected".to_owned(),
        (TakeStage::Idle, None, ModelState::Loading) => "Loading the speech model".to_owned(),
        (TakeStage::Idle, None, ModelState::Failed) => "The speech model did not load".to_owned(),
        (TakeStage::Idle, None, ModelState::Ready(id)) => format!("Ready with {}", short_name(id)),
    }
}

fn tray_status(stage: TakeStage, notice: Option<&Notice>) -> TrayStatus {
    match stage {
        TakeStage::Recording(_) => TrayStatus::Recording,
        TakeStage::Processing => TrayStatus::Transcribing,
        TakeStage::Idle if notice.is_some_and(|n| n.severity != NoticeSeverity::Info) => {
            TrayStatus::Notice
        }
        TakeStage::Idle => TrayStatus::Idle,
    }
}

/// The file name of a model id, without its extension.
fn short_name(id: &str) -> &str {
    let name = id.rsplit('/').next().unwrap_or(id);
    name.strip_suffix(".gguf").unwrap_or(name)
}

fn release_channel_from_setting(channel: UpdateChannel) -> ReleaseChannel {
    match channel {
        UpdateChannel::Stable => ReleaseChannel::Stable,
        UpdateChannel::Weekly => ReleaseChannel::Weekly,
        UpdateChannel::Nightly => ReleaseChannel::Nightly,
        UpdateChannel::Dev => ReleaseChannel::Dev,
    }
}

fn unix_ms_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_millis() as f64)
}

/// A recognizer of a Multi-STT take, in the overlay's terms.
fn slot(heard: MultiSttSlotSnapshot) -> SttSlot {
    let status = match heard.status {
        MultiSttSlotStatus::Pending => SlotStatus::Waiting,
        MultiSttSlotStatus::Streaming => SlotStatus::Streaming,
        MultiSttSlotStatus::Done => SlotStatus::Done,
        MultiSttSlotStatus::Failed(_) => SlotStatus::Failed,
    };
    SttSlot {
        label: heard.label.into(),
        status,
        text: heard.text.into(),
        latency_ms: None,
    }
}

fn live_session(now: &LiveModeSnapshot) -> LiveSessionSnapshot {
    LiveSessionSnapshot {
        is_active: now.active,
        elapsed_ms: now.elapsed_ms,
        chunk_index: now.chunks_completed,
        segments: now
            .full_transcript
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(str::to_owned)
            .collect(),
        tentative: now.transcript_tail.clone(),
        folder: now
            .session_dir
            .as_ref()
            .map(|folder| folder.display().to_string())
            .unwrap_or_default(),
    }
}

/// The facts about this build and machine that do not change while it runs.
fn diagnostics(cpu: CpuProbe, paths: &AppPaths) -> BuildDiagnosticsSnapshot {
    let info = crate::cli::build_info();
    let (fast, slow) = (cpu.p_core_lps, cpu.e_core_lps);
    let qos = if cpu.soft_p_core_sets_applied {
        format!("Soft P-core CPU Sets active ({fast} P-core LPs, {slow} E-core LPs overflow)")
    } else if cpu.eco_qos_disabled {
        "EcoQoS disabled (standard OS scheduler)".to_owned()
    } else {
        "Default OS scheduler".to_owned()
    };
    BuildDiagnosticsSnapshot {
        version: info.version.to_owned(),
        commit: info.commit.to_owned(),
        build_date: info.build_timestamp.to_owned(),
        target: info.target.to_owned(),
        cpu_name: format!("{fast} P-core LPs / {slow} E-core LPs"),
        performance_cores: fast as u32,
        efficiency_cores: slow as u32,
        qos,
        is_portable: paths.data == paths.local_data && paths.data == paths.config,
        is_autostart_registered: false,
        data_dir: paths.data.display().to_string(),
    }
}

struct Shell {
    runtime: Runtime,
    events: Events,
    paths: AppPaths,
    settings: Arc<Settings>,
    /// The settings when they last came to rest.
    settled: Arc<Settings>,
    settings_path: PathBuf,
    may_save: bool,
    ledger: Arc<FailureLedger>,
    tap: Arc<ScopeTap>,
    worker: ScopeWorker,
    scope: ScopeReader,
    fft: FftReader,
    system_is_dark: bool,
    tokens: ThemeTokens,
    tray: Option<TrayBridge>,

    lifecycle: Lifecycle,
    headless: bool,
    overlay: Option<OverlayWindow>,
    /// Whether the open overlay lets clicks through; a window cannot change it.
    overlay_click_through: bool,
    shown_card: Option<OverlayCard>,
    shown_size: [f32; 2],
    reasons: OverlayReasons,
    main: Option<MainWindow>,
    /// Counts the main windows, so a late event of a closed one is told apart.
    main_generation: u64,
    /// What the main window shows, except for what [`Self::build_snapshot`]
    /// reads where it is kept.
    view: ShellSnapshot,

    /// The microphone kept open for something other than a take.
    monitor: Option<Monitor>,
    monitor_outdated: bool,
    preview_requested: bool,
    live_fft_requested: bool,
    mic_test: bool,
    /// The level meter and the playback position are being updated.
    ticking: bool,

    stage: TakeStage,
    /// What the current or the last take was for.
    kind: TakeKind,
    /// Counts the takes.
    take: u64,
    mute: Option<SystemAudioMuteGuard>,
    model: ModelState,
    notice: Option<Notice>,
    notice_revision: u64,

    hotkey: Option<commands::HotkeyCapture>,
    captures: u64,

    store: Option<HistoryStore>,
    history_query: String,
    history_asked: u64,
    /// Hidden already, and deleted once it can no longer be restored.
    pending_delete: Option<i32>,
    playing: Option<i32>,
    play_request: u64,
    /// The transcript written for each file of this session.
    transcripts: BTreeMap<PathBuf, PathBuf>,
    recall_busy: Option<Task<()>>,

    downloads: BTreeMap<String, services::Download>,
    llama_start: Arc<AtomicBool>,
    litert_start: Arc<AtomicBool>,
    litert_download: Arc<AtomicBool>,
    /// Counts what is spoken, so the end of an old text does not hide a new one.
    speech: u64,
    update: Option<Box<fs_update::Update>>,
    staged: Option<library::PendingUpdate>,
    update_cancel: Arc<AtomicBool>,

    /// The pictures are still falling to rest.
    settling: bool,
    hide_generation: u64,
    settle_generation: u64,
    save_generation: u64,
    unsaved: bool,
    saving: Option<Task<()>>,

    /// A window did open, so the graphics stack works.
    graphics_work: bool,
    fatal: Option<Failure>,
    probe_path: Option<PathBuf>,
    cpu: CpuProbe,
}

impl Shell {
    fn start(
        cx: &mut AsyncApp,
        start: Start,
        tokens: ThemeTokens,
        system_is_dark: bool,
        events: Events,
    ) -> anyhow::Result<Self> {
        let settings = Arc::new(start.loaded.settings.clone());
        let paths = start.paths.clone();
        let tap = Arc::new(ScopeTap::new(&settings));
        let (worker, readers) = ScopeWorker::start(Arc::clone(&tap), &settings)
            .context("could not start the scope thread")?;
        let ui_events = events.clone();
        let ui: UiSink = Arc::new(move |event: UiEvent| {
            ui_events.send(ShellEvent::Ui(event));
        });
        let runtime = Runtime::start(
            &start.loaded,
            start.paths,
            Arc::clone(&tap),
            Arc::clone(&start.ledger),
            ui,
        )?;
        let tray = if start.tray {
            match TrayBridge::new(fs_core::identity::NAME) {
                Ok((tray, actions)) => {
                    forward(cx, actions, events.clone(), ShellEvent::Tray);
                    Some(tray)
                }
                Err(e) => {
                    log::warn!("No tray icon: {e:#}");
                    start.ledger.record("tray", format!("{e:#}"));
                    None
                }
            }
        } else {
            None
        };
        forward(cx, start.launches, events.clone(), ShellEvent::Launch);

        let view = ShellSnapshot {
            diagnostics: diagnostics(start.cpu, &paths),
            update: UpdateStatusSnapshot {
                channel: release_channel_from_setting(settings.app.update_channel),
                state: UpdateState::Unknown,
            },
            claude_models: library::claude_models(),
            ..ShellSnapshot::default()
        };
        Ok(Self {
            runtime,
            events,
            paths,
            settled: Arc::clone(&settings),
            overlay_click_through: settings.app.overlay_click_through,
            settings,
            settings_path: start.loaded.path,
            may_save: start.loaded.may_save,
            ledger: start.ledger,
            tap,
            worker,
            scope: share_scope_reader(readers.scope),
            fft: share_fft_reader(readers.fft),
            system_is_dark,
            tokens,
            tray,
            lifecycle: Lifecycle::default(),
            headless: start.headless,
            overlay: None,
            shown_card: None,
            shown_size: [0.0; 2],
            reasons: OverlayReasons::default(),
            main: None,
            main_generation: 0,
            view,
            monitor: None,
            monitor_outdated: false,
            preview_requested: false,
            live_fft_requested: false,
            mic_test: false,
            ticking: false,
            stage: TakeStage::Idle,
            kind: TakeKind::Dictate,
            take: 0,
            mute: None,
            model: ModelState::NotSelected,
            notice: None,
            notice_revision: 0,
            hotkey: None,
            captures: 0,
            store: None,
            history_query: String::new(),
            history_asked: 0,
            pending_delete: None,
            playing: None,
            play_request: 0,
            transcripts: BTreeMap::new(),
            recall_busy: None,
            downloads: BTreeMap::new(),
            llama_start: Arc::default(),
            litert_start: Arc::default(),
            litert_download: Arc::default(),
            speech: 0,
            update: None,
            staged: None,
            update_cancel: Arc::default(),
            settling: false,
            hide_generation: 0,
            settle_generation: 0,
            save_generation: 0,
            unsaved: false,
            saving: None,
            graphics_work: false,
            fatal: None,
            probe_path: probe::path_from_env(),
            cpu: start.cpu,
        })
    }

    /* ── What the main window shows ── */

    fn build_snapshot(&self) -> ShellSnapshot {
        let phase = match self.stage {
            TakeStage::Idle => DictationPhase::Idle,
            TakeStage::Recording(_) => DictationPhase::Recording,
            TakeStage::Processing => DictationPhase::Transcribing,
        };
        let input = &self.settings.input;
        ShellSnapshot {
            settings: Settings::clone(&self.settings),
            system_is_dark: self.system_is_dark,
            backend: self.settings.recognition.accelerator,
            is_model_loaded: matches!(self.model, ModelState::Ready(_)),
            mic_test_active: self.mic_test,
            phase,
            vad_prefill_ms: input.vad_prefill_ms,
            vad_hang_ms: input.vad_hang_ms,
            live_mode_hotkey: input.live_mode_hotkey.clone().unwrap_or_default(),
            fix_last_take_hotkey: input.fix_last_take_hotkey.clone().unwrap_or_default(),
            notices: self.runtime.notices().active(),
            failures: self.ledger.snapshot(),
            door: DoorStatusSnapshot {
                is_mcp_running: self.settings.app.mcp_enabled,
                ..self.view.door
            },
            flight_log: crate::logging::flight_snapshot(),
            ..self.view.clone()
        }
    }

    fn push_snapshot(&self, cx: &mut AsyncApp) {
        if let Some(main) = &self.main {
            let snapshot = self.build_snapshot();
            main.update(cx, |root, window, cx| {
                root.set_snapshot(snapshot, window, cx);
            });
        }
    }

    /// Reads everything that is shown again, beside the event loop.
    fn refresh_all(&mut self, cx: &AsyncApp) {
        self.refresh_history(cx);
        self.refresh_statistics(cx);
        self.refresh_microphones();
        self.refresh_models(cx);
        self.refresh_programs(cx);
        self.refresh_voice(cx);
        self.refresh_recall(cx);
        self.refresh_system(cx);
        if matches!(self.model, ModelState::Ready(_)) {
            self.refresh_vram(cx);
        }
    }

    fn refresh_history(&mut self, cx: &AsyncApp) {
        self.history_asked += 1;
        let asked = self.history_asked;
        let (query, hidden) = (self.history_query.clone(), self.pending_delete);
        self.with_store(
            cx,
            move |store| library::history(store, &query, hidden),
            move |shell, cx, mut found| {
                // A later question has a better answer.
                if shell.history_asked != asked {
                    return;
                }
                // Another entry may have been deleted meanwhile.
                found
                    .entries
                    .retain(|entry| Some(entry.id) != shell.pending_delete);
                shell.view.history = found.entries;
                shell.view.history_results = found.results;
                shell.view.last_llm_ms = found.last_llm_ms;
                shell.push_snapshot(cx);
            },
        );
    }

    fn refresh_statistics(&self, cx: &AsyncApp) {
        self.with_store(
            cx,
            |store| library::statistics(store, unix_ms_now()),
            |shell, cx, found| {
                shell.view.latency_p99_ms = found.summary.transcription_latency.p99_ms;
                shell.view.statistics = Some(found.summary);
                shell.view.daily = found.daily;
                shell.push_snapshot(cx);
            },
        );
    }

    /// On a thread of its own: listing devices initialises COM its own way.
    fn refresh_microphones(&self) {
        let events = self.events.clone();
        self.thread("microphones", move || {
            let found = library::microphones();
            events.post(move |shell, cx| {
                shell.view.microphones = found;
                shell.push_snapshot(cx);
            });
        });
    }

    fn refresh_system(&self, cx: &AsyncApp) {
        let door = self.paths.door_discovery();
        self.work(
            cx,
            move || {
                let autostart = fs_platform::autostart::is_enabled().unwrap_or(false);
                (autostart, door.is_file())
            },
            |shell, cx, (autostart, door)| {
                shell.view.diagnostics.is_autostart_registered = autostart;
                shell.view.door.is_door_running = door;
                shell.push_snapshot(cx);
            },
        );
    }

    /* ── Work beside the event loop ── */

    /// Runs `job` on a worker thread, then `then` here with its result.
    fn work<T: Send + 'static>(
        &self,
        cx: &AsyncApp,
        job: impl FnOnce() -> T + Send + 'static,
        then: impl FnOnce(&mut Self, &mut AsyncApp, T) + Send + 'static,
    ) {
        let events = self.events.clone();
        cx.background_executor()
            .spawn(async move {
                let done = job();
                events.post(move |shell, cx| then(shell, cx, done));
            })
            .detach();
    }

    /// Like [`Self::work`], with the history. An error becomes a notice.
    fn with_store<T: Send + 'static>(
        &self,
        cx: &AsyncApp,
        job: impl FnOnce(&HistoryStore) -> Result<T, FsError> + Send + 'static,
        then: impl FnOnce(&mut Self, &mut AsyncApp, T) + Send + 'static,
    ) {
        let (store, paths) = (self.store.clone(), self.paths.clone());
        self.work(
            cx,
            move || -> Result<(HistoryStore, T), FsError> {
                let store = match store {
                    Some(store) => store,
                    None => open_history(&paths)?,
                };
                let found = job(&store)?;
                Ok((store, found))
            },
            |shell, cx, done| match done {
                Ok((store, found)) => {
                    shell.store = Some(store);
                    then(shell, cx, found);
                }
                Err(e) => shell.report(NoticeSource::App, &e),
            },
        );
    }

    /// Sends `event` to this shell once, after `delay`.
    fn after(&self, cx: &AsyncApp, delay: Duration, event: ShellEvent) {
        let events = self.events.clone();
        let timer = cx.background_executor().timer(delay);
        cx.spawn(async move |_| {
            timer.await;
            events.send(event);
        })
        .detach();
    }

    fn later(
        &self,
        cx: &AsyncApp,
        delay: Duration,
        change: impl FnOnce(&mut Self, &mut AsyncApp) + Send + 'static,
    ) {
        self.after(cx, delay, ShellEvent::Change(Box::new(change)));
    }

    fn raise(
        &self,
        source: NoticeSource,
        severity: NoticeSeverity,
        code: &'static str,
        message: impl Into<String>,
    ) {
        self.runtime
            .notices()
            .raise(Notice::new(source, code, severity, message.into()));
    }

    fn report(&self, source: NoticeSource, error: &FsError) {
        self.runtime
            .notices()
            .raise(Notice::from_error(source, NoticeSeverity::Error, error));
    }

    /* ── The loop ── */

    async fn run(
        mut self,
        cx: &mut AsyncApp,
        inbox: &async_channel::Receiver<ShellEvent>,
        open_main: bool,
        commands: Vec<LaunchCommand>,
    ) -> Result<(), Failure> {
        for command in commands {
            self.events.send(ShellEvent::Launch(command));
        }
        if !self.headless {
            self.ensure_overlay(cx).await;
            self.rest_overlay(cx);
        }
        if open_main && self.fatal.is_none() {
            self.open_main(cx).await;
        } else if !self.headless {
            self.refresh_all(cx);
        }
        self.write_probe(cx);
        self.schedule_update_check(cx);
        while self.fatal.is_none()
            && let Ok(event) = inbox.recv().await
        {
            if !self.handle(cx, event).await {
                break;
            }
        }
        let result = self.fatal.take().map_or(Ok(()), Err);
        self.finish(cx).await;
        result
    }

    /// Returns `false` when the app should quit.
    async fn handle(&mut self, cx: &mut AsyncApp, event: ShellEvent) -> bool {
        match event {
            ShellEvent::Ui(event) => self.on_ui(cx, event).await,
            ShellEvent::Tray(TrayAction::Quit) => return false,
            ShellEvent::Tray(action) => self.on_tray(cx, action).await,
            ShellEvent::Launch(command) => self.on_launch(cx, command).await,
            ShellEvent::Shell(generation, command) => {
                if generation == self.main_generation {
                    self.on_shell_command(cx, *command);
                }
            }
            ShellEvent::Change(change) => change(self, cx),
            ShellEvent::MainClosed(generation) => {
                if generation == self.main_generation {
                    self.main_closed(cx);
                    return self.tray.is_some() || self.headless;
                }
            }
            ShellEvent::OverlayStop => self.toggle_recording(),
            ShellEvent::OverlayCancel => {
                if self.stage == TakeStage::Idle {
                    self.pin_overlay(cx, false).await;
                } else {
                    self.runtime.cancel();
                }
            }
            ShellEvent::OverlayDismiss => {
                if let Some(notice) = self.reasons.notice.take() {
                    self.runtime
                        .notices()
                        .dismiss(notice.source, notice.code.as_str());
                }
                self.sync_overlay(cx).await;
                self.push_snapshot(cx);
            }
            ShellEvent::OverlayDrag => self.drag_overlay(cx),
            ShellEvent::OverlayChanged => {
                if self.stage == TakeStage::Idle
                    && self.close_outdated_overlay(cx)
                    && !self.headless
                {
                    self.ensure_overlay(cx).await;
                    self.rest_overlay(cx);
                }
                self.shown_card = None;
                self.sync_overlay(cx).await;
            }
            ShellEvent::MonitorFailed(e) => self.listening_failed(cx, &e),
            ShellEvent::HideDue(generation) => {
                if generation == self.hide_generation {
                    self.reasons.lingering = false;
                    if let Some(notice) = self.reasons.notice.take()
                        && notice.source == NoticeSource::App
                        && notice.severity != NoticeSeverity::Error
                    {
                        self.runtime
                            .notices()
                            .dismiss(notice.source, notice.code.as_str());
                    }
                    self.sync_overlay(cx).await;
                }
            }
            ShellEvent::SettleDue(generation) => {
                if generation == self.settle_generation {
                    self.settling = false;
                    self.sync_scope(cx);
                }
            }
            ShellEvent::SaveDue(generation) => {
                if generation == self.save_generation {
                    self.settings_settled(cx);
                }
            }
            ShellEvent::OverlayIdle(generation) => {
                if self.lifecycle.idle_elapsed(generation) {
                    self.close_overlay(cx);
                }
            }
        }
        true
    }

    async fn on_tray(&mut self, cx: &mut AsyncApp, action: TrayAction) {
        match action {
            TrayAction::OpenSettings => self.open_main(cx).await,
            TrayAction::ToggleOverlay => self.pin_overlay(cx, !self.lifecycle.pinned()).await,
            TrayAction::ToggleRecording => self.toggle_recording(),
            TrayAction::CancelDictation => self.runtime.cancel(),
            TrayAction::CopyLastTake => {
                let mut text = self.view.last_take_text.clone();
                if text.is_empty()
                    && let Some(newest) = self.view.history.first()
                {
                    library::entry_text(newest).clone_into(&mut text);
                }
                if !text.is_empty() {
                    commands::copy(cx, text);
                }
            }
            TrayAction::UnloadModel => self.runtime.unload_model(),
            TrayAction::CheckUpdates => {
                // The answer is shown there.
                self.show_workspace(cx, WorkspaceId::System).await;
                self.check_for_updates(cx);
            }
            // Handled by the loop.
            TrayAction::Quit => {}
        }
    }

    async fn on_launch(&mut self, cx: &mut AsyncApp, command: LaunchCommand) {
        match command {
            LaunchCommand::OpenSettings => self.open_main(cx).await,
            LaunchCommand::Toggle => self.runtime.toggle(TakeKind::Dictate),
            LaunchCommand::TogglePostProcess => self.runtime.toggle(TakeKind::PostProcess),
            LaunchCommand::Cancel => self.runtime.cancel(),
            LaunchCommand::TranscribeFile(path) => {
                self.queue_files(cx, vec![path.clone()]);
                self.transcribe_files(cx, vec![path]);
            }
        }
    }

    /* ── Runtime events ── */

    async fn on_ui(&mut self, cx: &mut AsyncApp, event: UiEvent) {
        match event {
            UiEvent::Recording(kind) => self.take_started(cx, kind).await,
            UiEvent::Processing => {
                self.stage = TakeStage::Processing;
                self.recording_stopped(cx);
                if let Some(overlay) = &self.overlay {
                    overlay.update(cx, |view, _, cx| {
                        view.end_session(None, cx);
                        view.set_phase(OverlayPhase::Transcribing, cx);
                    });
                }
                self.settle(cx);
                self.sync_status(cx);
            }
            UiEvent::Ended(end) => self.take_ended(cx, end).await,
            UiEvent::Notice(update) => self.on_notice(cx, update).await,
            UiEvent::Model(model) => {
                self.model = model;
                self.sync_status(cx);
                if self.main.is_some() && self.model != ModelState::Loading {
                    self.refresh_vram(cx);
                }
            }
            UiEvent::Indicator { on, shown } => {
                self.reasons.indicator = on;
                self.sync_overlay(cx).await;
                let _ = shown.send(self.lifecycle.overlay() == OverlaySlot::Shown);
            }
            UiEvent::Live(heard) => self.take_heard(cx, *heard).await,
            UiEvent::LiveSession(now) => self.live_moved_on(cx, &now),
            UiEvent::File(progress) => self.file_moved_on(cx, progress),
            UiEvent::FilesEnded => {
                self.view.is_file_job_running = false;
                self.push_snapshot(cx);
            }
            UiEvent::Fixed {
                before,
                after,
                learned,
            } => self.take_fixed(cx, before, after, learned),
            UiEvent::FixRequested => self.show_workspace(cx, WorkspaceId::Dictate).await,
            UiEvent::FixFailed(text) => self.take_not_fixed(cx, text),
            UiEvent::HistoryChanged => {
                self.refresh_history(cx);
                self.refresh_statistics(cx);
            }
            UiEvent::Speaking(on) => self.speaking_elsewhere(cx, on),
            // The runtime loads it, the file is saved once things settle.
            UiEvent::ModelSelected(id) => {
                self.change_settings(cx, |settings| settings.recognition.model = id);
                self.push_snapshot(cx);
            }
        }
    }

    async fn take_started(&mut self, cx: &mut AsyncApp, kind: TakeKind) {
        self.close_outdated_overlay(cx);
        self.stage = TakeStage::Recording(kind);
        self.kind = kind;
        self.reasons.in_take = true;
        self.reasons.lingering = false;
        self.reasons.notice = None;
        self.hide_generation += 1;
        self.runtime.bind_cancel(true);
        self.recording_began(cx);
        self.show_stream(cx, String::new(), String::new());
        self.sync_status(cx);

        let model = match &self.model {
            ModelState::Ready(id) => short_name(id).to_owned(),
            _ => String::new(),
        };
        if self.reasons.card(&self.settings.app.overlay_mode).is_some() {
            self.ensure_overlay(cx).await;
        }
        if let Some(overlay) = &self.overlay {
            overlay.update(cx, |view, _, cx| view.begin_session(model, cx));
        }
        self.sync_overlay(cx).await;
    }

    /// Shows what was heard so far. The runtime sends this at most thirty times
    /// a second.
    async fn take_heard(&mut self, cx: &mut AsyncApp, heard: LiveStreamSnapshot) {
        if self.stage == TakeStage::Idle {
            return;
        }
        if let Some(overlay) = &self.overlay {
            let slots = heard.multi_stt_slots.into_iter().map(slot).collect();
            let merged = heard.merged_text.map(SharedString::from);
            let (committed, partial) = (&heard.committed_text, &heard.partial_text);
            overlay.update(cx, |view, _, cx| {
                view.set_transcript(committed, partial, &[], cx);
                view.set_slots(slots, cx);
                view.set_merged_text(merged, cx);
                view.set_failed_chunks(heard.failed_chunks, cx);
            });
            // Cells for the recognizers need a taller window.
            if self.shown_card.is_some() && overlay.preferred_size(cx) != self.shown_size {
                self.sync_overlay(cx).await;
            }
        }
        self.show_stream(cx, heard.committed_text, heard.partial_text);
    }

    fn show_stream(&self, cx: &mut AsyncApp, committed: String, partial: String) {
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| {
                root.set_live_stream(committed, partial, cx);
            });
        }
    }

    async fn take_ended(&mut self, cx: &mut AsyncApp, end: TakeEnd) {
        let was_recording = matches!(self.stage, TakeStage::Recording(_));
        self.stage = TakeStage::Idle;
        self.reasons.in_take = false;
        self.runtime.bind_cancel(false);
        if was_recording {
            self.recording_stopped(cx);
        }
        let (text, receipt) = match end {
            TakeEnd::Delivered(delivery) => (Some(delivery.text), Some(delivery.receipt)),
            TakeEnd::Nothing | TakeEnd::Cancelled | TakeEnd::Failed => (None, None),
        };
        let shown = text.as_deref().unwrap_or_default();
        if let Some(overlay) = &self.overlay {
            overlay.update(cx, |view, _, cx| {
                view.set_transcript(shown, "", &[], cx);
                view.end_session(receipt, cx);
            });
        }
        self.show_stream(cx, shown.to_owned(), String::new());
        if let Some(text) = text {
            self.view.last_receipt = receipt;
            self.view.last_take_text.clone_from(&text);
            self.refresh_history(cx);
            self.refresh_statistics(cx);
            self.reasons.lingering = true;
            if self.reasons.notice.is_none() {
                self.hide_after(cx, LINGER);
            }
            let tts = &self.settings.tts;
            if self.kind == TakeKind::MultiStt && tts.enabled && tts.read_aloud_after_merge {
                self.speak(cx, text);
            }
        }
        self.settle(cx);
        self.sync_status(cx);
        self.sync_overlay(cx).await;
    }

    fn live_moved_on(&mut self, cx: &mut AsyncApp, now: &LiveModeSnapshot) {
        let was_active = self.view.live.is_active;
        self.view.live = live_session(now);
        if was_active == now.active {
            self.push_snapshot(cx);
            return;
        }
        if now.active {
            self.stop_playback(cx);
            self.start_ticking(cx);
            self.sync_scope(cx);
        } else {
            self.settle(cx);
        }
        self.sync_status(cx);
    }

    async fn on_notice(&mut self, cx: &mut AsyncApp, update: NoticeUpdate) {
        if update.revision <= self.notice_revision {
            return;
        }
        self.notice_revision = update.revision;
        self.notice = self.runtime.notices().headline();
        self.sync_status(cx);
        let recording = matches!(self.stage, TakeStage::Recording(_));
        if let Some(notice) = update.raised.filter(|_| !recording) {
            self.reasons.notice = Some(notice);
            self.hide_after(cx, NOTICE_HOLD);
        } else if self
            .reasons
            .notice
            .as_ref()
            .is_some_and(|shown| !update.notices.contains(shown))
        {
            self.reasons.notice = None;
        } else {
            return;
        }
        self.sync_overlay(cx).await;
    }

    fn hide_after(&mut self, cx: &AsyncApp, delay: Duration) {
        self.hide_generation += 1;
        self.after(cx, delay, ShellEvent::HideDue(self.hide_generation));
    }

    /// Updates the tray icon/tooltip and pushes the refreshed snapshot to the main window.
    fn sync_status(&mut self, cx: &mut AsyncApp) {
        let idle = self.stage == TakeStage::Idle;
        let is_live = idle && self.view.live.is_active;
        let is_unloaded = idle
            && self.notice.is_none()
            && self.model == ModelState::NotSelected
            && !self.settings.recognition.model.is_empty();
        let status = if is_live {
            "Live Mode is listening".to_owned()
        } else if is_unloaded {
            "The speech model is unloaded until the next recording".to_owned()
        } else {
            status_line(self.stage, &self.model, self.notice.as_ref())
        };
        if let Some(tray) = &mut self.tray {
            let tooltip: String = format!("{}: {status}", fs_core::identity::NAME)
                .chars()
                .take(TOOLTIP_CHARS)
                .collect();
            let icon = if is_live {
                TrayStatus::Recording
            } else {
                tray_status(self.stage, self.notice.as_ref())
            };
            tray.set_status(icon, &tooltip);
        }
        self.push_snapshot(cx);
    }

    fn toggle_recording(&self) {
        self.runtime.toggle(match self.stage {
            TakeStage::Recording(kind) => kind,
            TakeStage::Idle | TakeStage::Processing => TakeKind::Dictate,
        });
    }

    /* ── Overlay ── */

    async fn pin_overlay(&mut self, cx: &mut AsyncApp, pinned: bool) {
        self.lifecycle.set_pinned(pinned);
        self.reasons.pinned = pinned;
        self.sync_overlay(cx).await;
    }

    fn overlay_actions(&self) -> OverlayActions {
        let push = |event: fn() -> ShellEvent| -> Option<ViewAction> {
            let events = self.events.clone();
            Some(Rc::new(move |_: &mut Window, _: &mut App| {
                events.send(event());
            }))
        };
        OverlayActions {
            on_cancel: push(|| ShellEvent::OverlayCancel),
            on_stop: push(|| ShellEvent::OverlayStop),
            on_dismiss: push(|| ShellEvent::OverlayDismiss),
            on_drag_start: push(|| ShellEvent::OverlayDrag),
            on_notice_action: None,
        }
    }

    async fn ensure_overlay(&mut self, cx: &mut AsyncApp) {
        if !self.lifecycle.request_overlay() {
            return;
        }
        let click_through = self.settings.app.overlay_click_through;
        let opened = OverlayWindow::open(
            cx,
            Rc::clone(&self.scope),
            OverlayOptions::from_settings(&self.settings, self.tokens),
            self.overlay_actions(),
            click_through,
        )
        .await;
        match opened {
            Ok(overlay) => {
                self.watch_appearance(cx, overlay.window());
                self.overlay = Some(overlay);
                self.overlay_click_through = click_through;
                self.lifecycle.overlay_opened();
                self.graphics_work = true;
                crate::mark_first_window_opened();
            }
            Err(e) => {
                self.lifecycle.overlay_closed();
                self.graphics_failed("overlay", &e);
            }
        }
    }

    fn graphics_failed(&mut self, what: &str, error: &anyhow::Error) {
        let why = format!("{error:#}");
        log::error!("{why}");
        self.ledger.record(format!("window-{what}"), &why);
        if !self.graphics_work {
            self.fatal = Some(Failure::Graphics(why));
        }
    }

    async fn sync_overlay(&mut self, cx: &mut AsyncApp) {
        if let Some(card) = self.reasons.card(&self.settings.app.overlay_mode) {
            self.ensure_overlay(cx).await;
            let hidden = self.lifecycle.overlay() == OverlaySlot::Hidden;
            if let Some(overlay) = &self.overlay
                && (hidden
                    || self.shown_card.as_ref() != Some(&card)
                    || overlay.preferred_size(cx) != self.shown_size)
            {
                let at = anchor(&self.settings.app.overlay_anchor);
                match overlay.show(cx, card.clone(), at) {
                    Ok(()) => {
                        self.shown_size = overlay.preferred_size(cx);
                        self.lifecycle.overlay_shown();
                        self.shown_card = Some(card);
                        self.write_probe(cx);
                    }
                    Err(e) => {
                        log::error!("The overlay could not be shown: {e:#}");
                        self.ledger.record("overlay-show", format!("{e:#}"));
                    }
                }
            }
        } else if self.lifecycle.overlay() == OverlaySlot::Shown {
            if let Some(overlay) = &self.overlay
                && let Err(e) = overlay.hide(cx)
            {
                log::error!("The overlay could not be hidden: {e:#}");
            }
            self.lifecycle.overlay_hidden();
            self.shown_card = None;
            self.rest_overlay(cx);
            self.write_probe(cx);
        }
        self.sync_scope(cx);
    }

    /// Lets the user move the overlay and remembers where it was put. The
    /// system runs the move, so this returns once the button is released.
    fn drag_overlay(&mut self, cx: &mut AsyncApp) {
        let Some(overlay) = &self.overlay else {
            return;
        };
        let before = overlay.current_origin();
        if let Err(e) = overlay.begin_drag() {
            log::warn!("The overlay could not be moved: {e:#}");
            return;
        }
        let after = overlay.current_origin();
        if let Some((x, y)) = after.filter(|_| after != before) {
            self.change_settings(cx, |settings| {
                settings.app.overlay_anchor = OverlayAnchor::Custom { x, y };
            });
            self.push_snapshot(cx);
        }
    }

    fn rest_overlay(&mut self, cx: &AsyncApp) {
        if let Some(generation) = self.lifecycle.arm_idle() {
            let keep_warm = if self.headless {
                OVERLAY_KEEP_WARM_HEADLESS
            } else {
                OVERLAY_KEEP_WARM
            };
            self.after(cx, keep_warm, ShellEvent::OverlayIdle(generation));
        }
    }

    fn close_overlay(&mut self, cx: &mut AsyncApp) {
        if let Some(overlay) = self.overlay.take() {
            overlay.close(cx);
        }
        self.shown_card = None;
        self.lifecycle.overlay_closed();
        self.write_probe(cx);
    }

    /// Closes an overlay that treats clicks other than the settings say.
    /// Returns whether it did.
    fn close_outdated_overlay(&mut self, cx: &mut AsyncApp) -> bool {
        let outdated = self.overlay.is_some()
            && self.overlay_click_through != self.settings.app.overlay_click_through;
        if outdated {
            self.close_overlay(cx);
        }
        outdated
    }

    /// Shows changed colours, fonts and scope settings in the open overlay.
    fn restyle_overlay(&self, cx: &mut AsyncApp) {
        if let Some(overlay) = &self.overlay {
            let mut options = OverlayOptions::from_settings(&self.settings, self.tokens);
            // A fact about the window, which the settings know nothing of.
            options.uses_direct_composition = overlay.uses_direct_composition();
            overlay.update(cx, |view, _, cx| view.set_options(options, cx));
        }
    }

    /* ── Main window ── */

    async fn open_main(&mut self, cx: &mut AsyncApp) {
        // Held until the window has the focus.
        let quiet = self.runtime.hotkeys().suspend_temporarily();
        if let Some(main) = &self.main
            && main
                .window
                .update(cx, |_, window, _| window.activate_window())
                .is_ok()
        {
            self.push_snapshot(cx);
            return;
        }
        // Without a window nobody watched whether the system changed.
        let dark = cx.update(|cx| is_dark(cx.window_appearance()));
        self.appearance_changed(cx, dark);
        self.main_generation += 1;
        let generation = self.main_generation;
        let command_events = self.events.clone();
        let close_events = self.events.clone();
        let commands: CommandSink = Arc::new(move |command| {
            command_events.send(ShellEvent::Shell(generation, Box::new(command)));
        });
        let parts = MainParts {
            snapshot: self.build_snapshot(),
            scope: Rc::clone(&self.scope),
            fft: Rc::clone(&self.fft),
            commands,
            on_closed: Rc::new(move || {
                close_events.send(ShellEvent::MainClosed(generation));
            }),
        };
        let opened = MainWindow::open(cx, parts).await;
        drop(quiet);
        match opened {
            Ok(main) => {
                self.watch_appearance(cx, main.window);
                self.main = Some(main);
                self.graphics_work = true;
                crate::mark_first_window_opened();
                self.lifecycle.set_main_open(true);
                self.sync_status(cx);
                self.sync_scope(cx);
                self.refresh_all(cx);
                self.watch_servers(cx);
                self.write_probe(cx);
            }
            Err(e) => {
                self.main = None;
                self.lifecycle.set_main_open(false);
                self.graphics_failed("main", &e);
            }
        }
    }

    async fn show_workspace(&mut self, cx: &mut AsyncApp, workspace: WorkspaceId) {
        self.open_main(cx).await;
        if let Some(main) = &self.main {
            main.update(cx, |root, window, cx| {
                root.show_workspace(workspace, window, cx);
            });
        }
    }

    /// Ends everything that was only there for the main window.
    fn main_closed(&mut self, cx: &mut AsyncApp) {
        self.main = None;
        self.hotkey = None;
        self.view.hotkey_recording = None;
        self.view.hotkey_errors.clear();
        self.preview_requested = false;
        self.live_fft_requested = false;
        self.mic_test = false;
        self.monitor = None;
        self.stop_playback(cx);
        self.commit_delete();
        self.lifecycle.set_main_open(false);
        self.sync_scope(cx);
        self.rest_overlay(cx);
        self.write_probe(cx);
    }

    /// Hears from `window` when the system switches between light and dark.
    fn watch_appearance(&self, cx: &mut AsyncApp, window: gpui_kit::AnyWindowHandle) {
        let events = self.events.clone();
        watch_appearance(window, cx, move |dark| {
            events.post(move |shell, cx| shell.appearance_changed(cx, dark));
        });
    }

    fn appearance_changed(&mut self, cx: &mut AsyncApp, dark: bool) {
        if self.system_is_dark == dark {
            return;
        }
        self.system_is_dark = dark;
        self.tokens = cx.update(|cx| apply_theme_with_appearance(&self.settings, dark, cx));
        self.restyle_overlay(cx);
        self.push_snapshot(cx);
    }

    /* ── Listening without a take ── */

    /// Opens the microphone when something asked for it, and closes it when
    /// nothing does any more.
    fn sync_monitor(&mut self, cx: &mut AsyncApp) {
        let wanted = self.preview_requested || self.live_fft_requested || self.mic_test;
        if wanted && self.monitor.is_none() {
            self.start_listening(cx);
        } else if !wanted && self.monitor.is_some() {
            self.monitor = None;
            self.settle(cx);
        } else {
            self.sync_scope(cx);
        }
    }

    fn start_listening(&mut self, cx: &mut AsyncApp) {
        self.monitor = None;
        self.monitor_outdated = false;
        let events = self.events.clone();
        let started = Monitor::start(
            Arc::clone(&self.settings),
            Arc::clone(&self.tap),
            Arc::clone(&self.ledger),
            move |e| {
                events.send(ShellEvent::MonitorFailed(e));
            },
        );
        match started {
            Ok(monitor) => {
                self.monitor = Some(monitor);
                self.sync_scope(cx);
            }
            Err(e) => {
                let error = FsError::from_io("app.thread", "Could not start listening", e);
                self.listening_failed(cx, &error);
            }
        }
    }

    fn listening_failed(&mut self, cx: &mut AsyncApp, error: &FsError) {
        self.report(NoticeSource::Audio, error);
        self.preview_requested = false;
        self.live_fft_requested = false;
        self.mic_test = false;
        self.monitor = None;
        self.settle(cx);
        self.push_snapshot(cx);
    }

    /* ── Pictures ── */

    fn settle(&mut self, cx: &mut AsyncApp) {
        self.settling = true;
        self.settle_generation += 1;
        self.after(cx, SETTLE, ShellEvent::SettleDue(self.settle_generation));
        self.sync_scope(cx);
    }

    fn sync_scope(&mut self, cx: &mut AsyncApp) {
        let live = self.monitor.is_some()
            || self.settling
            || self.view.live.is_active
            || matches!(self.stage, TakeStage::Recording(_));
        let (main_scope, main_fft) = self
            .main
            .as_ref()
            .and_then(|main| main.read(cx, |root, cx| root.visuals_demand(cx)))
            .unwrap_or((false, false));
        let overlay = self.lifecycle.overlay() == OverlaySlot::Shown;
        self.worker.set_demand(ScopeDemand {
            scope: live && (overlay || main_scope || self.preview_requested),
            fft: live && (main_fft || self.live_fft_requested),
        });
    }

    /* ── Settings ── */

    fn change_settings(&mut self, cx: &mut AsyncApp, change: impl FnOnce(&mut Settings)) {
        let before = Arc::clone(&self.settings);
        let mut next = Settings::clone(&before);
        change(&mut next);
        if next == *before {
            return;
        }
        self.monitor_outdated |= next.input != before.input;
        let now = Arc::new(next);
        self.settings = Arc::clone(&now);
        self.worker.apply_settings(&now);
        self.runtime.set_settings(Arc::clone(&now));

        self.tokens = ThemeTokens::for_interface(&now.interface, self.system_is_dark);
        self.restyle_overlay(cx);
        let (old, new) = (&before.app, &now.app);
        if old.overlay_mode != new.overlay_mode
            || old.overlay_anchor != new.overlay_anchor
            || old.overlay_click_through != new.overlay_click_through
            || before.overlay_scope != now.overlay_scope
        {
            self.events.send(ShellEvent::OverlayChanged);
        }
        if old.update_channel != new.update_channel {
            self.forget_update();
            self.view.update.channel = release_channel_from_setting(new.update_channel);
        }
        if old.start_at_login != new.start_at_login {
            self.set_autostart(cx, new.start_at_login);
        }

        self.unsaved = true;
        self.save_generation += 1;
        self.after(cx, SAVE_DELAY, ShellEvent::SaveDue(self.save_generation));
    }

    fn set_autostart(&self, cx: &AsyncApp, on: bool) {
        self.work(
            cx,
            move || {
                if on {
                    fs_platform::autostart::enable(&[])
                } else {
                    fs_platform::autostart::disable()
                }
            },
            |shell, cx, done| {
                if let Err(e) = done {
                    shell.raise(
                        NoticeSource::Platform,
                        NoticeSeverity::Error,
                        "app.autostart",
                        format!("Starting at login could not be changed: {e:#}"),
                    );
                }
                shell.refresh_system(cx);
            },
        );
    }

    /// The user stopped changing things: now do what would be wasted on every
    /// step of a slider or every letter of a path.
    fn settings_settled(&mut self, cx: &mut AsyncApp) {
        let now = Arc::clone(&self.settings);
        let before = std::mem::replace(&mut self.settled, Arc::clone(&now));
        if std::mem::take(&mut self.monitor_outdated) && self.monitor.is_some() {
            self.start_listening(cx);
        }
        if before.recognition.model != now.recognition.model {
            self.refresh_models(cx);
        }
        if before.tts != now.tts {
            self.refresh_voice(cx);
        }
        if before.litert.binary_path != now.litert.binary_path
            || before.cli_agent.agy_binary != now.cli_agent.agy_binary
            || before.cli_agent.claude_binary != now.cli_agent.claude_binary
        {
            self.refresh_programs(cx);
        }
        if before.recall.output_dir != now.recall.output_dir {
            self.recall_moved(cx);
        }
        if before.app.mcp_enabled != now.app.mcp_enabled {
            self.refresh_system(cx);
        }
        self.save_settings(cx);
        self.push_snapshot(cx);
    }

    fn save_settings(&mut self, cx: &AsyncApp) {
        self.unsaved = false;
        if !self.may_save {
            log::warn!("The settings file could not be read, so it is not replaced");
            return;
        }
        let before = self.saving.take();
        let (settings, path) = (Arc::clone(&self.settings), self.settings_path.clone());
        let ledger = Arc::clone(&self.ledger);
        self.saving = Some(cx.background_executor().spawn(async move {
            // An older version must not be written over this one.
            if let Some(before) = before {
                before.await;
            }
            save(&settings, &path, &ledger);
        }));
    }

    /* ── Probe and exit ── */

    fn write_probe(&self, cx: &mut AsyncApp) {
        let Some(path) = &self.probe_path else {
            return;
        };
        let state: WindowingState = self.lifecycle.state();
        let active_ws = self
            .main
            .as_ref()
            .filter(|_| self.lifecycle.main_open())
            .and_then(|main| main.read(cx, |root, cx| root.active_workspace_id(cx)));
        let main_ref = self
            .main
            .as_ref()
            .filter(|_| self.lifecycle.main_open())
            .zip(active_ws);
        let layout = LayoutProbe::take(
            cx,
            state,
            self.lifecycle.overlay() == OverlaySlot::Shown,
            self.overlay.as_ref(),
            main_ref,
            self.cpu,
        );
        if let Err(e) = probe::write(path, &layout) {
            log::warn!("{e:#}");
        }
    }

    async fn finish(mut self, cx: &mut AsyncApp) {
        self.commit_delete();
        self.cancel_jobs();
        self.hotkey = None;
        self.monitor = None;
        self.mute = None;
        if let Some(overlay) = self.overlay.take() {
            if let Err(e) = overlay.hide(cx) {
                log::debug!("The overlay could not be hidden: {e:#}");
            }
            overlay.close(cx);
        }
        if let Some(main) = self.main.take() {
            let _ = main
                .window
                .update(cx, |_, window, _| window.remove_window());
        }
        // A note that is being written is finished.
        if let Some(busy) = self.recall_busy.take() {
            busy.await;
        }
        if let Some(saving) = self.saving.take() {
            saving.await;
        }
        if self.unsaved && self.may_save {
            save(&self.settings, &self.settings_path, &self.ledger);
        }
    }
}

fn save(settings: &Settings, path: &Path, ledger: &FailureLedger) {
    if let Err(e) = fs_settings::save(path, settings) {
        log::error!("The settings were not saved: {e:#}");
        ledger.record("settings-save", format!("{e:#}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn notice(severity: NoticeSeverity) -> Notice {
        Notice::new(NoticeSource::Engine, "engine.test", severity, "Broken")
    }

    #[test]
    fn nothing_to_say_means_no_overlay() {
        let idle = OverlayReasons::default();
        for mode in [OverlayMode::Off, OverlayMode::Pill, OverlayMode::Live] {
            assert_eq!(idle.card(&mode), None);
        }
    }

    #[test]
    fn a_take_shows_the_card_the_user_chose() {
        let take = OverlayReasons {
            in_take: true,
            ..OverlayReasons::default()
        };
        assert_eq!(take.card(&OverlayMode::Pill), Some(OverlayCard::Minimal));
        assert_eq!(take.card(&OverlayMode::Live), Some(OverlayCard::Live));
        assert_eq!(take.card(&OverlayMode::Off), None);
    }

    #[test]
    fn a_door_recording_is_visible_even_with_the_overlay_off() {
        let door = OverlayReasons {
            indicator: true,
            in_take: true,
            notice: Some(notice(NoticeSeverity::Error)),
            ..OverlayReasons::default()
        };
        assert_eq!(door.card(&OverlayMode::Off), Some(OverlayCard::Minimal));
    }

    #[test]
    fn a_notice_replaces_the_lingering_result() {
        let reasons = OverlayReasons {
            lingering: true,
            notice: Some(notice(NoticeSeverity::Error)),
            ..OverlayReasons::default()
        };
        let card = reasons.card(&OverlayMode::Pill);
        assert!(matches!(card, Some(OverlayCard::Notice(_))));
    }

    #[test]
    fn the_status_names_the_most_urgent_thing() {
        let broken = notice(NoticeSeverity::Error);
        let ready = ModelState::Ready("publisher/repo/model-Q4.gguf".to_owned());
        let recording = TakeStage::Recording(TakeKind::Dictate);
        assert_eq!(status_line(recording, &ready, Some(&broken)), "Recording");
        assert_eq!(
            status_line(TakeStage::Idle, &ready, Some(&broken)),
            "Broken"
        );
        assert_eq!(
            status_line(TakeStage::Idle, &ready, None),
            "Ready with model-Q4"
        );
    }

    #[test]
    fn only_a_problem_changes_the_idle_tray_icon() {
        let info = notice(NoticeSeverity::Info);
        let warning = notice(NoticeSeverity::Warning);
        assert_eq!(tray_status(TakeStage::Idle, Some(&info)), TrayStatus::Idle);
        assert_eq!(
            tray_status(TakeStage::Idle, Some(&warning)),
            TrayStatus::Notice
        );
        assert_eq!(
            tray_status(TakeStage::Processing, Some(&warning)),
            TrayStatus::Transcribing
        );
    }

    #[test]
    fn every_recognizer_keeps_its_state_in_the_overlay() {
        let cases = [
            (MultiSttSlotStatus::Pending, SlotStatus::Waiting),
            (MultiSttSlotStatus::Streaming, SlotStatus::Streaming),
            (MultiSttSlotStatus::Done, SlotStatus::Done),
            (
                MultiSttSlotStatus::Failed("broken".to_owned()),
                SlotStatus::Failed,
            ),
        ];
        for (status, expected) in cases {
            let shown = slot(MultiSttSlotSnapshot {
                model_id: "publisher/repo/model.gguf".to_owned(),
                label: "Model 2".to_owned(),
                text: "hello".to_owned(),
                status,
            });
            assert_eq!(shown.status, expected);
            assert_eq!(shown.label.as_ref(), "Model 2");
            assert_eq!(shown.text.as_ref(), "hello");
        }
    }

    #[test]
    fn a_live_session_is_shown_one_segment_per_line() {
        let shown = live_session(&LiveModeSnapshot {
            active: true,
            session_dir: Some(PathBuf::from("live")),
            chunks_completed: 2,
            full_transcript: "One.\n\nTwo.".to_owned(),
            transcript_tail: "thr".to_owned(),
            ..LiveModeSnapshot::default()
        });
        assert!(shown.is_active);
        assert_eq!(shown.segments, ["One.", "Two."]);
        assert_eq!(shown.tentative, "thr");
        assert_eq!((shown.chunk_index, shown.folder.as_str()), (2, "live"));
    }

    #[test]
    fn the_system_appearance_only_decides_the_system_theme() {
        let mut interface = Settings::default().interface;
        let is_dark = |interface: &_, system| ThemeTokens::for_interface(interface, system).is_dark;
        interface.theme = fs_settings::Theme::System;
        assert!(is_dark(&interface, true) && !is_dark(&interface, false));
        interface.theme = fs_settings::Theme::Light;
        assert!(!is_dark(&interface, true));
        interface.theme = fs_settings::Theme::Dark;
        assert!(is_dark(&interface, false));
    }
}
