//! The shell: one foreground task that owns the windows, the tray icon and the
//! [`Runtime`], and reacts to one queue of [`ShellEvent`]s.
//!
//! Views, the tray, other launches and the runtime only ever push an event. So
//! every window change happens here, between GPUI updates, where native Win32/
//! Cocoa calls are allowed (see [`crate::overlay_window`]) and where updating
//! [`UltimateShellView`] can never re-enter its own update closure.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use fs_app::coordinator::TakeKind;
use fs_app::notices::NoticeUpdate;
use fs_core::{FailureLedger, FsError, LatencyReceipt, Notice, NoticeSeverity, NoticeSource};
use fs_platform::paths::AppPaths;
use fs_platform::single_instance::LaunchCommand;
use fs_platform::tray::{TrayAction, TrayBridge, TrayStatus};
use fs_settings::{OverlayMode, Settings, UpdateChannel};
use fs_store::{
    DiskStatus, HistoryEntry, HistoryStore, ModelInfo, StatisticsRange, StatisticsSummary, catalog,
    local_hf_copy,
};
use fs_ui::shell::{
    BuildDiagnosticsSnapshot, CommandSink, DictationPhase, DoorStatusSnapshot, FileJob, OpenNote,
    RecallSnapshot, ReleaseChannel, ShellCommand, ShellSnapshot, UpdateState, UpdateStatusSnapshot,
};
use fs_ui::{
    FftReader, NoticeCard, OverlayActions, OverlayCard, OverlayOptions, ScopeReader, ThemeTokens,
    ViewAction, apply_theme, share_fft_reader, share_scope_reader,
};
use gpui_kit::{App, AsyncApp, Task, Window};

use crate::lifecycle::{
    Lifecycle, OVERLAY_KEEP_WARM, OVERLAY_KEEP_WARM_HEADLESS, OverlaySlot, WindowingState,
};
use crate::main_window::{MainParts, MainWindow};
use crate::overlay_window::{OverlayWindow, anchor};
use crate::probe::{self, CpuProbe, LayoutProbe};
use crate::runtime_wiring::audio::{Monitor, ScopeDemand, ScopeTap, ScopeWorker};
use crate::runtime_wiring::{LoadedSettings, ModelState, Runtime, TakeEnd, UiEvent, UiSink};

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
    let tokens = apply_theme(&start.loaded.settings, cx);
    cx.spawn(async move |cx| {
        let (events, inbox) = async_channel::unbounded();
        let (open_main, commands) = (start.open_main, start.commands.clone());
        let result = match Shell::start(cx, start, tokens, events) {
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

enum ShellEvent {
    Ui(UiEvent),
    Tray(TrayAction),
    Launch(LaunchCommand),
    /// A command emitted by [`UltimateShellView`] (queued to avoid re-entrancy).
    Shell(u64, Box<ShellCommand>),
    /// The main window closed.
    MainClosed(u64),
    /// Result of an async update check.
    UpdateChecked(UpdateState),
    OverlayStop,
    OverlayCancel,
    OverlayDismiss,
    MonitorFailed(FsError),
    HideDue(u64),
    SettleDue(u64),
    SaveDue(u64),
    OverlayIdle(u64),
}

/// Passes everything from `from` on to the shell.
fn forward<T: 'static>(
    cx: &AsyncApp,
    from: async_channel::Receiver<T>,
    to: async_channel::Sender<ShellEvent>,
    wrap: fn(T) -> ShellEvent,
) {
    cx.spawn(async move |_| {
        while let Ok(value) = from.recv().await {
            if to.send(wrap(value)).await.is_err() {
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

fn catalog_models(models_dir: &Path) -> Vec<ModelInfo> {
    catalog()
        .iter()
        .filter_map(|descriptor| {
            let file = descriptor.default_file()?;
            let mut info = descriptor.to_model_info_for_file(file, &DiskStatus::default());
            info.is_downloaded = local_hf_copy(models_dir, &info.id, &info.filename).is_some();
            Some(info)
        })
        .collect()
}

struct Shell {
    runtime: Runtime,
    events: async_channel::Sender<ShellEvent>,
    paths: AppPaths,
    settings: Arc<Settings>,
    settings_path: PathBuf,
    may_save: bool,
    ledger: Arc<FailureLedger>,
    tap: Arc<ScopeTap>,
    worker: ScopeWorker,
    scope: ScopeReader,
    fft: FftReader,
    tokens: ThemeTokens,
    tray: Option<TrayBridge>,

    lifecycle: Lifecycle,
    headless: bool,
    overlay: Option<OverlayWindow>,
    shown_card: Option<OverlayCard>,
    reasons: OverlayReasons,
    main: Option<MainWindow>,
    main_generation: u64,

    /// The microphone kept open for the overlay preview or Live FFT view.
    monitor: Option<Monitor>,
    monitor_outdated: bool,
    preview_requested: bool,
    live_fft_requested: bool,

    stage: TakeStage,
    model: ModelState,
    notice: Option<Notice>,
    notice_revision: u64,
    last_receipt: Option<LatencyReceipt>,
    last_take_text: String,

    /* Cached shell view-model slices. */
    microphones: Vec<String>,
    history_store: Option<HistoryStore>,
    history: Vec<HistoryEntry>,
    history_results: Option<(String, Vec<i32>)>,
    statistics: Option<StatisticsSummary>,
    file_queue: Vec<FileJob>,
    recall_open: Option<OpenNote>,
    recall_unlock_error: Option<String>,
    release_channel: ReleaseChannel,
    update_state: UpdateState,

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
        events: async_channel::Sender<ShellEvent>,
    ) -> anyhow::Result<Self> {
        let settings = Arc::new(start.loaded.settings.clone());
        let paths = start.paths.clone();
        let tap = Arc::new(ScopeTap::new(&settings));
        let (worker, readers) = ScopeWorker::start(Arc::clone(&tap), &settings)
            .context("could not start the scope thread")?;
        let ui_events = events.clone();
        let ui: UiSink = Arc::new(move |event: UiEvent| {
            let _ = ui_events.try_send(ShellEvent::Ui(event));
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

        let microphones = fs_audio::list_input_devices()
            .map(|list| list.into_iter().map(|d| d.name).collect())
            .unwrap_or_default();
        let history_store = HistoryStore::open(paths.history_db(), paths.recordings()).ok();
        let release_channel = release_channel_from_setting(settings.app.update_channel);

        let mut shell = Self {
            runtime,
            events,
            paths,
            settings,
            settings_path: start.loaded.path,
            may_save: start.loaded.may_save,
            ledger: start.ledger,
            tap,
            worker,
            scope: share_scope_reader(readers.scope),
            fft: share_fft_reader(readers.fft),
            tokens,
            tray,
            lifecycle: Lifecycle::default(),
            headless: start.headless,
            overlay: None,
            shown_card: None,
            reasons: OverlayReasons::default(),
            main: None,
            main_generation: 0,
            monitor: None,
            monitor_outdated: false,
            preview_requested: false,
            live_fft_requested: false,
            stage: TakeStage::Idle,
            model: ModelState::NotSelected,
            notice: None,
            notice_revision: 0,
            last_receipt: None,
            last_take_text: String::new(),
            microphones,
            history_store,
            history: Vec::new(),
            history_results: None,
            statistics: None,
            file_queue: Vec::new(),
            recall_open: None,
            recall_unlock_error: None,
            release_channel,
            update_state: UpdateState::Unknown,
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
        };
        shell.reload_history_cache();
        Ok(shell)
    }

    fn reload_history_cache(&mut self) {
        let Some(store) = &self.history_store else {
            return;
        };
        if let Ok(page) = store.get_entries(None, Some(100)) {
            self.history = page.entries;
        }
        let end_ms = unix_ms_now();
        let start_ms = (end_ms - 30.0 * 86_400_000.0).max(0.0);
        if let Ok(stats) = store.summarize_statistics(StatisticsRange { start_ms, end_ms }) {
            self.statistics = Some(stats);
        }
    }

    fn recall_vault_dir(&self) -> PathBuf {
        self.settings
            .recall
            .output_dir
            .as_deref()
            .filter(|dir| !dir.trim().is_empty())
            .map_or_else(|| self.paths.recall(), PathBuf::from)
    }

    fn build_recall_snapshot(&self) -> RecallSnapshot {
        let vault = self.recall_vault_dir();
        let encryption = fs_store::RecallEncryptionStatus {
            enabled: fs_store::is_encrypted(&vault),
            unlocked: fs_store::is_unlocked(),
        };
        let notes = fs_store::list_notes_any(&vault)
            .map(|(notes, _)| notes)
            .unwrap_or_default();
        RecallSnapshot {
            encryption,
            notes,
            open: self.recall_open.clone(),
            unlock_error: self.recall_unlock_error.clone(),
        }
    }

    fn build_diagnostics(&self) -> BuildDiagnosticsSnapshot {
        let info = crate::cli::build_info();
        let qos = if self.cpu.soft_p_core_sets_applied {
            format!(
                "Soft P-core CPU Sets active ({} P-core LPs primary, {} E-core LPs overflow)",
                self.cpu.p_core_lps, self.cpu.e_core_lps
            )
        } else if self.cpu.eco_qos_disabled {
            "EcoQoS disabled (standard OS scheduler)".to_owned()
        } else {
            "Default OS scheduler".to_owned()
        };
        BuildDiagnosticsSnapshot {
            version: info.version.to_owned(),
            commit: info.commit.to_owned(),
            build_date: info.build_timestamp.to_owned(),
            target: info.target.to_owned(),
            cpu_name: format!(
                "{} P-core LPs / {} E-core LPs",
                self.cpu.p_core_lps, self.cpu.e_core_lps
            ),
            performance_cores: self.cpu.p_core_lps as u32,
            efficiency_cores: self.cpu.e_core_lps as u32,
            qos,
            is_portable: self.paths.data == self.paths.local_data
                && self.paths.data == self.paths.config,
            is_autostart_registered: fs_platform::autostart::is_enabled().unwrap_or(false),
            data_dir: self.paths.data.display().to_string(),
        }
    }

    fn build_snapshot(&self) -> ShellSnapshot {
        let phase = match self.stage {
            TakeStage::Idle => DictationPhase::Idle,
            TakeStage::Recording(_) => DictationPhase::Recording,
            TakeStage::Processing => DictationPhase::Transcribing,
        };
        ShellSnapshot {
            settings: (*self.settings).clone(),
            system_is_dark: true,
            backend: self.settings.recognition.accelerator,
            is_model_loaded: matches!(self.model, ModelState::Ready(_)),
            microphones: self.microphones.clone(),
            phase,
            last_receipt: self.last_receipt,
            last_take_text: self.last_take_text.clone(),
            notices: self.runtime.notices().active(),
            failures: self.ledger.snapshot(),
            door: DoorStatusSnapshot {
                is_door_running: self.paths.door_discovery().is_file(),
                is_mcp_running: self.settings.app.mcp_enabled,
                clients: 0,
            },
            flight_log: crate::logging::flight_snapshot(),
            history: self.history.clone(),
            history_results: self.history_results.clone(),
            file_queue: self.file_queue.clone(),
            recall: self.build_recall_snapshot(),
            models: catalog_models(&self.paths.models()),
            statistics: self.statistics.clone(),
            diagnostics: self.build_diagnostics(),
            update: UpdateStatusSnapshot {
                channel: self.release_channel,
                state: self.update_state.clone(),
            },
            ..ShellSnapshot::default()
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

    async fn run(
        mut self,
        cx: &mut AsyncApp,
        inbox: &async_channel::Receiver<ShellEvent>,
        open_main: bool,
        commands: Vec<LaunchCommand>,
    ) -> Result<(), Failure> {
        for command in commands {
            let _ = self.events.try_send(ShellEvent::Launch(command));
        }
        if !self.headless {
            self.ensure_overlay(cx).await;
            self.rest_overlay(cx);
        }
        if open_main && self.fatal.is_none() {
            self.open_main(cx).await;
        }
        self.write_probe(cx);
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
            ShellEvent::Tray(TrayAction::OpenSettings)
            | ShellEvent::Launch(LaunchCommand::OpenSettings) => self.open_main(cx).await,
            ShellEvent::Tray(TrayAction::ToggleOverlay) => {
                self.pin_overlay(cx, !self.lifecycle.pinned()).await;
            }
            ShellEvent::Tray(TrayAction::ToggleRecording) => self.toggle_recording(),
            ShellEvent::Tray(TrayAction::CancelDictation) => self.runtime.cancel(),
            ShellEvent::Tray(TrayAction::CopyLastTake) => {
                let text = if !self.last_take_text.is_empty() {
                    Some(self.last_take_text.clone())
                } else {
                    self.history
                        .first()
                        .map(|row| {
                            row.post_processed_text
                                .clone()
                                .unwrap_or_else(|| row.transcription_text.clone())
                        })
                        .filter(|t| !t.is_empty())
                };
                if let Some(text) = text {
                    cx.update(|cx| {
                        cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(text))
                    });
                }
            }
            ShellEvent::Tray(TrayAction::UnloadModel) => self.runtime.unload_model(),
            ShellEvent::Tray(TrayAction::CheckUpdates) => {
                self.update_state = UpdateState::Checking;
                self.push_snapshot(cx);
                self.spawn_update_check(cx);
            }
            ShellEvent::Launch(LaunchCommand::Toggle) => self.runtime.toggle(TakeKind::Dictate),
            ShellEvent::Launch(LaunchCommand::TogglePostProcess) => {
                self.runtime.toggle(TakeKind::PostProcess);
            }
            ShellEvent::Launch(LaunchCommand::Cancel) => self.runtime.cancel(),
            ShellEvent::Launch(LaunchCommand::TranscribeFile(path)) => {
                self.runtime.transcribe_file(path);
            }
            ShellEvent::Shell(generation, command) => {
                if generation == self.main_generation {
                    self.on_shell_command(cx, *command).await;
                }
            }
            ShellEvent::MainClosed(generation) => {
                if generation == self.main_generation {
                    self.main = None;
                    self.preview_requested = false;
                    self.live_fft_requested = false;
                    self.monitor = None;
                    self.lifecycle.set_main_open(false);
                    self.sync_scope(cx);
                    self.rest_overlay(cx);
                    self.write_probe(cx);
                    return self.tray.is_some() || self.headless;
                }
            }
            ShellEvent::UpdateChecked(state) => {
                self.update_state = state;
                self.push_snapshot(cx);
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
            ShellEvent::MonitorFailed(e) => {
                self.runtime.notices().raise(Notice::from_error(
                    NoticeSource::Audio,
                    NoticeSeverity::Error,
                    &e,
                ));
                self.preview_requested = false;
                self.live_fft_requested = false;
                self.stop_listening(cx);
            }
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

    /// Sends `event` to this shell once, after `delay`.
    fn after(&self, cx: &AsyncApp, delay: Duration, event: ShellEvent) {
        let events = self.events.clone();
        let timer = cx.background_executor().timer(delay);
        cx.spawn(async move |_| {
            timer.await;
            let _ = events.try_send(event);
        })
        .detach();
    }

    /* ── Runtime events ── */

    async fn on_ui(&mut self, cx: &mut AsyncApp, event: UiEvent) {
        match event {
            UiEvent::Recording(kind) => self.take_started(cx, kind).await,
            UiEvent::Processing => {
                self.stage = TakeStage::Processing;
                if let Some(overlay) = &self.overlay {
                    overlay.update(cx, |view, _, cx| view.end_session(None, cx));
                }
                self.settle(cx);
                self.sync_status(cx);
            }
            UiEvent::Ended(end) => self.take_ended(cx, end).await,
            UiEvent::Notice(update) => self.on_notice(cx, update).await,
            UiEvent::Model(model) => {
                self.model = model;
                self.sync_status(cx);
            }
            UiEvent::Indicator { on, shown } => {
                self.reasons.indicator = on;
                self.sync_overlay(cx).await;
                let _ = shown.send(self.lifecycle.overlay() == OverlaySlot::Shown);
            }
        }
    }

    async fn take_started(&mut self, cx: &mut AsyncApp, kind: TakeKind) {
        self.stage = TakeStage::Recording(kind);
        self.reasons.in_take = true;
        self.reasons.lingering = false;
        self.reasons.notice = None;
        self.hide_generation += 1;
        self.runtime.bind_cancel(true);
        self.sync_status(cx);

        let model = match &self.model {
            ModelState::Ready(id) => short_name(id).to_owned(),
            _ => String::new(),
        };
        if self.reasons.card(&self.settings.app.overlay_mode).is_some() {
            self.ensure_overlay(cx).await;
        }
        if let Some(overlay) = &self.overlay {
            overlay.update(cx, |view, _, cx| view.begin_session(model.clone(), cx));
        }
        self.sync_overlay(cx).await;
    }

    async fn take_ended(&mut self, cx: &mut AsyncApp, end: TakeEnd) {
        self.stage = TakeStage::Idle;
        self.reasons.in_take = false;
        self.runtime.bind_cancel(false);
        let (text, receipt) = match &end {
            TakeEnd::Delivered(delivery) => {
                self.last_take_text.clone_from(&delivery.text);
                self.last_receipt = Some(delivery.receipt);
                (Some(delivery.text.as_str()), Some(delivery.receipt))
            }
            TakeEnd::Nothing | TakeEnd::Cancelled | TakeEnd::Failed => (None, None),
        };
        if let Some(overlay) = &self.overlay {
            overlay.update(cx, |view, _, cx| {
                view.set_transcript(text.unwrap_or(""), "", &[], cx);
                view.end_session(receipt, cx);
            });
        }
        if text.is_some() {
            self.reload_history_cache();
            self.reasons.lingering = true;
            if self.reasons.notice.is_none() {
                self.hide_after(cx, LINGER);
            }
        }
        self.settle(cx);
        self.sync_status(cx);
        self.sync_overlay(cx).await;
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
        let status = status_line(self.stage, &self.model, self.notice.as_ref());
        if let Some(tray) = &mut self.tray {
            let tooltip: String = format!("{}: {status}", fs_core::identity::NAME)
                .chars()
                .take(TOOLTIP_CHARS)
                .collect();
            tray.set_status(tray_status(self.stage, self.notice.as_ref()), &tooltip);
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
                let _ = events.try_send(event());
            }))
        };
        OverlayActions {
            on_cancel: push(|| ShellEvent::OverlayCancel),
            on_stop: push(|| ShellEvent::OverlayStop),
            on_dismiss: push(|| ShellEvent::OverlayDismiss),
            on_drag_start: None,
            on_notice_action: None,
        }
    }

    async fn ensure_overlay(&mut self, cx: &mut AsyncApp) {
        if !self.lifecycle.request_overlay() {
            return;
        }
        let opened = OverlayWindow::open(
            cx,
            Rc::clone(&self.scope),
            OverlayOptions::from_settings(&self.settings, self.tokens),
            self.overlay_actions(),
            self.settings.app.overlay_click_through,
        )
        .await;
        match opened {
            Ok(overlay) => {
                self.overlay = Some(overlay);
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
                && (hidden || self.shown_card.as_ref() != Some(&card))
            {
                let at = anchor(&self.settings.app.overlay_anchor);
                match overlay.show(cx, card.clone(), at) {
                    Ok(()) => {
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

    /* ── Main window (Phase 4 UltimateShellView) ── */

    async fn open_main(&mut self, cx: &mut AsyncApp) {
        let _quiet = self.runtime.hotkeys().suspend_temporarily();
        if let Some(main) = &self.main
            && main
                .window
                .update(cx, |_, window, _| window.activate_window())
                .is_ok()
        {
            self.push_snapshot(cx);
            return;
        }
        self.reload_history_cache();
        self.main_generation += 1;
        let generation = self.main_generation;
        let cmd_events = self.events.clone();
        let close_events = self.events.clone();
        let commands: CommandSink = Arc::new(move |command| {
            let _ = cmd_events.try_send(ShellEvent::Shell(generation, Box::new(command)));
        });
        let parts = MainParts {
            snapshot: self.build_snapshot(),
            scope: Rc::clone(&self.scope),
            fft: Rc::clone(&self.fft),
            commands,
            on_closed: Rc::new(move || {
                let _ = close_events.try_send(ShellEvent::MainClosed(generation));
            }),
        };
        match MainWindow::open(cx, parts).await {
            Ok(main) => {
                self.main = Some(main);
                self.graphics_work = true;
                crate::mark_first_window_opened();
                self.lifecycle.set_main_open(true);
                self.sync_status(cx);
                self.sync_scope(cx);
                self.write_probe(cx);
            }
            Err(e) => {
                self.main = None;
                self.lifecycle.set_main_open(false);
                self.graphics_failed("main", &e);
            }
        }
    }

    async fn on_shell_command(&mut self, cx: &mut AsyncApp, command: ShellCommand) {
        match command {
            ShellCommand::Setting(change) => {
                self.change_settings(cx, |settings| change.apply(settings));
                if let Some(overlay) = &self.overlay {
                    let options = OverlayOptions::from_settings(&self.settings, self.tokens);
                    overlay.update(cx, |view, _, cx| view.set_options(options, cx));
                }
                self.push_snapshot(cx);
            }
            ShellCommand::ToggleDictation => self.toggle_recording(),
            ShellCommand::CancelDictation => self.runtime.cancel(),
            ShellCommand::StartOverlayPreview => {
                self.preview_requested = true;
                self.start_listening(cx);
            }
            ShellCommand::StopOverlayPreview => {
                self.preview_requested = false;
                if !self.live_fft_requested {
                    self.stop_listening(cx);
                } else {
                    self.sync_scope(cx);
                }
            }
            ShellCommand::StartLiveFft => {
                self.live_fft_requested = true;
                self.start_listening(cx);
            }
            ShellCommand::StopLiveFft => {
                self.live_fft_requested = false;
                if !self.preview_requested {
                    self.stop_listening(cx);
                } else {
                    self.sync_scope(cx);
                }
            }
            ShellCommand::DismissNotice { source, code } => {
                self.runtime.notices().dismiss(source, &code);
                self.push_snapshot(cx);
            }
            ShellCommand::SearchHistory(query) => {
                let trimmed = query.trim().to_owned();
                if trimmed.is_empty() {
                    self.history_results = None;
                } else if let Some(store) = &self.history_store {
                    match store.search_entries(&trimmed, 100) {
                        Ok(hits) => {
                            let ids = hits.iter().map(|hit| hit.entry.id).collect();
                            for hit in hits {
                                if !self.history.iter().any(|h| h.id == hit.entry.id) {
                                    self.history.push(hit.entry);
                                }
                            }
                            self.history_results = Some((trimmed, ids));
                        }
                        Err(e) => log::warn!("History FTS5 search failed: {e}"),
                    }
                }
                self.push_snapshot(cx);
            }
            ShellCommand::DeleteHistory(id) => {
                self.runtime.delete_history(id);
                self.history.retain(|entry| entry.id != id);
                self.push_snapshot(cx);
            }
            ShellCommand::ToggleHistorySaved(id) => {
                if let Some(store) = &self.history_store
                    && let Err(e) = store.toggle_saved(id)
                {
                    log::warn!("Toggle saved history entry {id} failed: {e}");
                }
                self.reload_history_cache();
                self.push_snapshot(cx);
            }
            ShellCommand::PickFiles => {
                let paths = fs_platform::dialog::FilePicker::new("Select audio files")
                    .pick_audio_files("Audio files")
                    .await;
                if !paths.is_empty() {
                    for path in paths {
                        if !self.file_queue.iter().any(|job| job.path == path) {
                            self.file_queue.push(FileJob::queued(path));
                        }
                    }
                    self.push_snapshot(cx);
                }
            }
            ShellCommand::QueueFiles(paths) => {
                for path in paths {
                    if !self.file_queue.iter().any(|job| job.path == path) {
                        self.file_queue.push(FileJob::queued(path));
                    }
                }
                self.push_snapshot(cx);
            }
            ShellCommand::RemoveQueuedFile(path) => {
                self.file_queue.retain(|job| job.path != path);
                self.push_snapshot(cx);
            }
            ShellCommand::ClearFileQueue => {
                self.file_queue.clear();
                self.push_snapshot(cx);
            }
            ShellCommand::StartFileQueue => {
                let queued: Vec<PathBuf> = self.file_queue.iter().map(|j| j.path.clone()).collect();
                for path in queued {
                    self.runtime.transcribe_file(path);
                }
                self.push_snapshot(cx);
            }
            ShellCommand::UnlockRecall(secret) => {
                let vault = self.recall_vault_dir();
                match fs_store::unlock(&vault, secret.expose()) {
                    Ok(()) => self.recall_unlock_error = None,
                    Err(e) => self.recall_unlock_error = Some(e.to_string()),
                }
                self.push_snapshot(cx);
            }
            ShellCommand::LockRecall => {
                fs_store::session_lock();
                self.recall_open = None;
                self.recall_unlock_error = None;
                self.push_snapshot(cx);
            }
            ShellCommand::EncryptRecall(secret) => {
                let vault = self.recall_vault_dir();
                match fs_store::enable(&vault, secret.expose()) {
                    Ok(_) => self.recall_unlock_error = None,
                    Err(e) => self.recall_unlock_error = Some(e),
                }
                self.push_snapshot(cx);
            }
            ShellCommand::OpenNote(id) => {
                let vault = self.recall_vault_dir();
                match fs_store::read_note_any(&vault, &id) {
                    Ok(note) => {
                        self.recall_open = Some(OpenNote {
                            id: note.meta.id,
                            body: note.body,
                        });
                    }
                    Err(e) => log::warn!("Could not open Recall note {id}: {e}"),
                }
                self.push_snapshot(cx);
            }
            ShellCommand::NewNote => {
                let vault = self.recall_vault_dir();
                match fs_store::create_note_any(&vault, "Untitled note", &[]) {
                    Ok(meta) => {
                        self.recall_open = Some(OpenNote {
                            id: meta.id,
                            body: String::new(),
                        });
                    }
                    Err(e) => log::warn!("Could not create Recall note: {e}"),
                }
                self.push_snapshot(cx);
            }
            ShellCommand::SaveNote { id, body } => {
                let vault = self.recall_vault_dir();
                let title_tags = fs_store::read_note_any(&vault, &id)
                    .map(|n| (n.meta.title, n.meta.tags))
                    .unwrap_or_else(|_| ("Untitled note".to_owned(), Vec::new()));
                if let Err(e) =
                    fs_store::write_note_any(&vault, &id, &title_tags.0, &title_tags.1, &body)
                {
                    log::warn!("Could not save Recall note {id}: {e}");
                } else {
                    self.recall_open = Some(OpenNote { id, body });
                }
                self.push_snapshot(cx);
            }
            ShellCommand::DeleteNote(id) => {
                let vault = self.recall_vault_dir();
                if let Err(e) = fs_store::delete_note_any(&vault, &id) {
                    log::warn!("Could not delete Recall note {id}: {e}");
                }
                if self.recall_open.as_ref().is_some_and(|n| n.id == id) {
                    self.recall_open = None;
                }
                self.push_snapshot(cx);
            }
            ShellCommand::SetReleaseChannel(channel) => {
                self.release_channel = channel;
                if let Some(setting_channel) = channel.setting() {
                    self.change_settings(cx, |s| s.app.update_channel = setting_channel);
                }
                self.push_snapshot(cx);
            }
            ShellCommand::CheckForUpdates => {
                self.update_state = UpdateState::Checking;
                self.push_snapshot(cx);
                self.spawn_update_check(cx);
            }
            ShellCommand::OpenLink(url) => {
                if url.starts_with("https://") || url.starts_with("http://") {
                    cx.update(|cx| cx.open_url(&url));
                }
            }
            _ => {
                log::debug!("Unhandled shell command: {command:?}");
            }
        }
        self.write_probe(cx);
    }

    fn spawn_update_check(&self, cx: &AsyncApp) {
        let events = self.events.clone();
        let channel = match self.release_channel {
            ReleaseChannel::Stable => fs_update::Channel::Stable,
            ReleaseChannel::Weekly => fs_update::Channel::Weekly,
            ReleaseChannel::Nightly => fs_update::Channel::Nightly,
            ReleaseChannel::Dev => fs_update::Channel::Dev,
        };
        let info = crate::cli::build_info();
        cx.background_executor()
            .spawn(async move {
                let outcome = match fs_update::Installation::detect() {
                    Ok(installation) => {
                        let target = installation.target(info.gpu_backend);
                        let version = fs_update::Version::parse(info.version)
                            .unwrap_or_else(|_| fs_update::Version::new(0, 0, 0));
                        let checker = fs_update::UpdateChecker::new(fs_update::UpdaterConfig {
                            running: fs_update::RunningBuild {
                                version,
                                commit: info.commit.to_owned(),
                                commit_time: info.commit_time,
                                channel: info.channel.to_owned(),
                                dev_build: info.debug_assertions || info.channel == "local",
                            },
                            channel,
                            installation,
                            target,
                            public_key: fs_update::PUBLIC_KEY.to_owned(),
                            manifest_url: None,
                        });
                        let cancel = AtomicBool::new(false);
                        match checker.check_for_update(&cancel) {
                            Ok(fs_update::CheckOutcome::UpToDate)
                            | Ok(fs_update::CheckOutcome::Ahead(_)) => UpdateState::UpToDate,
                            Ok(fs_update::CheckOutcome::Available(update))
                            | Ok(fs_update::CheckOutcome::DevBuild(update)) => {
                                UpdateState::Available {
                                    version: update.version.to_string(),
                                }
                            }
                            Err(e) => UpdateState::Failed {
                                reason: e.to_string(),
                            },
                        }
                    }
                    Err(e) => UpdateState::Failed {
                        reason: e.to_string(),
                    },
                };
                let _ = events.try_send(ShellEvent::UpdateChecked(outcome));
            })
            .detach();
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
                let _ = events.try_send(ShellEvent::MonitorFailed(e));
            },
        );
        match started {
            Ok(monitor) => self.monitor = Some(monitor),
            Err(e) => log::error!("Could not start listening: {e}"),
        }
        self.sync_scope(cx);
    }

    fn stop_listening(&mut self, cx: &mut AsyncApp) {
        self.monitor = None;
        self.settle(cx);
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

    fn change_settings(&mut self, cx: &AsyncApp, change: impl FnOnce(&mut Settings)) {
        let mut next = Settings::clone(&self.settings);
        change(&mut next);
        if next == *self.settings {
            return;
        }
        self.monitor_outdated |= next.input != self.settings.input;
        self.settings = Arc::new(next);
        self.worker.apply_settings(&self.settings);
        self.runtime.set_settings(Arc::clone(&self.settings));
        self.unsaved = true;
        self.save_generation += 1;
        self.after(cx, SAVE_DELAY, ShellEvent::SaveDue(self.save_generation));
    }

    fn settings_settled(&mut self, cx: &mut AsyncApp) {
        if self.monitor_outdated && self.monitor.is_some() {
            self.start_listening(cx);
        }
        self.unsaved = false;
        if !self.may_save {
            log::warn!("The settings file could not be read, so it is not replaced");
            return;
        }
        let (settings, path) = (Arc::clone(&self.settings), self.settings_path.clone());
        let ledger = Arc::clone(&self.ledger);
        self.saving = Some(cx.background_executor().spawn(async move {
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
        self.monitor = None;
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
}
