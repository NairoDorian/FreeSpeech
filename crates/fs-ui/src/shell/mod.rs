//! The eight-workspace shell of the settings window.
//!
//! [`UltimateShellView`] is a view over a [`ShellSnapshot`]: a collapsible sidebar (`Ctrl+1..8`),
//! a command palette (`Ctrl+K`), a log console (`F12`), a 24 px status bar with four popovers and
//! a full-bleed Live Canvas mode (`Esc` leaves it). The microphone opens for the Live FFT page
//! only when the user presses `Start listening`.
//! It opens no device, file or socket. What the user does leaves as a [`ShellCommand`], and what
//! the app knows comes in through [`UltimateShellView::set_snapshot`] or the lightweight 30 Hz
//! setters (`set_levels`, `set_download_progress`, `set_live_stream`, `set_audio_playback`,
//! `set_hotkey_recording`, `set_litert_status`, `set_cli_models`).
//!
//! The command sink is called while the shell is being updated, so a host must queue a command
//! and not update the shell from inside the sink.
//!
//! Open the window with `gpui_kit::open_window`, which supplies the root the text fields and
//! toast notifications expect.

mod command_palette;
mod controls;
mod log_console;
mod parts;
mod sidebar;
mod state;
mod status_bar;
mod ws_appearance;
mod ws_audio;
mod ws_dictate;
mod ws_models;
mod ws_statistics;
mod ws_system;
mod ws_transcribe;
mod ws_visuals;

#[cfg(all(test, feature = "ui-test"))]
mod shell_tests;

use std::collections::BTreeSet;
use std::rc::Rc;

use fs_settings::{HistoryRetention, LiveFftSettings};
use fs_store::HistoryEntry;
use gpui_kit::component::input::Escape;
use gpui_kit::component::notification::Notification;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Icon, IconName, Sizable as _, WindowExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Div, Entity, FocusHandle, FontWeight, Global,
    InteractiveElement as _, IntoElement, KeyBinding, ParentElement as _, Render, ScrollHandle,
    SharedString, StatefulInteractiveElement as _, Styled as _, Subscription, Window, div, px, rgb,
};

pub use command_palette::{PaletteAction, PaletteEntry, filter_entries, fuzzy_score};
pub use controls::Dial;
pub use log_console::{LogLine, parse_flight_log};
pub use state::{
    AudioPlaybackState, BuildDiagnosticsSnapshot, CliModelOption, CommandSink, DayBucket,
    DictationPhase, DoorStatusSnapshot, DownloadProgress, FileJob, FileJobStatus, FixRecord,
    GEMMA4_PRESETS, GemmaPresetInfo, HotkeyRecordingState, HotkeySlot, LiveSessionSnapshot,
    LlamaRunState, LlamaStatusSnapshot, LocalServerViewState, McpVerb, ModelQuantOption, ModelsTab,
    OpenNote, RecallSnapshot, ReleaseChannel, SettingChange, ShellCommand, ShellSnapshot,
    StatusPopover, TranscribeTab, TtsReadiness, TtsSnapshot, UpdateState, UpdateStatusSnapshot,
    VisualsTab, VoiceOption, WorkspaceId, format_bytes, format_duration, format_mb, language_name,
    learned_words, parse_hotkey_caps, parse_list,
};

use self::controls::{Dials, Fields};
use self::log_console::ConsoleState;
use crate::live_canvas::LiveCanvasView;
use crate::live_fft_view::{FftReader, LiveFftActions, LiveFftView};
use crate::overlay_scope::ScopeReader;
use crate::recording_overlay::{OverlayActions, OverlayCard, OverlayOptions, RecordingOverlayView};
use crate::theme::{ThemeTokens, Typefaces, apply_theme_with_appearance};
use crate::widgets::ViewAction;

gpui_kit::actions!(
    ultimate_shell,
    [
        OpenDictate,
        OpenTranscribe,
        OpenModels,
        OpenAudio,
        OpenVisuals,
        OpenAppearance,
        OpenStatistics,
        OpenSystem,
        TogglePalette,
        ToggleConsole,
        Dismiss
    ]
);

/// The key context of the shell's own shortcuts.
pub const KEY_CONTEXT: &str = "UltimateShell";
/// Width of the expanded sidebar, logical pixels at 1× scale.
pub const RAIL_WIDTH: f32 = 220.0;
/// Width of the sidebar collapsed to icons, logical pixels at 1× scale.
pub const RAIL_COLLAPSED_WIDTH: f32 = 56.0;
/// Height of the status bar, logical pixels at 1× scale.
pub const STATUS_BAR_HEIGHT: f32 = 24.0;
/// The top bar and the sidebar header share it, so their hairlines meet.
const TOP_BAR_HEIGHT: f32 = 48.0;
const PAGE_MAX_WIDTH: f32 = 920.0;

struct ShellKeysBound;

impl Global for ShellKeysBound {}

/// Sort order for the speech-to-text model catalog.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ModelSort {
    #[default]
    Recommended,
    Name,
    Size,
    Speed,
    Accuracy,
}

/// Binds the shell's shortcuts once per app. Call it after `gpui_kit::init`.
pub fn bind_shell_keys(cx: &mut App) {
    if cx.has_global::<ShellKeysBound>() {
        return;
    }
    cx.set_global(ShellKeysBound);
    let shell = Some(KEY_CONTEXT);
    cx.bind_keys([
        KeyBinding::new("ctrl-1", OpenDictate, shell),
        KeyBinding::new("ctrl-2", OpenTranscribe, shell),
        KeyBinding::new("ctrl-3", OpenModels, shell),
        KeyBinding::new("ctrl-4", OpenAudio, shell),
        KeyBinding::new("ctrl-5", OpenVisuals, shell),
        KeyBinding::new("ctrl-6", OpenAppearance, shell),
        KeyBinding::new("ctrl-7", OpenStatistics, shell),
        KeyBinding::new("ctrl-8", OpenSystem, shell),
        KeyBinding::new("ctrl-k", TogglePalette, shell),
        KeyBinding::new("f12", ToggleConsole, shell),
        KeyBinding::new("escape", Dismiss, shell),
    ]);
    // A text field binds Ctrl+K itself. At the field's depth the later binding wins.
    cx.bind_keys([KeyBinding::new(
        "ctrl-k",
        TogglePalette,
        Some("UltimateShell > Input"),
    )]);
}

/// The frames the embedded scopes and analyser draw.
#[derive(Clone)]
pub struct ShellReaders {
    pub scope: ScopeReader,
    pub fft: FftReader,
}

/// The settings window's content.
pub struct UltimateShellView {
    snapshot: ShellSnapshot,
    sink: CommandSink,
    tokens: ThemeTokens,
    faces: Typefaces,
    focus: FocusHandle,

    workspace: WorkspaceId,
    transcribe_tab: TranscribeTab,
    models_tab: ModelsTab,
    visuals_tab: VisualsTab,
    popover: Option<StatusPopover>,
    is_palette_open: bool,
    palette_selected: usize,
    palette_scroll: ScrollHandle,
    page_scrolls: [ScrollHandle; 8],
    console: ConsoleState,

    fields: Fields,
    dials: Dials,
    overlay: Entity<RecordingOverlayView>,
    live_fft: Entity<LiveFftView>,
    canvas: Entity<LiveCanvasView>,
    is_overlay_live: bool,
    /// Whether the user asked the Live FFT page to open the microphone.
    is_fft_listening: bool,
    is_canvas_live: bool,
    is_rail_collapsed: bool,
    is_full_canvas: bool,
    pub(super) is_preview_running: bool,
    was_live_active: bool,

    expanded_history: BTreeSet<i32>,
    last_deleted_history: Option<HistoryEntry>,
    recall_tag: Option<String>,
    recall_error: Option<String>,
    is_note_preview: bool,
    shown_note: Option<String>,
    confirm_delete_model: Option<String>,
    model_sort: ModelSort,
    show_llama_log: bool,
    show_litert_log: bool,

    _subscriptions: Vec<Subscription>,
}

impl UltimateShellView {
    pub fn new(
        snapshot: ShellSnapshot,
        readers: ShellReaders,
        sink: CommandSink,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        bind_shell_keys(cx);
        let tokens = apply_theme_with_appearance(&snapshot.settings, snapshot.system_is_dark, cx);
        let faces = Typefaces::from_settings(&snapshot.settings.typography);

        let view = cx.entity().downgrade();
        // Preview card inside the Settings window must not trigger or cancel real dictation.
        let overlay_actions = OverlayActions::default();
        let overlay_options = OverlayOptions::from_settings(&snapshot.settings, tokens);
        let initial_card = match snapshot.settings.app.overlay_mode {
            fs_settings::OverlayMode::Pill => OverlayCard::Minimal,
            _ => OverlayCard::Live,
        };
        let scope = readers.scope.clone();
        let overlay =
            cx.new(|_| RecordingOverlayView::new(scope, overlay_options, overlay_actions));
        overlay.update(cx, |overlay, cx| {
            overlay.set_card(initial_card, window, cx);
            overlay.set_transcript("The quick brown fox jumps over ", "the lazy dog", &[], cx);
        });

        let changed = view.clone();
        let moved = view.clone();
        let fft_actions = LiveFftActions {
            on_settings: Some(Rc::new(
                move |settings: &LiveFftSettings, _: &mut Window, cx: &mut App| {
                    let settings = Box::new(settings.clone());
                    let _ = changed.update(cx, |this, cx| {
                        this.commit(SettingChange::LiveFft(settings), cx);
                    });
                },
            )),
            on_vad_threshold: Some(Rc::new(
                move |threshold: f32, _: &mut Window, cx: &mut App| {
                    let _ = moved.update(cx, |this, cx| this.drag_vad_threshold(threshold, cx));
                },
            )),
        };
        let fft_reader = readers.fft.clone();
        let fft_settings = snapshot.settings.live_fft.clone();
        let threshold = snapshot.settings.input.vad_threshold;
        let fft_faces = faces.clone();
        let live_fft = cx.new(|cx| {
            LiveFftView::new(
                fft_reader,
                fft_settings,
                threshold,
                tokens,
                fft_faces,
                fft_actions,
                cx,
            )
        });

        let canvas_reader = readers.scope;
        let scope_settings = snapshot.settings.overlay_scope.clone();
        let canvas_faces = faces.clone();
        let canvas = cx
            .new(|cx| LiveCanvasView::new(canvas_reader, scope_settings, tokens, canvas_faces, cx));
        let was_live_active = snapshot.live.is_active;
        let toggled = view.clone();
        let start_stop: ViewAction = Rc::new(move |_: &mut Window, cx: &mut App| {
            let _ = toggled.update(cx, |this, _| {
                this.emit(if this.snapshot.live.is_active {
                    ShellCommand::StopLiveMode
                } else {
                    ShellCommand::StartLiveMode
                });
            });
        });
        canvas.update(cx, |canvas, cx| {
            canvas.set_on_start_stop(Some(start_stop));
            canvas.set_session_active(was_live_active, cx);
        });
        if was_live_active {
            let mut committed = snapshot.live.segments.join(" ");
            if !committed.is_empty() {
                committed.push(' ');
            }
            let tentative = snapshot.live.tentative.clone();
            canvas.update(cx, |view, cx| {
                view.begin_session(cx);
                view.set_stream(&committed, &tentative, cx);
            });
        }

        let fields = Fields::new(&snapshot, window, cx);
        let mut subscriptions = fields.subscribe(window, cx);
        subscriptions.push(cx.on_release(|this: &mut Self, _| {
            if this.is_preview_running {
                this.is_preview_running = false;
                this.emit(ShellCommand::StopOverlayPreview);
            }
            if this.is_fft_listening {
                this.is_fft_listening = false;
                this.emit(ShellCommand::StopLiveFft);
            }
        }));
        let dials = Dials::new(&snapshot, tokens, cx);
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let shown_note = snapshot.recall.open.as_ref().map(|note| note.id.clone());

        Self {
            snapshot,
            sink,
            tokens,
            faces,
            focus,
            workspace: WorkspaceId::default(),
            transcribe_tab: TranscribeTab::default(),
            models_tab: ModelsTab::default(),
            visuals_tab: VisualsTab::default(),
            popover: None,
            is_palette_open: false,
            palette_selected: 0,
            palette_scroll: ScrollHandle::default(),
            page_scrolls: std::array::from_fn(|_| ScrollHandle::default()),
            console: ConsoleState::default(),
            fields,
            dials,
            overlay,
            live_fft,
            canvas,
            is_overlay_live: false,
            is_fft_listening: false,
            is_canvas_live: false,
            is_rail_collapsed: false,
            is_full_canvas: false,
            is_preview_running: false,
            was_live_active,
            expanded_history: BTreeSet::new(),
            last_deleted_history: None,
            recall_tag: None,
            recall_error: None,
            is_note_preview: false,
            shown_note,
            confirm_delete_model: None,
            model_sort: ModelSort::default(),
            show_llama_log: false,
            show_litert_log: false,
            _subscriptions: subscriptions,
        }
    }

    /* ───────────────────────── Host interface ───────────────────────── */

    #[must_use]
    pub fn snapshot(&self) -> &ShellSnapshot {
        &self.snapshot
    }

    /// Replaces what the shell shows. A text field the user is typing in keeps its text.
    pub fn set_snapshot(
        &mut self,
        snapshot: ShellSnapshot,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let is_restyle = snapshot.system_is_dark != self.snapshot.system_is_dark
            || snapshot.settings.interface != self.snapshot.settings.interface
            || snapshot.settings.typography != self.snapshot.settings.typography;
        self.snapshot = snapshot;
        if is_restyle {
            self.restyle(cx);
        }
        self.dials.sync(&self.snapshot, cx);
        self.fields.sync(&self.snapshot, window, cx);

        let fft_settings = self.snapshot.settings.live_fft.clone();
        let threshold = self.snapshot.settings.input.vad_threshold;
        self.live_fft.update(cx, |view, cx| {
            view.set_settings(fft_settings, cx);
            view.set_vad_threshold(threshold, cx);
        });
        self.refresh_overlay(cx);
        let is_session = self.snapshot.live.is_active;
        self.canvas
            .update(cx, |view, cx| view.set_session_active(is_session, cx));

        let note = self.snapshot.recall.open.clone();
        let note_id = note.as_ref().map(|note| note.id.clone());
        if note_id != self.shown_note {
            self.shown_note = note_id;
            let body = note.map(|note| note.body).unwrap_or_default();
            self.fields
                .note_body
                .update(cx, |state, cx| state.set_value(body, window, cx));
        }

        let live_now = self.snapshot.live.is_active;
        if live_now {
            let started = !self.was_live_active;
            let mut committed = self.snapshot.live.segments.join(" ");
            if !committed.is_empty() {
                committed.push(' ');
            }
            let tentative = self.snapshot.live.tentative.clone();
            self.canvas.update(cx, |view, cx| {
                if started {
                    view.begin_session(cx);
                }
                view.set_stream(&committed, &tentative, cx);
            });
        }
        self.was_live_active = live_now;
        cx.notify();
    }

    /// Edits a copy of the snapshot and shows it.
    pub fn update_snapshot(
        &mut self,
        edit: impl FnOnce(&mut ShellSnapshot),
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut snapshot = self.snapshot.clone();
        edit(&mut snapshot);
        self.set_snapshot(snapshot, window, cx);
    }

    /* ───────────────────── Lightweight 30 Hz setters ───────────────────── */

    /// Updates live microphone input level, speech state, and peak-hold without cloning history
    /// or rescanning model catalogs.
    pub fn set_levels(
        &mut self,
        input_level: f32,
        is_speaking: bool,
        peak_level: f32,
        cx: &mut Context<Self>,
    ) {
        let clamped_in = if input_level.is_finite() {
            input_level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let clamped_peak = if peak_level.is_finite() {
            peak_level.clamp(clamped_in, 1.0)
        } else {
            clamped_in
        };
        if (self.snapshot.input_level - clamped_in).abs() < 1e-4
            && self.snapshot.is_speaking == is_speaking
            && (self.snapshot.peak_level - clamped_peak).abs() < 1e-4
        {
            return;
        }
        self.snapshot.input_level = clamped_in;
        self.snapshot.is_speaking = is_speaking;
        self.snapshot.peak_level = clamped_peak;
        cx.notify();
    }

    /// Updates active download progress for one model without replacing the full snapshot.
    pub fn set_download_progress(
        &mut self,
        model_id: String,
        fraction: f32,
        bytes_done: u64,
        bytes_total: Option<u64>,
        cx: &mut Context<Self>,
    ) {
        let clamped = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.snapshot.downloads.insert(model_id.clone(), clamped);
        self.snapshot.download_details.insert(
            model_id,
            DownloadProgress {
                fraction: clamped,
                bytes_done,
                bytes_total,
            },
        );
        cx.notify();
    }

    /// Streams committed and tentative live transcript text into Live Mode and Live Canvas.
    pub fn set_live_stream(&mut self, committed: String, partial: String, cx: &mut Context<Self>) {
        let canvas_committed = if committed.is_empty() || committed.ends_with(' ') {
            committed.clone()
        } else {
            format!("{committed} ")
        };
        self.snapshot.live.segments = if committed.is_empty() {
            Vec::new()
        } else {
            committed
                .lines()
                .map(str::to_owned)
                .filter(|line| !line.trim().is_empty())
                .collect()
        };
        self.snapshot.live.tentative = partial.clone();
        self.canvas.update(cx, |view, cx| {
            view.set_stream(&canvas_committed, &partial, cx);
        });
        cx.notify();
    }

    /// Updates the single inline History audio player state at 30 Hz.
    pub fn set_audio_playback(&mut self, playback: AudioPlaybackState, cx: &mut Context<Self>) {
        if self.snapshot.playback == playback {
            return;
        }
        self.snapshot.playback = playback;
        cx.notify();
    }

    /// Updates the live press-to-bind hotkey recorder state (and clears/stores inline errors).
    pub fn set_hotkey_recording(
        &mut self,
        recording: Option<HotkeyRecordingState>,
        cx: &mut Context<Self>,
    ) {
        if let Some(rec) = &recording {
            if let Some(err) = &rec.error {
                self.snapshot.hotkey_errors.insert(rec.slot, err.clone());
            } else {
                self.snapshot.hotkey_errors.remove(&rec.slot);
            }
        }
        self.snapshot.hotkey_recording = recording;
        cx.notify();
    }

    /// Updates the supervised LiteRT-LM (Gemma 4) server state and log tail.
    pub fn set_litert_status(&mut self, state: LocalServerViewState, cx: &mut Context<Self>) {
        if self.snapshot.litert == state {
            return;
        }
        self.snapshot.litert = state;
        cx.notify();
    }

    /// Updates the discovered model lists for the monthly-subscription `agy` and `claude` CLIs.
    pub fn set_cli_models(
        &mut self,
        agy_models: Vec<CliModelOption>,
        claude_models: Vec<CliModelOption>,
        cx: &mut Context<Self>,
    ) {
        self.snapshot.agy_models = agy_models;
        self.snapshot.claude_models = claude_models;
        cx.notify();
    }

    /* ───────────────────────── Navigation ───────────────────────── */

    #[must_use]
    pub fn workspace(&self) -> WorkspaceId {
        self.workspace
    }

    #[must_use]
    pub fn transcribe_tab(&self) -> TranscribeTab {
        self.transcribe_tab
    }

    #[must_use]
    pub fn models_tab(&self) -> ModelsTab {
        self.models_tab
    }

    #[must_use]
    pub fn visuals_tab(&self) -> VisualsTab {
        self.visuals_tab
    }

    #[must_use]
    pub fn popover(&self) -> Option<StatusPopover> {
        self.popover
    }

    #[must_use]
    pub fn is_palette_open(&self) -> bool {
        self.is_palette_open
    }

    #[must_use]
    pub fn is_console_open(&self) -> bool {
        self.console.is_open
    }

    #[must_use]
    pub fn is_rail_collapsed(&self) -> bool {
        self.is_rail_collapsed
    }

    /// Whether the Live Canvas fills the window.
    #[must_use]
    pub fn is_full_canvas(&self) -> bool {
        self.is_full_canvas
    }

    /// Whether the Live FFT page has the microphone open.
    #[must_use]
    pub fn is_fft_listening(&self) -> bool {
        self.is_fft_listening
    }

    /// Fills the window with the épuré Live Canvas, or brings the chrome back. Entering selects
    /// the Visuals workspace's canvas, which is also where leaving lands.
    pub fn set_full_canvas(&mut self, full: bool, window: &mut Window, cx: &mut Context<Self>) {
        if full {
            self.popover = None;
            self.is_palette_open = false;
            self.is_full_canvas = true;
            self.workspace = WorkspaceId::VisualsOverlay;
            self.visuals_tab = VisualsTab::Canvas;
            self.canvas.update(cx, |view, cx| view.set_epure(true, cx));
        } else {
            self.leave_full_canvas(cx);
        }
        self.after_navigation(window, cx);
    }

    fn leave_full_canvas(&mut self, cx: &mut Context<Self>) {
        self.is_full_canvas = false;
        self.canvas.update(cx, |view, cx| view.set_epure(false, cx));
    }

    /// Opens or closes the microphone for the Live FFT page.
    pub(super) fn set_fft_listening(
        &mut self,
        listening: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_fft_listening == listening {
            return;
        }
        self.is_fft_listening = listening;
        self.live_fft
            .update(cx, |view, cx| view.set_active(listening, window, cx));
        self.emit(if listening {
            ShellCommand::StartLiveFft
        } else {
            ShellCommand::StopLiveFft
        });
        cx.notify();
    }

    pub fn show_workspace(
        &mut self,
        workspace: WorkspaceId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.workspace = workspace;
        self.popover = None;
        self.is_palette_open = false;
        self.after_navigation(window, cx);
    }

    pub fn show_transcribe(
        &mut self,
        tab: TranscribeTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.transcribe_tab = tab;
        self.show_workspace(WorkspaceId::Transcribe, window, cx);
    }

    pub fn show_models(&mut self, tab: ModelsTab, window: &mut Window, cx: &mut Context<Self>) {
        self.models_tab = tab;
        self.show_workspace(WorkspaceId::ModelsAi, window, cx);
    }

    pub fn show_visuals(&mut self, tab: VisualsTab, window: &mut Window, cx: &mut Context<Self>) {
        self.visuals_tab = tab;
        self.show_workspace(WorkspaceId::VisualsOverlay, window, cx);
    }

    /// Opens `popover`, or closes it when it is the open one.
    pub fn toggle_popover(&mut self, popover: StatusPopover, cx: &mut Context<Self>) {
        self.popover = (self.popover != Some(popover)).then_some(popover);
        cx.notify();
    }

    pub fn toggle_console(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.console.is_open = !self.console.is_open;
        if !self.console.is_open && !self.is_palette_open {
            window.focus(&self.focus, cx);
        }
        cx.notify();
    }

    /// Closes the topmost transient surface. Returns whether there was one.
    pub fn dismiss_top(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.snapshot.hotkey_recording.is_some() {
            self.snapshot.hotkey_recording = None;
            self.emit(ShellCommand::CancelHotkeyRecord);
        } else if self.is_palette_open {
            self.close_palette(window, cx);
        } else if self.popover.is_some() {
            self.popover = None;
        } else if self.confirm_delete_model.is_some() {
            self.confirm_delete_model = None;
        } else if self.console.is_open {
            self.toggle_console(window, cx);
        } else if self.is_full_canvas {
            self.set_full_canvas(false, window, cx);
        } else {
            return false;
        }
        cx.notify();
        true
    }

    /* ───────────────────────── Shared by the pages ───────────────────────── */

    pub(super) fn emit(&self, command: ShellCommand) {
        (self.sink)(command);
    }

    /// Shows a non-blocking toast notification via `gpui_kit::component::WindowExt`.
    pub(super) fn push_toast(
        &self,
        notification: Notification,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.push_notification(notification, cx);
    }

    /// Applies a setting to the shell's copy and asks the host to keep it.
    pub(super) fn commit(&mut self, change: SettingChange, cx: &mut Context<Self>) {
        change.apply(&mut self.snapshot.settings);
        self.emit(ShellCommand::Setting(change));
        cx.notify();
    }

    /// [`Self::commit`] for a setting that changes how the window is painted.
    pub(super) fn commit_style(
        &mut self,
        change: SettingChange,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit(change, cx);
        cx.defer_in(window, |this, _, cx| {
            this.restyle(cx);
            cx.notify();
        });
    }

    fn restyle(&mut self, cx: &mut Context<Self>) {
        self.tokens =
            apply_theme_with_appearance(&self.snapshot.settings, self.snapshot.system_is_dark, cx);
        self.faces = Typefaces::from_settings(&self.snapshot.settings.typography);
        let tokens = self.tokens;
        let fft_faces = self.faces.clone();
        let canvas_faces = self.faces.clone();
        self.dials.set_tokens(tokens, cx);
        self.live_fft
            .update(cx, |view, cx| view.set_theme(tokens, fft_faces, cx));
        self.canvas
            .update(cx, |view, cx| view.set_theme(tokens, canvas_faces, cx));
        self.refresh_overlay(cx);
    }

    fn refresh_overlay(&mut self, cx: &mut Context<Self>) {
        let options = OverlayOptions::from_settings(&self.snapshot.settings, self.tokens);
        self.overlay
            .update(cx, |view, cx| view.set_options(options, cx));
    }

    fn drag_vad_threshold(&mut self, threshold: f32, cx: &mut Context<Self>) {
        self.commit(SettingChange::VadThreshold(threshold), cx);
        let value = Dial::VadThreshold.value_in(&self.snapshot);
        self.dials
            .ladder(Dial::VadThreshold)
            .update(cx, |ladder, cx| ladder.set_value(value, cx));
    }

    /// A ladder was turned. Runs inside that ladder's update, so no ladder is touched here.
    fn turn_dial(&mut self, dial: Dial, value: f64, window: &mut Window, cx: &mut Context<Self>) {
        let whole = value.round().max(0.0) as u32;
        match dial {
            Dial::VadThreshold => {
                self.commit(SettingChange::VadThreshold(value as f32), cx);
                let threshold = self.snapshot.settings.input.vad_threshold;
                self.live_fft
                    .update(cx, |view, cx| view.set_vad_threshold(threshold, cx));
            }
            Dial::VadPrefill | Dial::VadHang => {
                if dial == Dial::VadPrefill {
                    self.snapshot.vad_prefill_ms = whole;
                    self.commit(SettingChange::VadPrefillMs(whole), cx);
                } else {
                    self.snapshot.vad_hang_ms = whole;
                    self.commit(SettingChange::VadHangMs(whole), cx);
                }
                self.emit(ShellCommand::SetVadTiming {
                    prefill_ms: self.snapshot.vad_prefill_ms,
                    hang_ms: self.snapshot.vad_hang_ms,
                });
                cx.notify();
            }
            Dial::DenoiseStrength => {
                self.commit(SettingChange::DenoiseStrength(value as f32), cx);
            }
            Dial::ChimeVolume => {
                self.commit(SettingChange::AudioFeedbackVolume(value as f32), cx);
            }
            Dial::UiScale => self.commit_style(SettingChange::UiScale(value as f32), window, cx),
            Dial::RetentionDays => self.commit(
                SettingChange::HistoryRetention {
                    retention: HistoryRetention::Days(whole),
                    days: whole,
                },
                cx,
            ),
            Dial::LiveChunkMinutes => {
                let mut live = self.snapshot.settings.live_mode.clone();
                live.chunk_minutes = whole;
                self.commit(SettingChange::LiveMode(live), cx);
            }
            Dial::SegmentMinutes => {
                let mut files = self.snapshot.settings.file_transcription.clone();
                files.max_segment_minutes = whole;
                self.commit(SettingChange::FileTranscription(files), cx);
            }
            Dial::StreamingPause | Dial::ContextChunks => {
                let mut multi = self.snapshot.settings.multi_stt.clone();
                if dial == Dial::StreamingPause {
                    multi.streaming_pause_ms = whole;
                } else {
                    multi.streaming_context_chunks = whole;
                }
                self.commit(SettingChange::MultiStt(multi), cx);
            }
            Dial::LlamaTemperature => {
                let mut llama = self.snapshot.settings.llama.clone();
                llama.temperature = value as f32;
                self.commit(SettingChange::Llama(llama), cx);
            }
            Dial::AgyTimeout => {
                let mut cli = self.snapshot.settings.cli_agent.clone();
                cli.agy_timeout_secs = u64::from(whole);
                self.commit(SettingChange::CliAgent(cli), cx);
            }
            Dial::TtsSpeed => {
                let mut tts = self.snapshot.settings.tts.clone();
                tts.speed = value as f32;
                self.commit(SettingChange::Tts(tts), cx);
            }
            Dial::WaveSamples => {
                let mut scope = self.snapshot.settings.overlay_scope.clone();
                scope.wave_samples = whole;
                self.commit(SettingChange::OverlayScope(scope), cx);
                self.refresh_overlay(cx);
            }
        }
    }

    fn redraw(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        cx.notify();
    }

    fn search_typed(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let query = self
            .fields
            .history_search
            .read(cx)
            .value()
            .trim()
            .to_owned();
        self.emit(ShellCommand::SearchHistory(query));
        cx.notify();
    }

    /// Wakes the embedded views that are on screen, stops the others and returns the keyboard
    /// to the shell.
    fn after_navigation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let is_visuals = self.workspace == WorkspaceId::VisualsOverlay;
        let overlay = is_visuals && self.visuals_tab == VisualsTab::Overlay;
        let fft = is_visuals && self.visuals_tab == VisualsTab::LiveFft;
        let canvas = is_visuals && self.visuals_tab == VisualsTab::Canvas;
        if !overlay && self.is_preview_running {
            self.is_preview_running = false;
            self.emit(ShellCommand::StopOverlayPreview);
        }
        let on_recall = self.workspace == WorkspaceId::Transcribe
            && self.transcribe_tab == TranscribeTab::Recall;
        if !on_recall {
            if !self.fields.passphrase.read(cx).value().is_empty() {
                self.fields
                    .passphrase
                    .update(cx, |state, cx| state.set_value("", window, cx));
            }
            if !self.fields.passphrase_confirm.read(cx).value().is_empty() {
                self.fields
                    .passphrase_confirm
                    .update(cx, |state, cx| state.set_value("", window, cx));
            }
        }
        if overlay != self.is_overlay_live {
            self.is_overlay_live = overlay;
            self.overlay
                .update(cx, |view, cx| view.set_active(overlay, window, cx));
        }
        // Privacy: arriving on the Live FFT page opens nothing; leaving it closes the microphone.
        if !fft {
            self.set_fft_listening(false, window, cx);
        }
        if !canvas && self.is_full_canvas {
            self.leave_full_canvas(cx);
        }
        if canvas != self.is_canvas_live {
            self.is_canvas_live = canvas;
            self.canvas
                .update(cx, |view, cx| view.set_active(canvas, window, cx));
        }
        window.focus(&self.focus, cx);
        cx.notify();
    }

    /* ───────────────────────── Chrome ───────────────────────── */

    fn render_top_bar(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let phase = self.snapshot.phase;
        let (dictate_label, dictate_icon, dictate_variant, dictate_tone) = match phase {
            DictationPhase::Idle => (
                "Dictate",
                IconName::Mic,
                parts::ButtonVariant::Primary,
                tokens.accent,
            ),
            DictationPhase::Recording => (
                "Stop",
                IconName::Square,
                parts::ButtonVariant::Danger,
                tokens.danger,
            ),
            DictationPhase::Transcribing => (
                "Transcribing",
                IconName::LoaderCircle,
                parts::ButtonVariant::Default,
                tokens.warning,
            ),
        };
        let headline = self
            .snapshot
            .notices
            .first()
            .map(|notice| SharedString::from(notice.message.clone()));
        let title = div()
            .flex()
            .flex_row()
            .flex_shrink_1()
            .min_w(px(0.0))
            .overflow_hidden()
            .items_center()
            .gap(parts::sz(8.0))
            .child(
                Icon::new(self.workspace.icon())
                    .small()
                    .text_color(tokens.accent),
            )
            .child(
                div()
                    .truncate()
                    .text_size(parts::sz(parts::type_px::CARD_TITLE + 2.0))
                    .font_weight(FontWeight::BOLD)
                    .text_color(tokens.text)
                    .child(self.workspace.title()),
            );
        // The search keeps its natural width: it is never the part that gives way.
        let search = parts::button_with(
            "top-search",
            "Search commands…",
            Some(IconName::Search),
            parts::ButtonVariant::Default,
            tokens.accent,
            &tokens,
        )
        .whitespace_nowrap()
        .child(parts::keycap("Ctrl+K"))
        .on_click(cx.listener(|this, _, window, cx| this.open_palette(window, cx)));
        div()
            .flex_none()
            .h(parts::sz(TOP_BAR_HEIGHT))
            .flex()
            .flex_row()
            .items_center()
            .gap(parts::sz(10.0))
            .px(parts::sz(14.0))
            .bg(tokens.raised)
            .border_b_1()
            .border_color(tokens.hairline)
            .child(title)
            .child(div().flex_1().min_w(px(0.0)))
            .child(search)
            .when_some(headline, |bar, headline| {
                bar.child(
                    parts::button_with(
                        "top-notice",
                        headline,
                        Some(IconName::TriangleAlert),
                        parts::ButtonVariant::Default,
                        tokens.warning,
                        &tokens,
                    )
                    .flex_shrink_1()
                    .min_w(px(0.0))
                    .max_w(parts::sz(260.0))
                    .truncate()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_popover(StatusPopover::Notices, cx);
                    })),
                )
            })
            .child(
                parts::button_with(
                    "top-dictate",
                    dictate_label,
                    Some(dictate_icon),
                    dictate_variant,
                    dictate_tone,
                    &tokens,
                )
                .min_w(parts::sz(104.0))
                .on_click(cx.listener(|this, _, _, _| this.emit(ShellCommand::ToggleDictation))),
            )
    }

    /// The window while the Live Canvas fills it: true black, the canvas and one way out.
    fn render_full_canvas(&self, cx: &Context<Self>) -> Div {
        // The ground is black whatever the theme, so the exit control is dark too.
        let tokens = if self.tokens.is_dark {
            self.tokens
        } else {
            ThemeTokens::amoled()
        };
        let exit = parts::button_with(
            "canvas-exit-full",
            "Exit Live Canvas",
            Some(IconName::Minimize),
            parts::ButtonVariant::Default,
            tokens.accent,
            &tokens,
        )
        .child(parts::keycap("Esc"))
        .on_click(cx.listener(|this, _, window, cx| this.set_full_canvas(false, window, cx)));
        div()
            .debug_selector(|| "full-canvas".to_owned())
            .relative()
            .flex()
            .flex_col()
            .flex_1()
            .min_h(px(0.0))
            .bg(rgb(0x00_00_00))
            .child(div().flex_1().min_h(px(0.0)).child(self.canvas.clone()))
            .child(
                div()
                    .absolute()
                    .top(parts::sz(12.0))
                    .right(parts::sz(12.0))
                    .child(exit),
            )
    }

    fn render_page(&self, cx: &Context<Self>) -> Div {
        let workspace = self.workspace;
        let selector = workspace.page_selector();
        let is_filling =
            workspace == WorkspaceId::VisualsOverlay && self.visuals_tab != VisualsTab::Overlay;
        let content: AnyElement = match workspace {
            WorkspaceId::Dictate => self.render_dictate(cx).into_any_element(),
            WorkspaceId::Transcribe => self.render_transcribe(cx).into_any_element(),
            WorkspaceId::ModelsAi => self.render_models(cx).into_any_element(),
            WorkspaceId::AudioPipeline => self.render_audio(cx).into_any_element(),
            WorkspaceId::VisualsOverlay => self.render_visuals(cx).into_any_element(),
            WorkspaceId::Appearance => self.render_appearance(cx).into_any_element(),
            WorkspaceId::Statistics => self.render_statistics(cx).into_any_element(),
            WorkspaceId::System => self.render_system(cx).into_any_element(),
        };
        if is_filling {
            return div()
                .flex_1()
                .min_h(px(0.0))
                .flex()
                .flex_col()
                .p(parts::sz(12.0))
                .child(
                    div()
                        .id("shell-page")
                        .debug_selector(move || selector.to_owned())
                        .flex_1()
                        .min_h(px(0.0))
                        .flex()
                        .flex_col()
                        .child(content),
                );
        }
        let scroll = &self.page_scrolls[workspace.index()];
        div()
            .relative()
            .flex_1()
            .min_h(px(0.0))
            .child(
                div()
                    .id("shell-page")
                    .debug_selector(move || selector.to_owned())
                    .size_full()
                    .overflow_y_scroll()
                    .track_scroll(scroll)
                    .flex()
                    .flex_col()
                    .items_center()
                    .p(parts::sz(16.0))
                    .child(
                        div()
                            .w_full()
                            .max_w(parts::sz(PAGE_MAX_WIDTH))
                            .flex()
                            .flex_col()
                            .flex_none()
                            .gap(parts::sz(12.0))
                            .pb(parts::sz(24.0))
                            .child(parts::page_header(
                                workspace.icon(),
                                workspace.title(),
                                workspace.subtitle(),
                                &self.tokens,
                            ))
                            .child(content),
                    ),
            )
            .vertical_scrollbar(scroll)
    }
}

impl Render for UltimateShellView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tokens = self.tokens;
        let console = self.console.is_open.then(|| self.render_console(cx));
        let popover = self.popover.map(|popover| self.render_popover(popover, cx));
        let palette = self.is_palette_open.then(|| self.render_palette(cx));
        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(tokens.ground)
            .text_color(tokens.text)
            .text_size(parts::sz(parts::type_px::BODY))
            .font_family(self.faces.ui.clone())
            .track_focus(&self.focus)
            .key_context(KEY_CONTEXT)
            .on_action(cx.listener(|this, _: &OpenDictate, window, cx| {
                this.show_workspace(WorkspaceId::Dictate, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenTranscribe, window, cx| {
                this.show_workspace(WorkspaceId::Transcribe, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenModels, window, cx| {
                this.show_workspace(WorkspaceId::ModelsAi, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenAudio, window, cx| {
                this.show_workspace(WorkspaceId::AudioPipeline, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenVisuals, window, cx| {
                this.show_workspace(WorkspaceId::VisualsOverlay, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenAppearance, window, cx| {
                this.show_workspace(WorkspaceId::Appearance, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenStatistics, window, cx| {
                this.show_workspace(WorkspaceId::Statistics, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenSystem, window, cx| {
                this.show_workspace(WorkspaceId::System, window, cx);
            }))
            .on_action(cx.listener(|this, _: &TogglePalette, window, cx| {
                if this.is_palette_open {
                    this.close_palette(window, cx);
                } else {
                    this.open_palette(window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &ToggleConsole, window, cx| {
                this.toggle_console(window, cx);
            }))
            .on_action(cx.listener(|this, _: &Dismiss, window, cx| {
                if !this.dismiss_top(window, cx) {
                    cx.propagate();
                }
            }))
            .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                if this.dismiss_top(window, cx) {
                    cx.stop_propagation();
                }
            }))
            .map(|root| {
                if self.is_full_canvas {
                    root.child(self.render_full_canvas(cx)).children(console)
                } else {
                    root.child(
                        div()
                            .flex_1()
                            .min_h(px(0.0))
                            .flex()
                            .flex_row()
                            .child(self.render_rail(cx))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.0))
                                    .flex()
                                    .flex_col()
                                    .child(self.render_top_bar(cx))
                                    .child(self.render_page(cx))
                                    .children(console),
                            ),
                    )
                    .child(self.render_status_bar(cx))
                }
            })
            .children(popover)
            .children(palette)
    }
}
