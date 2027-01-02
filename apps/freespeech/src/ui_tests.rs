//! Headless window tests covering the 3-state lifecycle, `UltimateShellView`
//! inside `MainWindowRoot`, `WindowProbe`, and live scope worker repaints.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fs_audio::{FftFrame, ScopeFrame, TripleBuffer, TripleBufferWriter};
use fs_settings::Settings;
use fs_ui::shell::{
    AudioPlaybackState, CliModelOption, DownloadProgress, HotkeyRecordingState, HotkeySlot,
    LlamaRunState, LocalServerViewState, ShellCommand, ShellSnapshot, VisualsTab, WorkspaceId,
};
use fs_ui::{
    OverlayActions, OverlayCard, OverlayOptions, RecordingOverlayView, ThemeTokens, ViewAction,
    share_fft_reader, share_scope_reader,
};
use gpui_kit::base::Root;
use gpui_kit::{
    AnyWindowHandle, App, AppContext as _, Entity, Modifiers, TestAppContext, VisualTestContext,
    Window, px, size,
};

use crate::lifecycle::{Lifecycle, OverlaySlot, WindowingState};
use crate::main_window::{MainParts, MainWindowRoot};
use crate::probe::WindowProbe;
use crate::runtime_wiring::audio::{ScopeDemand, ScopeTap, ScopeWorker};

type Commands = Arc<Mutex<Vec<ShellCommand>>>;

/// The writers keep the buffers alive.
struct Writers {
    _scope: TripleBufferWriter<ScopeFrame>,
    _fft: TripleBufferWriter<FftFrame>,
}

fn parts() -> (MainParts, Commands, Writers) {
    let (scope_writer, scope) = TripleBuffer::<ScopeFrame>::with_default();
    let (fft_writer, fft) = TripleBuffer::<FftFrame>::with_default();
    let commands = Commands::default();
    let seen = Arc::clone(&commands);
    let parts = MainParts {
        snapshot: ShellSnapshot::default(),
        scope: share_scope_reader(scope),
        fft: share_fft_reader(fft),
        commands: Arc::new(move |cmd| {
            if let Ok(mut guard) = seen.lock() {
                guard.push(cmd);
            }
        }),
        on_closed: Rc::new(|| {}),
    };
    let writers = Writers {
        _scope: scope_writer,
        _fft: fft_writer,
    };
    (parts, commands, writers)
}

fn main_window(
    cx: &mut TestAppContext,
) -> (
    Entity<MainWindowRoot>,
    Commands,
    Writers,
    &mut VisualTestContext,
) {
    cx.update(gpui_kit::init);
    let (parts, commands, writers) = parts();
    let mut root_slot: Option<Entity<MainWindowRoot>> = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| MainWindowRoot::new(parts, window, cx));
        root_slot = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.simulate_resize(size(px(1280.0), px(800.0)));
    cx.run_until_parked();
    (root_slot.expect("root created"), commands, writers, cx)
}

fn click(cx: &mut VisualTestContext, selector: &'static str) -> bool {
    let bounds = cx.debug_bounds(selector);
    assert!(
        bounds.is_some() || !cfg!(debug_assertions),
        "{selector} is not on screen"
    );
    let Some(bounds) = bounds else {
        return false;
    };
    cx.simulate_click(bounds.center(), Modifiers::none());
    cx.run_until_parked();
    true
}

fn close(cx: &mut TestAppContext, window: AnyWindowHandle) {
    window
        .update(cx, |_, window, _| window.remove_window())
        .expect("the window is open");
    cx.run_until_parked();
}

#[gpui_kit::test]
fn the_three_states_match_the_windows_that_are_open(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    let mut lifecycle = Lifecycle::default();
    assert_eq!(lifecycle.state(), WindowingState::Headless);
    assert!(cx.windows().is_empty(), "headless means no window at all");

    assert!(lifecycle.request_overlay());
    let (_scope_writer, scope) = TripleBuffer::<ScopeFrame>::with_default();
    let overlay = {
        let scope = share_scope_reader(scope);
        let (_, cx) = cx.add_window_view(|_, _| {
            RecordingOverlayView::new(scope, OverlayOptions::default(), OverlayActions::default())
        });
        cx.update(|window, _| window.window_handle())
    };
    lifecycle.overlay_opened();
    assert_eq!(lifecycle.state(), WindowingState::Warm);
    assert_eq!(cx.windows().len(), 1);

    let (parts, _commands, _writers) = parts();
    let main = {
        let (_, cx) = cx.add_window_view(|window, cx| {
            let view = cx.new(|cx| MainWindowRoot::new(parts, window, cx));
            Root::new(view, window, cx)
        });
        cx.update(|window, _| window.window_handle())
    };
    lifecycle.set_main_open(true);
    assert_eq!(lifecycle.state(), WindowingState::Active);
    assert_eq!(cx.windows().len(), 2);
    assert_eq!(lifecycle.arm_idle(), None, "the overlay stays warm");

    close(cx, main);
    lifecycle.set_main_open(false);
    assert_eq!(lifecycle.state(), WindowingState::Warm);

    let idle = lifecycle.arm_idle().expect("nothing needs the overlay");
    assert!(lifecycle.idle_elapsed(idle));
    close(cx, overlay);
    lifecycle.overlay_closed();
    assert_eq!(lifecycle.overlay(), OverlaySlot::Absent);
    assert_eq!(lifecycle.state(), WindowingState::Headless);
    assert!(cx.windows().is_empty());
}

#[gpui_kit::test]
fn ultimate_shell_switches_workspaces_and_reports_visual_demand(cx: &mut TestAppContext) {
    let (view, commands, _writers, cx) = main_window(cx);
    assert_eq!(
        view.read_with(cx, |root, cx| root.active_workspace_id(cx)),
        "dictate"
    );
    assert_eq!(
        view.read_with(cx, |root, cx| root.visuals_demand(cx)),
        (false, false)
    );

    if click(cx, "rail-visuals") {
        assert_eq!(
            view.read_with(cx, |root, cx| root.active_workspace_id(cx)),
            "visuals_overlay"
        );
        assert_eq!(
            view.read_with(cx, |root, cx| root.visuals_demand(cx)),
            (true, false)
        );
        view.update(cx, |root, cx| {
            let shell = root.shell().clone();
            cx.defer(|_| {});
            let _ = shell;
        });
        cx.update(|window, cx| {
            let shell = view.read(cx).shell().clone();
            shell.update(cx, |shell, cx| {
                shell.show_visuals(VisualsTab::LiveFft, window, cx);
            });
        });
        cx.run_until_parked();
        // Privacy: opening the Live FFT tab never opens the microphone until the user clicks Start listening.
        assert_eq!(
            view.read_with(cx, |root, cx| root.visuals_demand(cx)),
            (false, false)
        );
        assert!(
            !commands
                .lock()
                .unwrap()
                .contains(&ShellCommand::StartLiveFft)
        );
    }
    cx.update(|window, cx| {
        let shell = view.read(cx).shell().clone();
        shell.update(cx, |shell, cx| {
            shell.show_workspace(WorkspaceId::System, window, cx);
        });
    });
    cx.run_until_parked();
    assert_eq!(
        view.read_with(cx, |root, cx| root.active_workspace_id(cx)),
        "system"
    );
}

#[gpui_kit::test]
fn snapshot_updates_flow_into_main_window_shell(cx: &mut TestAppContext) {
    let (view, _commands, _writers, cx) = main_window(cx);
    let snap = ShellSnapshot {
        last_take_text: "hello from desktop".to_owned(),
        ..ShellSnapshot::default()
    };
    cx.update(|window, cx| {
        view.update(cx, |root, cx| root.set_snapshot(snap, window, cx));
    });
    cx.run_until_parked();
    let seen = view.read_with(cx, |root, cx| {
        root.shell().read(cx).snapshot().last_take_text.clone()
    });
    assert_eq!(seen, "hello from desktop");
}

/// The small updates arrive without a snapshot and leave the rest alone.
#[gpui_kit::test]
fn small_updates_reach_the_shell_without_a_snapshot(cx: &mut TestAppContext) {
    let (view, _commands, _writers, cx) = main_window(cx);
    let playback = AudioPlaybackState {
        entry_id: Some(7),
        is_playing: true,
        position_ms: 500,
        duration_ms: 2000,
        ..AudioPlaybackState::default()
    };
    let recording = HotkeyRecordingState {
        slot: HotkeySlot::LiveMode,
        live_keys: "ctrl+alt".to_owned(),
        error: None,
    };
    let litert = LocalServerViewState {
        state: LlamaRunState::Ready,
        port: 9379,
        ..LocalServerViewState::default()
    };
    let agy = CliModelOption {
        id: "one".to_owned(),
        ..CliModelOption::default()
    };
    let download = DownloadProgress {
        fraction: 0.5,
        bytes_done: 10,
        bytes_total: Some(20),
    };
    view.update(cx, |root, cx| {
        root.set_levels(0.25, true, 0.5, cx);
        root.set_download_progress("model".to_owned(), &download, cx);
        root.set_live_stream("heard".to_owned(), "maybe".to_owned(), cx);
        root.set_audio_playback(playback.clone(), cx);
        root.set_hotkey_recording(Some(recording.clone()), cx);
        root.set_litert_status(litert.clone(), cx);
        root.set_cli_models(vec![agy.clone()], Vec::new(), cx);
    });
    cx.run_until_parked();
    let shown = view.read_with(cx, |root, cx| root.shell().read(cx).snapshot().clone());
    assert!(shown.is_speaking);
    assert_eq!((shown.input_level, shown.peak_level), (0.25, 0.5));
    assert_eq!(shown.download_details.get("model"), Some(&download));
    assert_eq!(shown.live.segments, ["heard"]);
    assert_eq!(shown.live.tentative, "maybe");
    assert_eq!(shown.playback, playback);
    assert_eq!(shown.hotkey_recording, Some(recording));
    assert_eq!(shown.litert, litert);
    assert_eq!(shown.agy_models, [agy]);
    assert_eq!(shown.settings, Settings::default());
}

#[gpui_kit::test]
fn the_shell_can_be_sent_to_a_page(cx: &mut TestAppContext) {
    let (view, _commands, _writers, cx) = main_window(cx);
    cx.update(|window, cx| {
        view.update(cx, |root, cx| {
            root.show_workspace(WorkspaceId::System, window, cx);
        });
    });
    cx.run_until_parked();
    assert_eq!(
        view.read_with(cx, |root, cx| root.active_workspace_id(cx)),
        "system"
    );
}

#[gpui_kit::test]
fn the_probe_reads_a_window(cx: &mut TestAppContext) {
    let (_view, _commands, _writers, cx) = main_window(cx);
    let probe = cx.update(|window, _| WindowProbe::of("main", window));
    assert_eq!(probe.role, "main");
    assert!(probe.width > 0.0 && probe.height > 0.0 && probe.scale_factor > 0.0);
}

/// Audio pushed into a real scope worker ends up as a repaint of the overlay.
#[gpui_kit::test]
fn the_overlay_draws_what_the_scope_worker_publishes(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    let settings = Settings::default();
    let tap = Arc::new(ScopeTap::new(&settings));
    let (mut worker, readers) =
        ScopeWorker::start(Arc::clone(&tap), &settings).expect("the thread starts");
    let stops = Rc::new(RefCell::new(0));
    let counter = Rc::clone(&stops);
    let on_cancel: ViewAction = Rc::new(move |_: &mut Window, _: &mut App| {
        *counter.borrow_mut() += 1;
    });
    let options = OverlayOptions::from_settings(&settings, ThemeTokens::default());
    let actions = OverlayActions {
        on_cancel: Some(on_cancel),
        ..OverlayActions::default()
    };
    let scope = share_scope_reader(readers.scope);
    let (view, cx) = cx.add_window_view(|_, _| RecordingOverlayView::new(scope, options, actions));
    let [width, height] = view.read_with(cx, |view, _| view.preferred_size());
    cx.simulate_resize(size(px(width), px(height)));
    assert!(!view.update(cx, |view, cx| view.poll_once(cx)));

    worker.set_demand(ScopeDemand {
        scope: true,
        fft: false,
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while view.read_with(cx, |view, _| view.repaints()) == 0 && Instant::now() < deadline {
        tap.push(&[0.25; 480], 48_000);
        std::thread::sleep(Duration::from_millis(5));
        view.update(cx, |view, cx| view.poll_once(cx));
    }
    assert!(view.read_with(cx, |view, _| view.repaints()) > 0);
    cx.run_until_parked();
    if click(cx, "overlay-cancel") {
        assert_eq!(*stops.borrow(), 1);
    }
    cx.update(|window, cx| {
        view.update(cx, |view, cx| view.set_card(OverlayCard::Live, window, cx));
    });
    cx.run_until_parked();
    assert!(cx.debug_bounds("overlay-live").is_some() || !cfg!(debug_assertions));
}
