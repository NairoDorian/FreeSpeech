//! Phase 0 GPUI de-risking spike for FreeSpeech.
//!
//! Exercises the exact production stack without Tauri/WebView:
//! - CLI fast-path (`--list-devices`) before any GPU or UI initialization
//! - `catch_unwind` + 1x relaunch with `GPUI_DISABLE_DIRECT_COMPOSITION=1` (Noodle guard)
//! - `WindowKind::PopUp` transparent non-activating overlay hardened by `fs_platform::overlay`
//! - `fs_platform::tray::TrayBridge` and `handy_keys::HotkeyManager` (Ctrl+Alt+Space)
//! - Lock-free 48-band `TripleBuffer<ScopeFrame>` meter painted with batched quads
//! - `--self-test` mode timing cold + 20 warm show/hide cycles and printing JSON metrics

#![forbid(unsafe_code)]

mod meter;
mod overlay_view;

use std::ffi::OsString;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cpal::traits::HostTrait as _;
use fs_platform::overlay::{
    OverlayAnchor, OverlayHandle, OverlayInputMode, compute_overlay_rect, cursor_monitor,
};
use fs_platform::tray::{TrayAction, TrayBridge};
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{
    AppContext as _, Bounds, QuitMode, WindowBackgroundAppearance, WindowBounds, WindowKind,
    WindowOptions, point, px, rgb, size,
};
use handy_keys::{Hotkey, HotkeyManager, HotkeyState};

use crate::meter::{BAND_COUNT, MeterWriter, ScopeFrame, meter_channel};
use crate::overlay_view::{
    COLOR_ACCENT, COLOR_DANGER, COLOR_GROUND, COLOR_HAIRLINE, COLOR_RAISED, COLOR_TEXT,
    COLOR_TEXT_DIM, CORNER_RADIUS, OVERLAY_LOGICAL_H, OVERLAY_LOGICAL_W, OverlaySpikeView,
};

/// Matches Noodle's fallback environment variable to drop DirectComposition on broken drivers/VMs.
const DISABLE_DIRECT_COMPOSITION_VARIABLE: &str = "GPUI_DISABLE_DIRECT_COMPOSITION";
/// Global spike toggle hotkey.
const TOGGLE_HOTKEY: &str = "Ctrl+Alt+Space";
/// Number of warm show/hide reveal cycles measured in `--self-test` mode.
const SELF_TEST_WARM_CYCLES: usize = 20;

fn main() -> ExitCode {
    let _ = fs_platform::cpu_qos::prefer_p_cores_for_current_process();
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();

    // Fast CLI path before any GPUI, D3D11, or window-server initialization.
    if args.iter().any(|arg| arg == "--list-devices") {
        return run_list_devices();
    }

    let self_test = args.iter().any(|arg| arg == "--self-test");

    // Noodle's crash guard: GPUI may panic during application() OR inside .run(...) when D3D11 /
    // DirectComposition fails to initialize a graphics/window backend.
    let open_error = std::rc::Rc::new(std::cell::RefCell::new(None::<String>));
    let open_error_slot = std::rc::Rc::clone(&open_error);

    let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        gpui_kit::application()
            .with_quit_mode(QuitMode::Explicit)
            .run(move |cx| {
                gpui_kit::init(cx);
                apply_spike_theme(cx);
                launch_spike(cx, self_test, open_error_slot);
            });
    }));

    if run_result.is_err() {
        restart_without_dcomp("the window/graphics backend panicked during startup", &args);
        return ExitCode::FAILURE;
    }

    if let Some(why) = open_error.take() {
        restart_without_dcomp(&why, &args);
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

/// Enumerate `transcribe-cpp` compute devices and `cpal` default audio host with zero UI init.
fn run_list_devices() -> ExitCode {
    if let Err(err) = transcribe_cpp::init_backends_default() {
        eprintln!("warning: transcribe_cpp::init_backends_default failed: {err}");
    }

    let devices = transcribe_cpp::devices();
    println!("transcribe-cpp compute devices ({}):", devices.len());
    for dev in &devices {
        let idx = dev
            .index
            .map(|i| i.to_string())
            .unwrap_or_else(|| "-".to_owned());
        let label = if dev.description.is_empty() {
            dev.name.as_str()
        } else {
            dev.description.as_str()
        };
        let vram_mb = dev.memory_total / (1024 * 1024);
        println!(
            "  index={idx} kind={} name={label} vram={vram_mb}MB",
            dev.kind
        );
    }

    let host = cpal::default_host();
    println!("cpal default host: {:?}", host.id());
    match host.default_input_device() {
        Some(dev) => println!("cpal default input: {dev}"),
        None => println!("cpal default input: <none>"),
    }
    match host.input_devices() {
        Ok(devs) => {
            let count = devs.count();
            println!("cpal input device count: {count}");
        }
        Err(err) => {
            eprintln!("warning: cpal input_devices failed: {err}");
        }
    }

    ExitCode::SUCCESS
}

/// Relaunch once with `GPUI_DISABLE_DIRECT_COMPOSITION=1` if DirectComposition failed.
fn restart_without_dcomp(why: &str, args: &[OsString]) {
    eprintln!("freespeech-spike: overlay startup failed: {why}");
    let can_relaunch = std::env::var_os(DISABLE_DIRECT_COMPOSITION_VARIABLE).is_none();
    if can_relaunch && let Ok(exe) = std::env::current_exe() {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(args).env(DISABLE_DIRECT_COMPOSITION_VARIABLE, "1");
        if cmd.spawn().is_ok() {
            eprintln!(
                "freespeech-spike: relaunching once with {DISABLE_DIRECT_COMPOSITION_VARIABLE}=1"
            );
            return;
        }
    }
    eprintln!("freespeech-spike: giving up after fallback");
}

/// Apply Noodle's AMOLED compact-square tokens paired with FreeSpeech's cyan accent.
fn apply_spike_theme(cx: &mut gpui_kit::App) {
    Theme::change(ThemeMode::Dark, None, cx);
    let ground = rgb(COLOR_GROUND).into();
    let raised = rgb(COLOR_RAISED).into();
    let hairline = rgb(COLOR_HAIRLINE).into();
    let text = rgb(COLOR_TEXT).into();
    let dim = rgb(COLOR_TEXT_DIM).into();
    let accent = rgb(COLOR_ACCENT).into();
    let danger = rgb(COLOR_DANGER).into();

    Theme::update(cx, |theme| {
        theme.radius = px(CORNER_RADIUS);
        theme.radius_lg = px(CORNER_RADIUS);
        theme.shadow = false;

        let c = &mut theme.colors;
        c.background = ground;
        c.foreground = text;
        c.border = hairline;
        c.input = hairline;
        c.ring = accent;
        c.muted = hairline;
        c.muted_foreground = dim;
        c.primary = accent;
        c.primary_foreground = ground;
        c.secondary = raised;
        c.secondary_foreground = text;
        c.danger = danger;
        c.danger_foreground = ground;
        c.window_border = hairline;
    });
}

/// Wire the overlay window, synthetic meter thread, tray bridge, and hotkey listener.
fn launch_spike(
    cx: &mut gpui_kit::App,
    self_test: bool,
    open_error_slot: std::rc::Rc<std::cell::RefCell<Option<String>>>,
) {
    let (writer, reader) = meter_channel();
    let active = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));
    let cancel_count = Arc::new(AtomicUsize::new(0));
    let notify_count = Arc::new(AtomicUsize::new(0));

    let meter_thread = spawn_meter_producer(writer, Arc::clone(&active), Arc::clone(&shutdown));

    let options = WindowOptions {
        kind: WindowKind::PopUp,
        window_background: WindowBackgroundAppearance::Transparent,
        titlebar: None,
        focus: false,
        show: false,
        is_movable: false,
        is_resizable: false,
        is_minimizable: false,
        inactive_frame_interval: None,
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(0.0), px(0.0)),
            size(px(OVERLAY_LOGICAL_W), px(OVERLAY_LOGICAL_H)),
        ))),
        ..Default::default()
    };

    let view_active = Arc::clone(&active);
    let view_cancels = Arc::clone(&cancel_count);
    let view_notifies = Arc::clone(&notify_count);
    let open = gpui_kit::open_window(options, cx, move |window, cx| {
        cx.new(|cx| {
            OverlaySpikeView::new(
                reader,
                view_active,
                view_cancels,
                view_notifies,
                true,
                window,
                cx,
            )
        })
    });

    cx.spawn(async move |cx| {
        let (any_handle, view) = match open.await {
            Ok(pair) => pair,
            Err(err) => {
                *open_error_slot.borrow_mut() = Some(format!("{err:#}"));
                shutdown.store(true, Ordering::Release);
                cx.update(|cx| cx.quit());
                return;
            }
        };

        // Extract only the raw native handle inside GPUI's update closure (zero Win32/AppKit calls
        // while GPUI borrows its state), then harden the window outside the closure.
        let extract_result = any_handle.update(cx, |_, window, _| OverlayHandle::extract(window));
        let handle = match extract_result {
            Ok(Ok(handle)) => handle,
            Ok(Err(err)) => {
                *open_error_slot.borrow_mut() =
                    Some(format!("OverlayHandle::extract failed: {err:#}"));
                shutdown.store(true, Ordering::Release);
                cx.update(|cx| cx.quit());
                return;
            }
            Err(err) => {
                *open_error_slot.borrow_mut() =
                    Some(format!("window closed before extract: {err:#}"));
                shutdown.store(true, Ordering::Release);
                cx.update(|cx| cx.quit());
                return;
            }
        };

        if let Err(err) = handle.harden(OverlayInputMode::SelectiveControls) {
            *open_error_slot.borrow_mut() = Some(format!("OverlayHandle::harden failed: {err:#}"));
            shutdown.store(true, Ordering::Release);
            cx.update(|cx| cx.quit());
            return;
        }

        let uses_dcomp = handle.uses_direct_composition();
        view.update(cx, |v, cx| {
            v.set_uses_direct_composition(uses_dcomp, cx);
        });

        if self_test {
            run_self_test(
                cx,
                &handle,
                any_handle,
                &view,
                &active,
                &cancel_count,
                &notify_count,
            )
            .await;
            shutdown.store(true, Ordering::Release);
            let _ = meter_thread.join();
            cx.update(|cx| cx.quit());
            return;
        }

        // Interactive spike mode: wire tray + global hotkey -> async_channel event loop.
        let (event_tx, event_rx) = async_channel::unbounded::<SpikeEvent>();

        let tray_guard = match TrayBridge::new("FreeSpeech Spike") {
            Ok((bridge, tray_rx)) => {
                let tx = event_tx.clone();
                cx.spawn(async move |_| {
                    while let Ok(action) = tray_rx.recv().await {
                        if tx.send(SpikeEvent::Tray(action)).await.is_err() {
                            break;
                        }
                    }
                })
                .detach();
                Some(bridge)
            }
            Err(err) => {
                eprintln!("warning: TrayBridge unavailable: {err:#}");
                None
            }
        };

        let hotkey_thread = spawn_hotkey_listener(event_tx);
        let mut shown = false;

        // Keep tray handle alive until the event loop exits.
        let _tray_guard = tray_guard;

        while let Ok(event) = event_rx.recv().await {
            match event {
                SpikeEvent::ToggleOverlay | SpikeEvent::Tray(TrayAction::ToggleOverlay) => {
                    shown = !shown;
                    apply_overlay_visibility(cx, &handle, any_handle, &view, &active, shown);
                }
                SpikeEvent::Tray(TrayAction::ToggleRecording) => {
                    let next = !active.load(Ordering::Acquire);
                    active.store(next, Ordering::Release);
                    if next && !shown {
                        shown = true;
                        apply_overlay_visibility(cx, &handle, any_handle, &view, &active, true);
                    } else {
                        let _ = any_handle.update(cx, |_, window, cx| {
                            view.update(cx, |v, cx| v.set_active(next, window, cx));
                        });
                    }
                }
                SpikeEvent::Tray(TrayAction::OpenSettings) => {
                    eprintln!(
                        "freespeech-spike: OpenSettings requested (no settings window in Phase 0)"
                    );
                }
                SpikeEvent::Tray(TrayAction::Quit) => {
                    break;
                }
                SpikeEvent::Tray(_) => {}
            }
        }

        // Hide cleanly outside any update closure before quitting.
        let _ = handle.hide();
        shutdown.store(true, Ordering::Release);
        drop(hotkey_thread);
        let _ = meter_thread.join();
        cx.update(|cx| cx.quit());
    })
    .detach();
}

enum SpikeEvent {
    ToggleOverlay,
    Tray(TrayAction),
}

/// Show or hide the native overlay **outside** any GPUI update closure.
fn apply_overlay_visibility(
    cx: &mut gpui_kit::AsyncApp,
    handle: &OverlayHandle,
    any_handle: gpui_kit::AnyWindowHandle,
    view: &gpui_kit::Entity<OverlaySpikeView>,
    active: &Arc<AtomicBool>,
    show: bool,
) {
    let mut text_scale = None;
    if show {
        let monitor = cursor_monitor();
        text_scale = Some(monitor.text_scale_factor);
        let rect = compute_overlay_rect(
            &monitor,
            OVERLAY_LOGICAL_W,
            OVERLAY_LOGICAL_H,
            OverlayAnchor::Bottom,
        );
        if let Err(err) = handle.place_and_show(rect) {
            eprintln!("warning: place_and_show failed: {err:#}");
        }
    } else if let Err(err) = handle.hide() {
        eprintln!("warning: hide failed: {err:#}");
    }

    active.store(show, Ordering::Release);
    let _ = any_handle.update(cx, |_, window, cx| {
        view.update(cx, |v, cx| {
            if let Some(scale) = text_scale {
                v.set_text_scale(scale, cx);
            }
            v.set_active(show, window, cx);
        });
    });
}

/// Measure cold reveal + 20 warm show/hide cycles and print structured JSON metrics to stdout.
async fn run_self_test(
    cx: &mut gpui_kit::AsyncApp,
    handle: &OverlayHandle,
    any_handle: gpui_kit::AnyWindowHandle,
    view: &gpui_kit::Entity<OverlaySpikeView>,
    active: &Arc<AtomicBool>,
    cancel_count: &Arc<AtomicUsize>,
    notify_count: &Arc<AtomicUsize>,
) {
    let monitor = cursor_monitor();
    let rect = compute_overlay_rect(
        &monitor,
        OVERLAY_LOGICAL_W,
        OVERLAY_LOGICAL_H,
        OverlayAnchor::Bottom,
    );

    // Cold reveal (first place_and_show outside any GPUI update closure).
    let cold_start = Instant::now();
    let cold_ok = handle.place_and_show(rect).is_ok();
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    active.store(true, Ordering::Release);
    let _ = any_handle.update(cx, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.set_text_scale(monitor.text_scale_factor, cx);
            v.set_active(true, window, cx);
        });
    });
    cx.background_executor()
        .timer(Duration::from_millis(24))
        .await;
    let _ = handle.hide();
    active.store(false, Ordering::Release);
    let _ = any_handle.update(cx, |_, window, cx| {
        view.update(cx, |v, cx| v.set_active(false, window, cx));
    });
    cx.background_executor()
        .timer(Duration::from_millis(12))
        .await;

    // Warm reveal cycles.
    let mut warm_ms = Vec::with_capacity(SELF_TEST_WARM_CYCLES);
    for _ in 0..SELF_TEST_WARM_CYCLES {
        let start = Instant::now();
        let _ = handle.place_and_show(rect);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        warm_ms.push(elapsed_ms);

        active.store(true, Ordering::Release);
        let _ = any_handle.update(cx, |_, window, cx| {
            view.update(cx, |v, cx| v.set_active(true, window, cx));
        });
        cx.background_executor()
            .timer(Duration::from_millis(16))
            .await;

        let _ = handle.hide();
        active.store(false, Ordering::Release);
        let _ = any_handle.update(cx, |_, window, cx| {
            view.update(cx, |v, cx| v.set_active(false, window, cx));
        });
        cx.background_executor()
            .timer(Duration::from_millis(8))
            .await;
    }

    let mut sorted = warm_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_ms = sorted.first().copied().unwrap_or(0.0);
    let max_ms = sorted.last().copied().unwrap_or(0.0);
    let median_ms = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let warm_list = warm_ms
        .iter()
        .map(|v| format!("{v:.3}"))
        .collect::<Vec<_>>()
        .join(",");

    println!(
        "{{\"mode\":\"self-test\",\"uses_direct_composition\":{},\"cold_ok\":{},\"cold_reveal_ms\":{cold_ms:.3},\"cycles\":{SELF_TEST_WARM_CYCLES},\"warm_min_ms\":{min_ms:.3},\"warm_median_ms\":{median_ms:.3},\"warm_max_ms\":{max_ms:.3},\"warm_reveal_ms\":[{warm_list}],\"cancel_clicks\":{},\"meter_notifies\":{}}}",
        handle.uses_direct_composition(),
        cold_ok,
        cancel_count.load(Ordering::Relaxed),
        notify_count.load(Ordering::Relaxed),
    );
}

/// Dedicated blocking hotkey thread (`manager.recv()` — zero 10 ms polling loop).
fn spawn_hotkey_listener(
    event_tx: async_channel::Sender<SpikeEvent>,
) -> Option<std::thread::JoinHandle<()>> {
    let hotkey: Hotkey = match TOGGLE_HOTKEY.parse() {
        Ok(h) => h,
        Err(err) => {
            eprintln!("warning: failed to parse hotkey {TOGGLE_HOTKEY}: {err}");
            return None;
        }
    };

    let manager = match HotkeyManager::new() {
        Ok(m) => m,
        Err(err) => {
            eprintln!("warning: HotkeyManager unavailable: {err}");
            return None;
        }
    };

    let id = match manager.register(hotkey) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("warning: failed to register hotkey {TOGGLE_HOTKEY}: {err}");
            return None;
        }
    };

    Some(std::thread::spawn(move || {
        while let Ok(ev) = manager.recv() {
            if ev.id == id
                && ev.state == HotkeyState::Pressed
                && event_tx.try_send(SpikeEvent::ToggleOverlay).is_err()
            {
                break;
            }
        }
    }))
}

/// Background synthetic meter producer feeding 48 bands at ~60 Hz only while active.
fn spawn_meter_producer(
    mut writer: MeterWriter,
    active: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut seq = 0u64;
        let mut phase = 0.0f32;
        while !shutdown.load(Ordering::Acquire) {
            if !active.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            seq += 1;
            phase += 0.14;
            let mut bands = [0.0f32; BAND_COUNT];
            let mut peak = 0.0f32;
            for (i, slot) in bands.iter_mut().enumerate() {
                let x = (i as f32) / (BAND_COUNT as f32);
                let wave = ((phase + x * std::f32::consts::TAU).sin() * 0.5 + 0.5)
                    * ((phase * 0.43 + x * std::f32::consts::PI).cos() * 0.35 + 0.65);
                *slot = wave.clamp(0.0, 1.0);
                if *slot > peak {
                    peak = *slot;
                }
            }
            writer.publish(&ScopeFrame {
                bands,
                peak,
                vad_active: peak > 0.35,
                seq,
            });
            std::thread::sleep(Duration::from_millis(16));
        }
    })
}
