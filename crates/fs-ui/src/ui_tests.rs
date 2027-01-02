//! Headless tests of the views. They stay inactive unless a test is about the reveal, so no frame
//! callback runs on its own and every poll is one the test made.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

use fs_audio::{FftFrame, ScopeFrame, SpectrumStyle, TripleBuffer, TripleBufferWriter};
use fs_core::{LatencyReceipt, Notice, NoticeSeverity, NoticeSource, TranscriptToken};
use fs_settings::{FftPreset, FftScale, LiveFftSettings, OverlayScopeSettings, Settings};
use gpui_kit::component::Theme;
use gpui_kit::{
    Bounds, Entity, Modifiers, MouseButton, Pixels, Point, TestAppContext, VisualTestContext,
    point, px, rems, size,
};

use crate::recording_overlay::{CARD_WIDTH, MAX_SLOTS};
use crate::{
    LIBRON_FAMILY, LiveCanvasView, LiveFftActions, LiveFftView, NoticeCard, OverlayActions,
    OverlayCard, OverlayOptions, OverlayPhase, RecordingOverlayView, ScopeMode, SlotStatus,
    SttSlot, ThemeTokens, Typefaces, UNAVAILABLE_OPACITY, ViewAction, apply_theme,
    format_speech_stats, frequency_to_note, register_fonts, scaled_rems, share_fft_reader,
    share_scope_reader,
};

/// Where an element was painted. Selectors only exist in debug builds.
fn bounds(cx: &mut VisualTestContext, selector: &'static str) -> Option<Bounds<Pixels>> {
    let bounds = cx.debug_bounds(selector);
    assert!(
        bounds.is_some() || !cfg!(debug_assertions),
        "{selector} is not on screen"
    );
    bounds
}

fn middle(bounds: Bounds<Pixels>) -> Point<Pixels> {
    point(
        bounds.origin.x + bounds.size.width * 0.5,
        bounds.origin.y + bounds.size.height * 0.5,
    )
}

/// Clicks an element. Returns whether this build could find it.
fn click(cx: &mut VisualTestContext, selector: &'static str) -> bool {
    let Some(bounds) = bounds(cx, selector) else {
        return false;
    };
    cx.simulate_click(middle(bounds), Modifiers::none());
    cx.run_until_parked();
    true
}

/// A callback and how often it was called.
fn counted() -> (Rc<Cell<u32>>, Option<ViewAction>) {
    let calls = Rc::new(Cell::new(0));
    let counter = Rc::clone(&calls);
    let action: ViewAction = Rc::new(move |_, _| counter.set(counter.get() + 1));
    (calls, Some(action))
}

/* ───────────────────────── Theme ───────────────────────── */

#[gpui_kit::test]
fn the_theme_applies_to_the_kit(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    let settings = Settings::default();
    let tokens = cx.update(|cx| apply_theme(&settings, cx));
    assert_eq!(
        tokens,
        ThemeTokens::for_interface(&settings.interface, true)
    );
    let font = cx.update(|cx| Theme::global(cx).font_family.clone());
    assert_eq!(font, Typefaces::from_settings(&settings.typography).ui);
}

/* ───────────────────────── Recording overlay ───────────────────────── */

fn overlay(
    cx: &mut TestAppContext,
    actions: OverlayActions,
) -> (
    TripleBufferWriter<ScopeFrame>,
    Entity<RecordingOverlayView>,
    &mut VisualTestContext,
) {
    cx.update(gpui_kit::init);
    let (writer, reader) = TripleBuffer::<ScopeFrame>::with_default();
    let (view, cx) = cx.add_window_view(|_, _| {
        RecordingOverlayView::new(
            share_scope_reader(reader),
            OverlayOptions::default(),
            actions,
        )
    });
    fit(&view, cx);
    (writer, view, cx)
}

/// Makes the window as large as the card asks for, as the host does.
fn fit(view: &Entity<RecordingOverlayView>, cx: &mut VisualTestContext) {
    let [width, height] = view.read_with(cx, |view, _| {
        view.preferred_size().map(|side| side * view.text_scale())
    });
    cx.simulate_resize(size(px(width), px(height)));
    cx.run_until_parked();
}

fn show(view: &Entity<RecordingOverlayView>, card: OverlayCard, cx: &mut VisualTestContext) {
    cx.update(|window, cx| view.update(cx, |view, cx| view.set_card(card, window, cx)));
    fit(view, cx);
}

/// A frame with every picture in it.
fn write_scope(writer: &mut TripleBufferWriter<ScopeFrame>, seq: u64) {
    writer.write(|frame| {
        frame.seq = seq;
        frame.active = true;
        frame.vad_active = true;
        frame.bins = vec![0.5; 64];
        frame.wave = vec![0.1; 256];
        frame.wave_ceiling = 0.2;
        frame.circular_radial = vec![0.4; 96];
        frame.circular_bars = true;
    });
}

#[gpui_kit::test]
fn the_pill_paints_in_both_composition_modes(cx: &mut TestAppContext) {
    let (mut writer, view, cx) = overlay(cx, OverlayActions::default());
    write_scope(&mut writer, 1);
    view.update(cx, |view, cx| view.poll_once(cx));
    for uses_direct_composition in [true, false] {
        view.update(cx, |view, cx| {
            view.set_uses_direct_composition(uses_direct_composition, cx);
        });
        cx.run_until_parked();
        assert_eq!(
            view.read_with(cx, |view, _| view.uses_direct_composition()),
            uses_direct_composition
        );
        bounds(cx, "overlay-minimal");
    }
}

#[gpui_kit::test]
fn the_overlay_repaints_only_for_a_new_seq(cx: &mut TestAppContext) {
    let (mut writer, view, cx) = overlay(cx, OverlayActions::default());
    let poll = |cx: &mut VisualTestContext| view.update(cx, |view, cx| view.poll_once(cx));
    assert!(!poll(cx), "nothing was published yet");
    write_scope(&mut writer, 1);
    assert!(poll(cx));
    assert!(!poll(cx));
    write_scope(&mut writer, 1);
    assert!(!poll(cx), "the same seq again is no news");
    write_scope(&mut writer, 2);
    assert!(poll(cx));
    assert_eq!(view.read_with(cx, |view, _| view.repaints()), 2);
}

#[gpui_kit::test]
fn cancel_stop_and_the_grip_call_back(cx: &mut TestAppContext) {
    let (cancels, on_cancel) = counted();
    let (stops, on_stop) = counted();
    let (drags, on_drag_start) = counted();
    let actions = OverlayActions {
        on_cancel,
        on_stop,
        on_drag_start,
        ..OverlayActions::default()
    };
    let (_writer, view, cx) = overlay(cx, actions);
    if click(cx, "overlay-cancel") {
        assert_eq!(cancels.get(), 1);
    }
    if let Some(grip) = bounds(cx, "overlay-grip") {
        let at = middle(grip);
        cx.simulate_mouse_down(at, MouseButton::Left, Modifiers::none());
        cx.simulate_mouse_up(at, MouseButton::Left, Modifiers::none());
        assert_eq!(drags.get(), 1);
    }
    show(&view, OverlayCard::Live, cx);
    if click(cx, "overlay-stop") && click(cx, "overlay-cancel") {
        assert_eq!((stops.get(), cancels.get()), (1, 2));
    }
}

#[gpui_kit::test]
fn the_overlay_grows_with_the_text_scale(cx: &mut TestAppContext) {
    let (_, on_cancel) = counted();
    let actions = OverlayActions {
        on_cancel,
        ..OverlayActions::default()
    };
    let (_writer, view, cx) = overlay(cx, actions);
    let small = bounds(cx, "overlay-cancel");
    view.update(cx, |view, cx| view.set_text_scale(2.0, cx));
    fit(&view, cx);
    let large = bounds(cx, "overlay-cancel");
    if let (Some(small), Some(large)) = (small, large) {
        assert!(large.size.width > small.size.width);
        assert!(large.size.height > small.size.height);
    }
    view.update(cx, |view, cx| view.set_text_scale(99.0, cx));
    assert_eq!(view.read_with(cx, |view, _| view.text_scale()), 2.25);
    view.update(cx, |view, cx| view.set_text_scale(f32::NAN, cx));
    assert_eq!(view.read_with(cx, |view, _| view.text_scale()), 1.0);
}

#[gpui_kit::test]
fn the_background_ring_covers_the_whole_card(cx: &mut TestAppContext) {
    let (mut writer, view, cx) = overlay(cx, OverlayActions::default());
    write_scope(&mut writer, 1);
    let mut options = OverlayOptions::default();
    options.scope.show_spectrum = false;
    options.scope.show_wave = false;
    options.scope.show_circular = true;
    options.scope.circular_background = true;
    view.update(cx, |view, cx| view.set_options(options, cx));
    for (card, selector) in [
        (OverlayCard::Minimal, "overlay-minimal"),
        (OverlayCard::Live, "overlay-live"),
    ] {
        show(&view, card, cx);
        if let (Some(card), Some(ring)) = (bounds(cx, selector), bounds(cx, "overlay-background")) {
            // All but the card's border.
            assert!(ring.size.width >= card.size.width - px(3.0));
            assert!(ring.size.height >= card.size.height - px(3.0));
        }
    }
}

#[gpui_kit::test]
fn a_wide_scope_leaves_the_buttons_on_the_live_card(cx: &mut TestAppContext) {
    let (_, on_cancel) = counted();
    let (_, on_stop) = counted();
    let actions = OverlayActions {
        on_cancel,
        on_stop,
        ..OverlayActions::default()
    };
    let (_writer, view, cx) = overlay(cx, actions);
    let mut options = OverlayOptions::default();
    options.scope.spectrum_size = [400.0, 22.0];
    options.scope.wave_size = [400.0, 22.0];
    view.update(cx, |view, cx| view.set_options(options, cx));
    show(&view, OverlayCard::Live, cx);
    for selector in ["overlay-stop", "overlay-cancel"] {
        if let Some(button) = bounds(cx, selector) {
            assert!(button.origin.x + button.size.width <= px(CARD_WIDTH));
        }
    }
}

#[gpui_kit::test]
fn the_live_card_shows_the_text_its_doubts_and_every_model(cx: &mut TestAppContext) {
    let (_writer, view, cx) = overlay(cx, OverlayActions::default());
    let token = |text: &str, confidence: f32| TranscriptToken {
        text: text.to_owned(),
        confidence: Some(confidence),
        start_ms: None,
        end_ms: None,
    };
    let tokens = [token("turn", 0.95), token(" left", 0.2)];
    view.update(cx, |view, cx| {
        view.begin_session("parakeet", cx);
        view.set_transcript("turn le", "ft now", &tokens, cx);
        let slots = (0..MAX_SLOTS + 4)
            .map(|index| SttSlot {
                label: format!("Model {}", index + 1).into(),
                status: if index == 2 {
                    SlotStatus::Failed
                } else {
                    SlotStatus::Streaming
                },
                text: "turn left now".into(),
                latency_ms: (index == 0).then_some(80),
            })
            .collect();
        view.set_slots(slots, cx);
    });
    show(&view, OverlayCard::Live, cx);
    view.read_with(cx, |view, _| {
        assert_eq!(view.shown_text(), "turn left now");
        assert_eq!(view.doubted_text().collect::<Vec<_>>(), ["left"]);
        assert_eq!(view.slots().len(), MAX_SLOTS);
    });
    bounds(cx, "overlay-transcript");
    bounds(cx, "overlay-slot-0");
    bounds(cx, "overlay-slot-8");

    let done = SttSlot {
        status: SlotStatus::Done,
        ..SttSlot::default()
    };
    view.update(cx, |view, cx| {
        view.set_slot(1, done, cx);
        view.end_session(
            Some(LatencyReceipt {
                transcribe_ms: 412,
                ..LatencyReceipt::default()
            }),
            cx,
        );
    });
    cx.run_until_parked();
    assert_eq!(
        view.read_with(cx, |view, _| view.slots()[1].status),
        SlotStatus::Done
    );
}

#[gpui_kit::test]
fn a_notice_offers_its_action_and_goes_when_dismissed(cx: &mut TestAppContext) {
    let (dismissals, on_dismiss) = counted();
    let (fixes, on_notice_action) = counted();
    let actions = OverlayActions {
        on_dismiss,
        on_notice_action,
        ..OverlayActions::default()
    };
    let (_writer, view, cx) = overlay(cx, actions);
    for severity in [NoticeSeverity::Warning, NoticeSeverity::Error] {
        let notice = Notice::new(
            NoticeSource::Audio,
            "audio.no_input",
            severity,
            "No microphone was found.",
        )
        .with_remedy("Connect one and try again.");
        let card = NoticeCard {
            notice,
            action: Some("Open settings".into()),
        };
        show(&view, OverlayCard::Notice(Box::new(card)), cx);
        bounds(cx, "overlay-notice");
    }
    if click(cx, "overlay-notice-action") && click(cx, "overlay-dismiss") {
        assert_eq!((fixes.get(), dismissals.get()), (1, 1));
    }
}

/* ───────────────────────── Live FFT ───────────────────────── */

/// What the page told its host.
#[derive(Default)]
struct Heard {
    settings: RefCell<Vec<LiveFftSettings>>,
    thresholds: RefCell<Vec<f32>>,
}

fn fft_page(
    cx: &mut TestAppContext,
) -> (
    TripleBufferWriter<FftFrame>,
    Rc<Heard>,
    Entity<LiveFftView>,
    &mut VisualTestContext,
) {
    cx.update(gpui_kit::init);
    let (writer, reader) = TripleBuffer::<FftFrame>::with_default();
    let heard = Rc::new(Heard::default());
    let (of_settings, of_thresholds) = (Rc::clone(&heard), Rc::clone(&heard));
    let actions = LiveFftActions {
        on_settings: Some(Rc::new(move |settings, _, _| {
            of_settings.settings.borrow_mut().push(settings.clone());
        })),
        on_vad_threshold: Some(Rc::new(move |threshold, _, _| {
            of_thresholds.thresholds.borrow_mut().push(threshold);
        })),
    };
    let (view, cx) = cx.add_window_view(|_, cx| {
        LiveFftView::new(
            share_fft_reader(reader),
            LiveFftSettings::default(),
            0.5,
            ThemeTokens::default(),
            Typefaces::default(),
            actions,
            cx,
        )
    });
    cx.simulate_resize(size(px(1000.0), px(700.0)));
    cx.run_until_parked();
    (writer, heard, view, cx)
}

fn write_fft(writer: &mut TripleBufferWriter<FftFrame>, seq: u64, axis_version: u32) {
    writer.write(|frame| {
        frame.seq = seq;
        frame.active = true;
        frame.axis_version = axis_version;
        frame.db_range = 90.0;
        frame.axis_hz = (1..=512).map(|bin| bin as f32 * 46.0).collect();
        frame.units = (0..512).map(|bin| bin as f32 / 511.0).collect();
        frame.peak_hold = vec![0.9; 512];
        frame.waterfall_row = (0..512).map(|bin| (bin / 2) as u8).collect();
        frame.peak_hz = 440.0;
        frame.vad_active = true;
        frame.vad_probability = 0.8;
    });
}

#[gpui_kit::test]
fn each_new_spectrum_is_one_row_of_the_waterfall(cx: &mut TestAppContext) {
    let (mut writer, _, view, cx) = fft_page(cx);
    let poll = |cx: &mut VisualTestContext| {
        let has_news = view.update(cx, |view, cx| view.poll_once(cx));
        cx.run_until_parked();
        has_news
    };
    let rows = |cx: &mut VisualTestContext| view.read_with(cx, |view, _| view.waterfall_len());
    assert!(!poll(cx));
    write_fft(&mut writer, 1, 1);
    assert!(poll(cx));
    assert!(!poll(cx));
    write_fft(&mut writer, 2, 1);
    assert!(poll(cx));
    assert_eq!(rows(cx), 2);
    // Another frequency axis: the rows before it would be misread.
    write_fft(&mut writer, 3, 2);
    assert!(poll(cx));
    assert_eq!(rows(cx), 1);
    assert_eq!(view.read_with(cx, |view, _| view.repaints()), 3);
    bounds(cx, "fft-waterfall");
}

#[gpui_kit::test]
fn the_threshold_line_is_dragged(cx: &mut TestAppContext) {
    let (_writer, heard, view, cx) = fft_page(cx);
    let threshold = |cx: &mut VisualTestContext| view.read_with(cx, |view, _| view.vad_threshold());
    let (Some(line), Some(plot)) = (bounds(cx, "fft-vad-line"), bounds(cx, "fft-plot")) else {
        return;
    };
    let from = middle(line);
    let to = point(from.x, plot.origin.y + plot.size.height * 0.25);
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::none());
    cx.run_until_parked();
    assert_eq!(threshold(cx), 0.5, "a press alone does not move it");
    cx.simulate_mouse_move(to, MouseButton::Left, Modifiers::none());
    cx.run_until_parked();
    assert!((threshold(cx) - 0.75).abs() < 0.02);
    assert_eq!(heard.thresholds.borrow().last(), Some(&threshold(cx)));

    cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::none());
    cx.run_until_parked();
    let released_at = threshold(cx);
    cx.simulate_mouse_move(from, None::<MouseButton>, Modifiers::none());
    cx.run_until_parked();
    assert_eq!(threshold(cx), released_at);
}

#[gpui_kit::test]
fn a_threshold_set_elsewhere_is_taken_silently(cx: &mut TestAppContext) {
    let (_writer, heard, view, cx) = fft_page(cx);
    view.update(cx, |view, cx| view.set_vad_threshold(7.0, cx));
    assert_eq!(view.read_with(cx, |view, _| view.vad_threshold()), 0.95);
    assert!(heard.thresholds.borrow().is_empty());
}

#[gpui_kit::test]
fn chips_and_ladders_change_the_settings(cx: &mut TestAppContext) {
    let (_writer, heard, view, cx) = fft_page(cx);
    let are_found = click(cx, "fft-preset-2")
        && click(cx, "fft-scale-2")
        && click(cx, "fft-layers-more")
        && click(cx, "fft-tilt-preset-2");
    if !are_found {
        return;
    }
    let settings = view.read_with(cx, |view, _| view.settings().clone());
    assert_eq!(settings.fft_preset, FftPreset::Analysis);
    assert_eq!(settings.scale, FftScale::Mel);
    assert_eq!(settings.multi_fft_layers, 2);
    assert!(settings.eq_enabled);
    assert_eq!((settings.high_gain_db, settings.low_gain_db), (6.0, -6.0));
    assert_eq!(heard.settings.borrow().len(), 4);
    assert_eq!(heard.settings.borrow().last(), Some(&settings));
}

/* ───────────────────────── Live Canvas ───────────────────────── */

fn live_canvas(
    cx: &mut TestAppContext,
) -> (
    TripleBufferWriter<ScopeFrame>,
    Entity<LiveCanvasView>,
    &mut VisualTestContext,
) {
    cx.update(gpui_kit::init);
    let (writer, reader) = TripleBuffer::<ScopeFrame>::with_default();
    let (view, cx) = cx.add_window_view(|_, cx| {
        LiveCanvasView::new(
            share_scope_reader(reader),
            OverlayScopeSettings::default(),
            ThemeTokens::default(),
            Typefaces::default(),
            cx,
        )
    });
    cx.simulate_resize(size(px(1000.0), px(600.0)));
    cx.run_until_parked();
    (writer, view, cx)
}

fn set_canvas_active(view: &Entity<LiveCanvasView>, is_active: bool, cx: &mut VisualTestContext) {
    cx.update(|window, cx| view.update(cx, |view, cx| view.set_active(is_active, window, cx)));
}

#[gpui_kit::test]
fn the_canvas_reveals_words_and_corrects_them_in_place(cx: &mut TestAppContext) {
    let (_writer, view, cx) = live_canvas(cx);
    let shown =
        |cx: &mut VisualTestContext| view.read_with(cx, |view, _| view.shown_text().to_owned());
    set_canvas_active(&view, true, cx);
    let start = Instant::now();
    let poll = |after_ms: u64, cx: &mut VisualTestContext| {
        let now = start + Duration::from_millis(after_ms);
        view.update(cx, |view, cx| view.poll_at(now, cx))
    };
    view.update(cx, |view, cx| view.set_stream("the small", " cat", cx));
    assert!(poll(0, cx));
    assert_eq!(shown(cx), "the");
    poll(20, cx);
    assert_eq!(shown(cx), "the", "the next word is not due yet");
    poll(50, cx);
    poll(100, cx);
    assert_eq!(shown(cx), "the small cat");

    view.update(cx, |view, cx| {
        view.set_stream("the small", " car stops", cx);
    });
    assert_eq!(shown(cx), "the small car", "a rewrite lands at once");

    // Long after the last fade there is nothing left to repaint for.
    poll(5_000, cx);
    poll(10_000, cx);
    assert_eq!(shown(cx), "the small car stops");
    poll(60_000, cx);
    assert!(!poll(60_100, cx));
    set_canvas_active(&view, false, cx);
}

#[gpui_kit::test]
fn an_inactive_canvas_shows_all_of_its_text(cx: &mut TestAppContext) {
    let (_writer, view, cx) = live_canvas(cx);
    view.update(cx, |view, cx| {
        view.finish_chunk("One two. ", cx);
        view.set_stream("Three", " four", cx);
    });
    cx.run_until_parked();
    assert_eq!(
        view.read_with(cx, |view, _| view.shown_text().to_owned()),
        "One two. Three four"
    );
}

#[gpui_kit::test]
fn the_mode_chips_switch_the_scope(cx: &mut TestAppContext) {
    let (mut writer, view, cx) = live_canvas(cx);
    write_scope(&mut writer, 1);
    assert!(view.update(cx, |view, cx| view.poll_once(cx)));
    let chips = ["canvas-mode-0", "canvas-mode-1", "canvas-mode-2"];
    for (mode, chip) in ScopeMode::ALL.into_iter().zip(chips) {
        if click(cx, chip) {
            assert_eq!(view.read_with(cx, |view, _| view.mode()), mode);
        }
    }
    // A scope that is not drawn causes no repaint.
    view.update(cx, |view, cx| view.set_scope_opacity(0.0, cx));
    write_scope(&mut writer, 2);
    assert!(!view.update(cx, |view, cx| view.poll_once(cx)));
}

#[gpui_kit::test]
fn copy_takes_the_text_and_clear_hides_it(cx: &mut TestAppContext) {
    let (_writer, view, cx) = live_canvas(cx);
    view.update(cx, |view, cx| view.set_stream("hello ", "wor", cx));
    cx.run_until_parked();
    if !click(cx, "canvas-copy") {
        return;
    }
    let copied = cx.update(|_, cx| cx.read_from_clipboard());
    assert_eq!(
        copied.and_then(|item| item.text()).as_deref(),
        Some("hello wor")
    );
    click(cx, "canvas-clear");
    let text =
        |cx: &mut VisualTestContext| view.read_with(cx, |view, _| view.full_text().to_owned());
    assert_eq!(text(cx), "");
    // The same chunk goes on: only what came after the press is shown.
    view.update(cx, |view, cx| view.set_stream("hello wor", "ld", cx));
    assert_eq!(text(cx), "ld");
}

#[gpui_kit::test]
fn the_size_ladder_answers_to_clicks_and_keys(cx: &mut TestAppContext) {
    let (_writer, view, cx) = live_canvas(cx);
    let font_size = |cx: &mut VisualTestContext| view.read_with(cx, |view, _| view.font_size());
    assert_eq!(font_size(cx), 34.0);
    if !click(cx, "canvas-size-more") {
        return;
    }
    assert_eq!(font_size(cx), 36.0);
    cx.update(|window, _| window.activate_window());
    click(cx, "canvas-size-value");
    cx.simulate_keystrokes("right");
    assert_eq!(font_size(cx), 38.0);
    cx.simulate_keystrokes("home");
    assert_eq!(font_size(cx), 14.0);
    // Set from outside, the control follows.
    view.update(cx, |view, cx| view.set_font_size(50.0, cx));
    cx.run_until_parked();
    click(cx, "canvas-size-less");
    assert_eq!(font_size(cx), 48.0);
}

/* ───────────────────────── Wave D1 craft & parity ───────────────────────── */

#[gpui_kit::test]
fn register_fonts_loads_embedded_libron(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    // Headless GPUI `TestTextSystem` is a stub that returns 0 font names; verify `register_fonts`
    // succeeds without panicking, and when a real text system enumerates fonts, `LIBRON_FAMILY`
    // must be present (also asserted live against DirectWrite in `--smoke-test`).
    cx.update(|cx| register_fonts(cx));
    let names = cx.update(|cx| cx.text_system().all_font_names());
    if !names.is_empty() {
        assert!(
            names.iter().any(|name| name == LIBRON_FAMILY),
            "expected {LIBRON_FAMILY} in registered font names, got {} fonts",
            names.len()
        );
    }
}

#[gpui_kit::test]
fn ui_scale_and_mono_fallback_propagate_into_kit_theme(cx: &mut TestAppContext) {
    cx.update(gpui_kit::init);
    let mut settings = Settings::default();
    settings.interface.scale = 1.25;
    settings.typography.mono = "inherit".to_owned();
    let tokens = cx.update(|cx| apply_theme(&settings, cx));
    let (font_size, mono_family) = cx.update(|cx| {
        let theme = Theme::global(cx);
        (theme.font_size, theme.mono_font_family.clone())
    });
    assert_eq!(font_size, px(16.0 * 1.25));
    assert!(!mono_family.is_empty());
    assert_ne!(mono_family.as_ref(), LIBRON_FAMILY);
    assert_eq!(scaled_rems(16.0), rems(1.0));
    assert_eq!(scaled_rems(13.0), rems(13.0 / 16.0));
    assert_ne!(tokens.highlight, tokens.accent);
    assert!((tokens.hover_glow().a - 0.28).abs() < 1e-4);
    assert!((tokens.selection_row().a - 0.22).abs() < 1e-4);
    assert!((UNAVAILABLE_OPACITY - 0.45).abs() < 1e-4);
}

#[gpui_kit::test]
fn overlay_phases_stats_merged_block_and_failed_chunks(cx: &mut TestAppContext) {
    assert_eq!(format_speech_stats(12, 0), "00:12");
    assert_eq!(format_speech_stats(60, 142), "01:00 · 142 wpm");
    let (_writer, view, cx) = overlay(cx, OverlayActions::default());
    view.update(cx, |view, cx| {
        view.begin_session("parakeet", cx);
        view.set_phase(OverlayPhase::Arming, cx);
        assert_eq!(view.phase(), OverlayPhase::Arming);
        view.set_phase(OverlayPhase::Transcribing, cx);
        assert!(view.phase().is_working());
        view.set_phase(OverlayPhase::Polishing, cx);
        assert!(view.phase().is_working());
        view.set_failed_chunks(2, cx);
        view.set_reduced_motion(true, cx);
        view.set_slots(
            vec![SttSlot {
                label: "Primary".into(),
                status: SlotStatus::Done,
                text: "hello world".into(),
                latency_ms: Some(90),
            }],
            cx,
        );
        view.set_merged_text(Some("hello world".into()), cx);
    });
    show(&view, OverlayCard::Live, cx);
    view.read_with(cx, |view, _| {
        assert_eq!(view.failed_chunks(), 2);
        assert!(view.reduced_motion());
        assert_eq!(view.merged_text().map(|s| s.as_ref()), Some("hello world"));
    });
    bounds(cx, "overlay-failed-chunks");
    bounds(cx, "overlay-merged");
}

#[gpui_kit::test]
fn live_fft_note_helper_styles_scales_pause_reset_and_toggles(cx: &mut TestAppContext) {
    assert_eq!(frequency_to_note(440.0).as_deref(), Some("A4"));
    let (mut writer, heard, view, cx) = fft_page(cx);
    let (vad_hits, on_vad) = counted();
    let (rn_hits, on_rn) = counted();
    view.update(cx, |view, cx| {
        view.set_on_toggle_vad(on_vad);
        view.set_on_toggle_rnnoise(on_rn);
        view.set_style(SpectrumStyle::Bars, cx);
        view.set_show_grid(false, cx);
    });
    write_fft(&mut writer, 1, 1);
    assert!(view.update(cx, |view, cx| view.poll_once(cx)));
    assert_eq!(view.read_with(cx, |view, _| view.waterfall_len()), 1);
    assert_eq!(view.read_with(cx, |view, _| view.peak_marker_hz()), 440.0);

    view.update(cx, |view, cx| view.set_paused(true, cx));
    write_fft(&mut writer, 2, 1);
    assert!(!view.update(cx, |view, cx| view.poll_once(cx)));
    assert_eq!(view.read_with(cx, |view, _| view.waterfall_len()), 1);

    view.update(cx, |view, cx| {
        view.reset_peaks(cx);
        view.set_paused(false, cx);
    });
    assert_eq!(view.read_with(cx, |view, _| view.peak_marker_hz()), 0.0);
    assert_eq!(view.read_with(cx, |view, _| view.waterfall_len()), 0);
    assert_eq!(
        view.read_with(cx, |view, _| (view.style(), view.show_grid())),
        (SpectrumStyle::Bars, false)
    );

    if click(cx, "fft-scale-6") {
        assert_eq!(
            heard.settings.borrow().last().map(|s| s.scale),
            Some(FftScale::Melog)
        );
    }
    if click(cx, "fft-vad-toggle") && click(cx, "fft-rnnoise-toggle") {
        assert_eq!((vad_hits.get(), rn_hits.get()), (1, 1));
    }
    bounds(cx, "fft-vad-pill");
}

#[gpui_kit::test]
fn live_canvas_supports_chromeless_slots_and_host_callbacks(cx: &mut TestAppContext) {
    let (_writer, view, cx) = live_canvas(cx);
    let (starts, on_start) = counted();
    let (exports, on_export) = counted();
    view.update(cx, |view, cx| {
        view.set_on_start_stop(on_start);
        view.set_on_export(on_export);
        view.set_session_active(true, cx);
        view.set_reduced_motion(true, cx);
        view.set_slots(
            vec![SttSlot {
                label: "Parakeet".into(),
                status: SlotStatus::Streaming,
                text: "streaming now".into(),
                latency_ms: Some(42),
            }],
            cx,
        );
    });
    cx.run_until_parked();
    bounds(cx, "canvas-slot-drawer");
    if click(cx, "canvas-start-stop") && click(cx, "canvas-export") {
        assert_eq!((starts.get(), exports.get()), (1, 1));
    }
    if click(cx, "canvas-chromeless-toggle") {
        assert!(view.read_with(cx, |view, _| view.is_chromeless()));
        if click(cx, "canvas-chromeless-toggle") {
            assert!(!view.read_with(cx, |view, _| view.is_chromeless()));
        }
    }
}
