//! The Live FFT page: a spectrum with its axes, a waterfall of its history, the voice-detection
//! threshold as a line to drag, and the analyser's controls.
//!
//! **Cost.** One frame callback polls the triple buffer while the view is active and repaints only
//! for a new `seq`. The plot paints at most two quads per pixel column; the waterfall paints one
//! per run of equal level, at most [`WATERFALL_COLUMNS`] × [`WATERFALL_ROWS`].

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use fs_audio::{FftFrame, ScopeLevelMode, TripleBufferReader};
use fs_settings::{
    FftPreset, FftScale, FftWeighting, LiveFftSettings, MAX_VAD_THRESHOLD, MIN_VAD_THRESHOLD,
};
use gpui_kit::{
    App, AppContext as _, Bounds, ClickEvent, ContentMask, Context, DispatchPhase, Div, Entity,
    InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement as _, Pixels, Render, Rgba, Stateful,
    StatefulInteractiveElement as _, Styled as _, TextAlign, Window, canvas, div, point, px,
    relative,
};

use crate::overlay_scope::{Area, column_count, column_max, column_range, paint_rect, unit};
use crate::theme::{ThemeTokens, Typefaces, mix, space, text_size};
use crate::transcript_text::shape;
use crate::value_ladder::{LadderSpec, ValueLadder, round_to_decimals, tidy};
use crate::widgets::{chip, chip_strip, voice_dot};

/// Cells across the waterfall; each keeps the loudest bin it covers.
pub const WATERFALL_COLUMNS: usize = 128;
/// Frames the waterfall remembers.
pub const WATERFALL_ROWS: usize = 80;
/// Colours of the waterfall. Few enough that quiet stretches merge into one quad.
const WATERFALL_LEVELS: usize = 16;
/// Height the threshold line can be grabbed in, logical pixels.
const GRIP_HEIGHT: f32 = 12.0;
const AXIS_HEIGHT: f32 = 14.0;
/// Least distance between two frequency labels, logical pixels.
const TICK_SPACING: f32 = 44.0;
const DB_STEP: f32 = 20.0;
const DB_LABELS: [&str; 7] = ["−20", "−40", "−60", "−80", "−100", "−120", "−140"];
const HZ_TICKS: [(f32, &str); 10] = [
    (20.0, "20 Hz"),
    (50.0, "50 Hz"),
    (100.0, "100 Hz"),
    (200.0, "200 Hz"),
    (500.0, "500 Hz"),
    (1_000.0, "1 kHz"),
    (2_000.0, "2 kHz"),
    (5_000.0, "5 kHz"),
    (10_000.0, "10 kHz"),
    (20_000.0, "20 kHz"),
];

const PRESETS: [(FftPreset, &str); 3] = [
    (FftPreset::Visual60, "Visual 60"),
    (FftPreset::Visual120, "Visual 120"),
    (FftPreset::Analysis, "Analysis"),
];
const SCALES: [(FftScale, &str); 3] = [
    (FftScale::Log, "Log"),
    (FftScale::Linear, "Linear"),
    (FftScale::Mel, "Mel"),
];
const WEIGHTINGS: [(FftWeighting, &str); 4] = [
    (FftWeighting::Off, "None"),
    (FftWeighting::A, "A"),
    (FftWeighting::C, "C"),
    (FftWeighting::Itu468, "ITU-468"),
];

/// The analyser's reader, shared between the view and its paint closures.
pub type FftReader = Rc<RefCell<TripleBufferReader<FftFrame>>>;

/// Wraps the consumer half of an analyser buffer for the view.
#[must_use]
pub fn share_fft_reader(reader: TripleBufferReader<FftFrame>) -> FftReader {
    Rc::new(RefCell::new(reader))
}

/// Hears of new analyser settings.
pub type FftSettingsAction = Rc<dyn Fn(&LiveFftSettings, &mut Window, &mut App)>;
/// Hears of a new voice-detection threshold.
pub type ThresholdAction = Rc<dyn Fn(f32, &mut Window, &mut App)>;

/// Who hears of changes. Both run inside the view's own update, so they must not update the view.
#[derive(Clone, Default)]
pub struct LiveFftActions {
    pub on_settings: Option<FftSettingsAction>,
    pub on_vad_threshold: Option<ThresholdAction>,
}

/* ───────────────────────── Waterfall history ───────────────────────── */

/// The last [`WATERFALL_ROWS`] spectra, pooled and quantised. Allocated once.
#[derive(Clone, Debug)]
pub struct WaterfallRing {
    cells: Vec<u8>,
    /// Row the next spectrum goes to.
    next: usize,
    len: usize,
}

impl Default for WaterfallRing {
    fn default() -> Self {
        Self {
            cells: vec![0; WATERFALL_COLUMNS * WATERFALL_ROWS],
            next: 0,
            len: 0,
        }
    }
}

impl WaterfallRing {
    /// Adds a spectrum of `0..=255` intensities, over the oldest one when full.
    pub fn push(&mut self, intensities: &[u8]) {
        if intensities.is_empty() {
            return;
        }
        let from = self.next * WATERFALL_COLUMNS;
        let row = &mut self.cells[from..from + WATERFALL_COLUMNS];
        for (x, cell) in row.iter_mut().enumerate() {
            let covered = &intensities[column_range(intensities.len(), x, WATERFALL_COLUMNS)];
            let loudest = covered.iter().copied().max().unwrap_or(0);
            *cell = loudest / (256 / WATERFALL_LEVELS) as u8;
        }
        self.next = (self.next + 1) % WATERFALL_ROWS;
        self.len = (self.len + 1).min(WATERFALL_ROWS);
    }

    /// Spectra held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The levels (`0..16`) of the spectrum pushed `age` ago; `0` is the newest.
    #[must_use]
    pub fn row(&self, age: usize) -> Option<&[u8]> {
        if age >= self.len {
            return None;
        }
        let row = (self.next + WATERFALL_ROWS - 1 - age) % WATERFALL_ROWS;
        let from = row * WATERFALL_COLUMNS;
        Some(&self.cells[from..from + WATERFALL_COLUMNS])
    }

    pub fn clear(&mut self) {
        self.next = 0;
        self.len = 0;
    }
}

/// Runs of equal level in a row: `(first column, columns, level)`.
fn level_runs(row: &[u8]) -> impl Iterator<Item = (usize, usize, u8)> + '_ {
    let mut at = 0;
    row.chunk_by(|a, b| a == b).map(move |run| {
        let start = at;
        at += run.len();
        (start, run.len(), run[0])
    })
}

/// Ground through the accent to the text colour.
fn waterfall_color(level: u8, tokens: &ThemeTokens) -> Rgba {
    const ACCENT_AT: f32 = 0.65;
    let t = f32::from(level) / (WATERFALL_LEVELS - 1) as f32;
    if t <= ACCENT_AT {
        mix(tokens.ground, tokens.accent, t / ACCENT_AT)
    } else {
        mix(
            tokens.accent,
            tokens.text,
            (t - ACCENT_AT) / (1.0 - ACCENT_AT),
        )
    }
}

/* ───────────────────────── Pure geometry ───────────────────────── */

/// Where `hertz` falls across a plot of bins centred on `axis_hz`, `0.0..=1.0`; `None` off it.
#[must_use]
pub fn axis_fraction(axis_hz: &[f32], hertz: f32) -> Option<f32> {
    let above = axis_hz.partition_point(|&bin| bin < hertz);
    let upper = *axis_hz.get(above)?;
    let position = if above == 0 {
        if upper != hertz {
            return None;
        }
        0.0
    } else {
        let lower = axis_hz[above - 1];
        let along = (hertz - lower) / (upper - lower);
        if !(0.0..=1.0).contains(&along) {
            return None;
        }
        (above - 1) as f32 + along
    };
    Some((position + 0.5) / axis_hz.len() as f32)
}

/// The threshold at height `y` of the plot: 1 at its top, held to the allowed range.
fn threshold_at(area: Area, y: f32) -> f32 {
    settle_threshold(1.0 - (y - area.y) / area.h.max(1.0))
}

fn settle_threshold(value: f32) -> f32 {
    let value = if value.is_finite() {
        value.clamp(MIN_VAD_THRESHOLD, MAX_VAD_THRESHOLD)
    } else {
        MIN_VAD_THRESHOLD
    };
    round_to_decimals(f64::from(value), 2) as f32
}

/// The tilt the two shelves make: highs up and lows down by the same amount.
fn eq_tilt(settings: &LiveFftSettings) -> f32 {
    if settings.eq_enabled {
        (settings.high_gain_db - settings.low_gain_db) * 0.5
    } else {
        0.0
    }
}

fn set_eq_tilt(settings: &mut LiveFftSettings, tilt: f32) {
    settings.eq_enabled = tilt != 0.0;
    settings.high_shelf = true;
    settings.low_shelf = true;
    settings.high_gain_db = tilt;
    settings.low_gain_db = -tilt;
}

fn format_hertz(hertz: f32) -> String {
    if hertz >= 1_000.0 {
        format!("{:.2} kHz", hertz / 1_000.0)
    } else {
        format!("{hertz:.0} Hz")
    }
}

/* ───────────────────────── View ───────────────────────── */

struct Ladders {
    layers: Entity<ValueLadder>,
    tilt: Entity<ValueLadder>,
    range: Entity<ValueLadder>,
    threshold: Entity<ValueLadder>,
}

/// The Live FFT page.
pub struct LiveFftView {
    reader: FftReader,
    tokens: ThemeTokens,
    faces: Typefaces,
    settings: LiveFftSettings,
    threshold: f32,
    actions: LiveFftActions,
    ladders: Ladders,

    is_active: bool,
    is_poll_armed: bool,
    last_seq: u64,
    last_axis: u32,
    repaints: u64,
    waterfall: Rc<RefCell<WaterfallRing>>,

    is_dragging: bool,
    /// Where the plot was last laid out.
    plot: Rc<Cell<Option<Area>>>,
}

impl LiveFftView {
    /// An inactive page; [`Self::set_active`] starts it.
    pub fn new(
        reader: FftReader,
        settings: LiveFftSettings,
        vad_threshold: f32,
        tokens: ThemeTokens,
        faces: Typefaces,
        actions: LiveFftActions,
        cx: &mut Context<Self>,
    ) -> Self {
        let settings = settings.normalized();
        let threshold = settle_threshold(vad_threshold);
        let ladders = Self::make_ladders(&settings, threshold, tokens, cx);
        Self {
            reader,
            tokens,
            faces,
            settings,
            threshold,
            actions,
            ladders,
            is_active: false,
            is_poll_armed: false,
            last_seq: 0,
            last_axis: 0,
            repaints: 0,
            waterfall: Rc::default(),
            is_dragging: false,
            plot: Rc::default(),
        }
    }

    fn make_ladders(
        settings: &LiveFftSettings,
        threshold: f32,
        tokens: ThemeTokens,
        cx: &mut Context<Self>,
    ) -> Ladders {
        let view = cx.entity().downgrade();
        // A ladder calls back from its own update, so none of these may touch the ladder itself.
        let ladder = |spec: LadderSpec,
                      value: f64,
                      change: fn(&mut Self, f64, &mut Window, &mut Context<Self>),
                      cx: &mut Context<Self>| {
            let view = view.clone();
            cx.new(|cx| {
                ValueLadder::new(
                    spec,
                    value,
                    tokens,
                    Rc::new(move |value, window, cx| {
                        let _ = view.update(cx, |this, cx| change(this, value, window, cx));
                    }),
                    cx,
                )
            })
        };
        Ladders {
            layers: ladder(
                LadderSpec {
                    id: "fft-layers",
                    label: "Layers".into(),
                    min: 1.0,
                    max: 6.0,
                    step: 1.0,
                    decimals: 0,
                    unit: "",
                    is_whole: true,
                    presets: vec![1.0, 3.0, 6.0],
                },
                f64::from(settings.multi_fft_layers),
                |this, value, window, cx| {
                    this.change(window, cx, |s| s.multi_fft_layers = value as u8);
                },
                cx,
            ),
            tilt: ladder(
                LadderSpec {
                    id: "fft-tilt",
                    label: "EQ tilt".into(),
                    min: -12.0,
                    max: 12.0,
                    step: 0.5,
                    decimals: 1,
                    unit: " dB",
                    is_whole: false,
                    presets: vec![-6.0, 0.0, 6.0],
                },
                tidy(eq_tilt(settings)),
                |this, value, window, cx| {
                    this.change(window, cx, |s| set_eq_tilt(s, value as f32));
                },
                cx,
            ),
            range: ladder(
                LadderSpec {
                    id: "fft-range",
                    label: "Range".into(),
                    min: 10.0,
                    max: 160.0,
                    step: 5.0,
                    decimals: 0,
                    unit: " dB",
                    is_whole: true,
                    presets: vec![60.0, 90.0, 120.0],
                },
                tidy(settings.db_range),
                |this, value, window, cx| {
                    this.change(window, cx, |s| s.db_range = value as f32);
                },
                cx,
            ),
            threshold: ladder(
                LadderSpec {
                    id: "fft-vad-threshold",
                    label: "Voice threshold".into(),
                    min: tidy(MIN_VAD_THRESHOLD),
                    max: tidy(MAX_VAD_THRESHOLD),
                    step: 0.01,
                    decimals: 2,
                    unit: "",
                    is_whole: false,
                    presets: vec![0.35, 0.5],
                },
                tidy(threshold),
                |this, value, window, cx| this.change_threshold(value as f32, window, cx),
                cx,
            ),
        }
    }

    /* ───────── Host interface ───────── */

    /// Starts or stops polling. A page that is not on screen must be inactive.
    pub fn set_active(&mut self, is_active: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.is_active = is_active;
        if is_active {
            self.arm_poll(window, cx);
        }
        cx.notify();
    }

    /// Takes settings changed elsewhere, without calling back.
    pub fn set_settings(&mut self, settings: LiveFftSettings, cx: &mut Context<Self>) {
        self.settings = settings.normalized();
        let layers = f64::from(self.settings.multi_fft_layers);
        let tilt = tidy(eq_tilt(&self.settings));
        let range = tidy(self.settings.db_range);
        let ladders = &self.ladders;
        ladders.layers.update(cx, |l, cx| l.set_value(layers, cx));
        ladders.tilt.update(cx, |l, cx| l.set_value(tilt, cx));
        ladders.range.update(cx, |l, cx| l.set_value(range, cx));
        cx.notify();
    }

    /// Takes a threshold changed elsewhere, without calling back. Ignored while the line is held.
    pub fn set_vad_threshold(&mut self, threshold: f32, cx: &mut Context<Self>) {
        let threshold = settle_threshold(threshold);
        if !self.is_dragging && threshold != self.threshold {
            self.threshold = threshold;
            self.show_threshold(cx);
            cx.notify();
        }
    }

    pub fn set_theme(&mut self, tokens: ThemeTokens, faces: Typefaces, cx: &mut Context<Self>) {
        self.tokens = tokens;
        self.faces = faces;
        for ladder in [
            &self.ladders.layers,
            &self.ladders.tilt,
            &self.ladders.range,
            &self.ladders.threshold,
        ] {
            ladder.update(cx, |ladder, cx| ladder.set_tokens(tokens, cx));
        }
        cx.notify();
    }

    #[must_use]
    pub fn settings(&self) -> &LiveFftSettings {
        &self.settings
    }

    #[must_use]
    pub fn vad_threshold(&self) -> f32 {
        self.threshold
    }

    /// Spectra in the waterfall.
    #[must_use]
    pub fn waterfall_len(&self) -> usize {
        self.waterfall.borrow().len()
    }

    /// Repaints the poll has asked for since the view was made.
    #[must_use]
    pub fn repaints(&self) -> u64 {
        self.repaints
    }

    /* ───────── Polling ───────── */

    fn arm_poll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_poll_armed {
            self.is_poll_armed = true;
            cx.on_next_frame(window, Self::poll_frame);
        }
    }

    fn poll_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.is_poll_armed = false;
        if self.is_active {
            self.poll_once(cx);
            self.arm_poll(window, cx);
        }
    }

    /// Takes the newest spectrum, if there is one, and repaints only then. Returns whether it did.
    pub fn poll_once(&mut self, cx: &mut Context<Self>) -> bool {
        let mut reader = self.reader.borrow_mut();
        let frame = reader.read();
        if frame.seq == self.last_seq {
            return false;
        }
        self.last_seq = frame.seq;
        let mut waterfall = self.waterfall.borrow_mut();
        if frame.axis_version != self.last_axis {
            // The columns mean other frequencies now.
            self.last_axis = frame.axis_version;
            waterfall.clear();
        }
        if frame.active {
            waterfall.push(&frame.waterfall_row);
        }
        self.repaints += 1;
        cx.notify();
        true
    }

    /* ───────── Changes ───────── */

    fn change(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        edit: impl FnOnce(&mut LiveFftSettings),
    ) {
        let mut settings = self.settings.clone();
        edit(&mut settings);
        let settings = settings.normalized();
        if settings == self.settings {
            return;
        }
        self.settings = settings;
        cx.notify();
        if let Some(on_settings) = self.actions.on_settings.clone() {
            on_settings(&self.settings, window, cx);
        }
    }

    fn change_threshold(&mut self, threshold: f32, window: &mut Window, cx: &mut Context<Self>) {
        let threshold = settle_threshold(threshold);
        if threshold == self.threshold {
            return;
        }
        self.threshold = threshold;
        cx.notify();
        if let Some(on_vad_threshold) = self.actions.on_vad_threshold.clone() {
            on_vad_threshold(threshold, window, cx);
        }
    }

    fn show_threshold(&self, cx: &mut Context<Self>) {
        let threshold = tidy(self.threshold);
        self.ladders
            .threshold
            .update(cx, |ladder, cx| ladder.set_value(threshold, cx));
    }

    fn on_grab(&mut self, _: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.is_dragging = true;
        cx.stop_propagation();
        cx.notify();
    }

    fn on_drag(&mut self, ev: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        if ev.pressed_button.is_none() {
            // Let go over another window, which did not tell this one.
            self.end_drag(cx);
            return;
        }
        if let Some(area) = self.plot.get() {
            self.change_threshold(threshold_at(area, f32::from(ev.position.y)), window, cx);
            self.show_threshold(cx);
        }
    }

    fn on_release(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.end_drag(cx);
    }

    fn end_drag(&mut self, cx: &mut Context<Self>) {
        if self.is_dragging {
            self.is_dragging = false;
            cx.notify();
        }
    }

    /* ───────── Parts ───────── */

    fn readout(&self) -> Div {
        let tokens = self.tokens;
        let reader = self.reader.borrow();
        let frame = reader.peek();
        let row = div()
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .gap(px(space::L))
            .text_size(px(text_size::LABEL))
            .text_color(tokens.dim);
        if !has_signal(frame) {
            return row
                .child(voice_dot(false, 1.0, &tokens))
                .child("Waiting for audio");
        }
        let mut words = vec![
            format!("Peak {}", format_hertz(frame.peak_hz)),
            format!("Voice {:.0} %", unit(frame.vad_probability) * 100.0),
            format!("FFT {} · {:.0} µs", frame.fft_size, frame.dsp_us),
        ];
        if let Some(features) = &frame.features {
            words.push(format!(
                "Centroid {}",
                format_hertz(features.centroid_hertz)
            ));
            words.push(format!("{:.1} dB RMS", features.rms_db));
        }
        row.child(voice_dot(frame.vad_active, 1.0, &tokens))
            .children(words)
    }

    /// The spectrum and, over it, the strip the threshold line is dragged by.
    fn spectrum(&self, cx: &mut Context<Self>) -> Div {
        let tokens = self.tokens;
        let (reader, plot) = (Rc::clone(&self.reader), Rc::clone(&self.plot));
        let (threshold, is_dragging) = (self.threshold, self.is_dragging);
        let picture = canvas(
            move |bounds: Bounds<Pixels>, _: &mut Window, _: &mut App| {
                plot.set(Some(Area::of(bounds)));
            },
            move |bounds: Bounds<Pixels>, (), window: &mut Window, cx: &mut App| {
                let reader = reader.borrow();
                let frame = reader.peek();
                window.with_content_mask(Some(ContentMask { bounds }), |window| {
                    let area = Area::of(bounds);
                    paint_grid(area, frame, &tokens, window, cx);
                    paint_spectrum(area, frame, &tokens, window);
                    paint_threshold(area, frame, threshold, is_dragging, &tokens, window);
                });
            },
        )
        .size_full();
        let grip = div()
            .id("fft-vad-line")
            .debug_selector(|| "fft-vad-line".to_owned())
            .absolute()
            .left_0()
            .right_0()
            .top(relative(1.0 - threshold))
            .mt(px(-GRIP_HEIGHT * 0.5))
            .h(px(GRIP_HEIGHT))
            .cursor_row_resize()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_grab))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_release));
        // While the line is held, the window's own listeners follow the pointer wherever it goes.
        let follower = is_dragging.then(|| {
            let moved = cx.entity().downgrade();
            let released = moved.clone();
            canvas(
                |_, _: &mut Window, _: &mut App| {},
                move |_: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
                    window.on_mouse_event(move |ev: &MouseMoveEvent, phase, window, cx| {
                        if phase == DispatchPhase::Bubble {
                            let _ = moved.update(cx, |this, cx| this.on_drag(ev, window, cx));
                        }
                    });
                    window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                        if phase == DispatchPhase::Bubble {
                            let _ = released.update(cx, |this, cx| this.end_drag(cx));
                        }
                    });
                },
            )
            .absolute()
            .size_0()
        });
        self.framed("fft-plot")
            .flex_1()
            .min_h(px(96.0))
            .child(picture)
            .child(grip)
            .children(follower)
    }

    /// The frequency labels under the spectrum.
    fn axis(&self) -> impl IntoElement + use<> {
        let reader = Rc::clone(&self.reader);
        let tokens = self.tokens;
        canvas(
            |_, _: &mut Window, _: &mut App| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, cx: &mut App| {
                let reader = reader.borrow();
                let frame = reader.peek();
                let area = Area::of(bounds);
                for_each_tick(area, frame, |x, label| {
                    paint_label(label, [x + 3.0, area.y], tokens.dim, window, cx);
                });
            },
        )
        .flex_none()
        .w_full()
        .h(px(AXIS_HEIGHT))
    }

    fn waterfall(&self) -> Div {
        let tokens = self.tokens;
        let ring = Rc::clone(&self.waterfall);
        let picture = canvas(
            |_, _: &mut Window, _: &mut App| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
                paint_waterfall(Area::of(bounds), &ring.borrow(), &tokens, window);
            },
        )
        .size_full();
        self.framed("fft-waterfall")
            .flex_1()
            .min_h(px(64.0))
            .child(picture)
    }

    fn framed(&self, selector: &'static str) -> Div {
        div()
            .debug_selector(move || selector.to_owned())
            .relative()
            .w_full()
            .overflow_hidden()
            .bg(self.tokens.ground)
            .border_1()
            .border_color(self.tokens.hairline)
            .rounded(px(self.tokens.radius))
    }

    fn controls(&self, cx: &mut Context<Self>) -> Div {
        let tokens = &self.tokens;
        let settings = &self.settings;
        let preset = self.chips(
            "fft-preset",
            &PRESETS,
            settings.fft_preset,
            |settings, preset| settings.fft_preset = preset,
            cx,
        );
        let scale = self.chips(
            "fft-scale",
            &SCALES,
            settings.scale,
            |settings, scale| settings.scale = scale,
            cx,
        );
        let weighting = self.chips(
            "fft-weighting",
            &WEIGHTINGS,
            settings.weighting,
            |settings, weighting| settings.weighting = weighting,
            cx,
        );
        div()
            .flex()
            .flex_row()
            .flex_wrap()
            .flex_none()
            .items_center()
            .gap(px(space::L))
            .child(chip_strip("Preset", tokens, preset))
            .child(chip_strip("Scale", tokens, scale))
            .child(chip_strip("Weighting", tokens, weighting))
            .child(self.ladders.layers.clone())
            .child(self.ladders.tilt.clone())
            .child(self.ladders.range.clone())
            .child(self.ladders.threshold.clone())
    }

    fn chips<T: Copy + PartialEq + 'static>(
        &self,
        strip: &'static str,
        choices: &[(T, &'static str)],
        current: T,
        set: fn(&mut LiveFftSettings, T),
        cx: &mut Context<Self>,
    ) -> Vec<Stateful<Div>> {
        choices
            .iter()
            .enumerate()
            .map(|(index, &(value, label))| {
                let selector = format!("{strip}-{index}");
                chip(
                    (strip, index),
                    selector,
                    label,
                    value == current,
                    &self.tokens,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    this.change(window, cx, |settings| set(settings, value));
                }))
            })
            .collect()
    }
}

impl Render for LiveFftView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .debug_selector(|| "fft-view".to_owned())
            .size_full()
            .flex()
            .flex_col()
            .gap(px(space::M))
            .p(px(space::L))
            .bg(self.tokens.ground)
            .text_color(self.tokens.text)
            .font_family(self.faces.ui.clone())
            .child(self.readout())
            .child(self.spectrum(cx))
            .child(self.axis())
            .child(self.waterfall())
            .child(self.controls(cx))
    }
}

/* ───────────────────────── Painting ───────────────────────── */

fn has_signal(frame: &FftFrame) -> bool {
    frame.active && frame.seq > 0 && !frame.units.is_empty()
}

fn paint_label(text: &'static str, at: [f32; 2], color: Rgba, window: &mut Window, cx: &mut App) {
    let font = window.text_style().font();
    let line = shape(
        text,
        vec![(text.len(), color)],
        &font,
        text_size::MICRO,
        window,
    );
    let painted = line.paint(
        point(px(at[0]), px(at[1])),
        px(AXIS_HEIGHT),
        TextAlign::Left,
        None,
        window,
        cx,
    );
    if let Err(error) = painted {
        log::debug!("an axis label was not painted: {error}");
    }
}

/// Calls `tick` with the place and the label of each frequency that has room for its label.
fn for_each_tick(area: Area, frame: &FftFrame, mut tick: impl FnMut(f32, &'static str)) {
    let mut free_from = area.x;
    for (hertz, label) in HZ_TICKS {
        let Some(along) = axis_fraction(&frame.axis_hz, hertz) else {
            continue;
        };
        let x = area.x + along * area.w;
        if x >= free_from && x + TICK_SPACING <= area.x + area.w {
            tick(x, label);
            free_from = x + TICK_SPACING;
        }
    }
}

fn paint_grid(
    area: Area,
    frame: &FftFrame,
    tokens: &ThemeTokens,
    window: &mut Window,
    cx: &mut App,
) {
    let line = tokens.hairline.alpha(0.7);
    for_each_tick(area, frame, |x, _| {
        paint_rect(window, Area { x, w: 1.0, ..area }, line);
    });
    let mut level = |fraction: f32, label: Option<&'static str>| {
        let y = area.y + fraction * area.h;
        let row = Area { y, h: 1.0, ..area };
        paint_rect(window, row, line);
        if let Some(label) = label {
            paint_label(label, [area.x + 3.0, y], tokens.dim, window, cx);
        }
    };
    if frame.level_mode == ScopeLevelMode::Linear {
        for fraction in [0.25, 0.5, 0.75] {
            level(fraction, None);
        }
    } else if frame.db_range.is_finite() {
        for (index, label) in DB_LABELS.into_iter().enumerate() {
            let fraction = (index + 1) as f32 * DB_STEP / frame.db_range.max(1.0);
            if fraction < 0.95 {
                level(fraction, Some(label));
            }
        }
    }
}

fn paint_spectrum(area: Area, frame: &FftFrame, tokens: &ThemeTokens, window: &mut Window) {
    if !area.is_visible() || !has_signal(frame) {
        return;
    }
    let columns = column_count(area.w, frame.units.len());
    let pitch = area.w / columns as f32;
    let body = tokens.accent.alpha(0.55);
    let held_color = tokens.text.alpha(0.7);
    for x in 0..columns {
        let left = area.x + x as f32 * pitch;
        let height = column_max(&frame.units, x, columns) * area.h;
        let column = Area {
            x: left,
            y: area.bottom() - height,
            w: pitch,
            h: height,
        };
        paint_rect(window, column, body);
        let held = column_max(&frame.peak_hold, x, columns) * area.h;
        if held > 0.0 {
            let cap = Area {
                y: area.bottom() - held,
                h: 1.0,
                ..column
            };
            paint_rect(window, cap, held_color);
        }
    }
}

/// The threshold line, lit while speech is above it, and the voice probability at the right edge.
fn paint_threshold(
    area: Area,
    frame: &FftFrame,
    threshold: f32,
    is_dragging: bool,
    tokens: &ThemeTokens,
    window: &mut Window,
) {
    let probability = unit(frame.vad_probability);
    let is_lit = frame.vad_active || (frame.active && probability >= threshold);
    let color = match (is_dragging, is_lit) {
        (true, _) => tokens.text,
        (false, true) => tokens.ok,
        (false, false) => tokens.dim,
    };
    let y = area.y + (1.0 - threshold) * area.h;
    if is_lit || is_dragging {
        for (spread, strength) in [(5.0, 0.10), (2.0, 0.22)] {
            let glow = Area {
                y: y - spread,
                h: spread * 2.0 + 1.0,
                ..area
            };
            paint_rect(window, glow, color.alpha(strength));
        }
    }
    paint_rect(window, Area { y, h: 1.0, ..area }, color);
    let height = probability * area.h;
    let meter = Area {
        x: area.x + area.w - 3.0,
        y: area.bottom() - height,
        w: 3.0,
        h: height,
    };
    paint_rect(window, meter, color);
}

fn paint_waterfall(area: Area, ring: &WaterfallRing, tokens: &ThemeTokens, window: &mut Window) {
    if !area.is_visible() {
        return;
    }
    // Cell edges on whole pixels, so neighbours leave no seam.
    let column_edge = |x: usize| (area.x + area.w * x as f32 / WATERFALL_COLUMNS as f32).round();
    let row_edge = |y: usize| (area.y + area.h * y as f32 / WATERFALL_ROWS as f32).round();
    for age in 0..ring.len() {
        let Some(row) = ring.row(age) else {
            break;
        };
        let (top, bottom) = (row_edge(age), row_edge(age + 1));
        for (start, len, level) in level_runs(row) {
            if level == 0 {
                continue;
            }
            let left = column_edge(start);
            let cell = Area {
                x: left,
                y: top,
                w: column_edge(start + len) - left,
                h: bottom - top,
            };
            paint_rect(window, cell, waterfall_color(level, tokens));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AREA: Area = Area {
        x: 10.0,
        y: 100.0,
        w: 400.0,
        h: 200.0,
    };

    #[test]
    fn the_waterfall_keeps_the_newest_rows_first() {
        let mut ring = WaterfallRing::default();
        assert!(ring.is_empty() && ring.row(0).is_none());
        ring.push(&[0; 256]);
        ring.push(&[255; 256]);
        assert_eq!(ring.len(), 2);
        assert!(ring.row(0).unwrap().iter().all(|&level| level == 15));
        assert!(ring.row(1).unwrap().iter().all(|&level| level == 0));
        assert!(ring.row(2).is_none());
        ring.clear();
        assert!(ring.row(0).is_none());
    }

    #[test]
    fn a_full_waterfall_drops_its_oldest_row() {
        let mut ring = WaterfallRing::default();
        for index in 0..WATERFALL_ROWS + 3 {
            ring.push(&[((index % 16) * 16) as u8; 8]);
        }
        assert_eq!(ring.len(), WATERFALL_ROWS);
        let newest = (WATERFALL_ROWS + 2) % 16;
        assert_eq!(usize::from(ring.row(0).unwrap()[0]), newest);
        assert_eq!(usize::from(ring.row(WATERFALL_ROWS - 1).unwrap()[0]), 3);
    }

    #[test]
    fn a_narrow_partial_survives_the_pooling() {
        let mut ring = WaterfallRing::default();
        let mut row = vec![0; 1024];
        row[517] = 200;
        ring.push(&row);
        let lit: Vec<usize> = (0..WATERFALL_COLUMNS)
            .filter(|&x| ring.row(0).unwrap()[x] > 0)
            .collect();
        assert_eq!(lit, [517 / 8]);
        ring.push(&[]);
        assert_eq!(ring.len(), 1, "an empty spectrum is no row");
    }

    #[test]
    fn equal_cells_are_one_quad() {
        let runs: Vec<_> = level_runs(&[0, 0, 3, 3, 3, 1]).collect();
        assert_eq!(runs, [(0, 2, 0), (2, 3, 3), (5, 1, 1)]);
        assert_eq!(level_runs(&[]).count(), 0);
    }

    #[test]
    fn the_palette_runs_from_ground_to_text() {
        let tokens = ThemeTokens::default();
        assert_eq!(waterfall_color(0, &tokens), tokens.ground);
        assert_eq!(waterfall_color(15, &tokens), tokens.text);
    }

    #[test]
    fn a_frequency_is_placed_between_its_bins() {
        let axis = [100.0, 200.0, 400.0, 800.0];
        assert_eq!(axis_fraction(&axis, 100.0), Some(0.125));
        assert_eq!(axis_fraction(&axis, 300.0), Some(0.5));
        assert_eq!(axis_fraction(&axis, 800.0), Some(0.875));
        assert_eq!(axis_fraction(&axis, 50.0), None);
        assert_eq!(axis_fraction(&axis, 900.0), None);
        assert_eq!(axis_fraction(&[], 100.0), None);
        // An axis that is not ascending gives no tick instead of a wrong one.
        assert_eq!(axis_fraction(&[300.0, f32::NAN], 500.0), None);
    }

    #[test]
    fn labels_never_overlap() {
        let frame = FftFrame {
            axis_hz: (1..=1024).map(|bin| bin as f32 * 23.4).collect(),
            ..FftFrame::default()
        };
        let mut places = Vec::new();
        for_each_tick(AREA, &frame, |x, _| places.push(x));
        assert!(places.len() >= 2);
        assert!(
            places
                .windows(2)
                .all(|pair| pair[1] - pair[0] >= TICK_SPACING)
        );
    }

    #[test]
    fn the_threshold_follows_the_pointer_and_stays_in_range() {
        assert_eq!(threshold_at(AREA, 200.0), 0.5);
        assert_eq!(threshold_at(AREA, -999.0), MAX_VAD_THRESHOLD);
        assert_eq!(threshold_at(AREA, 999.0), MIN_VAD_THRESHOLD);
        assert_eq!(threshold_at(AREA, f32::NAN), MIN_VAD_THRESHOLD);
        assert_eq!(threshold_at(AREA, 130.0), 0.85);
    }

    #[test]
    fn a_tilt_moves_both_shelves_and_zero_turns_them_off() {
        let mut settings = LiveFftSettings::default();
        assert_eq!(eq_tilt(&settings), 0.0);
        set_eq_tilt(&mut settings, 4.5);
        assert!(settings.eq_enabled);
        assert_eq!((settings.high_gain_db, settings.low_gain_db), (4.5, -4.5));
        assert_eq!(eq_tilt(&settings), 4.5);
        set_eq_tilt(&mut settings, 0.0);
        assert!(!settings.eq_enabled);
    }

    #[test]
    fn frequencies_read_in_hertz_then_kilohertz() {
        assert_eq!(format_hertz(440.4), "440 Hz");
        assert_eq!(format_hertz(1_250.0), "1.25 kHz");
    }
}
