//! The Live FFT page: a spectrum with its axes, a waterfall of its history, the voice-detection
//! threshold as a clearly labelled draggable line, hover Hz/note/dB readout, peak marker, and the
//! analyser's controls (all 7 frequency scales, Line/Area/Bars styles, Grid, Pause, Reset peak,
//! VAD & RNNoise quick pills).
//!
//! **Cost.** One frame callback polls the triple buffer while the view is active and repaints only
//! for a new `seq` (or pointer hover movement). `Line`/`Area` modes paint smooth Bézier vector
//! paths; the waterfall paints one quad per run of equal level, at most [`WATERFALL_COLUMNS`] ×
//! [`WATERFALL_ROWS`].

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use fs_audio::{FftFrame, ScopeLevelMode, SpectrumStyle, TripleBufferReader};
use fs_settings::{
    FftPreset, FftScale, FftWeighting, LiveFftSettings, MAX_VAD_THRESHOLD, MIN_VAD_THRESHOLD,
};
use gpui_kit::{
    App, AppContext as _, Bounds, ClickEvent, ContentMask, Context, DispatchPhase, Div, Entity,
    FontWeight, InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent, MouseExitEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement as _, Pixels, Render, Rgba, Stateful,
    StatefulInteractiveElement as _, Styled as _, TextAlign, Window, canvas, div, point, px,
    relative,
};

use crate::overlay_scope::{
    Area, column_count, column_max, column_range, paint_rect, paint_smooth_curve, unit,
};
use crate::theme::{ThemeTokens, Typefaces, mix, space, text_size};
use crate::transcript_text::shape;
use crate::value_ladder::{LadderSpec, ValueLadder, round_to_decimals, tidy};
use crate::widgets::{ViewAction, chip, chip_strip, status_pill, text_button, voice_dot};

/// Cells across the waterfall; each keeps the loudest bin it covers.
pub const WATERFALL_COLUMNS: usize = 128;
/// Frames the waterfall remembers.
pub const WATERFALL_ROWS: usize = 80;
/// Colours of the waterfall. Few enough that quiet stretches merge into one quad.
const WATERFALL_LEVELS: usize = 16;
/// Height the threshold line can be grabbed in, logical pixels.
const GRIP_HEIGHT: f32 = 16.0;
const AXIS_HEIGHT: f32 = 14.0;
/// Least distance between two frequency labels, logical pixels.
const TICK_SPACING: f32 = 44.0;
const DB_STEP: f32 = 20.0;
const PEAK_HOLD_SECONDS: f32 = 2.5;
const PEAK_DECAY_PER_SEC: f32 = 0.18;
const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];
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

const STYLES: [(SpectrumStyle, &str); 3] = [
    (SpectrumStyle::Area, "Area"),
    (SpectrumStyle::Line, "Line"),
    (SpectrumStyle::Bars, "Bars"),
];
const PRESETS: [(FftPreset, &str); 3] = [
    (FftPreset::Visual60, "Visual 60"),
    (FftPreset::Visual120, "Visual 120"),
    (FftPreset::Analysis, "Analysis"),
];
// Order keeps Log=0, Linear=1, Mel=2 so existing selectors and tests stay stable.
const SCALES: [(FftScale, &str); 7] = [
    (FftScale::Log, "Log"),
    (FftScale::Linear, "Linear"),
    (FftScale::Mel, "Mel"),
    (FftScale::Bark, "Bark"),
    (FftScale::Erb, "ERB"),
    (FftScale::Chroma, "Chroma"),
    (FftScale::Melog, "Melog"),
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

/// Converts a frequency in Hertz to its nearest equal-temperament musical note (e.g. `440.0 ->
/// "A4"`). Returns `None` for non-positive, non-finite, or out-of-range frequencies.
#[must_use]
pub fn frequency_to_note(hz: f32) -> Option<String> {
    if !hz.is_finite() || hz <= 0.0 {
        return None;
    }
    let midi = (69.0 + 12.0 * (hz / 440.0).log2()).round() as i32;
    if !(0..=127).contains(&midi) {
        return None;
    }
    let note = NOTE_NAMES[midi.rem_euclid(12) as usize];
    let octave = midi / 12 - 1;
    Some(format!("{note}{octave}"))
}

/// Linearly interpolates frequency in Hz along `axis_hz` at normalised fraction `0.0..=1.0`.
fn sample_axis_hz(axis_hz: &[f32], fraction: f32) -> Option<f32> {
    if axis_hz.is_empty() {
        return None;
    }
    let frac = unit(fraction);
    let pos = frac * (axis_hz.len() - 1) as f32;
    let lo = (pos.floor() as usize).min(axis_hz.len() - 1);
    let hi = (lo + 1).min(axis_hz.len() - 1);
    let t = (pos - lo as f32).clamp(0.0, 1.0);
    let (a, b) = (axis_hz[lo], axis_hz[hi]);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(a + (b - a) * t)
}

/// Formats a vertical plot position (`0.0` = top, `1.0` = bottom) as dB or linear percent.
fn format_cursor_level(frame: &FftFrame, unit_level: f32) -> String {
    let level = unit(unit_level);
    if frame.level_mode == ScopeLevelMode::Linear {
        format!("{:.0}%", level * 100.0)
    } else {
        let range = if frame.db_range.is_finite() && frame.db_range > 0.0 {
            frame.db_range
        } else {
            90.0
        };
        let db = -((1.0 - level) * range);
        if db.abs() < 0.05 {
            "0.0 dB".to_owned()
        } else {
            format!("−{:.1} dB", db.abs())
        }
    }
}

/* ───────────────────────── View ───────────────────────── */

struct Ladders {
    layers: Entity<ValueLadder>,
    tilt: Entity<ValueLadder>,
    range: Entity<ValueLadder>,
    threshold: Entity<ValueLadder>,
}

/// Transient visual options passed into the spectrum canvas paint closure.
#[derive(Clone, Copy)]
struct PlotPaintOptions {
    style: SpectrumStyle,
    show_grid: bool,
    threshold: f32,
    is_dragging: bool,
    hover_pos: Option<[f32; 2]>,
    peak_hz: f32,
    peak_unit: f32,
    suppress_peak_caps: bool,
}

/// The Live FFT page.
pub struct LiveFftView {
    reader: FftReader,
    tokens: ThemeTokens,
    faces: Typefaces,
    settings: LiveFftSettings,
    threshold: f32,
    actions: LiveFftActions,
    on_toggle_vad: Option<ViewAction>,
    on_toggle_rnnoise: Option<ViewAction>,
    ladders: Ladders,

    style: SpectrumStyle,
    show_grid: bool,
    is_paused: bool,
    vad_enabled: bool,
    rnnoise_enabled: bool,
    frozen_frame: Option<FftFrame>,
    hover_pos: Option<[f32; 2]>,

    peak_marker_hz: f32,
    peak_marker_unit: f32,
    peak_marker_at: Option<Instant>,
    peaks_reset_seq: Option<u64>,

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
            on_toggle_vad: None,
            on_toggle_rnnoise: None,
            ladders,
            style: SpectrumStyle::Area,
            show_grid: true,
            is_paused: false,
            vad_enabled: true,
            rnnoise_enabled: false,
            frozen_frame: None,
            hover_pos: None,
            peak_marker_hz: 0.0,
            peak_marker_unit: 0.0,
            peak_marker_at: None,
            peaks_reset_seq: None,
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

    pub fn set_on_toggle_vad(&mut self, action: Option<ViewAction>) {
        self.on_toggle_vad = action;
    }

    pub fn set_on_toggle_rnnoise(&mut self, action: Option<ViewAction>) {
        self.on_toggle_rnnoise = action;
    }

    pub fn set_vad_enabled(&mut self, enabled: bool, cx: &mut Context<Self>) {
        if self.vad_enabled != enabled {
            self.vad_enabled = enabled;
            cx.notify();
        }
    }

    #[must_use]
    pub fn vad_enabled(&self) -> bool {
        self.vad_enabled
    }

    pub fn set_rnnoise_enabled(&mut self, enabled: bool, cx: &mut Context<Self>) {
        if self.rnnoise_enabled != enabled {
            self.rnnoise_enabled = enabled;
            cx.notify();
        }
    }

    #[must_use]
    pub fn rnnoise_enabled(&self) -> bool {
        self.rnnoise_enabled
    }

    pub fn set_style(&mut self, style: SpectrumStyle, cx: &mut Context<Self>) {
        if self.style != style {
            self.style = style;
            cx.notify();
        }
    }

    #[must_use]
    pub fn style(&self) -> SpectrumStyle {
        self.style
    }

    pub fn set_show_grid(&mut self, show: bool, cx: &mut Context<Self>) {
        if self.show_grid != show {
            self.show_grid = show;
            cx.notify();
        }
    }

    #[must_use]
    pub fn show_grid(&self) -> bool {
        self.show_grid
    }

    pub fn set_paused(&mut self, paused: bool, cx: &mut Context<Self>) {
        if self.is_paused == paused {
            return;
        }
        self.is_paused = paused;
        if paused {
            self.frozen_frame = Some(self.reader.borrow().peek().clone());
        } else {
            self.frozen_frame = None;
        }
        cx.notify();
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.is_paused
    }

    pub fn reset_peaks(&mut self, cx: &mut Context<Self>) {
        self.peak_marker_hz = 0.0;
        self.peak_marker_unit = 0.0;
        self.peak_marker_at = None;
        self.peaks_reset_seq = Some(self.last_seq);
        self.waterfall.borrow_mut().clear();
        cx.notify();
    }

    #[must_use]
    pub fn peak_marker_hz(&self) -> f32 {
        self.peak_marker_hz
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
        let now = Instant::now();
        let (axis_changed, active, silent, peak_hz, peak_unit) = {
            let mut reader = self.reader.borrow_mut();
            let frame = reader.read();
            if frame.seq == self.last_seq {
                return false;
            }
            self.last_seq = frame.seq;
            if self.is_paused {
                return false;
            }
            let axis_changed = frame.axis_version != self.last_axis;
            if axis_changed {
                self.last_axis = frame.axis_version;
            }
            if frame.active {
                let mut waterfall = self.waterfall.borrow_mut();
                if axis_changed {
                    // The columns mean other frequencies now.
                    waterfall.clear();
                }
                waterfall.push(&frame.waterfall_row);
            } else if axis_changed {
                self.waterfall.borrow_mut().clear();
            }
            let peak_unit = if let Some(frac) = axis_fraction(&frame.axis_hz, frame.peak_hz) {
                let idx = ((frac * frame.units.len() as f32).floor() as usize)
                    .min(frame.units.len().saturating_sub(1));
                frame.units.get(idx).copied().map_or(0.0, unit)
            } else {
                0.0
            };
            (
                axis_changed,
                frame.active,
                frame.silent,
                frame.peak_hz,
                peak_unit,
            )
        };
        if axis_changed {
            self.peak_marker_hz = 0.0;
            self.peak_marker_unit = 0.0;
            self.peak_marker_at = None;
        }
        if active && !silent {
            self.update_peak_marker(peak_hz, peak_unit, now);
        } else if active {
            self.decay_peak_marker(now);
        }
        self.repaints += 1;
        cx.notify();
        true
    }

    fn update_peak_marker(&mut self, peak_hz: f32, peak_unit: f32, now: Instant) {
        self.decay_peak_marker(now);
        if peak_hz.is_finite()
            && peak_hz > 0.0
            && (peak_unit >= self.peak_marker_unit || self.peak_marker_hz <= 0.0)
        {
            self.peak_marker_hz = peak_hz;
            self.peak_marker_unit = peak_unit;
            self.peak_marker_at = Some(now);
        }
    }

    fn decay_peak_marker(&mut self, now: Instant) {
        if let Some(at) = self.peak_marker_at {
            let elapsed = now.saturating_duration_since(at).as_secs_f32();
            if elapsed > PEAK_HOLD_SECONDS {
                let drop = (elapsed - PEAK_HOLD_SECONDS) * PEAK_DECAY_PER_SEC;
                self.peak_marker_unit = (self.peak_marker_unit - drop).max(0.0);
                if self.peak_marker_unit <= 0.0 {
                    self.peak_marker_hz = 0.0;
                    self.peak_marker_at = None;
                }
            }
        }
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

    fn on_plot_hover(&mut self, ev: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.is_dragging {
            return;
        }
        let Some(area) = self.plot.get() else {
            return;
        };
        if !area.is_visible() {
            return;
        }
        let fx = ((f32::from(ev.position.x) - area.x) / area.w).clamp(0.0, 1.0);
        let fy = ((f32::from(ev.position.y) - area.y) / area.h).clamp(0.0, 1.0);
        let next = Some([fx, fy]);
        if self.hover_pos != next {
            self.hover_pos = next;
            cx.notify();
        }
    }

    fn on_plot_leave(&mut self, _: &MouseExitEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.hover_pos.take().is_some() {
            cx.notify();
        }
    }

    /* ───────── Parts ───────── */

    fn readout(&self, cx: &mut Context<Self>) -> Div {
        let tokens = self.tokens;
        let reader = self.reader.borrow();
        let frame = self.frozen_frame.as_ref().unwrap_or_else(|| reader.peek());
        let mono = self.faces.mono.clone();
        let view = cx.entity().downgrade();
        let view_rn = view.clone();
        let vad_action: Option<ViewAction> = self.on_toggle_vad.clone().map(|host| {
            let view = view.clone();
            Rc::new(move |window: &mut Window, cx: &mut App| {
                let _ = view.update(cx, |this, cx| {
                    this.vad_enabled = !this.vad_enabled;
                    cx.notify();
                });
                host(window, cx);
            }) as ViewAction
        });
        let rn_action: Option<ViewAction> = self.on_toggle_rnnoise.clone().map(|host| {
            Rc::new(move |window: &mut Window, cx: &mut App| {
                let _ = view_rn.update(cx, |this, cx| {
                    this.rnnoise_enabled = !this.rnnoise_enabled;
                    cx.notify();
                });
                host(window, cx);
            }) as ViewAction
        });
        let vad_dot = if self.vad_enabled && frame.vad_active {
            tokens.ok
        } else if self.vad_enabled {
            tokens.accent
        } else {
            tokens.dim
        };
        let rn_dot = if self.rnnoise_enabled {
            tokens.accent
        } else {
            tokens.dim
        };
        let pause_label = if self.is_paused { "Resume" } else { "Pause" };
        let pause_tone = if self.is_paused {
            tokens.warning
        } else {
            tokens.accent
        };
        let pause_view = view.clone();
        let reset_view = view;
        let pause_action: ViewAction = Rc::new(move |_, cx| {
            let _ = pause_view.update(cx, |this, cx| this.set_paused(!this.is_paused, cx));
        });
        let reset_action: ViewAction = Rc::new(move |_, cx| {
            let _ = reset_view.update(cx, |this, cx| this.reset_peaks(cx));
        });

        let mut stats = div()
            .flex()
            .flex_row()
            .flex_1()
            .min_w_0()
            .items_center()
            .gap(px(space::L))
            .font_family(mono)
            .text_size(px(text_size::LABEL))
            .text_color(tokens.dim);
        if !has_signal(frame) {
            stats = stats
                .child(voice_dot(false, 1.0, &tokens))
                .child("Waiting for audio");
        } else if frame.silent {
            stats = stats
                .child(voice_dot(false, 1.0, &tokens))
                .child("Silent input");
        } else {
            let peak_note = frequency_to_note(frame.peak_hz)
                .map(|n| format!(" {n}"))
                .unwrap_or_default();
            let mut words = vec![
                format!("Peak {}{}", format_hertz(frame.peak_hz), peak_note),
                format!("Voice {:.0}%", unit(frame.vad_probability) * 100.0),
                format!("FFT {} · {:.0} µs", frame.fft_size, frame.dsp_us),
            ];
            if let Some(features) = &frame.features {
                words.push(format!(
                    "Centroid {}",
                    format_hertz(features.centroid_hertz)
                ));
                words.push(format!("{:.1} dB RMS", features.rms_db));
            }
            stats = stats
                .child(voice_dot(frame.vad_active, 1.0, &tokens))
                .children(words);
        }
        if let Some([fx, fy]) = self.hover_pos
            && let Some(hz) = sample_axis_hz(&frame.axis_hz, fx)
        {
            let note = frequency_to_note(hz).unwrap_or_default();
            let level = format_cursor_level(frame, 1.0 - fy);
            let readout = if note.is_empty() {
                format!("{} · {level}", format_hertz(hz))
            } else {
                format!("{} · {note} · {level}", format_hertz(hz))
            };
            stats = stats.child(
                div()
                    .debug_selector(|| "fft-hover-readout".to_owned())
                    .flex_none()
                    .px(px(space::S))
                    .py(px(1.0))
                    .bg(tokens.panel)
                    .border_1()
                    .border_color(tokens.accent.alpha(0.6))
                    .rounded(px(tokens.radius))
                    .text_color(tokens.text)
                    .child(readout),
            );
        }

        div()
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .gap(px(space::M))
            .child(stats)
            .child(status_pill(
                "fft-vad-toggle",
                "VAD",
                vad_dot,
                self.vad_enabled,
                &tokens,
                vad_action,
            ))
            .child(status_pill(
                "fft-rnnoise-toggle",
                "RNNoise",
                rn_dot,
                self.rnnoise_enabled,
                &tokens,
                rn_action,
            ))
            .child(text_button(
                "fft-pause",
                pause_label,
                pause_tone,
                1.0,
                &tokens,
                Some(pause_action),
            ))
            .child(text_button(
                "fft-reset-peak",
                "Reset peak",
                tokens.accent,
                1.0,
                &tokens,
                Some(reset_action),
            ))
    }

    /// The spectrum and, over it, the visible draggable threshold pill & hover cursor layer.
    fn spectrum(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let tokens = self.tokens;
        let mono = self.faces.mono.clone();
        let (reader, plot) = (Rc::clone(&self.reader), Rc::clone(&self.plot));
        let frozen = self.frozen_frame.clone();
        let opts = PlotPaintOptions {
            style: self.style,
            show_grid: self.show_grid,
            threshold: self.threshold,
            is_dragging: self.is_dragging,
            hover_pos: self.hover_pos,
            peak_hz: self.peak_marker_hz,
            peak_unit: self.peak_marker_unit,
            suppress_peak_caps: self.peaks_reset_seq == Some(self.last_seq),
        };
        let picture = canvas(
            move |bounds: Bounds<Pixels>, _: &mut Window, _: &mut App| {
                plot.set(Some(Area::of(bounds)));
            },
            move |bounds: Bounds<Pixels>, (), window: &mut Window, cx: &mut App| {
                let reader = reader.borrow();
                let frame = frozen.as_ref().unwrap_or_else(|| reader.peek());
                window.with_content_mask(Some(ContentMask { bounds }), |window| {
                    let area = Area::of(bounds);
                    if opts.show_grid {
                        paint_grid(area, frame, &tokens, window, cx);
                    }
                    paint_spectrum(area, frame, &opts, &tokens, window, cx);
                    paint_peak_marker(area, frame, &opts, &tokens, window, cx);
                    paint_threshold(
                        area,
                        frame,
                        opts.threshold,
                        opts.is_dragging,
                        &tokens,
                        window,
                    );
                    paint_hover_cursor(area, frame, opts.hover_pos, &tokens, window, cx);
                });
            },
        )
        .size_full();
        let vad_reader = self.reader.borrow();
        let vad_frame = self
            .frozen_frame
            .as_ref()
            .unwrap_or_else(|| vad_reader.peek());
        let is_lit = vad_frame.vad_active
            || (vad_frame.active && unit(vad_frame.vad_probability) >= self.threshold);
        let pill_tone = match (self.is_dragging, is_lit) {
            (true, _) => tokens.text,
            (false, true) => tokens.ok,
            (false, false) => tokens.dim,
        };
        let pill_label = format!("VAD {:.2}", self.threshold);
        let grip = div()
            .id("fft-vad-line")
            .debug_selector(|| "fft-vad-line".to_owned())
            .absolute()
            .left_0()
            .right_0()
            .top(relative(1.0 - self.threshold))
            .mt(px(-GRIP_HEIGHT * 0.5))
            .h(px(GRIP_HEIGHT))
            .flex()
            .flex_row()
            .items_center()
            .justify_end()
            .pr(px(8.0))
            .cursor_row_resize()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_grab))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_release))
            .child(
                div()
                    .debug_selector(|| "fft-vad-pill".to_owned())
                    .flex_none()
                    .px(px(space::S))
                    .py(px(1.0))
                    .bg(tokens.panel)
                    .border_1()
                    .border_color(pill_tone)
                    .rounded(px(tokens.radius))
                    .font_family(mono)
                    .text_size(px(text_size::MICRO))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(pill_tone)
                    .child(pill_label),
            );
        let status_overlay = {
            let text = if !has_signal(vad_frame) {
                Some("Waiting for audio")
            } else if vad_frame.silent {
                Some("Silent input")
            } else if self.is_paused {
                Some("Paused")
            } else {
                None
            };
            text.map(|label| {
                div()
                    .absolute()
                    .top(px(space::S))
                    .right(px(8.0))
                    .px(px(space::S))
                    .py(px(1.0))
                    .bg(tokens.panel.alpha(0.85))
                    .border_1()
                    .border_color(tokens.hairline)
                    .rounded(px(tokens.radius))
                    .text_size(px(text_size::MICRO))
                    .text_color(tokens.dim)
                    .child(label)
            })
        };
        drop(vad_reader);
        // While the line is held, the window's own listeners follow the pointer wherever it goes.
        let follower = self.is_dragging.then(|| {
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
            .id("fft-plot-surface")
            .flex_1()
            .min_h(px(96.0))
            .on_mouse_move(cx.listener(Self::on_plot_hover))
            .on_mouse_exit(cx.listener(Self::on_plot_leave))
            .child(picture)
            .children(status_overlay)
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
        let styles: Vec<Stateful<Div>> = STYLES
            .iter()
            .enumerate()
            .map(|(index, &(style, label))| {
                chip(
                    ("fft-style", index),
                    format!("fft-style-{index}"),
                    label,
                    style == self.style,
                    tokens,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.set_style(style, cx);
                }))
            })
            .collect();
        let grid_chip = chip(
            "fft-grid",
            "fft-grid".to_owned(),
            "Grid",
            self.show_grid,
            tokens,
        )
        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
            this.set_show_grid(!this.show_grid, cx);
        }));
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
            .child(chip_strip("Style", tokens, styles))
            .child(grid_chip)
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
            .child(self.readout(cx))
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

fn paint_label(text: &str, at: [f32; 2], color: Rgba, window: &mut Window, cx: &mut App) {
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

fn paint_spectrum(
    area: Area,
    frame: &FftFrame,
    opts: &PlotPaintOptions,
    tokens: &ThemeTokens,
    window: &mut Window,
    _cx: &mut App,
) {
    if !area.is_visible() || !has_signal(frame) {
        return;
    }
    match opts.style {
        SpectrumStyle::Bars => {
            let columns = column_count(area.w, frame.units.len());
            let pitch = area.w / columns as f32;
            let gap = if pitch > 3.0 { 1.0 } else { 0.0 };
            for x in 0..columns {
                let value = column_max(&frame.units, x, columns);
                let left = area.x + x as f32 * pitch;
                let height = value * area.h;
                let column = Area {
                    x: left,
                    y: area.bottom() - height,
                    w: (pitch - gap).max(1.0),
                    h: height,
                };
                paint_rect(window, column, tokens.accent.alpha(0.32 + 0.60 * value));
            }
        }
        SpectrumStyle::Line | SpectrumStyle::Area => {
            let fill_area = opts.style == SpectrumStyle::Area;
            paint_smooth_curve(
                window,
                area,
                &frame.units,
                area.bottom(),
                1.0,
                area.h,
                fill_area,
                tokens.accent,
                1.0,
                true,
            );
        }
    }
    if !opts.suppress_peak_caps && !frame.peak_hold.is_empty() {
        let columns = column_count(area.w, frame.peak_hold.len());
        let pitch = area.w / columns as f32;
        let held_color = tokens.text.alpha(0.7);
        for x in 0..columns {
            let held = column_max(&frame.peak_hold, x, columns) * area.h;
            if held > 0.0 {
                let cap = Area {
                    x: area.x + x as f32 * pitch,
                    y: area.bottom() - held,
                    w: pitch,
                    h: 1.0,
                };
                paint_rect(window, cap, held_color);
            }
        }
    }
}

/// Draws the decaying peak-frequency marker and note label directly on the spectrum.
fn paint_peak_marker(
    area: Area,
    frame: &FftFrame,
    opts: &PlotPaintOptions,
    tokens: &ThemeTokens,
    window: &mut Window,
    cx: &mut App,
) {
    if !area.is_visible() || opts.peak_hz <= 0.0 || opts.peak_unit <= 0.0 {
        return;
    }
    let Some(along) = axis_fraction(&frame.axis_hz, opts.peak_hz) else {
        return;
    };
    let x = area.x + along * area.w;
    let y = area.bottom() - unit(opts.peak_unit) * area.h;
    paint_rect(
        window,
        Area {
            x: x - 2.5,
            y: y - 2.5,
            w: 5.0,
            h: 5.0,
        },
        tokens.highlight,
    );
    let label = match frequency_to_note(opts.peak_hz) {
        Some(note) => format!("{} {note}", format_hertz(opts.peak_hz)),
        None => format_hertz(opts.peak_hz),
    };
    let label_x = (x + 5.0).min((area.x + area.w - 72.0).max(area.x + 4.0));
    let label_y = (y - 12.0).max(area.y + 2.0);
    paint_label(&label, [label_x, label_y], tokens.highlight, window, cx);
}

/// Draws the dashed hover crosshair and Hz/note/dB hint inside the spectrum plot.
fn paint_hover_cursor(
    area: Area,
    frame: &FftFrame,
    hover_pos: Option<[f32; 2]>,
    tokens: &ThemeTokens,
    window: &mut Window,
    cx: &mut App,
) {
    let Some([fx, fy]) = hover_pos else {
        return;
    };
    if !area.is_visible() {
        return;
    }
    let x = area.x + fx * area.w;
    let y = area.y + fy * area.h;
    let line = tokens.text.alpha(0.32);
    paint_rect(window, Area { x, w: 1.0, ..area }, line);
    paint_rect(window, Area { y, h: 1.0, ..area }, line);
    if let Some(hz) = sample_axis_hz(&frame.axis_hz, fx) {
        let level = format_cursor_level(frame, 1.0 - fy);
        let label = match frequency_to_note(hz) {
            Some(note) => format!("{} · {note} · {level}", format_hertz(hz)),
            None => format!("{} · {level}", format_hertz(hz)),
        };
        let label_x = (x + 6.0).min((area.x + area.w - 130.0).max(area.x + 4.0));
        let label_y = (y - 14.0).max(area.y + 2.0);
        paint_label(&label, [label_x, label_y], tokens.text, window, cx);
    }
}

/// The dashed threshold line, lit while speech is above it, and the voice probability at the right
/// edge.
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
    const DASH_ON: f32 = 6.0;
    const DASH_STEP: f32 = 10.0;
    let mut x = area.x;
    let end = area.x + area.w;
    while x < end {
        let w = DASH_ON.min(end - x);
        paint_rect(window, Area { x, y, w, h: 1.0 }, color);
        x += DASH_STEP;
    }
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

    #[test]
    fn frequency_maps_to_nearest_musical_note() {
        assert_eq!(frequency_to_note(440.0).as_deref(), Some("A4"));
        assert_eq!(frequency_to_note(261.63).as_deref(), Some("C4"));
        assert_eq!(frequency_to_note(880.0).as_deref(), Some("A5"));
        assert_eq!(frequency_to_note(0.0), None);
        assert_eq!(frequency_to_note(-440.0), None);
        assert_eq!(frequency_to_note(f32::NAN), None);
        assert_eq!(frequency_to_note(f32::INFINITY), None);
    }

    #[test]
    fn all_seven_fft_scales_are_exposed_with_mel_at_index_two() {
        assert_eq!(SCALES.len(), 7);
        assert_eq!(SCALES[0].0, FftScale::Log);
        assert_eq!(SCALES[1].0, FftScale::Linear);
        assert_eq!(SCALES[2].0, FftScale::Mel);
        assert_eq!(SCALES[3].0, FftScale::Bark);
        assert_eq!(SCALES[4].0, FftScale::Erb);
        assert_eq!(SCALES[5].0, FftScale::Chroma);
        assert_eq!(SCALES[6].0, FftScale::Melog);
    }
}
