//! The miniature analyser: linear spectrum, waveform and Circular FFT, painted straight from a
//! [`ScopeFrame`].
//!
//! Everything is drawn with GPU-accelerated vector paths and quads with bounded scratch storage:
//! bins are pooled (or Catmull-Rom interpolated when fewer bins than columns) on the fly, linear
//! `Line`/`Area` spectra and Circular FFT rings use smooth cubic Bézier `PathBuilder` paths with
//! gradient fills and soft outer glow, and radial bars use round-capped vector strokes instead of
//! beaded square stamps.
//!
//! The pure geometry is separate from the painting so it is tested without a window.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use fs_audio::scope::circular_angle_at;
use fs_audio::{ScopeFrame, SpectrumStyle, TripleBufferReader};
use fs_settings::OverlayScopeSettings;
use gpui_kit::{
    App, Bounds, ContentMask, IntoElement, LineCap, LineJoin, PathBuilder, PathStyle, Pixels, Rgba,
    StrokeOptions, Styled, Window, canvas, fill, linear_color_stop, linear_gradient, point, px,
    size,
};

use crate::theme::{ThemeTokens, mix};

/// Most stamps one circular figure paints (retained for API compatibility).
pub const MAX_STAMPS: usize = 8_000;
/// Maximum vertices sampled for a smooth vector spectrum path (fits on the stack).
const MAX_PATH_POINTS: usize = 256;
/// Gap between two views of the block, logical pixels.
const VIEW_GAP: f32 = 6.0;
/// Opacity of the trace before the first frame.
const IDLE_ALPHA: f32 = 0.35;
/// Height of a peak-hold cap, logical pixels.
const PEAK_CAP: f32 = 1.5;
/// How much of the ring's radius the inner waveform spans.
const INNER_WAVE_SPAN: f32 = 0.85;

/// The scope reader, shared between a view and its `'static` paint closures.
pub type ScopeReader = Rc<RefCell<TripleBufferReader<ScopeFrame>>>;

/// Wraps the consumer half of a scope buffer for use by the views on the UI thread.
#[must_use]
pub fn share_scope_reader(reader: TripleBufferReader<ScopeFrame>) -> ScopeReader {
    Rc::new(RefCell::new(reader))
}

/// Pulls the newest frame and says whether its `seq` differs from `last_seq`, which it updates.
///
/// The comparison is against the caller's own number, not the buffer's dirty flag, so two views can
/// share one reader and a re-published frame never causes a repaint.
pub fn poll_scope(reader: &ScopeReader, last_seq: &mut u64) -> bool {
    let seq = reader.borrow_mut().read().seq;
    if seq == *last_seq {
        return false;
    }
    *last_seq = seq;
    true
}

/// One of the scope's pictures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScopeMode {
    #[default]
    Linear,
    Wave,
    Circular,
}

impl ScopeMode {
    pub const ALL: [Self; 3] = [Self::Linear, Self::Wave, Self::Circular];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Wave => "Wave",
            Self::Circular => "Circular",
        }
    }
}

/// Which pictures are painted, and how large.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayScopeConfig {
    pub show_spectrum: bool,
    pub show_wave: bool,
    pub show_circular: bool,
    /// The circular figure fills the whole bounds behind the other views instead of taking a slot.
    /// A card draws it as a layer of its own, see [`Self::background_layer`].
    pub circular_background: bool,
    /// The waveform runs inside the ring; its own view is then hidden.
    pub wave_inside_circular: bool,
    /// Logical size of the spectrum view.
    pub spectrum_size: [f32; 2],
    /// Logical size of the waveform view.
    pub wave_size: [f32; 2],
    /// Logical side of the circular view.
    pub circular_size: f32,
    /// Smallest peak the waveform gain is computed from, so silence is not blown up.
    pub wave_gain_floor: f32,
    pub wave_signal_scale: f32,
    /// Accessibility text scale the sizes are multiplied by.
    pub scale: f32,
    /// Overall strength, `0.0..=1.0`.
    pub opacity: f32,
    /// The views share the whole bounds instead of keeping their logical sizes.
    pub fills: bool,
    /// Disables soft outer glow passes when accessibility reduced motion is active.
    pub reduced_motion: bool,
}

impl Default for OverlayScopeConfig {
    fn default() -> Self {
        Self::from_settings(&OverlayScopeSettings::default())
    }
}

impl OverlayScopeConfig {
    /// The block the user configured for the overlay.
    #[must_use]
    pub fn from_settings(settings: &OverlayScopeSettings) -> Self {
        let settings = settings.clone().normalized();
        let scaled = |percent: u32| {
            let factor = percent as f32 / 100.0;
            [
                settings.view_width as f32 * factor,
                settings.view_height as f32 * factor,
            ]
        };
        Self {
            show_spectrum: settings.show_spectrum,
            show_wave: settings.show_wave,
            show_circular: settings.show_circular,
            circular_background: settings.circular_background,
            wave_inside_circular: settings.wave_inside_circular,
            spectrum_size: scaled(settings.spectrum_scale),
            wave_size: scaled(settings.wave_scale),
            circular_size: settings.circular_size as f32,
            wave_gain_floor: settings.wave_gain_floor,
            wave_signal_scale: settings.wave_signal_scale,
            scale: 1.0,
            opacity: 1.0,
            fills: false,
            reduced_motion: false,
        }
    }

    /// One picture over the whole bounds.
    #[must_use]
    pub fn single(mode: ScopeMode, settings: &OverlayScopeSettings) -> Self {
        Self {
            show_spectrum: mode == ScopeMode::Linear,
            show_wave: mode == ScopeMode::Wave,
            show_circular: mode == ScopeMode::Circular,
            circular_background: false,
            wave_inside_circular: mode == ScopeMode::Circular,
            fills: true,
            ..Self::from_settings(settings)
        }
    }

    /// The ring alone, for a layer behind a whole card; `None` unless it is the background.
    #[must_use]
    pub fn background_layer(&self) -> Option<Self> {
        (self.show_circular && self.circular_background).then_some(Self {
            show_spectrum: false,
            show_wave: false,
            ..*self
        })
    }

    /// What is left for the block once [`Self::background_layer`] is drawn elsewhere.
    #[must_use]
    pub fn without_background(&self) -> Self {
        Self {
            show_circular: self.show_circular && !self.circular_background,
            ..*self
        }
    }

    /// Whether the ring has the waveform inside it, whatever the waveform's own view does.
    fn has_inner_wave(&self) -> bool {
        self.show_circular && self.wave_inside_circular
    }

    /// Whether the waveform has a view of its own.
    #[must_use]
    pub fn has_wave_view(&self) -> bool {
        self.show_wave
            && !(self.wave_inside_circular && self.show_circular && !self.circular_background)
    }

    /// Logical size of the block, scale included; zero when nothing is shown.
    #[must_use]
    pub fn block_size(&self) -> [f32; 2] {
        let mut width = 0.0_f32;
        let mut height = 0.0_f32;
        for (_, [w, h]) in self.sizes().into_iter().flatten() {
            width += if width > 0.0 { w + VIEW_GAP } else { w };
            height = height.max(h);
        }
        [width * self.scale, height * self.scale]
    }

    fn sizes(&self) -> [Option<(ScopeMode, [f32; 2])>; 3] {
        let side = self.circular_size;
        [
            self.show_spectrum
                .then_some((ScopeMode::Linear, self.spectrum_size)),
            self.has_wave_view()
                .then_some((ScopeMode::Wave, self.wave_size)),
            (self.show_circular && !self.circular_background)
                .then_some((ScopeMode::Circular, [side, side])),
        ]
    }

    /// Where each view goes: centred side by side, narrowed together when they do not fit.
    fn layout(&self, area: Area) -> [Option<(ScopeMode, Area)>; 3] {
        let sizes = self.sizes();
        let count = sizes.iter().flatten().count();
        if count == 0 {
            return [None; 3];
        }
        let gaps = VIEW_GAP * self.scale * (count - 1) as f32;
        let room = (area.w - gaps).max(1.0);
        let wanted: f32 = sizes.iter().flatten().map(|(_, size)| size[0]).sum();
        let wanted = (wanted * self.scale).max(1.0);
        let fit = if self.fills {
            room / wanted
        } else {
            (room / wanted).min(1.0)
        };
        let mut x = area.x + ((room - wanted * fit) * 0.5).max(0.0);
        sizes.map(|view| {
            let (mode, [w, h]) = view?;
            let w = w * self.scale * fit;
            let h = if self.fills {
                area.h
            } else {
                (h * self.scale).min(area.h)
            };
            let placed = Area {
                x,
                y: area.y + (area.h - h) * 0.5,
                w,
                h,
            };
            x += w + VIEW_GAP * self.scale;
            Some((mode, placed))
        })
    }
}

/* ───────────────────────── Pure geometry ───────────────────────── */

/// A rectangle in logical window pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Area {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) w: f32,
    pub(crate) h: f32,
}

impl Area {
    pub(crate) fn of(bounds: Bounds<Pixels>) -> Self {
        Self {
            x: f32::from(bounds.origin.x),
            y: f32::from(bounds.origin.y),
            w: f32::from(bounds.size.width),
            h: f32::from(bounds.size.height),
        }
    }

    pub(crate) fn is_visible(&self) -> bool {
        self.w >= 1.0 && self.h >= 1.0
    }

    pub(crate) fn bottom(&self) -> f32 {
        self.y + self.h
    }

    fn centre(&self) -> [f32; 2] {
        [self.x + self.w * 0.5, self.y + self.h * 0.5]
    }
}

/// `value` as a display unit: `0.0..=1.0`, with anything non-finite reading as silence.
pub(crate) fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Columns a view of `width` pixels pools `len` values into.
#[must_use]
pub fn column_count(width: f32, len: usize) -> usize {
    (width.floor() as usize).max(1).min(len)
}

/// The values column `x` of `columns` owns: never empty while `len > 0` and `x < columns`.
pub(crate) fn column_range(len: usize, x: usize, columns: usize) -> Range<usize> {
    let start = ((x * len) / columns).min(len.saturating_sub(1));
    let end = (((x + 1) * len) / columns).max(start + 1).min(len);
    start..end
}

/// The loudest display unit of column `x`, so a narrow partial is never dropped.
#[must_use]
pub fn column_max(values: &[f32], x: usize, columns: usize) -> f32 {
    if values.is_empty() || columns == 0 {
        return 0.0;
    }
    values[column_range(values.len(), x, columns)]
        .iter()
        .fold(0.0, |max, &value| unit(value).max(max))
}

/// The `(min, max)` of the waveform in column `x`, over every sample the column owns. With one
/// sample both are that sample, and the painter joins neighbours into a line.
#[must_use]
pub fn wave_column(samples: &[f32], x: usize, columns: usize) -> (f32, f32) {
    if samples.is_empty() || columns == 0 {
        return (0.0, 0.0);
    }
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let range = column_range(samples.len(), x, columns);
    let first = finite(samples[range.start]);
    samples[range].iter().fold((first, first), |(lo, hi), &v| {
        let v = finite(v);
        (lo.min(v), hi.max(v))
    })
}

/// Pixels per unit of amplitude so that a peak of `ceiling` reaches `half_height`.
#[must_use]
pub fn wave_gain(half_height: f32, ceiling: f32, floor: f32, signal_scale: f32) -> f32 {
    let finite_or = |value: f32, other: f32| if value.is_finite() { value } else { other };
    let floor = finite_or(floor, 0.0).max(1e-4);
    let ceiling = finite_or(ceiling, 0.0).max(floor);
    half_height.max(0.0) / ceiling * finite_or(signal_scale, 1.0).max(0.0)
}

/// Stroke width of one of `points` spokes around a ring of `radius`: its share of the
/// circumference less a pixel of gap.
#[must_use]
pub fn spoke_stroke(radius: f32, points: usize) -> f32 {
    if points == 0 {
        return 1.0;
    }
    (std::f32::consts::TAU * radius / points as f32 - 1.0).max(1.0)
}

/// Point `k` of `points` at `distance` from `centre`.
///
/// The angle is [`circular_angle_at`]: a full turn whose seam straddles 3 o'clock, so points `k`
/// and `points − 1 − k` mirror each other about the horizontal axis.
#[must_use]
pub fn ring_point(centre: [f32; 2], k: usize, points: usize, distance: f32) -> [f32; 2] {
    let (sin, cos) = circular_angle_at(k, points).sin_cos();
    [centre[0] + distance * cos, centre[1] + distance * sin]
}

/// Ring radius for a figure that swings by `radius · (1 ± c)`, `c ≤ 1`, inside `area`.
fn block_radius(area: Area) -> f32 {
    ((area.w.min(area.h) * 0.5 - 1.0) * 0.5).max(1.0)
}

/// Ring radius of the background figure, which may swing past its bounds and is clipped there.
fn background_radius(area: Area) -> f32 {
    (area.w.min(area.h) * 0.5 - 2.0).max(1.0)
}

/* ───────────────────────── Painting ───────────────────────── */

/// Fills a rectangle; one without a finite, positive size is skipped.
pub(crate) fn paint_rect(window: &mut Window, area: Area, color: Rgba) {
    let is_sound = area.x.is_finite() && area.y.is_finite() && area.w > 0.0 && area.h > 0.0;
    if is_sound && area.w.is_finite() && area.h.is_finite() {
        window.paint_quad(fill(
            Bounds::new(point(px(area.x), px(area.y)), size(px(area.w), px(area.h))),
            color,
        ));
    }
}

/// Smooth Catmull-Rom interpolation across `values` at normalised `t` (`0.0..=1.0`).
///
/// Used when there are fewer FFT bins than horizontal columns so curves stay smooth instead of
/// stair-stepping. Always returns a finite value in `0.0..=1.0`.
#[must_use]
pub(crate) fn sample_interpolated(values: &[f32], t: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    if values.len() == 1 {
        return unit(values[0]);
    }
    let t = unit(t);
    let last = values.len() - 1;
    let pos = t * last as f32;
    let i = (pos.floor() as usize).min(last);
    let f = (pos - i as f32).clamp(0.0, 1.0);
    let p0 = unit(values[i.saturating_sub(1)]);
    let p1 = unit(values[i]);
    let p2 = unit(values[(i + 1).min(last)]);
    let p3 = unit(values[(i + 2).min(last)]);
    let f2 = f * f;
    let f3 = f2 * f;
    let v = 0.5
        * ((2.0 * p1)
            + (-p0 + p2) * f
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3);
    unit(v)
}

/// Builds a `PathBuilder` configured for smooth round-capped, round-joined strokes.
fn round_stroke(width: f32) -> PathBuilder {
    PathBuilder::stroke(px(width)).with_style(PathStyle::Stroke(StrokeOptions {
        line_width: width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        miter_limit: 4.0,
    }))
}

/// Paints a smooth cubic Bézier spectrum curve (and optional vertical gradient fill & outer glow)
/// shared by both the miniature overlay scope and the Live FFT analyser.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_smooth_curve(
    window: &mut Window,
    area: Area,
    values: &[f32],
    base: f32,
    direction: f32,
    reach: f32,
    fill_area: bool,
    color: Rgba,
    opacity: f32,
    glow: bool,
) {
    if values.is_empty() || !area.is_visible() {
        return;
    }
    let count = (area.w.floor() as usize).clamp(2, MAX_PATH_POINTS);
    let mut pts = [[0.0_f32; 2]; MAX_PATH_POINTS];
    let upsample = values.len() < count;
    for (i, slot) in pts.iter_mut().enumerate().take(count) {
        let t = i as f32 / (count - 1) as f32;
        let v = if upsample {
            sample_interpolated(values, t)
        } else {
            column_max(values, i, count)
        };
        *slot = [area.x + t * area.w, base - direction * v * reach];
    }
    let (min_y, max_y) = if direction >= 0.0 {
        (base - reach, base)
    } else {
        (base, base + reach)
    };
    let append_curve = |builder: &mut PathBuilder| {
        for i in 0..count - 1 {
            let p0 = pts[i.saturating_sub(1)];
            let p1 = pts[i];
            let p2 = pts[i + 1];
            let p3 = pts[(i + 2).min(count - 1)];
            let c1x = p1[0] + (p2[0] - p0[0]) / 6.0;
            let c1y = (p1[1] + (p2[1] - p0[1]) / 6.0).clamp(min_y, max_y);
            let c2x = p2[0] - (p3[0] - p1[0]) / 6.0;
            let c2y = (p2[1] - (p3[1] - p1[1]) / 6.0).clamp(min_y, max_y);
            builder.cubic_bezier_to(
                point(px(p2[0]), px(p2[1])),
                point(px(c1x), px(c1y)),
                point(px(c2x), px(c2y)),
            );
        }
    };

    if fill_area {
        let mut filler = PathBuilder::fill();
        filler.move_to(point(px(pts[0][0]), px(base)));
        filler.line_to(point(px(pts[0][0]), px(pts[0][1])));
        append_curve(&mut filler);
        filler.line_to(point(px(pts[count - 1][0]), px(base)));
        filler.close();
        if let Ok(path) = filler.build() {
            let angle = if direction >= 0.0 { 180.0 } else { 0.0 };
            let gradient = linear_gradient(
                angle,
                linear_color_stop(color.alpha(0.36 * opacity), 0.0),
                linear_color_stop(color.alpha(0.02 * opacity), 1.0),
            );
            window.paint_path(path, gradient);
        }
    }

    if glow {
        let mut halo = round_stroke(3.6);
        halo.move_to(point(px(pts[0][0]), px(pts[0][1])));
        append_curve(&mut halo);
        if let Ok(path) = halo.build() {
            window.paint_path(path, color.alpha(0.20 * opacity));
        }
    }

    let mut stroke = round_stroke(1.5);
    stroke.move_to(point(px(pts[0][0]), px(pts[0][1])));
    append_curve(&mut stroke);
    if let Ok(path) = stroke.build() {
        window.paint_path(path, color.alpha(opacity));
    }
}

/// Paints the configured views of `frame` into `bounds`. Call it from a canvas paint closure.
pub fn paint_overlay_scope(
    bounds: Bounds<Pixels>,
    frame: &ScopeFrame,
    config: &OverlayScopeConfig,
    tokens: &ThemeTokens,
    window: &mut Window,
) {
    let area = Area::of(bounds);
    if !area.is_visible() || unit(config.opacity) <= 0.0 {
        return;
    }
    let pen = Pen {
        color: tokens.voice(frame.vad_active),
        ground: tokens.ground,
        opacity: unit(config.opacity),
        has_signal: frame.active && frame.seq > 0,
        glow: !config.reduced_motion,
    };
    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        if config.show_circular && config.circular_background {
            paint_circular(area, background_radius(area), frame, config, pen, window);
        }
        for (mode, view) in config.layout(area).into_iter().flatten() {
            match mode {
                ScopeMode::Linear => paint_spectrum(view, frame, pen, window),
                ScopeMode::Wave => paint_wave(view, frame, config, pen, window),
                ScopeMode::Circular => {
                    paint_circular(view, block_radius(view), frame, config, pen, window);
                }
            }
        }
    });
}

/// What a picture is drawn with.
#[derive(Clone, Copy)]
struct Pen {
    color: Rgba,
    ground: Rgba,
    opacity: f32,
    has_signal: bool,
    glow: bool,
}

impl Pen {
    /// See-through, for marks that never overlap themselves.
    fn sheer(self, alpha: f32) -> Rgba {
        self.color.alpha(alpha * self.opacity)
    }

    /// Solid, for strokes whose stamps do.
    fn solid(self, strength: f32) -> Rgba {
        mix(self.ground, self.color, strength * self.opacity)
    }
}

fn paint_spectrum(area: Area, frame: &ScopeFrame, pen: Pen, window: &mut Window) {
    let is_mirrored = frame.spectrum_mirror;
    // Where a unit of 0 stands, and how far a unit of 1 reaches from there.
    let (base, reach) = if is_mirrored {
        (area.y + area.h * 0.5, (area.h * 0.5 - 1.0).max(1.0))
    } else {
        (area.bottom() - 1.0, (area.h - 2.0).max(1.0))
    };
    let strip = |x: f32, top: f32, w: f32, h: f32| Area { x, y: top, w, h };
    if !pen.has_signal || frame.bins.is_empty() {
        paint_rect(
            window,
            strip(area.x, base, area.w, 1.0),
            pen.sheer(IDLE_ALPHA),
        );
        return;
    }
    match frame.spectrum_style {
        SpectrumStyle::Bars => {
            let columns = column_count(area.w, frame.bins.len());
            let pitch = area.w / columns as f32;
            for x in 0..columns {
                let value = column_max(&frame.bins, x, columns);
                let height = value * reach;
                let left = area.x + x as f32 * pitch;
                let gap = if pitch > 3.0 { 1.0 } else { 0.0 };
                let (top, tall) = if is_mirrored {
                    (base - height, height * 2.0)
                } else {
                    (base - height, height)
                };
                paint_rect(
                    window,
                    strip(left, top, pitch - gap, tall.max(1.0)),
                    pen.sheer(0.35 + 0.65 * value),
                );
            }
        }
        SpectrumStyle::Line | SpectrumStyle::Area => {
            let fill_area = frame.spectrum_style == SpectrumStyle::Area;
            paint_smooth_curve(
                window,
                area,
                &frame.bins,
                base,
                1.0,
                reach,
                fill_area,
                pen.color,
                pen.opacity,
                pen.glow,
            );
            if is_mirrored {
                paint_smooth_curve(
                    window,
                    area,
                    &frame.bins,
                    base,
                    -1.0,
                    reach,
                    fill_area,
                    pen.color,
                    pen.opacity,
                    pen.glow,
                );
            }
        }
    }
    if frame.show_peak_hold && !frame.peak_hold.is_empty() {
        let columns = column_count(area.w, frame.peak_hold.len());
        let pitch = area.w / columns as f32;
        for x in 0..columns {
            let held = column_max(&frame.peak_hold, x, columns) * reach;
            if held > 0.0 {
                let left = area.x + x as f32 * pitch;
                paint_rect(
                    window,
                    strip(left, base - held, pitch, PEAK_CAP),
                    pen.sheer(0.7),
                );
                if is_mirrored {
                    paint_rect(
                        window,
                        strip(left, base + held - PEAK_CAP, pitch, PEAK_CAP),
                        pen.sheer(0.7),
                    );
                }
            }
        }
    }
}

fn paint_wave(
    area: Area,
    frame: &ScopeFrame,
    config: &OverlayScopeConfig,
    pen: Pen,
    window: &mut Window,
) {
    let half = (area.h * 0.5 - 1.0).max(1.0);
    let hairline = Area {
        y: area.y + area.h * 0.5 - 0.5,
        h: 1.0,
        ..area
    };
    if !pen.has_signal || (frame.wave.is_empty() && frame.wave_env_max.is_empty()) {
        paint_rect(window, hairline, pen.sheer(IDLE_ALPHA));
        return;
    }
    paint_rect(window, hairline, pen.sheer(0.22));
    let gain = wave_gain(
        half,
        frame.wave_ceiling,
        config.wave_gain_floor,
        config.wave_signal_scale,
    );
    paint_wave_columns(area, frame, gain, half, pen.sheer(1.0), window);
}

/// The waveform as joined upright columns around the middle of `area`, held to `half` pixels.
fn paint_wave_columns(
    area: Area,
    frame: &ScopeFrame,
    gain: f32,
    half: f32,
    color: Rgba,
    window: &mut Window,
) {
    let columns = (area.w.floor() as usize).max(1);
    let middle = area.y + area.h * 0.5;
    let pitch = area.w / columns as f32;
    let mut previous: Option<(f32, f32)> = None;
    for x in 0..columns {
        let (lo, hi) = if frame.wave.is_empty() {
            let (lo, _) = wave_column(&frame.wave_env_min, x, columns);
            let (_, hi) = wave_column(&frame.wave_env_max, x, columns);
            (lo, hi)
        } else {
            wave_column(&frame.wave, x, columns)
        };
        let top = middle - (hi * gain).clamp(-half, half);
        let bottom = middle - (lo * gain).clamp(-half, half);
        // Reach the neighbour, so a steep slope has no holes.
        let (joined_top, joined_bottom) = match previous {
            Some((last_top, last_bottom)) => (top.min(last_bottom), bottom.max(last_top)),
            None => (top, bottom),
        };
        paint_rect(
            window,
            Area {
                x: area.x + x as f32 * pitch,
                y: joined_top,
                w: pitch,
                h: (joined_bottom - joined_top).max(1.0),
            },
            color,
        );
        previous = Some((top, bottom));
    }
}

fn paint_circular(
    area: Area,
    radius: f32,
    frame: &ScopeFrame,
    config: &OverlayScopeConfig,
    pen: Pen,
    window: &mut Window,
) {
    let centre = area.centre();
    let signal = &frame.circular_radial;
    let points = signal.len();
    if !pen.has_signal || points == 0 {
        const IDLE_POINTS: usize = 48;
        let ring = Ring {
            centre,
            radius,
            direction: 0.0,
        };
        ring.paint(
            &[0.0; IDLE_POINTS],
            pen.solid(IDLE_ALPHA),
            1.25,
            None,
            None,
            window,
        );
        return;
    }
    if frame.circular_bars {
        // Bucket radial spokes into 4 intensity bands so each band paints as one smooth
        // round-capped path with zero beaded stamps.
        let stroke = spoke_stroke(radius, points);
        const BUCKETS: usize = 4;
        let mut builders = [
            round_stroke(stroke),
            round_stroke(stroke),
            round_stroke(stroke),
            round_stroke(stroke),
        ];
        let mut non_empty = [false; BUCKETS];
        for (k, &value) in signal.iter().enumerate() {
            let value = unit(value);
            if value <= 0.0 {
                continue;
            }
            let bucket = ((value * BUCKETS as f32).floor() as usize).min(BUCKETS - 1);
            let inner = ring_point(centre, k, points, radius * (1.0 - value));
            let outer = ring_point(centre, k, points, radius * (1.0 + value));
            builders[bucket].move_to(point(px(inner[0]), px(inner[1])));
            builders[bucket].line_to(point(px(outer[0]), px(outer[1])));
            non_empty[bucket] = true;
        }
        for (bucket, builder) in builders.into_iter().enumerate() {
            if !non_empty[bucket] {
                continue;
            }
            let strength = 0.35 + 0.65 * ((bucket + 1) as f32 / BUCKETS as f32);
            if let Ok(path) = builder.build() {
                window.paint_path(path, pen.solid(strength));
            }
        }
    } else {
        let ring = |direction: f32| Ring {
            centre,
            radius,
            direction,
        };
        if frame.circular_show_inner {
            ring(-1.0).paint(signal, pen.solid(0.55), 1.25, None, None, window);
        }
        let glow_color = pen.glow.then_some(pen.color.alpha(0.20 * pen.opacity));
        let fill_color = Some(pen.color.alpha(0.08 * pen.opacity));
        ring(1.0).paint(signal, pen.solid(1.0), 1.5, fill_color, glow_color, window);
    }
    if config.has_inner_wave() && !frame.wave.is_empty() {
        let span = radius * INNER_WAVE_SPAN;
        let peak = frame
            .wave
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f32, |peak, v| peak.max(v.abs()));
        let gain = wave_gain(span, peak, config.wave_gain_floor, config.wave_signal_scale);
        let inside = Area {
            x: centre[0] - span,
            y: centre[1] - span,
            w: span * 2.0,
            h: span * 2.0,
        };
        paint_wave_columns(inside, frame, gain, span, pen.sheer(0.85), window);
    }
}

/// A closed smooth outline at `radius · (1 + direction · c)` built via periodic Catmull-Rom
/// cubic Bézier interpolation so the 3 o'clock seam is continuous.
struct Ring {
    centre: [f32; 2],
    radius: f32,
    direction: f32,
}

impl Ring {
    fn paint(
        &self,
        signal: &[f32],
        stroke_color: Rgba,
        width: f32,
        fill_color: Option<Rgba>,
        glow_color: Option<Rgba>,
        window: &mut Window,
    ) {
        let points = signal.len();
        if points < 3 {
            return;
        }
        let at = |k: usize| {
            let idx = k % points;
            let distance = self.radius * (1.0 + self.direction * unit(signal[idx]));
            ring_point(self.centre, idx, points, distance)
        };
        let append_loop = |builder: &mut PathBuilder| {
            let start = at(0);
            builder.move_to(point(px(start[0]), px(start[1])));
            for k in 0..points {
                let p0 = at((k + points - 1) % points);
                let p1 = at(k);
                let p2 = at((k + 1) % points);
                let p3 = at((k + 2) % points);
                let c1 = [p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0];
                let c2 = [p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0];
                builder.cubic_bezier_to(
                    point(px(p2[0]), px(p2[1])),
                    point(px(c1[0]), px(c1[1])),
                    point(px(c2[0]), px(c2[1])),
                );
            }
            builder.close();
        };

        if let Some(fill) = fill_color {
            let mut filler = PathBuilder::fill();
            append_loop(&mut filler);
            if let Ok(path) = filler.build() {
                window.paint_path(path, fill);
            }
        }
        if let Some(glow) = glow_color {
            let mut halo = round_stroke(width + 2.2);
            append_loop(&mut halo);
            if let Ok(path) = halo.build() {
                window.paint_path(path, glow);
            }
        }
        let mut stroke = round_stroke(width);
        append_loop(&mut stroke);
        if let Ok(path) = stroke.build() {
            window.paint_path(path, stroke_color);
        }
    }
}

/// A canvas that paints the newest frame of `reader`. Size it with the usual style methods.
pub fn overlay_scope(
    reader: ScopeReader,
    config: OverlayScopeConfig,
    tokens: ThemeTokens,
) -> impl IntoElement + Styled {
    canvas(
        |_, _: &mut Window, _: &mut App| {},
        move |bounds: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
            paint_overlay_scope(bounds, reader.borrow().peek(), &config, &tokens, window);
        },
    )
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use fs_audio::scope::{
        circular_point_count, circular_signal_at, max_per_column, wave_envelope,
    };

    use super::*;

    const AREA: Area = Area {
        x: 10.0,
        y: 20.0,
        w: 120.0,
        h: 40.0,
    };

    fn radial(pooled: &[f32]) -> Vec<f32> {
        (0..circular_point_count(pooled.len()))
            .map(|k| circular_signal_at(k, pooled))
            .collect()
    }

    #[test]
    fn the_ring_is_one_full_turn_with_its_seam_at_three_o_clock() {
        for bins in [48, 12] {
            let points = circular_point_count(bins);
            assert_eq!(points, 2 * bins);
            let step = TAU / points as f32;
            assert!((circular_angle_at(0, points) - step / 2.0).abs() < 1e-6);
            assert!((circular_angle_at(points - 1, points) - (TAU - step / 2.0)).abs() < 1e-5);
            for k in 1..points {
                let turned = circular_angle_at(k, points) - circular_angle_at(k - 1, points);
                assert!((turned - step).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn the_signal_is_the_cross_sum_and_repeats_after_half_a_turn() {
        let n = 48;
        let pooled: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin().abs()).collect();
        let signal = radial(&pooled);
        for k in 0..2 * n {
            let (a, b) = if k < n {
                (pooled[k], pooled[n - 1 - k])
            } else {
                (pooled[2 * n - 1 - k], pooled[k - n])
            };
            assert!((signal[k] - (a + b) * 0.5).abs() < 1e-6);
            assert!(
                (signal[k] - signal[2 * n - 1 - k]).abs() < 1e-6,
                "palindrome"
            );
            assert!(
                (signal[k] - signal[(k + n) % (2 * n)]).abs() < 1e-6,
                "period"
            );
        }
    }

    #[test]
    fn a_single_peak_lights_four_mirrored_spokes() {
        let mut pooled = [0.0; 48];
        pooled[7] = 1.0;
        let signal = radial(&pooled);
        let lit: Vec<usize> = (0..96).filter(|&k| signal[k] > 0.0).collect();
        assert_eq!(lit, [7, 40, 55, 88]);
        let centre = [100.0, 50.0];
        for k in lit {
            let reach = 20.0 * (1.0 + signal[k]);
            let [x, y] = ring_point(centre, k, 96, reach);
            let [mirror_x, mirror_y] = ring_point(centre, 95 - k, 96, reach);
            assert!((x - mirror_x).abs() < 1e-3);
            assert!((y - centre[1] + (mirror_y - centre[1])).abs() < 1e-3);
        }
    }

    #[test]
    fn the_figure_at_full_swing_stays_in_its_block() {
        let area = Area { w: 64.0, ..AREA };
        let outermost = block_radius(area) * 2.0;
        assert!(outermost <= area.h * 0.5);
        assert!(spoke_stroke(15.5, 96) >= 1.0);
        assert_eq!(spoke_stroke(15.5, 0), 1.0);
    }

    #[test]
    fn a_waveform_column_is_the_engines_envelope() {
        let samples = [
            0.1, -0.2, 0.3, 0.0, 0.9, -0.5, 0.2, 0.1, 0.05, -0.75, -0.1, 0.0,
        ];
        let columns: Vec<(f32, f32)> = (0..3).map(|x| wave_column(&samples, x, 3)).collect();
        assert_eq!(columns, [(-0.2, 0.3), (-0.5, 0.9), (-0.75, 0.05)]);

        let long: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.031).sin()).collect();
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        for count in [48, 100, 2048] {
            wave_envelope(&long, count, &mut lo, &mut hi);
            for x in 0..count {
                assert_eq!(wave_column(&long, x, count), (lo[x], hi[x]));
            }
        }
    }

    #[test]
    fn a_spike_is_in_exactly_one_column() {
        let mut samples = vec![0.0; 100];
        samples[41] = 1.0;
        let hits = (0..7)
            .filter(|&x| wave_column(&samples, x, 7).1 > 0.5)
            .count();
        assert_eq!(hits, 1);
    }

    #[test]
    fn no_sample_is_skipped_between_one_and_two_a_column() {
        for spike in 0..100 {
            let mut samples = vec![0.0; 100];
            samples[spike] = 1.0;
            let hits = (0..70)
                .filter(|&x| wave_column(&samples, x, 70).1 > 0.5)
                .count();
            assert_eq!(hits, 1, "sample {spike}");
        }
        // Fewer samples than columns: each column repeats the one it falls on.
        assert_eq!(wave_column(&[0.25, -0.5], 3, 4), (-0.5, -0.5));
    }

    #[test]
    fn pooled_columns_are_the_engines() {
        let bins: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.17).sin().abs()).collect();
        let mut pooled = Vec::new();
        for columns in [1, 48, 333, 1000] {
            max_per_column(&bins, columns, &mut pooled);
            for (x, want) in pooled.iter().enumerate() {
                assert_eq!(column_max(&bins, x, columns), *want);
            }
        }
    }

    #[test]
    fn nan_empty_and_degenerate_input_read_as_silence() {
        let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -3.0];
        assert_eq!(column_max(&bad, 0, 1), 0.0);
        assert_eq!(column_max(&[], 0, 4), 0.0);
        assert_eq!(column_max(&[0.5], 0, 0), 0.0);
        assert_eq!(wave_column(&bad[..3], 0, 1), (0.0, 0.0));
        assert_eq!(wave_column(&[], 0, 4), (0.0, 0.0));
        assert_eq!(column_count(f32::NAN, 9), 1);
        assert_eq!(column_count(-5.0, 9), 1);
        assert_eq!(column_count(50.0, 0), 0);
        assert!(wave_gain(10.0, f32::NAN, f32::NAN, f32::NAN).is_finite());
        assert!(wave_gain(10.0, 0.0, 0.0, 1.0).is_finite());
        let [x, y] = ring_point([1.0, 2.0], 0, 0, 5.0);
        assert!(x.is_finite() && y.is_finite());
    }

    #[test]
    fn views_sit_side_by_side_and_narrow_to_fit() {
        let config = OverlayScopeConfig {
            show_circular: true,
            ..OverlayScopeConfig::default()
        };
        let wide = Area { w: 400.0, ..AREA };
        for area in [wide, AREA] {
            let views: Vec<Area> = config
                .layout(area)
                .into_iter()
                .flatten()
                .map(|(_, view)| view)
                .collect();
            assert_eq!(views.len(), 3);
            for pair in views.windows(2) {
                assert!(pair[0].x + pair[0].w <= pair[1].x);
            }
            assert!(views[0].x >= area.x - 1e-3);
            assert!(views[2].x + views[2].w <= area.x + area.w + 1e-3);
            assert!(views.iter().all(|view| view.h <= area.h));
        }
    }

    #[test]
    fn one_mode_fills_its_bounds() {
        let settings = OverlayScopeSettings::default();
        for mode in ScopeMode::ALL {
            let config = OverlayScopeConfig::single(mode, &settings);
            let views: Vec<(ScopeMode, Area)> = config.layout(AREA).into_iter().flatten().collect();
            assert_eq!(views.len(), 1);
            assert_eq!(views[0].0, mode);
            assert!((views[0].1.w - AREA.w).abs() < 1e-3);
            assert_eq!(views[0].1.h, AREA.h);
        }
    }

    #[test]
    fn the_block_hides_the_wave_that_runs_in_the_ring() {
        let mut settings = OverlayScopeSettings {
            show_circular: true,
            wave_inside_circular: true,
            ..OverlayScopeSettings::default()
        };
        let config = OverlayScopeConfig::from_settings(&settings);
        assert!(!config.has_wave_view());
        assert_eq!(config.block_size(), [48.0 + 6.0 + 64.0, 64.0]);
        settings.circular_background = true;
        assert!(OverlayScopeConfig::from_settings(&settings).has_wave_view());
        let none = OverlayScopeConfig {
            show_spectrum: false,
            show_wave: false,
            show_circular: false,
            ..config
        };
        assert_eq!(none.block_size(), [0.0, 0.0]);
        assert_eq!(none.layout(AREA), [None; 3]);
    }

    #[test]
    fn the_background_ring_is_a_layer_of_its_own() {
        let mut settings = OverlayScopeSettings {
            show_circular: true,
            circular_background: true,
            ..OverlayScopeSettings::default()
        };
        let config = OverlayScopeConfig::from_settings(&settings);
        let layer = config.background_layer().unwrap();
        assert!(layer.show_circular && layer.circular_background);
        assert_eq!(layer.layout(AREA), [None; 3], "the ring and nothing else");
        let block = config.without_background();
        assert!(!block.show_circular);
        assert!(block.background_layer().is_none());
        assert_eq!(block.block_size(), config.block_size());

        settings.circular_background = false;
        let config = OverlayScopeConfig::from_settings(&settings);
        assert!(config.background_layer().is_none());
        assert_eq!(config.without_background(), config);
    }

    #[test]
    fn the_inner_wave_does_not_need_the_wave_view() {
        let settings = OverlayScopeSettings::default();
        for mode in ScopeMode::ALL {
            let config = OverlayScopeConfig::single(mode, &settings);
            assert_eq!(config.has_inner_wave(), mode == ScopeMode::Circular);
        }
        let mut config = OverlayScopeConfig {
            show_wave: false,
            show_circular: true,
            wave_inside_circular: true,
            ..OverlayScopeConfig::default()
        };
        assert!(config.has_inner_wave());
        config.wave_inside_circular = false;
        assert!(!config.has_inner_wave());
    }

    #[test]
    fn a_poll_answers_to_seq_alone() {
        let (mut writer, reader) = fs_audio::TripleBuffer::<ScopeFrame>::with_default();
        let reader = share_scope_reader(reader);
        let (mut first, mut second) = (0, 0);
        assert!(!poll_scope(&reader, &mut first));
        writer.write(|frame| frame.seq = 1);
        assert!(poll_scope(&reader, &mut first));
        assert!(!poll_scope(&reader, &mut first));
        // Another view on the same reader still sees it once.
        assert!(poll_scope(&reader, &mut second));
        writer.write(|frame| frame.seq = 1);
        assert!(!poll_scope(&reader, &mut first));
        writer.write(|frame| frame.seq = 2);
        assert!(poll_scope(&reader, &mut first));
    }

    #[test]
    fn smooth_interpolation_preserves_endpoints_and_handles_degenerate_slices() {
        assert_eq!(sample_interpolated(&[], 0.5), 0.0);
        assert_eq!(sample_interpolated(&[0.6], 0.3), 0.6);
        let values = [0.0, 0.5, 1.0, 0.25];
        assert!((sample_interpolated(&values, 0.0) - 0.0).abs() < 1e-5);
        assert!((sample_interpolated(&values, 1.0) - 0.25).abs() < 1e-5);
        let mid = sample_interpolated(&values, 0.5);
        assert!(mid.is_finite() && (0.0..=1.0).contains(&mid));
        assert!((sample_interpolated(&[f32::NAN, 0.8], 0.5) - 0.4).abs() < 1e-6);
    }
}
