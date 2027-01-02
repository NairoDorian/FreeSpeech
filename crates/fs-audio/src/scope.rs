//! Unified real-time scope & Live FFT engine powering both the OverlayScope (linear spectrum,
//! waveform envelope, and **Circular FFT** A+B cross-sum radial bars / dual rings / inner wave)
//! and the full Live FFT Audio Viewer (warped/raw bins, axis Hz, peak hold, spectral features,
//! VAD threshold overlay, and waterfall row).
//!
//! Both consumers read from lock-free [`TripleBuffer`](crate::triple_buffer::TripleBuffer) slots
//! populated from the exact same [`SpectrumAnalyzer`] pass so the OverlayScope and Live FFT Viewer
//! stay bit-for-bit synchronized with zero steady-state heap allocations.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::biquad::{BiquadEq, ShelfEqParams};
use crate::spectrum::{
    Ballistics, Features, Level, SpectrumAnalyzer, SpectrumConfig, SpectrumError, SpectrumInfo,
    Weighting,
};
use crate::triple_buffer::TripleBufferWriter;

/// Reference frame period (30 Hz) used to express display decays in per-millisecond units.
pub const REFERENCE_FRAME_MS: f32 = 1000.0 / 30.0;
/// Peak-hold decay rate per millisecond in normalized `0.0..=1.0` display units.
pub const PEAK_HOLD_DECAY_PER_MS: f32 = 0.0045 / REFERENCE_FRAME_MS;
/// Linear-mode auto-range ceiling decay factor per 30 Hz reference frame.
pub const CEILING_DECAY_PER_FRAME: f32 = 0.995;
/// Waveform auto-gain ceiling decay factor per frame.
pub const WAVE_CEILING_DECAY: f32 = 0.97;
/// Maximum gap (ms) applied in a single display decay step so stalls never wipe the trace.
const MAX_DECAY_STEP_MS: f32 = 1000.0;

/// Process-wide, so a consumer caching an axis by its version never takes one engine's (or one
/// sample rate's) axis for another's.
static NEXT_AXIS_VERSION: AtomicU32 = AtomicU32::new(1);

fn next_axis_version() -> u32 {
    NEXT_AXIS_VERSION.fetch_add(1, Ordering::Relaxed)
}

/// Linear spectrum visual style drawn by OverlayScope.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectrumStyle {
    Bars,
    Line,
    #[default]
    Area,
}

/// Simplified level mode metadata carried by published scope frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeLevelMode {
    Linear,
    #[default]
    Db,
    DbNormalized,
}

impl From<Level> for ScopeLevelMode {
    fn from(level: Level) -> Self {
        match level {
            Level::Linear => Self::Linear,
            Level::Db { .. } => Self::Db,
            Level::DbNormalized { .. } => Self::DbNormalized,
        }
    }
}

/// Visual & geometry settings for [`ScopeEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScopeConfig {
    /// Linear spectrum drawing style (`bars`, `line`, `area`).
    pub spectrum_style: SpectrumStyle,
    /// Mirror linear spectrum vertically around center baseline.
    pub spectrum_mirror: bool,
    /// Enable decaying peak-hold markers.
    pub peak_hold: bool,
    /// Multiplicative display gain for linear spectrum units (clamped to `0..=1`).
    pub spectrum_signal_scale: f32,
    /// Rolling waveform window length in samples.
    pub wave_samples: usize,
    /// Raised-cosine edge taper length on each end of the waveform window.
    pub wave_taper_samples: usize,
    /// Number of horizontal columns for precomputed min/max waveform envelope.
    pub wave_envelope_columns: usize,
    /// Auto-gain floor for the waveform ceiling so silence is not amplified.
    pub wave_gain_floor: f32,
    /// Display multiplier for waveform vertical amplitude.
    pub wave_signal_scale: f32,
    /// Number of pooled radial display bins for Circular FFT (points around ring = `2 * circular_bins`).
    pub circular_bins: usize,
    /// Gate threshold in `0.0..=0.9` applied before Circular FFT gain.
    pub circular_floor: f32,
    /// Fixed gain multiplier applied to gated Circular FFT bins.
    pub circular_gain: f32,
    /// Intensity multiplier for Circular FFT radial excursion.
    pub circular_signal_scale: f32,
    /// Draw radial bars vs dual outer/inner rings.
    pub circular_bars: bool,
    /// Show the inner (`1 - C`) ring in ring mode.
    pub circular_show_inner: bool,
    /// Trace the waveform inside the circular ring instead of standalone.
    pub wave_inside_circular: bool,
    /// Optional RBJ high/low shelf EQ applied statefully during ingest.
    pub eq: ShelfEqParams,
}

impl Default for ScopeConfig {
    fn default() -> Self {
        Self {
            spectrum_style: SpectrumStyle::Area,
            spectrum_mirror: true,
            peak_hold: false,
            spectrum_signal_scale: 1.0,
            wave_samples: 4096,
            wave_taper_samples: 512,
            wave_envelope_columns: 128,
            wave_gain_floor: 0.02,
            wave_signal_scale: 1.0,
            circular_bins: 48,
            circular_floor: 0.15,
            circular_gain: 2.0,
            circular_signal_scale: 1.0,
            circular_bars: true,
            circular_show_inner: true,
            wave_inside_circular: false,
            eq: ShelfEqParams::default(),
        }
    }
}

/// OverlayScope frame delivered lock-free through [`TripleBuffer<ScopeFrame>`](crate::triple_buffer::TripleBuffer).
#[derive(Clone, Debug, Default)]
pub struct ScopeFrame {
    /// Monotonic frame sequence number (0 = idle/uninitialized).
    pub seq: u64,
    /// Producer timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Whether an active capture/analysis session produced this frame.
    pub active: bool,
    /// Whether the analysed window was digital silence.
    pub silent: bool,
    /// Current VAD speech-active flag.
    pub vad_active: bool,
    /// Latest VAD speech probability in `0.0..=1.0`.
    pub vad_probability: f32,
    /// Sample rate of the analysed signal, Hz.
    pub sample_rate: u32,
    /// Active level scaling mode.
    pub level_mode: ScopeLevelMode,
    /// Display dynamic range in dB.
    pub db_range: f32,
    /// Magnitude of a full-scale sine under active window normalization.
    pub full_scale_ref: f32,
    /// Linear spectrum drawing style.
    pub spectrum_style: SpectrumStyle,
    /// Whether linear spectrum is vertically mirrored.
    pub spectrum_mirror: bool,
    /// Whether peak-hold markers are enabled.
    pub show_peak_hold: bool,
    /// Linear spectrum normalized display units (`0.0..=1.0`), already signal-scaled.
    pub bins: Vec<f32>,
    /// Decaying per-bin peak-hold markers (`0.0..=1.0`), already signal-scaled.
    pub peak_hold: Vec<f32>,
    /// Tapered rolling waveform samples (used for inner circular wave and high-res polylines).
    pub wave: Vec<f32>,
    /// Precomputed per-column minimum waveform envelope.
    pub wave_env_min: Vec<f32>,
    /// Precomputed per-column maximum waveform envelope.
    pub wave_env_max: Vec<f32>,
    /// Decaying auto-gain ceiling for the standalone waveform view.
    pub wave_ceiling: f32,
    /// Peak-pooled, floor-gated, gain-scaled Circular FFT radial bins (`0.0..=1.0`).
    pub circular_pooled: Vec<f32>,
    /// A+B cross-summed circular signal `C[k] = (A[k] + B[k]) / 2` (`2 * circular_bins` points),
    /// mirror-symmetric about the horizontal axis with seam at 3 o'clock.
    pub circular_radial: Vec<f32>,
    /// Outer circular ring radii (`1.0 + scaled_C[k]`), length `2 * circular_bins`.
    pub circular_outer_ring: Vec<f32>,
    /// Inner circular ring radii (`1.0 - scaled_C[k]`), length `2 * circular_bins`.
    pub circular_inner_ring: Vec<f32>,
    /// Draw radial bars (`true`) vs dual rings (`false`).
    pub circular_bars: bool,
    /// Show inner ring when `circular_bars` is `false`.
    pub circular_show_inner: bool,
    /// Render waveform inside the circular ring.
    pub wave_inside_circular: bool,
}

impl ScopeFrame {
    /// Pre-allocates all internal vectors to match `bins_cap` and `config` so steady-state
    /// publishes allocate zero heap memory.
    #[must_use]
    pub fn with_capacity(bins_cap: usize, config: &ScopeConfig) -> Self {
        let circ_bins = config.circular_bins.max(1);
        let circ_pts = circular_point_count(circ_bins);
        let wave_len = config.wave_samples.max(1);
        let env_cols = config.wave_envelope_columns.max(1);
        Self {
            bins: Vec::with_capacity(bins_cap),
            peak_hold: Vec::with_capacity(bins_cap),
            wave: Vec::with_capacity(wave_len),
            wave_env_min: Vec::with_capacity(env_cols),
            wave_env_max: Vec::with_capacity(env_cols),
            wave_ceiling: config.wave_gain_floor,
            circular_pooled: Vec::with_capacity(circ_bins),
            circular_radial: Vec::with_capacity(circ_pts),
            circular_outer_ring: Vec::with_capacity(circ_pts),
            circular_inner_ring: Vec::with_capacity(circ_pts),
            ..Self::default()
        }
    }
}

/// Full Live FFT Audio Viewer frame delivered lock-free through
/// [`TripleBuffer<FftFrame>`](crate::triple_buffer::TripleBuffer).
#[derive(Clone, Debug, Default)]
pub struct FftFrame {
    /// Monotonic frame sequence number (0 = idle/uninitialized).
    pub seq: u64,
    /// Producer timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Whether an active analysis session produced this frame.
    pub active: bool,
    /// Whether the analysed window was digital silence.
    pub silent: bool,
    /// Sample rate of the analysed signal, Hz.
    pub sample_rate: u32,
    /// Active FFT size in samples.
    pub fft_size: usize,
    /// Active analysis window length in samples.
    pub window_samples: usize,
    /// Monotonic version bumped whenever `axis_hz` changes.
    pub axis_version: u32,
    /// Active level scaling mode.
    pub level_mode: ScopeLevelMode,
    /// Display dynamic range in dB.
    pub db_range: f32,
    /// Frequency (Hz) of each warped output bin.
    pub axis_hz: Vec<f32>,
    /// Warped spectrum bins in configured level units (linear, dB, or normalized dB).
    pub bins: Vec<f32>,
    /// Normalized `0.0..=1.0` display units matching `ScopeFrame::bins` (unscaled).
    pub units: Vec<f32>,
    /// Raw pre-warp linear FFT magnitudes of the first layer group.
    pub raw_bins: Vec<f32>,
    /// Decaying per-bin peak hold in `0.0..=1.0` units.
    pub peak_hold: Vec<f32>,
    /// Quantized `0..=255` intensity row for GPU waterfall spectrogram scrolling.
    pub waterfall_row: Vec<u8>,
    /// Frequency of the frame's loudest bin, Hz.
    pub peak_hz: f32,
    /// Value of the frame's loudest bin before dB conversion.
    pub peak_value: f32,
    /// Optional single-pass spectral features (centroid, rolloff, flatness, flux, RMS, 3 bands).
    pub features: Option<Features>,
    /// Current VAD speech-active flag.
    pub vad_active: bool,
    /// Latest VAD speech probability in `0.0..=1.0`.
    pub vad_probability: f32,
    /// Active VAD entry threshold (`0.0..=1.0`) for rendering the draggable VAD line overlay.
    pub vad_threshold: f32,
    /// Wall-clock DSP processing duration of this frame in microseconds.
    pub dsp_us: f32,
}

impl FftFrame {
    /// Pre-allocates all internal vectors for an analyzer with `bins_cap` output bins and
    /// `raw_bins_cap` raw FFT bins so steady-state publishes allocate zero heap memory.
    #[must_use]
    pub fn with_capacity(bins_cap: usize, raw_bins_cap: usize) -> Self {
        Self {
            axis_hz: Vec::with_capacity(bins_cap),
            bins: Vec::with_capacity(bins_cap),
            units: Vec::with_capacity(bins_cap),
            raw_bins: Vec::with_capacity(raw_bins_cap),
            peak_hold: Vec::with_capacity(bins_cap),
            waterfall_row: Vec::with_capacity(bins_cap),
            ..Self::default()
        }
    }
}

/* ───────────────────────── Pure Scope / Circular Math ───────────────────────── */

/// Raised-cosine ramps of `ramp` samples at both ends of a `len`-sample window, `0.0` at the
/// first and last sample and `1.0` in between.
#[must_use]
pub fn taper_table(len: usize, ramp: usize) -> Vec<f32> {
    let ramp = ramp.min(len / 2);
    (0..len)
        .map(|i| {
            let edge = i.min(len.saturating_sub(1 + i));
            if ramp == 0 || edge >= ramp {
                1.0
            } else {
                let x = edge as f64 / ramp as f64;
                (0.5 * (1.0 - (std::f64::consts::PI * x).cos())) as f32
            }
        })
        .collect()
}

/// Number of points around the circular spectrum ring (`2 * display_bins`).
#[must_use]
pub const fn circular_point_count(display_bins: usize) -> usize {
    display_bins * 2
}

/// Ring angle (radians) of point `k` of `points`: full `2π` sweep rotated 90° so the seam
/// straddles 3 o'clock and the figure is mirror-symmetric about the horizontal axis.
#[must_use]
pub fn circular_angle_at(k: usize, points: usize) -> f32 {
    if points == 0 {
        return 0.0;
    }
    ((k as f32 + 0.5) / points as f32) * std::f32::consts::TAU
}

/// Circular FFT A+B cross-sum input signal at point `k`:
/// `A = [s, rev(s)]`, `B = [rev(s), s]`, `C = (A + B) / 2`.
#[must_use]
pub fn circular_signal_at(k: usize, pooled_bins: &[f32]) -> f32 {
    let n = pooled_bins.len();
    if n == 0 {
        return 0.0;
    }
    let j = if k < n { k } else { k - n };
    let j = j.min(n - 1);
    0.5 * (pooled_bins[j] + pooled_bins[n - 1 - j])
}

/// Maps one output bin value to normalized `0.0..=1.0` display units.
#[inline]
#[must_use]
pub fn value_to_unit(value: f32, mode: ScopeLevelMode, db_range: f32, linear_ceiling: f32) -> f32 {
    match mode {
        ScopeLevelMode::Db => {
            if db_range > 0.0 {
                ((value + db_range) / db_range).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        ScopeLevelMode::DbNormalized => value.clamp(0.0, 1.0),
        ScopeLevelMode::Linear => {
            if linear_ceiling > 0.0 {
                (value / linear_ceiling).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

/// Reduces `bins` into `columns` values by taking the maximum of each bucket, writing into `out`
/// without allocating (when `out` already has capacity `>= columns`).
pub fn max_per_column(bins: &[f32], columns: usize, out: &mut Vec<f32>) {
    out.clear();
    let n = bins.len();
    if n == 0 || columns == 0 {
        return;
    }
    for x in 0..columns {
        let start = (x * n) / columns;
        let end = (((x + 1) * n) / columns).max(start + 1).min(n);
        let mut max = f32::NEG_INFINITY;
        for &v in &bins[start..end] {
            if v > max {
                max = v;
            }
        }
        out.push(if max.is_finite() { max } else { 0.0 });
    }
}

/// Computes per-column `(min, max)` waveform envelope of `samples` across `columns` buckets into
/// `out_min` and `out_max` (reusing their capacities) and returns the largest `|sample|`.
pub fn wave_envelope(
    samples: &[f32],
    columns: usize,
    out_min: &mut Vec<f32>,
    out_max: &mut Vec<f32>,
) -> f32 {
    out_min.clear();
    out_max.clear();
    let n = samples.len();
    if n == 0 || columns == 0 {
        return 0.0;
    }
    let mut peak = 0.0_f32;
    for x in 0..columns {
        let start = ((x * n) / columns).min(n - 1);
        let end = (((x + 1) * n) / columns).max(start + 1).min(n);
        let mut lo = samples[start];
        let mut hi = lo;
        for &v in &samples[start + 1..end] {
            if v < lo {
                lo = v;
            } else if v > hi {
                hi = v;
            }
        }
        out_min.push(lo);
        out_max.push(hi);
        let abs_max = hi.max(-lo);
        if abs_max > peak {
            peak = abs_max;
        }
    }
    peak
}

/// Decays the linear-mode auto-range ceiling over `dt_ms` toward `frame_max`.
#[inline]
#[must_use]
pub fn decay_ceiling(ceiling: f32, frame_max: f32, dt_ms: f32) -> f32 {
    let dt = dt_ms.clamp(0.0, MAX_DECAY_STEP_MS);
    let decayed = ceiling * CEILING_DECAY_PER_FRAME.powf(dt / REFERENCE_FRAME_MS);
    frame_max.max(decayed).max(1e-6)
}

/* ───────────────────────── Rolling Rings ───────────────────────── */

/// Rolling window of the most recent waveform samples, snapshotted oldest-first with edge taper.
pub struct WaveRing {
    buf: Vec<f32>,
    pos: usize,
    taper: Vec<f32>,
}

impl WaveRing {
    /// Creates a ring holding `len` samples with raised-cosine end ramps of `ramp` samples.
    #[must_use]
    pub fn new(len: usize, ramp: usize) -> Self {
        let len = len.max(1);
        Self {
            buf: vec![0.0; len],
            pos: 0,
            taper: taper_table(len, ramp),
        }
    }

    /// Length of the rolling window in samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Always `false` because the ring holds at least 1 sample.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Appends `samples`, keeping only the newest `self.len()` samples. Zero allocations.
    pub fn push(&mut self, samples: &[f32]) {
        let len = self.buf.len();
        let samples = if samples.len() > len {
            &samples[samples.len() - len..]
        } else {
            samples
        };
        let first = (len - self.pos).min(samples.len());
        self.buf[self.pos..self.pos + first].copy_from_slice(&samples[..first]);
        let rest = samples.len() - first;
        if rest > 0 {
            self.buf[..rest].copy_from_slice(&samples[first..]);
        }
        self.pos = (self.pos + samples.len()) % len;
    }

    /// Writes the window in time order (oldest first) with the edge taper applied into `out`.
    /// Allocates nothing when `out.capacity() >= self.len()`.
    pub fn snapshot(&self, out: &mut Vec<f32>) {
        out.clear();
        let (tail, head) = (&self.buf[self.pos..], &self.buf[..self.pos]);
        let mut idx = 0;
        for &s in tail {
            out.push(s * self.taper[idx]);
            idx += 1;
        }
        for &s in head {
            out.push(s * self.taper[idx]);
            idx += 1;
        }
    }

    /// Clears all buffered samples to zero without deallocating.
    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }
}

/// Fixed-capacity sample FIFO that linearizes into a caller-provided scratch buffer without
/// allocating.
pub struct SampleFifo {
    data: Vec<f32>,
    pos: usize,
    filled: usize,
}

impl SampleFifo {
    /// Creates an empty zero-filled FIFO holding `capacity` samples.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            data: vec![0.0; capacity],
            pos: 0,
            filled: 0,
        }
    }

    /// Capacity of the FIFO in samples.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Appends `samples` into the circular buffer. Zero allocations.
    pub fn push(&mut self, samples: &[f32]) {
        let cap = self.data.len();
        let count = samples.len();
        if count == 0 {
            return;
        }
        if count >= cap {
            self.data.copy_from_slice(&samples[count - cap..]);
            self.pos = 0;
            self.filled = cap;
            return;
        }
        let first = (cap - self.pos).min(count);
        self.data[self.pos..self.pos + first].copy_from_slice(&samples[..first]);
        let rest = count - first;
        if rest > 0 {
            self.data[..rest].copy_from_slice(&samples[first..]);
        }
        self.pos = (self.pos + count) % cap;
        self.filled = (self.filled + count).min(cap);
    }

    /// Copies the newest window (oldest first, right-aligned behind leading zeros while filling)
    /// into `dst` (which must have length `== self.capacity()`). Zero allocations.
    pub fn copy_linearized(&self, dst: &mut [f32]) {
        let cap = self.data.len();
        debug_assert_eq!(dst.len(), cap);
        let zeros = cap - self.filled;
        dst[..zeros].fill(0.0);
        if self.filled == 0 {
            return;
        }
        if self.filled < cap {
            if self.pos >= self.filled {
                dst[zeros..].copy_from_slice(&self.data[self.pos - self.filled..self.pos]);
            } else {
                let first_len = self.filled - self.pos;
                dst[zeros..zeros + first_len].copy_from_slice(&self.data[cap - first_len..]);
                dst[zeros + first_len..].copy_from_slice(&self.data[..self.pos]);
            }
        } else {
            let first_len = cap - self.pos;
            dst[..first_len].copy_from_slice(&self.data[self.pos..]);
            dst[first_len..].copy_from_slice(&self.data[..self.pos]);
        }
    }

    /// Clears all buffered samples to zero without deallocating.
    pub fn clear(&mut self) {
        self.data.fill(0.0);
        self.pos = 0;
        self.filled = 0;
    }
}

/* ───────────────────────── ScopeEngine ───────────────────────── */

/// Unified DSP engine producing synchronized [`ScopeFrame`] (OverlayScope) and [`FftFrame`]
/// (Live FFT Audio Viewer) snapshots from a single [`SpectrumAnalyzer`] + [`BiquadEq`] pipeline.
pub struct ScopeEngine {
    analyzer: SpectrumAnalyzer,
    scope_config: ScopeConfig,
    eq: BiquadEq,
    eq_scratch: Vec<f32>,
    fifo: SampleFifo,
    window_scratch: Vec<f32>,
    wave: WaveRing,
    samples_since_analyze: usize,
    linear_ceiling: f32,
    wave_ceiling: f32,
    units_scratch: Vec<f32>,
    peak_hold_state: Vec<f32>,
    last_timestamp_ms: Option<u64>,
    seq: u64,
    axis_version: u32,
    vad_active: bool,
    vad_probability: f32,
    vad_threshold: f32,
    sample_rate: u32,
}

impl ScopeEngine {
    /// Plans a new [`ScopeEngine`] for `spectrum_config` and `scope_config`.
    ///
    /// # Errors
    /// Propagates [`SpectrumError`] if `spectrum_config` is invalid.
    pub fn new(
        spectrum_config: SpectrumConfig,
        scope_config: ScopeConfig,
    ) -> Result<Self, SpectrumError> {
        let analyzer = SpectrumAnalyzer::new(spectrum_config)?;
        let info = analyzer.info();
        let window_len = info.window_sample_count;
        let bins = info.bins;
        let sample_rate = spectrum_config.sample_rate.round().max(1.0) as u32;
        let mut eq = BiquadEq::new(f64::from(sample_rate));
        let _ = eq.configure(&scope_config.eq);
        Ok(Self {
            analyzer,
            eq,
            eq_scratch: Vec::with_capacity(4096),
            fifo: SampleFifo::new(window_len),
            window_scratch: vec![0.0_f32; window_len],
            wave: WaveRing::new(scope_config.wave_samples, scope_config.wave_taper_samples),
            samples_since_analyze: 0,
            linear_ceiling: 1e-6,
            wave_ceiling: scope_config.wave_gain_floor.max(1e-4),
            units_scratch: vec![0.0_f32; bins],
            peak_hold_state: vec![0.0_f32; bins],
            last_timestamp_ms: None,
            seq: 0,
            axis_version: next_axis_version(),
            vad_active: false,
            vad_probability: 0.0,
            vad_threshold: 0.5,
            sample_rate,
            scope_config,
        })
    }

    /// Creates a pre-allocated [`ScopeFrame`] sized for this engine's plan (zero steady-state
    /// allocations when passed to [`Self::process_into`] or [`TripleBuffer::new`]).
    #[must_use]
    pub fn make_scope_frame(&self) -> ScopeFrame {
        ScopeFrame::with_capacity(self.analyzer.info().bins, &self.scope_config)
    }

    /// Creates a pre-allocated [`FftFrame`] sized for this engine's plan (zero steady-state
    /// allocations when passed to [`Self::process_into`] or [`TripleBuffer::new`]).
    #[must_use]
    pub fn make_fft_frame(&self) -> FftFrame {
        let info = self.analyzer.info();
        FftFrame::with_capacity(info.bins, info.fft_size / 2 + 1)
    }

    /// Diagnostics for the underlying [`SpectrumAnalyzer`].
    #[must_use]
    pub fn spectrum_info(&self) -> &SpectrumInfo {
        self.analyzer.info()
    }

    /// Output axis frequencies in Hz.
    #[must_use]
    pub fn frequencies(&self) -> &[f32] {
        self.analyzer.frequencies()
    }

    /// Current axis version counter.
    #[must_use]
    pub fn axis_version(&self) -> u32 {
        self.axis_version
    }

    /// Updates the VAD overlay telemetry stamped onto subsequent frames. Zero allocations.
    pub fn set_vad_state(&mut self, active: bool, probability: f32, threshold: f32) {
        self.vad_active = active;
        self.vad_probability = probability.clamp(0.0, 1.0);
        self.vad_threshold = threshold.clamp(0.0, 1.0);
    }

    /// Updates the shelving EQ parameters without allocating.
    pub fn set_eq(&mut self, eq: ShelfEqParams) {
        self.scope_config.eq = eq;
        let _ = self.eq.configure(&self.scope_config.eq);
    }

    /// Updates visual/scope settings; rebuilds the waveform ring only when its geometry changes.
    pub fn set_scope_config(&mut self, config: ScopeConfig) {
        let wave_changed = config.wave_samples != self.scope_config.wave_samples
            || config.wave_taper_samples != self.scope_config.wave_taper_samples;
        self.scope_config = config;
        let _ = self.eq.configure(&self.scope_config.eq);
        if wave_changed {
            self.wave = WaveRing::new(config.wave_samples, config.wave_taper_samples);
        }
    }

    /// Live zero-alloc weighting update on the underlying [`SpectrumAnalyzer`].
    pub fn set_weighting(&mut self, weighting: Weighting) {
        self.analyzer.set_weighting(weighting);
    }

    /// Live zero-alloc level update on the underlying [`SpectrumAnalyzer`].
    ///
    /// # Errors
    /// Propagates [`SpectrumError`] if the dB range is invalid.
    pub fn set_level(&mut self, level: Level) -> Result<bool, SpectrumError> {
        let changed = self.analyzer.set_level(level)?;
        if changed {
            self.peak_hold_state.fill(0.0);
            self.linear_ceiling = 1e-6;
        }
        Ok(changed)
    }

    /// Live zero-alloc ballistics update on the underlying [`SpectrumAnalyzer`].
    pub fn set_ballistics(&mut self, ballistics: Option<Ballistics>) {
        self.analyzer.set_ballistics(ballistics);
    }

    /// Live zero-alloc feature band edge update on the underlying [`SpectrumAnalyzer`].
    pub fn set_feature_band_edges_hertz(&mut self, edges_hz: [f32; 2]) {
        self.analyzer.set_feature_band_edges_hertz(edges_hz);
    }

    /// Resets FIFO, waveform ring, EQ states, analyzer ballistics/flux, and peak hold without
    /// freeing any allocations.
    pub fn reset(&mut self) {
        self.fifo.clear();
        self.wave.clear();
        self.eq.reset();
        self.analyzer.reset();
        self.peak_hold_state.fill(0.0);
        self.linear_ceiling = 1e-6;
        self.wave_ceiling = self.scope_config.wave_gain_floor.max(1e-4);
        self.samples_since_analyze = 0;
        self.last_timestamp_ms = None;
    }

    /// Plans the analyzer again for `sample_rate`, keeping the live settings, and drops all audio
    /// and display state of the old rate. Allocates: a rate change is not a steady-state path.
    fn replan(&mut self, sample_rate: u32) {
        let mut config = *self.analyzer.config();
        config.sample_rate = sample_rate as f32;
        let analyzer = match SpectrumAnalyzer::new(config) {
            Ok(analyzer) => analyzer,
            Err(err) => {
                log::warn!("Spectrum re-plan for {sample_rate} Hz failed: {err}");
                return;
            }
        };
        let info = analyzer.info();
        let (window_len, bins) = (info.window_sample_count, info.bins);
        self.analyzer = analyzer;
        self.sample_rate = sample_rate;
        self.eq.set_sample_rate(f64::from(sample_rate));
        self.fifo = SampleFifo::new(window_len);
        self.window_scratch.resize(window_len, 0.0);
        self.units_scratch.resize(bins, 0.0);
        self.peak_hold_state.resize(bins, 0.0);
        self.axis_version = next_axis_version();
        self.reset();
    }

    /// Ingests new mono PCM samples into the stateful EQ, spectrum FIFO, and rolling waveform ring.
    /// The EQ shapes the spectrum only; the waveform shows the unfiltered signal.
    ///
    /// Zero allocations in steady state (when `samples.len() <= eq_scratch.capacity()` or EQ is
    /// disabled). A change of `sample_rate` re-plans the analyzer, which allocates.
    pub fn ingest(&mut self, samples: &[f32], sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        if sample_rate > 0 && sample_rate != self.sample_rate {
            self.replan(sample_rate);
        }
        self.wave.push(samples);
        let eq_active = self.eq.configure(&self.scope_config.eq);
        if eq_active {
            self.eq_scratch.clear();
            self.eq_scratch.extend_from_slice(samples);
            self.eq
                .process_in_place(&mut self.eq_scratch, self.scope_config.eq.amount);
            self.fifo.push(&self.eq_scratch);
        } else {
            self.fifo.push(samples);
        }
        self.samples_since_analyze = self.samples_since_analyze.saturating_add(samples.len());
    }

    /// Runs one spectrum analysis pass and populates `scope_out` and/or `fft_out` in place.
    ///
    /// Allocates zero heap memory once `scope_out` and `fft_out` have been sized via
    /// [`Self::make_scope_frame`] / [`Self::make_fft_frame`].
    pub fn process_into(
        &mut self,
        timestamp_ms: u64,
        scope_out: Option<&mut ScopeFrame>,
        fft_out: Option<&mut FftFrame>,
    ) {
        let started = Instant::now();
        self.fifo.copy_linearized(&mut self.window_scratch);
        let advanced = (self.samples_since_analyze > 0).then_some(self.samples_since_analyze);
        self.samples_since_analyze = 0;

        self.analyzer
            .analyze_advanced(&self.window_scratch, advanced);

        let dt_ms = match self.last_timestamp_ms {
            Some(prev) if timestamp_ms > prev => {
                ((timestamp_ms - prev) as f32).min(MAX_DECAY_STEP_MS)
            }
            Some(_) => 0.0,
            None => REFERENCE_FRAME_MS,
        };
        self.last_timestamp_ms = Some(timestamp_ms);

        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }

        let level = self.analyzer.config().level;
        let level_mode = ScopeLevelMode::from(level);
        let db_range = match level {
            Level::Db { range_db, .. } | Level::DbNormalized { range_db, .. } => range_db,
            Level::Linear => 80.0,
        };
        let output = self.analyzer.output();
        let n = output.len();

        if level_mode == ScopeLevelMode::Linear {
            let mut max_val = 0.0_f32;
            for &v in output {
                if v > max_val {
                    max_val = v;
                }
            }
            self.linear_ceiling = decay_ceiling(self.linear_ceiling, max_val, dt_ms);
        }

        // Convert to shared 0..=1 display units and advance decaying peak hold.
        let peak_fall = PEAK_HOLD_DECAY_PER_MS * dt_ms;
        debug_assert_eq!(self.units_scratch.len(), n);
        debug_assert_eq!(self.peak_hold_state.len(), n);
        for ((&val, unit_slot), held_slot) in output
            .iter()
            .zip(&mut self.units_scratch)
            .zip(&mut self.peak_hold_state)
        {
            let unit = value_to_unit(val, level_mode, db_range, self.linear_ceiling);
            *unit_slot = unit;
            let fallen = (*held_slot - peak_fall).max(0.0);
            *held_slot = if unit > fallen { unit } else { fallen };
        }

        let peak = self.analyzer.peak();
        let silent = peak.value <= 1e-20;
        let full_scale_ref = self.analyzer.full_scale_reference();
        let dsp_us = started.elapsed().as_secs_f32() * 1_000_000.0;

        if let Some(scope) = scope_out {
            let cfg = &self.scope_config;
            scope.seq = self.seq;
            scope.timestamp_ms = timestamp_ms;
            scope.active = true;
            scope.silent = silent;
            scope.vad_active = self.vad_active;
            scope.vad_probability = self.vad_probability;
            scope.sample_rate = self.sample_rate;
            scope.level_mode = level_mode;
            scope.db_range = db_range;
            scope.full_scale_ref = full_scale_ref;
            scope.spectrum_style = cfg.spectrum_style;
            scope.spectrum_mirror = cfg.spectrum_mirror;
            scope.show_peak_hold = cfg.peak_hold;
            scope.circular_bars = cfg.circular_bars;
            scope.circular_show_inner = cfg.circular_show_inner;
            scope.wave_inside_circular = cfg.wave_inside_circular;

            // Linear spectrum bins + peak hold (signal-scaled and clamped to 0..=1).
            let sig_scale = cfg.spectrum_signal_scale;
            scope.bins.clear();
            scope.peak_hold.clear();
            for (&u, &h) in self.units_scratch.iter().zip(&self.peak_hold_state) {
                scope.bins.push((u * sig_scale).clamp(0.0, 1.0));
                scope.peak_hold.push((h * sig_scale).clamp(0.0, 1.0));
            }

            // Rolling waveform snapshot + min/max column envelope + decaying ceiling.
            self.wave.snapshot(&mut scope.wave);
            let wave_peak = wave_envelope(
                &scope.wave,
                cfg.wave_envelope_columns.max(1),
                &mut scope.wave_env_min,
                &mut scope.wave_env_max,
            );
            self.wave_ceiling = wave_peak
                .max(self.wave_ceiling * WAVE_CEILING_DECAY)
                .max(cfg.wave_gain_floor.max(1e-4));
            scope.wave_ceiling = self.wave_ceiling;

            // Circular FFT: peak-pool shared units -> floor gate -> gain -> A+B cross-sum -> rings.
            let circ_bins = cfg.circular_bins.max(1);
            scope.circular_pooled.clear();
            let floor = cfg.circular_floor.clamp(0.0, 0.99);
            let inv_span = 1.0 / (1.0 - floor);
            let bucket = n as f32 / circ_bins as f32;
            for b in 0..circ_bins {
                let i0 = ((b as f32) * bucket).floor() as usize;
                let i1 = (((b + 1) as f32 * bucket).floor() as usize)
                    .max(i0 + 1)
                    .min(n);
                let mut m = 0.0_f32;
                for &u in &self.units_scratch[i0.min(n)..i1] {
                    if u > m {
                        m = u;
                    }
                }
                let gated = if m <= floor {
                    0.0
                } else {
                    (m - floor) * inv_span
                };
                scope
                    .circular_pooled
                    .push((gated * cfg.circular_gain).min(1.0));
            }

            let circ_pts = circular_point_count(circ_bins);
            scope.circular_radial.clear();
            scope.circular_outer_ring.clear();
            scope.circular_inner_ring.clear();
            let circ_scale = cfg.circular_signal_scale;
            for k in 0..circ_pts {
                let c = circular_signal_at(k, &scope.circular_pooled);
                let scaled = (c * circ_scale).clamp(0.0, 1.0);
                scope.circular_radial.push(scaled);
                scope.circular_outer_ring.push(1.0 + scaled);
                scope.circular_inner_ring.push(1.0 - scaled);
            }
        }

        if let Some(fft) = fft_out {
            let info = self.analyzer.info();
            fft.seq = self.seq;
            fft.timestamp_ms = timestamp_ms;
            fft.active = true;
            fft.silent = silent;
            fft.sample_rate = self.sample_rate;
            fft.fft_size = info.fft_size;
            fft.window_samples = info.window_sample_count;
            fft.axis_version = self.axis_version;
            fft.level_mode = level_mode;
            fft.db_range = db_range;

            fft.axis_hz.clear();
            fft.axis_hz.extend_from_slice(self.analyzer.frequencies());
            fft.bins.clear();
            fft.bins.extend_from_slice(output);
            fft.units.clear();
            fft.units.extend_from_slice(&self.units_scratch);
            fft.raw_bins.clear();
            if let Some(raw) = self.analyzer.raw_magnitudes() {
                fft.raw_bins.extend_from_slice(raw);
            }
            fft.peak_hold.clear();
            fft.peak_hold.extend_from_slice(&self.peak_hold_state);
            fft.waterfall_row.clear();
            for &u in &self.units_scratch {
                fft.waterfall_row
                    .push((u.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            fft.peak_hz = self.analyzer.peak_frequency_hertz();
            fft.peak_value = peak.value;
            fft.features = self.analyzer.features().copied();
            fft.vad_active = self.vad_active;
            fft.vad_probability = self.vad_probability;
            fft.vad_threshold = self.vad_threshold;
            fft.dsp_us = dsp_us;
        }
    }

    /// Runs one analysis pass directly into the back slots of `scope_writer` and/or `fft_writer`
    /// and publishes them atomically.
    pub fn publish(
        &mut self,
        timestamp_ms: u64,
        mut scope_writer: Option<&mut TripleBufferWriter<ScopeFrame>>,
        mut fft_writer: Option<&mut TripleBufferWriter<FftFrame>>,
    ) {
        self.process_into(
            timestamp_ms,
            scope_writer
                .as_deref_mut()
                .map(TripleBufferWriter::input_mut),
            fft_writer.as_deref_mut().map(TripleBufferWriter::input_mut),
        );
        if let Some(w) = scope_writer {
            w.publish();
        }
        if let Some(w) = fft_writer {
            w.publish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::{
        Aggregation, Ballistics, DbReference, Interpolation, KaiserBeta, Level, OutputBins, Scale,
        Weighting, WindowKind,
    };
    use crate::triple_buffer::TripleBuffer;

    #[test]
    fn taper_is_zero_at_ends_one_in_middle_and_symmetric() {
        let t = taper_table(4096, 512);
        assert_eq!(t.len(), 4096);
        assert_eq!(t[0], 0.0);
        assert_eq!(t[4095], 0.0);
        assert!((t[512] - 1.0).abs() < 1e-6);
        assert_eq!(t[2048], 1.0);
        for i in 0..512 {
            assert!((t[i] - t[4095 - i]).abs() < 1e-6);
            assert!(t[i] <= t[i + 1] + 1e-6);
        }
    }

    #[test]
    fn wave_ring_keeps_newest_samples_and_applies_taper() {
        let mut ring = WaveRing::new(8, 2);
        ring.push(&[1.0; 8]);
        let mut out = Vec::new();
        ring.snapshot(&mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[7], 0.0);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert_eq!(out[3], 1.0);
    }

    #[test]
    fn circular_ab_cross_sum_is_palindrome_symmetric_about_horizontal_axis() {
        let pooled = [0.1_f32, 0.4, 0.8, 0.2, 0.9, 0.0];
        let pts = circular_point_count(pooled.len());
        assert_eq!(pts, 12);
        for k in 0..pts {
            let mirror = pts - 1 - k;
            let a = circular_signal_at(k, &pooled);
            let b = circular_signal_at(mirror, &pooled);
            assert!(
                (a - b).abs() < 1e-6,
                "asymmetric at k={k} vs mirror={mirror}: {a} vs {b}"
            );
            let th_k = circular_angle_at(k, pts);
            let th_m = circular_angle_at(mirror, pts);
            assert!(((th_k + th_m) - std::f32::consts::TAU).abs() < 1e-5);
        }
    }

    #[test]
    fn a_sample_rate_change_replans_the_axis() {
        let spec_cfg = SpectrumConfig {
            sample_rate: 48_000.0,
            features: true,
            ..SpectrumConfig::default()
        };
        let mut engine = ScopeEngine::new(spec_cfg, ScopeConfig::default()).expect("plan");
        let first_version = engine.axis_version();
        engine.set_weighting(Weighting::A);

        let tone: Vec<f32> = (0..4800)
            .map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / 16_000.0).sin() * 0.5)
            .collect();
        engine.ingest(&tone, 16_000);
        let mut fft = engine.make_fft_frame();
        engine.process_into(100, None, Some(&mut fft));

        assert_ne!(engine.axis_version(), first_version);
        assert_eq!(fft.axis_version, engine.axis_version());
        assert_eq!(fft.sample_rate, 16_000);
        assert!(fft.axis_hz.iter().all(|&hz| hz <= 8_001.0));
        assert!(
            (fft.peak_hz - 1000.0).abs() < 60.0,
            "peak_hz={}",
            fft.peak_hz
        );
        assert_eq!(engine.analyzer.config().weighting, Weighting::A);
    }

    #[test]
    fn the_waveform_is_not_eq_filtered() {
        let scope_cfg = ScopeConfig {
            wave_samples: 64,
            wave_taper_samples: 0,
            eq: ShelfEqParams {
                enabled: true,
                high_gain_db: 12.0,
                low_gain_db: 12.0,
                ..ShelfEqParams::default()
            },
            ..ScopeConfig::default()
        };
        let mut engine = ScopeEngine::new(SpectrumConfig::default(), scope_cfg).expect("plan");
        let samples = [0.25_f32; 64];
        engine.ingest(&samples, 48_000);
        let mut scope = engine.make_scope_frame();
        engine.process_into(0, Some(&mut scope), None);
        assert_eq!(scope.wave, samples);
    }

    #[test]
    fn scope_and_live_fft_frames_share_exact_parity_via_triple_buffer() {
        let spec_cfg = SpectrumConfig {
            sample_rate: 48_000.0,
            window_sample_count: 3175,
            fft_size: 4096,
            window: WindowKind::Kaiser(KaiserBeta::Auto { floor_db: 90.0 }),
            scale: Scale::Mel,
            blend: 1.0,
            output_bins: OutputBins::Fixed(256),
            interpolation: Interpolation::Cubic,
            aggregation: Aggregation::Rms,
            weighting: Weighting::A,
            level: Level::Db {
                reference: DbReference::FullScale,
                range_db: 90.0,
            },
            ballistics: Some(Ballistics {
                attack_milliseconds: 10.0,
                release_milliseconds: 150.0,
            }),
            features: true,
            ..SpectrumConfig::default()
        };
        let scope_cfg = ScopeConfig {
            peak_hold: true,
            spectrum_signal_scale: 1.0,
            circular_bins: 32,
            eq: ShelfEqParams {
                enabled: true,
                high_gain_db: 6.0,
                low_gain_db: -3.0,
                ..ShelfEqParams::default()
            },
            ..ScopeConfig::default()
        };

        let mut engine = ScopeEngine::new(spec_cfg, scope_cfg).expect("plan");
        let (mut scope_tx, mut scope_rx) = TripleBuffer::new(|| engine.make_scope_frame());
        let (mut fft_tx, mut fft_rx) = TripleBuffer::new(|| engine.make_fft_frame());

        let rate = 48_000_u32;
        let tone: Vec<f32> = (0..4800)
            .map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / rate as f32).sin() * 0.5)
            .collect();
        engine.set_vad_state(true, 0.87, 0.5);
        engine.ingest(&tone, rate);
        engine.publish(100, Some(&mut scope_tx), Some(&mut fft_tx));

        let scope = scope_rx.read();
        let fft = fft_rx.read();
        assert_eq!(scope.seq, fft.seq);
        assert!(scope.active && fft.active);
        assert!(scope.vad_active && fft.vad_active);
        assert!((fft.vad_threshold - 0.5).abs() < 1e-6);
        assert_eq!(
            scope.bins, fft.units,
            "OverlayScope and Live FFT units must match bit-for-bit"
        );
        assert_eq!(scope.peak_hold, fft.peak_hold);
        assert_eq!(fft.waterfall_row.len(), 256);
        assert_eq!(scope.circular_radial.len(), 64);
        assert_eq!(scope.circular_outer_ring.len(), 64);
        assert_eq!(scope.circular_inner_ring.len(), 64);
        assert!(fft.features.is_some());
        assert!(
            (fft.peak_hz - 1000.0).abs() < 60.0,
            "peak_hz={}",
            fft.peak_hz
        );
    }
}
