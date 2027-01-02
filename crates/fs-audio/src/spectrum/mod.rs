//! Zero-allocation real-time spectrum pipeline:
//! window -> half-size real FFT (zero-padded, AVX2+FMA fused magnitude) -> warp onto a
//! psychoacoustic frequency axis -> equal-loudness weighting -> peak -> level (linear / dB /
//! normalized dB) -> audio-time ballistics, plus single-pass spectral features and Multi-FFT
//! (2..=6 windows `1024..=32768` with optional Hop-Scaled refresh).
//!
//! **Real-time contract:** [`SpectrumAnalyzer::new`] plans everything (window, FFT, warp tables,
//! scratch buffers, and detected [`Isa`]). [`SpectrumAnalyzer::analyze`],
//! [`SpectrumAnalyzer::analyze_advanced`], and live setters (`set_weighting`, `set_level`,
//! `set_ballistics`, `set_feature_band_edges_hertz`, `reset`) allocate zero heap memory.

pub mod axis;
pub mod ballistics;
pub mod bands;
pub mod features;
pub mod fft;
pub mod isa;
mod layers;
pub mod level;
pub mod power;
pub mod weighting;
pub mod window;

use std::fmt;

use layers::Layers;
use serde::{Deserialize, Serialize};

pub use axis::{Aggregation, Axis, Interpolation, Scale, Warp};
pub use ballistics::Ballistics;
pub use bands::{BandMeasure, BandPlan, BandSpacing, band_edges_fault, spread_band_edges};
pub use features::Features;
pub use fft::{Complex32, RealFft};
pub use isa::Isa;
pub use layers::{LayerRunner, SerialLayerRunner};
pub use level::{DbReference, Level, Peak};
pub use power::{Precision, SparseFilterbank, power_spectrum};
pub use weighting::Weighting;
pub use window::{KaiserBeta, Normalization, Window, WindowKind};

/// How many output bins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputBins {
    /// `fft_size/2 + 1`: as many as the transform actually run has.
    Auto,
    /// Exactly this many (`8..=262144`), more than `fft_size/2 + 1` included (interpolated).
    Fixed(usize),
}

/// Multi-FFT: several windows analysed at once and averaged on one output grid, a
/// multi-time-constant spectrum. It takes over [`SpectrumConfig::window_sample_count`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiFft {
    /// How many layers, `2..=6`: layer `k` windows the newest `1024 * 2^(k - 1)` samples, so 6 is
    /// `1024..=32768`.
    pub layers: usize,
    /// Hop-Scaled refresh: layers 4, 5, and 6 transformed every 2nd, 4th, and 8th analysis with
    /// staggered phases so no analysis transforms two long layers at once.
    pub hop_scaled: bool,
}

impl MultiFft {
    /// The first layer's window, in samples.
    pub const FIRST_WINDOW: usize = 1024;
    /// The most layers (`1024..=32768`).
    pub const MAX_LAYERS: usize = 6;
    /// The first layer Hop-Scaled refresh gives a turn.
    pub const FIRST_HOP_SCALED_LAYER: usize = 4;

    /// All of them: six layers, `1024..=32768`, every one at every analysis.
    #[must_use]
    pub fn all() -> Self {
        Self {
            layers: Self::MAX_LAYERS,
            hop_scaled: false,
        }
    }
}

/// A quality preset. It sets the FFT size, the interpolation, the Kaiser β mode, and the
/// aggregation together, and never changes the output count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    /// FFT 8192, cubic, Kaiser β from the dB floor, Peak.
    Visual60,
    /// FFT 4096, cubic, Kaiser β from the dB floor, Peak.
    Visual120,
    /// FFT 32768, linear, Kaiser β from the dB floor, RMS.
    Analysis,
}

/// Configuration for [`SpectrumAnalyzer`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumConfig {
    /// The input's sample rate, Hz.
    pub sample_rate: f32,
    /// The analysed window, in samples (the newest ones).
    pub window_sample_count: usize,
    /// The FFT size: the window zero-padded to it. Grows to the window's next power of two if
    /// smaller.
    pub fft_size: usize,
    /// The window's shape.
    pub window: WindowKind,
    /// The window's gain normalization.
    pub normalization: Normalization,
    /// The output axis's scale.
    pub scale: Scale,
    /// 0 is a linear grid, 1 is fully on `scale`.
    pub blend: f32,
    /// The lowest frequency of the scale, Hz.
    pub floor_hertz: f32,
    /// The highest frequency shown, Hz; clamped to Nyquist.
    pub max_hertz: f32,
    /// How many output bins.
    pub output_bins: OutputBins,
    /// How an output bin between FFT bins is read.
    pub interpolation: Interpolation,
    /// What an output bin covering several FFT bins reports.
    pub aggregation: Aggregation,
    /// The equal-loudness curve the output is weighted by, before its peak and its level.
    pub weighting: Weighting,
    /// What the output values are.
    pub level: Level,
    /// How the output follows the sound over time ([`SpectrumAnalyzer::analyze_advanced`]).
    pub ballistics: Option<Ballistics>,
    /// Whether each frame's [`Features`] are taken ([`SpectrumAnalyzer::features`]).
    pub features: bool,
    /// The two frequencies, Hz, that part the features' three bands: 250 Hz and 4 kHz by default.
    pub feature_band_edges_hertz: [f32; 2],
    /// Multi-FFT's layers instead of the one window; `None` analyses `window_sample_count`.
    pub multi_fft: Option<MultiFft>,
}

impl Default for SpectrumConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000.0,
            window_sample_count: 3175,
            fft_size: 16384,
            window: WindowKind::Kaiser(KaiserBeta::Manual(15.0)),
            normalization: Normalization::CoherentGain,
            scale: Scale::Log,
            blend: 0.963,
            floor_hertz: 20.0,
            max_hertz: 24_000.0,
            output_bins: OutputBins::Auto,
            interpolation: Interpolation::Linear,
            aggregation: Aggregation::Peak,
            weighting: Weighting::Off,
            level: Level::Linear,
            ballistics: None,
            features: false,
            feature_band_edges_hertz: [250.0, 4000.0],
            multi_fft: None,
        }
    }
}

impl SpectrumConfig {
    /// This configuration with `preset` applied. A preset never changes the output count.
    #[must_use]
    pub fn with_preset(mut self, preset: Preset) -> Self {
        let floor_db = match self.level {
            Level::Db { range_db, .. } | Level::DbNormalized { range_db, .. } => range_db,
            Level::Linear => 80.0,
        };
        self.window = WindowKind::Kaiser(KaiserBeta::Auto { floor_db });
        (self.fft_size, self.interpolation, self.aggregation) = match preset {
            Preset::Visual60 => (8192, Interpolation::Cubic, Aggregation::Peak),
            Preset::Visual120 => (4096, Interpolation::Cubic, Aggregation::Peak),
            Preset::Analysis => (32768, Interpolation::Linear, Aggregation::Rms),
        };
        self
    }
}

/// Why a configuration was refused. [`code`](Self::code) is stable, for diagnostics and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpectrumError {
    code: &'static str,
    message: String,
}

impl SpectrumError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// The stable code, such as `spectrum.sample_rate`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.code
    }
}

impl fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for SpectrumError {}

/// Diagnostics describing a planned [`SpectrumAnalyzer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumInfo {
    /// The input's sample rate, Hz.
    pub sample_rate: f32,
    /// The analysed window, in samples: the longest layer's with Multi-FFT.
    pub window_sample_count: usize,
    /// How many windows are analysed: 1, or Multi-FFT's layers.
    pub layers: usize,
    /// Whether Multi-FFT's long layers are refreshed at their turns only.
    pub hop_scaled: bool,
    /// The FFT size in use.
    pub fft_size: usize,
    /// Output bins.
    pub bins: usize,
    /// The FFT's resolution: `sample_rate / fft_size`, Hz.
    pub hz_per_fft_bin: f32,
    /// The highest frequency on the axis, Hz.
    pub axis_top_hertz: f32,
    /// The Kaiser β in use, if the window is Kaiser.
    pub kaiser_beta: Option<f32>,
    /// Whether the output is the FFT's linear grid itself (the warp is a copy).
    pub linear_grid: bool,
    /// How many output bins are aggregated rather than interpolated.
    pub aggregated_bins: usize,
    /// The instruction set the kernels run with.
    pub isa: String,
}

/// A frame whose loudest value is no more is silence: 400 dB under a sine of amplitude 1.
const SILENT_PEAK: f32 = 1e-20;

/// The planned spectrum pipeline. [`analyze`](Self::analyze) allocates nothing.
pub struct SpectrumAnalyzer {
    config: SpectrumConfig,
    isa: Isa,
    layers: Layers,
    weights: Vec<f32>,
    output: Vec<f32>,
    smoothed: Vec<f32>,
    clocked: bool,
    started: bool,
    features: Option<Features>,
    previous: Vec<f32>,
    has_previous: bool,
    peak: Peak,
    info: SpectrumInfo,
    finite: Vec<f32>,
    not_finite: usize,
}

impl SpectrumAnalyzer {
    /// Plans the pipeline for `config`, with the best instruction set this CPU runs.
    ///
    /// # Errors
    /// A [`SpectrumError`] names the first parameter that cannot be planned.
    pub fn new(config: SpectrumConfig) -> Result<Self, SpectrumError> {
        Self::with_isa(config, Isa::detect())
    }

    /// Plans the pipeline with the kernels of `isa`.
    ///
    /// # Errors
    /// A [`SpectrumError`] names the first parameter that cannot be planned.
    pub fn with_isa(config: SpectrumConfig, isa: Isa) -> Result<Self, SpectrumError> {
        if !(config.sample_rate.is_finite() && config.sample_rate > 0.0) {
            return Err(SpectrumError::new(
                "spectrum.sample_rate",
                "the sample rate must be above 0 Hz",
            ));
        }
        if config.window_sample_count == 0 || config.window_sample_count > 1 << 20 {
            return Err(SpectrumError::new(
                "spectrum.window_len",
                "the window must be 1 … 1048576 samples",
            ));
        }
        if !config.fft_size.is_multiple_of(2) || config.fft_size < 4 {
            return Err(SpectrumError::new(
                "spectrum.fft_size",
                "the FFT size must be even and at least 4",
            ));
        }
        if !(config.floor_hertz.is_finite() && config.floor_hertz > 0.0) {
            return Err(SpectrumError::new(
                "spectrum.floor_hz",
                "the scale's floor must be above 0 Hz",
            ));
        }
        if !(config.max_hertz.is_finite() && config.max_hertz > config.floor_hertz) {
            return Err(SpectrumError::new(
                "spectrum.max_hz",
                "the top of the axis must be above its floor",
            ));
        }
        if let OutputBins::Fixed(bins) = config.output_bins
            && !(8..=262_144).contains(&bins)
        {
            return Err(SpectrumError::new(
                "spectrum.output_bins",
                "a fixed output must be 8 … 262144 bins",
            ));
        }
        if let Level::Db { range_db, .. } | Level::DbNormalized { range_db, .. } = config.level
            && !(range_db.is_finite() && range_db > 0.0)
        {
            return Err(SpectrumError::new(
                "spectrum.range_db",
                "the dB range must be above 0",
            ));
        }
        if let Some(multi) = config.multi_fft
            && !(2..=MultiFft::MAX_LAYERS).contains(&multi.layers)
        {
            return Err(SpectrumError::new(
                "spectrum.multi_fft_layers",
                "Multi-FFT takes 2 … 6 layers",
            ));
        }

        let lengths: Vec<usize> = match config.multi_fft {
            None => vec![config.window_sample_count],
            Some(multi) => (0..multi.layers)
                .map(|k| MultiFft::FIRST_WINDOW << k)
                .collect(),
        };
        let fft_of = |len: usize| config.fft_size.max(len.next_power_of_two());
        let window_sample_count = lengths[lengths.len() - 1];
        let fft_size = fft_of(window_sample_count);
        let bins = match config.output_bins {
            OutputBins::Auto => fft_size / 2 + 1,
            OutputBins::Fixed(bins) => bins,
        };
        let axis = Axis {
            scale: config.scale,
            blend: config.blend,
            floor_hertz: config.floor_hertz,
            max_hertz: config.max_hertz,
            bins,
        };
        let count = lengths.len() as f64;
        let windows = lengths
            .iter()
            .enumerate()
            .map(|(k, &len)| {
                let gain = match (config.multi_fft, config.normalization) {
                    (None, _) => 1.0,
                    (Some(_), Normalization::CoherentGain) => 1.0 / (f64::from(1_u32 << k) * count),
                    (Some(_), Normalization::FullScale) => 1.0 / count,
                };
                let window = Window::with_gain(config.window, len, config.normalization, gain);
                (window, fft_of(len))
            })
            .collect();
        let layers = Layers::new(
            windows,
            &axis,
            config.sample_rate,
            (config.interpolation, config.aggregation),
            config.multi_fft.is_some_and(|multi| multi.hop_scaled),
        );
        let warp = layers.warp();
        let info = SpectrumInfo {
            sample_rate: config.sample_rate,
            window_sample_count,
            layers: layers.count(),
            hop_scaled: layers.hop_scaled(),
            fft_size,
            bins,
            hz_per_fft_bin: config.sample_rate / fft_size as f32,
            axis_top_hertz: config.max_hertz.min(config.sample_rate / 2.0),
            kaiser_beta: layers.first_window().kaiser_beta(),
            linear_grid: warp.is_identity(),
            aggregated_bins: warp.aggregated_bins(),
            isa: isa.name().to_owned(),
        };
        let mut weights = vec![1.0; bins];
        config
            .weighting
            .write_gains(warp.frequencies(), &mut weights);
        Ok(Self {
            config,
            isa,
            layers,
            weights,
            output: vec![0.0; bins],
            smoothed: vec![0.0; bins],
            clocked: false,
            started: false,
            features: None,
            previous: if config.features {
                vec![0.0; fft_of(lengths[0]) / 2 + 1]
            } else {
                Vec::new()
            },
            has_previous: false,
            peak: Peak::default(),
            info,
            finite: vec![0.0; window_sample_count],
            not_finite: 0,
        })
    }

    /// Analyses the newest window of `samples` and returns one value per output bin.
    pub fn analyze(&mut self, samples: &[f32]) -> &[f32] {
        self.analyze_advanced(samples, None)
    }

    /// [`analyze`](Self::analyze), with the stream's clock (`advanced` samples elapsed) for
    /// [`Ballistics`].
    pub fn analyze_advanced(&mut self, samples: &[f32], advanced: Option<usize>) -> &[f32] {
        self.analyze_advanced_with_layer_runner(samples, advanced, &SerialLayerRunner)
    }

    /// [`analyze_advanced`](Self::analyze_advanced), running Multi-FFT's layers through `runner`.
    pub fn analyze_advanced_with_layer_runner(
        &mut self,
        samples: &[f32],
        advanced: Option<usize>,
        runner: &dyn LayerRunner,
    ) -> &[f32] {
        let read = &samples[samples.len().saturating_sub(self.info.window_sample_count)..];
        let (not_finite, subnormal) = count_not_finite_and_subnormal(read);
        self.not_finite = not_finite;
        let mut finite = std::mem::take(&mut self.finite);
        let samples = if not_finite == 0 && subnormal == 0 {
            samples
        } else {
            let copy = &mut finite[..read.len()];
            for (to, &x) in copy.iter_mut().zip(read) {
                *to = if x.is_finite() && !x.is_subnormal() {
                    x
                } else {
                    0.0
                };
            }
            &finite[..read.len()]
        };
        self.layers
            .analyze(self.isa, samples, &mut self.output, runner);
        if self.config.features {
            self.take_features(samples);
        }
        self.finite = finite;
        if self.config.weighting != Weighting::Off {
            weighting::apply(self.isa, &mut self.output, &self.weights);
        }
        self.peak = level::peak(self.isa, &self.output);
        match self.config.level {
            Level::Linear => {}
            Level::Db {
                reference,
                range_db,
            } => {
                let reference = self.reference(reference);
                level::to_db(self.isa, &mut self.output, reference, range_db, false);
            }
            Level::DbNormalized {
                reference,
                range_db,
            } => {
                let reference = self.reference(reference);
                level::to_db(self.isa, &mut self.output, reference, range_db, true);
            }
        }
        self.clocked = false;
        if let Some(b) = self.config.ballistics {
            match advanced {
                Some(moved) if self.started => {
                    let seconds = moved as f64 / f64::from(self.config.sample_rate);
                    ballistics::follow(
                        self.isa,
                        &mut self.output,
                        &mut self.smoothed,
                        Ballistics::factor(b.attack_milliseconds, seconds),
                        Ballistics::factor(b.release_milliseconds, seconds),
                    );
                    self.clocked = true;
                }
                _ => self.smoothed.copy_from_slice(&self.output),
            }
            self.started = true;
        }
        &self.output
    }

    /// Weights the output by `weighting` from the next analysis on, without planning again or
    /// allocating.
    pub fn set_weighting(&mut self, weighting: Weighting) {
        if weighting == self.config.weighting {
            return;
        }
        self.config.weighting = weighting;
        weighting.write_gains(self.layers.warp().frequencies(), &mut self.weights);
    }

    /// Updates [`Ballistics`] without planning again or allocating.
    pub fn set_ballistics(&mut self, ballistics: Option<Ballistics>) {
        if ballistics.is_some() != self.config.ballistics.is_some() {
            self.started = false;
        }
        self.config.ballistics = ballistics;
    }

    /// Updates [`Level`] without planning again or allocating. Returns whether the unit changed.
    ///
    /// # Errors
    /// `spectrum.range_db` when the level is in decibels and its range is not above 0.
    pub fn set_level(&mut self, level: Level) -> Result<bool, SpectrumError> {
        if let Level::Db { range_db, .. } | Level::DbNormalized { range_db, .. } = level
            && !(range_db.is_finite() && range_db > 0.0)
        {
            return Err(SpectrumError::new(
                "spectrum.range_db",
                "the dB range must be above 0",
            ));
        }
        let unit_changed =
            std::mem::discriminant(&level) != std::mem::discriminant(&self.config.level);
        if unit_changed {
            self.started = false;
        }
        self.config.level = level;
        Ok(unit_changed)
    }

    /// Parts the features' three bands at `bands_hz` without planning again or allocating.
    pub fn set_feature_band_edges_hertz(&mut self, bands_hz: [f32; 2]) {
        self.config.feature_band_edges_hertz = bands_hz;
    }

    /// Forgets every analysis before while keeping the plan; allocates nothing.
    pub fn reset(&mut self) {
        self.started = false;
        self.clocked = false;
        self.has_previous = false;
        self.features = None;
        self.peak = Peak::default();
        self.not_finite = 0;
        self.layers.reset();
    }

    fn take_features(&mut self, samples: &[f32]) {
        let Some(magnitudes) = self.layers.first_magnitudes() else {
            self.features = Some(Features::default());
            self.previous.fill(0.0);
            self.has_previous = true;
            return;
        };
        let window = &samples[samples
            .len()
            .saturating_sub(self.layers.first_window().len())..];
        let bin_hz = f64::from(self.config.sample_rate) / self.layers.first_fft_size() as f64;
        let previous = self.has_previous.then_some(self.previous.as_slice());
        let bands_hz = self.config.feature_band_edges_hertz.map(f64::from);
        self.features = Some(features::compute(
            self.isa, magnitudes, previous, bin_hz, window, bands_hz,
        ));
        self.previous.copy_from_slice(magnitudes);
        self.has_previous = true;
    }

    /// The last frame's [`Features`], when enabled.
    #[must_use]
    pub fn features(&self) -> Option<&Features> {
        self.features.as_ref()
    }

    /// How many samples read by the last analysis were non-finite.
    #[must_use]
    pub fn not_finite_samples(&self) -> usize {
        self.not_finite
    }

    /// Whether the last frame was smoothed by [`Ballistics`].
    #[must_use]
    pub fn clocked(&self) -> bool {
        self.clocked
    }

    fn reference(&self, reference: DbReference) -> f32 {
        match reference {
            DbReference::FramePeak if self.peak.value > SILENT_PEAK => self.peak.value,
            _ => self.layers.first_window().full_scale_reading(),
        }
    }

    /// Magnitude of a full-scale sine under the active normalization.
    #[must_use]
    pub fn full_scale_reference(&self) -> f32 {
        self.layers.first_window().full_scale_reading()
    }

    /// The first group's linear magnitudes before warping, if the last frame computed them.
    #[must_use]
    pub fn raw_magnitudes(&self) -> Option<&[f32]> {
        self.layers.first_magnitudes()
    }

    /// The last frame's output.
    #[must_use]
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// The last frame's loudest bin, before any dB conversion.
    #[must_use]
    pub fn peak(&self) -> Peak {
        self.peak
    }

    /// The frequency of the last frame's loudest bin, Hz.
    #[must_use]
    pub fn peak_frequency_hertz(&self) -> f32 {
        self.frequencies()
            .get(self.peak.bin)
            .copied()
            .unwrap_or(0.0)
    }

    /// The frequency of each output bin, Hz.
    #[must_use]
    pub fn frequencies(&self) -> &[f32] {
        self.layers.warp().frequencies()
    }

    /// How many windows the last frame transformed.
    #[must_use]
    pub fn layers_computed(&self) -> usize {
        self.layers.computed()
    }

    /// What the plan actually does.
    #[must_use]
    pub fn info(&self) -> &SpectrumInfo {
        &self.info
    }

    /// The configuration it was planned from.
    #[must_use]
    pub fn config(&self) -> &SpectrumConfig {
        &self.config
    }
}

fn count_not_finite_and_subnormal(samples: &[f32]) -> (usize, usize) {
    const EXPONENT: u32 = 0x7f80_0000;
    const MANTISSA: u32 = 0x007f_ffff;
    let (mut not_finite, mut subnormal) = (0_u32, 0_u32);
    for &x in samples {
        let bits = x.to_bits();
        let exponent = bits & EXPONENT;
        not_finite += u32::from(exponent == EXPONENT);
        subnormal += u32::from(exponent == 0 && bits & MANTISSA != 0);
    }
    (not_finite as usize, subnormal as usize)
}

#[cfg(test)]
mod tests;
