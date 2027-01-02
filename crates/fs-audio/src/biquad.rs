//! Biquad sections: the peak, shelves, low pass and high pass of the RBJ "Audio EQ Cookbook",
//! designed in `f64` and run in transposed direct form II, with the state flushed to zero under
//! [`DENORMAL_FLUSH`].
//!
//! A filter left ringing into silence decays towards zero forever; once its state falls under
//! `f64`'s smallest normal number (`2.2e-308`) every operation on it costs about a hundred cycles
//! on x86, and safe Rust has no flush-to-zero switch.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::lanes::on_every_lane;
use crate::spectrum::Isa;

/// A state value under this is set to zero: 400 dB under a full-scale sample, so nothing audible
/// is lost, and 288 orders of magnitude above `f64`'s subnormal numbers, so none is ever reached.
pub const DENORMAL_FLUSH: f64 = 1e-20;

/// The lowest design frequency, in hertz.
pub const MINIMUM_FREQUENCY_HERTZ: f64 = 1.0;

/// The highest design frequency, as a share of the sample rate (just under Nyquist).
pub const MAXIMUM_FREQUENCY_SHARE: f64 = 0.49;

/// The span a quality factor is held in: past these the poles crowd the unit circle.
pub const QUALITY_FACTOR_SPAN: (f64, f64) = (0.01, 1000.0);

/// The shape of one section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiquadShape {
    /// A bell: `gain_decibels` at the frequency, unity far from it; Q sets its width.
    Peak,
    /// Unity above the frequency, `gain_decibels` below it, half of it at the frequency.
    LowShelf,
    /// Unity below the frequency, `gain_decibels` above it, half of it at the frequency.
    HighShelf,
    /// 12 dB an octave above the corner; the gain at the corner is Q (−3 dB at Q = 0.707).
    LowPass,
    /// 12 dB an octave below the corner; the gain at the corner is Q.
    HighPass,
}

impl BiquadShape {
    /// Whether the section's gain is read (peak and shelves) or ignored (the passes).
    #[must_use]
    pub fn has_gain(self) -> bool {
        matches!(self, Self::Peak | Self::LowShelf | Self::HighShelf)
    }
}

/// Normalized coefficients (`a0` = 1) of
/// `H(z) = (b0 + b1·z⁻¹ + b2·z⁻²) / (1 + a1·z⁻¹ + a2·z⁻²)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadCoefficients {
    /// Feed-forward, this sample.
    pub b0: f64,
    /// Feed-forward, one sample back.
    pub b1: f64,
    /// Feed-forward, two samples back.
    pub b2: f64,
    /// Feedback, one sample back.
    pub a1: f64,
    /// Feedback, two samples back.
    pub a2: f64,
}

impl BiquadCoefficients {
    /// The section that passes its input unchanged.
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// The cookbook's section of `shape` at `frequency_hertz` (held between
    /// [`MINIMUM_FREQUENCY_HERTZ`] and [`MAXIMUM_FREQUENCY_SHARE`] of the sample rate, the second
    /// where a slow channel has it under the first), quality `quality_factor` (held in
    /// [`QUALITY_FACTOR_SPAN`]) and `gain_decibels` (peak and shelves).
    /// A peak or shelf at 0 dB is exactly [`Self::IDENTITY`].
    #[must_use]
    pub fn design(
        shape: BiquadShape,
        sample_rate_hertz: f64,
        frequency_hertz: f64,
        quality_factor: f64,
        gain_decibels: f64,
    ) -> Self {
        let sample_rate_hertz = if sample_rate_hertz.is_finite() && sample_rate_hertz > 0.0 {
            sample_rate_hertz
        } else {
            48_000.0
        };
        if shape.has_gain() && gain_decibels == 0.0 {
            return Self::IDENTITY;
        }
        let highest_hertz = sample_rate_hertz * MAXIMUM_FREQUENCY_SHARE;
        let frequency_hertz = if frequency_hertz.is_finite() {
            frequency_hertz.clamp(MINIMUM_FREQUENCY_HERTZ.min(highest_hertz), highest_hertz)
        } else {
            1000.0_f64.min(highest_hertz)
        };
        let quality_factor = if quality_factor.is_finite() {
            quality_factor.clamp(QUALITY_FACTOR_SPAN.0, QUALITY_FACTOR_SPAN.1)
        } else {
            std::f64::consts::FRAC_1_SQRT_2
        };
        let gain_decibels = if gain_decibels.is_finite() {
            gain_decibels
        } else {
            0.0
        };
        let w0 = 2.0 * PI * frequency_hertz / sample_rate_hertz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * quality_factor);
        let amplitude = 10.0_f64.powf(gain_decibels / 40.0);
        let root_amplitude = amplitude.sqrt();
        let (b0, b1, b2, a0, a1, a2) = match shape {
            BiquadShape::Peak => (
                1.0 + alpha * amplitude,
                -2.0 * cos_w0,
                1.0 - alpha * amplitude,
                1.0 + alpha / amplitude,
                -2.0 * cos_w0,
                1.0 - alpha / amplitude,
            ),
            BiquadShape::LowShelf => {
                let (plus, minus) = (amplitude + 1.0, amplitude - 1.0);
                let lift = 2.0 * root_amplitude * alpha;
                (
                    amplitude * (plus - minus * cos_w0 + lift),
                    2.0 * amplitude * (minus - plus * cos_w0),
                    amplitude * (plus - minus * cos_w0 - lift),
                    plus + minus * cos_w0 + lift,
                    -2.0 * (minus + plus * cos_w0),
                    plus + minus * cos_w0 - lift,
                )
            }
            BiquadShape::HighShelf => {
                let (plus, minus) = (amplitude + 1.0, amplitude - 1.0);
                let lift = 2.0 * root_amplitude * alpha;
                (
                    amplitude * (plus + minus * cos_w0 + lift),
                    -2.0 * amplitude * (minus + plus * cos_w0),
                    amplitude * (plus + minus * cos_w0 - lift),
                    plus - minus * cos_w0 + lift,
                    2.0 * (minus - plus * cos_w0),
                    plus - minus * cos_w0 - lift,
                )
            }
            BiquadShape::LowPass => (
                (1.0 - cos_w0) / 2.0,
                1.0 - cos_w0,
                (1.0 - cos_w0) / 2.0,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadShape::HighPass => (
                (1.0 + cos_w0) / 2.0,
                -(1.0 + cos_w0),
                (1.0 + cos_w0) / 2.0,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
        };
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }

    /// Whether the section passes its input unchanged.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// The section `share` of the way from this one to `other`. Between two stable sections all
    /// are stable: the triangle of [`Self::is_stable`] has no dent.
    #[must_use]
    pub fn toward(&self, other: &Self, share: f64) -> Self {
        let between = |from: f64, to: f64| from + (to - from) * share;
        Self {
            b0: between(self.b0, other.b0),
            b1: between(self.b1, other.b1),
            b2: between(self.b2, other.b2),
            a1: between(self.a1, other.a1),
            a2: between(self.a2, other.a2),
        }
    }

    /// The section's gain (a ratio, not decibels) for a sine at `frequency_hertz`, from its
    /// transfer function on the unit circle.
    #[must_use]
    pub fn magnitude_at(&self, frequency_hertz: f64, sample_rate_hertz: f64) -> f64 {
        let w = 2.0 * PI * frequency_hertz / sample_rate_hertz;
        let (sin_w, cos_w) = w.sin_cos();
        let (sin_2w, cos_2w) = (2.0 * w).sin_cos();
        let numerator_real = self.b0 + self.b1 * cos_w + self.b2 * cos_2w;
        let numerator_imaginary = self.b1 * sin_w + self.b2 * sin_2w;
        let denominator_real = 1.0 + self.a1 * cos_w + self.a2 * cos_2w;
        let denominator_imaginary = self.a1 * sin_w + self.a2 * sin_2w;
        (numerator_real.hypot(numerator_imaginary)) / denominator_real.hypot(denominator_imaginary)
    }

    /// Whether both poles lie strictly inside the unit circle (the stability triangle:
    /// `|a2| < 1` and `|a1| < 1 + a2`).
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.a2.abs() < 1.0 && self.a1.abs() < 1.0 + self.a2
    }
}

/// The two filters that stand for the head and the ear in the loudness of ITU-R BS.1770-5, for a
/// sound of `sample_rate_hertz`: the shelf, then the high pass.
#[must_use]
pub fn k_weighting(sample_rate_hertz: f64) -> [BiquadCoefficients; 2] {
    let (shelf_hertz, shelf_quality) = (1_681.974_450_955_533, 0.707_175_236_955_419_6);
    let shelf_decibels = 3.999_843_853_973_347;
    let (pass_hertz, pass_quality) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);

    let k = (PI * shelf_hertz / sample_rate_hertz).tan();
    let high = 10.0_f64.powf(shelf_decibels / 20.0);
    let band = high.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / shelf_quality + k * k;
    let shelf = BiquadCoefficients {
        b0: (high + band * k / shelf_quality + k * k) / a0,
        b1: 2.0 * (k * k - high) / a0,
        b2: (high - band * k / shelf_quality + k * k) / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / shelf_quality + k * k) / a0,
    };
    let k_at = |hertz: f64| (PI * pass_hertz / hertz).tan();
    let a0_of = |k: f64| 1.0 + k / pass_quality + k * k;
    let k = k_at(sample_rate_hertz);
    let a0 = a0_of(k);
    let lift = a0_of(k_at(48_000.0)) / a0;
    let pass = BiquadCoefficients {
        b0: lift,
        b1: -2.0 * lift,
        b2: lift,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / pass_quality + k * k) / a0,
    };
    [shelf, pass]
}

/// The two state values of one section in transposed direct form II.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BiquadState {
    first: f64,
    second: f64,
}

impl BiquadState {
    /// Filters one sample, then flushes the state to zero once both its values are under
    /// [`DENORMAL_FLUSH`]. Both at once: zeroing one alone leaves a resonance whose feedback is
    /// about 2 (a low frequency's `a1`) running on the other, which doubles each sample and
    /// hovers at the threshold forever instead of dying out.
    #[inline]
    pub fn process(&mut self, coefficients: &BiquadCoefficients, input: f64) -> f64 {
        let output = coefficients.b0 * input + self.first;
        let first = coefficients.b1 * input - coefficients.a1 * output + self.second;
        let second = coefficients.b2 * input - coefficients.a2 * output;
        if first.abs() < DENORMAL_FLUSH && second.abs() < DENORMAL_FLUSH {
            self.first = 0.0;
            self.second = 0.0;
        } else {
            self.first = first;
            self.second = second;
        }
        output
    }

    /// Back to silence.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether the state holds nothing: what the flush leaves once a filter has rung out.
    #[must_use]
    pub fn is_silent(&self) -> bool {
        self.first == 0.0 && self.second == 0.0
    }

    /// Whether either state value has left the finite numbers (only a non-finite input does it).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.first.is_finite() && self.second.is_finite()
    }
}

/// How many sections [`run_cascade`] works at once: one after another they would each wait for
/// the last.
const SECTIONS_ABREAST: usize = 8;

/// Puts `samples` through `sections`, one after another, each with its own of `states`: bit for
/// bit what [`BiquadState::process`] makes of them section by section.
///
/// Eight sections at a time go side by side on the processor's lanes, each one sample behind the
/// one before it, whose output it reads.
pub fn run_cascade(
    isa: Isa,
    sections: &[BiquadCoefficients],
    states: &mut [BiquadState],
    samples: &mut [f64],
) {
    let count = sections.len().min(states.len());
    let (sections, states) = (&sections[..count], &mut states[..count]);
    let (mut rest, mut rest_states) = (sections, states);
    if samples.len() >= 2 * SECTIONS_ABREAST {
        let (groups, left) = sections.as_chunks::<SECTIONS_ABREAST>();
        let (group_states, states_left) = rest_states.as_chunks_mut::<SECTIONS_ABREAST>();
        for (group, states) in groups.iter().zip(group_states) {
            run_abreast(isa, group, states, samples);
        }
        (rest, rest_states) = (left, states_left);
    }
    if rest.is_empty() {
        return;
    }
    for sample in samples {
        for (section, state) in rest.iter().zip(rest_states.iter_mut()) {
            *sample = state.process(section, *sample);
        }
    }
}

/// [`run_cascade`] of eight sections and more samples than that.
fn run_abreast(
    isa: Isa,
    sections: &[BiquadCoefficients; SECTIONS_ABREAST],
    states: &mut [BiquadState; SECTIONS_ABREAST],
    samples: &mut [f64],
) {
    const LAST: usize = SECTIONS_ABREAST - 1;
    for (place, (section, state)) in sections.iter().zip(states.iter_mut()).enumerate() {
        for sample in &mut samples[..LAST - place] {
            *sample = state.process(section, *sample);
        }
    }
    let mut inputs: [f64; SECTIONS_ABREAST] = std::array::from_fn(|place| samples[LAST - place]);
    run_all_sections(isa, sections, states, samples, &mut inputs);
    let end = samples.len();
    for (place, input) in inputs.iter().enumerate().skip(1) {
        samples[end - place] = *input;
    }
    for (place, (section, state)) in sections.iter().zip(states.iter_mut()).enumerate() {
        for sample in &mut samples[end - place..] {
            *sample = state.process(section, *sample);
        }
    }
}

/// The part of [`run_abreast`] in which every section has a sample.
fn run_all_sections(
    isa: Isa,
    sections: &[BiquadCoefficients; SECTIONS_ABREAST],
    states: &mut [BiquadState; SECTIONS_ABREAST],
    samples: &mut [f64],
    inputs: &mut [f64; SECTIONS_ABREAST],
) {
    on_every_lane!(isa, body::<>(
        sections: &[BiquadCoefficients; SECTIONS_ABREAST],
        states: &mut [BiquadState; SECTIONS_ABREAST],
        samples: &mut [f64],
        inputs: &mut [f64; SECTIONS_ABREAST]
    ) {
        const LAST: usize = SECTIONS_ABREAST - 1;
        let (b0, b1, b2) = (sections.map(|s| s.b0), sections.map(|s| s.b1), sections.map(|s| s.b2));
        let (a1, a2) = (sections.map(|s| s.a1), sections.map(|s| s.a2));
        let (mut first, mut second) = (states.map(|s| s.first), states.map(|s| s.second));
        let mut input = *inputs;
        for at in LAST..samples.len() {
            input[0] = samples[at];
            let mut output = [0.0; SECTIONS_ABREAST];
            for (lane, output) in output.iter_mut().enumerate() {
                let made = b0[lane] * input[lane] + first[lane];
                let one = b1[lane] * input[lane] - a1[lane] * made + second[lane];
                let other = b2[lane] * input[lane] - a2[lane] * made;
                let is_silent = (one.abs() < DENORMAL_FLUSH) & (other.abs() < DENORMAL_FLUSH);
                first[lane] = if is_silent { 0.0 } else { one };
                second[lane] = if is_silent { 0.0 } else { other };
                *output = made;
            }
            samples[at - LAST] = output[LAST];
            input[1..].copy_from_slice(&output[..LAST]);
        }
        *inputs = input;
        for (state, (first, second)) in states.iter_mut().zip(first.into_iter().zip(second)) {
            *state = BiquadState { first, second };
        }
    });
}

/// Parameters for the two-shelf RBJ pre-emphasis / tilt EQ used by the Live FFT and OverlayScope.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShelfEqParams {
    pub enabled: bool,
    pub high_gain_db: f64,
    pub high_cutoff_hz: f64,
    pub low_gain_db: f64,
    pub low_cutoff_hz: f64,
    pub q_factor: f64,
    /// Wet/dry blend in `0.0..=1.0`.
    pub amount: f64,
}

impl Default for ShelfEqParams {
    fn default() -> Self {
        Self {
            enabled: false,
            high_gain_db: 0.0,
            high_cutoff_hz: 4000.0,
            low_gain_db: 0.0,
            low_cutoff_hz: 200.0,
            q_factor: std::f64::consts::FRAC_1_SQRT_2,
            amount: 1.0,
        }
    }
}

/// Stateful RBJ high-shelf + low-shelf EQ with wet/dry blend and denormal-flushed `f64` states.
///
/// Designed for streaming ingest into the spectrum analyzer: zero allocations per block.
#[derive(Clone, Debug)]
pub struct BiquadEq {
    sample_rate: f64,
    high_coeff: BiquadCoefficients,
    high_state: BiquadState,
    low_coeff: BiquadCoefficients,
    low_state: BiquadState,
    design_key: Option<[f64; 5]>,
}

impl BiquadEq {
    /// Creates an identity shelving EQ for `sample_rate`.
    #[must_use]
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sample_rate: sample_rate.max(1.0),
            high_coeff: BiquadCoefficients::IDENTITY,
            high_state: BiquadState::default(),
            low_coeff: BiquadCoefficients::IDENTITY,
            low_state: BiquadState::default(),
            design_key: None,
        }
    }

    /// Updates the sample rate; forces coefficient redesign on the next [`Self::configure`].
    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        let sample_rate = sample_rate.max(1.0);
        if (self.sample_rate - sample_rate).abs() > f64::EPSILON {
            self.sample_rate = sample_rate;
            self.design_key = None;
        }
    }

    /// Redesigns the shelves only when parameters change; returns `true` when filtering should run.
    pub fn configure(&mut self, params: &ShelfEqParams) -> bool {
        if !params.enabled || params.amount <= 0.0 {
            return false;
        }
        let high_gain = if params.high_gain_db.abs() < 0.01 {
            0.0
        } else {
            params.high_gain_db
        };
        let low_gain = if params.low_gain_db.abs() < 0.01 {
            0.0
        } else {
            params.low_gain_db
        };
        let key = [
            high_gain,
            params.high_cutoff_hz,
            low_gain,
            params.low_cutoff_hz,
            params.q_factor,
        ];
        if self.design_key != Some(key) {
            self.high_coeff = BiquadCoefficients::design(
                BiquadShape::HighShelf,
                self.sample_rate,
                params.high_cutoff_hz,
                params.q_factor,
                high_gain,
            );
            if self.high_coeff.is_identity() {
                self.high_state.reset();
            }
            self.low_coeff = BiquadCoefficients::design(
                BiquadShape::LowShelf,
                self.sample_rate,
                params.low_cutoff_hz,
                params.q_factor,
                low_gain,
            );
            if self.low_coeff.is_identity() {
                self.low_state.reset();
            }
            self.design_key = Some(key);
        }
        !self.high_coeff.is_identity() || !self.low_coeff.is_identity()
    }

    /// Filters `data` in place with wet/dry blend `amount`: `x + amount * (eq(x) - x)`.
    /// While filtering, a non-finite sample is read as silence: one would stay in the filter state
    /// and turn all later output into NaN.
    pub fn process_in_place(&mut self, data: &mut [f32], amount: f64) {
        let amt = amount.clamp(0.0, 1.0);
        let run_high = !self.high_coeff.is_identity();
        let run_low = !self.low_coeff.is_identity();
        if (!run_high && !run_low) || amt <= 0.0 {
            return;
        }
        for sample in data {
            let input = if sample.is_finite() {
                f64::from(*sample)
            } else {
                0.0
            };
            let mut filtered = input;
            if run_high {
                filtered = self.high_state.process(&self.high_coeff, filtered);
            }
            if run_low {
                filtered = self.low_state.process(&self.low_coeff, filtered);
            }
            *sample = (input + amt * (filtered - input)) as f32;
        }
    }

    /// Resets filter delay states to silence while keeping the designed coefficients.
    pub fn reset(&mut self) {
        self.high_state.reset();
        self.low_state.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BiquadCoefficients, BiquadEq, BiquadShape, BiquadState, DENORMAL_FLUSH, ShelfEqParams,
        run_cascade,
    };
    use crate::spectrum::Isa;

    const RATE_HERTZ: f64 = 48_000.0;
    const SHAPES: [BiquadShape; 5] = [
        BiquadShape::Peak,
        BiquadShape::LowShelf,
        BiquadShape::HighShelf,
        BiquadShape::LowPass,
        BiquadShape::HighPass,
    ];

    fn ratio(decibels: f64) -> f64 {
        10.0_f64.powf(decibels / 20.0)
    }

    fn assert_close(got: f64, want: f64, what: &str) {
        assert!(
            (got - want).abs() <= 1e-9 * want.max(1.0),
            "{what}: {got:.12}, the cookbook says {want:.12}"
        );
    }

    fn sections(count: usize) -> Vec<BiquadCoefficients> {
        (0..count)
            .map(|at| {
                let (hertz, quality) = (60.0 * 1.4_f64.powi(at as i32), 0.5 + at as f64 * 0.3);
                let decibels = if at.is_multiple_of(2) { 5.0 } else { -7.0 };
                BiquadCoefficients::design(SHAPES[at % 5], RATE_HERTZ, hertz, quality, decibels)
            })
            .collect()
    }

    #[test]
    fn a_cascade_gives_the_bits_of_one_section_after_another() {
        for count in [0, 1, 7, 8, 9, 16] {
            let sections = sections(count);
            let (mut states, mut want_states) = (
                vec![BiquadState::default(); count],
                vec![BiquadState::default(); count],
            );
            for (block, length) in [1, 15, 16, 17, 800, 30_000, 5].into_iter().enumerate() {
                let sound = |at: usize| match block {
                    5 => 0.0,
                    _ => (at as f64 * 0.21).sin() * 0.7 - 0.1,
                };
                let input: Vec<f64> = (0..length).map(sound).collect();
                let (mut got, mut narrow) = (input.clone(), input.clone());
                let mut narrow_states = states.clone();
                run_cascade(Isa::detect(), &sections, &mut states, &mut got);
                run_cascade(Isa::BASELINE, &sections, &mut narrow_states, &mut narrow);
                let want: Vec<f64> = input
                    .iter()
                    .map(|&sample| {
                        let through = sections.iter().zip(&mut want_states);
                        through.fold(sample, |sample, (section, state)| {
                            state.process(section, sample)
                        })
                    })
                    .collect();
                let bits =
                    |samples: &[f64]| -> Vec<u64> { samples.iter().map(|s| s.to_bits()).collect() };
                assert_eq!(bits(&got), bits(&want), "{count} sections, block {block}");
                assert_eq!(
                    bits(&narrow),
                    bits(&want),
                    "{count} sections, block {block}"
                );
                assert_eq!(states, want_states);
                assert_eq!(narrow_states, want_states);
            }
        }
    }

    #[test]
    fn a_channel_of_a_sample_a_second_gets_a_stable_section() {
        for shape in SHAPES {
            for sample_rate_hertz in [0.1, 1.0, 1.5, 2.03, 3.0] {
                for quality_factor in [0.433, 0.707, 10.0] {
                    let section = BiquadCoefficients::design(
                        shape,
                        sample_rate_hertz,
                        1000.0,
                        quality_factor,
                        6.0,
                    );
                    assert!(
                        section.is_stable(),
                        "{shape:?} at {sample_rate_hertz}: {section:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn each_shape_meets_the_cookbook_at_its_frequency_and_at_the_band_edges() {
        let design = |shape, hertz, q, decibels| {
            BiquadCoefficients::design(shape, RATE_HERTZ, hertz, q, decibels)
        };
        let nyquist_hertz = RATE_HERTZ / 2.0;
        for decibels in [6.0, -9.0, 24.0] {
            let peak = design(BiquadShape::Peak, 1000.0, 2.0, decibels);
            assert_close(
                peak.magnitude_at(1000.0, RATE_HERTZ),
                ratio(decibels),
                "peak",
            );
        }
        let low = design(BiquadShape::LowShelf, 200.0, 0.707, 12.0);
        assert_close(
            low.magnitude_at(200.0, RATE_HERTZ),
            ratio(6.0),
            "low shelf at 200 Hz",
        );
        assert_close(
            low.magnitude_at(0.0, RATE_HERTZ),
            ratio(12.0),
            "low shelf at 0 Hz",
        );
        assert_close(
            low.magnitude_at(nyquist_hertz, RATE_HERTZ),
            1.0,
            "low shelf at Nyquist",
        );
        let high = design(BiquadShape::HighShelf, 5000.0, 0.707, -12.0);
        assert_close(
            high.magnitude_at(5000.0, RATE_HERTZ),
            ratio(-6.0),
            "high shelf",
        );
        assert_close(
            high.magnitude_at(nyquist_hertz, RATE_HERTZ),
            ratio(-12.0),
            "at Nyquist",
        );
        assert_close(
            high.magnitude_at(0.0, RATE_HERTZ),
            1.0,
            "high shelf at 0 Hz",
        );
        for q in [0.5, 0.707, 4.0] {
            let low_pass = design(BiquadShape::LowPass, 2000.0, q, 0.0);
            assert_close(
                low_pass.magnitude_at(2000.0, RATE_HERTZ),
                q,
                "low pass corner",
            );
            assert_close(
                low_pass.magnitude_at(0.0, RATE_HERTZ),
                1.0,
                "low pass at 0 Hz",
            );
            let high_pass = design(BiquadShape::HighPass, 300.0, q, 0.0);
            assert_close(
                high_pass.magnitude_at(300.0, RATE_HERTZ),
                q,
                "high pass corner",
            );
            assert_close(
                high_pass.magnitude_at(nyquist_hertz, RATE_HERTZ),
                1.0,
                "at Nyquist",
            );
        }
    }

    #[test]
    fn a_peak_or_shelf_at_0_db_passes_every_sample_bit_exact() {
        for shape in [
            BiquadShape::Peak,
            BiquadShape::LowShelf,
            BiquadShape::HighShelf,
        ] {
            for (hertz, q) in [(20.0, 0.1), (1000.0, 0.707), (20_000.0, 50.0)] {
                let identity = BiquadCoefficients::design(shape, RATE_HERTZ, hertz, q, 0.0);
                assert!(identity.is_identity(), "{shape:?} at {hertz} Hz");
                let mut state = BiquadState::default();
                for n in 0..4096 {
                    let x = f64::from((n as f32 * 0.37).sin());
                    assert_eq!(state.process(&identity, x).to_bits(), x.to_bits());
                }
            }
        }
    }

    #[test]
    fn extreme_quality_factors_and_frequencies_stay_stable_and_finite() {
        let mut checked = 0;
        for shape in SHAPES {
            for hertz in [0.1, 1.0, 20.0, 1000.0, 0.49 * RATE_HERTZ, 0.7 * RATE_HERTZ] {
                for q in [1e-6, 0.01, 0.707, 1000.0, 1e9] {
                    for decibels in [-48.0, 24.0] {
                        let c = BiquadCoefficients::design(shape, RATE_HERTZ, hertz, q, decibels);
                        assert!(
                            c.is_stable(),
                            "{shape:?} {hertz} Hz Q {q} {decibels} dB: {c:?}"
                        );
                        let mut state = BiquadState::default();
                        let mut loudest = 0.0_f64;
                        for n in 0..48_000 {
                            let y = state.process(&c, if n == 0 { 1.0 } else { 0.0 });
                            assert!(y.is_finite(), "{shape:?} {hertz} Hz Q {q}: sample {n}");
                            loudest = loudest.max(y.abs());
                        }
                        assert!(loudest < 1e4, "{shape:?} {hertz} Hz Q {q}: {loudest}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 5 * 6 * 5 * 2);
    }

    #[test]
    fn non_finite_design_inputs_fall_back_to_finite_sections() {
        for shape in SHAPES {
            let c = BiquadCoefficients::design(shape, f64::NAN, f64::INFINITY, f64::NAN, 6.0);
            assert!(c.is_stable() && c.b0.is_finite(), "{shape:?}: {c:?}");
        }
    }

    #[test]
    fn the_flush_leaves_an_exact_zero_after_silence() {
        let c = BiquadCoefficients::design(BiquadShape::LowPass, RATE_HERTZ, 20.0, 0.707, 0.0);
        let mut flushed = BiquadState::default();
        flushed.process(&c, 1.0);
        let mut early = None;
        let mut reached_zero = false;
        for n in 1..(12 * 48_000) {
            flushed.process(&c, 0.0);
            if n == 2400 {
                early = Some(flushed);
            }
            if flushed.is_silent() {
                reached_zero = true;
                break;
            }
        }
        let early = early.expect("early state");
        assert!(!early.is_silent() && early.first.abs() > DENORMAL_FLUSH);
        assert!(reached_zero && flushed.is_silent());
    }

    #[test]
    fn biquad_eq_recovers_from_non_finite_input() {
        let mut eq = BiquadEq::new(RATE_HERTZ);
        let boost = ShelfEqParams {
            enabled: true,
            high_gain_db: 6.0,
            low_gain_db: 6.0,
            ..ShelfEqParams::default()
        };
        assert!(eq.configure(&boost));
        let mut block = [0.5_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];
        eq.process_in_place(&mut block, boost.amount);
        assert!(block.iter().all(|s| s.is_finite()), "{block:?}");
        let mut later = [0.5_f32; 64];
        eq.process_in_place(&mut later, boost.amount);
        assert!(later.iter().all(|s| s.is_finite() && *s != 0.0));
    }

    #[test]
    fn biquad_eq_boosts_high_shelf_and_bypasses_when_disabled() {
        let mut eq = BiquadEq::new(RATE_HERTZ);
        let off = ShelfEqParams::default();
        assert!(!eq.configure(&off));

        let boost = ShelfEqParams {
            enabled: true,
            high_gain_db: 12.0,
            high_cutoff_hz: 4000.0,
            low_gain_db: -6.0,
            low_cutoff_hz: 200.0,
            q_factor: std::f64::consts::FRAC_1_SQRT_2,
            amount: 1.0,
        };
        assert!(eq.configure(&boost));
        let mut high_tone: Vec<f32> = (0..4096)
            .map(|n| {
                (2.0 * std::f64::consts::PI * 10_000.0 * n as f64 / RATE_HERTZ).sin() as f32 * 0.2
            })
            .collect();
        eq.process_in_place(&mut high_tone, boost.amount);
        let steady_peak = high_tone[2048..]
            .iter()
            .fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!(
            steady_peak > 0.6,
            "12 dB high shelf should boost 10 kHz tone ~4x, got {steady_peak}"
        );
    }
}
