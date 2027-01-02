//! Analysis windows.
//!
//! The windows are symmetric: the denominator is `len − 1`, so a Hann window ends on zero at both
//! ends. That is the usual choice when the window is zero-padded into a longer FFT. The
//! normalization is folded into the coefficients, so it costs nothing per sample.

use serde::{Deserialize, Serialize};

use super::isa::{Isa, kernel};

/// The window's shape.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowKind {
    /// No taper.
    Rectangular,
    /// Hann, a raised cosine.
    Hann,
    /// Hamming.
    Hamming,
    /// Blackman, three terms.
    Blackman,
    /// Blackman-Harris, four terms.
    BlackmanHarris,
    /// Kaiser, with its β set by hand or designed from the display's dB floor.
    Kaiser(KaiserBeta),
}

/// How a Kaiser window's β is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KaiserBeta {
    /// This β.
    Manual(f32),
    /// The β whose highest sidelobe sits `floor_db` below the main lobe. This gives the sharpest
    /// main lobe a display with that dB floor can use (Kaiser and Schafer's formula for spectrum
    /// analysis).
    Auto {
        /// The display's dynamic range, dB.
        floor_db: f32,
    },
}

/// How the window's gain is normalized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Normalization {
    /// The window's mean is 1: a sine of amplitude A on a bin reads A·len/2.
    CoherentGain,
    /// A sine of amplitude 1 on a bin reads 1.
    FullScale,
}

/// A planned window: its coefficients, with the normalization folded in.
#[derive(Clone, Debug)]
pub struct Window {
    coefficients: Vec<f32>,
    beta: Option<f32>,
    full_scale: f32,
}

impl Window {
    /// Plans a window of `len` samples (`len ≥ 1`).
    #[must_use]
    pub fn new(kind: WindowKind, len: usize, normalization: Normalization) -> Self {
        Self::with_gain(kind, len, normalization, 1.0)
    }

    /// Plans a window whose coefficients also carry `gain`, such as a Multi-FFT layer's share of
    /// the average: folded in, it costs nothing per sample. [`Window::full_scale_reading`] stays
    /// the normalization's alone. A gain of 1 gives exactly [`Window::new`]'s coefficients.
    #[must_use]
    pub fn with_gain(
        kind: WindowKind,
        len: usize,
        normalization: Normalization,
        gain: f64,
    ) -> Self {
        let len = len.max(1);
        let beta = match kind {
            WindowKind::Kaiser(KaiserBeta::Manual(beta)) => Some(f64::from(beta).max(0.0)),
            WindowKind::Kaiser(KaiserBeta::Auto { floor_db }) => {
                Some(kaiser_beta_for_sidelobes(f64::from(floor_db)))
            }
            _ => None,
        };
        let shape = |n: usize| -> f64 {
            if len == 1 {
                return 1.0;
            }
            let x = n as f64 / (len - 1) as f64;
            let tau = std::f64::consts::TAU;
            match kind {
                WindowKind::Rectangular => 1.0,
                WindowKind::Hann => 0.5 - 0.5 * (tau * x).cos(),
                WindowKind::Hamming => 0.54 - 0.46 * (tau * x).cos(),
                WindowKind::Blackman => 0.42 - 0.5 * (tau * x).cos() + 0.08 * (2.0 * tau * x).cos(),
                WindowKind::BlackmanHarris => {
                    0.35875 - 0.48829 * (tau * x).cos() + 0.14128 * (2.0 * tau * x).cos()
                        - 0.01168 * (3.0 * tau * x).cos()
                }
                WindowKind::Kaiser(_) => {
                    let beta = beta.unwrap_or(0.0);
                    let r = 2.0 * x - 1.0;
                    bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
                }
            }
        };
        let raw: Vec<f64> = (0..len).map(shape).collect();
        let sum: f64 = raw.iter().sum();
        let (scale, full_scale) = match normalization {
            Normalization::CoherentGain => (len as f64 / sum, len as f64 / 2.0),
            Normalization::FullScale => (2.0 / sum, 1.0),
        };
        Self {
            coefficients: raw.iter().map(|w| (w * scale * gain) as f32).collect(),
            beta: beta.map(|b| b as f32),
            full_scale: full_scale as f32,
        }
    }

    /// Its length, in samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.coefficients.len()
    }

    /// Whether it has no samples (never: a window has at least one).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// The coefficients, normalization included.
    #[must_use]
    pub fn coefficients(&self) -> &[f32] {
        &self.coefficients
    }

    /// The β a Kaiser window uses; `None` for the other shapes.
    #[must_use]
    pub fn kaiser_beta(&self) -> Option<f32> {
        self.beta
    }

    /// What a sine of amplitude 1, centred on a bin, reads there: the 0 dBFS reference.
    #[must_use]
    pub fn full_scale_reading(&self) -> f32 {
        self.full_scale
    }

    /// Writes `samples × window` into `out`. When there are fewer samples than the window (the
    /// first frames of a stream), they are the newest ones: they take the window's last
    /// coefficients, and `out` must be exactly as long as `samples`.
    pub fn apply(&self, isa: Isa, samples: &[f32], out: &mut [f32]) {
        let skip = self.coefficients.len().saturating_sub(samples.len());
        multiply(isa, &self.coefficients[skip..], samples, out);
    }
}

kernel! {
    /// `out[i] = a[i] × b[i]` over the shortest of the three.
    fn multiply(a: &[f32], b: &[f32], out: &mut [f32]) {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x * y;
        }
    }
}

/// The modified Bessel function of the first kind, order 0, by its power series.
#[must_use]
pub fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let (mut sum, mut term, mut k) = (1.0_f64, 1.0_f64, 1.0_f64);
    while term > sum * 1e-17 {
        term *= (half / k) * (half / k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// The Kaiser β whose highest sidelobe sits `floor_db` below the main lobe (Kaiser and Schafer,
/// "On the use of the I0-sinh window for spectrum analysis", 1980).
#[must_use]
pub fn kaiser_beta_for_sidelobes(floor_db: f64) -> f64 {
    let a = floor_db;
    if a <= 13.26 {
        0.0
    } else if a <= 60.0 {
        0.76609 * (a - 13.26).powf(0.4) + 0.09834 * (a - 13.26)
    } else {
        0.12438 * (a + 6.3)
    }
}
