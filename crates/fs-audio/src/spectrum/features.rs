//! Spectral features: centroid, 85% rolloff, flatness, flux, window RMS, and bass/mid/high band
//! power, taken in one pass over the linear magnitudes before warping.

use serde::{Deserialize, Serialize};

use super::isa::kernel;
use super::level::log2_approx;

/// The level given for no power at all, dB.
const SILENT_DB: f32 = -240.0;

/// The least power a bin's logarithm is taken of: a silent bin counts as −240 dB.
const TINY_POWER: f32 = 1e-24;

/// The share of the power the rolloff lies above.
const ROLLOFF_SHARE: f64 = 0.85;

/// The numbers that describe one frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Features {
    /// The power-weighted mean frequency, Hz: how bright the sound is.
    pub centroid_hertz: f32,
    /// The frequency below which 85% of the power lies, Hz.
    pub rolloff_hertz: f32,
    /// The geometric over the arithmetic mean of the power: near 0 for a pure tone, ~0.56 for
    /// white noise.
    pub flatness: f32,
    /// Half-wave rectified spectral flux normalized by total magnitude.
    pub flux: f32,
    /// The RMS of the analysed window's samples, dB full scale.
    pub rms_db: f32,
    /// Power below the first parting frequency (250 Hz by default), in dB.
    pub bass_db: f32,
    /// Power between the two parting frequencies (250 Hz to 4 kHz by default), in dB.
    pub mid_db: f32,
    /// Power above the second parting frequency (4 kHz by default), in dB.
    pub high_db: f32,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            centroid_hertz: 0.0,
            rolloff_hertz: 0.0,
            flatness: 0.0,
            flux: 0.0,
            rms_db: SILENT_DB,
            bass_db: SILENT_DB,
            mid_db: SILENT_DB,
            high_db: SILENT_DB,
        }
    }
}

impl Features {
    /// Packs the eight scalar features into a fixed-order array.
    #[must_use]
    pub const fn to_array(self) -> [f32; 8] {
        [
            self.centroid_hertz,
            self.rolloff_hertz,
            self.flatness,
            self.flux,
            self.rms_db,
            self.bass_db,
            self.mid_db,
            self.high_db,
        ]
    }
}

#[derive(Clone, Copy, Default)]
struct Sums {
    power: f64,
    weighted: f64,
    magnitude: f64,
    log2_power: f64,
    rise: f64,
}

impl Sums {
    fn add(self, other: Self) -> Self {
        Self {
            power: self.power + other.power,
            weighted: self.weighted + other.weighted,
            magnitude: self.magnitude + other.magnitude,
            log2_power: self.log2_power + other.log2_power,
            rise: self.rise + other.rise,
        }
    }
}

fn band_sums(isa: super::Isa, magnitudes: &[f32], previous: &[f32], first: usize) -> Sums {
    #[cfg(target_arch = "x86_64")]
    if isa.is_avx2_fma() {
        // SAFETY: `Isa` is sealed, so `isa.is_avx2_fma()` comes only from `Isa::detect`, after the
        // CPU reported AVX2 and FMA; the two slices have equal length (`compute` slices both at
        // the same bounds).
        return unsafe { avx2::band_sums(magnitudes, previous, first) };
    }
    let _ = isa;
    band_sums_portable(magnitudes, previous, first)
}

fn band_sums_portable(magnitudes: &[f32], previous: &[f32], first: usize) -> Sums {
    let mut sums = Sums::default();
    for (k, (&m, &b)) in magnitudes.iter().zip(previous).enumerate() {
        let power = f64::from(m) * f64::from(m);
        sums.power += power;
        sums.weighted += power * (first + k) as f64;
        sums.magnitude += f64::from(m);
        sums.log2_power += f64::from(log2_approx((m * m).max(TINY_POWER)));
        sums.rise += f64::from((m - b).max(0.0));
    }
    sums
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, __m256i, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_castps_si256,
        _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps,
        _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_ps, _mm256_setzero_ps,
        _mm256_setzero_si256, _mm256_srli_epi32, _mm256_storeu_ps, _mm256_storeu_si256,
        _mm256_sub_ps,
    };

    use super::{Sums, TINY_POWER, log2_approx};

    const CHUNK: usize = 256;

    #[inline(always)]
    fn lanes(v: __m256) -> [f32; 8] {
        let mut out = [0.0_f32; 8];
        // SAFETY: `out` holds eight floats; AVX is enabled in every caller.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
        out
    }

    /// # Safety
    /// AVX2 and FMA; `previous` is at least as long as `magnitudes`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn band_sums(magnitudes: &[f32], previous: &[f32], first: usize) -> Sums {
        let mut sums = Sums::default();
        let (tiny, zero) = (_mm256_set1_ps(TINY_POWER), _mm256_setzero_ps());
        let (mantissa_bits, one_bits) = (
            _mm256_set1_epi32(0x007f_ffff),
            _mm256_set1_epi32(0x3f80_0000),
        );
        let eight = _mm256_set1_ps(8.0);
        let whole = magnitudes.len() / 8 * 8;
        let mut k = 0;
        while k < whole {
            let end = (k + CHUNK).min(whole);
            let groups = (end - k) / 8;
            let (mut power, mut weighted, mut magnitude, mut rise) = (zero, zero, zero, zero);
            let (mut exponents, mut mantissas): (__m256i, __m256) =
                (_mm256_setzero_si256(), _mm256_set1_ps(1.0));
            let at = (first + k) as f32;
            let mut index = _mm256_setr_ps(
                at,
                at + 1.0,
                at + 2.0,
                at + 3.0,
                at + 4.0,
                at + 5.0,
                at + 6.0,
                at + 7.0,
            );
            while k < end {
                // SAFETY: `k + 8 ≤ whole ≤ magnitudes.len() ≤ previous.len()`.
                let (m, b) = unsafe {
                    (
                        _mm256_loadu_ps(magnitudes.as_ptr().add(k)),
                        _mm256_loadu_ps(previous.as_ptr().add(k)),
                    )
                };
                let p = _mm256_mul_ps(m, m);
                power = _mm256_add_ps(power, p);
                weighted = _mm256_fmadd_ps(p, index, weighted);
                magnitude = _mm256_add_ps(magnitude, m);
                rise = _mm256_add_ps(rise, _mm256_max_ps(_mm256_sub_ps(m, b), zero));
                let bits = _mm256_castps_si256(_mm256_max_ps(p, tiny));
                exponents = _mm256_add_epi32(exponents, _mm256_srli_epi32::<23>(bits));
                let mantissa = _mm256_castsi256_ps(_mm256_or_si256(
                    _mm256_and_si256(bits, mantissa_bits),
                    one_bits,
                ));
                mantissas = _mm256_mul_ps(mantissas, mantissa);
                index = _mm256_add_ps(index, eight);
                k += 8;
            }
            let mut exponent_lanes = [0_i32; 8];
            // SAFETY: `exponent_lanes` holds 8 i32 words.
            unsafe { _mm256_storeu_si256(exponent_lanes.as_mut_ptr().cast(), exponents) };
            let bias = 127 * groups as i32;
            for (lane, &product) in lanes(mantissas).iter().enumerate() {
                sums.log2_power +=
                    f64::from(exponent_lanes[lane] - bias) + f64::from(log2_approx(product));
            }
            sums.power += lanes(power).iter().map(|&v| f64::from(v)).sum::<f64>();
            sums.weighted += lanes(weighted).iter().map(|&v| f64::from(v)).sum::<f64>();
            sums.magnitude += lanes(magnitude).iter().map(|&v| f64::from(v)).sum::<f64>();
            sums.rise += lanes(rise).iter().map(|&v| f64::from(v)).sum::<f64>();
        }
        let tail =
            super::band_sums_portable(&magnitudes[whole..], &previous[whole..], first + whole);
        Sums {
            power: sums.power + tail.power,
            weighted: sums.weighted + tail.weighted,
            magnitude: sums.magnitude + tail.magnitude,
            log2_power: sums.log2_power + tail.log2_power,
            rise: sums.rise + tail.rise,
        }
    }
}

kernel! {
    /// The first bin at which the running power reaches `target`.
    fn rolloff_bin(magnitudes: &[f32], target: f64) -> usize {
        let mut reached = 0.0_f64;
        let mut bin = 0;
        for block in magnitudes.chunks(64) {
            let mut lanes = [0.0_f32; 8];
            let (body, tail) = block.as_chunks::<8>();
            for m8 in body {
                for lane in 0..8 {
                    lanes[lane] += m8[lane] * m8[lane];
                }
            }
            let block_power = lanes.iter().map(|&p| f64::from(p)).sum::<f64>()
                + tail.iter().map(|&m| f64::from(m) * f64::from(m)).sum::<f64>();
            if reached + block_power >= target {
                for &m in block {
                    reached += f64::from(m) * f64::from(m);
                    if reached >= target {
                        return bin;
                    }
                    bin += 1;
                }
                return bin;
            }
            reached += block_power;
            bin += block.len();
        }
        bin
    }
}

kernel! {
    /// The mean of the squares of `samples`.
    fn mean_square(samples: &[f32]) -> f64 {
        let mut lanes = [0.0_f32; 8];
        let mut total = 0.0_f64;
        for chunk in samples.chunks(512) {
            let (body, tail) = chunk.as_chunks::<8>();
            for s8 in body {
                for lane in 0..8 {
                    lanes[lane] += s8[lane] * s8[lane];
                }
            }
            total += lanes.iter().map(|&p| f64::from(p)).sum::<f64>()
                + tail.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>();
            lanes = [0.0; 8];
        }
        total / samples.len().max(1) as f64
    }
}

#[must_use]
pub(super) fn compute(
    isa: super::Isa,
    magnitudes: &[f32],
    previous: Option<&[f32]>,
    bin_hz: f64,
    window: &[f32],
    bands_hz: [f64; 2],
) -> Features {
    let n = magnitudes.len();
    let mut features = Features::default();
    let square = mean_square(isa, window);
    if square > 0.0 {
        features.rms_db = (10.0 * square.log10()) as f32;
    }
    if n == 0 || bin_hz <= 0.0 {
        return features;
    }
    let before = previous.filter(|p| p.len() == n).unwrap_or(magnitudes);
    let edge = |hz: f64| ((hz / bin_hz) as usize + 1).min(n);
    let (bass_end, mid_end) = (edge(bands_hz[0]), edge(bands_hz[1]).max(edge(bands_hz[0])));
    let bands = [(0, bass_end), (bass_end, mid_end), (mid_end, n)]
        .map(|(a, b)| band_sums(isa, &magnitudes[a..b], &before[a..b], a));
    let total = bands[0].add(bands[1]).add(bands[2]);
    let db = |power: f64| {
        if power > 1e-24 {
            (10.0 * power.log10()) as f32
        } else {
            SILENT_DB
        }
    };
    (features.bass_db, features.mid_db, features.high_db) =
        (db(bands[0].power), db(bands[1].power), db(bands[2].power));
    if total.power > 0.0 {
        features.centroid_hertz = (total.weighted / total.power * bin_hz) as f32;
        let bin = rolloff_bin(isa, magnitudes, ROLLOFF_SHARE * total.power);
        features.rolloff_hertz = (bin.min(n - 1) as f64 * bin_hz) as f32;
        let geometric = (total.log2_power / n as f64).exp2();
        features.flatness = (geometric / (total.power / n as f64)).clamp(0.0, 1.0) as f32;
    }
    if previous.is_some() && total.magnitude > 0.0 {
        features.flux = (total.rise / total.magnitude) as f32;
    }
    features
}
