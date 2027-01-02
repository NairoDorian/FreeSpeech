//! Levels: the peak of a frame, and magnitude to dB.
//!
//! dB uses a table-free, division-free log2 polynomial fitted by least squares on Chebyshev nodes
//! (`x ∈ [1/√2 − 1, √2 − 1]`), matching `f64::log10` to better than `5e-5` dB across `1e-12..1e12`.

use std::f32::consts::LOG10_2;

use serde::{Deserialize, Serialize};

use super::isa::{Isa, kernel};

/// What the output values are.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// The magnitude itself.
    Linear,
    /// dB against `reference`, never below `−range_db`.
    Db {
        /// What 0 dB is.
        reference: DbReference,
        /// The display's dynamic range, dB (above 0).
        range_db: f32,
    },
    /// dB as above, mapped to 0…1: `−range_db` → 0, the reference → 1.
    DbNormalized {
        /// What 0 dB is.
        reference: DbReference,
        /// The display's dynamic range, dB (above 0).
        range_db: f32,
    },
}

/// What 0 dB is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DbReference {
    /// The loudest bin of this frame.
    FramePeak,
    /// A sine of amplitude 1: absolute, 0 dBFS.
    FullScale,
}

/// The loudest output bin of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Peak {
    /// Its index (the first, if several are equal).
    pub bin: usize,
    /// Its magnitude, before any dB conversion.
    pub value: f32,
}

/// dB per unit of log2: `20 · log10(2)`.
const DB_PER_LOG2: f32 = 20.0 * LOG10_2;

/// The bits of `1/√2`: subtracting them centres the mantissa on 1, in `[1/√2, √2)`.
const CENTRE: i32 = 0x3f35_04f3;

/// The polynomial P of `log2(1 + x) = x · P(x)`, highest degree first.
const P: [f32; 7] = [
    0.172_128_74,
    -0.269_506_28,
    0.295_633_6,
    -0.359_350_65,
    0.480_629_15,
    -0.721_364,
    1.442_696_5,
];

/// log2 of `x > 0`, table-free and division-free. `log2_approx(0) ≈ −127`.
#[inline(always)]
#[must_use]
pub fn log2_approx(x: f32) -> f32 {
    let t = (x.to_bits() as i32).wrapping_sub(CENTRE);
    let exponent = t >> 23;
    let m = f32::from_bits(((t & 0x007f_ffff) + CENTRE) as u32);
    let x = m - 1.0;
    let mut p = P[0];
    for &c in &P[1..] {
        p = p * x + c;
    }
    x * p + exponent as f32
}

/// `20 · log10(x)`, table-free.
#[inline(always)]
#[must_use]
pub fn fast_db(x: f32) -> f32 {
    DB_PER_LOG2 * log2_approx(x)
}

/// The loudest value and its first index; `Peak::default()` for an empty frame.
#[must_use]
pub fn peak(isa: Isa, values: &[f32]) -> Peak {
    #[cfg(target_arch = "x86_64")]
    if isa.is_avx2_fma() {
        // SAFETY: `Isa` is sealed, so `isa.is_avx2_fma()` guarantees the CPU reported AVX2 and FMA.
        return unsafe { avx2::peak(values) };
    }
    peak_portable(isa, values)
}

/// Converts magnitudes to dB against `reference`, in place, clamped at `−range_db`; with
/// `normalized`, maps `−range_db…0` to `0…1`.
pub fn to_db(isa: Isa, values: &mut [f32], reference: f32, range_db: f32, normalized: bool) {
    #[cfg(target_arch = "x86_64")]
    if isa.is_avx2_fma() {
        // SAFETY: `Isa` is sealed, so `isa.is_avx2_fma()` guarantees the CPU reported AVX2 and FMA.
        unsafe { avx2::to_db(values, reference, range_db, normalized) };
        return;
    }
    to_db_portable(isa, values, reference, range_db, normalized);
}

kernel! {
    /// [`peak`] for any CPU.
    fn peak_portable(values: &[f32]) -> Peak {
        if values.is_empty() {
            return Peak::default();
        }
        let (chunks, rest) = values.as_chunks::<8>();
        let mut best = [f32::NEG_INFINITY; 8];
        let mut seen = [0_u32; 8];
        for (chunk, values) in chunks.iter().enumerate() {
            let chunk = chunk as u32;
            for ((b, s), &v) in best.iter_mut().zip(seen.iter_mut()).zip(values) {
                let better = v > *b;
                *b = if better { v } else { *b };
                *s = if better { chunk } else { *s };
            }
        }
        let mut peak = Peak { bin: 0, value: f32::NEG_INFINITY };
        let lanes = best.iter().zip(&seen).enumerate().map(|(lane, (&v, &c))| (c as usize * 8 + lane, v));
        let tail = rest.iter().enumerate().map(|(i, &v)| (chunks.len() * 8 + i, v));
        for (bin, value) in lanes.chain(tail) {
            if value > peak.value || (value == peak.value && bin < peak.bin) {
                peak = Peak { bin, value };
            }
        }
        peak
    }
}

kernel! {
    /// [`to_db`] for any CPU.
    fn to_db_portable(values: &mut [f32], reference: f32, range_db: f32, normalized: bool) {
        let offset = log2_approx(reference.max(f32::MIN_POSITIVE));
        let floor = -range_db;
        let scale = 1.0 / range_db;
        if normalized {
            for v in &mut *values {
                let db = (DB_PER_LOG2 * (log2_approx(*v) - offset)).max(floor);
                *v = ((db - floor) * scale).min(1.0);
            }
        } else {
            for v in &mut *values {
                *v = (DB_PER_LOG2 * (log2_approx(*v) - offset)).max(floor);
            }
        }
    }
}

/// The AVX2 + FMA level kernels.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GT_OQ, _mm256_add_epi32, _mm256_and_si256, _mm256_blendv_ps,
        _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtepi32_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_movemask_ps,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_srai_epi32, _mm256_storeu_ps,
        _mm256_sub_epi32, _mm256_sub_ps,
    };

    use super::{CENTRE, DB_PER_LOG2, P, Peak, log2_approx};

    /// Floats per chunk of the first pass: 32 vectors, four chains of eight.
    const CHUNK: usize = 256;

    /// One-pass + one-chunk AVX2 peak finder.
    ///
    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn peak(values: &[f32]) -> Peak {
        if values.is_empty() {
            return Peak::default();
        }
        let (chunks, rest) = values.as_chunks::<CHUNK>();
        let mut best = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut seen = _mm256_setzero_ps();
        for (c, chunk) in chunks.iter().enumerate() {
            let mut chains = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
            for step in chunk.as_chunks::<32>().0 {
                for (chain, m) in chains.iter_mut().enumerate() {
                    // SAFETY: a step is 32 floats; `chain · 8 + 8 ≤ 32`.
                    *m =
                        _mm256_max_ps(*m, unsafe { _mm256_loadu_ps(step.as_ptr().add(chain * 8)) });
                }
            }
            let chunk_max = _mm256_max_ps(
                _mm256_max_ps(chains[0], chains[1]),
                _mm256_max_ps(chains[2], chains[3]),
            );
            let greater = _mm256_cmp_ps::<_CMP_GT_OQ>(chunk_max, best);
            best = _mm256_max_ps(best, chunk_max);
            seen = _mm256_blendv_ps(
                seen,
                _mm256_castsi256_ps(_mm256_set1_epi32(c as i32)),
                greater,
            );
        }
        let (mut lane_best, mut lane_seen) = ([0.0_f32; 8], [0.0_f32; 8]);
        // SAFETY: both arrays hold 8 floats.
        unsafe {
            _mm256_storeu_ps(lane_best.as_mut_ptr(), best);
            _mm256_storeu_ps(lane_seen.as_mut_ptr(), seen);
        }
        let value = lane_best.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rest_value = rest.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if chunks.is_empty() || rest_value > value {
            let bin = rest.iter().position(|&v| v == rest_value).unwrap_or(0);
            return Peak {
                bin: chunks.len() * CHUNK + bin,
                value: rest_value,
            };
        }
        let chunk = lane_best
            .iter()
            .zip(&lane_seen)
            .filter(|&(&b, _)| b == value)
            .map(|(_, &s)| s.to_bits() as usize)
            .min()
            .unwrap_or(0);
        let target = _mm256_set1_ps(value);
        let (groups, _) = chunks[chunk].as_chunks::<8>();
        for (g, group) in groups.iter().enumerate() {
            // SAFETY: a group is 8 floats.
            let equal =
                _mm256_cmp_ps::<_CMP_EQ_OQ>(unsafe { _mm256_loadu_ps(group.as_ptr()) }, target);
            let mask = _mm256_movemask_ps(equal);
            if mask != 0 {
                return Peak {
                    bin: chunk * CHUNK + g * 8 + mask.trailing_zeros() as usize,
                    value,
                };
            }
        }
        Peak {
            bin: chunk * CHUNK,
            value,
        }
    }

    /// dB in place, with every constant folded into the polynomial.
    ///
    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn to_db(
        values: &mut [f32],
        reference: f32,
        range_db: f32,
        normalized: bool,
    ) {
        let offset = log2_approx(reference.max(f32::MIN_POSITIVE));
        let floor = -range_db;
        let (gain, shift, lo, hi) = if normalized {
            (1.0 / range_db, floor, 0.0, 1.0)
        } else {
            (1.0, 0.0, floor, f32::INFINITY)
        };
        let k = DB_PER_LOG2 * gain;
        let c = (-DB_PER_LOG2 * offset - shift) * gain;
        let coefficients = P.map(|p| _mm256_set1_ps(p * k));
        let (ke, kc, vlo, vhi) = (
            _mm256_set1_ps(k),
            _mm256_set1_ps(c),
            _mm256_set1_ps(lo),
            _mm256_set1_ps(hi),
        );
        let (centre, mantissa_mask, one) = (
            _mm256_set1_epi32(CENTRE),
            _mm256_set1_epi32(0x007f_ffff),
            _mm256_set1_ps(1.0),
        );

        let (blocks, rest) = values.as_chunks_mut::<8>();
        for block in blocks {
            let ptr = block.as_mut_ptr();
            // SAFETY: a block is 8 floats.
            let v = unsafe { _mm256_loadu_ps(ptr) };
            let t = _mm256_sub_epi32(_mm256_castps_si256(v), centre);
            let e = _mm256_cvtepi32_ps(_mm256_srai_epi32::<23>(t));
            let m =
                _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(t, mantissa_mask), centre));
            let x = _mm256_sub_ps(m, one);
            let mut p = coefficients[0];
            for &coefficient in &coefficients[1..] {
                p = _mm256_fmadd_ps(p, x, coefficient);
            }
            let y = _mm256_fmadd_ps(x, p, _mm256_fmadd_ps(e, ke, kc));
            // SAFETY: a block is 8 floats.
            unsafe { _mm256_storeu_ps(ptr, _mm256_min_ps(_mm256_max_ps(y, vlo), vhi)) };
        }
        for v in rest {
            let db = (DB_PER_LOG2 * (log2_approx(*v) - offset)).max(floor);
            *v = if normalized {
                ((db - floor) / range_db).min(1.0)
            } else {
                db
            };
        }
    }
}
