//! The real FFT: a complex FFT of half the size (`rustfft`, AVX chosen at run time), then one pass
//! that untangles the real spectrum.
//!
//! **The maths.** With `z[n] = x[2n] + i·x[2n+1]`, `Z = FFT_M(z)`, `M = N/2`, and `Z[M] = Z[0]`,
//! for each `k` let `A = Z[k]` and `B = conj(Z[M − k])`:
//! - `E = (A + B)/2` and `D = (A − B)/2`;
//! - `T = W^k · (−i·D)`, with `W = e^{−2πi/N}`;
//! - then `X[k] = E + T` and `X[M − k] = conj(E − T)`.

use std::sync::Arc;

pub use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use super::isa::Isa;

/// A planned forward real FFT of a fixed size, with its buffers.
pub struct RealFft {
    size: usize,
    fft: Arc<dyn Fft<f32>>,
    input: Vec<f32>,
    half: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// `W^k` for `k = 0 … M/2`: read only, so the transforms of one size share them
    /// ([`RealFft::another_sharing_its_plan`]).
    twiddles: Arc<[Complex32]>,
    output: Vec<Complex32>,
}

impl RealFft {
    /// Plans a forward real FFT of `size` points.
    ///
    /// # Panics
    /// If `size` is odd or below 4.
    #[must_use]
    pub fn new(size: usize) -> Self {
        assert!(
            size >= 4 && size.is_multiple_of(2),
            "a real FFT of {size} points: the size must be even and at least 4"
        );
        let m = size / 2;
        let fft = FftPlanner::<f32>::new().plan_fft_forward(m);
        let scratch = vec![Complex32::default(); fft.get_outofplace_scratch_len()];
        let twiddles = (0..=m / 2)
            .map(|k| {
                let angle = -std::f64::consts::TAU * k as f64 / size as f64;
                Complex32::new(angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        Self {
            size,
            fft,
            input: vec![0.0; size],
            half: vec![Complex32::default(); m],
            scratch,
            twiddles,
            output: vec![Complex32::default(); m + 1],
        }
    }

    /// Another transform of the same size, which shares this one's plan and twiddles (both read
    /// only) and has buffers of its own: what lets several windows of one FFT size be transformed
    /// at once, on several threads, each giving what this one would, bit for bit.
    #[must_use]
    pub fn another_sharing_its_plan(&self) -> Self {
        let m = self.size / 2;
        Self {
            size: self.size,
            fft: Arc::clone(&self.fft),
            input: vec![0.0; self.size],
            half: vec![Complex32::default(); m],
            scratch: vec![Complex32::default(); self.scratch.len()],
            twiddles: Arc::clone(&self.twiddles),
            output: vec![Complex32::default(); m + 1],
        }
    }

    /// The transform's size, in real samples.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The input, `size` samples. The transform uses it as scratch, so it is rewritten every
    /// frame.
    pub fn input_mut(&mut self) -> &mut [f32] {
        &mut self.input
    }

    /// The complex FFT of the input, read as `size/2` complex pairs, into `half`.
    fn transform(&mut self) {
        // SAFETY: `Complex32` is `#[repr(C)] { re: f32, im: f32 }`, two `f32` with `f32`'s
        // alignment, so `size` reals are `size/2` complex values in place.
        let z = unsafe {
            std::slice::from_raw_parts_mut(
                self.input.as_mut_ptr().cast::<Complex32>(),
                self.size / 2,
            )
        };
        self.fft
            .process_outofplace_with_scratch(z, &mut self.half, &mut self.scratch);
    }

    /// Runs the transform into [`output`](Self::output): `size/2 + 1` complex bins, DC to
    /// Nyquist.
    pub fn run(&mut self) {
        self.transform();
        let (z, w, x) = (&self.half, &self.twiddles, &mut self.output);
        let m = z.len();
        x[0] = Complex32::new(z[0].re + z[0].im, 0.0);
        x[m] = Complex32::new(z[0].re - z[0].im, 0.0);
        for k in 1..=m / 2 {
            let (low, high) = untangle(z[k], z[m - k], w[k]);
            x[k] = low;
            x[m - k] = high.conj();
        }
    }

    /// The last [`run`](Self::run)'s bins.
    #[must_use]
    pub fn output(&self) -> &[Complex32] {
        &self.output
    }

    /// Runs the transform and writes `|X[k]|` into `out` (`size/2 + 1` values), the untangling
    /// and the magnitude fused into one pass.
    ///
    /// # Panics
    /// If `out` is not `size/2 + 1` long.
    pub fn magnitudes(&mut self, isa: Isa, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.size / 2 + 1,
            "magnitudes of a {}-point FFT",
            self.size
        );
        self.transform();
        let (z, w) = (&self.half, &self.twiddles);
        let m = z.len();
        out[0] = (z[0].re + z[0].im).abs();
        out[m] = (z[0].re - z[0].im).abs();
        let mut k = 1;
        #[cfg(target_arch = "x86_64")]
        if isa.is_avx2_fma() {
            // SAFETY: `Isa` is sealed, so `isa.is_avx2_fma()` guarantees the CPU has AVX2 and FMA;
            // `z`, `w`, and `out` have the planned lengths `M`, `M/2 + 1`, and `M + 1`.
            k = unsafe { avx2::magnitudes(z, w, out) };
        }
        let _ = isa;
        while k <= m / 2 {
            let (low, high) = untangle(z[k], z[m - k], w[k]);
            out[k] = (low.re * low.re + low.im * low.im).sqrt();
            out[m - k] = (high.re * high.re + high.im * high.im).sqrt();
            k += 1;
        }
    }
}

/// `(E + T, E − T)` for `A = Z[k]`, `Z[M − k]`, and `W^k`: `X[k]`, and the conjugate of
/// `X[M − k]`.
#[inline(always)]
fn untangle(a: Complex32, mirror: Complex32, w: Complex32) -> (Complex32, Complex32) {
    let b = mirror.conj();
    let e = (a + b) * 0.5;
    let d = (a - b) * 0.5;
    let t = w * Complex32::new(d.im, -d.re);
    (e + t, e - t)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_castsi256_ps,
        _mm256_fmaddsub_ps, _mm256_hadd_ps, _mm256_loadu_ps, _mm256_movehdup_ps,
        _mm256_moveldup_ps, _mm256_mul_ps, _mm256_permute_ps, _mm256_permute2f128_ps,
        _mm256_permute4x64_pd, _mm256_permutevar8x32_ps, _mm256_set1_ps, _mm256_setr_epi32,
        _mm256_sqrt_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_xor_ps,
    };

    use super::Complex32;

    /// `(E + T)²` and `(E − T)²`, per lane, for the 4 bins `k … k + 3` and their mirrors.
    ///
    /// # Safety
    /// AVX2 and FMA; `z` holds `M` values, `w` at least `k + 4`, and `4 ≤ M − k − 3`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn squares(
        z: *const f32,
        w: *const f32,
        m: usize,
        k: usize,
        conj: __m256,
    ) -> (__m256, __m256) {
        let half = _mm256_set1_ps(0.5);
        // SAFETY: the caller's contract: `k … k + 3` and `M − k − 3 … M − k` are inside `z`.
        let (a, mirror, tw) = unsafe {
            (
                _mm256_loadu_ps(z.add(2 * k)),
                _mm256_loadu_ps(z.add(2 * (m - k - 3))),
                _mm256_loadu_ps(w.add(2 * k)),
            )
        };
        let reversed = _mm256_permute_ps::<0x4E>(_mm256_permute2f128_ps::<0x01>(mirror, mirror));
        let b = _mm256_xor_ps(reversed, conj);
        let e = _mm256_mul_ps(_mm256_add_ps(a, b), half);
        let d = _mm256_mul_ps(_mm256_sub_ps(a, b), half);
        let g = _mm256_xor_ps(_mm256_permute_ps::<0xB1>(d), conj);
        let t = _mm256_fmaddsub_ps(
            _mm256_moveldup_ps(tw),
            g,
            _mm256_mul_ps(_mm256_movehdup_ps(tw), _mm256_permute_ps::<0xB1>(g)),
        );
        let (low, high) = (_mm256_add_ps(e, t), _mm256_sub_ps(e, t));
        (_mm256_mul_ps(low, low), _mm256_mul_ps(high, high))
    }

    /// `|X|` of 8 bins from the squares of two groups of 4.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn magnitudes8(first: __m256, second: __m256) -> __m256 {
        let sums = _mm256_hadd_ps(first, second);
        _mm256_sqrt_ps(_mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(
            _mm256_castps_pd(sums),
        )))
    }

    /// The untangling and the magnitude, 8 bins and their 8 mirrors at a time, from `k = 1`
    /// while the two sides stay apart. Returns the first `k` not done.
    ///
    /// # Safety
    /// AVX2 and FMA; `z.len() = M`, `w.len() = M/2 + 1`, `out.len() = M + 1`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn magnitudes(z: &[Complex32], w: &[Complex32], out: &mut [f32]) -> usize {
        let m = z.len();
        let (zp, wp, op) = (
            z.as_ptr().cast::<f32>(),
            w.as_ptr().cast::<f32>(),
            out.as_mut_ptr(),
        );
        let conj = _mm256_castsi256_ps(_mm256_setr_epi32(
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
        ));
        let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 1;
        while 2 * k + 14 < m {
            // SAFETY: by the loop condition, every load is inside `z` and `w`, and the two stores,
            // `out[k … k + 7]` and `out[M − k − 7 … M − k]`, are inside `out` and disjoint.
            unsafe {
                let (low0, high0) = squares(zp, wp, m, k, conj);
                let (low1, high1) = squares(zp, wp, m, k + 4, conj);
                _mm256_storeu_ps(op.add(k), magnitudes8(low0, low1));
                let mirrored = _mm256_permutevar8x32_ps(magnitudes8(high0, high1), reverse);
                _mm256_storeu_ps(op.add(m - k - 7), mirrored);
            }
            k += 8;
        }
        k
    }
}
