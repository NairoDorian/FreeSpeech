//! The two kernels a speech front end runs after its FFT: the power `re² + im²` of complex bins,
//! and a sparse filterbank whose bands are each one contiguous run of weights over the power bins
//! (the layout of mel and other triangular banks).

use serde::{Deserialize, Serialize};

use super::{Complex32, Isa};

/// The precision a kernel computes in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// `f32` throughout: the faster.
    #[default]
    Single,
    /// `f64` throughout, rounded once to `f32`: for wide bands, or when the result must not
    /// depend on how many bins a band covers.
    Double,
}

/// How many partial sums a band's dot product keeps.
const LANES: usize = 8;

/// `power[k] = bins[k].re² + bins[k].im²`.
///
/// # Panics
/// If `power` and `bins` differ in length.
pub fn power_spectrum(isa: Isa, precision: Precision, bins: &[Complex32], power: &mut [f32]) {
    assert_eq!(power.len(), bins.len(), "a power for each complex bin");
    #[cfg(target_arch = "x86_64")]
    let done = if isa.is_avx2_fma() {
        // SAFETY: `Isa` is sealed, so `is_avx2_fma()` guarantees the CPU has AVX2 and FMA; the
        // two slices have the same length, checked above.
        unsafe {
            match precision {
                Precision::Single => avx2::power_interleaved_single(bins, power),
                Precision::Double => avx2::power_interleaved_double(bins, power),
            }
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = isa;
        0
    };
    for (slot, bin) in power[done..].iter_mut().zip(&bins[done..]) {
        *slot = power_of(precision, bin.re, bin.im);
    }
}

#[inline(always)]
fn power_of(precision: Precision, re: f32, im: f32) -> f32 {
    match precision {
        Precision::Single => re * re + im * im,
        Precision::Double => {
            let (r, i) = (f64::from(re), f64::from(im));
            (r * r + i * i) as f32
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseBand {
    first_bin: usize,
    weights_start: usize,
    weights_len: usize,
}

/// A filterbank whose bands are each one contiguous run of weights over the bins of a power
/// spectrum.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseFilterbank {
    bin_count: usize,
    bands: Vec<SparseBand>,
    weights: Vec<f32>,
}

impl SparseFilterbank {
    /// An empty filterbank over a spectrum of `bin_count` bins.
    #[must_use]
    pub fn new(bin_count: usize) -> Self {
        Self {
            bin_count,
            bands: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Appends a band whose `weights` apply to the bins from `first_bin` on.
    ///
    /// # Panics
    /// If the run reaches past the last bin.
    pub fn push_band(&mut self, first_bin: usize, weights: &[f32]) {
        assert!(
            first_bin + weights.len() <= self.bin_count,
            "a band of {} weights from bin {first_bin} over {} bins",
            weights.len(),
            self.bin_count
        );
        self.bands.push(SparseBand {
            first_bin,
            weights_start: self.weights.len(),
            weights_len: weights.len(),
        });
        self.weights.extend_from_slice(weights);
    }

    /// The bins of the spectrum it reads.
    #[must_use]
    pub fn bin_count(&self) -> usize {
        self.bin_count
    }

    /// How many bands it has.
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// Band `band`'s first bin and its weights.
    ///
    /// # Panics
    /// If there is no band `band`.
    #[must_use]
    pub fn band(&self, band: usize) -> (usize, &[f32]) {
        let b = self.bands[band];
        (
            b.first_bin,
            &self.weights[b.weights_start..b.weights_start + b.weights_len],
        )
    }

    /// Each band's dot product with `power`, into `out`.
    ///
    /// # Panics
    /// If `power` is not [`bin_count`](Self::bin_count) long or `out` not
    /// [`band_count`](Self::band_count).
    pub fn apply(&self, isa: Isa, precision: Precision, power: &[f32], out: &mut [f32]) {
        assert_eq!(power.len(), self.bin_count, "the power of every bin");
        assert_eq!(out.len(), self.bands.len(), "an output for each band");
        #[cfg(target_arch = "x86_64")]
        if isa.is_avx2_fma() {
            // SAFETY: `Isa` is sealed, so `is_avx2_fma()` guarantees the CPU has AVX2 and FMA;
            // every band's run lies inside `weights`, and inside `power` by `push_band`'s check
            // and the length checked above.
            unsafe { avx2::apply(&self.bands, &self.weights, power, precision, out) };
            return;
        }
        let _ = isa;
        for (band, slot) in self.bands.iter().zip(out.iter_mut()) {
            let weights = &self.weights[band.weights_start..band.weights_start + band.weights_len];
            let bins = &power[band.first_bin..band.first_bin + band.weights_len];
            *slot = match precision {
                Precision::Single => dot_single(weights, bins),
                Precision::Double => dot_double(weights, bins),
            };
        }
    }
}

#[inline(always)]
fn add_rest_single(mut sum: f32, rest_a: &[f32], rest_b: &[f32]) -> f32 {
    for (x, y) in rest_a.iter().zip(rest_b) {
        sum += x * y;
    }
    sum
}

#[inline(always)]
fn add_rest_double(mut sum: f64, rest_a: &[f32], rest_b: &[f32]) -> f64 {
    for (&x, &y) in rest_a.iter().zip(rest_b) {
        sum += f64::from(x) * f64::from(y);
    }
    sum
}

fn dot_single(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    let (chunks_a, rest_a) = a.as_chunks::<LANES>();
    let (chunks_b, rest_b) = b.as_chunks::<LANES>();
    for (x, y) in chunks_a.iter().zip(chunks_b) {
        for lane in 0..LANES {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    let tree = ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7));
    add_rest_single(tree, rest_a, rest_b)
}

fn dot_double(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f64; LANES];
    let (chunks_a, rest_a) = a.as_chunks::<LANES>();
    let (chunks_b, rest_b) = b.as_chunks::<LANES>();
    for (x, y) in chunks_a.iter().zip(chunks_b) {
        for lane in 0..LANES {
            lanes[lane] += f64::from(x[lane]) * f64::from(y[lane]);
        }
    }
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    let tree = ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7));
    add_rest_double(tree, rest_a, rest_b) as f32
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64, _mm_cvtss_f32, _mm_loadu_ps,
        _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_add_ps, _mm256_castpd_ps, _mm256_castpd256_pd128, _mm256_castps_pd,
        _mm256_castps256_ps128, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_extractf128_pd,
        _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_hadd_pd, _mm256_hadd_ps, _mm256_loadu_ps,
        _mm256_mul_pd, _mm256_mul_ps, _mm256_permute4x64_pd, _mm256_setzero_pd, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    use super::{Complex32, LANES, Precision, SparseBand, add_rest_double, add_rest_single};

    /// # Safety
    /// AVX2 and FMA; `power.len() == bins.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn power_interleaved_single(bins: &[Complex32], power: &mut [f32]) -> usize {
        let (src, dst) = (bins.as_ptr().cast::<f32>(), power.as_mut_ptr());
        let mut k = 0;
        while k + 8 <= bins.len() {
            // SAFETY: bins `k … k + 7` are the 16 floats from `2k` on, inside `bins`, and
            // `power[k … k + 7]` is inside `power`, as long as `bins`.
            let (first, second) = unsafe {
                (
                    _mm256_loadu_ps(src.add(2 * k)),
                    _mm256_loadu_ps(src.add(2 * k + 8)),
                )
            };
            let sums = _mm256_hadd_ps(_mm256_mul_ps(first, first), _mm256_mul_ps(second, second));
            let ordered = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(sums)));
            // SAFETY: `power[k..k+8]` is inside `power`.
            unsafe { _mm256_storeu_ps(dst.add(k), ordered) };
            k += 8;
        }
        k
    }

    /// # Safety
    /// AVX2 and FMA; `power.len() == bins.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn power_interleaved_double(bins: &[Complex32], power: &mut [f32]) -> usize {
        let (src, dst) = (bins.as_ptr().cast::<f32>(), power.as_mut_ptr());
        let mut k = 0;
        while k + 4 <= bins.len() {
            // SAFETY: bins `k … k + 3` are the 8 floats from `2k` on, inside `bins`.
            let pairs = unsafe { _mm256_loadu_ps(src.add(2 * k)) };
            let low = _mm256_cvtps_pd(_mm256_castps256_ps128(pairs));
            let high = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(pairs));
            let sums = _mm256_hadd_pd(_mm256_mul_pd(low, low), _mm256_mul_pd(high, high));
            let ordered = _mm256_cvtpd_ps(_mm256_permute4x64_pd::<0xD8>(sums));
            // SAFETY: `power[k … k + 3]` is inside `power`, as long as `bins`.
            unsafe { _mm_storeu_ps(dst.add(k), ordered) };
            k += 4;
        }
        k
    }

    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply(
        bands: &[SparseBand],
        weights: &[f32],
        power: &[f32],
        precision: Precision,
        out: &mut [f32],
    ) {
        let runs = bands.iter().zip(out.iter_mut()).map(|(band, slot)| {
            (
                &weights[band.weights_start..band.weights_start + band.weights_len],
                &power[band.first_bin..band.first_bin + band.weights_len],
                slot,
            )
        });
        match precision {
            Precision::Single => runs.for_each(|(w, p, slot)| *slot = dot_single(w, p)),
            Precision::Double => runs.for_each(|(w, p, slot)| *slot = dot_double(w, p)),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn dot_single(a: &[f32], b: &[f32]) -> f32 {
        let (chunks_a, rest_a) = a.as_chunks::<LANES>();
        let (chunks_b, rest_b) = b.as_chunks::<LANES>();
        let mut sums = _mm256_setzero_ps();
        for (x, y) in chunks_a.iter().zip(chunks_b) {
            // SAFETY: each chunk is 8 floats.
            let (x, y) = unsafe { (_mm256_loadu_ps(x.as_ptr()), _mm256_loadu_ps(y.as_ptr())) };
            sums = _mm256_add_ps(sums, _mm256_mul_ps(x, y));
        }
        let quarter = _mm_add_ps(
            _mm256_castps256_ps128(sums),
            _mm256_extractf128_ps::<1>(sums),
        );
        let half = _mm_add_ps(quarter, _mm_movehl_ps(quarter, quarter));
        let tree = _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps::<0b01>(half, half)));
        add_rest_single(tree, rest_a, rest_b)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn dot_double(a: &[f32], b: &[f32]) -> f32 {
        let (chunks_a, rest_a) = a.as_chunks::<LANES>();
        let (chunks_b, rest_b) = b.as_chunks::<LANES>();
        let (mut low, mut high) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        for (x, y) in chunks_a.iter().zip(chunks_b) {
            // SAFETY: each chunk is 8 floats; each load reads 4 of them.
            let (xl, xh, yl, yh) = unsafe {
                (
                    _mm_loadu_ps(x[..4].as_ptr()),
                    _mm_loadu_ps(x[4..].as_ptr()),
                    _mm_loadu_ps(y[..4].as_ptr()),
                    _mm_loadu_ps(y[4..].as_ptr()),
                )
            };
            low = _mm256_fmadd_pd(_mm256_cvtps_pd(xl), _mm256_cvtps_pd(yl), low);
            high = _mm256_fmadd_pd(_mm256_cvtps_pd(xh), _mm256_cvtps_pd(yh), high);
        }
        let quarter = _mm256_add_pd(low, high);
        let half = _mm_add_pd(
            _mm256_castpd256_pd128(quarter),
            _mm256_extractf128_pd::<1>(quarter),
        );
        let tree = _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)));
        add_rest_double(tree, rest_a, rest_b) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn spread(&mut self) -> f32 {
            let mantissa = self.unit() * 2.0 - 1.0;
            let exponent = (self.next() % 41) as i32 - 20;
            (mantissa * 2.0_f64.powi(exponent)) as f32
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }
    }

    const LENGTHS: [usize; 24] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 23, 24, 31, 33, 65, 129, 257, 513, 1025,
    ];
    const PRECISIONS: [Precision; 2] = [Precision::Single, Precision::Double];

    fn bins(rng: &mut Rng, len: usize) -> Vec<Complex32> {
        (0..len)
            .map(|_| Complex32::new(rng.spread(), rng.spread()))
            .collect()
    }

    fn ulps_apart(a: f32, b: f32) -> u32 {
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn the_detected_power_kernels_give_the_scalar_bits_at_every_length() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let isa = Isa::detect();
        for len in LENGTHS {
            let input = bins(&mut rng, len);
            for precision in PRECISIONS {
                let mut scalar = vec![f32::NAN; len];
                let mut detected = vec![f32::NAN; len];
                power_spectrum(Isa::baseline(), precision, &input, &mut scalar);
                power_spectrum(isa, precision, &input, &mut detected);
                for k in 0..len {
                    assert_eq!(
                        scalar[k].to_bits(),
                        detected[k].to_bits(),
                        "{precision:?} {len} bin {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_power_is_within_an_ulp_or_two_of_the_exact_value() {
        let mut rng = Rng(7);
        let input = bins(&mut rng, 4099);
        let isa = Isa::detect();
        let mut single = vec![0.0; input.len()];
        let mut double = vec![0.0; input.len()];
        power_spectrum(isa, Precision::Single, &input, &mut single);
        power_spectrum(isa, Precision::Double, &input, &mut double);
        for (k, bin) in input.iter().enumerate() {
            let exact = f64::from(bin.re).powi(2) + f64::from(bin.im).powi(2);
            assert!(ulps_apart(single[k], exact as f32) <= 2, "single bin {k}");
            assert_eq!(double[k], exact as f32, "double bin {k} rounds once");
            assert!(single[k] >= 0.0 && double[k] >= 0.0);
        }
    }

    fn random_bank(rng: &mut Rng, bins: usize, count: usize) -> (SparseFilterbank, Vec<f32>) {
        let mut bank = SparseFilterbank::new(bins);
        for _ in 0..count {
            let first = rng.below(bins);
            let width = rng.below(71).min(bins - first);
            let weights: Vec<f32> = (0..width).map(|_| rng.unit() as f32 + 1e-3).collect();
            bank.push_band(first, &weights);
        }
        let power = (0..bins).map(|_| rng.spread().abs()).collect();
        (bank, power)
    }

    #[test]
    fn the_detected_filterbank_gives_the_scalar_bits() {
        let mut rng = Rng(0x00c0_ffee);
        let isa = Isa::detect();
        for bins in [1, 7, 8, 9, 64, 257, 1025] {
            let (bank, power) = random_bank(&mut rng, bins, 96);
            for precision in PRECISIONS {
                let mut scalar = vec![f32::NAN; bank.band_count()];
                let mut detected = vec![f32::NAN; bank.band_count()];
                bank.apply(Isa::baseline(), precision, &power, &mut scalar);
                bank.apply(isa, precision, &power, &mut detected);
                for (band, (s, d)) in scalar.iter().zip(&detected).enumerate() {
                    assert_eq!(
                        s.to_bits(),
                        d.to_bits(),
                        "{precision:?} {bins} bins, band {band}"
                    );
                }
            }
        }
    }

    #[test]
    fn each_band_is_its_dot_product_within_the_precision_s_bound() {
        let mut rng = Rng(42);
        let (bank, power) = random_bank(&mut rng, 513, 200);
        let isa = Isa::detect();
        let mut single = vec![0.0; bank.band_count()];
        let mut double = vec![0.0; bank.band_count()];
        bank.apply(isa, Precision::Single, &power, &mut single);
        bank.apply(isa, Precision::Double, &power, &mut double);
        for band in 0..bank.band_count() {
            let (first, weights) = bank.band(band);
            let exact: f64 = weights
                .iter()
                .zip(&power[first..])
                .map(|(&w, &p)| f64::from(w) * f64::from(p))
                .sum();
            if weights.is_empty() {
                assert_eq!((single[band], double[band]), (0.0, 0.0));
                continue;
            }
            let bound = weights.len() as f64 * f64::from(f32::EPSILON);
            let single_error = (f64::from(single[band]) - exact).abs() / exact;
            let double_error = (f64::from(double[band]) - exact).abs() / exact;
            assert!(
                single_error <= bound,
                "band {band}: {single_error:e} over {bound:e}"
            );
            assert!(
                double_error <= f64::from(f32::EPSILON) * 0.5 + 1e-13,
                "band {band}: {double_error:e}"
            );
        }
    }

    #[test]
    fn double_precision_keeps_the_small_bins_a_wide_single_band_loses() {
        let bins = 8192;
        let mut power = vec![1e-8_f32; bins];
        power[0] = 1.0;
        let mut bank = SparseFilterbank::new(bins);
        bank.push_band(0, &vec![1.0; bins]);
        let exact = 1.0 + 8191.0 * f64::from(1e-8_f32);
        let isa = Isa::detect();
        let (mut single, mut double) = ([0.0], [0.0]);
        bank.apply(isa, Precision::Single, &power, &mut single);
        bank.apply(isa, Precision::Double, &power, &mut double);
        let single_error = (f64::from(single[0]) - exact).abs();
        let double_error = (f64::from(double[0]) - exact).abs();
        assert!(double_error < 1e-7, "double: {double_error:e}");
        assert!(
            single_error > 10.0 * double_error,
            "single {single_error:e} vs double {double_error:e}"
        );
    }

    #[test]
    fn a_band_reads_only_its_own_run_and_bands_may_overlap() {
        let mut bank = SparseFilterbank::new(10);
        bank.push_band(2, &[1.0, 2.0, 1.0]);
        bank.push_band(3, &[1.0]);
        bank.push_band(9, &[0.5]);
        bank.push_band(0, &[]);
        assert_eq!((bank.bin_count(), bank.band_count()), (10, 4));
        assert_eq!(bank.band(0), (2, &[1.0, 2.0, 1.0][..]));
        let power: Vec<f32> = (0..10).map(|k| (k * k) as f32).collect();
        let mut out = [f32::NAN; 4];
        for isa in [Isa::baseline(), Isa::detect()] {
            bank.apply(isa, Precision::Single, &power, &mut out);
            assert_eq!(out, [4.0 + 18.0 + 16.0, 9.0, 40.5, 0.0]);
        }
    }

    #[test]
    #[should_panic(expected = "over 10 bins")]
    fn a_band_past_the_last_bin_is_refused() {
        SparseFilterbank::new(10).push_band(8, &[1.0, 1.0, 1.0]);
    }
}
