//! The output frequency axis, and the warp of the FFT's linear grid onto it.
//!
//! The FFT gives `fft_size/2 + 1` bins from DC to Nyquist, evenly spaced. The axis chooses
//! `bins` output frequencies; the warp reads each one from the linear grid:
//! - it **interpolates** where an output bin falls between FFT bins, linearly (2 taps) or with a
//!   Catmull-Rom cubic (4 taps);
//! - it **aggregates** where one output bin covers two or more FFT bins: the largest of them
//!   (Peak, so no narrow peak is ever dropped) or their power mean (RMS).

use serde::{Deserialize, Serialize};

use super::isa::{Isa, kernel};

/// The scale the output bins are spread on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    /// Evenly spaced in Hz.
    Linear,
    /// Evenly spaced in log frequency, from the floor up.
    Log,
    /// The mel scale: `2595 · log10(1 + f / 700)`.
    Mel,
    /// The ERB-rate scale (Glasberg and Moore): `21.4 · log10(1 + 0.00437 · f)`.
    Erb,
    /// The Bark scale (Traunmüller): `26.81 · f / (1960 + f) − 0.53`.
    Bark,
}

impl Scale {
    fn forward(self, hertz: f64) -> f64 {
        match self {
            Self::Linear => hertz,
            Self::Log => hertz.ln(),
            Self::Mel => 2595.0 * (1.0 + hertz / 700.0).log10(),
            Self::Erb => 21.4 * (1.0 + 0.00437 * hertz).log10(),
            Self::Bark => 26.81 * hertz / (1960.0 + hertz) - 0.53,
        }
    }

    fn inverse(self, scaled: f64) -> f64 {
        match self {
            Self::Linear => scaled,
            Self::Log => scaled.exp(),
            Self::Mel => 700.0 * (10f64.powf(scaled / 2595.0) - 1.0),
            Self::Erb => (10f64.powf(scaled / 21.4) - 1.0) / 0.00437,
            Self::Bark => 1960.0 * (scaled + 0.53) / (26.28 - scaled),
        }
    }
}

/// Where the output bins sit, and how many there are.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    /// The scale.
    pub scale: Scale,
    /// 0 is a linear grid, 1 is fully on `scale`; between, the two are mixed per bin.
    pub blend: f32,
    /// The lowest frequency of the scale, Hz (above 0).
    pub floor_hertz: f32,
    /// The highest frequency shown, Hz; clamped to Nyquist.
    pub max_hertz: f32,
    /// How many output bins.
    pub bins: usize,
}

impl Axis {
    /// The frequency of each output bin, Hz.
    #[must_use]
    pub fn frequencies(&self, nyquist: f64) -> Vec<f64> {
        let top_hertz = f64::from(self.max_hertz).min(nyquist);
        let floor = f64::from(self.floor_hertz).clamp(f64::MIN_POSITIVE, top_hertz);
        let blend = if self.scale == Scale::Linear {
            0.0
        } else {
            f64::from(self.blend).clamp(0.0, 1.0)
        };
        let (scaled_low, scaled_high) = (self.scale.forward(floor), self.scale.forward(top_hertz));
        let bin_count = self.bins;
        (0..bin_count)
            .map(|i| {
                let part_of_axis = if bin_count > 1 {
                    i as f64 / (bin_count - 1) as f64
                } else {
                    0.0
                };
                let linear = part_of_axis * top_hertz;
                if blend == 0.0 {
                    linear
                } else {
                    (1.0 - blend) * linear
                        + blend
                            * self
                                .scale
                                .inverse(scaled_low + part_of_axis * (scaled_high - scaled_low))
                }
            })
            .collect()
    }

    /// The frequency of each output bin as a planned warp keeps them ([`Warp::frequencies`]).
    #[must_use]
    pub fn frequencies_as_planned(&self, nyquist: f64) -> Vec<f32> {
        self.frequencies(nyquist)
            .iter()
            .map(|&bin_hertz| bin_hertz as f32)
            .collect()
    }
}

/// How an output bin between FFT bins is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    /// Two taps.
    Linear,
    /// Four taps, Catmull-Rom; clamped at zero, since a magnitude cannot be negative.
    Cubic,
}

/// What an output bin reports when it covers two or more FFT bins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aggregation {
    /// Interpolate anyway: a narrow peak between the taps can be missed.
    Off,
    /// The largest FFT bin in its range: no peak is ever dropped.
    Peak,
    /// The power mean of its range: faithful to energy.
    Rms,
}

/// A planned warp from the FFT's linear grid onto an [`Axis`].
#[derive(Clone, Debug)]
pub struct Warp {
    is_linear_grid: bool,
    interpolation: Interpolation,
    aggregation: Aggregation,
    fft_bins: usize,
    bins_below: Vec<u32>,
    weights_of_next: Vec<f32>,
    interpolated: usize,
    ranges: Vec<(u32, u32, u32)>,
    groups: Vec<u32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    offsets: Vec<u64>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    trail_first: Vec<i32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    trail_last: Vec<i32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    trail_span: Vec<u32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pairs: Vec<u8>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    unfused: Vec<(u32, u32, u32)>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fuses: bool,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    first_pair: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    group_runs: Vec<(u8, usize, usize)>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    trail_kind: Vec<u32>,
    bin_hertz: Vec<f32>,
}

const GROUP_ONE: u8 = 0;
const GROUP_TWO: u8 = 1;
const GROUP_GATHER: u8 = 2;

const TRAIL_GATHER: u32 = u32::MAX - 1;
const TRAIL_CONTIG: u32 = GATHER;

const GATHER: u32 = u32::MAX;
const WIDE: u32 = 1 << 31;

impl Warp {
    /// Plans the warp from the `fft_size/2 + 1` bins of an FFT of `fft_size` at `sample_rate`.
    #[must_use]
    pub fn new(
        axis: &Axis,
        sample_rate: f32,
        fft_size: usize,
        interpolation: Interpolation,
        aggregation: Aggregation,
    ) -> Self {
        let fft_bins = fft_size / 2 + 1;
        let last_fft_bin = fft_bins - 1;
        let bin_hz = if fft_size == 0 {
            f64::INFINITY
        } else {
            f64::from(sample_rate) / fft_size as f64
        };
        let bin_hertz = axis.frequencies(f64::from(sample_rate) / 2.0);
        let fft_positions: Vec<f64> = bin_hertz
            .iter()
            .map(|f| (f / bin_hz).clamp(0.0, last_fft_bin as f64))
            .collect();
        let bin_count = fft_positions.len();

        let is_linear_grid = bin_count == fft_bins
            && fft_positions
                .iter()
                .enumerate()
                .all(|(i, fft_position)| (fft_position - i as f64).abs() < 1e-9);
        let (mut bins_below, mut weights_of_next) =
            (Vec::with_capacity(bin_count), Vec::with_capacity(bin_count));
        for &fft_position in &fft_positions {
            let bin_below = if last_fft_bin == 0 {
                0
            } else {
                (fft_position.floor() as usize).min(last_fft_bin - 1)
            };
            bins_below.push(bin_below as u32);
            weights_of_next.push(if last_fft_bin == 0 {
                0.0
            } else {
                (fft_position - bin_below as f64) as f32
            });
        }

        let mut ranges = Vec::new();
        if aggregation != Aggregation::Off && bin_count > 1 && !is_linear_grid {
            for i in 0..bin_count {
                let low_edge = if i == 0 {
                    fft_positions[0] - (fft_positions[1] - fft_positions[0]) / 2.0
                } else {
                    (fft_positions[i - 1] + fft_positions[i]) / 2.0
                };
                let high_edge = if i == bin_count - 1 {
                    fft_positions[i] + (fft_positions[i] - fft_positions[i - 1]) / 2.0
                } else {
                    (fft_positions[i] + fft_positions[i + 1]) / 2.0
                };
                let (start, end) = (
                    low_edge.max(0.0).ceil() as usize,
                    (high_edge.min(last_fft_bin as f64).floor() as usize).min(last_fft_bin),
                );
                if end > start {
                    ranges.push((i as u32, start as u32, end as u32));
                }
            }
        }
        let mut interpolated = bin_count;
        for &(bin, _, _) in ranges.iter().rev() {
            if bin as usize + 1 == interpolated {
                interpolated -= 1;
            } else {
                break;
            }
        }
        if is_linear_grid {
            interpolated = bin_count;
        }

        let (taps_below, taps_above) = match interpolation {
            Interpolation::Linear => (0, 1),
            Interpolation::Cubic => (1, 2),
        };
        let groups: Vec<u32> = bins_below[..interpolated]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|group| {
                let base = group.iter().copied().min().unwrap_or(0) as usize;
                let top = group.iter().copied().max().unwrap_or(0) as usize;
                let inside = |width: usize| {
                    top - base < width
                        && base >= taps_below
                        && base + width + taps_above <= fft_bins
                };
                if inside(8) {
                    base as u32
                } else if inside(16) {
                    base as u32 | WIDE
                } else {
                    GATHER
                }
            })
            .collect();

        let mut group_runs: Vec<(u8, usize, usize)> = Vec::new();
        for (group_index, &base) in groups.iter().enumerate() {
            let kind = if base == GATHER {
                GROUP_GATHER
            } else if base & WIDE != 0 {
                GROUP_TWO
            } else {
                GROUP_ONE
            };
            if let Some((last_kind, _, end)) = group_runs.last_mut()
                && *last_kind == kind
            {
                *end = group_index + 1;
            } else {
                group_runs.push((kind, group_index, group_index + 1));
            }
        }

        let offsets = bins_below[..interpolated]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(&groups)
            .map(|(group, &first)| {
                if first == GATHER {
                    return 0;
                }
                let base = first & !WIDE;
                group.iter().enumerate().fold(0_u64, |packed, (lane, &i)| {
                    packed | (u64::from(i - base) << (8 * lane))
                })
            })
            .collect();

        let before_the_trailing_run =
            &ranges[..ranges.len() - (bin_count - interpolated).min(ranges.len())];
        let mut pairs = vec![0_u8; interpolated / 8];
        let mut unfused = Vec::new();
        for &(bin, first, last_fft_bin) in before_the_trailing_run {
            let output_bin = bin as usize;
            if output_bin < pairs.len() * 8
                && last_fft_bin == first + 1
                && bins_below[output_bin] == first
            {
                pairs[output_bin / 8] |= 1 << (output_bin % 8);
            } else {
                unfused.push((bin, first, last_fft_bin));
            }
        }

        let trailing = &ranges[ranges.len() - (bin_count - interpolated).min(ranges.len())..];
        let bins_in_whole_groups = trailing.len() / 8 * 8;
        let trail_first: Vec<i32> = trailing[..bins_in_whole_groups]
            .iter()
            .map(|&(_, first, _)| first as i32)
            .collect();
        let trail_last: Vec<i32> = trailing[..bins_in_whole_groups]
            .iter()
            .map(|&(_, _, last)| last as i32)
            .collect();
        let trail_span: Vec<u32> = trailing[..bins_in_whole_groups]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|&(_, first, last)| last - first + 1)
                    .max()
                    .unwrap_or(1)
            })
            .collect();
        let trail_kind: Vec<u32> = trailing[..bins_in_whole_groups]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(&trail_span)
            .map(|(group, &span)| {
                let lowest_first = group
                    .iter()
                    .map(|&(_, first, _)| first as usize)
                    .min()
                    .unwrap_or(0);
                let highest_last = group
                    .iter()
                    .map(|&(_, _, last)| last as usize)
                    .max()
                    .unwrap_or(0);
                if highest_last - lowest_first < 8 && lowest_first + 8 <= fft_bins {
                    lowest_first as u32
                } else if highest_last - lowest_first < 16 && lowest_first + 16 <= fft_bins {
                    lowest_first as u32 | WIDE
                } else if span >= 8 {
                    TRAIL_CONTIG
                } else {
                    TRAIL_GATHER
                }
            })
            .collect();
        let first_pair = pairs.iter().position(|&m| m != 0).unwrap_or(groups.len());

        Self {
            is_linear_grid,
            interpolation,
            aggregation,
            fft_bins,
            bins_below,
            weights_of_next,
            interpolated,
            ranges,
            fuses: first_pair < groups.len(),
            first_pair,
            group_runs,
            groups,
            offsets,
            trail_first,
            trail_last,
            trail_span,
            trail_kind,
            pairs,
            unfused,
            bin_hertz: bin_hertz.iter().map(|&f| f as f32).collect(),
        }
    }

    /// How many output bins.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bin_hertz.len()
    }

    /// The frequency of each output bin, Hz.
    #[must_use]
    pub fn frequencies(&self) -> &[f32] {
        &self.bin_hertz
    }

    /// Whether the axis is exactly the FFT's linear grid, so the warp is a copy.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.is_linear_grid
    }

    /// How many output bins are aggregated rather than interpolated.
    #[must_use]
    pub fn aggregated_bins(&self) -> usize {
        self.ranges.len()
    }

    /// How many groups of 8 output bins the AVX2 kernels read through one window, how many
    /// through two (the rest use gathers), out of how many groups.
    #[must_use]
    pub fn windowed_groups(&self) -> (usize, usize, usize) {
        let wide = |g: u32| g != GATHER && g & WIDE != 0;
        (
            self.groups.iter().filter(|&&g| g & WIDE == 0).count(),
            self.groups.iter().filter(|&&g| wide(g)).count(),
            self.groups.len(),
        )
    }

    fn interpolate(&self, isa: Isa, src: &[f32], dst: &mut [f32]) {
        let n = self.interpolated;
        let done = self.interpolate_avx2(isa, src, dst);
        let (bins_below, weights_of_next, out) = (
            &self.bins_below[done..n],
            &self.weights_of_next[done..n],
            &mut dst[done..n],
        );
        match self.interpolation {
            Interpolation::Linear => {
                warp_linear(Isa::BASELINE, src, bins_below, weights_of_next, out);
            }
            Interpolation::Cubic => {
                warp_cubic(Isa::BASELINE, src, bins_below, weights_of_next, out);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn interpolate_avx2(&self, isa: Isa, src: &[f32], dst: &mut [f32]) -> usize {
        if !isa.is_avx2_fma() {
            return 0;
        }
        let done = self.groups.len() * 8;
        let tables = avx2::WarpTables {
            bins_below: &self.bins_below[..done],
            offsets: &self.offsets[..],
            weights_of_next: &self.weights_of_next[..done],
            groups: &self.groups[..],
            pairs: if self.fuses { &self.pairs[..] } else { &[] },
            first_pair: if self.fuses {
                self.first_pair
            } else {
                self.groups.len()
            },
            rms: self.aggregation == Aggregation::Rms,
        };
        let out = &mut dst[..done];
        // SAFETY: `Isa` is sealed, so `isa.is_avx2_fma()` guarantees the CPU has AVX2 and FMA
        // (`Isa::detect`). `apply` checked `src.len() == self.fft_bins` and handled `fft_bins <= 1`,
        // so every index is at most `fft_bins − 2`, every window satisfies `Warp::new`'s bounds,
        // `group_runs` partitions `0..self.groups.len()`, and slices cover `done = 8 * groups.len()`.
        unsafe {
            match self.interpolation {
                Interpolation::Linear => avx2::linear_runs(src, &tables, &self.group_runs, out),
                Interpolation::Cubic => avx2::cubic_runs(src, &tables, &self.group_runs, out),
            }
        }
        done
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn interpolate_avx2(&self, _isa: Isa, _src: &[f32], _dst: &mut [f32]) -> usize {
        0
    }

    /// Reads `src` (the FFT magnitudes, `fft_size/2 + 1` of them) into `dst` (one value per output
    /// bin).
    ///
    /// # Panics
    /// If either length is not the planned one.
    pub fn apply(&self, isa: Isa, src: &[f32], dst: &mut [f32]) {
        assert_eq!(
            src.len(),
            self.fft_bins,
            "the warp was planned for another FFT size"
        );
        assert_eq!(
            dst.len(),
            self.bins(),
            "the warp was planned for another output length"
        );
        if self.fft_bins <= 1 {
            dst.fill(src.first().copied().unwrap_or(0.0));
            return;
        }
        if self.is_linear_grid {
            dst.copy_from_slice(src);
            return;
        }
        self.interpolate(isa, src, dst);
        let ranges = self.aggregate_avx2(isa, src, dst);
        self.aggregate_scalar(ranges, src, dst);
    }

    #[cfg(target_arch = "x86_64")]
    fn aggregate_avx2(&self, isa: Isa, src: &[f32], dst: &mut [f32]) -> &[(u32, u32, u32)] {
        if !isa.is_avx2_fma() || self.aggregation == Aggregation::Off {
            return &self.ranges;
        }
        let done = self.trail_first.len();
        let out = &mut dst[self.interpolated..self.interpolated + done];
        let trailing = self.bins() - self.interpolated;
        let tail_ranges = &self.ranges[self.ranges.len() - trailing + done..];
        let rms = self.aggregation == Aggregation::Rms;
        // SAFETY: `isa.is_avx2_fma()` guarantees AVX2 and FMA; `Warp::new` ensures every first
        // and last bin is inside `src`, `first <= last`, and every `trail_kind` window stays inside
        // `src`.
        unsafe {
            avx2::aggregate(
                src,
                &self.trail_first,
                &self.trail_last,
                &self.trail_span,
                &self.trail_kind,
                rms,
                out,
            );
            avx2::aggregate_ranges(src, &self.unfused, rms, dst);
            avx2::aggregate_ranges(src, tail_ranges, rms, dst);
        }
        &[]
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn aggregate_avx2(&self, _isa: Isa, _src: &[f32], _dst: &mut [f32]) -> &[(u32, u32, u32)] {
        &self.ranges
    }

    fn aggregate_scalar(&self, ranges: &[(u32, u32, u32)], src: &[f32], dst: &mut [f32]) {
        match self.aggregation {
            Aggregation::Off => {}
            Aggregation::Peak => {
                for &(bin, a, b) in ranges {
                    dst[bin as usize] = src[a as usize..=b as usize]
                        .iter()
                        .fold(0.0, |m: f32, &v| m.max(v));
                }
            }
            Aggregation::Rms => {
                for &(bin, a, b) in ranges {
                    let range = &src[a as usize..=b as usize];
                    let power: f32 = range.iter().map(|v| v * v).sum();
                    dst[bin as usize] = (power / range.len() as f32).sqrt();
                }
            }
        }
    }
}

kernel! {
    fn warp_linear(src: &[f32], bins_below: &[u32], weights_of_next: &[f32], dst: &mut [f32]) {
        let n = dst.len().min(bins_below.len()).min(weights_of_next.len());
        if n == 0 || src.len() < 2 {
            return;
        }
        let max_i = src.len() - 2;
        for ((d, &i), &w) in dst[..n]
            .iter_mut()
            .zip(&bins_below[..n])
            .zip(&weights_of_next[..n])
        {
            let idx = (i as usize).min(max_i);
            let pair = &src[idx..idx + 2];
            let a = pair[0];
            let b = pair[1];
            *d = a + w * (b - a);
        }
    }
}

kernel! {
    fn warp_cubic(src: &[f32], bins_below: &[u32], weights_of_next: &[f32], dst: &mut [f32]) {
        let n = dst.len().min(bins_below.len()).min(weights_of_next.len());
        if n == 0 || src.len() < 2 {
            return;
        }
        let last = src.len() - 1;
        let max_i = last - 1;
        for ((d, &i), &t) in dst[..n]
            .iter_mut()
            .zip(&bins_below[..n])
            .zip(&weights_of_next[..n])
        {
            let idx = (i as usize).min(max_i);
            let i0 = idx - usize::from(idx > 0);
            let i3 = idx + 1 + usize::from(idx + 1 < last);
            let pair = &src[idx..idx + 2];
            let (p0, p1, p2, p3) = (src[i0], pair[0], pair[1], src[i3]);
            let v = p1
                + 0.5
                    * t
                    * (p2 - p0
                        + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                            + t * (3.0 * (p1 - p2) + p3 - p0)));
            *d = v.max(0.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, __m256i, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_fmadd_ps, _mm_loadl_epi64,
        _mm_loadu_ps, _mm_max_ps, _mm_max_ss, _mm_movehl_ps, _mm_mul_ps, _mm_setzero_ps,
        _mm_shuffle_ps, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256,
        _mm256_blendv_ps, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cmpeq_epi32,
        _mm256_cmpgt_epi32, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_div_ps,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_i32gather_ps,
        _mm256_loadu_ps, _mm256_loadu_si256, _mm256_max_epi32, _mm256_max_ps, _mm256_min_epi32,
        _mm256_mul_ps, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setr_epi32, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sqrt_ps,
        _mm256_storeu_ps, _mm256_sub_epi32, _mm256_sub_ps, _mm256_testz_si256,
    };

    use super::{GROUP_ONE, GROUP_TWO, TRAIL_CONTIG, TRAIL_GATHER, WIDE};

    pub(super) struct WarpTables<'a> {
        pub(super) bins_below: &'a [u32],
        pub(super) offsets: &'a [u64],
        pub(super) weights_of_next: &'a [f32],
        pub(super) groups: &'a [u32],
        pub(super) pairs: &'a [u8],
        pub(super) first_pair: usize,
        pub(super) rms: bool,
    }

    /// # Safety
    /// AVX2.
    #[inline(always)]
    unsafe fn fuse_pair(out: __m256, a: __m256, b: __m256, mask: u8, rms: bool) -> __m256 {
        // SAFETY: the caller's contract (AVX2).
        unsafe {
            if !rms {
                let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                let lanes = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(i32::from(mask)), bits),
                    bits,
                );
                let pair = _mm256_max_ps(_mm256_max_ps(_mm256_setzero_ps(), a), b);
                return _mm256_blendv_ps(out, pair, _mm256_castsi256_ps(lanes));
            }
            if mask == 0 {
                return out;
            }
            let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let lanes = _mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(i32::from(mask)), bits),
                bits,
            );
            let power = _mm256_add_ps(_mm256_mul_ps(a, a), _mm256_mul_ps(b, b));
            let pair = _mm256_sqrt_ps(_mm256_mul_ps(power, _mm256_set1_ps(0.5)));
            _mm256_blendv_ps(out, pair, _mm256_castsi256_ps(lanes))
        }
    }

    /// # Safety
    /// AVX2; `at..at+16` is readable and all lanes are in `0..16`.
    #[inline(always)]
    unsafe fn taps_wide_at(at: *const f32, lanes: __m256i, upper: __m256) -> __m256 {
        // SAFETY: the caller's contract.
        unsafe {
            let low = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at), lanes);
            let high = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.add(8)), lanes);
            _mm256_blendv_ps(low, high, upper)
        }
    }

    /// # Safety
    /// Same safety contract as [`WarpTables`] construction in `Warp::interpolate_avx2`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn linear_runs(
        src: &[f32],
        t: &WarpTables<'_>,
        runs: &[(u8, usize, usize)],
        dst: &mut [f32],
    ) {
        let s = src.as_ptr();
        for &(kind, start, end) in runs {
            let split = end.min(t.first_pair);
            if start < split {
                // SAFETY: caller's contract on `WarpTables` and `runs` bounds.
                unsafe {
                    match kind {
                        GROUP_ONE => linear_one::<false>(s, t, start..split, dst),
                        GROUP_TWO => linear_two::<false>(s, t, start..split, dst),
                        _ => linear_gather::<false>(s, t, start..split, dst),
                    }
                }
            }
            let fuse_start = start.max(t.first_pair);
            if fuse_start < end {
                // SAFETY: caller's contract on `WarpTables`, `runs`, and `pairs[g]` in `first_pair..`.
                unsafe {
                    match kind {
                        GROUP_ONE => linear_one::<true>(s, t, fuse_start..end, dst),
                        GROUP_TWO => linear_two::<true>(s, t, fuse_start..end, dst),
                        _ => linear_gather::<true>(s, t, fuse_start..end, dst),
                    }
                }
            }
        }
    }

    /// # Safety
    /// Every `g` in `range` has `t.groups[g] & WIDE == 0` and fits one 8-float window at `+0..+1`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn linear_one<const FUSE: bool>(
        s: *const f32,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        let off_ptr = t.offsets.as_ptr();
        let mut g = range.start;
        let end = range.end;
        if !FUSE {
            while g + 2 <= end {
                let o0 = g * 8;
                let o1 = o0 + 8;
                // SAFETY: the caller's contract on both `g` and `g + 1`.
                unsafe {
                    let idx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g).cast()));
                    let idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g + 1).cast()));
                    let w0 = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o0));
                    let w1 = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o1));
                    let at0 = s.add(t.groups[g] as usize);
                    let at1 = s.add(t.groups[g + 1] as usize);
                    let a0 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at0), idx0);
                    let b0 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at0.add(1)), idx0);
                    let a1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at1), idx1);
                    let b1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at1.add(1)), idx1);
                    let out0 = _mm256_fmadd_ps(w0, _mm256_sub_ps(b0, a0), a0);
                    let out1 = _mm256_fmadd_ps(w1, _mm256_sub_ps(b1, a1), a1);
                    _mm256_storeu_ps(dst.as_mut_ptr().add(o0), out0);
                    _mm256_storeu_ps(dst.as_mut_ptr().add(o1), out1);
                }
                g += 2;
            }
        }
        while g < end {
            let o = g * 8;
            // SAFETY: the caller's contract.
            unsafe {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g).cast()));
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let at = s.add(t.groups[g] as usize);
                let a = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at), idx);
                let b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.add(1)), idx);
                let mut out = _mm256_fmadd_ps(w, _mm256_sub_ps(b, a), a);
                if FUSE {
                    out = fuse_pair(out, a, b, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
            g += 1;
        }
    }

    /// # Safety
    /// Every `g` in `range` fits two adjacent 8-float windows at `(t.groups[g] & !WIDE) + 0..+1`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn linear_two<const FUSE: bool>(
        s: *const f32,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        let seven = _mm256_set1_epi32(7);
        let off_ptr = t.offsets.as_ptr();
        for g in range {
            let o = g * 8;
            // SAFETY: the caller's contract.
            unsafe {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g).cast()));
                let upper = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx, seven));
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let at = s.add((t.groups[g] & !WIDE) as usize);
                let a = taps_wide_at(at, idx, upper);
                let b = taps_wide_at(at.add(1), idx, upper);
                let mut out = _mm256_fmadd_ps(w, _mm256_sub_ps(b, a), a);
                if FUSE {
                    out = fuse_pair(out, a, b, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
        }
    }

    /// # Safety
    /// Every `g` in `range` has `t.bins_below[g*8..g*8+8] + 1 < src.len()`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn linear_gather<const FUSE: bool>(
        s: *const f32,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        for g in range {
            let o = g * 8;
            // SAFETY: the caller's contract.
            unsafe {
                let idx = _mm256_loadu_si256(t.bins_below.as_ptr().add(o).cast());
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let a = _mm256_i32gather_ps::<4>(s, idx);
                let b = _mm256_i32gather_ps::<4>(s.add(1), idx);
                let mut out = _mm256_fmadd_ps(w, _mm256_sub_ps(b, a), a);
                if FUSE {
                    out = fuse_pair(out, a, b, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
        }
    }

    /// # Safety
    /// AVX2 and FMA.
    #[inline(always)]
    unsafe fn eval_cubic(t: __m256, p0: __m256, p1: __m256, p2: __m256, p3: __m256) -> __m256 {
        // SAFETY: AVX2 and FMA enabled on caller.
        unsafe {
            let half_t = _mm256_mul_ps(_mm256_set1_ps(0.5), t);
            let c3 = _mm256_fmadd_ps(
                _mm256_set1_ps(3.0),
                _mm256_sub_ps(p1, p2),
                _mm256_sub_ps(p3, p0),
            );
            let c2 = _mm256_fmadd_ps(
                _mm256_set1_ps(2.0),
                p0,
                _mm256_fmadd_ps(
                    _mm256_set1_ps(-5.0),
                    p1,
                    _mm256_fmsub_ps(_mm256_set1_ps(4.0), p2, p3),
                ),
            );
            let c1 = _mm256_sub_ps(p2, p0);
            let inner = _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, c3, c2), c1);
            let v = _mm256_fmadd_ps(half_t, inner, p1);
            _mm256_max_ps(v, _mm256_setzero_ps())
        }
    }

    /// # Safety
    /// Same safety contract as [`WarpTables`] construction in `Warp::interpolate_avx2`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cubic_runs(
        src: &[f32],
        t: &WarpTables<'_>,
        runs: &[(u8, usize, usize)],
        dst: &mut [f32],
    ) {
        let s = src.as_ptr();
        let src_len = src.len();
        for &(kind, start, end) in runs {
            let split = end.min(t.first_pair);
            if start < split {
                // SAFETY: caller's contract on `WarpTables` and `runs` bounds.
                unsafe {
                    match kind {
                        GROUP_ONE => cubic_one::<false>(s, t, start..split, dst),
                        GROUP_TWO => cubic_two::<false>(s, t, start..split, dst),
                        _ => cubic_gather::<false>(s, src_len, t, start..split, dst),
                    }
                }
            }
            let fuse_start = start.max(t.first_pair);
            if fuse_start < end {
                // SAFETY: caller's contract on `WarpTables`, `runs`, and `pairs[g]` in `first_pair..`.
                unsafe {
                    match kind {
                        GROUP_ONE => cubic_one::<true>(s, t, fuse_start..end, dst),
                        GROUP_TWO => cubic_two::<true>(s, t, fuse_start..end, dst),
                        _ => cubic_gather::<true>(s, src_len, t, fuse_start..end, dst),
                    }
                }
            }
        }
    }

    /// # Safety
    /// Every `g` in `range` has `1 <= t.groups[g]` and `t.groups[g] + 10 <= src.len()`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cubic_one<const FUSE: bool>(
        s: *const f32,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        let off_ptr = t.offsets.as_ptr();
        for g in range {
            let o = g * 8;
            // SAFETY: the caller's contract.
            unsafe {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g).cast()));
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let at = s.add(t.groups[g] as usize);
                let p0 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.sub(1)), idx);
                let p1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at), idx);
                let p2 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.add(1)), idx);
                let p3 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.add(2)), idx);
                let mut out = eval_cubic(w, p0, p1, p2, p3);
                if FUSE {
                    out = fuse_pair(out, p1, p2, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
        }
    }

    /// # Safety
    /// Every `g` in `range` has `base = t.groups[g] & !WIDE >= 1` and `base + 18 <= src.len()`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cubic_two<const FUSE: bool>(
        s: *const f32,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        let seven = _mm256_set1_epi32(7);
        let off_ptr = t.offsets.as_ptr();
        for g in range {
            let o = g * 8;
            // SAFETY: the caller's contract.
            unsafe {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(off_ptr.add(g).cast()));
                let upper = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx, seven));
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let at = s.add((t.groups[g] & !WIDE) as usize);
                let p0 = taps_wide_at(at.sub(1), idx, upper);
                let p1 = taps_wide_at(at, idx, upper);
                let p2 = taps_wide_at(at.add(1), idx, upper);
                let p3 = taps_wide_at(at.add(2), idx, upper);
                let mut out = eval_cubic(w, p0, p1, p2, p3);
                if FUSE {
                    out = fuse_pair(out, p1, p2, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
        }
    }

    /// # Safety
    /// Every `g` in `range` has `t.bins_below[g*8..g*8+8] + 1 < src_len`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cubic_gather<const FUSE: bool>(
        s: *const f32,
        src_len: usize,
        t: &WarpTables<'_>,
        range: std::ops::Range<usize>,
        dst: &mut [f32],
    ) {
        let last = _mm256_set1_epi32(src_len as i32 - 1);
        let one = _mm256_set1_epi32(1);
        let two = _mm256_set1_epi32(2);
        let five = _mm256_set1_epi32(5);
        let all_ones = _mm256_set1_epi32(-1);
        let zero_i = _mm256_setzero_si256();
        for g in range {
            let o = g * 8;
            // SAFETY: the caller's contract; outer taps are clamped to `0..src_len - 1`.
            unsafe {
                let idx = _mm256_loadu_si256(t.bins_below.as_ptr().add(o).cast());
                let w = _mm256_loadu_ps(t.weights_of_next.as_ptr().add(o));
                let (p0, p1, p2, p3) = if src_len >= 8
                    && _mm256_testz_si256(_mm256_cmpgt_epi32(idx, five), all_ones) != 0
                {
                    let win = _mm256_loadu_ps(s);
                    let i0 = _mm256_max_epi32(_mm256_sub_epi32(idx, one), zero_i);
                    let i2 = _mm256_add_epi32(idx, one);
                    let i3 = _mm256_add_epi32(idx, two);
                    (
                        _mm256_permutevar8x32_ps(win, i0),
                        _mm256_permutevar8x32_ps(win, idx),
                        _mm256_permutevar8x32_ps(win, i2),
                        _mm256_permutevar8x32_ps(win, i3),
                    )
                } else {
                    let below = _mm256_max_epi32(_mm256_sub_epi32(idx, one), zero_i);
                    let above = _mm256_min_epi32(_mm256_add_epi32(idx, two), last);
                    (
                        _mm256_i32gather_ps::<4>(s, below),
                        _mm256_i32gather_ps::<4>(s, idx),
                        _mm256_i32gather_ps::<4>(s.add(1), idx),
                        _mm256_i32gather_ps::<4>(s, above),
                    )
                };
                let mut out = eval_cubic(w, p0, p1, p2, p3);
                if FUSE {
                    out = fuse_pair(out, p1, p2, t.pairs[g], t.rms);
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), out);
            }
        }
    }

    /// # Safety
    /// AVX2.
    #[inline(always)]
    unsafe fn hmax256(x: __m256) -> f32 {
        // SAFETY: caller guarantees AVX2 (and SSE).
        unsafe {
            let hi128 = _mm256_extractf128_ps::<1>(x);
            let lo128 = _mm256_castps256_ps128(x);
            let m128 = _mm_max_ps(_mm_max_ps(lo128, hi128), _mm_setzero_ps());
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
            _mm_cvtss_f32(m32)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_peak(slice: &[f32]) -> f32 {
        let len = slice.len();
        let ptr = slice.as_ptr();
        if len >= 16 {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0;
            // SAFETY: `i + 16 <= len` keeps every load inside `slice`.
            unsafe {
                while i + 16 <= len {
                    acc0 = _mm256_max_ps(acc0, _mm256_loadu_ps(ptr.add(i)));
                    acc1 = _mm256_max_ps(acc1, _mm256_loadu_ps(ptr.add(i + 8)));
                    i += 16;
                }
                let mut acc = _mm256_max_ps(acc0, acc1);
                if i + 8 <= len {
                    acc = _mm256_max_ps(acc, _mm256_loadu_ps(ptr.add(i)));
                }
                acc = _mm256_max_ps(acc, _mm256_loadu_ps(ptr.add(len - 8)));
                hmax256(acc)
            }
        } else if len >= 8 {
            // SAFETY: `len >= 8` makes both `ptr` and `ptr + len - 8` valid 8-float windows.
            unsafe {
                let acc = _mm256_max_ps(_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(len - 8)));
                hmax256(acc)
            }
        } else if len >= 4 {
            // SAFETY: `len >= 4` makes both `ptr` and `ptr + len - 4` valid 4-float windows.
            unsafe {
                let m = _mm_max_ps(_mm_loadu_ps(ptr), _mm_loadu_ps(ptr.add(len - 4)));
                let m = _mm_max_ps(m, _mm_setzero_ps());
                let m64 = _mm_max_ps(m, _mm_movehl_ps(m, m));
                let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
                _mm_cvtss_f32(m32)
            }
        } else {
            slice.iter().fold(0.0_f32, |m, &v| m.max(v))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_rms(slice: &[f32]) -> f32 {
        let len = slice.len();
        let mut ptr = slice.as_ptr();
        let mut rem = len;
        let mut scalar_sum = 0.0_f32;
        if rem >= 8 {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            // SAFETY: each step advances `ptr` and decrements `rem` strictly within `slice`.
            unsafe {
                while rem >= 16 {
                    let v0 = _mm256_loadu_ps(ptr);
                    let v1 = _mm256_loadu_ps(ptr.add(8));
                    acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                    acc1 = _mm256_fmadd_ps(v1, v1, acc1);
                    ptr = ptr.add(16);
                    rem -= 16;
                }
                let mut acc = _mm256_add_ps(acc0, acc1);
                if rem >= 8 {
                    let v = _mm256_loadu_ps(ptr);
                    acc = _mm256_fmadd_ps(v, v, acc);
                    ptr = ptr.add(8);
                    rem -= 8;
                }
                let hi128 = _mm256_extractf128_ps::<1>(acc);
                let lo128 = _mm256_castps256_ps128(acc);
                let mut s128 = _mm_add_ps(lo128, hi128);
                if rem >= 4 {
                    let v4 = _mm_loadu_ps(ptr);
                    s128 = _mm_fmadd_ps(v4, v4, s128);
                    ptr = ptr.add(4);
                    rem -= 4;
                }
                let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
                scalar_sum = _mm_cvtss_f32(s32);
            }
        } else if rem >= 4 {
            // SAFETY: `rem >= 4` keeps `ptr..ptr+4` inside `slice`.
            unsafe {
                let v4 = _mm_loadu_ps(ptr);
                let s128 = _mm_mul_ps(v4, v4);
                ptr = ptr.add(4);
                rem -= 4;
                let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
                scalar_sum = _mm_cvtss_f32(s32);
            }
        }
        for k in 0..rem {
            // SAFETY: `k < rem` keeps `ptr.add(k)` inside `slice`.
            let v = unsafe { *ptr.add(k) };
            scalar_sum = v.mul_add(v, scalar_sum);
        }
        (scalar_sum / len as f32).sqrt()
    }

    /// # Safety
    /// AVX2 and FMA; every `(first, last)` is in-bounds of `src` with `first <= last`, and every
    /// `bin` is in-bounds of `dst`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn aggregate_ranges(
        src: &[f32],
        ranges: &[(u32, u32, u32)],
        rms: bool,
        dst: &mut [f32],
    ) {
        for &(bin, a, b) in ranges {
            let slice = &src[a as usize..=b as usize];
            // SAFETY: AVX2 and FMA enabled on `aggregate_ranges`.
            dst[bin as usize] = unsafe {
                if rms {
                    reduce_rms(slice)
                } else {
                    reduce_peak(slice)
                }
            };
        }
    }

    /// # Safety
    /// AVX2 and FMA; `first`, `last`, and `dst` hold `8 · span.len()` values; every bin is inside
    /// `src`, `first ≤ last` in every lane, and every windowed `kind` fits within `src`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn aggregate(
        src: &[f32],
        first: &[i32],
        last: &[i32],
        span: &[u32],
        kind: &[u32],
        rms: bool,
        dst: &mut [f32],
    ) {
        let s = src.as_ptr();
        let one = _mm256_set1_epi32(1);
        let seven = _mm256_set1_epi32(7);
        for (g, (&span, &k)) in span.iter().zip(kind).enumerate() {
            let o = g * 8;
            // SAFETY: the function's contract; `kind` guarantees window bounds in `src`.
            unsafe {
                if k == TRAIL_CONTIG {
                    for lane in 0..8 {
                        let a_k = first[o + lane] as usize;
                        let b_k = last[o + lane] as usize;
                        let slice = &src[a_k..=b_k];
                        dst[o + lane] = if rms {
                            reduce_rms(slice)
                        } else {
                            reduce_peak(slice)
                        };
                    }
                    continue;
                }

                let a = _mm256_loadu_si256(first.as_ptr().add(o).cast());
                let b = _mm256_loadu_si256(last.as_ptr().add(o).cast());
                let mut acc = _mm256_setzero_ps();

                if k == TRAIL_GATHER {
                    let b_plus_1 = _mm256_add_epi32(b, one);
                    for j in 0..span as i32 {
                        let at = _mm256_add_epi32(a, _mm256_set1_epi32(j));
                        let v = _mm256_i32gather_ps::<4>(s, _mm256_min_epi32(at, b));
                        if rms {
                            let inside = _mm256_castsi256_ps(_mm256_cmpgt_epi32(b_plus_1, at));
                            let v = _mm256_and_ps(v, inside);
                            acc = _mm256_fmadd_ps(v, v, acc);
                        } else {
                            acc = _mm256_max_ps(acc, v);
                        }
                    }
                } else {
                    let base = (k & !WIDE) as usize;
                    let base_v = _mm256_set1_epi32(base as i32);
                    let rel_a = _mm256_sub_epi32(a, base_v);
                    let rel_b = _mm256_sub_epi32(b, base_v);
                    let rel_b_plus_1 = _mm256_add_epi32(rel_b, one);
                    let w0 = _mm256_loadu_ps(s.add(base));

                    if k & WIDE == 0 {
                        for j in 0..span as i32 {
                            let rel_at = _mm256_add_epi32(rel_a, _mm256_set1_epi32(j));
                            let v = _mm256_permutevar8x32_ps(w0, _mm256_min_epi32(rel_at, rel_b));
                            if rms {
                                let inside =
                                    _mm256_castsi256_ps(_mm256_cmpgt_epi32(rel_b_plus_1, rel_at));
                                let v = _mm256_and_ps(v, inside);
                                acc = _mm256_fmadd_ps(v, v, acc);
                            } else {
                                acc = _mm256_max_ps(acc, v);
                            }
                        }
                    } else {
                        let w1 = _mm256_loadu_ps(s.add(base + 8));
                        for j in 0..span as i32 {
                            let rel_at = _mm256_add_epi32(rel_a, _mm256_set1_epi32(j));
                            let rel = _mm256_min_epi32(rel_at, rel_b);
                            let lo = _mm256_permutevar8x32_ps(w0, rel);
                            let hi = _mm256_permutevar8x32_ps(w1, rel);
                            let upper = _mm256_castsi256_ps(_mm256_cmpgt_epi32(rel, seven));
                            let v = _mm256_blendv_ps(lo, hi, upper);
                            if rms {
                                let inside =
                                    _mm256_castsi256_ps(_mm256_cmpgt_epi32(rel_b_plus_1, rel_at));
                                let v = _mm256_and_ps(v, inside);
                                acc = _mm256_fmadd_ps(v, v, acc);
                            } else {
                                acc = _mm256_max_ps(acc, v);
                            }
                        }
                    }
                }

                if rms {
                    let count = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_sub_epi32(b, a), one));
                    acc = _mm256_sqrt_ps(_mm256_div_ps(acc, count));
                }
                _mm256_storeu_ps(dst.as_mut_ptr().add(o), acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Aggregation, Axis, Interpolation, Scale, Warp};
    use crate::spectrum::isa::Isa;

    #[test]
    fn fused_pairs_equal_the_scalar_aggregation_exactly() {
        let avx2 = Isa::detect();
        if !avx2.is_avx2_fma() {
            return;
        }
        let src: Vec<f32> = (0..8193)
            .map(|i| ((i * 7919) % 1000) as f32 * 0.001)
            .collect();
        let mut fused_total = 0;
        for blend in [0.0_f32, 0.5, 0.963, 1.0] {
            for bins in [1024_usize, 4096, 8193, 16_384] {
                for interpolation in [Interpolation::Linear, Interpolation::Cubic] {
                    for aggregation in [Aggregation::Peak, Aggregation::Rms] {
                        let axis = Axis {
                            scale: Scale::Log,
                            blend,
                            floor_hertz: 20.0,
                            max_hertz: 22_050.0,
                            bins,
                        };
                        let warp = Warp::new(&axis, 48_000.0, 16_384, interpolation, aggregation);
                        assert!(
                            warp.unfused
                                .iter()
                                .all(|r| r.0 as usize >= warp.pairs.len() * 8),
                            "a whole group's pair left unfused at blend {blend}, {bins} bins"
                        );
                        let (mut fast, mut base) = (vec![0.0; bins], vec![0.0; bins]);
                        warp.apply(avx2, &src, &mut fast);
                        warp.apply(Isa::BASELINE, &src, &mut base);
                        for (g, &mask) in warp.pairs.iter().enumerate() {
                            for lane in (0..8).filter(|l| mask & (1 << l) != 0) {
                                let bin = g * 8 + lane;
                                assert_eq!(fast[bin].to_bits(), base[bin].to_bits(), "bin {bin}");
                                fused_total += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(fused_total > 1000, "fused pairs ({fused_total})");
    }

    #[test]
    fn warp_with_tiny_fft_size_does_not_underflow_or_read_out_of_bounds() {
        for fft_size in [0_usize, 1] {
            for interpolation in [Interpolation::Linear, Interpolation::Cubic] {
                let axis = Axis {
                    scale: Scale::Linear,
                    blend: 0.0,
                    floor_hertz: 20.0,
                    max_hertz: 20_000.0,
                    bins: 16,
                };
                let warp = Warp::new(&axis, 48_000.0, fft_size, interpolation, Aggregation::Off);
                let src = [0.75_f32];
                let mut out = vec![0.0_f32; 16];
                warp.apply(Isa::detect(), &src, &mut out);
                assert!(out.iter().all(|&v| (v - 0.75).abs() < 1e-6), "{out:?}");
            }
        }
    }

    #[test]
    fn avx2_agrees_with_scalar_reference_across_scales_modes_and_sizes() {
        let avx2 = Isa::detect();
        if !avx2.is_avx2_fma() {
            return;
        }
        for fft_size in [64_usize, 512, 4096, 16_384, 32_768] {
            let src_len = fft_size / 2 + 1;
            let src: Vec<f32> = (0..src_len)
                .map(|i| (((i * 7919 + 17) % 1000) as f32) * 0.001)
                .collect();
            for bins in [17_usize, 64, 513, 1024, 4097, 8193, 16_384] {
                for scale in [
                    Scale::Linear,
                    Scale::Log,
                    Scale::Mel,
                    Scale::Erb,
                    Scale::Bark,
                ] {
                    for blend in [0.0_f32, 0.5, 1.0] {
                        for interpolation in [Interpolation::Linear, Interpolation::Cubic] {
                            for aggregation in
                                [Aggregation::Off, Aggregation::Peak, Aggregation::Rms]
                            {
                                let axis = Axis {
                                    scale,
                                    blend,
                                    floor_hertz: 20.0,
                                    max_hertz: 22_050.0,
                                    bins,
                                };
                                let warp = Warp::new(
                                    &axis,
                                    48_000.0,
                                    fft_size,
                                    interpolation,
                                    aggregation,
                                );
                                let mut fast = vec![0.0_f32; bins];
                                let mut scalar = vec![0.0_f32; bins];
                                warp.apply(avx2, &src, &mut fast);
                                warp.apply(Isa::BASELINE, &src, &mut scalar);
                                let max_diff = fast
                                    .iter()
                                    .zip(&scalar)
                                    .map(|(a, b)| (a - b).abs())
                                    .fold(0.0_f32, f32::max);
                                assert!(
                                    max_diff <= 1e-6,
                                    "fft={fft_size} bins={bins} scale={scale:?} blend={blend} \
                                     interp={interpolation:?} agg={aggregation:?} diff={max_diff}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
