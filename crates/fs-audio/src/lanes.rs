//! Arithmetic over the samples of a signal on every lane of the processor: one step at a time over
//! a tile that stays in its nearest cache, where a loop that does all steps for one sample after
//! another has a choice to make at each step and runs on one lane.
//!
//! Each loop is compiled for the build's baseline and again for AVX2, as the spectrum's are
//! ([`Isa`]). Every lane does the operations the closure names, in its order, and nothing is
//! joined into one rounding: the samples are the same bits on both, and those of the loop over
//! one sample at a time.

use crate::spectrum::Isa;

/// How many samples a tile holds: two of them fill 4 KiB, an eighth of the nearest cache.
pub const TILE_SAMPLES: usize = 256;

/// Runs `$body`, a loop over its arguments, with the instructions that `$isa` allows.
macro_rules! on_every_lane {
    ($isa:ident, $name:ident::<$($bound:ident: $limit:path),*>($($arg:ident: $ty:ty),*) $body:block) => {{
        #[inline(always)]
        fn $name<$($bound: $limit),*>($($arg: $ty),*) $body

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        fn wide<$($bound: $limit),*>($($arg: $ty),*) {
            $name($($arg),*);
        }

        #[cfg(target_arch = "x86_64")]
        if $isa.is_avx2_fma() {
            // SAFETY: `Isa` is sealed: it says so only after the CPU reported AVX2.
            unsafe { wide($($arg),*) };
            return;
        }
        let _ = $isa;
        $name($($arg),*);
    }};
}
pub(crate) use on_every_lane;

/// Fills `values` with the samples of `signal` from `first` on; past its end it holds its last
/// one, and a signal without samples is 0.
pub fn read(signal: &[f32], first: usize, values: &mut [f64]) {
    let held = signal.last().copied().map_or(0.0, f64::from);
    let there = signal.get(first..).unwrap_or_default();
    let count = there.len().min(values.len());
    let (read, past) = values.split_at_mut(count);
    for (value, sample) in read.iter_mut().zip(there) {
        *value = f64::from(*sample);
    }
    past.fill(held);
}

/// Makes each of `values` what `step` makes of it.
pub fn each(isa: Isa, values: &mut [f64], step: impl Fn(f64) -> f64) {
    on_every_lane!(isa, body::<F: Fn(f64) -> f64>(values: &mut [f64], step: F) {
        for value in values {
            *value = step(*value);
        }
    });
}

/// Makes each of `values` what `step` makes of it and of the one at its place in `others`.
pub fn each_with(isa: Isa, values: &mut [f64], others: &[f64], step: impl Fn(f64, f64) -> f64) {
    on_every_lane!(isa, body::<F: Fn(f64, f64) -> f64>(values: &mut [f64], others: &[f64], step: F) {
        for (value, other) in values.iter_mut().zip(others) {
            *value = step(*value, *other);
        }
    });
}

/// Writes `values` as samples: each the nearest one, and one past a sample's range at its end,
/// never without an end. What is no number, or has no end, stays so.
pub fn write(isa: Isa, values: &[f64], samples: &mut [f32]) {
    on_every_lane!(isa, body::<>(values: &[f64], samples: &mut [f32]) {
        const MOST: f64 = f32::MAX as f64;
        for (sample, value) in samples.iter_mut().zip(values) {
            let held = if value.is_finite() { value.clamp(-MOST, MOST) } else { *value };
            *sample = held as f32;
        }
    });
}

/// As [`write`], but a number past a sample's range is without an end, as a cast makes it.
pub fn write_unheld(isa: Isa, values: &[f64], samples: &mut [f32]) {
    on_every_lane!(isa, body::<>(values: &[f64], samples: &mut [f32]) {
        for (sample, value) in samples.iter_mut().zip(values) {
            *sample = *value as f32;
        }
    });
}

/// Multiplies `samples` by a gain that goes evenly from `before` to `after`, which the last of
/// them has.
pub fn glide(isa: Isa, samples: &mut [f32], before: f32, after: f32) {
    on_every_lane!(isa, body::<>(samples: &mut [f32], before: f32, after: f32) {
        let count = samples.len() as f32;
        for (number, sample) in (1_i32..).zip(samples) {
            *sample *= before + (after - before) * (number as f32 / count);
        }
    });
}

/// Adds each of `samples` to the one at its place in `sum`.
pub fn add(isa: Isa, sum: &mut [f32], samples: &[f32]) {
    on_every_lane!(isa, body::<>(sum: &mut [f32], samples: &[f32]) {
        for (sum, sample) in sum.iter_mut().zip(samples) {
            *sum += *sample;
        }
    });
}

/// How far the loudest of `samples` is from 0: 0 without any. What is no number is not counted.
#[must_use]
pub fn loudest(isa: Isa, samples: &[f32]) -> f32 {
    let mut most = [0.0; 16];
    loudest_of_each_sixteenth(isa, samples, &mut most);
    most.into_iter().fold(0.0, f32::max)
}

/// The loudest of every sixteenth of `samples`, from each of the first sixteen on.
fn loudest_of_each_sixteenth(isa: Isa, samples: &[f32], most: &mut [f32; 16]) {
    on_every_lane!(isa, body::<>(samples: &[f32], most: &mut [f32; 16]) {
        let (blocks, rest) = samples.as_chunks::<16>();
        for block in blocks {
            for (most, sample) in most.iter_mut().zip(block) {
                *most = most.max(sample.abs());
            }
        }
        for (most, sample) in most.iter_mut().zip(rest) {
            *most = most.max(sample.abs());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signal_is_read_from_any_place_and_held_past_its_end() {
        let mut values = [9.0; 4];
        read(&[1.0, 2.0, 3.0], 1, &mut values);
        assert_eq!(values, [2.0, 3.0, 3.0, 3.0]);
        read(&[1.0, 2.0], 7, &mut values);
        assert_eq!(values, [2.0; 4]);
        read(&[], 0, &mut values);
        assert_eq!(values, [0.0; 4]);
    }

    #[test]
    fn the_wide_loops_give_the_bits_of_the_narrow_ones() {
        let signal: Vec<f32> = (0..TILE_SAMPLES - 3)
            .map(|at| (at as f32 * 0.37).sin() * 1e3_f32.powi(at as i32 % 9 - 4))
            .chain([f32::MAX, f32::INFINITY, f32::NAN])
            .collect();
        let through = |isa: Isa| {
            let (mut values, mut others) = ([0.0; TILE_SAMPLES], [0.0; TILE_SAMPLES]);
            read(&signal, 0, &mut values);
            read(&signal, 5, &mut others);
            each(isa, &mut values, |value| (value + 0.1) * 1.7 - 0.3);
            each_with(isa, &mut values, &others, |value, other| {
                if other == 0.0 { 0.0 } else { value / other }
            });
            each(isa, &mut values, |value| value * value);
            let mut samples = [0.0; TILE_SAMPLES];
            write(isa, &values, &mut samples);
            samples.map(f32::to_bits)
        };
        assert_eq!(through(Isa::detect()), through(Isa::BASELINE));
    }

    #[test]
    fn a_gain_glides_and_sounds_add_and_the_loudest_is_found_as_one_sample_at_a_time() {
        for count in [0_usize, 1, 15, 16, 77, 800] {
            let sound = |turn: f32| -> Vec<f32> {
                let samples = (0..count).map(|at| (at as f32 * turn).sin() * 1.7 - 0.2);
                samples.collect()
            };
            let (mut got, mut sum) = (sound(0.37), sound(0.011));
            let (mut want, mut level) = (sum.clone(), 0.0_f32);
            for (n, (sum, sample)) in want.iter_mut().zip(&got).enumerate() {
                let along = (n + 1) as f32 / count as f32;
                let sample = sample * (0.3 + (1.9 - 0.3) * along);
                level = level.max(sample.abs());
                *sum += sample;
            }
            let isa = Isa::detect();
            glide(isa, &mut got, 0.3, 1.9);
            assert_eq!(loudest(isa, &got).to_bits(), level.to_bits());
            add(isa, &mut sum, &got);
            let bits =
                |samples: &[f32]| -> Vec<u32> { samples.iter().map(|s| s.to_bits()).collect() };
            assert_eq!(bits(&sum), bits(&want), "{count} samples");
        }
        assert_eq!(loudest(Isa::detect(), &[0.1, f32::NAN, -0.5]), 0.5);
    }

    #[test]
    fn a_value_past_a_samples_range_is_held_at_its_end() {
        let mut samples = [0.0; 5];
        let values = [1e300, -1e300, f64::INFINITY, f64::NAN, 0.1];
        write(Isa::detect(), &values, &mut samples);
        assert_eq!(samples[..3], [f32::MAX, f32::MIN, f32::INFINITY]);
        assert!(samples[3].is_nan());
        assert_eq!(samples[4], 0.1);
        write_unheld(Isa::detect(), &values, &mut samples);
        assert_eq!(
            samples[..3],
            [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY]
        );
        assert!(samples[3].is_nan());
    }
}
