//! Ballistics: a spectrum that rises at its attack and falls at its release, so a display follows
//! a sound without flickering bin to bin.
//!
//! Each bin moves toward the new frame by `1 − e^(−t/τ)` of the way, τ the attack when the bin
//! rises and the release when it falls, and `t` the **audio time** since the previous analysis:
//! how many samples the stream moved, over its rate.

use serde::{Deserialize, Serialize};

use super::isa::kernel;

/// How fast the spectrum follows a louder frame (attack) and a quieter one (release).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ballistics {
    /// The time constant for rising, ms: 63% of a step is covered after it; 0 follows at once.
    pub attack_milliseconds: f32,
    /// The time constant for falling, ms; 0 follows at once.
    pub release_milliseconds: f32,
}

impl Ballistics {
    /// The share of the way to a new value that `seconds` of audio cover, for a time constant of
    /// `ms`: `1 − e^(−t/τ)`, and 1 for a constant of 0.
    #[must_use]
    pub fn factor(ms: f32, seconds: f64) -> f32 {
        if ms <= 0.0 {
            return 1.0;
        }
        (1.0 - (-seconds / (f64::from(ms) * 1e-3)).exp()) as f32
    }
}

kernel! {
    /// One step: each bin of `state` moves toward `values` by `attack` of the way when it rises
    /// and `release` when it falls, and `values` takes the result. Subnormals are flushed to 0 on
    /// their exponent bits so silence after sound never drops into x86 microcode.
    pub fn follow(values: &mut [f32], state: &mut [f32], attack: f32, release: f32) {
        for (v, s) in values.iter_mut().zip(state.iter_mut()) {
            let d = *v - *s;
            let stepped = *s + if d > 0.0 { attack } else { release } * d;
            let stepped = if stepped.to_bits() & 0x7f80_0000 == 0 {
                0.0
            } else {
                stepped
            };
            *s = if s.is_finite() { stepped } else { *v };
            *v = *s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Ballistics, follow};
    use crate::spectrum::isa::Isa;

    #[test]
    fn one_time_constant_covers_63_percent_of_a_step() {
        let f = Ballistics::factor(10.0, 0.010);
        assert!((f - (1.0 - (-1.0_f32).exp())).abs() < 1e-6, "{f}");
        assert_eq!(Ballistics::factor(0.0, 0.010), 1.0);
    }

    #[test]
    fn two_short_steps_are_one_long_one() {
        for isa in [Isa::BASELINE, Isa::detect()] {
            let (attack, release) = (5.0, 80.0);
            let start = [0.0_f32, 1.0, 0.5, 2.0];
            let target = [1.0_f32, 0.0, 0.5, 3.0];
            let mut once_state = start;
            let mut once = target;
            follow(
                isa,
                &mut once,
                &mut once_state,
                Ballistics::factor(attack, 0.010),
                Ballistics::factor(release, 0.010),
            );
            let mut twice_state = start;
            for _ in 0..2 {
                let mut step = target;
                follow(
                    isa,
                    &mut step,
                    &mut twice_state,
                    Ballistics::factor(attack, 0.005),
                    Ballistics::factor(release, 0.005),
                );
            }
            for (a, b) in once_state.iter().zip(&twice_state) {
                assert!((a - b).abs() < 1e-6, "{a} against {b}");
            }
            assert!(once[0] > 0.8 && once[1] > 0.8 && once[2] == 0.5, "{once:?}");
        }
    }

    #[test]
    fn a_state_not_finite_takes_the_new_value() {
        for isa in [Isa::BASELINE, Isa::detect()] {
            let mut state = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];
            let mut values = [1.0_f32, 2.0, 3.0, f32::NAN];
            follow(isa, &mut values, &mut state, 0.5, 0.25);
            assert_eq!(&state[..3], &[1.0, 2.0, 3.0], "{}", isa.name());
            assert_eq!(&values[..3], &[1.0, 2.0, 3.0], "{}", isa.name());
            let mut next = [4.0_f32; 4];
            follow(isa, &mut next, &mut state, 0.5, 0.25);
            assert_eq!(state[3], 4.0, "{}", isa.name());
            assert_eq!(&state[..3], &[2.5, 3.0, 3.5], "{}", isa.name());
        }
    }

    #[test]
    fn a_step_into_the_subnormals_lands_on_zero() {
        for isa in [Isa::BASELINE, Isa::detect()] {
            let mut state = [2e-38_f32, -2e-38, 1.0, -1e-30, 3e-38];
            let mut values = [0.0_f32, 0.0, 0.0, 0.0, 1e-38];
            follow(isa, &mut values, &mut state, 0.5, 0.75);
            assert_eq!(state[0].to_bits(), 0.0_f32.to_bits(), "{}", isa.name());
            assert_eq!(state[1], 0.0, "{}", isa.name());
            assert_eq!(state[2], 0.25, "{}", isa.name());
            assert_eq!(state[3], -1e-30_f32 + 0.5 * 1e-30, "{}", isa.name());
            assert_eq!(
                state[4],
                3e-38_f32 + 0.75 * (1e-38 - 3e-38),
                "{}",
                isa.name()
            );
            assert_eq!(values, state, "{}", isa.name());

            let mut state = [1.0_f32; 3];
            for step in 0..2000 {
                let mut silence = [0.0_f32; 3];
                follow(isa, &mut silence, &mut state, 0.5, 0.05);
                assert!(
                    state.iter().all(|s| !s.is_subnormal()),
                    "{} step {step}: {state:?}",
                    isa.name()
                );
            }
            assert_eq!(state, [0.0; 3], "{}", isa.name());
        }
    }
}
