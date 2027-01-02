//! Equal-loudness weighting: A and C (IEC 61672) and ITU-R 468, each a gain per output bin,
//! planned once from the axis's frequencies and applied as one multiply, so a spectrum reads the
//! way the ear hears it rather than the way a microphone measures it.

use serde::{Deserialize, Serialize};

use super::isa::kernel;

/// Which equal-loudness curve weights the spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Weighting {
    /// None: the stage is skipped.
    #[default]
    Off,
    /// IEC 61672 A: how loud a sound seems; strongly rolls off the low end.
    A,
    /// IEC 61672 C: nearly flat across the audio band, rolled off below about 30 Hz.
    C,
    /// ITU-R 468: how much a noise annoys; it lifts 2 – 12 kHz by up to 12 dB.
    Itu468,
}

impl Weighting {
    /// The curve's level at `hz`, in dB, 0 at 1 kHz; 0 for [`Weighting::Off`], and minus infinity
    /// at or below 0 Hz for the others.
    #[must_use]
    pub fn db(self, hz: f64) -> f64 {
        20.0 * self.gain(hz).log10()
    }

    /// The curve's linear gain at `hz`, 1 at 1 kHz; 1 for [`Weighting::Off`], and 0 at or below
    /// 0 Hz for the others.
    #[must_use]
    pub fn gain(self, hz: f64) -> f64 {
        if self == Self::Off {
            return 1.0;
        }
        if hz <= 0.0 {
            return 0.0;
        }
        self.response(hz) / self.response(1000.0)
    }

    /// The unnormalized magnitude response.
    fn response(self, f: f64) -> f64 {
        let f2 = f * f;
        match self {
            Self::Off => 1.0,
            Self::A => {
                12194.0_f64.powi(2) * f2 * f2
                    / ((f2 + 20.6_f64.powi(2))
                        * ((f2 + 107.7_f64.powi(2)) * (f2 + 737.9_f64.powi(2))).sqrt()
                        * (f2 + 12194.0_f64.powi(2)))
            }
            Self::C => {
                12194.0_f64.powi(2) * f2 / ((f2 + 20.6_f64.powi(2)) * (f2 + 12194.0_f64.powi(2)))
            }
            Self::Itu468 => {
                let h1 = -4.737_338_981_378_384e-24 * f.powi(6)
                    + 2.043_828_333_606_125e-15 * f.powi(4)
                    - 1.363_894_795_463_638e-7 * f2
                    + 1.0;
                let h2 = 1.306_612_257_412_824e-19 * f.powi(5)
                    - 2.118_150_887_518_656e-11 * f.powi(3)
                    + 5.559_488_023_498_642e-4 * f;
                1.246_332_637_532_143e-4 * f / (h1 * h1 + h2 * h2).sqrt()
            }
        }
    }

    /// The gain of each frequency in `hz`, for [`apply`]; empty for [`Weighting::Off`], so the
    /// stage costs nothing when it is off.
    #[must_use]
    pub fn gains(self, hz: &[f32]) -> Vec<f32> {
        if self == Self::Off {
            return Vec::new();
        }
        hz.iter().map(|&f| self.gain(f64::from(f)) as f32).collect()
    }

    /// Writes the gain of each frequency in `hz` into `gains`, one for one over the shorter of
    /// the two: how a planned pipeline changes its curve without allocating. [`Weighting::Off`]
    /// writes 1 everywhere.
    pub fn write_gains(self, hz: &[f32], gains: &mut [f32]) {
        for (gain, &f) in gains.iter_mut().zip(hz) {
            *gain = self.gain(f64::from(f)) as f32;
        }
    }
}

kernel! {
    /// Weights `values` in place by `gains`, one per value (a [`Weighting::gains`] table).
    pub fn apply(values: &mut [f32], gains: &[f32]) {
        for (v, &g) in values.iter_mut().zip(gains) {
            *v *= g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Weighting, apply};
    use crate::spectrum::isa::Isa;

    const TOLERANCE_DB: f64 = 0.15;

    fn assert_table(weighting: Weighting, table: &[(f64, f64)]) {
        for &(hz, db) in table {
            let got = weighting.db(hz);
            assert!(
                (got - db).abs() <= TOLERANCE_DB,
                "{weighting:?} at {hz} Hz: {got:.3} dB, the table says {db}"
            );
        }
    }

    #[test]
    fn a_matches_its_table_at_the_octave_centres() {
        assert_table(
            Weighting::A,
            &[
                (31.62, -39.4),
                (63.10, -26.2),
                (125.9, -16.1),
                (251.2, -8.6),
                (501.2, -3.2),
                (1000.0, 0.0),
                (1995.0, 1.2),
                (3981.0, 1.0),
                (7943.0, -1.1),
                (15849.0, -6.6),
            ],
        );
    }

    #[test]
    fn c_matches_its_table_at_the_octave_centres() {
        assert_table(
            Weighting::C,
            &[
                (31.62, -3.0),
                (63.10, -0.8),
                (125.9, -0.2),
                (251.2, 0.0),
                (501.2, 0.0),
                (1000.0, 0.0),
                (1995.0, -0.2),
                (3981.0, -0.8),
                (7943.0, -3.0),
                (15849.0, -8.5),
            ],
        );
    }

    const ITU_468_TABLE: [(f64, f64); 21] = [
        (31.5, -29.9),
        (63.0, -23.9),
        (100.0, -19.8),
        (200.0, -13.8),
        (400.0, -7.8),
        (800.0, -1.9),
        (1000.0, 0.0),
        (2000.0, 5.6),
        (3150.0, 9.0),
        (4000.0, 10.5),
        (5000.0, 11.7),
        (6300.0, 12.2),
        (7100.0, 12.0),
        (8000.0, 11.4),
        (9000.0, 10.1),
        (10_000.0, 8.1),
        (12_500.0, 0.0),
        (14_000.0, -5.3),
        (16_000.0, -11.7),
        (20_000.0, -22.2),
        (31_500.0, -42.7),
    ];

    #[test]
    fn itu_468_matches_its_table() {
        assert_table(Weighting::Itu468, &ITU_468_TABLE);
    }

    #[test]
    fn itu_468_is_within_a_tenth_of_a_decibel_at_every_point_of_its_table() {
        let worst_decibels = ITU_468_TABLE
            .iter()
            .map(|&(hertz, decibels)| (Weighting::Itu468.db(hertz) - decibels).abs())
            .fold(0.0_f64, f64::max);
        assert!(worst_decibels <= 0.1, "{worst_decibels:.4} dB off");
    }

    #[test]
    fn off_costs_nothing_and_dc_is_silent() {
        assert!(Weighting::Off.gains(&[0.0, 1000.0]).is_empty());
        for weighting in [Weighting::A, Weighting::C, Weighting::Itu468] {
            assert_eq!(weighting.gain(0.0), 0.0);
            assert!((weighting.gain(1000.0) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn applying_the_gains_multiplies_every_value() {
        let gains = Weighting::A.gains(&[100.0, 1000.0, 10_000.0]);
        for isa in [Isa::BASELINE, Isa::detect()] {
            let mut values = vec![2.0_f32; 3];
            apply(isa, &mut values, &gains);
            for (v, g) in values.iter().zip(&gains) {
                assert_eq!(*v, 2.0 * g);
            }
        }
    }
}
