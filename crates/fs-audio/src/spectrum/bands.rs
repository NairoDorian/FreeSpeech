//! Bands of a spectrum: a few ranges of its frequency axis, each reduced to one value.
//!
//! A [`BandPlan`] says, once for an axis and a set of edges, which run of values each band holds;
//! [`BandPlan::reduce`] then makes one value a band in one pass over the values, allocating
//! nothing.

use std::ops::Range;

use serde::{Deserialize, Serialize};

/// What the one value of a band is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandMeasure {
    /// The loudest of its values: no narrow peak is dropped.
    Peak,
    /// The mean of its values, each weighted by the hertz it spans on the axis.
    MeanOverHertz,
    /// The root of the mean of its squared values, each weighted by the hertz it spans.
    RmsOverHertz,
}

/// How a run of band edges is spread between a lowest and a highest frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandSpacing {
    /// Each band as many octaves wide as the next.
    Logarithmic,
    /// Each band as many hertz wide as the next.
    Linear,
    /// Each band as wide as the next on the mel scale, `2595 · log10(1 + f / 700)`.
    Mel,
}

/// Writes the `band_count + 1` edges of `band_count` bands spread by `spacing` from `lowest_hz` to
/// `highest_hz` into `edges_hz`, emptied first.
pub fn spread_band_edges(
    spacing: BandSpacing,
    lowest_hz: f64,
    highest_hz: f64,
    band_count: usize,
    edges_hz: &mut Vec<f32>,
) {
    let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    edges_hz.clear();
    edges_hz.extend((0..=band_count).map(|edge| {
        if edge == 0 {
            return lowest_hz as f32;
        }
        if edge == band_count {
            return highest_hz as f32;
        }
        let along = edge as f64 / band_count as f64;
        let hz = match spacing {
            BandSpacing::Logarithmic => lowest_hz * (highest_hz / lowest_hz).powf(along),
            BandSpacing::Linear => lowest_hz + (highest_hz - lowest_hz) * along,
            BandSpacing::Mel => {
                let at = mel(lowest_hz) + (mel(highest_hz) - mel(lowest_hz)) * along;
                700.0 * (10.0_f64.powf(at / 2595.0) - 1.0)
            }
        };
        hz as f32
    }));
}

/// The first fault of a run of band edges, in words, or `None` when they part bands: two edges or
/// more, each finite and not below 0, each above the one before.
#[must_use]
pub fn band_edges_fault(edges_hz: &[f32]) -> Option<String> {
    if edges_hz.len() < 2 {
        return Some(format!(
            "{} edge(s) part no band: two or more are needed",
            edges_hz.len()
        ));
    }
    if let Some(bad) = edges_hz.iter().find(|hz| !(hz.is_finite() && **hz >= 0.0)) {
        return Some(format!("an edge of {bad} Hz is not a frequency"));
    }
    edges_hz
        .windows(2)
        .find(|pair| pair[1] <= pair[0])
        .map(|pair| {
            format!(
                "the edge {} Hz does not rise above the one before, {} Hz",
                pair[1], pair[0]
            )
        })
}

/// Which values of a spectrum each band holds, planned once for an axis and a set of edges.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BandPlan {
    runs: Vec<(usize, usize)>,
    spans_hz: Vec<f32>,
    value_count: usize,
}

impl BandPlan {
    /// `band_count` bands that each hold an equal share of a spectrum's `value_count` values, in
    /// order.
    #[must_use]
    pub fn equal_shares(value_count: usize, band_count: usize) -> Self {
        let runs = (0..band_count)
            .map(|band| {
                (
                    band * value_count / band_count,
                    (band + 1) * value_count / band_count,
                )
            })
            .collect();
        Self {
            runs,
            spans_hz: Vec::new(),
            value_count,
        }
    }

    /// The bands between each two consecutive `edges_hz`, on an axis whose values stand at
    /// `frequencies_hz`, rising.
    #[must_use]
    pub fn between_edges(frequencies_hz: &[f32], edges_hz: &[f32]) -> Self {
        let band_count = edges_hz.len().saturating_sub(1);
        let below = |edge: f32| frequencies_hz.partition_point(|hz| *hz < edge);
        let runs = (0..band_count)
            .map(|band| {
                let end = if band + 1 == band_count {
                    frequencies_hz.partition_point(|hz| *hz <= edges_hz[band + 1])
                } else {
                    below(edges_hz[band + 1])
                };
                let start = below(edges_hz[band]);
                (start, end.max(start))
            })
            .collect();
        Self {
            runs,
            spans_hz: Vec::new(),
            value_count: frequencies_hz.len(),
        }
    }

    /// Attaches each value's span on the axis from `frequencies_hz` for the over-hertz measures.
    #[must_use]
    pub fn weighted_by_hertz(mut self, frequencies_hz: &[f32]) -> Self {
        let count = frequencies_hz.len();
        self.spans_hz.clear();
        if count != self.value_count || count < 2 {
            return self;
        }
        let at = |index: usize| f64::from(frequencies_hz[index]);
        self.spans_hz.extend((0..count).map(|index| {
            let before = at(index.saturating_sub(1));
            let after = at((index + 1).min(count - 1));
            ((after - before) / 2.0) as f32
        }));
        self
    }

    /// How many bands.
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.runs.len()
    }

    /// How many values the spectrum it was planned for holds.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.value_count
    }

    /// The values band `band` holds, as a range of the spectrum's values.
    #[must_use]
    pub fn values_of_band(&self, band: usize) -> Range<usize> {
        self.runs.get(band).map_or(0..0, |&(start, end)| start..end)
    }

    /// How many bands hold no value of the spectrum.
    #[must_use]
    pub fn empty_band_count(&self) -> usize {
        self.runs.iter().filter(|(start, end)| start == end).count()
    }

    /// Reduces `values` into `bands` without allocating, returning how many values were non-finite.
    pub fn reduce(
        &self,
        values: &[f32],
        measure: BandMeasure,
        empty_band_value: f32,
        bands: &mut [f32],
    ) -> usize {
        let mut not_finite = 0;
        for (band, &(start, end)) in bands.iter_mut().zip(&self.runs) {
            let (start, end) = (start.min(values.len()), end.min(values.len()));
            let held = &values[start..end];
            let bad = held.iter().filter(|value| !value.is_finite()).count();
            not_finite += bad;
            *band = if bad == held.len() {
                empty_band_value
            } else {
                match measure {
                    BandMeasure::Peak => loudest(held, bad > 0),
                    BandMeasure::MeanOverHertz | BandMeasure::RmsOverHertz => {
                        self.mean_over_hertz(held, start, measure == BandMeasure::RmsOverHertz)
                    }
                }
            };
        }
        not_finite
    }

    fn mean_over_hertz(&self, held: &[f32], start: usize, squared: bool) -> f32 {
        let spans = self.spans_hz.get(start..start + held.len());
        let (mut sum, mut weight) = (0.0_f64, 0.0_f64);
        for (index, &value) in held.iter().enumerate() {
            if !value.is_finite() {
                continue;
            }
            let span = spans.map_or(1.0, |spans| f64::from(spans[index]));
            let value = f64::from(value);
            sum += span * if squared { value * value } else { value };
            weight += span;
        }
        if weight <= 0.0 {
            let finite = held.iter().filter(|value| value.is_finite());
            let count = finite.clone().count().max(1) as f64;
            sum = finite
                .map(|&value| {
                    let value = f64::from(value);
                    if squared { value * value } else { value }
                })
                .sum();
            weight = count;
        }
        let mean = sum / weight;
        (if squared { mean.sqrt() } else { mean }) as f32
    }
}

fn loudest(held: &[f32], skip_not_finite: bool) -> f32 {
    let loudest = if skip_not_finite {
        held.iter()
            .copied()
            .filter(|value| value.is_finite())
            .reduce(f32::max)
    } else {
        held.iter().copied().reduce(f32::max)
    };
    loudest.unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_axis(count: usize, top_hz: f32) -> Vec<f32> {
        (0..count)
            .map(|index| top_hz * index as f32 / (count - 1) as f32)
            .collect()
    }

    #[test]
    fn a_band_holds_the_values_from_its_lower_edge_up_to_its_upper_one_and_the_last_its_top_too() {
        let axis = linear_axis(11, 1000.0);
        let plan = BandPlan::between_edges(&axis, &[0.0, 250.0, 500.0, 1000.0]);
        assert_eq!(plan.band_count(), 3);
        assert_eq!(plan.value_count(), 11);
        assert_eq!(plan.values_of_band(0), 0..3);
        assert_eq!(plan.values_of_band(1), 3..5);
        assert_eq!(plan.values_of_band(2), 5..11);
        assert_eq!(plan.values_of_band(3), 0..0);
        assert_eq!(plan.empty_band_count(), 0);
        let mut values = vec![0.1_f32; 11];
        values[10] = 0.9;
        let mut bands = [0.0_f32; 3];
        assert_eq!(plan.reduce(&values, BandMeasure::Peak, 0.0, &mut bands), 0);
        assert_eq!(bands, [0.1, 0.1, 0.9]);
        let inside = BandPlan::between_edges(&axis, &[150.0, 450.0]);
        assert_eq!(inside.values_of_band(0), 2..5);
    }

    #[test]
    fn a_band_the_axis_has_no_value_in_reads_the_value_given_for_it() {
        let axis = linear_axis(11, 1000.0);
        let plan = BandPlan::between_edges(&axis, &[0.0, 110.0, 190.0, 1000.0, 2000.0, 3000.0]);
        assert_eq!(plan.empty_band_count(), 2);
        assert!(plan.values_of_band(1).is_empty());
        assert!(plan.values_of_band(4).is_empty());
        let values = vec![0.5_f32; 11];
        for measure in [
            BandMeasure::Peak,
            BandMeasure::MeanOverHertz,
            BandMeasure::RmsOverHertz,
        ] {
            let mut bands = [9.0_f32; 5];
            plan.reduce(&values, measure, -90.0, &mut bands);
            assert_eq!(bands, [0.5, -90.0, 0.5, 0.5, -90.0], "{measure:?}");
        }
    }

    #[test]
    fn equal_shares_part_the_values_in_order_and_need_no_frequency() {
        let plan = BandPlan::equal_shares(10, 4);
        let runs: Vec<Range<usize>> = (0..4).map(|band| plan.values_of_band(band)).collect();
        assert_eq!(runs, [0..2, 2..5, 5..7, 7..10]);
        let values: Vec<f32> = (0..10).map(|index| index as f32).collect();
        let mut bands = [0.0_f32; 4];
        plan.reduce(&values, BandMeasure::Peak, 0.0, &mut bands);
        assert_eq!(bands, [1.0, 4.0, 6.0, 9.0]);
        plan.reduce(&values, BandMeasure::MeanOverHertz, 0.0, &mut bands);
        assert_eq!(bands, [0.5, 3.0, 5.5, 8.0]);
        let crowded = BandPlan::equal_shares(2, 5);
        assert_eq!(crowded.empty_band_count(), 3);
        assert_eq!(BandPlan::equal_shares(0, 3).empty_band_count(), 3);
        assert_eq!(BandPlan::equal_shares(8, 0).band_count(), 0);
    }

    #[test]
    fn a_mean_over_hertz_does_not_move_with_how_many_values_the_axis_gives_a_band() {
        let level = |hz: f32| if hz < 500.0 { 1.0_f32 } else { 3.0 };
        let even = linear_axis(1001, 1000.0);
        let dense_low: Vec<f32> = (0..=800)
            .map(|index| index as f32 * 0.625)
            .chain((1..=100).map(|index| 500.0 + index as f32 * 5.0))
            .collect();
        let mut means = Vec::new();
        for axis in [&even, &dense_low] {
            let values: Vec<f32> = axis.iter().map(|&hz| level(hz)).collect();
            let plan = BandPlan::between_edges(axis, &[0.0, 1000.0]).weighted_by_hertz(axis);
            let mut bands = [0.0_f32; 1];
            plan.reduce(&values, BandMeasure::MeanOverHertz, 0.0, &mut bands);
            means.push(bands[0]);
            assert!((bands[0] - 2.0).abs() < 0.01, "{}", bands[0]);
            plan.reduce(&values, BandMeasure::RmsOverHertz, 0.0, &mut bands);
            assert!((bands[0] - 5.0_f32.sqrt()).abs() < 0.01, "{}", bands[0]);
        }
        assert!((means[0] - means[1]).abs() < 0.01, "{means:?}");
    }

    #[test]
    fn a_value_not_finite_is_left_out_of_its_band_and_counted() {
        let axis = linear_axis(8, 700.0);
        let plan = BandPlan::between_edges(&axis, &[0.0, 400.0, 700.0]).weighted_by_hertz(&axis);
        let values = [
            0.2,
            f32::NAN,
            0.6,
            0.4,
            f32::INFINITY,
            f32::NAN,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut bands = [0.0_f32; 2];
        for measure in [
            BandMeasure::Peak,
            BandMeasure::MeanOverHertz,
            BandMeasure::RmsOverHertz,
        ] {
            let not_finite = plan.reduce(&values, measure, -1.0, &mut bands);
            assert_eq!(not_finite, 5, "{measure:?}");
            assert!(
                bands[0].is_finite() && bands[0] > 0.0,
                "{measure:?}: {bands:?}"
            );
            assert_eq!(bands[1], -1.0, "{measure:?}");
        }
        plan.reduce(&values, BandMeasure::Peak, -1.0, &mut bands);
        assert_eq!(bands[0], 0.6);
        let huge = [f32::MAX; 8];
        assert_eq!(
            plan.reduce(&huge, BandMeasure::MeanOverHertz, 0.0, &mut bands),
            0
        );
        assert_eq!(bands, [f32::MAX; 2]);
    }

    #[test]
    fn edges_are_spread_by_octaves_hertz_or_mels_and_their_ends_are_the_ones_given() {
        let mut edges = Vec::new();
        spread_band_edges(BandSpacing::Logarithmic, 20.0, 20_480.0, 10, &mut edges);
        assert_eq!(edges.len(), 11);
        for (edge, expected) in edges.iter().zip([20.0_f32, 40.0, 80.0, 160.0, 320.0]) {
            assert!((edge - expected).abs() < expected * 1e-5, "{edges:?}");
        }
        assert_eq!((edges[0], edges[10]), (20.0, 20_480.0));
        spread_band_edges(BandSpacing::Linear, 0.0, 24_000.0, 4, &mut edges);
        assert_eq!(edges, [0.0, 6000.0, 12_000.0, 18_000.0, 24_000.0]);
        spread_band_edges(BandSpacing::Mel, 20.0, 20_000.0, 8, &mut edges);
        assert_eq!((edges[0], edges[8]), (20.0, 20_000.0));
        assert!(band_edges_fault(&edges).is_none(), "{edges:?}");
        let (first, last) = (edges[1] - edges[0], edges[8] - edges[7]);
        assert!(first < last / 10.0, "{edges:?}");
        assert!(edges[1] > 40.0, "{edges:?}");
        spread_band_edges(BandSpacing::Logarithmic, 100.0, 200.0, 1, &mut edges);
        assert_eq!(edges, [100.0, 200.0]);
    }

    #[test]
    fn edges_that_part_no_band_are_named() {
        assert!(band_edges_fault(&[0.0, 250.0, 4000.0]).is_none());
        for (edges, part) in [
            (&[][..], "two or more"),
            (&[100.0][..], "two or more"),
            (&[0.0, 250.0, 250.0][..], "does not rise"),
            (&[0.0, 500.0, 250.0][..], "does not rise"),
            (&[-1.0, 250.0][..], "not a frequency"),
            (&[0.0, f32::NAN][..], "not a frequency"),
            (&[0.0, f32::INFINITY][..], "not a frequency"),
        ] {
            let fault = band_edges_fault(edges).unwrap_or_default();
            assert!(fault.contains(part), "{edges:?}: {fault}");
        }
        let plan = BandPlan::between_edges(&[0.0, 100.0], &[50.0]);
        assert_eq!(plan.band_count(), 0);
        assert_eq!(plan.reduce(&[1.0, 2.0], BandMeasure::Peak, 0.0, &mut []), 0);
    }
}
