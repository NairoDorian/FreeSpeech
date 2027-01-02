//! Spectrum pipeline unit and randomized property tests.

use super::level::{fast_db, log2_approx};
use super::window::{bessel_i0, kaiser_beta_for_sidelobes};
use super::*;

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32)
    }

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize % (hi - lo))
    }
}

fn sine(sample_rate: f32, hz: f32, amplitude: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| {
            amplitude
                * (std::f64::consts::TAU * f64::from(hz) * n as f64 / f64::from(sample_rate)).sin()
                    as f32
        })
        .collect()
}

fn noise(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn raw(sample_rate: f32, window_sample_count: usize, fft_size: usize) -> SpectrumConfig {
    SpectrumConfig {
        sample_rate,
        window_sample_count,
        fft_size,
        scale: Scale::Linear,
        blend: 0.0,
        max_hertz: sample_rate / 2.0,
        ..SpectrumConfig::default()
    }
}

#[test]
fn bessel_i0_matches_reference_values() {
    for (x, expected) in [
        (0.0, 1.0),
        (1.0, 1.266_065_877_752_008_4),
        (5.0, 27.239_871_823_604_44),
    ] {
        assert!(
            (bessel_i0(x) / expected - 1.0).abs() < 1e-14,
            "I0({x}) = {}",
            bessel_i0(x)
        );
    }
}

fn highest_sidelobe_db(coefficients: &[f32]) -> f64 {
    let size = (coefficients.len() * 64).next_power_of_two();
    let mut fft = RealFft::new(size);
    fft.input_mut()[..coefficients.len()].copy_from_slice(coefficients);
    fft.run();
    let mags: Vec<f64> = fft.output().iter().map(|c| f64::from(c.norm())).collect();
    let first_null = (1..mags.len() - 1)
        .find(|&k| mags[k] <= mags[k - 1] && mags[k] <= mags[k + 1])
        .expect("a null");
    let sidelobe = mags[first_null..].iter().copied().fold(0.0, f64::max);
    20.0 * (sidelobe / mags[0]).log10()
}

#[test]
fn an_auto_kaiser_window_puts_its_sidelobes_at_the_floor() {
    for floor_db in [40.0_f32, 60.0, 80.0, 100.0] {
        let window = Window::new(
            WindowKind::Kaiser(KaiserBeta::Auto { floor_db }),
            1024,
            Normalization::CoherentGain,
        );
        let level = highest_sidelobe_db(window.coefficients());
        assert!(
            (level + f64::from(floor_db)).abs() < 1.5,
            "floor {floor_db} dB: β {:?}, highest sidelobe {level:.2} dB",
            window.kaiser_beta()
        );
    }
    assert_eq!(kaiser_beta_for_sidelobes(10.0), 0.0);
}

#[test]
fn coherent_gain_makes_the_window_mean_one() {
    for kind in [
        WindowKind::Hann,
        WindowKind::BlackmanHarris,
        WindowKind::Kaiser(KaiserBeta::Manual(15.0)),
    ] {
        let window = Window::new(kind, 3175, Normalization::CoherentGain);
        let mean = window
            .coefficients()
            .iter()
            .map(|&c| f64::from(c))
            .sum::<f64>()
            / 3175.0;
        assert!((mean - 1.0).abs() < 1e-5, "{kind:?}: mean {mean}");
    }
}

#[test]
fn fast_db_matches_f64() {
    let mut worst = 0.0_f64;
    for i in 0..200_000 {
        let x = 10f64.powf(-12.0 + 24.0 * f64::from(i) / 200_000.0) as f32;
        let exact = 20.0 * f64::from(x).log10();
        worst = worst.max((f64::from(fast_db(x)) - exact).abs());
    }
    assert!(worst < 5e-5, "worst error {worst} dB");
    assert!(log2_approx(0.0) < -126.0);
}

#[test]
fn the_raw_grid_is_a_copy() {
    let mut analyzer = SpectrumAnalyzer::new(raw(48_000.0, 4096, 4096)).expect("plan");
    assert!(analyzer.info().linear_grid);
    assert_eq!(analyzer.info().aggregated_bins, 0);
    let input = noise(4096, 7);
    let out = analyzer.analyze(&input).to_vec();
    assert_eq!(Some(out.as_slice()), analyzer.layers.first_magnitudes());
}

#[test]
fn the_groups_past_one_window_read_two_before_any_gather() {
    let axis = Axis {
        scale: Scale::Log,
        blend: 0.963,
        floor_hertz: 20.0,
        max_hertz: 22_050.0,
        bins: 16384,
    };
    for (aggregation, gathered) in [(Aggregation::Peak, 0), (Aggregation::Off, 128)] {
        let warp = Warp::new(&axis, 44_100.0, 16384, Interpolation::Linear, aggregation);
        let (one, two, groups) = warp.windowed_groups();
        assert!(two > 100, "{aggregation:?}: {two} groups in two windows");
        assert_eq!(
            groups - one - two,
            gathered,
            "{aggregation:?}: gathered groups"
        );
    }
}

#[test]
fn both_interpolations_reproduce_a_linear_spectrum_exactly() {
    let src: Vec<f32> = (0..8193).map(|k| 3.0 * k as f32 + 1.0).collect();
    for interpolation in [Interpolation::Linear, Interpolation::Cubic] {
        let axis = Axis {
            scale: Scale::Log,
            blend: 0.963,
            floor_hertz: 20.0,
            max_hertz: 20_000.0,
            bins: 16384,
        };
        let warp = Warp::new(&axis, 48_000.0, 16384, interpolation, Aggregation::Off);
        let mut dst = vec![0.0; 16384];
        warp.apply(Isa::detect(), &src, &mut dst);
        let bin_hz = 48_000.0 / 16384.0;
        for (i, (&d, &hz)) in dst
            .iter()
            .zip(warp.frequencies())
            .enumerate()
            .skip(1)
            .take(16380)
        {
            let expected = 3.0 * hz / bin_hz + 1.0;
            assert!(
                (d - expected).abs() <= 1e-3 * expected,
                "{interpolation:?} bin {i}: {d} vs {expected}"
            );
        }
    }
}

#[test]
fn peak_aggregation_never_drops_a_narrow_peak() {
    let axis = Axis {
        scale: Scale::Log,
        blend: 1.0,
        floor_hertz: 20.0,
        max_hertz: 24_000.0,
        bins: 1024,
    };
    let peak = Warp::new(
        &axis,
        48_000.0,
        16384,
        Interpolation::Linear,
        Aggregation::Peak,
    );
    let off = Warp::new(
        &axis,
        48_000.0,
        16384,
        Interpolation::Linear,
        Aggregation::Off,
    );
    assert!(peak.aggregated_bins() > 100);
    for spike in [5000_usize, 6001, 7777, 8100] {
        let mut src = vec![0.01_f32; 8193];
        src[spike] = 1.0;
        let (mut a, mut b) = (vec![0.0; 1024], vec![0.0; 1024]);
        peak.apply(Isa::detect(), &src, &mut a);
        off.apply(Isa::detect(), &src, &mut b);
        assert_eq!(a.iter().copied().fold(0.0, f32::max), 1.0);
        assert!(b.iter().copied().fold(0.0, f32::max) <= 1.0);
    }
}

#[test]
fn a_sine_is_found_at_its_frequency() {
    let mut analyzer = SpectrumAnalyzer::new(SpectrumConfig::default()).expect("plan");
    let info = analyzer.info().clone();
    assert_eq!(
        (info.fft_size, info.bins, info.kaiser_beta),
        (16384, 8193, Some(15.0))
    );
    assert!(!info.linear_grid && info.aggregated_bins > 0);
    for hz in [55.0_f32, 440.0, 1000.0, 9_876.0] {
        analyzer.analyze(&sine(48_000.0, hz, 0.5, 3175));
        let found = analyzer.peak_frequency_hertz();
        assert!(
            (found - hz).abs() < 2.0 * info.hz_per_fft_bin,
            "{hz} Hz found at {found} Hz"
        );
    }
}

#[test]
fn a_weighted_spectrum_is_the_spectrum_times_its_curve() {
    let input: Vec<f32> = sine(48_000.0, 100.0, 0.5, 3175)
        .iter()
        .zip(sine(48_000.0, 2000.0, 0.3, 3175))
        .map(|(a, b)| a + b)
        .collect();
    let config = SpectrumConfig {
        normalization: Normalization::FullScale,
        ..SpectrumConfig::default()
    };
    let mut flat = SpectrumAnalyzer::new(config).expect("plan");
    let flat_out = flat.analyze(&input).to_vec();
    assert!((flat.peak_frequency_hertz() - 100.0).abs() < 6.0);
    let mut heard = SpectrumAnalyzer::new(SpectrumConfig {
        weighting: Weighting::A,
        ..config
    })
    .expect("plan");
    let heard_out = heard.analyze(&input).to_vec();
    for ((&w, &f), &hz) in heard_out.iter().zip(&flat_out).zip(heard.frequencies()) {
        assert_eq!(w, f * Weighting::A.gain(f64::from(hz)) as f32, "{hz} Hz");
    }
    assert!((heard.peak_frequency_hertz() - 2000.0).abs() < 6.0);
}

#[test]
fn a_subnormal_sample_is_read_as_silence_and_not_counted() {
    for isa in [Isa::BASELINE, Isa::detect()] {
        let config = SpectrumConfig::default();
        let mut tail = sine(44_100.0, 1000.0, 0.5, 4000);
        let mut zeroed = tail.clone();
        for (i, (x, z)) in tail.iter_mut().zip(&mut zeroed).enumerate().skip(2000) {
            if i % 3 != 0 {
                *x = if i.is_multiple_of(2) {
                    1e-39
                } else {
                    -f32::from_bits(1)
                };
                *z = 0.0;
            }
        }
        let mut analyzer = SpectrumAnalyzer::with_isa(config, isa).expect("plan");
        let read = analyzer.analyze(&tail).to_vec();
        assert_eq!(analyzer.not_finite_samples(), 0, "{}", isa.name());
        let mut reference = SpectrumAnalyzer::with_isa(config, isa).expect("plan");
        let expected = reference.analyze(&zeroed).to_vec();
        assert!(
            read.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{}",
            isa.name()
        );
    }
}

#[test]
fn silence_after_sound_falls_to_zero_through_ballistics() {
    for level in [
        Level::Linear,
        Level::DbNormalized {
            reference: DbReference::FullScale,
            range_db: 100.0,
        },
    ] {
        let config = SpectrumConfig {
            level,
            ballistics: Some(Ballistics {
                attack_milliseconds: 5.0,
                release_milliseconds: 50.0,
            }),
            ..SpectrumConfig::default()
        };
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        let tone = sine(48_000.0, 1000.0, 0.5, 4000);
        for _ in 0..5 {
            analyzer.analyze_advanced(&tone, Some(480));
        }
        let silence = vec![0.0_f32; 4000];
        for frame in 0..600 {
            let out = analyzer.analyze_advanced(&silence, Some(480));
            assert!(
                out.iter().all(|v| !v.is_subnormal()),
                "{level:?}, frame {frame}"
            );
        }
        assert!(analyzer.output().iter().all(|&v| v == 0.0), "{level:?}");
    }
}

#[test]
fn a_sample_not_finite_is_read_as_silence_counted_and_never_kept() {
    let config = SpectrumConfig {
        normalization: Normalization::FullScale,
        ballistics: Some(Ballistics {
            attack_milliseconds: 5.0,
            release_milliseconds: 50.0,
        }),
        ..SpectrumConfig::default()
    };
    let tone = sine(48_000.0, 1000.0, 0.5, 4000);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        analyzer.analyze_advanced(&tone, Some(480));
        assert_eq!(analyzer.not_finite_samples(), 0);
        let mut broken = tone.clone();
        let newest = broken.len() - 1;
        broken[newest] = bad;
        broken[0] = bad;
        let during = analyzer.analyze_advanced(&broken, Some(480)).to_vec();
        assert_eq!(analyzer.not_finite_samples(), 1, "{bad}");
        assert!(during.iter().all(|v| v.is_finite()), "{bad}");
        for _ in 0..3 {
            let after = analyzer.analyze_advanced(&tone, Some(480)).to_vec();
            assert!(after.iter().all(|v| v.is_finite()), "{bad}");
        }
        assert_eq!(analyzer.not_finite_samples(), 0);
        assert!((analyzer.peak_frequency_hertz() - 1000.0).abs() < 20.0);
    }
}

#[test]
fn ballistics_follow_audio_time_not_frames() {
    let config = SpectrumConfig {
        normalization: Normalization::FullScale,
        ballistics: Some(Ballistics {
            attack_milliseconds: 5.0,
            release_milliseconds: 50.0,
        }),
        ..SpectrumConfig::default()
    };
    let (quiet, loud) = (
        sine(48_000.0, 1000.0, 0.1, 3175),
        sine(48_000.0, 1000.0, 0.8, 3175),
    );
    let mut once = SpectrumAnalyzer::new(config).expect("plan");
    once.analyze_advanced(&quiet, Some(480));
    assert!(!once.clocked());
    let once_out = once.analyze_advanced(&loud, Some(480)).to_vec();
    assert!(once.clocked());
    let mut twice = SpectrumAnalyzer::new(config).expect("plan");
    twice.analyze_advanced(&quiet, Some(480));
    twice.analyze_advanced(&loud, Some(240));
    let twice_out = twice.analyze_advanced(&loud, Some(240)).to_vec();
    for (a, b) in once_out.iter().zip(&twice_out) {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1e-3), "{a} against {b}");
    }
    let peak = once.peak().bin;
    let expected = 0.1 + 0.7 * (1.0 - (-2.0_f32).exp());
    assert!((once_out[peak] - expected).abs() < 0.01);
    let mut flat = SpectrumAnalyzer::new(SpectrumConfig {
        ballistics: None,
        ..config
    })
    .expect("plan");
    let flat_out = flat.analyze(&loud).to_vec();
    assert_eq!(once.analyze(&loud), flat_out.as_slice());
    assert!(!once.clocked());
}

#[test]
fn the_features_of_a_tone_and_of_noise_are_what_they_mean() {
    let config = SpectrumConfig {
        features: true,
        ..SpectrumConfig::default()
    };
    let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
    let tone = sine(48_000.0, 1000.0, 0.5, 3175);
    analyzer.analyze(&tone);
    let f = *analyzer.features().expect("taken");
    assert!((f.centroid_hertz - 1000.0).abs() < 30.0, "{f:?}");
    assert!((f.rolloff_hertz - 1000.0).abs() < 30.0, "{f:?}");
    assert!(f.flatness < 0.01, "{f:?}");
    assert!((f.rms_db - 20.0 * (0.5_f32 / 2.0_f32.sqrt()).log10()).abs() < 0.1);
    assert!(f.mid_db > f.bass_db + 40.0 && f.mid_db > f.high_db + 40.0);
    assert_eq!(f.flux, 0.0);
    analyzer.analyze(&tone);
    assert!(analyzer.features().expect("taken").flux < 1e-6);
    let louder = sine(48_000.0, 1000.0, 1.0, 3175);
    analyzer.analyze(&louder);
    let flux = analyzer.features().expect("taken").flux;
    assert!((flux - 0.5).abs() < 0.01);
    analyzer.analyze(&noise(3175, 11));
    let f = *analyzer.features().expect("taken");
    assert!((0.45..0.7).contains(&f.flatness), "{f:?}");
    assert!((f.centroid_hertz - 12_000.0).abs() < 1000.0, "{f:?}");
    let mut plain = SpectrumAnalyzer::new(SpectrumConfig::default()).expect("plan");
    plain.analyze(&tone);
    assert!(plain.features().is_none());
}

#[test]
fn an_attack_out_of_silence_has_its_flux_with_one_window_and_with_several() {
    let several = Some(MultiFft {
        layers: 3,
        hop_scaled: false,
    });
    for multi_fft in [None, several] {
        let mut analyzer = SpectrumAnalyzer::new(SpectrumConfig {
            features: true,
            multi_fft,
            ..SpectrumConfig::default()
        })
        .expect("plan");
        analyzer.analyze(&[0.0; 4096]);
        analyzer.analyze(&sine(48_000.0, 1000.0, 0.5, 4096));
        let flux = analyzer.features().expect("taken").flux;
        assert!(flux > 0.99, "{multi_fft:?}: {flux}");
    }
}

#[test]
fn the_avx2_features_match_the_baseline_features() {
    let avx2 = Isa::detect();
    if !avx2.is_avx2_fma() {
        return;
    }
    let config = SpectrumConfig {
        features: true,
        ..SpectrumConfig::default()
    };
    let input = noise(3175, 5);
    let mut fast = SpectrumAnalyzer::with_isa(config, avx2).expect("plan");
    let mut base = SpectrumAnalyzer::with_isa(config, Isa::BASELINE).expect("plan");
    for frame in [noise(3175, 5), input] {
        fast.analyze(&frame);
        base.analyze(&frame);
    }
    let (a, b) = (
        fast.features().expect("taken"),
        base.features().expect("taken"),
    );
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-3 * x.abs().max(y.abs()).max(1.0);
    assert!(
        close(a.centroid_hertz, b.centroid_hertz)
            && close(a.flatness, b.flatness)
            && close(a.flux, b.flux)
            && close(a.rms_db, b.rms_db)
            && close(a.mid_db, b.mid_db),
        "{a:?} against {b:?}"
    );
    assert!((a.rolloff_hertz - b.rolloff_hertz).abs() <= 3.0);
}

#[test]
fn a_full_scale_sine_reads_its_reference() {
    for (normalization, expected) in [
        (Normalization::CoherentGain, 2048.0_f32),
        (Normalization::FullScale, 1.0),
    ] {
        let config = SpectrumConfig {
            normalization,
            ..raw(48_000.0, 4096, 4096)
        };
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        analyzer.analyze(&sine(48_000.0, 1500.0, 1.0, 4096));
        let peak = analyzer.peak();
        assert_eq!(peak.bin, 128);
        assert!((peak.value / expected - 1.0).abs() < 1e-3);
    }
}

fn multi_raw(normalization: Normalization) -> SpectrumConfig {
    SpectrumConfig {
        normalization,
        multi_fft: Some(MultiFft::all()),
        ..raw(48_000.0, 3175, 16384)
    }
}

#[test]
fn multi_fft_plans_six_layers_on_the_longest_grid() {
    let analyzer = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    let info = analyzer.info();
    assert_eq!(
        (
            info.layers,
            info.window_sample_count,
            info.fft_size,
            info.bins
        ),
        (6, 32768, 32768, 16385)
    );
    assert!(info.linear_grid);
}

#[test]
fn multi_fft_reads_a_steady_sine_at_the_first_layers_scale() {
    let input = sine(48_000.0, 1500.0, 1.0, 32768);
    for (normalization, expected) in [
        (Normalization::CoherentGain, 512.0_f32),
        (Normalization::FullScale, 1.0),
    ] {
        let mut analyzer = SpectrumAnalyzer::new(multi_raw(normalization)).expect("plan");
        analyzer.analyze(&input);
        let peak = analyzer.peak();
        assert_eq!(peak.bin, 1024, "{normalization:?}");
        assert!((peak.value / expected - 1.0).abs() < 1e-3);
        assert_eq!(analyzer.layers_computed(), 6);
        assert!((analyzer.peak_frequency_hertz() - 1500.0).abs() < 1e-3);
    }
}

#[test]
fn multi_fft_is_the_average_of_its_layers() {
    let input = noise(32768, 5);
    let mut multi = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    let average = multi.analyze(&input).to_vec();
    let mut by_hand = vec![0.0_f64; average.len()];
    for k in 0..6 {
        let mut layer = SpectrumAnalyzer::new(SpectrumConfig {
            output_bins: OutputBins::Fixed(average.len()),
            ..raw(48_000.0, 1024 << k, 16384)
        })
        .expect("plan");
        assert_eq!(layer.frequencies(), multi.frequencies());
        assert_eq!(layer.info().aggregated_bins, 0);
        for (sum, v) in by_hand.iter_mut().zip(layer.analyze(&input)) {
            *sum += f64::from(*v) / f64::from(1_u32 << k) / 6.0;
        }
    }
    let scale = by_hand.iter().copied().fold(0.0, f64::max);
    let worst = average
        .iter()
        .zip(&by_hand)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max);
    assert!(worst <= 1e-5 * scale, "worst difference {worst} of {scale}");
}

#[test]
fn multi_fft_skips_silent_layers() {
    let mut analyzer = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    let mut input = noise(32768, 9);
    input[32768 - 3000..].fill(0.0);
    analyzer.analyze(&input);
    assert_eq!(analyzer.layers_computed(), 4);
    assert!(analyzer.output().iter().any(|&v| v > 0.0));
    analyzer.analyze(&[0.0; 32768]);
    assert_eq!(analyzer.layers_computed(), 0);
    assert!(analyzer.output().iter().all(|&v| v == 0.0));
}

fn hop_scaled_raw() -> SpectrumConfig {
    SpectrumConfig {
        multi_fft: Some(MultiFft {
            hop_scaled: true,
            ..MultiFft::all()
        }),
        ..multi_raw(Normalization::CoherentGain)
    }
}

#[test]
fn hop_scaled_refresh_transforms_four_layers_an_analysis_and_never_two_long_ones() {
    let mut analyzer = SpectrumAnalyzer::new(hop_scaled_raw()).expect("plan");
    assert!(analyzer.info().hop_scaled);
    let plain = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    assert!(!plain.info().hop_scaled);
    let input = noise(32768, 11);
    let transformed: Vec<usize> = (0..16)
        .map(|_| {
            analyzer.analyze(&input);
            analyzer.layers_computed()
        })
        .collect();
    assert_eq!(
        transformed,
        [6, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 3, 4]
    );
}

#[test]
fn hop_scaled_refresh_changes_nothing_with_fewer_layers_than_its_first() {
    let with = |layers: usize, hop_scaled: bool| {
        let config = SpectrumConfig {
            multi_fft: Some(MultiFft { layers, hop_scaled }),
            ..multi_raw(Normalization::CoherentGain)
        };
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        let (mut output, mut transformed) = (Vec::new(), Vec::new());
        for analysis in 0..10 {
            analyzer.analyze(&noise(32768, 20 + analysis));
            output.extend(analyzer.output().iter().map(|value| value.to_bits()));
            transformed.push(analyzer.layers_computed());
        }
        (output, transformed, analyzer.info().hop_scaled)
    };
    for layers in 2..MultiFft::FIRST_HOP_SCALED_LAYER {
        let (off, on) = (with(layers, false), with(layers, true));
        assert!(off.0 == on.0, "{layers} layers");
        assert_eq!(on.1, [layers; 10], "{layers} layers");
        assert!(!on.2, "{layers} layers");
    }
    let first = MultiFft::FIRST_HOP_SCALED_LAYER;
    let (off, on) = (with(first, false), with(first, true));
    assert!(off.0 != on.0, "{first} layers");
    assert!(on.2 && !off.2, "{first} layers");
}

#[test]
fn on_a_steady_sound_hop_scaled_refresh_reads_what_every_layer_reads() {
    let input = noise(32768, 12);
    let mut every = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    let expected = every.analyze(&input).to_vec();
    let mut scaled = SpectrumAnalyzer::new(hop_scaled_raw()).expect("plan");
    for _ in 0..12 {
        assert_eq!(scaled.analyze(&input), expected.as_slice());
    }
}

#[test]
fn after_a_change_hop_scaled_refresh_reads_the_new_sound_by_layer_6s_next_turn() {
    let (old, new) = (noise(32768, 13), noise(32768, 14));
    let mut every = SpectrumAnalyzer::new(multi_raw(Normalization::CoherentGain)).expect("plan");
    let expected = every.analyze(&new).to_vec();
    let mut scaled = SpectrumAnalyzer::new(hop_scaled_raw()).expect("plan");
    for _ in 0..3 {
        scaled.analyze(&old);
    }
    for analysis in 3..=9 {
        assert_ne!(
            scaled.analyze(&new),
            expected.as_slice(),
            "analysis {analysis}"
        );
    }
    for analysis in 10..=11 {
        assert_eq!(
            scaled.analyze(&new),
            expected.as_slice(),
            "analysis {analysis}"
        );
    }
}

#[test]
fn a_long_layer_that_falls_silent_goes_quiet_at_its_turn() {
    let mut scaled = SpectrumAnalyzer::new(hop_scaled_raw()).expect("plan");
    let sound = noise(32768, 15);
    for _ in 0..8 {
        scaled.analyze(&sound);
    }
    let silence = vec![0.0_f32; 32768];
    let heard: Vec<bool> = (8..16)
        .map(|_| {
            scaled.analyze(&silence);
            assert_eq!(scaled.layers_computed(), 0);
            scaled.output().iter().any(|&v| v != 0.0)
        })
        .collect();
    assert_eq!(
        heard,
        [true, true, false, false, false, false, false, false]
    );
}

fn every_task_on_its_own_thread(task_count: usize, task: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|scope| {
        for index in (0..task_count).rev() {
            scope.spawn(move || task(index));
        }
    });
}

fn a_runner_that_errs(task_count: usize, task: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|scope| {
        for index in (1..=task_count).chain([1]) {
            scope.spawn(move || task(index));
        }
    });
}

fn analysis_bits(analyzer: &SpectrumAnalyzer) -> Vec<u32> {
    let mut bits: Vec<u32> = analyzer.output().iter().map(|v| v.to_bits()).collect();
    let peak = analyzer.peak();
    bits.extend([peak.bin as u32, peak.value.to_bits()]);
    bits.extend([
        analyzer.layers_computed() as u32,
        u32::from(analyzer.clocked()),
    ]);
    if let Some(f) = analyzer.features() {
        bits.extend(f.to_array().map(f32::to_bits));
    }
    bits
}

#[test]
fn parallel_layers_give_the_serial_output_bit_for_bit() {
    let hop = 700;
    let analyses = 16;
    let sound: Vec<f32> = noise(32768 + analyses * hop, 21)
        .iter()
        .zip(sine(48_000.0, 997.0, 0.5, 32768 + analyses * hop))
        .map(|(n, s)| 0.1 * n + s)
        .collect();
    let input_of = |analysis: usize| -> Vec<f32> {
        let mut samples = sound[analysis * hop..analysis * hop + 32768].to_vec();
        let newest = samples.len();
        match analysis {
            3 | 10 => samples[newest - 3000..].fill(0.0),
            11 | 12 => samples.fill(0.0),
            14 => samples.truncate(5000),
            _ => {}
        }
        samples
    };
    let full_chain = SpectrumConfig {
        level: Level::Db {
            reference: DbReference::FramePeak,
            range_db: 80.0,
        },
        weighting: Weighting::A,
        ballistics: Some(Ballistics {
            attack_milliseconds: 10.0,
            release_milliseconds: 200.0,
        }),
        features: true,
        ..SpectrumConfig::default()
    };
    let configs = [
        SpectrumConfig {
            multi_fft: Some(MultiFft::all()),
            features: true,
            ..SpectrumConfig::default()
        },
        SpectrumConfig {
            multi_fft: Some(MultiFft {
                layers: 6,
                hop_scaled: true,
            }),
            ..full_chain
        },
        SpectrumConfig {
            multi_fft: Some(MultiFft {
                layers: 4,
                hop_scaled: true,
            }),
            normalization: Normalization::FullScale,
            features: true,
            ..SpectrumConfig::default()
        }
        .with_preset(Preset::Visual120),
        SpectrumConfig {
            multi_fft: Some(MultiFft {
                layers: 3,
                hop_scaled: false,
            }),
            ..full_chain
        }
        .with_preset(Preset::Analysis),
    ];
    let in_reverse = |task_count: usize, task: &(dyn Fn(usize) + Sync)| {
        (0..task_count).rev().for_each(task);
    };
    let runners: [(&str, &dyn LayerRunner); 3] = [
        (
            "every task on its own thread",
            &every_task_on_its_own_thread,
        ),
        ("in reverse", &in_reverse),
        ("a runner that errs", &a_runner_that_errs),
    ];
    for config in configs {
        let mut serial = SpectrumAnalyzer::new(config).expect("plan");
        let mut parallel: Vec<SpectrumAnalyzer> = runners
            .iter()
            .map(|_| SpectrumAnalyzer::new(config).expect("plan"))
            .collect();
        for analysis in 0..analyses {
            let samples = input_of(analysis);
            serial.analyze_advanced(&samples, Some(hop));
            let expected = analysis_bits(&serial);
            for ((name, runner), analyzer) in runners.iter().zip(&mut parallel) {
                analyzer.analyze_advanced_with_layer_runner(&samples, Some(hop), *runner);
                assert!(
                    analysis_bits(analyzer) == expected,
                    "{name}, analysis {analysis}: {config:?}"
                );
            }
        }
    }
}

#[test]
fn the_runner_is_called_only_for_two_transforms_or_more() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = AtomicUsize::new(0);
    let tasks = AtomicUsize::new(0);
    let counting = |task_count: usize, task: &(dyn Fn(usize) + Sync)| {
        calls.fetch_add(1, Ordering::Relaxed);
        tasks.fetch_add(task_count, Ordering::Relaxed);
        (0..task_count).for_each(task);
    };
    let input = noise(32768, 22);
    let mut plain = SpectrumAnalyzer::new(SpectrumConfig::default()).expect("plan");
    for _ in 0..4 {
        plain.analyze_advanced_with_layer_runner(&input, None, &counting);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let mut scaled = SpectrumAnalyzer::new(hop_scaled_raw()).expect("plan");
    for _ in 0..8 {
        scaled.analyze_advanced_with_layer_runner(&input, None, &counting);
    }
    assert_eq!(
        (calls.load(Ordering::Relaxed), tasks.load(Ordering::Relaxed)),
        (8, 6 + 4 * 5 + 3 + 4)
    );
}

#[test]
fn db_levels_are_bounded_by_the_reference_and_the_floor() {
    let input: Vec<f32> = sine(48_000.0, 440.0, 0.25, 3175)
        .iter()
        .zip(noise(3175, 3))
        .map(|(s, n)| s + 0.001 * n)
        .collect();
    for normalized in [false, true] {
        let level = if normalized {
            Level::DbNormalized {
                reference: DbReference::FramePeak,
                range_db: 80.0,
            }
        } else {
            Level::Db {
                reference: DbReference::FramePeak,
                range_db: 80.0,
            }
        };
        let mut analyzer = SpectrumAnalyzer::new(SpectrumConfig {
            level,
            ..SpectrumConfig::default()
        })
        .expect("plan");
        let out = analyzer.analyze(&input).to_vec();
        let top = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let bottom = out.iter().copied().fold(f32::INFINITY, f32::min);
        let peak = analyzer.peak().bin;
        if normalized {
            assert!((out[peak] - 1.0).abs() < 1e-5 && top <= 1.0 && bottom >= 0.0);
        } else {
            assert!(out[peak].abs() < 1e-3 && top <= 1e-3 && bottom >= -80.0);
        }
    }
}

#[test]
fn silence_is_at_the_floor_whatever_the_reference() {
    let silence = vec![0.0_f32; 3175];
    for reference in [DbReference::FramePeak, DbReference::FullScale] {
        for (level, floor) in [
            (
                Level::Db {
                    reference,
                    range_db: 80.0,
                },
                -80.0,
            ),
            (
                Level::DbNormalized {
                    reference,
                    range_db: 80.0,
                },
                0.0,
            ),
        ] {
            let config = SpectrumConfig {
                level,
                ..SpectrumConfig::default()
            };
            for isa in [Isa::BASELINE, Isa::detect()] {
                let mut analyzer = SpectrumAnalyzer::with_isa(config, isa).expect("plan");
                let out = analyzer.analyze(&silence);
                assert!(out.iter().all(|&value| value == floor));
            }
        }
    }
}

#[test]
fn the_avx2_kernels_match_the_baseline() {
    let avx2 = Isa::detect();
    if !avx2.is_avx2_fma() {
        return;
    }
    let input = noise(3175, 11);
    for config in [
        SpectrumConfig::default(),
        SpectrumConfig::default().with_preset(Preset::Visual60),
        SpectrumConfig {
            level: Level::DbNormalized {
                reference: DbReference::FramePeak,
                range_db: 80.0,
            },
            ..SpectrumConfig::default()
        },
        SpectrumConfig {
            multi_fft: Some(MultiFft::all()),
            ..SpectrumConfig::default()
        },
    ] {
        let mut fast = SpectrumAnalyzer::with_isa(config, avx2).expect("plan");
        let mut base = SpectrumAnalyzer::with_isa(config, Isa::BASELINE).expect("plan");
        let (a, b) = (fast.analyze(&input).to_vec(), base.analyze(&input).to_vec());
        let scale = b.iter().copied().fold(0.0, |m: f32, v| m.max(v.abs()));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(worst <= 1e-5 * scale, "{config:?}: worst {worst}");
    }
}

#[test]
fn fewer_samples_than_the_window_are_padded_with_silence() {
    let mut analyzer = SpectrumAnalyzer::new(SpectrumConfig::default()).expect("plan");
    for len in [0, 1, 100, 3174, 3175, 10_000] {
        let out = analyzer.analyze(&sine(48_000.0, 440.0, 0.5, len));
        assert!(out.iter().all(|v| v.is_finite()), "{len} samples");
    }
}

#[test]
fn a_preset_never_changes_the_output_count() {
    for preset in [Preset::Visual60, Preset::Visual120, Preset::Analysis] {
        let config = SpectrumConfig {
            output_bins: OutputBins::Fixed(2048),
            ..SpectrumConfig::default()
        }
        .with_preset(preset);
        assert_eq!(
            SpectrumAnalyzer::new(config).expect("plan").info().bins,
            2048
        );
    }
}

#[test]
fn bad_configurations_are_refused_with_a_code() {
    let base = SpectrumConfig::default();
    for (config, code) in [
        (
            SpectrumConfig {
                multi_fft: Some(MultiFft {
                    layers: 1,
                    hop_scaled: false,
                }),
                ..base
            },
            "spectrum.multi_fft_layers",
        ),
        (
            SpectrumConfig {
                multi_fft: Some(MultiFft {
                    layers: 7,
                    hop_scaled: false,
                }),
                ..base
            },
            "spectrum.multi_fft_layers",
        ),
        (
            SpectrumConfig {
                sample_rate: 0.0,
                ..base
            },
            "spectrum.sample_rate",
        ),
        (
            SpectrumConfig {
                window_sample_count: 0,
                ..base
            },
            "spectrum.window_len",
        ),
        (
            SpectrumConfig {
                fft_size: 4097,
                ..base
            },
            "spectrum.fft_size",
        ),
        (
            SpectrumConfig {
                floor_hertz: 0.0,
                ..base
            },
            "spectrum.floor_hz",
        ),
        (
            SpectrumConfig {
                max_hertz: 10.0,
                ..base
            },
            "spectrum.max_hz",
        ),
        (
            SpectrumConfig {
                output_bins: OutputBins::Fixed(4),
                ..base
            },
            "spectrum.output_bins",
        ),
        (
            SpectrumConfig {
                level: Level::Db {
                    reference: DbReference::FullScale,
                    range_db: 0.0,
                },
                ..base
            },
            "spectrum.range_db",
        ),
    ] {
        assert_eq!(
            SpectrumAnalyzer::new(config).err().map(|e| e.code()),
            Some(code)
        );
    }
}

fn naive_peak(values: &[f32]) -> Peak {
    values
        .iter()
        .enumerate()
        .fold(None, |best: Option<Peak>, (bin, &value)| match best {
            Some(b) if b.value >= value => Some(b),
            _ => Some(Peak { bin, value }),
        })
        .unwrap_or_default()
}

#[test]
fn randomized_linear_warp_and_peak_invariants_hold() {
    let mut rng = TestRng(0x51a7_cafe_beef_1234);
    let scales = [
        Scale::Linear,
        Scale::Log,
        Scale::Mel,
        Scale::Erb,
        Scale::Bark,
    ];
    for case in 0..64 {
        let src: Vec<f32> = (0..1025).map(|_| rng.unit_f32() * 10.0).collect();
        let blend = rng.unit_f32();
        let bins = rng.range_usize(8, 3000);
        let scale = scales[case % scales.len()];
        let axis = Axis {
            scale,
            blend,
            floor_hertz: 20.0,
            max_hertz: 20_000.0,
            bins,
        };
        let warp = Warp::new(
            &axis,
            44_100.0,
            2048,
            Interpolation::Linear,
            Aggregation::Peak,
        );
        let mut dst = vec![0.0; bins];
        warp.apply(Isa::detect(), &src, &mut dst);
        let (lo, hi) = src
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        assert!(dst.iter().all(|&v| v >= lo - 1e-4 && v <= hi + 1e-4));
        assert!(warp.frequencies().windows(2).all(|w| w[1] >= w[0]));
    }

    for _ in 0..64 {
        let len = rng.range_usize(0, 3000);
        let values: Vec<f32> = (0..len)
            .map(|_| match rng.range_usize(0, 4) {
                0 => 0.5,
                1 => 1.0,
                2 => 2.0,
                _ => rng.unit_f32() * 2.0,
            })
            .collect();
        let expected = naive_peak(&values);
        for isa in [Isa::detect(), Isa::BASELINE] {
            assert_eq!(level::peak(isa, &values), expected);
        }
    }
}

#[test]
fn the_peak_is_found_wherever_it_lies() {
    let n = 16_384;
    for at in [
        0, 1, 7, 8, 255, 256, 257, 4095, 8191, 16_127, 16_128, 16_383,
    ] {
        let mut values: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.01).collect();
        values[at] = 5.0;
        if at + 300 < n {
            values[at + 300] = 5.0;
        }
        assert_eq!(
            level::peak(Isa::detect(), &values),
            Peak {
                bin: at,
                value: 5.0
            }
        );
    }
    let rising: Vec<f32> = (0..n).map(|i| i as f32).collect();
    assert_eq!(level::peak(Isa::detect(), &rising).bin, n - 1);
    let mut tie = vec![1.0_f32; 300];
    tie[10] = 3.0;
    tie[290] = 3.0;
    assert_eq!(level::peak(Isa::detect(), &tie).bin, 10);
}

#[test]
fn the_real_fft_matches_a_naive_dft() {
    for n in [4_usize, 6, 8, 16, 30, 64, 1000] {
        let input = noise(n, n as u32);
        let mut fft = RealFft::new(n);
        fft.input_mut().copy_from_slice(&input);
        fft.run();
        for (k, x) in fft.output().iter().enumerate() {
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (j, &v) in input.iter().enumerate() {
                let angle = -std::f64::consts::TAU * (k * j) as f64 / n as f64;
                re += f64::from(v) * angle.cos();
                im += f64::from(v) * angle.sin();
            }
            let error = ((f64::from(x.re) - re).powi(2) + (f64::from(x.im) - im).powi(2)).sqrt();
            assert!(error < 1e-4 * n as f64);
        }
    }
}

#[test]
fn the_fused_magnitudes_match_the_complex_output() {
    let detected = Isa::detect();
    let isas = if detected.is_avx2_fma() {
        vec![Isa::BASELINE, detected]
    } else {
        vec![Isa::BASELINE]
    };
    for n in [4_usize, 8, 16, 30, 32, 34, 64, 128, 1000, 4096, 16384] {
        let input = noise(n, 7 + n as u32);
        let mut fft = RealFft::new(n);
        fft.input_mut().copy_from_slice(&input);
        fft.run();
        let expected: Vec<f32> = fft.output().iter().map(|c| c.norm()).collect();
        let scale = expected.iter().copied().fold(0.0, f32::max);
        for &isa in &isas {
            let mut mags = vec![0.0; n / 2 + 1];
            fft.input_mut().copy_from_slice(&input);
            fft.magnitudes(isa, &mut mags);
            let worst = mags
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst <= 1e-5 * scale);
        }
    }
}

fn full_chain() -> SpectrumConfig {
    SpectrumConfig {
        normalization: Normalization::FullScale,
        weighting: Weighting::A,
        level: Level::Db {
            reference: DbReference::FullScale,
            range_db: 90.0,
        },
        ballistics: Some(Ballistics {
            attack_milliseconds: 10.0,
            release_milliseconds: 200.0,
        }),
        features: true,
        ..SpectrumConfig::default()
    }
}

#[test]
fn a_setting_changed_on_a_planned_analyzer_gives_what_a_plan_made_with_it_gives() {
    let input = sine(48_000.0, 440.0, 0.25, 3175);
    let target = SpectrumConfig {
        feature_band_edges_hertz: [300.0, 5000.0],
        ..full_chain()
    };
    let mut planned = SpectrumAnalyzer::new(target).expect("plan");
    planned.analyze_advanced(&input, None);
    let mut set = SpectrumAnalyzer::new(SpectrumConfig {
        normalization: Normalization::FullScale,
        features: true,
        ..SpectrumConfig::default()
    })
    .expect("plan");
    set.set_weighting(target.weighting);
    assert_eq!(set.set_level(target.level), Ok(true));
    set.set_ballistics(target.ballistics);
    set.set_feature_band_edges_hertz(target.feature_band_edges_hertz);
    assert_eq!(set.config(), &target);
    set.analyze_advanced(&input, None);
    assert_eq!(analysis_bits(&set), analysis_bits(&planned));
    let mut plain = SpectrumAnalyzer::new(SpectrumConfig {
        weighting: Weighting::Off,
        ..target
    })
    .expect("plan");
    set.set_weighting(Weighting::Off);
    for analyzer in [&mut set, &mut plain] {
        analyzer.reset();
        analyzer.analyze_advanced(&input, None);
    }
    assert_eq!(analysis_bits(&set), analysis_bits(&plain));
}

#[test]
fn a_change_of_the_times_keeps_the_smoothed_values_and_a_change_of_unit_restarts_them() {
    let (quiet, loud) = (
        sine(48_000.0, 1000.0, 0.1, 3175),
        sine(48_000.0, 1000.0, 0.8, 3175),
    );
    let config = SpectrumConfig {
        normalization: Normalization::FullScale,
        ballistics: Some(Ballistics {
            attack_milliseconds: 5.0,
            release_milliseconds: 50.0,
        }),
        ..SpectrumConfig::default()
    };
    let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
    analyzer.analyze_advanced(&quiet, Some(480));
    let peak = analyzer.peak().bin;
    analyzer.set_ballistics(Some(Ballistics {
        attack_milliseconds: 20.0,
        release_milliseconds: 50.0,
    }));
    let stepped = analyzer.analyze_advanced(&loud, Some(480))[peak];
    assert!(analyzer.clocked());
    let expected = 0.1 + 0.7 * (1.0 - (-0.5_f32).exp());
    assert!((stepped - expected).abs() < 0.01);
    let db = |range_db| Level::Db {
        reference: DbReference::FullScale,
        range_db,
    };
    assert_eq!(analyzer.set_level(db(90.0)), Ok(true));
    let shown = analyzer.analyze_advanced(&loud, Some(480))[peak];
    assert!(!analyzer.clocked());
    assert!((shown - 20.0 * 0.8_f32.log10()).abs() < 0.2);
    assert_eq!(analyzer.set_level(db(60.0)), Ok(false));
    let falling = analyzer.analyze_advanced(&quiet, Some(480))[peak];
    assert!(analyzer.clocked());
    assert!(falling > 20.0 * 0.1_f32.log10() + 1.0);
    assert_eq!(
        analyzer.set_level(db(0.0)).map_err(|e| e.code()),
        Err("spectrum.range_db")
    );
    assert_eq!(analyzer.config().level, db(60.0));
    analyzer.set_ballistics(None);
    analyzer.analyze_advanced(&loud, Some(480));
    analyzer.set_ballistics(config.ballistics);
    analyzer.analyze_advanced(&quiet, Some(480));
    assert!(!analyzer.clocked());
}

#[test]
fn a_reset_analyzer_gives_what_a_plan_just_made_gives() {
    let config = SpectrumConfig {
        multi_fft: Some(MultiFft {
            hop_scaled: true,
            ..MultiFft::all()
        }),
        ..full_chain()
    };
    let sounds: Vec<Vec<f32>> = (0..12).map(|seed| noise(32768, 40 + seed)).collect();
    let mut used = SpectrumAnalyzer::new(config).expect("plan");
    for sound in &sounds[..5] {
        used.analyze_advanced(sound, Some(800));
    }
    used.reset();
    assert!(used.features().is_none());
    let mut fresh = SpectrumAnalyzer::new(config).expect("plan");
    for sound in &sounds[5..] {
        used.analyze_advanced(sound, Some(800));
        fresh.analyze_advanced(sound, Some(800));
        assert_eq!(analysis_bits(&used), analysis_bits(&fresh));
    }
}

#[test]
fn an_axis_gives_the_frequencies_a_plan_on_it_gives() {
    let base = SpectrumConfig::default();
    for config in [
        base,
        SpectrumConfig {
            sample_rate: 44_100.0,
            ..base
        },
        SpectrumConfig {
            scale: Scale::Mel,
            blend: 1.0,
            floor_hertz: 55.0,
            max_hertz: 8000.0,
            output_bins: OutputBins::Fixed(64),
            ..base
        },
        raw(48_000.0, 1024, 4096),
    ] {
        let analyzer = SpectrumAnalyzer::new(config).expect("plan");
        let info = analyzer.info();
        let axis = Axis {
            scale: config.scale,
            blend: config.blend,
            floor_hertz: config.floor_hertz,
            max_hertz: config.max_hertz,
            bins: info.bins,
        };
        let bits = |hz: &[f32]| hz.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
        let nyquist = f64::from(config.sample_rate) / 2.0;
        assert_eq!(
            bits(&axis.frequencies_as_planned(nyquist)),
            bits(analyzer.frequencies())
        );
        let from_the_top_said = Axis {
            max_hertz: info.axis_top_hertz,
            ..axis
        };
        assert_eq!(
            bits(&from_the_top_said.frequencies_as_planned(f64::INFINITY)),
            bits(analyzer.frequencies())
        );
    }
}
