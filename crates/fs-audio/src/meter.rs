//! Lock-free level and voice-activity meter: the capture consumer writes it on every 16 kHz frame,
//! the UI reads it whenever it repaints. Neither side locks or allocates.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::WHISPER_SAMPLE_RATE;

/// One reading of [`LiveMeterAtomics`]. The fields are read one by one, so two of them may belong
/// to neighbouring frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveMeterSnapshot {
    /// Root-mean-square level of the last frame, `0.0..=1.0`.
    pub rms: f32,
    /// Largest absolute sample of the last frame, `0.0..=1.0`.
    pub peak: f32,
    /// The detector's speech probability for the last frame; 0 when no detector ran.
    pub vad_probability: f32,
    pub is_speaking: bool,
    /// Audio of this recording passed on to transcription.
    pub kept_ms: u64,
    /// Audio of this recording the gate left out.
    pub dropped_ms: u64,
}

/// The live meter's storage. One thread writes; any number read.
#[derive(Debug, Default)]
pub struct LiveMeterAtomics {
    rms_bits: AtomicU32,
    peak_bits: AtomicU32,
    probability_bits: AtomicU32,
    speaking: AtomicBool,
    kept_samples: AtomicU64,
    dropped_samples: AtomicU64,
}

fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

impl LiveMeterAtomics {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one 16 kHz input frame and how many samples the gate released for it: none, the
    /// frame, or the frame with the pre-roll before it. Writer thread only.
    pub fn record_frame(
        &self,
        frame: &[f32],
        kept_samples: usize,
        vad_probability: f32,
        is_speaking: bool,
    ) {
        let mut sum = 0.0_f32;
        let mut peak = 0.0_f32;
        for &sample in frame {
            if sample.is_finite() {
                sum += sample * sample;
                peak = peak.max(sample.abs());
            }
        }
        let rms = (sum / frame.len().max(1) as f32).sqrt();
        self.rms_bits.store(unit(rms).to_bits(), Ordering::Relaxed);
        self.peak_bits
            .store(unit(peak).to_bits(), Ordering::Relaxed);
        self.probability_bits
            .store(unit(vad_probability).to_bits(), Ordering::Relaxed);
        self.speaking.store(is_speaking, Ordering::Relaxed);

        let input = frame.len() as u64;
        let kept = kept_samples as u64;
        if kept == 0 {
            self.dropped_samples.fetch_add(input, Ordering::Relaxed);
            return;
        }
        self.kept_samples.fetch_add(kept, Ordering::Relaxed);
        // Pre-roll released on speech onset was counted as dropped when it arrived.
        let replayed = kept.saturating_sub(input);
        if replayed > 0 {
            let dropped = self.dropped_samples.load(Ordering::Relaxed);
            self.dropped_samples
                .store(dropped.saturating_sub(replayed), Ordering::Relaxed);
        }
    }

    /// Zeroes the levels and the speaking flag, keeping the recording's totals.
    pub fn clear_levels(&self) {
        self.rms_bits.store(0, Ordering::Relaxed);
        self.peak_bits.store(0, Ordering::Relaxed);
        self.probability_bits.store(0, Ordering::Relaxed);
        self.speaking.store(false, Ordering::Relaxed);
    }

    /// Zeroes everything, for a new recording.
    pub fn reset(&self) {
        self.clear_levels();
        self.kept_samples.store(0, Ordering::Relaxed);
        self.dropped_samples.store(0, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> LiveMeterSnapshot {
        let level = |bits: &AtomicU32| f32::from_bits(bits.load(Ordering::Relaxed));
        let ms = |samples: &AtomicU64| {
            samples.load(Ordering::Relaxed) * 1000 / u64::from(WHISPER_SAMPLE_RATE)
        };
        LiveMeterSnapshot {
            rms: level(&self.rms_bits),
            peak: level(&self.peak_bits),
            vad_probability: level(&self.probability_bits),
            is_speaking: self.speaking.load(Ordering::Relaxed),
            kept_ms: ms(&self.kept_samples),
            dropped_ms: ms(&self.dropped_samples),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_totals_follow_the_frames() {
        let meter = LiveMeterAtomics::new();
        meter.record_frame(&[0.5, -0.5, 0.5, -0.5], 0, 0.1, false);
        let quiet = meter.snapshot();
        assert_eq!((quiet.rms, quiet.peak), (0.5, 0.5));
        assert_eq!(quiet.vad_probability, 0.1);
        assert!(!quiet.is_speaking);

        for _ in 0..3 {
            meter.record_frame(&[0.0; 256], 0, 0.0, false);
        }
        // Speech onset releases this frame and two of the earlier ones.
        meter.record_frame(&[0.25; 256], 768, 0.9, true);
        let onset = meter.snapshot();
        assert!(onset.is_speaking);
        assert_eq!(onset.kept_ms, 48);
        assert_eq!(onset.dropped_ms, 16);

        meter.clear_levels();
        let stopped = meter.snapshot();
        assert_eq!((stopped.rms, stopped.peak, stopped.kept_ms), (0.0, 0.0, 48));
        meter.reset();
        assert_eq!(meter.snapshot(), LiveMeterSnapshot::default());
    }

    #[test]
    fn non_finite_input_does_not_poison_the_meter() {
        let meter = LiveMeterAtomics::new();
        meter.record_frame(&[f32::NAN, f32::INFINITY, 2.0, 0.0], 4, f32::NAN, true);
        let snapshot = meter.snapshot();
        assert_eq!((snapshot.rms, snapshot.peak), (1.0, 1.0));
        assert_eq!(snapshot.vad_probability, 0.0);
    }
}
