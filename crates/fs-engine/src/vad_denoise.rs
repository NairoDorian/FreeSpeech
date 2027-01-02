//! Engine-backed Earshot VAD gate and RNNoise denoiser implementing the
//! dependency-inversion traits from `fs-core` so `fs-audio` stays 100% pure Rust.
//!
//! Ownership contract (see `docs/TRANSCRIBE_CPP_INTEGRATION.md`):
//! - Capture owns VAD (`EarshotVadGate`) and noise suppression (`RnnoiseDenoiser`)
//!   once per microphone source.
//! - Native ASR streams run with `StreamOptions { enable_vad: false, .. }` so
//!   audio is never double-gated.
//! - `EarshotVadGate` leaves `exit_threshold` as `None` so `transcribe-cpp`
//!   re-derives `max(threshold - 0.15, 0.01)` on every live slider update.

use std::sync::atomic::{AtomicU32, Ordering};

use fs_core::{FrameDenoiser, FrameVad, FsError, Result, VadDecision};
use transcribe_cpp::{
    DENOISE_FRAME_SAMPLES, DENOISE_MAX_GRACE_MS, DENOISE_SAMPLE_RATE, Denoiser,
    EARSHOT_FRAME_SAMPLES, VadGate, VadGateParams,
};

pub use transcribe_cpp::DenoiseParams;

/// Expected sample rate for Earshot VAD frames (16 kHz mono).
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Samples per Earshot VAD frame (16 ms at 16 kHz).
pub const VAD_FRAME_SAMPLES: usize = EARSHOT_FRAME_SAMPLES;
/// Default onset debounce before releasing pre-roll (ms).
pub const VAD_ONSET_MS: u32 = 60;
/// Default pre-roll retained before speech onset (ms).
pub const VAD_PREROLL_MS: u32 = 450;
/// Default offline hangover tail after speech ends (ms).
pub const VAD_OFFLINE_HANGOVER_MS: u32 = 450;
/// Default streaming hangover tail after speech ends (ms).
pub const VAD_STREAMING_HANGOVER_MS: u32 = 1_650;

/// Expected sample rate for RNNoise frames (48 kHz mono).
pub const RNNOISE_SAMPLE_RATE: u32 = DENOISE_SAMPLE_RATE;
/// Samples per RNNoise frame (10 ms at 48 kHz).
pub const RNNOISE_FRAME_SAMPLES: usize = DENOISE_FRAME_SAMPLES;
/// Maximum RNNoise VAD grace period accepted by the engine (ms).
pub const MAX_DENOISE_VAD_GRACE_MS: u32 = DENOISE_MAX_GRACE_MS;

/// End-of-recording diagnostic report of frames withheld by [`EarshotVadGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VadTailReport {
    pub withheld_frames: usize,
    pub withheld_voiced_frames: usize,
    pub in_speech: bool,
    pub onset_counter: usize,
    pub hangover_counter: usize,
}

/// Output of one [`EarshotVadGate::feed_audio`] call, pairing the frame verdict
/// with any retained audio (pre-roll, active speech, or hangover) released by
/// the gate.
#[derive(Clone, Copy, Debug)]
pub struct VadGateOutput<'a> {
    pub decision: VadDecision,
    pub in_speech: bool,
    pub speech_started: bool,
    pub speech_ended: bool,
    pub level_dbfs: f32,
    pub audio: &'a [f32],
}

/// Engine-backed Earshot speech gate implementing [`FrameVad`].
///
/// One gate per capture source. Expects 16 kHz mono 256-sample (`16 ms`) frames.
#[derive(Debug)]
pub struct EarshotVadGate {
    gate: VadGate,
    last_voiced: bool,
    last_score: Option<f32>,
}

impl EarshotVadGate {
    /// Creates a new Earshot gate with `threshold` in `0.05..=0.95` and the
    /// given `hangover_ms` tail.
    ///
    /// Leaves `exit_threshold` as `None` so the engine derives
    /// `max(threshold - 0.15, 0.01)` at construction and on every
    /// [`Self::set_threshold`] call.
    pub fn new(threshold: f32, hangover_ms: u32) -> Result<Self> {
        let params = VadGateParams {
            threshold,
            exit_threshold: None,
            onset_ms: VAD_ONSET_MS,
            preroll_ms: VAD_PREROLL_MS,
            hangover_ms,
            ..VadGateParams::default()
        };
        Self::with_params(&params)
    }

    /// Creates a gate from explicit [`VadGateParams`].
    pub fn with_params(params: &VadGateParams) -> Result<Self> {
        let gate = VadGate::new(params).map_err(|err| {
            FsError::new(
                "engine.vad_init",
                format!(
                    "failed to initialize Earshot VAD gate (threshold={}): {err}",
                    params.threshold
                ),
            )
            .with_remedy("Use a VAD threshold within 0.05..=0.95")
        })?;
        Ok(Self {
            gate,
            last_voiced: false,
            last_score: None,
        })
    }

    /// Feeds one 256-sample frame and returns both the frame-level decision and
    /// any retained audio slice released by the gate (pre-roll, speech, or
    /// hangover).
    pub fn feed_audio(&mut self, frame: &[f32]) -> Result<VadGateOutput<'_>> {
        if frame.len() != EARSHOT_FRAME_SAMPLES {
            return Err(FsError::new(
                "engine.vad_frame_len",
                format!(
                    "Earshot VAD expected {EARSHOT_FRAME_SAMPLES} samples, got {}",
                    frame.len()
                ),
            ));
        }
        let update = self.gate.feed(frame).map_err(|err| {
            FsError::new(
                "engine.vad_feed",
                format!("Earshot VAD rejected frame: {err}"),
            )
        })?;
        self.last_voiced = update.voiced;
        self.last_score = Some(update.last_score);
        Ok(VadGateOutput {
            decision: VadDecision {
                is_speech: update.voiced,
                probability: update.last_score,
            },
            in_speech: update.speech,
            speech_started: update.speech_started,
            speech_ended: update.speech_ended,
            level_dbfs: update.level_dbfs,
            audio: update.audio,
        })
    }

    /// Updates the entry threshold in place (the engine re-derives the exit
    /// edge automatically). Out-of-range values are rejected with a warning and
    /// leave the previous threshold active.
    pub fn set_threshold(&mut self, threshold: f32) {
        if let Err(err) = self.gate.set_threshold(threshold) {
            log::warn!("Earshot VAD threshold {threshold} refused: {err}");
        }
    }

    /// Updates the hangover tail duration in place.
    pub fn set_hangover_ms(&mut self, hangover_ms: u32) {
        if let Err(err) = self.gate.set_hangover_ms(hangover_ms) {
            log::warn!("Earshot VAD hangover {hangover_ms} ms refused: {err}");
        }
    }

    /// Raw two-threshold voiced verdict of the most recent frame.
    #[must_use]
    pub fn last_frame_voiced(&self) -> bool {
        self.last_voiced
    }

    /// Raw Earshot probability of the most recent frame, if any frame has run.
    #[must_use]
    pub fn last_frame_score(&self) -> Option<f32> {
        self.last_score
    }

    /// End-of-recording tail diagnostics for buffered frames not yet released.
    #[must_use]
    pub fn tail_report(&self) -> Option<VadTailReport> {
        let tail = self.gate.tail().ok()?;
        let count = |n: i32| usize::try_from(n).unwrap_or(0);
        Some(VadTailReport {
            withheld_frames: count(tail.withheld_frames),
            withheld_voiced_frames: count(tail.withheld_voiced_frames),
            in_speech: tail.speech,
            onset_counter: count(tail.onset_counter),
            hangover_counter: count(tail.hangover_counter),
        })
    }
}

impl FrameVad for EarshotVadGate {
    fn sample_rate(&self) -> u32 {
        VAD_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        EARSHOT_FRAME_SAMPLES
    }

    fn process_frame(&mut self, frame: &[f32]) -> Result<VadDecision> {
        let output = self.feed_audio(frame)?;
        Ok(output.decision)
    }

    fn reset(&mut self) {
        self.gate.reset();
        self.last_voiced = false;
        self.last_score = None;
    }
}

/// Computes batch Earshot speech probabilities for every complete 256-sample
/// frame of a 16 kHz mono buffer (for history re-analysis and diagnostics).
pub fn score_frames(pcm_16khz: &[f32], threads: usize) -> Result<Vec<f32>> {
    let clamped_threads = i32::try_from(threads.clamp(1, 512)).unwrap_or(1);
    transcribe_cpp::score_frames(pcm_16khz, clamped_threads).map_err(|err| {
        FsError::new(
            "engine.vad_score_frames",
            format!("Earshot batch scoring failed: {err}"),
        )
    })
}

/// Lock-free atomic container for live RNNoise slider updates across threads.
#[derive(Debug)]
pub struct DenoiseControls {
    strength: AtomicU32,
    vad_threshold: AtomicU32,
    vad_grace_ms: AtomicU32,
}

impl DenoiseControls {
    /// Creates normalized atomic controls from `params`.
    #[must_use]
    pub fn new(params: DenoiseParams) -> Self {
        let p = params.normalized();
        Self {
            strength: AtomicU32::new(p.strength.to_bits()),
            vad_threshold: AtomicU32::new(p.vad_threshold.to_bits()),
            vad_grace_ms: AtomicU32::new(p.vad_grace_ms),
        }
    }

    /// Updates the stored parameters atomically (relaxed ordering is sufficient
    /// because each field is read independently on the next frame).
    pub fn set(&self, params: DenoiseParams) {
        let p = params.normalized();
        self.strength.store(p.strength.to_bits(), Ordering::Relaxed);
        self.vad_threshold
            .store(p.vad_threshold.to_bits(), Ordering::Relaxed);
        self.vad_grace_ms.store(p.vad_grace_ms, Ordering::Relaxed);
    }

    /// Loads the latest normalized parameters.
    #[must_use]
    pub fn get(&self) -> DenoiseParams {
        DenoiseParams {
            strength: f32::from_bits(self.strength.load(Ordering::Relaxed)),
            vad_threshold: f32::from_bits(self.vad_threshold.load(Ordering::Relaxed)),
            vad_grace_ms: self.vad_grace_ms.load(Ordering::Relaxed),
        }
    }
}

/// Engine-backed 48 kHz RNNoise denoiser implementing [`FrameDenoiser`].
///
/// Expects 480-sample (`10 ms` at 48 kHz) mono frames. Overlap-add introduces a
/// one-frame lag; call [`Self::flush`] at the end of a recording to emit the
/// final frame.
#[derive(Debug)]
pub struct RnnoiseDenoiser {
    denoiser: Denoiser,
    applied: DenoiseParams,
    last_speech_prob: f32,
}

impl RnnoiseDenoiser {
    /// Creates a new RNNoise denoiser with normalized `params`.
    pub fn new(params: DenoiseParams) -> Result<Self> {
        let normalized = params.normalized();
        let denoiser = Denoiser::new(&normalized).map_err(|err| {
            FsError::new(
                "engine.denoise_init",
                format!("failed to initialize RNNoise denoiser: {err}"),
            )
        })?;
        Ok(Self {
            denoiser,
            applied: normalized,
            last_speech_prob: 0.0,
        })
    }

    /// Applies updated parameters across FFI only when they changed.
    pub fn set_params(&mut self, params: DenoiseParams) -> Result<()> {
        let normalized = params.normalized();
        if normalized == self.applied {
            return Ok(());
        }
        self.denoiser.set_params(&normalized).map_err(|err| {
            FsError::new(
                "engine.denoise_params",
                format!("RNNoise rejected parameters: {err}"),
            )
        })?;
        self.applied = normalized;
        Ok(())
    }

    /// Speech probability `[0.0, 1.0]` reported by RNNoise on the most recent
    /// frame.
    #[must_use]
    pub fn last_speech_probability(&self) -> f32 {
        self.last_speech_prob
    }

    /// Flushes the one-frame overlap-add delay line into `output` (`480`
    /// samples) and returns its speech probability.
    pub fn flush(&mut self, output: &mut [f32]) -> Result<f32> {
        let got = output.len();
        let out_arr: &mut [f32; DENOISE_FRAME_SAMPLES] = output.try_into().map_err(|_| {
            FsError::new(
                "engine.denoise_frame_len",
                format!("RNNoise flush expected {DENOISE_FRAME_SAMPLES} output samples, got {got}"),
            )
        })?;
        let prob = self.denoiser.flush(out_arr).map_err(|err| {
            FsError::new(
                "engine.denoise_flush",
                format!("RNNoise flush failed: {err}"),
            )
        })?;
        self.last_speech_prob = prob;
        Ok(prob)
    }
}

impl FrameDenoiser for RnnoiseDenoiser {
    fn sample_rate(&self) -> u32 {
        DENOISE_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        DENOISE_FRAME_SAMPLES
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        let got_in = input.len();
        let in_arr: &[f32; DENOISE_FRAME_SAMPLES] = input.try_into().map_err(|_| {
            FsError::new(
                "engine.denoise_frame_len",
                format!("RNNoise expected {DENOISE_FRAME_SAMPLES} input samples, got {got_in}"),
            )
        })?;
        let got_out = output.len();
        let out_arr: &mut [f32; DENOISE_FRAME_SAMPLES] = output.try_into().map_err(|_| {
            FsError::new(
                "engine.denoise_frame_len",
                format!("RNNoise expected {DENOISE_FRAME_SAMPLES} output samples, got {got_out}"),
            )
        })?;
        let prob = self
            .denoiser
            .process_frame(in_arr, out_arr)
            .map_err(|err| {
                FsError::new(
                    "engine.denoise_frame",
                    format!("RNNoise rejected frame: {err}"),
                )
            })?;
        self.last_speech_prob = prob;
        Ok(())
    }

    fn reset(&mut self) {
        self.denoiser.reset();
        self.last_speech_prob = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_controls_normalize_and_round_trip() {
        let controls = DenoiseControls::new(DenoiseParams {
            strength: 5.0,
            vad_threshold: f32::NAN,
            vad_grace_ms: 999_999,
        });
        let p = controls.get();
        assert_eq!(p.strength, 1.0);
        assert_eq!(p.vad_threshold, 0.0);
        assert_eq!(p.vad_grace_ms, MAX_DENOISE_VAD_GRACE_MS);

        controls.set(DenoiseParams {
            strength: 0.4,
            vad_threshold: 0.65,
            vad_grace_ms: 250,
        });
        assert_eq!(
            controls.get(),
            DenoiseParams {
                strength: 0.4,
                vad_threshold: 0.65,
                vad_grace_ms: 250,
            }
        );
    }
}
