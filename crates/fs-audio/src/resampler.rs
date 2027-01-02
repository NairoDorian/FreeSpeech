//! Zero-allocation rate-and-frame converter built on `rubato`'s synchronous FFT resampler.
//!
//! Arbitrary-rate mono `f32` in, whole output frames of `out_hz * frame_dur` out.
//! Unlike allocating `Resampler::process`, every chunk is processed through
//! `Resampler::process_into_buffer` into a persistent `out_scratch` buffer allocated once at
//! construction (zero heap allocations in steady state).

use std::time::Duration;

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};

const RESAMPLER_CHUNK_SIZE: usize = 1024;

/// Rate-and-frame converter: arbitrary-rate mono `f32` in, whole output frames of
/// `out_hz * frame_dur` out.
pub struct FrameResampler {
    resampler: Option<Fft<f32>>,
    chunk_in: usize,
    in_buf: Vec<f32>,
    out_scratch: Vec<f32>,
    frame_samples: usize,
    pending: Vec<f32>,
    in_hz: usize,
    out_hz: usize,
    in_count: usize,
    out_count: usize,
}

impl FrameResampler {
    /// Creates a mono resampler converting `in_hz` samples into fixed `frame_dur` frames at
    /// `out_hz`.
    ///
    /// # Panics
    /// Panics if `frame_dur` rounds to 0 samples at `out_hz`, or if `rubato` rejects the sample
    /// rates.
    #[must_use]
    pub fn new(in_hz: usize, out_hz: usize, frame_dur: Duration) -> Self {
        let frame_samples = ((out_hz as f64 * frame_dur.as_secs_f64()).round()) as usize;
        assert!(frame_samples > 0, "frame duration too short");

        let resampler = (in_hz != out_hz).then(|| {
            Fft::<f32>::new(in_hz, out_hz, RESAMPLER_CHUNK_SIZE, 1, FixedSync::Input)
                .expect("Failed to create resampler")
        });

        let chunk_in = resampler
            .as_ref()
            .map_or(RESAMPLER_CHUNK_SIZE, Resampler::input_frames_next);
        let max_out = resampler.as_ref().map_or(0, Resampler::output_frames_max);

        Self {
            resampler,
            chunk_in,
            in_buf: Vec::with_capacity(chunk_in),
            out_scratch: vec![0.0_f32; max_out],
            frame_samples,
            pending: Vec::with_capacity(frame_samples),
            in_hz,
            out_hz,
            in_count: 0,
            out_count: 0,
        }
    }

    /// Output frame length in samples.
    #[must_use]
    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Feeds mono input samples and invokes `emit` for every complete output frame.
    /// Performs zero heap allocations in steady state.
    pub fn push(&mut self, mut src: &[f32], mut emit: impl FnMut(&[f32])) {
        if self.resampler.is_none() {
            emit_frames_into(&mut self.pending, self.frame_samples, src, &mut emit);
            return;
        }
        self.in_count += src.len();

        while !src.is_empty() {
            let space = self.chunk_in - self.in_buf.len();
            let take = space.min(src.len());
            self.in_buf.extend_from_slice(&src[..take]);
            src = &src[take..];

            if self.in_buf.len() == self.chunk_in {
                if let Some(produced) = self.process_chunk_into_scratch() {
                    self.out_count += produced;
                    emit_frames_into(
                        &mut self.pending,
                        self.frame_samples,
                        &self.out_scratch[..produced],
                        &mut emit,
                    );
                }
                self.in_buf.clear();
            }
        }
    }

    /// Flushes remaining buffered input and the inner FFT resampler's delay line, zero-padding the
    /// final partial output frame if needed.
    pub fn finish(&mut self, mut emit: impl FnMut(&[f32])) {
        if self.resampler.is_some() {
            if !self.in_buf.is_empty() {
                self.in_buf.resize(self.chunk_in, 0.0);
                if let Some(produced) = self.process_chunk_into_scratch() {
                    self.out_count += produced;
                    emit_frames_into(
                        &mut self.pending,
                        self.frame_samples,
                        &self.out_scratch[..produced],
                        &mut emit,
                    );
                }
                self.in_buf.clear();
            }

            if self.in_count > 0 {
                let delay = self.resampler.as_ref().map_or(0, Resampler::output_delay);
                let expected = self.in_count * self.out_hz / self.in_hz + delay;
                let mut rounds = 0;
                while self.out_count < expected && rounds < 8 {
                    rounds += 1;
                    self.in_buf.resize(self.chunk_in, 0.0);
                    if let Some(produced) = self.process_chunk_into_scratch() {
                        self.in_buf.clear();
                        let take = (expected - self.out_count).min(produced);
                        self.out_count += take;
                        emit_frames_into(
                            &mut self.pending,
                            self.frame_samples,
                            &self.out_scratch[..take],
                            &mut emit,
                        );
                    } else {
                        self.in_buf.clear();
                        break;
                    }
                }
            }
        }

        if !self.pending.is_empty() {
            self.pending.resize(self.frame_samples, 0.0);
            emit(&self.pending);
            self.pending.clear();
        }
    }

    /// Resets the resampler delay line, buffered partial input, and counters without freeing
    /// scratch allocations.
    pub fn reset(&mut self) {
        self.in_buf.clear();
        self.pending.clear();
        self.in_count = 0;
        self.out_count = 0;
        if let Some(ref mut resampler) = self.resampler {
            resampler.reset();
        }
    }

    /// Processes `self.in_buf` into `self.out_scratch` using `process_into_buffer`, returning the
    /// number of output frames written. Zero heap allocations.
    fn process_chunk_into_scratch(&mut self) -> Option<usize> {
        let Self {
            resampler,
            in_buf,
            out_scratch,
            ..
        } = self;
        let resampler = resampler.as_mut()?;
        let out_needed = resampler.output_frames_next();
        if out_scratch.len() < out_needed {
            out_scratch.resize(out_needed, 0.0);
        }
        let input = InterleavedSlice::new(in_buf.as_slice(), 1, in_buf.len()).ok()?;
        let mut output =
            InterleavedSlice::new_mut(&mut out_scratch[..out_needed], 1, out_needed).ok()?;
        match resampler.process_into_buffer(&input, &mut output, None) {
            Ok((_consumed, produced)) => Some(produced),
            Err(e) => {
                log::warn!("[Resampler] process_into_buffer failed: {e}");
                None
            }
        }
    }
}

fn emit_frames_into(
    pending: &mut Vec<f32>,
    frame_samples: usize,
    mut data: &[f32],
    emit: &mut impl FnMut(&[f32]),
) {
    while !data.is_empty() {
        let space = frame_samples - pending.len();
        let take = space.min(data.len());
        pending.extend_from_slice(&data[..take]);
        data = &data[take..];

        if pending.len() == frame_samples {
            emit(pending);
            pending.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(sample_rate: usize, freq: f64, duration_secs: f64) -> Vec<f32> {
        let n = (sample_rate as f64 * duration_secs) as usize;
        (0..n)
            .map(|i| {
                (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin() as f32
            })
            .collect()
    }

    fn collect_output(resampler: &mut FrameResampler, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        resampler.push(input, |frame| out.extend_from_slice(frame));
        out
    }

    #[test]
    fn reset_clears_in_buf_and_pending() {
        let mut r = FrameResampler::new(48000, 16000, Duration::from_millis(30));
        let partial = vec![0.5f32; 500];
        let _ = collect_output(&mut r, &partial);
        r.reset();
        let silence = vec![0.0f32; 4096];
        let out = collect_output(&mut r, &silence);
        let max_abs = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs < 0.01, "got max_abs={max_abs}");
    }

    #[test]
    fn reset_clears_fft_overlap_buffers() {
        let mut r = FrameResampler::new(48000, 16000, Duration::from_millis(30));
        let sine = sine_wave(48000, 1000.0, 0.5);
        let _ = collect_output(&mut r, &sine);
        r.finish(|_| {});
        r.reset();
        let silence = vec![0.0f32; 4096];
        let out = collect_output(&mut r, &silence);
        let max_abs = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs < 0.01, "got max_abs={max_abs}");
    }

    #[test]
    fn reset_between_recordings_no_crosstalk() {
        let mut r = FrameResampler::new(48000, 16000, Duration::from_millis(30));
        let ramp: Vec<f32> = (0..48000).map(|i| i as f32 / 48000.0).collect();
        let out1 = collect_output(&mut r, &ramp);
        r.finish(|_| {});
        assert!(!out1.is_empty());
        r.reset();
        let dc = vec![-0.5f32; 48000];
        let out2 = collect_output(&mut r, &dc);
        if out2.len() > 480 {
            for (i, &s) in out2[480..].iter().enumerate() {
                assert!((s - (-0.5)).abs() < 0.05, "sample {}: {s}", i + 480);
            }
        }
    }

    #[test]
    fn reset_passthrough_mode_clears_pending() {
        let mut r = FrameResampler::new(16000, 16000, Duration::from_millis(30));
        let _ = collect_output(&mut r, &[1.0f32; 200]);
        r.reset();
        let out = collect_output(&mut r, &[0.0f32; 960]);
        if !out.is_empty() {
            let max_abs = out.iter().take(480).map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(max_abs < 0.001, "got max_abs={max_abs}");
        }
    }

    fn assert_tail_burst_flushed(in_hz: usize, input_len: usize, expected_out: usize) {
        let mut rs = FrameResampler::new(in_hz, 16000, Duration::from_millis(30));
        let mut input = vec![0.0f32; input_len];
        input[input_len - 200..].fill(0.5);
        let mut out = Vec::new();
        rs.push(&input, |frame| out.extend_from_slice(frame));
        rs.finish(|frame| out.extend_from_slice(frame));
        let max_abs = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 0.3, "tail burst lost, max_abs={max_abs}");
        assert_eq!(out.len(), expected_out);
    }

    #[test]
    fn finish_flushes_resampler_delay() {
        assert_tail_burst_flushed(48000, 4 * RESAMPLER_CHUNK_SIZE, 1440);
    }

    #[test]
    fn finish_flushes_resampler_delay_44100() {
        assert_tail_burst_flushed(44100, 4 * RESAMPLER_CHUNK_SIZE, 1920);
    }

    #[test]
    fn finish_flushes_unaligned_tail() {
        assert_tail_burst_flushed(48000, 4 * RESAMPLER_CHUNK_SIZE + 300, 1920);
    }
}
