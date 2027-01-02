//! WAV file reading, writing, and sample-count verification via `hound`.

use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use hound::{WavReader, WavSpec, WavWriter};
use log::debug;

use crate::resampler::FrameResampler;
use crate::{VAD_FRAME_MS, WHISPER_SAMPLE_RATE};

/// Reads a mono WAV file (16/24/32-bit integer or 32-bit IEEE float) and returns normalized `f32`
/// samples at 16 kHz, resampling automatically when the file's sample rate differs from 16 kHz.
///
/// # Errors
/// Returns an error if the file cannot be opened, has an unsupported bit depth, or contains
/// malformed sample data.
pub fn read_wav_samples<P: AsRef<Path>>(file_path: P) -> Result<Vec<f32>> {
    let reader = WavReader::open(file_path.as_ref())?;
    let spec = reader.spec();

    let raw_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<Vec<f32>, _>>()?,
        hound::SampleFormat::Int => match spec.bits_per_sample {
            16 => reader
                .into_samples::<i16>()
                .map(|s| s.map(|v| f32::from(v) / f32::from(i16::MAX)))
                .collect::<Result<Vec<f32>, _>>()?,
            24 => reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / 8_388_607.0))
                .collect::<Result<Vec<f32>, _>>()?,
            32 => reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / i32::MAX as f32))
                .collect::<Result<Vec<f32>, _>>()?,
            bits => {
                anyhow::bail!("Unsupported bits per sample in WAV: {bits}");
            }
        },
    };

    if spec.sample_rate == WHISPER_SAMPLE_RATE {
        Ok(raw_samples)
    } else {
        let mut resampler = FrameResampler::new(
            spec.sample_rate as usize,
            WHISPER_SAMPLE_RATE as usize,
            Duration::from_millis(VAD_FRAME_MS),
        );
        let mut out = Vec::new();
        resampler.push(&raw_samples, |frame| out.extend_from_slice(frame));
        resampler.finish(|frame| out.extend_from_slice(frame));
        Ok(out)
    }
}

/// Verifies a WAV file by opening it and checking its reported sample count.
///
/// # Errors
/// Returns an error if the file cannot be opened or its sample count differs from
/// `expected_samples`.
pub fn verify_wav_file<P: AsRef<Path>>(file_path: P, expected_samples: usize) -> Result<()> {
    let reader = WavReader::open(file_path.as_ref())?;
    let actual_samples = reader.len() as usize;
    if actual_samples != expected_samples {
        anyhow::bail!(
            "WAV sample count mismatch: expected {expected_samples}, got {actual_samples}"
        );
    }
    Ok(())
}

/// Saves mono `f32` audio samples as a standard 16 kHz 16-bit integer WAV file.
///
/// # Errors
/// Returns an error if creating, writing, or finalizing the WAV file fails.
pub fn save_wav_file<P: AsRef<Path>>(file_path: P, samples: &[f32]) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: WHISPER_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
    for &sample in samples {
        let sample_i16 =
            (sample * f32::from(i16::MAX)).clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        writer.write_sample(sample_i16)?;
    }

    writer.finalize()?;
    debug!("Saved standard 16kHz WAV file: {:?}", file_path.as_ref());
    Ok(())
}

/// Saves raw uncompressed audio samples matching the hardware microphone's native sample rate and
/// sample format (16-bit int, 24-bit int, or 32-bit float).
///
/// # Errors
/// Returns an error if creating, writing, or finalizing the WAV file fails.
pub fn save_raw_wav_file<P: AsRef<Path>>(
    file_path: P,
    samples: &[f32],
    sample_rate: u32,
    sample_format: cpal::SampleFormat,
) -> Result<()> {
    match sample_format {
        cpal::SampleFormat::F32 => {
            let spec = WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
            for &sample in samples {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }
        cpal::SampleFormat::I32 => {
            let spec = WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 24,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
            for &sample in samples {
                let sample_i24 = (sample * 8_388_607.0).clamp(-8_388_608.0, 8_388_607.0) as i32;
                writer.write_sample(sample_i24)?;
            }
            writer.finalize()?;
        }
        cpal::SampleFormat::I16 => {
            let spec = WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
            for &sample in samples {
                let sample_i16 = (sample * f32::from(i16::MAX))
                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                    as i16;
                writer.write_sample(sample_i16)?;
            }
            writer.finalize()?;
        }
        _ => {
            let spec = WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = WavWriter::create(file_path.as_ref(), spec)?;
            for &sample in samples {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }
    }
    debug!(
        "Saved raw uncompressed WAV file ({sample_rate} Hz, {sample_format:?}): {:?}",
        file_path.as_ref()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::VAD_FRAME_SAMPLES;

    struct TempWav(PathBuf);

    impl TempWav {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("fs_audio_wav_{tag}_{}_{n}.wav", std::process::id()));
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempWav {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn raw_wav_float_48khz_roundtrip() {
        let tmp = TempWav::new("f32_48k");
        let sample_rate = 48_000;
        let original: Vec<f32> = (0..sample_rate)
            .map(|i| ((i as f32 * 440.0 * std::f32::consts::TAU) / sample_rate as f32).sin() * 0.5)
            .collect();

        save_raw_wav_file(tmp.path(), &original, sample_rate, cpal::SampleFormat::F32).unwrap();
        verify_wav_file(tmp.path(), original.len()).unwrap();

        let decoded = read_wav_samples(tmp.path()).unwrap();
        assert_eq!(decoded.len() % VAD_FRAME_SAMPLES, 0);
        assert_eq!(decoded.len(), 63 * VAD_FRAME_SAMPLES);
        assert!(decoded.iter().any(|&s| s.abs() > 0.1));
    }

    #[test]
    fn raw_wav_i32_24bit_roundtrip() {
        let tmp = TempWav::new("i24_48k");
        let sample_rate = 48_000;
        let original: Vec<f32> = (0..480).map(|i| (i as f32 / 480.0) * 0.8 - 0.4).collect();

        save_raw_wav_file(tmp.path(), &original, sample_rate, cpal::SampleFormat::I32).unwrap();
        verify_wav_file(tmp.path(), original.len()).unwrap();

        let decoded = read_wav_samples(tmp.path()).unwrap();
        assert_eq!(decoded.len(), 512);
    }

    #[test]
    fn standard_wav_i16_16khz_roundtrip() {
        let tmp = TempWav::new("i16_16k");
        let original = vec![0.0f32, 0.25, -0.25, 0.5, -0.5];
        save_wav_file(tmp.path(), &original).unwrap();
        verify_wav_file(tmp.path(), original.len()).unwrap();

        let decoded = read_wav_samples(tmp.path()).unwrap();
        assert_eq!(decoded.len(), original.len());
        for (orig, dec) in original.iter().zip(decoded.iter()) {
            assert!((orig - dec).abs() < 0.001);
        }
    }
}
