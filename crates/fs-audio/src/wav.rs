//! WAV file reading, writing, and sample-count verification via `hound`, and decoding of other
//! audio formats through an `ffmpeg` found on `PATH`.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use hound::{WavReader, WavSpec, WavWriter};
use log::debug;

use crate::resampler::FrameResampler;
use crate::{VAD_FRAME_MS, WHISPER_SAMPLE_RATE};

/// Extensions [`decode_audio_file`] hands to `ffmpeg`.
const FFMPEG_EXTENSIONS: [&str; 9] = [
    "mp3", "m4a", "mp4", "aac", "flac", "ogg", "oga", "opus", "webm",
];

/// Reads a WAV file (16/24/32-bit integer or 32-bit IEEE float) and returns normalized mono `f32`
/// samples at 16 kHz, averaging the channels and resampling when the file differs.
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

    let channels = usize::from(spec.channels.max(1));
    let raw_samples = if channels == 1 {
        raw_samples
    } else {
        raw_samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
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

/// Decodes an audio file into mono `f32` samples at 16 kHz. WAV files (by extension or RIFF
/// header) are read directly; `.mp3`, `.m4a`, `.mp4`, `.aac`, `.flac`, `.ogg`, `.oga`, `.opus`
/// and `.webm` need `ffmpeg` on `PATH`.
///
/// # Errors
/// Returns an error if the file is missing, its format is not supported, `ffmpeg` is needed and
/// not installed, or the audio cannot be decoded.
pub fn decode_audio_file(path: &Path) -> Result<Vec<f32>> {
    if !path.is_file() {
        bail!("Audio file not found: {}", path.display());
    }
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if extension == "wav" || has_wav_header(path)? {
        return read_wav_samples(path)
            .with_context(|| format!("Could not decode the WAV file {}", path.display()));
    }
    if !FFMPEG_EXTENSIONS.contains(&extension.as_str()) {
        bail!(
            "Unsupported audio format: {}. Supported: wav, {}",
            path.display(),
            FFMPEG_EXTENSIONS.join(", ")
        );
    }
    decode_with_ffmpeg("ffmpeg", path)
}

fn has_wav_header(path: &Path) -> Result<bool> {
    let mut header = Vec::with_capacity(12);
    std::fs::File::open(path)
        .and_then(|file| file.take(12).read_to_end(&mut header))
        .with_context(|| format!("Could not read {}", path.display()))?;
    Ok(header.len() == 12 && header.starts_with(b"RIFF") && header.ends_with(b"WAVE"))
}

fn decode_with_ffmpeg(program: &str, path: &Path) -> Result<Vec<f32>> {
    // The `file:` prefix keeps a name with a colon in it from being read as a protocol.
    let mut input = std::ffi::OsString::from("file:");
    input.push(path);

    let mut command = Command::new(program);
    command
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(input)
        .args(["-vn", "-f", "f32le", "-ac", "1", "-ar"])
        .arg(WHISPER_SAMPLE_RATE.to_string())
        .arg("pipe:1")
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    let output = match command.output() {
        Ok(output) => output,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!(
            "ffmpeg is needed to decode {} but was not found on PATH. Install it (Windows: \
             `winget install ffmpeg`, macOS: `brew install ffmpeg`, Linux: your package manager) \
             or convert the file to WAV.",
            path.display()
        ),
        Err(e) => return Err(e).context("Could not run ffmpeg"),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let reason = stderr.lines().rev().find(|line| !line.trim().is_empty());
        bail!(
            "ffmpeg could not decode {}: {}",
            path.display(),
            reason.map_or_else(|| output.status.to_string(), |line| line.trim().to_owned())
        );
    }

    let (samples, _) = output.stdout.as_chunks::<4>();
    if samples.is_empty() {
        bail!("No audio found in {}", path.display());
    }
    Ok(samples
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect())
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
    fn decode_reads_wav_by_extension_or_header() {
        let tmp = TempWav::new("decode");
        save_wav_file(tmp.path(), &[0.25; 64]).unwrap();
        assert_eq!(decode_audio_file(tmp.path()).unwrap().len(), 64);

        // The same bytes under another name are still recognised.
        let renamed = TempWav(tmp.path().with_extension("bin"));
        std::fs::copy(tmp.path(), renamed.path()).unwrap();
        assert_eq!(decode_audio_file(renamed.path()).unwrap().len(), 64);
    }

    #[test]
    fn a_stereo_wav_is_averaged_to_mono() {
        let tmp = TempWav::new("stereo");
        let spec = WavSpec {
            channels: 2,
            sample_rate: WHISPER_SAMPLE_RATE,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = WavWriter::create(tmp.path(), spec).unwrap();
        for sample in [0.2_f32, 0.6, -0.5, -0.5] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();

        let decoded = decode_audio_file(tmp.path()).unwrap();
        assert_eq!(decoded.len(), 2);
        assert!((decoded[0] - 0.4).abs() < 1e-6);
        assert!((decoded[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn decode_refuses_missing_and_unsupported_files() {
        let missing = decode_audio_file(Path::new("no_such_fs_audio_file.mp3")).unwrap_err();
        assert!(missing.to_string().contains("not found"));

        let tmp = TempWav::new("text");
        let text = TempWav(tmp.path().with_extension("txt"));
        std::fs::write(text.path(), b"not audio at all").unwrap();
        let unsupported = decode_audio_file(text.path()).unwrap_err();
        assert!(unsupported.to_string().contains("Unsupported audio format"));

        let absent = decode_with_ffmpeg("fs-audio-no-such-ffmpeg", text.path()).unwrap_err();
        assert!(absent.to_string().contains("not found on PATH"));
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
