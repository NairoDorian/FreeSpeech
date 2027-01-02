//! Layer 3 pure-Rust audio crate: zero C++, zero `transcribe-cpp`, zero GUI dependencies.
//!
//! Provides:
//! - [`spectrum`]: zero-allocation half-size `rustfft` + AVX2/FMA real FFT, Multi-FFT (2..=6
//!   windows `1024..=32768` with Hop-Scaled refresh), psychoacoustic frequency warps, weighting,
//!   audio-time ballistics, and single-pass spectral features.
//! - [`biquad`]: RBJ Audio EQ Cookbook sections, ITU-R BS.1770-5 K-weighting, denormal-flushed
//!   8-abreast cascade, and streaming shelving [`biquad::BiquadEq`].
//! - [`triple_buffer`]: wait-free SPSC [`triple_buffer::TripleBuffer`] (zero mutex, zero
//!   steady-state allocation).
//! - [`scope`]: unified [`scope::ScopeEngine`] serving synchronized [`scope::ScopeFrame`]
//!   (OverlayScope linear/wave/Circular FFT) and [`scope::FftFrame`] (Live FFT Audio Viewer).
//! - [`device`]: concrete Windows `IMMDevice` default endpoint resolution (avoiding cpal's virtual
//!   default `RPC_E_CHANGED_MODE` trap) and cross-platform device enumeration.
//! - [`resampler`]: zero-alloc [`resampler::FrameResampler`] using persistent scratch buffers.
//! - [`recorder`]: real-time [`recorder::AudioRecorder`] with consumer-owned `FrameVad` /
//!   `FrameDenoiser`, bounded `rtrb` [`recorder::StreamRouter`], lock-free `try_lock`
//!   [`recorder::ChunkTap`], opt-in 2-second [`recorder::PreRollRing`], and
//!   [`recorder::SpeechClock`].
//! - [`meter`]: lock-free [`meter::LiveMeterAtomics`] the capture consumer writes and the UI
//!   polls.
//! - [`playback`]: [`playback::AudioPlayer`] for feedback chimes, History WAV files and TTS PCM,
//!   on threads that exist only while something plays.
//! - [`wav`]: WAV I/O and verification via `hound`, other formats through `ffmpeg`.

pub mod biquad;
pub mod device;
pub mod lanes;
pub mod meter;
pub mod playback;
pub mod recorder;
pub mod resampler;
pub mod scope;
pub mod spectrum;
pub mod triple_buffer;
pub mod wav;

/// Standard 16 kHz mono sample rate expected by STT models and capture VAD.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Earshot / capture VAD frame length (16 ms at 16 kHz).
pub const VAD_FRAME_SAMPLES: usize = 256;
/// Capture VAD frame duration in milliseconds.
pub const VAD_FRAME_MS: u64 = 16;
/// Default pre-roll audio prepended on speech onset, ms.
pub const VAD_PREFILL_MS: u64 = 450;
/// Default post-speech hangover for offline transcription, ms.
pub const VAD_OFFLINE_HANGOVER_MS: u64 = 450;
/// Default post-speech hangover for streaming transcription, ms.
pub const VAD_STREAMING_HANGOVER_MS: u64 = 1650;
/// Default consecutive voiced duration to confirm speech onset, ms.
pub const VAD_ONSET_MS: u64 = 60;

/// Converts a VAD timing duration in milliseconds into whole detector frames, rounding up.
///
/// # Panics
/// Panics if `frame_samples == 0`.
#[must_use]
pub const fn frames_for_duration_ms(duration_ms: u64, frame_samples: usize) -> usize {
    assert!(frame_samples > 0, "VAD frame size must be non-zero");
    let numerator = duration_ms * WHISPER_SAMPLE_RATE as u64;
    let denominator = frame_samples as u64 * 1000;
    numerator.div_ceil(denominator) as usize
}

/// Hysteresis exit threshold: `0.15` below `entry_threshold`, floored at `0.01`.
#[must_use]
pub fn exit_threshold(entry_threshold: f32) -> f32 {
    (entry_threshold - 0.15).max(0.01)
}

pub use biquad::{BiquadCoefficients, BiquadEq, BiquadShape, BiquadState, ShelfEqParams};
pub use device::{
    CpalDeviceInfo, default_input_endpoint, default_output_endpoint, get_cpal_host,
    list_input_devices,
};
pub use meter::{LiveMeterAtomics, LiveMeterSnapshot};
pub use playback::{
    AudioDeviceInfo, AudioPlayer, ChimeCue, ChimeTheme, PlaybackProgress, embedded_chime,
    list_output_devices, play_pcm_blocking,
};
pub use recorder::{
    AnalysisSink, AnalysisSinkRef, AudioFrameCallback, AudioRecorder, ChunkTap, ConsumerVadGate,
    DEFAULT_SPEECH_PAUSE_HOLD_MS, DenoiseControls, MAX_STREAM_SLOTS, PRE_ROLL_SECONDS, PreRollRing,
    RecordedAudio, SpeechActivity, SpeechActivityCallback, SpeechClock, StreamRouter,
    StreamSlotReceiver, VadControls, VadFrameCallback, VadFrameReport, VadPauseCheck, VadPolicy,
    is_microphone_access_denied, is_no_input_device_error,
};
pub use resampler::FrameResampler;
pub use scope::{
    FftFrame, SampleFifo, ScopeConfig, ScopeEngine, ScopeFrame, ScopeLevelMode, SpectrumStyle,
    WaveRing,
};
pub use spectrum::{
    Aggregation, Axis, Ballistics, BandMeasure, BandPlan, BandSpacing, Complex32, DbReference,
    Features, Interpolation, Isa, KaiserBeta, LayerRunner, Level, MultiFft, Normalization,
    OutputBins, Peak, Precision, Preset, RealFft, Scale, SerialLayerRunner, SparseFilterbank,
    SpectrumAnalyzer, SpectrumConfig, SpectrumError, SpectrumInfo, Warp, Weighting, Window,
    WindowKind,
};
pub use triple_buffer::{TripleBuffer, TripleBufferReader, TripleBufferWriter};
pub use wav::{
    decode_audio_file, read_wav_samples, save_raw_wav_file, save_wav_file, verify_wav_file,
};
