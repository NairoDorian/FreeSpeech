//! Real-time microphone capture pipeline with all four audited hot-path fixes:
//!
//! 1. **Zero-alloc resampling** (`FrameResampler` uses persistent scratch buffers via
//!    `process_into_buffer`).
//! 2. **Bounded wait-free [`StreamRouter`]** — fixed per-slot bounded `rtrb` rings with explicit
//!    overflow/dirty flags and `try_lock` (replaces mutex + per-slot `frame.to_vec()` + unbounded
//!    `mpsc`).
//! 3. **Consumer-owned `Box<dyn FrameVad>` + `Box<dyn FrameDenoiser>`** with atomic threshold,
//!    enable, and reset toggles — zero per-16ms `Mutex` locks on the consumer thread.
//! 4. **Lock-free `try_lock` [`ChunkTap`]** backed by a bounded `rtrb` ring + opt-in 2-second
//!    [`PreRollRing`] + [`SpeechClock`].

use std::io::Error;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, Sample, SizedSample};
use fs_core::traits::{FrameDenoiser, FrameVad};
use rtrb::{Consumer, Producer, RingBuffer};

use crate::device::default_input_endpoint;
use crate::meter::LiveMeterAtomics;
use crate::resampler::FrameResampler;
use crate::{
    VAD_FRAME_SAMPLES, VAD_OFFLINE_HANGOVER_MS, VAD_ONSET_MS, VAD_PREFILL_MS,
    VAD_STREAMING_HANGOVER_MS, WHISPER_SAMPLE_RATE, exit_threshold, frames_for_duration_ms,
};

/// Default pause tolerance before the speech clock considers an utterance paused, in ms.
pub const DEFAULT_SPEECH_PAUSE_HOLD_MS: u32 = 500;
/// Opt-in pre-roll duration retained while idle so early syllables are never clipped.
pub const PRE_ROLL_SECONDS: usize = 2;
/// Maximum concurrent Multi-STT streaming slots (primary + 8 extra models).
pub const MAX_STREAM_SLOTS: usize = 9;
/// Default per-slot `rtrb` ring capacity in 16 kHz samples (120 seconds, ~7.7 MB).
///
/// A slot's worker drains nothing until its model has loaded, which may take 120 s, and it must
/// still hear the whole recording. The ring is allocated only by [`StreamRouter::open`], never on
/// the audio path.
pub const STREAM_SLOT_RING_CAPACITY: usize = 120 * WHISPER_SAMPLE_RATE as usize;
/// `ChunkTap` ring capacity in 16 kHz samples (30 seconds).
const CHUNK_TAP_RING_CAPACITY: usize = 480_000;

const SPEECH_HEARTBEAT_MS: u64 = 150;
const AUDIO_RING_SECONDS: usize = 2;
const CONSUMER_POLL_INTERVAL: Duration = Duration::from_millis(10);
const MAX_DRAIN_CHUNK: Duration = Duration::from_millis(50);
const PAUSE_ACK_TIMEOUT: Duration = Duration::from_secs(2);
const OPEN_TIMEOUT: Duration = Duration::from_secs(10);
const SILENT_INPUT_MIN_SECS: u64 = 1;

/* ───────────────────────── Public Recording DTOs ───────────────────────── */

/// Audio result returned when a recording session completes.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordedAudio {
    /// 16 kHz mono VAD-filtered audio samples for transcription models.
    pub stt_samples: Vec<f32>,
    /// Native uncompressed raw audio samples before resampling and VAD filtering.
    pub raw_samples: Vec<f32>,
    /// Native input sample rate of the microphone hardware.
    pub native_sample_rate: u32,
    /// Native sample format of the microphone hardware.
    pub native_sample_format: cpal::SampleFormat,
}

impl RecordedAudio {
    #[must_use]
    pub fn len(&self) -> usize {
        self.stt_samples.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stt_samples.is_empty()
    }
}

impl std::ops::Deref for RecordedAudio {
    type Target = [f32];
    fn deref(&self) -> &Self::Target {
        &self.stt_samples
    }
}

/// How 16 kHz mono frames are filtered during a recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadPolicy {
    /// Bypass VAD and forward every frame.
    Disabled,
    /// Offline-tuned VAD profile (shorter post-speech hangover).
    Offline,
    /// Streaming-tuned VAD profile (longer post-speech hangover).
    Streaming,
}

/// Snapshot of speaking state and cumulative voiced speech duration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechActivity {
    pub speaking: bool,
    pub speech_ms: u64,
}

/// Per-frame VAD telemetry emitted to the live VAD meter / test view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadFrameReport {
    pub score: Option<f32>,
    pub voiced: bool,
    pub kept: bool,
    pub level: f32,
}

/// Callback invoked with each 16 kHz mono frame that passes the active capture policy.
pub type AudioFrameCallback = Arc<dyn Fn(&[f32]) + Send + Sync + 'static>;
/// Callback invoked when [`SpeechClock`] changes state or emits a heartbeat.
pub type SpeechActivityCallback = Arc<dyn Fn(SpeechActivity) + Send + Sync + 'static>;
/// Callback invoked on every 16 kHz frame with live VAD diagnostics.
pub type VadFrameCallback = Arc<dyn Fn(VadFrameReport) + Send + Sync + 'static>;
/// Asked on the consumer thread for every frame whether the app is making sound of its own (TTS)
/// that must not be captured. It must not block or allocate.
pub type VadPauseCheck = Arc<dyn Fn() -> bool + Send + Sync + 'static>;

/// The consumer thread's view of the external pause.
#[derive(Default)]
struct VadPause {
    check: Option<VadPauseCheck>,
    engaged: bool,
}

impl VadPause {
    fn is_requested(&self) -> bool {
        self.check.as_ref().is_some_and(|check| check())
    }

    /// Returns whether capture is paused, and whether it has just become so.
    fn poll(&mut self) -> (bool, bool) {
        let requested = self.is_requested();
        let began = requested && !self.engaged;
        self.engaged = requested;
        (requested, began)
    }
}

/// Non-blocking analysis consumer (Live FFT & OverlayScope) with three tap points.
pub trait AnalysisSink: Send + Sync {
    fn wants_native(&self) -> bool;
    fn wants_denoised(&self) -> bool;
    fn wants_processed(&self) -> bool;
    fn push(&self, samples: &[f32], sample_rate: u32);
}

pub type AnalysisSinkRef = Arc<dyn AnalysisSink>;

/* ───────────────────────── Atomic Live Controls ───────────────────────── */

/// Lock-free atomic VAD controls read by the consumer-owned VAD gate every 16 ms (zero mutex).
pub struct VadControls {
    enabled: AtomicBool,
    threshold_bits: AtomicU32,
    prefill_ms: AtomicU64,
    offline_hangover_ms: AtomicU64,
    streaming_hangover_ms: AtomicU64,
    onset_frames: AtomicUsize,
    reset_requested: AtomicBool,
}

impl Default for VadControls {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl VadControls {
    /// Creates default VAD controls with entry `threshold` (`0.01..=0.99`).
    #[must_use]
    pub fn new(threshold: f32) -> Self {
        let clamped = if threshold.is_finite() {
            threshold.clamp(0.01, 0.99)
        } else {
            0.5
        };
        Self {
            enabled: AtomicBool::new(true),
            threshold_bits: AtomicU32::new(clamped.to_bits()),
            prefill_ms: AtomicU64::new(VAD_PREFILL_MS),
            offline_hangover_ms: AtomicU64::new(VAD_OFFLINE_HANGOVER_MS),
            streaming_hangover_ms: AtomicU64::new(VAD_STREAMING_HANGOVER_MS),
            onset_frames: AtomicUsize::new(frames_for_duration_ms(VAD_ONSET_MS, VAD_FRAME_SAMPLES)),
            reset_requested: AtomicBool::new(false),
        }
    }

    /// Enables or bypasses the gate. A change also requests a reset, so pre-roll buffered before a
    /// bypass is never replayed after it.
    pub fn set_enabled(&self, enabled: bool) {
        if self.enabled.load(Ordering::Relaxed) != enabled {
            // Reset first: a consumer that observes the new value also observes the request.
            self.request_reset();
            self.enabled.store(enabled, Ordering::Release);
        }
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn set_threshold(&self, threshold: f32) {
        let clamped = if threshold.is_finite() {
            threshold.clamp(0.01, 0.99)
        } else {
            0.5
        };
        self.threshold_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    #[must_use]
    pub fn threshold(&self) -> f32 {
        f32::from_bits(self.threshold_bits.load(Ordering::Relaxed))
    }

    pub fn set_hangover_ms(&self, offline_ms: u64, streaming_ms: u64) {
        self.offline_hangover_ms
            .store(offline_ms, Ordering::Relaxed);
        self.streaming_hangover_ms
            .store(streaming_ms, Ordering::Relaxed);
    }

    pub fn set_prefill_ms(&self, prefill_ms: u64) {
        self.prefill_ms.store(prefill_ms, Ordering::Relaxed);
    }

    pub fn set_onset_frames(&self, frames: usize) {
        self.onset_frames.store(frames.max(1), Ordering::Relaxed);
    }

    #[must_use]
    pub fn onset_frames(&self) -> usize {
        self.onset_frames.load(Ordering::Relaxed).max(1)
    }

    pub fn request_reset(&self) {
        self.reset_requested.store(true, Ordering::Release);
    }

    fn take_reset(&self) -> bool {
        self.reset_requested.swap(false, Ordering::AcqRel)
    }

    fn hangover_ms(&self, policy: VadPolicy) -> u64 {
        match policy {
            VadPolicy::Streaming => self.streaming_hangover_ms.load(Ordering::Relaxed),
            VadPolicy::Offline | VadPolicy::Disabled => {
                self.offline_hangover_ms.load(Ordering::Relaxed)
            }
        }
    }

    fn prefill_ms(&self) -> u64 {
        self.prefill_ms.load(Ordering::Relaxed)
    }
}

/// Lock-free atomic denoiser controls read by the consumer-owned `FrameDenoiser` (zero mutex).
pub struct DenoiseControls {
    enabled: AtomicBool,
    strength_bits: AtomicU32,
    reset_requested: AtomicBool,
}

impl Default for DenoiseControls {
    fn default() -> Self {
        Self::new(false, 1.0)
    }
}

impl DenoiseControls {
    #[must_use]
    pub fn new(enabled: bool, strength: f32) -> Self {
        let clamped = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        Self {
            enabled: AtomicBool::new(enabled),
            strength_bits: AtomicU32::new(clamped.to_bits()),
            reset_requested: AtomicBool::new(false),
        }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_strength(&self, strength: f32) {
        let clamped = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.strength_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    #[must_use]
    pub fn strength(&self) -> f32 {
        f32::from_bits(self.strength_bits.load(Ordering::Relaxed))
    }

    pub fn request_reset(&self) {
        self.reset_requested.store(true, Ordering::Release);
    }

    fn take_reset(&self) -> bool {
        self.reset_requested.swap(false, Ordering::AcqRel)
    }
}

/* ───────────────────────── Consumer-Owned VAD Gate ───────────────────────── */

/// Consumer-thread-owned VAD gate wrapping `Box<dyn FrameVad>` with two-threshold hysteresis,
/// onset debounce, zero-alloc pre-roll ring, and post-speech hangover tail — driven purely by
/// atomic [`VadControls`] with zero mutex locks.
pub struct ConsumerVadGate {
    vad: Box<dyn FrameVad>,
    frame_samples: usize,
    in_speech: bool,
    hysteresis_voiced: bool,
    onset_counter: usize,
    hangover_counter: usize,
    prefill: PreRollRing,
    emit_scratch: Vec<f32>,
    last_score: Option<f32>,
    last_voiced: bool,
}

impl ConsumerVadGate {
    /// Wraps a [`FrameVad`] implementation for exclusive ownership on the audio consumer thread.
    #[must_use]
    pub fn new(vad: Box<dyn FrameVad>) -> Self {
        let frame_samples = vad.frame_samples().max(1);
        let max_prefill_samples =
            frames_for_duration_ms(VAD_PREFILL_MS.max(2000), frame_samples) * frame_samples;
        Self {
            vad,
            frame_samples,
            in_speech: false,
            hysteresis_voiced: false,
            onset_counter: 0,
            hangover_counter: 0,
            prefill: PreRollRing::with_capacity(max_prefill_samples),
            emit_scratch: Vec::with_capacity(max_prefill_samples + frame_samples),
            last_score: None,
            last_voiced: false,
        }
    }

    #[must_use]
    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    #[must_use]
    pub fn last_frame_voiced(&self) -> bool {
        self.last_voiced
    }

    #[must_use]
    pub fn last_frame_score(&self) -> Option<f32> {
        self.last_score
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.in_speech = false;
        self.hysteresis_voiced = false;
        self.onset_counter = 0;
        self.hangover_counter = 0;
        self.prefill.clear();
        self.emit_scratch.clear();
        self.last_score = None;
        self.last_voiced = false;
    }

    /// Evaluates one frame against the live atomic `controls` and `policy`, returning `Some(slice)`
    /// when audio should be kept (including flushed prefill on speech onset) or `None` when
    /// dropped.
    ///
    /// # Errors
    /// Propagates any error returned by the underlying [`FrameVad`].
    pub fn process_frame(
        &mut self,
        frame: &[f32],
        controls: &VadControls,
        policy: VadPolicy,
    ) -> Result<Option<&[f32]>, fs_core::FsError> {
        if controls.take_reset() {
            self.reset();
        }
        let decision = self.vad.process_frame(frame)?;
        let entry = controls.threshold();
        let exit = exit_threshold(entry);
        let prob = decision.probability;
        self.last_score = Some(prob);

        let raw_voiced = if self.hysteresis_voiced {
            prob >= exit
        } else {
            prob >= entry || (decision.is_speech && prob == 0.0)
        };
        self.hysteresis_voiced = raw_voiced;
        self.last_voiced = raw_voiced;

        let onset_needed = controls.onset_frames();
        let prefill_samples =
            frames_for_duration_ms(controls.prefill_ms(), self.frame_samples) * self.frame_samples;
        let hangover_frames =
            frames_for_duration_ms(controls.hangover_ms(policy), self.frame_samples);

        if self.in_speech {
            if raw_voiced {
                self.hangover_counter = hangover_frames;
                self.emit_scratch.clear();
                self.emit_scratch.extend_from_slice(frame);
                return Ok(Some(&self.emit_scratch));
            }
            if self.hangover_counter > 0 {
                self.hangover_counter -= 1;
                self.emit_scratch.clear();
                self.emit_scratch.extend_from_slice(frame);
                return Ok(Some(&self.emit_scratch));
            }
            self.in_speech = false;
            self.onset_counter = 0;
            self.prefill.push(frame);
            return Ok(None);
        }

        self.prefill.push(frame);
        if raw_voiced {
            self.onset_counter += 1;
            if self.onset_counter >= onset_needed {
                self.in_speech = true;
                self.onset_counter = 0;
                self.hangover_counter = hangover_frames;
                self.emit_scratch.clear();
                self.prefill.drain_into(&mut self.emit_scratch);
                // The onset frames are speech, so they are kept even with no pre-roll.
                let keep = prefill_samples.max(onset_needed.saturating_mul(self.frame_samples));
                if self.emit_scratch.len() > keep {
                    let drop_n = self.emit_scratch.len() - keep;
                    self.emit_scratch.copy_within(drop_n.., 0);
                    self.emit_scratch.truncate(keep);
                }
                return Ok(Some(&self.emit_scratch));
            }
        } else {
            self.onset_counter = 0;
        }
        Ok(None)
    }
}

/* ───────────────────────── Consumer-Owned Denoiser Chain ───────────────────────── */

/// Consumer-thread-owned denoiser wrapping `Box<dyn FrameDenoiser>` between two zero-alloc
/// [`FrameResampler`] stages with atomic wet/dry mix control.
struct ConsumerDenoiserChain {
    denoiser: Box<dyn FrameDenoiser>,
    denoiser_rate: u32,
    frame_samples: usize,
    to_denoiser: FrameResampler,
    to_out: FrameResampler,
    out_frame: Vec<f32>,
    error_logged: bool,
}

impl ConsumerDenoiserChain {
    fn new(
        denoiser: Box<dyn FrameDenoiser>,
        in_hz: usize,
        out_hz: usize,
        out_frame_dur: Duration,
    ) -> Self {
        let denoiser_rate = denoiser.sample_rate().max(1);
        let frame_samples = denoiser.frame_samples().max(1);
        let denoise_dur = Duration::from_secs_f64(frame_samples as f64 / f64::from(denoiser_rate));
        Self {
            denoiser,
            denoiser_rate,
            frame_samples,
            to_denoiser: FrameResampler::new(in_hz, denoiser_rate as usize, denoise_dur),
            to_out: FrameResampler::new(denoiser_rate as usize, out_hz, out_frame_dur),
            out_frame: vec![0.0_f32; frame_samples],
            error_logged: false,
        }
    }

    fn reset(&mut self) {
        self.to_denoiser.reset();
        self.to_out.reset();
        self.denoiser.reset();
    }

    fn push(
        &mut self,
        src: &[f32],
        strength: f32,
        mut on_denoised: impl FnMut(&[f32], u32),
        mut emit: impl FnMut(&[f32]),
    ) {
        let rate = self.denoiser_rate;
        let expected = self.frame_samples;
        let Self {
            denoiser,
            to_denoiser,
            to_out,
            out_frame,
            error_logged,
            ..
        } = self;
        to_denoiser.push(src, |frame| {
            run_denoiser_frame(
                denoiser.as_mut(),
                frame,
                out_frame,
                expected,
                strength,
                error_logged,
            );
            on_denoised(out_frame, rate);
            to_out.push(out_frame, &mut emit);
        });
    }

    fn finish(
        &mut self,
        strength: f32,
        mut on_denoised: impl FnMut(&[f32], u32),
        mut emit: impl FnMut(&[f32]),
    ) {
        let rate = self.denoiser_rate;
        let expected = self.frame_samples;
        let Self {
            denoiser,
            to_denoiser,
            to_out,
            out_frame,
            error_logged,
            ..
        } = self;
        to_denoiser.finish(|frame| {
            run_denoiser_frame(
                denoiser.as_mut(),
                frame,
                out_frame,
                expected,
                strength,
                error_logged,
            );
            on_denoised(out_frame, rate);
            to_out.push(out_frame, &mut emit);
        });
        to_out.finish(&mut emit);
    }
}

fn run_denoiser_frame(
    denoiser: &mut dyn FrameDenoiser,
    input: &[f32],
    output: &mut [f32],
    expected: usize,
    strength: f32,
    error_logged: &mut bool,
) {
    if input.len() != expected || output.len() != expected {
        output.fill(0.0);
        return;
    }
    if input.iter().any(|s| !s.is_finite()) {
        output.fill(0.0);
        return;
    }
    if let Err(err) = denoiser.process_frame(input, output) {
        if !*error_logged {
            *error_logged = true;
            log::warn!("Noise suppression dropped a frame: {err}");
        }
        output.copy_from_slice(input);
        return;
    }
    let mix = strength.clamp(0.0, 1.0);
    if mix < 1.0 {
        for (dst, &dry) in output.iter_mut().zip(input) {
            *dst = dry + mix * (*dst - dry);
        }
    }
}

/* ───────────────────────── Hot-Path Fix (b): Bounded StreamRouter ───────────────────────── */

/// Shared per-slot overflow/close telemetry for [`StreamRouter`] and [`StreamSlotReceiver`].
struct StreamSlotMeta {
    overflowed: AtomicBool,
    dropped_samples: AtomicU64,
    closed: AtomicBool,
}

/// Producer half of one open session. The meta belongs to this session alone, so reopening a slot
/// never revives an earlier receiver or shares its drop counters.
struct SlotSender {
    producer: Producer<f32>,
    meta: Arc<StreamSlotMeta>,
}

impl SlotSender {
    /// Drops the producer, then marks the session closed: a receiver that reads `closed` also sees
    /// every sample pushed before it.
    fn close(self) {
        let Self { producer, meta } = self;
        drop(producer);
        meta.closed.store(true, Ordering::Release);
    }
}

type StreamSlot = Mutex<Option<SlotSender>>;

/// Consumer half of one [`StreamRouter`] slot, owned by a streaming STT worker thread.
pub struct StreamSlotReceiver {
    slot: u8,
    consumer: Consumer<f32>,
    meta: Arc<StreamSlotMeta>,
}

impl StreamSlotReceiver {
    #[must_use]
    pub fn slot(&self) -> u8 {
        self.slot
    }

    /// Number of 16 kHz samples currently available to drain.
    #[must_use]
    pub fn available_samples(&self) -> usize {
        self.consumer.slots()
    }

    /// Drains up to `max_samples` into `out` without allocating if `out` has capacity.
    pub fn drain_into(&mut self, out: &mut Vec<f32>, max_samples: usize) -> usize {
        let avail = self.consumer.slots().min(max_samples);
        if avail == 0 {
            return 0;
        }
        if let Ok(chunk) = self.consumer.read_chunk(avail) {
            let (first, second) = chunk.as_slices();
            out.extend_from_slice(first);
            out.extend_from_slice(second);
            chunk.commit_all();
            avail
        } else {
            0
        }
    }

    /// Whether the producer ever dropped samples for this session due to ring overflow.
    #[must_use]
    pub fn overflowed(&self) -> bool {
        self.meta.overflowed.load(Ordering::Acquire)
    }

    /// Atomically clears and returns the overflow flag.
    pub fn take_overflowed(&self) -> bool {
        self.meta.overflowed.swap(false, Ordering::AcqRel)
    }

    /// Cumulative samples dropped for this slot.
    #[must_use]
    pub fn dropped_samples(&self) -> u64 {
        self.meta.dropped_samples.load(Ordering::Relaxed)
    }

    /// Whether the router has closed this session. Read it before draining: once it is `true`,
    /// no further samples will arrive.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.meta.closed.load(Ordering::Acquire)
    }
}

/// Bounded per-slot `rtrb` audio fan-out router for Multi-STT streaming (primary + up to 8 extra
/// models).
///
/// Replaces the legacy `Mutex<Vec<mpsc::Sender>>` + per-slot `frame.to_vec()` pattern:
/// - `feed()` performs a single relaxed atomic load when no slot is open;
/// - per active slot it uses `try_lock` + `push_partial_slice` (zero heap allocations, never
///   blocks the audio consumer thread); the lock is only contended while that slot is being opened
///   or closed, when no live session can lose audio;
/// - ring overflow sets an explicit per-session `overflowed` flag and increments
///   `dropped_samples`.
pub struct StreamRouter {
    open_mask: AtomicU16,
    slots: Vec<StreamSlot>,
    ring_capacity: usize,
}

impl Default for StreamRouter {
    fn default() -> Self {
        Self::new(STREAM_SLOT_RING_CAPACITY)
    }
}

impl StreamRouter {
    /// Creates a router with `MAX_STREAM_SLOTS` bounded `rtrb` slots of `ring_capacity` samples
    /// each.
    #[must_use]
    pub fn new(ring_capacity: usize) -> Self {
        Self {
            open_mask: AtomicU16::new(0),
            slots: (0..MAX_STREAM_SLOTS).map(|_| Mutex::new(None)).collect(),
            ring_capacity: ring_capacity.max(256),
        }
    }

    /// Opens streaming `slot` (`0..MAX_STREAM_SLOTS`) and returns its wait-free ring receiver.
    /// A session still open on that slot is closed. Returns `None` if `slot >= MAX_STREAM_SLOTS`.
    pub fn open(&self, slot: u8) -> Option<StreamSlotReceiver> {
        let idx = usize::from(slot);
        let entry = self.slots.get(idx)?;
        let (producer, consumer) = RingBuffer::new(self.ring_capacity);
        let meta = Arc::new(StreamSlotMeta {
            overflowed: AtomicBool::new(false),
            dropped_samples: AtomicU64::new(0),
            closed: AtomicBool::new(false),
        });
        let sender = SlotSender {
            producer,
            meta: Arc::clone(&meta),
        };
        let previous = {
            let mut guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let previous = guard.replace(sender);
            self.open_mask.fetch_or(1_u16 << idx, Ordering::Release);
            previous
        };
        if let Some(previous) = previous {
            previous.close();
        }
        Some(StreamSlotReceiver {
            slot,
            consumer,
            meta,
        })
    }

    /// Closes streaming `slot`: drops its producer, then marks the session closed for its receiver.
    pub fn close(&self, slot: u8) {
        let idx = usize::from(slot);
        let Some(entry) = self.slots.get(idx) else {
            return;
        };
        let removed = {
            let mut guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.open_mask.fetch_and(!(1_u16 << idx), Ordering::AcqRel);
            guard.take()
        };
        if let Some(sender) = removed {
            sender.close();
        }
    }

    /// Returns whether any slot is currently open.
    #[must_use]
    pub fn has_active_slots(&self) -> bool {
        self.open_mask.load(Ordering::Relaxed) != 0
    }

    /// Non-blocking, zero-allocation fan-out of one 16 kHz PCM frame to all open streaming slots.
    pub fn feed(&self, frame: &[f32]) {
        let mask = self.open_mask.load(Ordering::Acquire);
        if mask == 0 || frame.is_empty() {
            return;
        }
        for (idx, entry) in self.slots.iter().enumerate() {
            if (mask & (1_u16 << idx)) == 0 {
                continue;
            }
            let Ok(mut guard) = entry.try_lock() else {
                continue;
            };
            if let Some(sender) = guard.as_mut() {
                let (_written, remainder) = sender.producer.push_partial_slice(frame);
                if !remainder.is_empty() {
                    sender.meta.overflowed.store(true, Ordering::Release);
                    sender
                        .meta
                        .dropped_samples
                        .fetch_add(remainder.len() as u64, Ordering::Relaxed);
                }
            }
        }
    }
}

/* ───────────────────────── Hot-Path Fix (d): Lock-Free try_lock ChunkTap ───────────────────────── */

/// Non-blocking mid-recording audio tap backed by a bounded `rtrb` ring buffer.
///
/// The audio consumer thread calls [`ChunkTap::push`] using `try_lock` + `push_partial_slice`: it
/// NEVER blocks and NEVER heap-allocates. Session ownership is token-based via a monotonic
/// generation counter.
pub struct ChunkTap {
    producer: Mutex<Producer<f32>>,
    consumer: Mutex<Consumer<f32>>,
    active: AtomicBool,
    generation: AtomicU64,
    pushed: AtomicU64,
    dropped: AtomicU64,
}

impl Default for ChunkTap {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkTap {
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(CHUNK_TAP_RING_CAPACITY)
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let (producer, consumer) = RingBuffer::new(capacity.max(256));
        Self {
            producer: Mutex::new(producer),
            consumer: Mutex::new(consumer),
            active: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            pushed: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Claims the tap for a new session, draining any leftover samples and returning a session
    /// token.
    pub fn begin(&self) -> u64 {
        // The consumer lock is held for the whole hand-over, so `end` and `take_into` of the
        // previous session cannot interleave with it.
        let mut consumer = self
            .consumer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.active.store(false, Ordering::Release);
        let token = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let stale = consumer.slots();
        if stale > 0
            && let Ok(chunk) = consumer.read_chunk(stale)
        {
            chunk.commit_all();
        }
        self.pushed.store(0, Ordering::Release);
        self.dropped.store(0, Ordering::Release);
        self.active.store(true, Ordering::Release);
        token
    }

    /// Releases the tap if `token` still owns it.
    pub fn end(&self, token: u64) {
        let mut consumer = self
            .consumer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.generation.load(Ordering::Acquire) != token {
            return;
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.active.store(false, Ordering::Release);
        let stale = consumer.slots();
        if stale > 0
            && let Ok(chunk) = consumer.read_chunk(stale)
        {
            chunk.commit_all();
        }
        self.pushed.store(0, Ordering::Release);
        self.dropped.store(0, Ordering::Release);
    }

    #[must_use]
    pub fn is_current(&self, token: u64) -> bool {
        self.generation.load(Ordering::Acquire) == token
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Producer side (audio consumer thread): strictly non-blocking (`try_lock`) and
    /// zero-allocation (`push_partial_slice`). Contention or ring overflow increments `dropped`.
    pub fn push(&self, frames: &[f32]) {
        if !self.is_active() || frames.is_empty() {
            return;
        }
        let Ok(mut producer) = self.producer.try_lock() else {
            self.dropped
                .fetch_add(frames.len() as u64, Ordering::Relaxed);
            return;
        };
        let (written, remainder) = producer.push_partial_slice(frames);
        if !written.is_empty() {
            self.pushed
                .fetch_add(written.len() as u64, Ordering::Relaxed);
        }
        if !remainder.is_empty() {
            self.dropped
                .fetch_add(remainder.len() as u64, Ordering::Relaxed);
        }
    }

    /// Consumer side: appends all currently buffered samples into `out` and returns the sample
    /// count added. A `token` that no longer owns the tap takes nothing.
    pub fn take_into(&self, token: u64, out: &mut Vec<f32>) -> usize {
        let mut consumer = self
            .consumer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.is_current(token) {
            return 0;
        }
        let n = consumer.slots();
        if n == 0 {
            return 0;
        }
        if let Ok(chunk) = consumer.read_chunk(n) {
            let (first, second) = chunk.as_slices();
            out.extend_from_slice(first);
            out.extend_from_slice(second);
            chunk.commit_all();
            n
        } else {
            0
        }
    }

    #[must_use]
    pub fn pushed_samples(&self) -> u64 {
        self.pushed.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn dropped_samples(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/* ───────────────────────── Hot-Path Fix (d): Opt-in 2-Second PreRollRing ───────────────────────── */

/// Fixed-capacity circular pre-roll buffer (typically 2 seconds at native sample rate) filled
/// while idle when enabled, and replayed chronologically at the start of a recording so the
/// user's opening syllable is never clipped.
pub struct PreRollRing {
    buf: Vec<f32>,
    write_pos: usize,
    len: usize,
}

impl PreRollRing {
    /// Creates an empty pre-roll ring holding `duration` of audio at `sample_rate`.
    #[must_use]
    pub fn new(sample_rate: u32, duration: Duration) -> Self {
        let capacity =
            ((f64::from(sample_rate.max(1)) * duration.as_secs_f64()).round() as usize).max(1);
        Self::with_capacity(capacity)
    }

    /// Creates an empty pre-roll ring holding `capacity` samples.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: vec![0.0_f32; capacity.max(1)],
            write_pos: 0,
            len: 0,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends `samples` into the ring, overwriting the oldest samples when full. Zero alloc.
    pub fn push(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let cap = self.buf.len();
        if samples.len() >= cap {
            self.buf.copy_from_slice(&samples[samples.len() - cap..]);
            self.write_pos = 0;
            self.len = cap;
            return;
        }
        let first = (cap - self.write_pos).min(samples.len());
        self.buf[self.write_pos..self.write_pos + first].copy_from_slice(&samples[..first]);
        let rest = samples.len() - first;
        if rest > 0 {
            self.buf[..rest].copy_from_slice(&samples[first..]);
        }
        self.write_pos = (self.write_pos + samples.len()) % cap;
        self.len = (self.len + samples.len()).min(cap);
    }

    /// Copies all buffered samples oldest-first into `out`, then clears the ring without freeing.
    pub fn drain_into(&mut self, out: &mut Vec<f32>) -> usize {
        let count = self.len;
        if count == 0 {
            return 0;
        }
        let cap = self.buf.len();
        let start = (self.write_pos + cap - count) % cap;
        let first = (cap - start).min(count);
        out.extend_from_slice(&self.buf[start..start + first]);
        let rest = count - first;
        if rest > 0 {
            out.extend_from_slice(&self.buf[..rest]);
        }
        self.clear();
        count
    }

    /// Empties the ring without deallocating.
    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }
}

/* ───────────────────────── SpeechClock ───────────────────────── */

/// Tracks actual spoken duration in frame-sized steps, bridging gaps shorter than `hold_ms` and
/// excluding confirmed pauses and VAD hangover tails.
#[derive(Debug)]
pub struct SpeechClock {
    frame_ms: u64,
    onset_frames: usize,
    hold_ms: u64,
    speaking: bool,
    onset_counter: usize,
    pending_silence_ms: u64,
    speech_ms: u64,
    published: Arc<AtomicU64>,
    ms_since_emit: u64,
    last_emitted_ms: u64,
}

impl SpeechClock {
    #[must_use]
    pub fn new(
        onset_frames: usize,
        hold_ms: u64,
        frame_ms: u64,
        published: Arc<AtomicU64>,
    ) -> Self {
        published.store(0, Ordering::Relaxed);
        Self {
            frame_ms: frame_ms.max(1),
            onset_frames: onset_frames.max(1),
            hold_ms,
            published,
            speaking: false,
            onset_counter: 0,
            pending_silence_ms: 0,
            speech_ms: 0,
            ms_since_emit: 0,
            last_emitted_ms: 0,
        }
    }

    pub fn reset(&mut self, hold_ms: u64) {
        self.published.store(0, Ordering::Relaxed);
        self.hold_ms = hold_ms;
        self.speaking = false;
        self.onset_counter = 0;
        self.pending_silence_ms = 0;
        self.speech_ms = 0;
        self.ms_since_emit = 0;
        self.last_emitted_ms = 0;
    }

    #[must_use]
    pub fn snapshot(&self) -> SpeechActivity {
        SpeechActivity {
            speaking: self.speaking,
            speech_ms: self.speech_ms,
        }
    }

    /// Advances the clock by one frame, returning a snapshot when state flips or heartbeat is due.
    pub fn tick(&mut self, voiced: bool) -> Option<SpeechActivity> {
        let was_speaking = self.speaking;
        self.advance(voiced);
        self.published.store(self.speech_ms, Ordering::Relaxed);
        self.ms_since_emit += self.frame_ms;

        let due = self.speaking != was_speaking
            || (self.speech_ms != self.last_emitted_ms
                && self.ms_since_emit >= SPEECH_HEARTBEAT_MS);
        if due {
            self.ms_since_emit = 0;
            self.last_emitted_ms = self.speech_ms;
            Some(self.snapshot())
        } else {
            None
        }
    }

    fn advance(&mut self, voiced: bool) {
        if voiced {
            if self.speaking {
                self.speech_ms += self.frame_ms + self.pending_silence_ms;
                self.pending_silence_ms = 0;
            } else {
                self.onset_counter += 1;
                if self.onset_counter >= self.onset_frames {
                    self.speaking = true;
                    self.speech_ms += self.frame_ms * self.onset_counter as u64;
                    self.onset_counter = 0;
                    self.pending_silence_ms = 0;
                }
            }
        } else {
            self.onset_counter = 0;
            if self.speaking {
                self.pending_silence_ms += self.frame_ms;
                if self.pending_silence_ms >= self.hold_ms {
                    self.speaking = false;
                    self.pending_silence_ms = 0;
                }
            }
        }
    }
}

/* ───────────────────────── AudioRecorder & CaptureProcessor ───────────────────────── */

enum Cmd {
    Start {
        vad_policy: VadPolicy,
        pause_hold_ms: u32,
        capture_raw: bool,
        discard_audio: bool,
        sent_at: Instant,
        ready_tx: mpsc::Sender<()>,
    },
    Stop(mpsc::Sender<RecordedAudio>),
    Shutdown,
}

#[derive(Default)]
struct CaptureTransportState {
    pause_requested: AtomicBool,
    pause_acknowledged: AtomicBool,
    overrun_samples: AtomicU64,
    stream_error_detail: Mutex<Option<String>>,
}

/// Factory closure producing a consumer-owned [`FrameVad`] whenever a capture stream opens.
pub type VadFactory = Arc<dyn Fn() -> Box<dyn FrameVad> + Send + Sync + 'static>;
/// Factory closure producing a consumer-owned [`FrameDenoiser`] whenever a capture stream opens.
pub type DenoiserFactory = Arc<dyn Fn() -> Box<dyn FrameDenoiser> + Send + Sync + 'static>;

/// Real-time microphone recorder with lock-free callback transport, consumer-owned VAD/denoiser,
/// bounded [`StreamRouter`], lock-free [`ChunkTap`], and opt-in 2-second [`PreRollRing`].
pub struct AudioRecorder {
    device: Option<Device>,
    cmd_tx: Option<mpsc::Sender<Cmd>>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    vad_factory: Option<VadFactory>,
    denoiser_factory: Option<DenoiserFactory>,
    vad_controls: Arc<VadControls>,
    denoise_controls: Arc<DenoiseControls>,
    pre_roll_enabled: Arc<AtomicBool>,
    audio_cb: Option<AudioFrameCallback>,
    speech_cb: Option<SpeechActivityCallback>,
    vad_frame_cb: Option<VadFrameCallback>,
    analysis: Option<AnalysisSinkRef>,
    chunk_tap: Option<Arc<ChunkTap>>,
    stream_router: Option<Arc<StreamRouter>>,
    speech_ms: Arc<AtomicU64>,
    meter: Arc<LiveMeterAtomics>,
    vad_pause: Option<VadPauseCheck>,
    silent_input: Arc<AtomicBool>,
    selected_channel: Option<usize>,
    config_cache: Arc<Mutex<Option<(String, cpal::SupportedStreamConfig)>>>,
    stream_error: Arc<AtomicBool>,
}

impl Default for AudioRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioRecorder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            device: None,
            cmd_tx: None,
            worker_handle: None,
            vad_factory: None,
            denoiser_factory: None,
            vad_controls: Arc::new(VadControls::default()),
            denoise_controls: Arc::new(DenoiseControls::default()),
            pre_roll_enabled: Arc::new(AtomicBool::new(false)),
            audio_cb: None,
            speech_cb: None,
            vad_frame_cb: None,
            analysis: None,
            chunk_tap: None,
            stream_router: None,
            speech_ms: Arc::new(AtomicU64::new(0)),
            meter: Arc::new(LiveMeterAtomics::new()),
            vad_pause: None,
            silent_input: Arc::new(AtomicBool::new(false)),
            selected_channel: None,
            config_cache: Arc::new(Mutex::new(None)),
            stream_error: Arc::new(AtomicBool::new(false)),
        }
    }

    #[must_use]
    pub fn with_vad_factory<F>(mut self, factory: F) -> Self
    where
        F: Fn() -> Box<dyn FrameVad> + Send + Sync + 'static,
    {
        self.vad_factory = Some(Arc::new(factory));
        self
    }

    #[must_use]
    pub fn with_denoiser_factory<F>(mut self, factory: F) -> Self
    where
        F: Fn() -> Box<dyn FrameDenoiser> + Send + Sync + 'static,
    {
        self.denoiser_factory = Some(Arc::new(factory));
        self
    }

    #[must_use]
    pub fn with_analysis_sink(mut self, sink: AnalysisSinkRef) -> Self {
        self.analysis = Some(sink);
        self
    }

    #[must_use]
    pub fn with_chunk_tap(mut self, tap: Arc<ChunkTap>) -> Self {
        self.chunk_tap = Some(tap);
        self
    }

    #[must_use]
    pub fn with_stream_router(mut self, router: Arc<StreamRouter>) -> Self {
        self.stream_router = Some(router);
        self
    }

    #[must_use]
    pub fn with_audio_callback<F>(mut self, cb: F) -> Self
    where
        F: Fn(&[f32]) + Send + Sync + 'static,
    {
        self.audio_cb = Some(Arc::new(cb));
        self
    }

    #[must_use]
    pub fn with_speech_activity_callback<F>(mut self, cb: F) -> Self
    where
        F: Fn(SpeechActivity) + Send + Sync + 'static,
    {
        self.speech_cb = Some(Arc::new(cb));
        self
    }

    #[must_use]
    pub fn with_vad_frame_callback<F>(mut self, cb: F) -> Self
    where
        F: Fn(VadFrameReport) + Send + Sync + 'static,
    {
        self.vad_frame_cb = Some(Arc::new(cb));
        self
    }

    /// While `check` returns `true`, captured audio goes to neither the recording, the streaming
    /// slots, the chunk tap nor the audio callback, and does not count as speech. Pass
    /// `move || hook.is_vad_paused()` for a half-duplex TTS hook.
    #[must_use]
    pub fn with_vad_pause_check<F>(mut self, check: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        self.vad_pause = Some(Arc::new(check));
        self
    }

    /// The live level / VAD meter, written on every 16 kHz frame of a recording. Its levels are
    /// zero while nothing records.
    #[must_use]
    pub fn meter(&self) -> Arc<LiveMeterAtomics> {
        Arc::clone(&self.meter)
    }

    #[must_use]
    pub fn with_pre_roll_enabled(self, enabled: bool) -> Self {
        self.set_pre_roll_enabled(enabled);
        self
    }

    pub fn set_pre_roll_enabled(&self, enabled: bool) {
        self.pre_roll_enabled.store(enabled, Ordering::Relaxed);
    }

    #[must_use]
    pub fn vad_controls(&self) -> Arc<VadControls> {
        Arc::clone(&self.vad_controls)
    }

    #[must_use]
    pub fn denoise_controls(&self) -> Arc<DenoiseControls> {
        Arc::clone(&self.denoise_controls)
    }

    pub fn set_vad_threshold(&self, threshold: f32) {
        self.vad_controls.set_threshold(threshold);
    }

    pub fn set_denoise_enabled(&self, enabled: bool) {
        self.denoise_controls.set_enabled(enabled);
    }

    pub fn set_denoise_strength(&self, strength: f32) {
        self.denoise_controls.set_strength(strength);
    }

    pub fn set_selected_channel(&mut self, channel: Option<u16>) {
        self.selected_channel = channel.map(usize::from);
    }

    #[must_use]
    pub fn speech_ms(&self) -> u64 {
        self.speech_ms.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn input_silent(&self) -> bool {
        self.silent_input.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn needs_reopen(&self) -> bool {
        self.stream_error.load(Ordering::Relaxed)
            || self
                .worker_handle
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished)
    }

    /// Opens the microphone input stream using the concrete default endpoint when `device` is
    /// `None`.
    ///
    /// # Errors
    /// Returns an error if no input device exists, permissions are denied, or the stream cannot
    /// be initialized within [`OPEN_TIMEOUT`].
    pub fn open(&mut self, device: Option<Device>) -> Result<(), Box<dyn std::error::Error>> {
        if self.worker_handle.is_some() {
            if !self.needs_reopen() {
                return Ok(());
            }
            log::warn!("Capture stream failed; rebuilding microphone stream");
            self.close()?;
        }

        self.stream_error.store(false, Ordering::Relaxed);
        let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let device = match device {
            Some(dev) => dev,
            None => default_input_endpoint()
                .map(|ep| ep.device)
                .ok_or_else(|| Error::new(std::io::ErrorKind::NotFound, "No input device found"))?,
        };

        let thread_device = device.clone();
        let vad_factory = self.vad_factory.clone();
        let denoiser_factory = self.denoiser_factory.clone();
        let vad_controls = Arc::clone(&self.vad_controls);
        let denoise_controls = Arc::clone(&self.denoise_controls);
        let pre_roll_enabled = Arc::clone(&self.pre_roll_enabled);
        let audio_cb = self.audio_cb.clone();
        let speech_cb = self.speech_cb.clone();
        let vad_frame_cb = self.vad_frame_cb.clone();
        let analysis = self.analysis.clone();
        let chunk_tap = self.chunk_tap.clone();
        let stream_router = self.stream_router.clone();
        let speech_ms = Arc::clone(&self.speech_ms);
        let meter = Arc::clone(&self.meter);
        let vad_pause = self.vad_pause.clone();
        let silent_input = Arc::clone(&self.silent_input);
        let selected_channel = self.selected_channel;
        let config_cache = Arc::clone(&self.config_cache);
        let stream_error = Arc::clone(&self.stream_error);

        let worker = std::thread::spawn(move || {
            let transport = Arc::new(CaptureTransportState::default());
            let init_result =
                (|| -> Result<(cpal::Stream, u32, cpal::SampleFormat, Consumer<f32>), String> {
                    let device_name = thread_device
                        .description()
                        .map(|d| d.name().to_string())
                        .unwrap_or_default();
                    let cached_config = config_cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_ref()
                        .filter(|(name, _)| !device_name.is_empty() && *name == device_name)
                        .map(|(_, cfg)| *cfg);
                    let config_was_cached = cached_config.is_some();
                    let config = match cached_config {
                        Some(cfg) => cfg,
                        None => Self::get_preferred_config(&thread_device)
                            .map_err(|e| format!("Failed to fetch preferred config: {e}"))?,
                    };

                    let sample_rate = config.sample_rate();
                    let sample_format = config.sample_format();
                    let channels = config.channels() as usize;
                    let usable_channel = usable_input_channel(selected_channel, channels);

                    if !matches!(
                        sample_format,
                        cpal::SampleFormat::U8
                            | cpal::SampleFormat::I8
                            | cpal::SampleFormat::I16
                            | cpal::SampleFormat::I32
                            | cpal::SampleFormat::F32
                    ) {
                        return Err(format!("Unsupported sample format: {sample_format:?}"));
                    }

                    let build = |buffer_size: cpal::BufferSize| match sample_format {
                        cpal::SampleFormat::U8 => Self::build_stream::<u8>(
                            &thread_device,
                            &config,
                            channels,
                            usable_channel,
                            Arc::clone(&transport),
                            Arc::clone(&stream_error),
                            buffer_size,
                        ),
                        cpal::SampleFormat::I8 => Self::build_stream::<i8>(
                            &thread_device,
                            &config,
                            channels,
                            usable_channel,
                            Arc::clone(&transport),
                            Arc::clone(&stream_error),
                            buffer_size,
                        ),
                        cpal::SampleFormat::I16 => Self::build_stream::<i16>(
                            &thread_device,
                            &config,
                            channels,
                            usable_channel,
                            Arc::clone(&transport),
                            Arc::clone(&stream_error),
                            buffer_size,
                        ),
                        cpal::SampleFormat::I32 => Self::build_stream::<i32>(
                            &thread_device,
                            &config,
                            channels,
                            usable_channel,
                            Arc::clone(&transport),
                            Arc::clone(&stream_error),
                            buffer_size,
                        ),
                        cpal::SampleFormat::F32 => Self::build_stream::<f32>(
                            &thread_device,
                            &config,
                            channels,
                            usable_channel,
                            Arc::clone(&transport),
                            Arc::clone(&stream_error),
                            buffer_size,
                        ),
                        _ => unreachable!("sample format validated above"),
                    };

                    let (stream, sample_consumer) = build_with_rdp_headroom(sample_rate, build)
                        .map_err(|e| {
                            normalize_capture_open_error(format!(
                                "Failed to build input stream: {e}"
                            ))
                        })?;

                    stream.play().map_err(|e| {
                        normalize_capture_open_error(format!(
                            "Failed to start microphone stream: {e}"
                        ))
                    })?;

                    if !config_was_cached && !device_name.is_empty() {
                        *config_cache
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some((device_name, config));
                    }

                    Ok((stream, sample_rate, sample_format, sample_consumer))
                })();

            match init_result {
                Ok((stream, sample_rate, sample_format, sample_consumer)) => {
                    let _ = init_tx.send(Ok(()));
                    let vad = vad_factory.map(|f| ConsumerVadGate::new(f()));
                    let denoiser = denoiser_factory.map(|f| f());
                    let mut processor = CaptureProcessor::new(
                        sample_rate,
                        sample_format,
                        vad,
                        denoiser,
                        vad_controls,
                        denoise_controls,
                        pre_roll_enabled,
                        audio_cb,
                        speech_cb,
                        vad_frame_cb,
                        analysis,
                        chunk_tap,
                        stream_router,
                        speech_ms,
                        silent_input,
                        Instant::now(),
                    );
                    processor.meter = meter;
                    processor.vad_pause.check = vad_pause;
                    run_consumer(
                        processor,
                        sample_consumer,
                        cmd_rx,
                        transport,
                        Arc::clone(&stream_error),
                    );
                    drop(stream);
                }
                Err(error_message) => {
                    *config_cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    log::error!("{error_message}");
                    let _ = init_tx.send(Err(error_message));
                }
            }
        });

        match init_rx.recv_timeout(OPEN_TIMEOUT) {
            Ok(Ok(())) => {
                self.device = Some(device);
                self.cmd_tx = Some(cmd_tx);
                self.worker_handle = Some(worker);
                Ok(())
            }
            Ok(Err(error_message)) => {
                let _ = worker.join();
                let kind = if is_microphone_access_denied(&error_message) {
                    std::io::ErrorKind::PermissionDenied
                } else {
                    std::io::ErrorKind::Other
                };
                Err(Box::new(Error::new(kind, error_message)))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Err(Box::new(Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "Timed out after {}s waiting for microphone to open",
                    OPEN_TIMEOUT.as_secs()
                ),
            ))),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let _ = worker.join();
                Err(Box::new(Error::other(
                    "Failed to initialize microphone worker: channel disconnected",
                )))
            }
        }
    }

    /// Starts recording and returns a receiver that fires once the first real microphone chunk has
    /// entered capture.
    ///
    /// # Errors
    /// Returns an error if the recorder is not open.
    pub fn start(
        &self,
        vad_policy: VadPolicy,
        pause_hold_ms: u32,
        capture_raw: bool,
    ) -> Result<mpsc::Receiver<()>, Box<dyn std::error::Error>> {
        self.start_with_options(vad_policy, pause_hold_ms, capture_raw, false)
    }

    /// Like [`Self::start`], optionally discarding accumulated buffers (for Live FFT / VAD test).
    ///
    /// # Errors
    /// Returns an error if the recorder is not open.
    pub fn start_with_options(
        &self,
        vad_policy: VadPolicy,
        pause_hold_ms: u32,
        capture_raw: bool,
        discard_audio: bool,
    ) -> Result<mpsc::Receiver<()>, Box<dyn std::error::Error>> {
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| Error::other("Recorder is not open"))?;
        let (ready_tx, ready_rx) = mpsc::channel();
        tx.send(Cmd::Start {
            vad_policy,
            pause_hold_ms,
            capture_raw: capture_raw && !discard_audio,
            discard_audio,
            sent_at: Instant::now(),
            ready_tx,
        })?;
        Ok(ready_rx)
    }

    /// Stops recording, drains in-flight microphone samples, flushes resamplers, and returns the
    /// captured audio.
    ///
    /// # Errors
    /// Returns an error if the recorder is not open or the consumer worker exited unexpectedly.
    pub fn stop(&self) -> Result<RecordedAudio, Box<dyn std::error::Error>> {
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| Error::other("Recorder is not open"))?;
        let (resp_tx, resp_rx) = mpsc::channel();
        tx.send(Cmd::Stop(resp_tx))?;
        Ok(resp_rx.recv()?)
    }

    /// Shuts down the capture worker and closes the microphone stream.
    ///
    /// # Errors
    /// Currently always returns `Ok(())`.
    pub fn close(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(Cmd::Shutdown);
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.device = None;
        Ok(())
    }

    fn build_stream<T>(
        device: &cpal::Device,
        config: &cpal::SupportedStreamConfig,
        channels: usize,
        selected_channel: Option<usize>,
        transport: Arc<CaptureTransportState>,
        stream_error: Arc<AtomicBool>,
        buffer_size: cpal::BufferSize,
    ) -> Result<(cpal::Stream, Consumer<f32>), cpal::Error>
    where
        T: Sample + SizedSample + Copy + Send + 'static,
        f32: cpal::FromSample<T>,
    {
        let ring_capacity = config.sample_rate() as usize * AUDIO_RING_SECONDS;
        let (mut sample_producer, mut sample_consumer) = RingBuffer::new(ring_capacity);

        // Pre-touch ring pages before streaming to avoid first-callback page faults.
        if let Ok(chunk) = sample_producer.write_chunk(ring_capacity) {
            chunk.commit_all();
        }
        if let Ok(chunk) = sample_consumer.read_chunk(ring_capacity) {
            chunk.commit_all();
        }

        let error_transport = Arc::clone(&transport);
        let mut stream_config: cpal::StreamConfig = (*config).into();
        stream_config.buffer_size = buffer_size;
        let stream = device.build_input_stream(
            stream_config,
            move |data: &[T], _: &_| {
                Self::write_input_to_ring(
                    data,
                    channels,
                    selected_channel,
                    &mut sample_producer,
                    &transport,
                );
            },
            move |err| {
                if let Ok(mut detail) = error_transport.stream_error_detail.try_lock()
                    && detail.is_none()
                {
                    *detail = Some(describe_audio_error(&err.to_string()));
                }
                stream_error.store(true, Ordering::Release);
            },
            None,
        )?;
        Ok((stream, sample_consumer))
    }

    /// Real-time audio callback body: wait-free, allocation-free, lock-free, logging-free.
    fn write_input_to_ring<T>(
        data: &[T],
        channels: usize,
        use_channel: Option<usize>,
        producer: &mut Producer<f32>,
        transport: &CaptureTransportState,
    ) where
        T: Sample + SizedSample + Copy,
        f32: cpal::FromSample<T>,
    {
        if transport.pause_requested.load(Ordering::Acquire)
            && transport.pause_acknowledged.load(Ordering::Acquire)
        {
            return;
        }

        let frame_count = data.len() / channels;
        let writable_frames = producer.slots().min(frame_count);
        let written = if writable_frames == 0 {
            0
        } else {
            let chunk = producer
                .write_chunk_uninit(writable_frames)
                .expect("producer reported writable slots");
            if channels == 1 {
                chunk.fill_from_iter(
                    data.iter()
                        .take(writable_frames)
                        .map(|&sample| sample.to_sample::<f32>()),
                )
            } else if let Some(channel) = use_channel {
                chunk.fill_from_iter(
                    data.chunks_exact(channels)
                        .take(writable_frames)
                        .map(|frame| frame[channel].to_sample::<f32>()),
                )
            } else {
                chunk.fill_from_iter(data.chunks_exact(channels).take(writable_frames).map(
                    |frame| {
                        frame
                            .iter()
                            .map(|&sample| sample.to_sample::<f32>())
                            .sum::<f32>()
                            / channels as f32
                    },
                ))
            }
        };

        let dropped = frame_count - written;
        if dropped > 0 {
            transport
                .overrun_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        if transport.pause_requested.load(Ordering::Acquire) {
            transport.pause_acknowledged.store(true, Ordering::Release);
        }
    }

    /// Returns the preferred channel count for `device`.
    ///
    /// # Errors
    /// Returns an error if the device config cannot be queried.
    pub fn preferred_input_channel_count(
        device: &cpal::Device,
    ) -> Result<u16, Box<dyn std::error::Error>> {
        Ok(Self::get_preferred_config(device)?.channels())
    }

    fn get_preferred_config(
        device: &cpal::Device,
    ) -> Result<cpal::SupportedStreamConfig, Box<dyn std::error::Error>> {
        let default_config = device.default_input_config()?;
        let target_rate = default_config.sample_rate();

        let supported_configs = match device.supported_input_configs() {
            Ok(configs) => configs,
            Err(_) => return Ok(default_config),
        };
        let mut best_config: Option<cpal::SupportedStreamConfigRange> = None;

        for config_range in supported_configs {
            if config_range.min_sample_rate() <= target_rate
                && config_range.max_sample_rate() >= target_rate
            {
                let score = |fmt: cpal::SampleFormat| match fmt {
                    cpal::SampleFormat::F32 => 4,
                    cpal::SampleFormat::I16 => 3,
                    cpal::SampleFormat::I32 => 2,
                    _ => 1,
                };
                let replace = best_config.as_ref().is_none_or(|cur| {
                    score(config_range.sample_format()) > score(cur.sample_format())
                });
                if replace {
                    best_config = Some(config_range);
                }
            }
        }

        if let Some(config) = best_config {
            return Ok(config.with_sample_rate(target_rate));
        }
        Ok(default_config)
    }
}

fn usable_input_channel(selected: Option<usize>, channels: usize) -> Option<usize> {
    selected.filter(|&channel| channel < channels)
}

#[cfg(target_os = "windows")]
fn build_with_rdp_headroom<S, E: std::fmt::Display>(
    sample_rate: u32,
    mut build: impl FnMut(cpal::BufferSize) -> Result<S, E>,
) -> Result<S, E> {
    match build(cpal::BufferSize::Fixed(sample_rate / 2)) {
        Ok(stream) => Ok(stream),
        Err(error) => {
            log::warn!(
                "WASAPI rejected the 500 ms capture buffer ({error}); using the default buffer"
            );
            build(cpal::BufferSize::Default)
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn build_with_rdp_headroom<S, E: std::fmt::Display>(
    _sample_rate: u32,
    mut build: impl FnMut(cpal::BufferSize) -> Result<S, E>,
) -> Result<S, E> {
    build(cpal::BufferSize::Default)
}

const WASAPI_ERRORS: &[(u32, &str, &str)] = &[
    (
        0x8889_0004,
        "AUDCLNT_E_DEVICE_INVALIDATED",
        "the device was removed or disabled",
    ),
    (
        0x8889_000A,
        "AUDCLNT_E_DEVICE_IN_USE",
        "another application has exclusive use of the device",
    ),
    (
        0x8889_0010,
        "AUDCLNT_E_SERVICE_NOT_RUNNING",
        "the Windows Audio service is not running",
    ),
    (
        0x8889_0026,
        "AUDCLNT_E_RESOURCES_INVALIDATED",
        "the stream's resources were invalidated",
    ),
    (
        0x8007_0490,
        "ERROR_NOT_FOUND",
        "the audio endpoint is gone (the Windows Audio service restarted?)",
    ),
    (
        0x8007_0057,
        "E_INVALIDARG",
        "the device rejected the stream parameters",
    ),
];

fn wasapi_error(message: &str) -> Option<(u32, &'static str, &'static str)> {
    let normalized = message.to_lowercase();
    WASAPI_ERRORS.iter().copied().find(|(code, _, _)| {
        normalized.contains(&format!("0x{code:08x}"))
            || normalized.contains(&format!("os error {}", *code as i32))
    })
}

fn describe_audio_error(message: &str) -> String {
    match wasapi_error(message) {
        Some((_, name, meaning)) if !message.contains(name) => {
            format!("{message}: {meaning} ({name})")
        }
        _ => message.to_owned(),
    }
}

fn normalize_capture_open_error(error_message: String) -> String {
    if wasapi_error(&error_message).is_some_and(|(code, _, _)| code == 0x8889_000A) {
        return "Another application has exclusive control of the microphone. Close it, or turn off \"Allow applications to take exclusive control of this device\" in Windows Sound properties.".to_owned();
    }
    describe_audio_error(&error_message)
}

#[must_use]
pub fn is_microphone_access_denied(error_message: &str) -> bool {
    let normalized = error_message.to_lowercase();
    normalized.contains("access is denied")
        || normalized.contains("permission denied")
        || normalized.contains("0x80070005")
}

#[must_use]
pub fn is_no_input_device_error(error_message: &str) -> bool {
    let normalized = error_message.to_lowercase();
    normalized.contains("no input device found")
        || (normalized.contains("failed to fetch preferred config")
            && normalized.contains("coreaudio"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkDisposition {
    Capture,
    Discard,
}

struct CaptureProcessor {
    in_sample_rate: u32,
    in_sample_format: cpal::SampleFormat,
    vad: Option<ConsumerVadGate>,
    vad_controls: Arc<VadControls>,
    denoise_chain: Option<ConsumerDenoiserChain>,
    denoise_controls: Arc<DenoiseControls>,
    denoise_active: bool,
    pre_roll: PreRollRing,
    pre_roll_enabled: Arc<AtomicBool>,
    pre_roll_scratch: Vec<f32>,
    audio_cb: Option<AudioFrameCallback>,
    speech_cb: Option<SpeechActivityCallback>,
    vad_frame_cb: Option<VadFrameCallback>,
    analysis: Option<AnalysisSinkRef>,
    chunk_tap: Option<Arc<ChunkTap>>,
    stream_router: Option<Arc<StreamRouter>>,
    speech_clock: SpeechClock,
    meter: Arc<LiveMeterAtomics>,
    vad_pause: VadPause,
    silent_input: Arc<AtomicBool>,
    signal_seen: bool,
    zero_samples: u64,
    stream_running_at: Instant,
    frame_resampler: FrameResampler,
    max_drain_samples: usize,
    first_chunk_logged: bool,
    vad_policy: VadPolicy,
    capture_raw: bool,
    discard_audio: bool,
    raw_captured_samples: Vec<f32>,
    processed_samples: Vec<f32>,
    vad_errors: u64,
    awaiting_first_captured_chunk: Option<Instant>,
    capture_ready_tx: Option<mpsc::Sender<()>>,
    total_dropped_samples: u64,
    overrun_warning_logged: bool,
}

impl CaptureProcessor {
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_sample_rate: u32,
        in_sample_format: cpal::SampleFormat,
        vad: Option<ConsumerVadGate>,
        denoiser: Option<Box<dyn FrameDenoiser>>,
        vad_controls: Arc<VadControls>,
        denoise_controls: Arc<DenoiseControls>,
        pre_roll_enabled: Arc<AtomicBool>,
        audio_cb: Option<AudioFrameCallback>,
        speech_cb: Option<SpeechActivityCallback>,
        vad_frame_cb: Option<VadFrameCallback>,
        analysis: Option<AnalysisSinkRef>,
        chunk_tap: Option<Arc<ChunkTap>>,
        stream_router: Option<Arc<StreamRouter>>,
        speech_clock_total: Arc<AtomicU64>,
        silent_input: Arc<AtomicBool>,
        stream_running_at: Instant,
    ) -> Self {
        let frame_samples = vad
            .as_ref()
            .map_or(VAD_FRAME_SAMPLES, ConsumerVadGate::frame_samples);
        let frame_duration =
            Duration::from_secs_f64(frame_samples as f64 / f64::from(WHISPER_SAMPLE_RATE));
        let frame_ms = (frame_samples as u64 * 1000) / u64::from(WHISPER_SAMPLE_RATE);
        let speech_clock = SpeechClock::new(
            vad_controls.onset_frames(),
            u64::from(DEFAULT_SPEECH_PAUSE_HOLD_MS),
            frame_ms,
            speech_clock_total,
        );
        let frame_resampler = FrameResampler::new(
            in_sample_rate as usize,
            WHISPER_SAMPLE_RATE as usize,
            frame_duration,
        );
        let denoise_chain = denoiser.map(|d| {
            ConsumerDenoiserChain::new(
                d,
                in_sample_rate as usize,
                WHISPER_SAMPLE_RATE as usize,
                frame_duration,
            )
        });
        let max_drain_samples =
            ((u128::from(in_sample_rate) * MAX_DRAIN_CHUNK.as_millis()) / 1_000).max(1) as usize;
        let pre_roll =
            PreRollRing::new(in_sample_rate, Duration::from_secs(PRE_ROLL_SECONDS as u64));
        let pre_roll_cap = pre_roll.capacity();

        Self {
            in_sample_rate,
            in_sample_format,
            vad,
            vad_controls,
            denoise_chain,
            denoise_active: denoise_controls.is_enabled(),
            denoise_controls,
            pre_roll,
            pre_roll_enabled,
            pre_roll_scratch: Vec::with_capacity(pre_roll_cap),
            audio_cb,
            speech_cb,
            vad_frame_cb,
            analysis,
            chunk_tap,
            stream_router,
            speech_clock,
            meter: Arc::new(LiveMeterAtomics::new()),
            vad_pause: VadPause::default(),
            silent_input,
            signal_seen: false,
            zero_samples: 0,
            stream_running_at,
            frame_resampler,
            max_drain_samples,
            first_chunk_logged: false,
            vad_policy: VadPolicy::Offline,
            capture_raw: false,
            discard_audio: false,
            raw_captured_samples: Vec::new(),
            processed_samples: Vec::new(),
            vad_errors: 0,
            awaiting_first_captured_chunk: None,
            capture_ready_tx: None,
            total_dropped_samples: 0,
            overrun_warning_logged: false,
        }
    }

    fn begin_recording(
        &mut self,
        policy: VadPolicy,
        pause_hold_ms: u32,
        capture_raw: bool,
        discard_audio: bool,
        ready_tx: mpsc::Sender<()>,
    ) {
        // Armed only after the pre-roll replay below, which must not signal readiness.
        self.cancel_ready_signal();
        self.total_dropped_samples = 0;
        self.overrun_warning_logged = false;
        self.vad_policy = policy;
        self.capture_raw = capture_raw && !discard_audio;
        self.discard_audio = discard_audio;
        self.raw_captured_samples.clear();
        self.processed_samples.clear();
        self.vad_errors = 0;
        self.frame_resampler.reset();
        if let Some(chain) = &mut self.denoise_chain {
            chain.reset();
        }
        self.denoise_active = self.denoise_controls.is_enabled();
        self.speech_clock.reset(u64::from(pause_hold_ms));
        self.meter.reset();
        self.vad_pause.engaged = false;
        self.signal_seen = false;
        self.zero_samples = 0;
        self.silent_input.store(false, Ordering::Relaxed);
        if let Some(vad) = &mut self.vad {
            vad.reset();
        }

        // Replay opt-in 2-second pre-roll audio chronologically before live chunks arrive.
        if self.pre_roll_enabled.load(Ordering::Relaxed) && !self.pre_roll.is_empty() {
            self.pre_roll_scratch.clear();
            let count = self.pre_roll.drain_into(&mut self.pre_roll_scratch);
            if count > 0 {
                let mut replayed = std::mem::take(&mut self.pre_roll_scratch);
                self.process_raw_chunk(&replayed, ChunkDisposition::Capture);
                replayed.clear();
                self.pre_roll_scratch = replayed;
            }
        } else {
            self.pre_roll.clear();
        }

        self.awaiting_first_captured_chunk = Some(Instant::now());
        self.capture_ready_tx = Some(ready_tx);
    }

    fn cancel_ready_signal(&mut self) {
        self.capture_ready_tx = None;
        self.awaiting_first_captured_chunk = None;
    }

    fn drain(&mut self, consumer: &mut Consumer<f32>, disposition: ChunkDisposition) -> usize {
        let available = consumer.slots().min(self.max_drain_samples);
        if available == 0 {
            return 0;
        }
        let chunk = consumer
            .read_chunk(available)
            .expect("reported audio ring slots must be readable");
        let (first, second) = chunk.as_slices();
        if !first.is_empty() {
            self.process_raw_chunk(first, disposition);
        }
        if !second.is_empty() {
            self.process_raw_chunk(second, disposition);
        }
        chunk.commit_all();
        available
    }

    fn process_raw_chunk(&mut self, raw: &[f32], disposition: ChunkDisposition) {
        if !self.first_chunk_logged {
            self.first_chunk_logged = true;
            log::debug!(
                "first audio samples arrived {:?} after stream start",
                self.stream_running_at.elapsed()
            );
        }

        if disposition == ChunkDisposition::Discard {
            // The app's own voice must not be replayed into the next recording either.
            if self.vad_pause.is_requested() {
                self.pre_roll.clear();
            } else if self.pre_roll_enabled.load(Ordering::Relaxed) {
                self.pre_roll.push(raw);
            } else if !self.pre_roll.is_empty() {
                self.pre_roll.clear();
            }
            return;
        }

        if !self.signal_seen {
            if raw.iter().any(|&sample| sample != 0.0) {
                self.signal_seen = true;
                self.silent_input.store(false, Ordering::Relaxed);
            } else {
                self.zero_samples += raw.len() as u64;
                if self.zero_samples >= u64::from(self.in_sample_rate) * SILENT_INPUT_MIN_SECS {
                    self.silent_input.store(true, Ordering::Relaxed);
                }
            }
        }

        if self.capture_raw {
            self.raw_captured_samples.extend_from_slice(raw);
        }

        if let Some(sink) = &self.analysis
            && sink.wants_native()
        {
            sink.push(raw, self.in_sample_rate);
        }

        let denoise_on = self.denoise_controls.is_enabled();
        if self.denoise_controls.take_reset() || denoise_on != self.denoise_active {
            self.frame_resampler.reset();
            if let Some(chain) = &mut self.denoise_chain {
                chain.reset();
            }
            self.denoise_active = denoise_on;
        }

        let vad_policy = self.vad_policy;
        let vad = &mut self.vad;
        let vad_controls = &self.vad_controls;
        let audio_cb = &self.audio_cb;
        let speech_cb = &self.speech_cb;
        let vad_frame_cb = &self.vad_frame_cb;
        let speech_clock = &mut self.speech_clock;
        let meter = &*self.meter;
        let vad_pause = &mut self.vad_pause;
        let vad_errors = &mut self.vad_errors;
        let processed_samples = &mut self.processed_samples;
        let analysis = &self.analysis;
        let chunk_tap = self.chunk_tap.as_deref();
        let stream_router = self.stream_router.as_deref();
        let keep_audio = !self.discard_audio;

        let mut on_frame = |frame: &[f32]| {
            if let Some(sink) = analysis
                && sink.wants_processed()
            {
                sink.push(frame, WHISPER_SAMPLE_RATE);
            }
            route_frame(
                frame,
                vad_policy,
                vad,
                vad_controls,
                audio_cb,
                speech_clock,
                speech_cb,
                vad_frame_cb,
                meter,
                vad_pause,
                vad_errors,
                keep_audio,
                processed_samples,
                chunk_tap,
                stream_router,
            );
        };

        match (denoise_on, self.denoise_chain.as_mut()) {
            (true, Some(chain)) => {
                let strength = self.denoise_controls.strength();
                chain.push(
                    raw,
                    strength,
                    |denoised, rate| {
                        if let Some(sink) = analysis
                            && sink.wants_denoised()
                        {
                            sink.push(denoised, rate);
                        }
                    },
                    &mut on_frame,
                );
            }
            _ => {
                if let Some(sink) = analysis
                    && sink.wants_denoised()
                {
                    sink.push(raw, self.in_sample_rate);
                }
                self.frame_resampler.push(raw, &mut on_frame);
            }
        }

        if let Some(started) = self.awaiting_first_captured_chunk.take() {
            log::debug!(
                "first captured chunk processed {:?} after start",
                started.elapsed()
            );
        }
        if let Some(ready_tx) = self.capture_ready_tx.take() {
            let _ = ready_tx.send(());
        }
    }

    fn observe_overrun(&mut self, samples: u64) {
        if samples == 0 {
            return;
        }
        self.total_dropped_samples = self.total_dropped_samples.saturating_add(samples);
        if !self.overrun_warning_logged {
            self.overrun_warning_logged = true;
            log::warn!("Microphone capture ring dropped {samples} samples");
        }
    }

    fn finish_recording(&mut self) -> RecordedAudio {
        let vad_policy = self.vad_policy;
        let vad = &mut self.vad;
        let vad_controls = &self.vad_controls;
        let audio_cb = &self.audio_cb;
        let speech_cb = &self.speech_cb;
        let vad_frame_cb = &self.vad_frame_cb;
        let speech_clock = &mut self.speech_clock;
        let meter = &*self.meter;
        let vad_pause = &mut self.vad_pause;
        let vad_errors = &mut self.vad_errors;
        let processed_samples = &mut self.processed_samples;
        let chunk_tap = self.chunk_tap.as_deref();
        let stream_router = self.stream_router.as_deref();
        let keep_audio = !self.discard_audio;

        let mut on_frame = |frame: &[f32]| {
            route_frame(
                frame,
                vad_policy,
                vad,
                vad_controls,
                audio_cb,
                speech_clock,
                speech_cb,
                vad_frame_cb,
                meter,
                vad_pause,
                vad_errors,
                keep_audio,
                processed_samples,
                chunk_tap,
                stream_router,
            );
        };

        match (self.denoise_active, self.denoise_chain.as_mut()) {
            (true, Some(chain)) => {
                let strength = self.denoise_controls.strength();
                chain.finish(strength, |_, _| {}, &mut on_frame);
            }
            _ => self.frame_resampler.finish(&mut on_frame),
        }
        self.meter.clear_levels();

        RecordedAudio {
            stt_samples: std::mem::take(&mut self.processed_samples),
            raw_samples: std::mem::take(&mut self.raw_captured_samples),
            native_sample_rate: self.in_sample_rate,
            native_sample_format: self.in_sample_format,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn route_frame(
    samples: &[f32],
    vad_policy: VadPolicy,
    vad: &mut Option<ConsumerVadGate>,
    vad_controls: &VadControls,
    audio_cb: &Option<AudioFrameCallback>,
    speech_clock: &mut SpeechClock,
    speech_cb: &Option<SpeechActivityCallback>,
    vad_frame_cb: &Option<VadFrameCallback>,
    meter: &LiveMeterAtomics,
    vad_pause: &mut VadPause,
    vad_errors: &mut u64,
    keep_audio: bool,
    out_buf: &mut Vec<f32>,
    chunk_tap: Option<&ChunkTap>,
    stream_router: Option<&StreamRouter>,
) {
    let mut kept_samples = 0_usize;
    let mut emit = |buf: &[f32]| {
        kept_samples += buf.len();
        if keep_audio {
            out_buf.extend_from_slice(buf);
            if let Some(tap) = chunk_tap
                && tap.is_active()
            {
                tap.push(buf);
            }
        }
        if let Some(router) = stream_router {
            router.feed(buf);
        }
        if let Some(cb) = audio_cb {
            cb(buf);
        }
    };

    let mut score = None;
    let (paused, pause_began) = vad_pause.poll();
    let voiced = if paused {
        // Neither the pre-roll nor a hangover may carry across the pause.
        if pause_began && let Some(gate) = vad.as_mut() {
            gate.reset();
        }
        false
    } else if vad_policy == VadPolicy::Disabled || !vad_controls.is_enabled() {
        emit(samples);
        true
    } else if let Some(gate) = vad.as_mut() {
        match gate.process_frame(samples, vad_controls, vad_policy) {
            Ok(kept_audio) => {
                if let Some(buf) = kept_audio {
                    emit(buf);
                }
                score = gate.last_frame_score();
                gate.last_frame_voiced()
            }
            Err(err) => {
                if *vad_errors == 0 {
                    log::error!("VAD failed on a frame; passing through unfiltered: {err}");
                }
                *vad_errors += 1;
                emit(samples);
                // The audio is kept, so it must also count as speech: the caller skips a
                // recording whose speech clock stays at zero.
                true
            }
        }
    } else {
        emit(samples);
        true
    };

    if let Some(activity) = speech_clock.tick(voiced)
        && let Some(cb) = speech_cb
    {
        cb(activity);
    }

    let kept = kept_samples > 0;
    meter.record_frame(
        samples,
        kept_samples,
        score.unwrap_or(0.0),
        !paused && speech_clock.snapshot().speaking,
    );

    if let Some(cb) = vad_frame_cb {
        let level = samples.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        cb(VadFrameReport {
            score,
            voiced,
            kept,
            level: level.min(1.0),
        });
    }
}

fn run_consumer(
    mut processor: CaptureProcessor,
    mut sample_consumer: Consumer<f32>,
    cmd_rx: mpsc::Receiver<Cmd>,
    transport: Arc<CaptureTransportState>,
    stream_error: Arc<AtomicBool>,
) {
    let mut recording = false;
    let mut stream_error_logged = false;

    loop {
        let mut command = if sample_consumer.slots() > 0 {
            match cmd_rx.try_recv() {
                Ok(command) => Some(command),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        } else {
            match cmd_rx.recv_timeout(CONSUMER_POLL_INTERVAL) {
                Ok(command) => Some(command),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        };

        loop {
            if let Some(cmd) = command.take() {
                match cmd {
                    Cmd::Start {
                        vad_policy,
                        pause_hold_ms,
                        capture_raw,
                        discard_audio,
                        sent_at,
                        ready_tx,
                    } => {
                        log::debug!("Cmd::Start processed {:?} after send", sent_at.elapsed());
                        transport.overrun_samples.store(0, Ordering::Release);
                        processor.begin_recording(
                            vad_policy,
                            pause_hold_ms,
                            capture_raw,
                            discard_audio,
                            ready_tx,
                        );
                        recording = true;
                    }
                    Cmd::Stop(reply_tx) => {
                        processor
                            .observe_overrun(transport.overrun_samples.swap(0, Ordering::AcqRel));
                        recording = false;
                        processor.cancel_ready_signal();

                        transport.pause_acknowledged.store(false, Ordering::Relaxed);
                        transport.pause_requested.store(true, Ordering::Release);
                        let pause_started = Instant::now();
                        while !transport.pause_acknowledged.load(Ordering::Acquire)
                            && pause_started.elapsed() < PAUSE_ACK_TIMEOUT
                        {
                            let drained =
                                processor.drain(&mut sample_consumer, ChunkDisposition::Capture);
                            if drained == 0 {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }

                        let pause_timed_out = !transport.pause_acknowledged.load(Ordering::Acquire);
                        if pause_timed_out {
                            log::warn!("Timed out waiting for microphone callback to pause");
                            stream_error.store(true, Ordering::Release);
                        }

                        while processor.drain(&mut sample_consumer, ChunkDisposition::Capture) > 0 {
                        }

                        processor
                            .observe_overrun(transport.overrun_samples.swap(0, Ordering::AcqRel));
                        let recorded = processor.finish_recording();
                        if !pause_timed_out {
                            transport.pause_acknowledged.store(false, Ordering::Relaxed);
                            transport.pause_requested.store(false, Ordering::Release);
                        }
                        let _ = reply_tx.send(recorded);

                        if pause_timed_out {
                            return;
                        }
                    }
                    Cmd::Shutdown => {
                        transport.pause_requested.store(true, Ordering::Release);
                        return;
                    }
                }
            }

            command = match cmd_rx.try_recv() {
                Ok(command) => Some(command),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            };
        }

        let disposition = if recording {
            ChunkDisposition::Capture
        } else {
            ChunkDisposition::Discard
        };
        processor.drain(&mut sample_consumer, disposition);

        let overrun_samples = transport.overrun_samples.swap(0, Ordering::AcqRel);
        if recording {
            processor.observe_overrun(overrun_samples);
        }

        if stream_error.load(Ordering::Acquire) && !stream_error_logged {
            let detail = transport
                .stream_error_detail
                .lock()
                .ok()
                .and_then(|detail| detail.clone())
                .unwrap_or_else(|| "no details".to_owned());
            log::error!("Microphone backend reported a stream error: {detail}");
            stream_error_logged = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use fs_core::traits::VadDecision;

    use super::*;

    struct EnergyVad {
        frame_samples: usize,
    }

    impl FrameVad for EnergyVad {
        fn sample_rate(&self) -> u32 {
            WHISPER_SAMPLE_RATE
        }

        fn frame_samples(&self) -> usize {
            self.frame_samples
        }

        fn process_frame(&mut self, frame: &[f32]) -> fs_core::Result<VadDecision> {
            let peak = frame.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
            let probability = peak.clamp(0.0, 1.0);
            Ok(VadDecision {
                is_speech: probability >= 0.5,
                probability,
            })
        }

        fn reset(&mut self) {}
    }

    #[test]
    fn stream_router_fans_out_and_flags_overflow_without_blocking() {
        let router = StreamRouter::new(512);
        assert!(!router.has_active_slots());
        let mut rx0 = router.open(0).expect("slot 0");
        let rx1 = router.open(1).expect("slot 1");
        assert!(router.has_active_slots());

        let frame = vec![0.25_f32; 256];
        router.feed(&frame);
        router.feed(&frame);
        // Third feed overflows the 512-sample ring on both slots.
        router.feed(&frame);

        assert!(rx0.overflowed());
        assert_eq!(rx0.dropped_samples(), 256);
        assert!(rx1.take_overflowed());
        assert!(!rx1.overflowed());

        let mut drained = Vec::new();
        assert_eq!(rx0.drain_into(&mut drained, 1024), 512);
        assert_eq!(drained.len(), 512);

        router.close(0);
        assert!(rx0.is_closed());
        assert!(router.has_active_slots());
        router.close(1);
        assert!(!router.has_active_slots());
    }

    #[test]
    fn chunk_tap_is_non_blocking_token_gated_and_reusable() {
        let tap = ChunkTap::with_capacity(512);
        let tok1 = tap.begin();
        assert!(tap.is_active());
        assert!(tap.is_current(tok1));

        tap.push(&[1.0, 2.0, 3.0]);
        let mut out = Vec::new();
        assert_eq!(tap.take_into(tok1, &mut out), 3);
        assert_eq!(out, vec![1.0, 2.0, 3.0]);
        assert_eq!(tap.pushed_samples(), 3);

        // New session supersedes old token.
        let tok2 = tap.begin();
        assert!(!tap.is_current(tok1));
        assert!(tap.is_current(tok2));
        tap.push(&[9.0, 8.0]);
        tap.end(tok1); // stale release must be ignored
        assert!(tap.is_active());
        assert!(tap.is_current(tok2));
        out.clear();
        assert_eq!(
            tap.take_into(tok1, &mut out),
            0,
            "stale token takes nothing"
        );
        assert_eq!(tap.take_into(tok2, &mut out), 2);
        assert_eq!(out, vec![9.0, 8.0]);
        tap.end(tok2);
        assert!(!tap.is_active());
    }

    #[test]
    fn pre_roll_ring_keeps_newest_window_in_chronological_order() {
        let mut ring = PreRollRing::with_capacity(6);
        ring.push(&[1.0, 2.0, 3.0, 4.0]);
        ring.push(&[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(ring.len(), 6);
        let mut drained = Vec::new();
        assert_eq!(ring.drain_into(&mut drained), 6);
        assert_eq!(drained, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert!(ring.is_empty());
    }

    #[test]
    fn consumer_vad_gate_respects_atomic_threshold_and_onset_debounce() {
        let controls = VadControls::new(0.6);
        controls.set_onset_frames(2);
        controls.set_prefill_ms(32);
        controls.set_hangover_ms(32, 64);

        let mut gate = ConsumerVadGate::new(Box::new(EnergyVad { frame_samples: 256 }));
        let quiet = vec![0.2_f32; 256];
        let speech = vec![0.8_f32; 256];

        assert!(
            gate.process_frame(&quiet, &controls, VadPolicy::Offline)
                .unwrap()
                .is_none()
        );
        // First voiced frame: onset_counter == 1 < 2 -> buffered, not yet emitted.
        assert!(
            gate.process_frame(&speech, &controls, VadPolicy::Offline)
                .unwrap()
                .is_none()
        );
        // Second voiced frame crosses onset -> flushes prefill (2 frames = 512 samples).
        let emitted = gate
            .process_frame(&speech, &controls, VadPolicy::Offline)
            .unwrap()
            .expect("onset triggered");
        assert_eq!(emitted.len(), 512);
        assert!(gate.last_frame_voiced());

        // Raising the threshold so the exit edge (0.82) is above 0.8 flips frames to unvoiced.
        controls.set_threshold(0.97);
        let _ = gate
            .process_frame(&speech, &controls, VadPolicy::Offline)
            .unwrap();
        assert!(!gate.last_frame_voiced());
    }

    #[test]
    fn stream_router_reopen_closes_the_previous_session_only() {
        let router = StreamRouter::new(256);
        let mut old = router.open(0).expect("slot 0");
        router.feed(&[0.5_f32; 512]);
        assert_eq!(old.dropped_samples(), 256);

        let mut new = router.open(0).expect("slot 0 again");
        assert!(old.is_closed());
        assert!(!new.is_closed());
        assert!(!new.overflowed());
        assert_eq!(new.dropped_samples(), 0);

        router.feed(&[0.25_f32; 128]);
        let mut drained = Vec::new();
        assert_eq!(old.drain_into(&mut drained, 1024), 256);
        assert_eq!(new.drain_into(&mut drained, 1024), 128);
        router.close(0);
        assert!(new.is_closed());
    }

    #[test]
    fn default_stream_ring_holds_the_whole_model_load_wait() {
        assert_eq!(STREAM_SLOT_RING_CAPACITY, 1_920_000);
    }

    #[test]
    fn consumer_vad_gate_without_prefill_emits_only_the_onset_frames() {
        let controls = VadControls::new(0.5);
        controls.set_onset_frames(2);
        controls.set_prefill_ms(0);
        let mut gate = ConsumerVadGate::new(Box::new(EnergyVad { frame_samples: 256 }));
        let quiet = vec![0.2_f32; 256];
        let speech = vec![0.8_f32; 256];

        for _ in 0..20 {
            assert!(
                gate.process_frame(&quiet, &controls, VadPolicy::Offline)
                    .unwrap()
                    .is_none()
            );
        }
        assert!(
            gate.process_frame(&speech, &controls, VadPolicy::Offline)
                .unwrap()
                .is_none()
        );
        let emitted = gate
            .process_frame(&speech, &controls, VadPolicy::Offline)
            .unwrap()
            .expect("onset triggered");
        assert_eq!(emitted.len(), 512);
        assert!(emitted.iter().all(|&s| s == 0.8));
    }

    #[test]
    fn toggling_vad_discards_the_buffered_pre_roll() {
        let controls = VadControls::new(0.5);
        controls.set_onset_frames(2);
        let mut gate = ConsumerVadGate::new(Box::new(EnergyVad { frame_samples: 256 }));
        let quiet = vec![0.2_f32; 256];
        let speech = vec![0.8_f32; 256];

        for _ in 0..10 {
            let _ = gate
                .process_frame(&quiet, &controls, VadPolicy::Offline)
                .unwrap();
        }
        controls.set_enabled(false);
        controls.set_enabled(true);

        let _ = gate
            .process_frame(&speech, &controls, VadPolicy::Offline)
            .unwrap();
        let emitted = gate
            .process_frame(&speech, &controls, VadPolicy::Offline)
            .unwrap()
            .expect("onset triggered");
        assert_eq!(emitted.len(), 512);
    }

    struct FailingVad;

    impl FrameVad for FailingVad {
        fn sample_rate(&self) -> u32 {
            WHISPER_SAMPLE_RATE
        }

        fn frame_samples(&self) -> usize {
            VAD_FRAME_SAMPLES
        }

        fn process_frame(&mut self, _frame: &[f32]) -> fs_core::Result<VadDecision> {
            Err(fs_core::FsError::new("audio.vad_test", "vad failure"))
        }

        fn reset(&mut self) {}
    }

    fn test_processor(vad: Option<ConsumerVadGate>, pre_roll: bool) -> CaptureProcessor {
        CaptureProcessor::new(
            WHISPER_SAMPLE_RATE,
            cpal::SampleFormat::F32,
            vad,
            None,
            Arc::new(VadControls::default()),
            Arc::new(DenoiseControls::default()),
            Arc::new(AtomicBool::new(pre_roll)),
            None,
            None,
            None,
            None,
            None,
            None,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            Instant::now(),
        )
    }

    #[test]
    fn pre_roll_replay_does_not_signal_capture_ready() {
        let mut processor = test_processor(None, true);
        processor.process_raw_chunk(&[0.1_f32; 1024], ChunkDisposition::Discard);

        let (ready_tx, ready_rx) = mpsc::channel();
        processor.begin_recording(VadPolicy::Disabled, 500, false, false, ready_tx);
        assert_eq!(ready_rx.try_recv(), Err(mpsc::TryRecvError::Empty));

        processor.process_raw_chunk(&[0.1_f32; 256], ChunkDisposition::Capture);
        assert_eq!(ready_rx.try_recv(), Ok(()));
        assert_eq!(processor.finish_recording().stt_samples.len(), 1280);
    }

    #[test]
    fn a_failing_vad_keeps_the_audio_and_advances_the_speech_clock() {
        let gate = ConsumerVadGate::new(Box::new(FailingVad));
        let mut processor = test_processor(Some(gate), false);
        let (ready_tx, _ready_rx) = mpsc::channel();
        processor.begin_recording(VadPolicy::Offline, 500, false, false, ready_tx);

        let frames = 32;
        processor.process_raw_chunk(
            &vec![0.5_f32; frames * VAD_FRAME_SAMPLES],
            ChunkDisposition::Capture,
        );
        assert_eq!(processor.speech_clock.snapshot().speech_ms, 512);
        assert_eq!(
            processor.finish_recording().stt_samples.len(),
            frames * VAD_FRAME_SAMPLES
        );
    }

    #[test]
    fn an_external_pause_keeps_the_apps_own_voice_out_of_the_recording() {
        let speaking = Arc::new(AtomicBool::new(false));
        let mut processor = test_processor(None, true);
        let flag = Arc::clone(&speaking);
        processor.vad_pause.check = Some(Arc::new(move || flag.load(Ordering::Relaxed)));

        // Idle pre-roll captured while the app speaks is thrown away.
        processor.process_raw_chunk(&[0.1_f32; 512], ChunkDisposition::Discard);
        speaking.store(true, Ordering::Relaxed);
        processor.process_raw_chunk(&[0.1_f32; 512], ChunkDisposition::Discard);
        speaking.store(false, Ordering::Relaxed);

        let (ready_tx, _ready_rx) = mpsc::channel();
        processor.begin_recording(VadPolicy::Disabled, 500, false, false, ready_tx);
        processor.process_raw_chunk(&[0.5_f32; 256], ChunkDisposition::Capture);
        speaking.store(true, Ordering::Relaxed);
        processor.process_raw_chunk(&[0.5_f32; 512], ChunkDisposition::Capture);
        let paused = processor.meter.snapshot();
        assert_eq!((paused.kept_ms, paused.dropped_ms), (16, 32));
        assert_eq!((paused.peak, paused.is_speaking), (0.5, false));

        speaking.store(false, Ordering::Relaxed);
        processor.process_raw_chunk(&[0.5_f32; 256], ChunkDisposition::Capture);
        assert_eq!(processor.finish_recording().stt_samples.len(), 512);
        assert_eq!(processor.meter.snapshot().peak, 0.0);
    }

    #[test]
    fn speech_clock_bridges_short_gaps_and_stops_on_long_pause() {
        let published = Arc::new(AtomicU64::new(0));
        let mut clock = SpeechClock::new(2, 64, 16, Arc::clone(&published));

        // 2 voiced frames -> onset reached (32 ms).
        assert_eq!(clock.tick(true), None);
        let act = clock.tick(true).expect("speaking");
        assert!(act.speaking);
        assert_eq!(act.speech_ms, 32);

        // 2 unvoiced frames (32 ms < 64 ms hold) -> still speaking, bridged on resume.
        assert_eq!(clock.tick(false), None);
        assert_eq!(clock.tick(false), None);
        assert!(clock.snapshot().speaking);
        let _ = clock.tick(true);
        assert_eq!(clock.snapshot().speech_ms, 80);
        assert_eq!(published.load(Ordering::Relaxed), 80);

        // 4 unvoiced frames (64 ms == hold) -> pause ends speech without billing gap.
        for _ in 0..3 {
            let _ = clock.tick(false);
        }
        let paused = clock.tick(false).expect("paused");
        assert!(!paused.speaking);
        assert_eq!(paused.speech_ms, 80);
    }
}
