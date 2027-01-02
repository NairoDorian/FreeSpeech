//! Pure-Rust audio output: feedback chimes, the History WAV player and live TTS PCM.
//!
//! Nothing here runs while nothing plays. Every playback gets a short-lived thread that opens a
//! `cpal` stream on a concrete endpoint with the device's own buffer size, supervises it and exits.
//! The stream callback converts sample rate (linear interpolation), channel layout and sample type
//! on the fly from a shared clip: it allocates nothing and takes no lock.
//!
//! The functions that open a stream ([`play_pcm_blocking`], [`AudioPlayer::play_wav_file`]) block
//! their caller, so run them off the UI thread.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use serde::{Deserialize, Serialize};

use crate::device;

const MARIMBA_START: &[u8] = include_bytes!("../assets/sounds/marimba_start.wav");
const MARIMBA_STOP: &[u8] = include_bytes!("../assets/sounds/marimba_stop.wav");
const POP_START: &[u8] = include_bytes!("../assets/sounds/pop_start.wav");
const POP_STOP: &[u8] = include_bytes!("../assets/sounds/pop_stop.wav");

/// How often a playback thread checks its stream.
const PLAY_POLL: Duration = Duration::from_millis(10);
/// The same while paused, when there is nothing to watch but the controls.
const PAUSED_POLL: Duration = Duration::from_millis(50);
/// A running stream that stops asking for audio this long is treated as dead.
const STALL_TIMEOUT: Duration = Duration::from_secs(5);
/// How long [`AudioPlayer::play_wav_file`] waits for the output device to open.
const OPEN_TIMEOUT: Duration = Duration::from_secs(10);
/// Silence rendered after the last sample, so the device has played it before the stream closes:
/// one fifth of a second.
const TAIL_DIVISOR: u32 = 5;
const NO_SEEK: u64 = u64::MAX;

/* ───────────────────────── Public types ───────────────────────── */

/// Which pair of feedback sounds to play.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChimeTheme {
    #[default]
    Marimba,
    Pop,
    /// The user's `custom_start.wav` / `custom_stop.wav`.
    Custom,
}

/// Which end of a recording a chime marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChimeCue {
    Start,
    Stop,
}

impl ChimeCue {
    fn custom_file_name(self) -> &'static str {
        match self {
            Self::Start => "custom_start.wav",
            Self::Stop => "custom_stop.wav",
        }
    }
}

/// The WAV bytes built into the app for `theme` and `cue`; `None` for [`ChimeTheme::Custom`].
#[must_use]
pub fn embedded_chime(theme: ChimeTheme, cue: ChimeCue) -> Option<&'static [u8]> {
    match (theme, cue) {
        (ChimeTheme::Marimba, ChimeCue::Start) => Some(MARIMBA_START),
        (ChimeTheme::Marimba, ChimeCue::Stop) => Some(MARIMBA_STOP),
        (ChimeTheme::Pop, ChimeCue::Start) => Some(POP_START),
        (ChimeTheme::Pop, ChimeCue::Stop) => Some(POP_STOP),
        (ChimeTheme::Custom, _) => None,
    }
}

/// An output endpoint, as a settings list shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub index: String,
    pub id: Option<String>,
    pub name: String,
    pub is_default: bool,
}

/// Lists the output endpoints. [`device::list_output_devices`] gives the same list with the `cpal`
/// handles.
///
/// # Errors
/// Returns an error if the audio backend fails to enumerate output devices.
pub fn list_output_devices() -> Result<Vec<AudioDeviceInfo>> {
    let devices = device::list_output_devices()
        .map_err(|e| anyhow!("Could not list the audio output devices: {e}"))?;
    Ok(devices
        .into_iter()
        .map(|d| AudioDeviceInfo {
            index: d.index,
            id: d.id,
            name: d.name,
            is_default: d.is_default,
        })
        .collect())
}

/// Where the History player stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaybackProgress {
    /// Sound is coming out: a file is loaded and neither paused, stopped nor finished.
    pub is_playing: bool,
    pub is_paused: bool,
    pub position_ms: u64,
    pub duration_ms: u64,
    /// Number of the [`AudioPlayer::play_wav_file`] call this describes, starting at 1; 0 before
    /// the first one.
    pub source_id: u64,
}

/* ───────────────────────── Decoded PCM ───────────────────────── */

#[derive(Clone, Debug)]
struct PcmClip {
    samples: Arc<[f32]>,
    sample_rate: u32,
    channels: usize,
}

impl PcmClip {
    /// `samples` are interleaved; a trailing partial frame is ignored.
    fn new(samples: impl Into<Arc<[f32]>>, sample_rate: u32, channels: u16) -> Result<Self> {
        if sample_rate == 0 || channels == 0 {
            bail!("Invalid PCM format: {sample_rate} Hz with {channels} channels");
        }
        Ok(Self {
            samples: samples.into(),
            sample_rate,
            channels: usize::from(channels),
        })
    }

    fn frames(&self) -> usize {
        self.samples.len() / self.channels
    }

    fn duration_ms(&self) -> u32 {
        frames_to_ms(self.frames() as u64, self.sample_rate)
    }
}

fn frames_to_ms(frames: u64, sample_rate: u32) -> u32 {
    let ms = frames.saturating_mul(1000) / u64::from(sample_rate.max(1));
    u32::try_from(ms).unwrap_or(u32::MAX)
}

/// Decodes a whole WAV, keeping its rate and channel layout.
fn decode_wav<R: Read>(reader: hound::WavReader<R>) -> Result<PcmClip> {
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<Result<Vec<f32>, _>>()?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if !(1..=32).contains(&bits) {
                bail!("Unsupported bits per sample in WAV: {bits}");
            }
            let scale = 1.0 / (1_u64 << (bits - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<Vec<f32>, _>>()?
        }
    };
    PcmClip::new(samples, spec.sample_rate, spec.channels)
}

fn open_wav(path: &Path) -> Result<PcmClip> {
    let reader = hound::WavReader::open(path)
        .with_context(|| format!("Could not open the WAV file {}", path.display()))?;
    decode_wav(reader).with_context(|| format!("Could not decode {}", path.display()))
}

fn load_chime(theme: ChimeTheme, cue: ChimeCue, custom_dir: Option<&Path>) -> Result<PcmClip> {
    match embedded_chime(theme, cue) {
        Some(bytes) => decode_wav(hound::WavReader::new(bytes)?),
        None => {
            let dir = custom_dir.context("The custom sound theme has no folder to read from")?;
            open_wav(&dir.join(cue.custom_file_name()))
        }
    }
}

/* ───────────────────────── Lock-free transport and progress ───────────────────────── */

/// What one playback's owner, thread and stream callback tell each other.
#[derive(Debug)]
struct Transport {
    cancel: AtomicBool,
    paused: AtomicBool,
    /// Source frame to jump to, or [`NO_SEEK`].
    seek_frame: AtomicU64,
    /// The clip and its tail have been rendered, or the playback was cancelled.
    finished: AtomicBool,
    failed: AtomicBool,
    callbacks: AtomicU64,
}

impl Default for Transport {
    fn default() -> Self {
        Self {
            cancel: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            seek_frame: AtomicU64::new(NO_SEEK),
            finished: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            callbacks: AtomicU64::new(0),
        }
    }
}

const ACTIVE: u32 = 1;
const PAUSED: u32 = 2;

const fn pack(id: u32, value: u32) -> u64 {
    ((id as u64) << 32) | value as u64
}

const fn unpack(word: u64) -> (u32, u32) {
    ((word >> 32) as u32, word as u32)
}

/// Rewrites the value half of `word` only while it still belongs to playback `id`, so a replaced
/// playback cannot write over its successor.
fn update_if_owner(word: &AtomicU64, id: u32, change: impl Fn(u32) -> u32) {
    let mut current = word.load(Ordering::Acquire);
    loop {
        let (owner, value) = unpack(current);
        if owner != id {
            return;
        }
        match word.compare_exchange_weak(
            current,
            pack(id, change(value)),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return,
            Err(actual) => current = actual,
        }
    }
}

/// The History player's state. Each word carries its playback's id in the upper half.
#[derive(Debug, Default)]
struct Progress {
    status: AtomicU64,
    position: AtomicU64,
    duration: AtomicU64,
}

impl Progress {
    fn begin(&self, id: u32, duration_ms: u32) {
        self.position.store(pack(id, 0), Ordering::Release);
        self.duration
            .store(pack(id, duration_ms), Ordering::Release);
        self.status.store(pack(id, ACTIVE), Ordering::Release);
    }

    fn set_position(&self, id: u32, position_ms: u32) {
        update_if_owner(&self.position, id, |_| position_ms);
    }

    fn set_paused(&self, id: u32, paused: bool) {
        update_if_owner(&self.status, id, |status| {
            if status & ACTIVE == 0 {
                status
            } else if paused {
                status | PAUSED
            } else {
                status & !PAUSED
            }
        });
    }

    fn end(&self, id: u32, position_ms: Option<u32>) {
        update_if_owner(&self.status, id, |_| 0);
        if let Some(position_ms) = position_ms {
            self.set_position(id, position_ms);
        }
    }

    fn is_active(&self, id: u32) -> bool {
        let (owner, status) = unpack(self.status.load(Ordering::Acquire));
        owner == id && status & ACTIVE != 0
    }

    fn snapshot(&self) -> PlaybackProgress {
        let (id, status) = unpack(self.status.load(Ordering::Acquire));
        let value_of = |word: &AtomicU64| {
            let (owner, value) = unpack(word.load(Ordering::Acquire));
            if owner == id { u64::from(value) } else { 0 }
        };
        let active = status & ACTIVE != 0;
        let paused = status & PAUSED != 0;
        PlaybackProgress {
            is_playing: active && !paused,
            is_paused: active && paused,
            position_ms: value_of(&self.position),
            duration_ms: value_of(&self.duration),
            source_id: u64::from(id),
        }
    }
}

/* ───────────────────────── Renderer (stream callback body) ───────────────────────── */

struct Renderer {
    clip: PcmClip,
    transport: Arc<Transport>,
    progress: Option<(Arc<Progress>, u32)>,
    out_channels: usize,
    /// Source frames per output frame.
    step: f64,
    /// Position in source frames.
    cursor: f64,
    gain: f32,
    tail_frames: u64,
    tail_target: u64,
}

impl Renderer {
    fn new(
        clip: PcmClip,
        transport: Arc<Transport>,
        progress: Option<(Arc<Progress>, u32)>,
        out_rate: u32,
        out_channels: u16,
        volume: f32,
    ) -> Self {
        let step = f64::from(clip.sample_rate) / f64::from(out_rate.max(1));
        Self {
            clip,
            transport,
            progress,
            out_channels: usize::from(out_channels.max(1)),
            step,
            cursor: 0.0,
            gain: if volume.is_finite() {
                volume.clamp(0.0, 1.0)
            } else {
                1.0
            },
            tail_frames: 0,
            tail_target: u64::from(out_rate / TAIL_DIVISOR),
        }
    }

    /// The interpolated value of output `channel` between source frames `index` and `next`.
    fn value(&self, channel: usize, index: usize, next: usize, fraction: f32) -> f32 {
        let source = self.clip.channels;
        let at = |c: usize| {
            let a = self.clip.samples[index * source + c];
            if fraction == 0.0 || index == next {
                a
            } else {
                let b = self.clip.samples[next * source + c];
                a + (b - a) * fraction
            }
        };
        if source == 1 {
            at(0)
        } else if self.out_channels == 1 {
            (0..source).map(at).sum::<f32>() / source as f32
        } else if channel < source {
            at(channel)
        } else {
            0.0
        }
    }

    /// Fills one interleaved output buffer. Wait-free and allocation-free.
    fn render<T: Sample + FromSample<f32>>(&mut self, out: &mut [T]) {
        self.transport.callbacks.fetch_add(1, Ordering::Release);
        let silence = T::from_sample(0.0_f32);

        if self.transport.cancel.load(Ordering::Acquire) {
            out.fill(silence);
            self.transport.finished.store(true, Ordering::Release);
            return;
        }
        let frames = self.clip.frames();
        let seek = self.transport.seek_frame.swap(NO_SEEK, Ordering::AcqRel);
        if seek != NO_SEEK {
            self.cursor = seek.min(frames as u64) as f64;
            self.tail_frames = 0;
        }
        if self.transport.paused.load(Ordering::Acquire) {
            out.fill(silence);
            return;
        }

        for frame in out.chunks_mut(self.out_channels) {
            let index = self.cursor as usize;
            if index >= frames {
                frame.fill(silence);
                self.tail_frames += 1;
                continue;
            }
            let next = (index + 1).min(frames - 1);
            let fraction = (self.cursor - index as f64) as f32;
            for (channel, sample) in frame.iter_mut().enumerate() {
                let value = self.value(channel, index, next, fraction) * self.gain;
                let value = if value.is_finite() {
                    value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                *sample = T::from_sample(value);
            }
            self.cursor += self.step;
        }

        if let Some((progress, id)) = &self.progress {
            let played = (self.cursor as u64).min(frames as u64);
            progress.set_position(*id, frames_to_ms(played, self.clip.sample_rate));
        }
        if self.cursor as usize >= frames && self.tail_frames >= self.tail_target {
            self.transport.finished.store(true, Ordering::Release);
        }
    }
}

/* ───────────────────────── Streams ───────────────────────── */

/// `None`, `""` and `"Default"` mean the system default; so does a name that is not there.
fn resolve_output_device(wanted: Option<&str>) -> Result<cpal::Device> {
    if let Some(name) =
        wanted.filter(|name| !name.is_empty() && !name.eq_ignore_ascii_case("default"))
    {
        match device::list_output_devices() {
            Ok(devices) => {
                if let Some(found) = devices.into_iter().find(|d| d.name == name) {
                    return Ok(found.device);
                }
                log::warn!("Output device \"{name}\" was not found; using the default one");
            }
            Err(e) => log::warn!("Could not list output devices ({e}); using the default one"),
        }
    }
    device::default_output_endpoint()
        .map(|endpoint| endpoint.device)
        .context("No audio output device found")
}

fn build_output<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut renderer: Renderer,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32> + 'static,
{
    let transport = Arc::clone(&renderer.transport);
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| renderer.render(data),
            move |error: cpal::Error| match error.kind() {
                // The stream keeps running after these.
                cpal::ErrorKind::Xrun
                | cpal::ErrorKind::RealtimeDenied
                | cpal::ErrorKind::DeviceChanged => {}
                _ => {
                    log::warn!("Audio output stream error: {error}");
                    transport.failed.store(true, Ordering::Release);
                }
            },
            None,
        )
        .context("Could not open the audio output stream")
}

/// Opens the device with its default format and buffer size, and starts playing. A fixed buffer
/// size is never asked for: some Bluetooth headsets refuse it.
fn open_playback(
    clip: PcmClip,
    volume: f32,
    output_device: Option<&str>,
    transport: Arc<Transport>,
    progress: Option<(Arc<Progress>, u32)>,
) -> Result<cpal::Stream> {
    let device = resolve_output_device(output_device)?;
    let supported = device
        .default_output_config()
        .context("Could not query the output device's format")?;
    let config = cpal::StreamConfig {
        channels: supported.channels(),
        sample_rate: supported.sample_rate(),
        buffer_size: cpal::BufferSize::Default,
    };
    let renderer = Renderer::new(
        clip,
        transport,
        progress,
        config.sample_rate,
        config.channels,
        volume,
    );
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build_output::<f32>(&device, config, renderer),
        SampleFormat::F64 => build_output::<f64>(&device, config, renderer),
        SampleFormat::I8 => build_output::<i8>(&device, config, renderer),
        SampleFormat::I16 => build_output::<i16>(&device, config, renderer),
        SampleFormat::I32 => build_output::<i32>(&device, config, renderer),
        SampleFormat::U8 => build_output::<u8>(&device, config, renderer),
        SampleFormat::U16 => build_output::<u16>(&device, config, renderer),
        other => Err(anyhow!("Unsupported output sample format: {other:?}")),
    }?;
    stream.play().context("Could not start audio playback")?;
    Ok(stream)
}

/// Waits until the stream has played everything, was cancelled, or died.
fn supervise(
    stream: &cpal::Stream,
    transport: &Transport,
    external_cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mut stream_paused = false;
    let mut last_count = 0;
    let mut last_advance = Instant::now();
    loop {
        if external_cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
            transport.cancel.store(true, Ordering::Release);
        }
        if transport.cancel.load(Ordering::Acquire) || transport.finished.load(Ordering::Acquire) {
            return Ok(());
        }
        if transport.failed.load(Ordering::Acquire) {
            bail!("The audio output device failed during playback");
        }

        let paused = transport.paused.load(Ordering::Acquire);
        if paused != stream_paused {
            let changed = if paused {
                stream.pause()
            } else {
                stream.play()
            };
            // The callback is silent while paused anyway; a failed resume ends as a stall.
            if let Err(e) = changed {
                log::warn!("Could not pause or resume the audio output: {e}");
            }
            stream_paused = paused;
            last_advance = Instant::now();
        }
        if !paused {
            let count = transport.callbacks.load(Ordering::Acquire);
            if count != last_count {
                last_count = count;
                last_advance = Instant::now();
            } else if last_advance.elapsed() >= STALL_TIMEOUT {
                bail!("The audio output stopped responding");
            }
        }
        thread::sleep(if paused { PAUSED_POLL } else { PLAY_POLL });
    }
}

fn play_clip(
    clip: PcmClip,
    volume: f32,
    output_device: Option<&str>,
    transport: &Arc<Transport>,
    external_cancel: Option<&AtomicBool>,
) -> Result<()> {
    if clip.frames() == 0 {
        return Ok(());
    }
    let stream = open_playback(clip, volume, output_device, Arc::clone(transport), None)?;
    supervise(&stream, transport, external_cancel)
}

/// Plays interleaved `f32` PCM and returns once it has been heard, or soon after `cancel` is set.
/// A cancelled playback is not an error.
///
/// # Errors
/// Returns an error if the format is invalid, no output device can be opened, or the device fails
/// during playback.
pub fn play_pcm_blocking(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    volume: f32,
    output_device: Option<&str>,
    cancel: &AtomicBool,
) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Ok(());
    }
    let clip = PcmClip::new(samples, sample_rate, channels)?;
    play_clip(
        clip,
        volume,
        output_device,
        &Arc::new(Transport::default()),
        Some(cancel),
    )
}

/* ───────────────────────── AudioPlayer ───────────────────────── */

/// Runs its callback when dropped, so it runs however the playback thread ends, and also when the
/// thread never started.
struct DoneGuard(Option<Box<dyn FnOnce() + Send>>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            done();
        }
    }
}

fn spawn_playback(name: &str, work: impl FnOnce() + Send + 'static) {
    if let Err(e) = thread::Builder::new().name(name.to_owned()).spawn(work) {
        log::warn!("Could not start the {name} thread: {e}");
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct FileSession {
    id: u32,
    transport: Arc<Transport>,
    frames: usize,
    sample_rate: u32,
}

/// The app's sound output. Chimes overlap freely; at most one History file and one TTS utterance
/// play at a time. Dropping the player stops the file and the utterance.
#[derive(Default)]
pub struct AudioPlayer {
    file: Mutex<Option<FileSession>>,
    tts: Mutex<Option<Arc<Transport>>>,
    progress: Arc<Progress>,
    file_count: AtomicU32,
}

impl AudioPlayer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Plays a feedback sound without waiting for it. `custom_dir` is read only for
    /// [`ChimeTheme::Custom`]. Failures are logged.
    pub fn play_chime(
        &self,
        theme: ChimeTheme,
        cue: ChimeCue,
        custom_dir: Option<&Path>,
        volume: f32,
        output_device: Option<&str>,
    ) {
        let custom_dir = custom_dir.map(Path::to_path_buf);
        let output_device = output_device.map(str::to_owned);
        spawn_playback("fs-chime", move || {
            let played = load_chime(theme, cue, custom_dir.as_deref()).and_then(|clip| {
                play_clip(
                    clip,
                    volume,
                    output_device.as_deref(),
                    &Arc::new(Transport::default()),
                    None,
                )
            });
            if let Err(e) = played {
                log::warn!("Could not play the {cue:?} chime: {e:#}");
            }
        });
    }

    /// Plays a WAV file, replacing the one playing. Returns once the output device is open; the
    /// file then plays on its own thread.
    ///
    /// # Errors
    /// Returns an error if the file cannot be decoded (what is playing then goes on) or the output
    /// device cannot be opened.
    pub fn play_wav_file(
        &self,
        path: &Path,
        volume: f32,
        output_device: Option<&str>,
    ) -> Result<()> {
        let clip = open_wav(path)?;
        let duration_ms = clip.duration_ms();
        let transport = Arc::new(Transport::default());
        let id = {
            let mut current = lock(&self.file);
            if let Some(previous) = current.take() {
                previous.transport.cancel.store(true, Ordering::Release);
            }
            // Taken under the lock, so the ids are published in order.
            let id = self
                .file_count
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            self.progress.begin(id, duration_ms);
            *current = Some(FileSession {
                id,
                transport: Arc::clone(&transport),
                frames: clip.frames(),
                sample_rate: clip.sample_rate,
            });
            id
        };

        let (opened_tx, opened_rx) = mpsc::sync_channel::<Result<()>>(1);
        let progress = Arc::clone(&self.progress);
        let thread_transport = Arc::clone(&transport);
        let output_device = output_device.map(str::to_owned);
        spawn_playback("fs-history-playback", move || {
            let opened = open_playback(
                clip,
                volume,
                output_device.as_deref(),
                Arc::clone(&thread_transport),
                Some((Arc::clone(&progress), id)),
            );
            match opened {
                Ok(stream) => {
                    let _ = opened_tx.send(Ok(()));
                    let played = supervise(&stream, &thread_transport, None);
                    drop(stream);
                    match played {
                        Ok(()) => {
                            let completed = !thread_transport.cancel.load(Ordering::Acquire);
                            progress.end(id, completed.then_some(duration_ms));
                        }
                        Err(e) => {
                            log::warn!("History playback failed: {e:#}");
                            progress.end(id, None);
                        }
                    }
                }
                Err(e) => {
                    progress.end(id, Some(0));
                    let _ = opened_tx.send(Err(e));
                }
            }
        });

        opened_rx.recv_timeout(OPEN_TIMEOUT).unwrap_or_else(|_| {
            transport.cancel.store(true, Ordering::Release);
            self.progress.end(id, Some(0));
            Err(anyhow!("Could not open the audio output device in time"))
        })
    }

    fn set_paused(&self, paused: bool) {
        if let Some(session) = lock(&self.file).as_ref() {
            session.transport.paused.store(paused, Ordering::Release);
            self.progress.set_paused(session.id, paused);
        }
    }

    /// Pauses the file player.
    pub fn pause(&self) {
        self.set_paused(true);
    }

    /// Resumes a paused file.
    pub fn resume(&self) {
        self.set_paused(false);
    }

    /// Jumps to `fraction` (`0.0..=1.0`) of the file being played or paused.
    pub fn seek(&self, fraction: f32) {
        if !fraction.is_finite() {
            return;
        }
        let current = lock(&self.file);
        let Some(session) = current.as_ref() else {
            return;
        };
        if !self.progress.is_active(session.id) {
            return;
        }
        let frame = (f64::from(fraction.clamp(0.0, 1.0)) * session.frames as f64) as u64;
        session.transport.seek_frame.store(frame, Ordering::Release);
        // A paused stream has no callback to report the new position.
        self.progress
            .set_position(session.id, frames_to_ms(frame, session.sample_rate));
    }

    /// Stops the file player.
    pub fn stop(&self) {
        if let Some(session) = lock(&self.file).take() {
            session.transport.cancel.store(true, Ordering::Release);
            self.progress.end(session.id, Some(0));
        }
    }

    /// The file player's state, read without a lock.
    #[must_use]
    pub fn playback_state(&self) -> PlaybackProgress {
        self.progress.snapshot()
    }

    /// Speaks synthesized PCM without waiting for it, replacing the utterance being spoken.
    ///
    /// `on_done` runs exactly once, when the utterance has been heard, was stopped or replaced, or
    /// could not be played. Move a half-duplex guard into it to hold capture VAD off until then.
    pub fn play_tts(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        volume: f32,
        output_device: Option<&str>,
        on_done: Option<Box<dyn FnOnce() + Send>>,
    ) {
        let done = DoneGuard(on_done);
        let transport = Arc::new(Transport::default());
        if let Some(previous) = lock(&self.tts).replace(Arc::clone(&transport)) {
            previous.cancel.store(true, Ordering::Release);
        }
        let output_device = output_device.map(str::to_owned);
        spawn_playback("fs-tts-playback", move || {
            // Declared first, so it drops after the stream is closed.
            let _done = done;
            if transport.cancel.load(Ordering::Acquire) {
                return;
            }
            let played = PcmClip::new(samples, sample_rate, channels).and_then(|clip| {
                play_clip(clip, volume, output_device.as_deref(), &transport, None)
            });
            if let Err(e) = played {
                log::warn!("Could not play synthesized speech: {e:#}");
            }
        });
    }

    /// Stops the utterance being spoken; its `on_done` follows at once.
    pub fn stop_tts(&self) {
        if let Some(transport) = lock(&self.tts).take() {
            transport.cancel.store(true, Ordering::Release);
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
        self.stop_tts();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn renderer(
        samples: &[f32],
        in_rate: u32,
        in_channels: u16,
        out_rate: u32,
        out_channels: u16,
        volume: f32,
    ) -> Renderer {
        Renderer::new(
            PcmClip::new(samples, in_rate, in_channels).unwrap(),
            Arc::new(Transport::default()),
            None,
            out_rate,
            out_channels,
            volume,
        )
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn every_embedded_chime_decodes_to_audible_samples() {
        for theme in [ChimeTheme::Marimba, ChimeTheme::Pop] {
            for cue in [ChimeCue::Start, ChimeCue::Stop] {
                let clip = load_chime(theme, cue, None).expect("decodes");
                assert!(clip.frames() > 0, "{theme:?} {cue:?}");
                assert!(clip.sample_rate >= 8_000);
                assert!(clip.samples.iter().any(|s| s.abs() > 0.01));
                assert!(clip.samples.iter().all(|s| s.abs() <= 1.0));
            }
        }
    }

    #[test]
    fn a_custom_chime_is_read_from_its_folder() {
        let dir = std::env::temp_dir().join(format!("fs_audio_chime_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::wav::save_wav_file(dir.join("custom_start.wav"), &[0.5; 32]).unwrap();

        assert!(embedded_chime(ChimeTheme::Custom, ChimeCue::Start).is_none());
        let clip = load_chime(ChimeTheme::Custom, ChimeCue::Start, Some(&dir)).unwrap();
        assert_eq!(clip.frames(), 32);
        assert!(load_chime(ChimeTheme::Custom, ChimeCue::Stop, Some(&dir)).is_err());
        assert!(load_chime(ChimeTheme::Custom, ChimeCue::Start, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsampling_interpolates_and_mono_reaches_every_channel() {
        let mut renderer = renderer(&[0.0, 0.4, 0.8], 8_000, 1, 16_000, 2, 1.0);
        let mut out = [9.0_f32; 12];
        renderer.render(&mut out);
        assert_close(
            &out,
            &[0.0, 0.0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 0.8, 0.8],
        );
    }

    #[test]
    fn downsampling_skips_frames() {
        let mut renderer = renderer(&[0.0, 0.1, 0.2, 0.3], 16_000, 1, 8_000, 1, 1.0);
        let mut out = [9.0_f32; 3];
        renderer.render(&mut out);
        assert_close(&out, &[0.0, 0.2, 0.0]);
    }

    #[test]
    fn stereo_is_averaged_to_mono_and_padded_on_wider_outputs() {
        let mut mono = renderer(&[0.2, 0.6], 16_000, 2, 16_000, 1, 1.0);
        let mut out = [9.0_f32; 1];
        mono.render(&mut out);
        assert_close(&out, &[0.4]);

        let mut wide = renderer(&[0.2, 0.6], 16_000, 2, 16_000, 4, 1.0);
        let mut out = [9.0_f32; 4];
        wide.render(&mut out);
        assert_close(&out, &[0.2, 0.6, 0.0, 0.0]);
    }

    #[test]
    fn gain_scales_clamps_and_survives_bad_values() {
        let mut out = [9.0_f32; 3];
        renderer(&[0.8, -0.8, f32::NAN], 16_000, 1, 16_000, 1, 0.5).render(&mut out);
        assert_close(&out, &[0.4, -0.4, 0.0]);

        renderer(&[2.0, -2.0, 0.5], 16_000, 1, 16_000, 1, 7.0).render(&mut out);
        assert_close(&out, &[1.0, -1.0, 0.5]);

        renderer(&[0.5, 0.5, 0.5], 16_000, 1, 16_000, 1, f32::NAN).render(&mut out);
        assert_close(&out, &[0.5, 0.5, 0.5]);

        let mut integers = [7_i16; 1];
        renderer(&[0.5], 16_000, 1, 16_000, 1, 1.0).render(&mut integers);
        assert_eq!(integers, [16_384]);
    }

    #[test]
    fn a_clip_finishes_after_its_tail_and_reports_its_end() {
        let progress = Arc::new(Progress::default());
        progress.begin(1, 1000);
        let mut renderer = renderer(&[0.1; 1000], 1_000, 1, 1_000, 1, 1.0);
        renderer.progress = Some((Arc::clone(&progress), 1));

        let mut out = [0.0_f32; 500];
        renderer.render(&mut out);
        assert_eq!(progress.snapshot().position_ms, 500);
        renderer.render(&mut out);
        assert_eq!(progress.snapshot().position_ms, 1000);
        assert!(!renderer.transport.finished.load(Ordering::Acquire));
        renderer.render(&mut out[..200]);
        assert!(renderer.transport.finished.load(Ordering::Acquire));
    }

    #[test]
    fn pause_holds_the_place_seek_moves_it_and_cancel_silences() {
        let samples = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        let mut renderer = renderer(&samples, 16_000, 1, 16_000, 1, 1.0);
        let transport = Arc::clone(&renderer.transport);
        let mut out = [9.0_f32; 2];

        renderer.render(&mut out);
        assert_close(&out, &[0.0, 0.1]);

        transport.paused.store(true, Ordering::Release);
        renderer.render(&mut out);
        assert_close(&out, &[0.0, 0.0]);

        transport.paused.store(false, Ordering::Release);
        renderer.render(&mut out);
        assert_close(&out, &[0.2, 0.3]);

        transport.seek_frame.store(6, Ordering::Release);
        renderer.render(&mut out);
        assert_close(&out, &[0.6, 0.7]);

        transport.seek_frame.store(1, Ordering::Release);
        transport.cancel.store(true, Ordering::Release);
        renderer.render(&mut out);
        assert_close(&out, &[0.0, 0.0]);
        assert!(transport.finished.load(Ordering::Acquire));
    }

    #[test]
    fn a_replaced_playback_cannot_write_over_its_successor() {
        let progress = Progress::default();
        assert_eq!(progress.snapshot(), PlaybackProgress::default());

        progress.begin(1, 4000);
        progress.set_position(1, 1200);
        progress.set_paused(1, true);
        let paused = progress.snapshot();
        assert!(paused.is_paused && !paused.is_playing);
        assert_eq!((paused.position_ms, paused.duration_ms), (1200, 4000));

        progress.begin(2, 900);
        progress.set_position(1, 3000);
        progress.end(1, Some(4000));
        let second = progress.snapshot();
        assert!(second.is_playing);
        assert_eq!(
            (second.source_id, second.position_ms, second.duration_ms),
            (2, 0, 900)
        );

        progress.end(2, Some(900));
        progress.set_paused(2, true);
        let done = progress.snapshot();
        assert!(!done.is_playing && !done.is_paused);
        assert_eq!(done.position_ms, 900);
    }

    #[test]
    fn seek_and_stop_update_the_state_without_a_device() {
        let player = AudioPlayer::new();
        player.seek(0.5);
        player.pause();
        player.stop();
        assert_eq!(player.playback_state(), PlaybackProgress::default());

        player.progress.begin(1, 2000);
        *lock(&player.file) = Some(FileSession {
            id: 1,
            transport: Arc::new(Transport::default()),
            frames: 32_000,
            sample_rate: 16_000,
        });
        player.pause();
        player.seek(0.25);
        player.seek(f32::NAN);
        let state = player.playback_state();
        assert!(state.is_paused);
        assert_eq!(state.position_ms, 500);
        player.seek(5.0);
        assert_eq!(player.playback_state().position_ms, 2000);
        player.resume();
        assert!(player.playback_state().is_playing);

        player.stop();
        let stopped = player.playback_state();
        assert!(!stopped.is_playing && !stopped.is_paused);
        assert_eq!(stopped.position_ms, 0);
    }

    #[test]
    fn blocking_playback_needs_no_device_when_there_is_nothing_to_play() {
        let cancelled = AtomicBool::new(true);
        play_pcm_blocking(&[0.1; 16], 16_000, 1, 1.0, None, &cancelled).unwrap();
        let running = AtomicBool::new(false);
        play_pcm_blocking(&[], 16_000, 1, 1.0, None, &running).unwrap();
        assert!(play_pcm_blocking(&[0.1], 16_000, 0, 1.0, None, &running).is_err());
        assert!(play_pcm_blocking(&[0.1], 0, 1, 1.0, None, &running).is_err());
    }

    #[test]
    fn tts_on_done_runs_even_when_nothing_can_be_played() {
        let player = AudioPlayer::new();
        // No samples, then an invalid format: neither reaches a device.
        for channels in [1, 0] {
            let (done_tx, done_rx) = mpsc::channel();
            player.play_tts(
                Vec::new(),
                24_000,
                channels,
                1.0,
                None,
                Some(Box::new(move || {
                    let _ = done_tx.send(());
                })),
            );
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("on_done ran");
        }
        player.stop_tts();
    }
}
