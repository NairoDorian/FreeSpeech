//! The microphone side: detector and denoiser for the recorder, the tap the
//! visualisers listen on, and the worker that turns it into frames.
//!
//! The audio thread only ever try-locks a preallocated buffer. All the
//! analysis happens on the one `scope` thread, which sleeps without a timeout
//! while nothing is on screen.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fs_audio::{
    Aggregation, AnalysisSink, AudioRecorder, Ballistics, ChunkTap, DEFAULT_SPEECH_PAUSE_HOLD_MS,
    DbReference, FftFrame, Interpolation, KaiserBeta, Level, LiveMeterAtomics, LiveMeterSnapshot,
    MultiFft, Normalization, OutputBins, Scale, ScopeConfig, ScopeEngine, ScopeFrame,
    ShelfEqParams, SpectrumConfig, SpectrumStyle, TripleBuffer, TripleBufferReader,
    TripleBufferWriter, VAD_STREAMING_HANGOVER_MS, VadControls, VadPolicy, Weighting, WindowKind,
};
use fs_core::{FailureLedger, FrameDenoiser, FrameVad, FsError, VadDecision};
use fs_engine::{DenoiseParams, EarshotVadGate, RnnoiseDenoiser};
use fs_platform::cpu_qos::boost_audio_thread;
use fs_settings::{
    DenoiseMode, FftBallisticsMode, FftDbReference, FftKaiserBetaMode, FftLoudnessMode,
    FftMagnitudeNorm, FftOutputBinsMode, FftScale, FftSource, FftWarpAggregation, FftWarpInterp,
    FftWeighting, FftWindowLengthMode, FftWindowType, LiveFftSettings, OverlayScopeSettings,
    OverlayScopeStyle, Settings,
};

/// More than a second at 48 kHz; the worker empties it at least 5 times a second.
const TAP_CAPACITY: usize = 1 << 16;

/// Without audio for this long, the picture is marked as idle.
const STARVED_AFTER: Duration = Duration::from_millis(300);

/// How often the worker looks for audio once it is idle.
const STARVED_TICK: Duration = Duration::from_millis(250);

/* ───────────────────────── Tap ───────────────────────── */

struct TapBuffer {
    samples: Vec<f32>,
    rate: u32,
}

/// What the recorders hand over for analysis, and the detector's last verdict.
pub struct ScopeTap {
    wanted: AtomicBool,
    source: AtomicU8,
    /// A dictation records: its microphone wins over the monitor's.
    dictating: AtomicBool,
    probability: AtomicU32,
    threshold: AtomicU32,
    voiced: AtomicBool,
    epoch: Instant,
    /// Milliseconds since `epoch`; 0 when nothing was said yet.
    last_voiced_ms: AtomicU64,
    buffer: Mutex<TapBuffer>,
    /// The app itself is speaking, so no microphone listens (half duplex).
    speaking: Arc<AtomicBool>,
    /// The dictation's speech while it is being recorded, for the live preview.
    chunks: Arc<ChunkTap>,
    /// Never touched by an audio thread.
    links: Mutex<Vec<RecorderLink>>,
}

/// The lock-free ends of one recorder.
struct RecorderLink {
    owner: TapOwner,
    meter: Arc<LiveMeterAtomics>,
    controls: Arc<VadControls>,
}

/// How long the detector keeps listening around speech.
fn apply_timing(controls: &VadControls, settings: &Settings) {
    let hang = u64::from(settings.input.vad_hang_ms);
    controls.set_prefill_ms(u64::from(settings.input.vad_prefill_ms));
    // A stream decoder needs its longer tail whatever the setting says.
    controls.set_hangover_ms(hang, hang.max(VAD_STREAMING_HANGOVER_MS));
}

fn source_index(source: FftSource) -> u8 {
    match source {
        FftSource::Microphone => 0,
        FftSource::Denoised => 1,
        FftSource::Processed => 2,
    }
}

impl ScopeTap {
    pub fn new(settings: &Settings) -> Self {
        Self {
            wanted: AtomicBool::new(false),
            source: AtomicU8::new(source_index(settings.live_fft.source)),
            dictating: AtomicBool::new(false),
            probability: AtomicU32::new(0),
            threshold: AtomicU32::new(settings.input.vad_threshold.to_bits()),
            voiced: AtomicBool::new(false),
            epoch: Instant::now(),
            last_voiced_ms: AtomicU64::new(0),
            buffer: Mutex::new(TapBuffer {
                samples: Vec::with_capacity(TAP_CAPACITY),
                rate: 0,
            }),
            speaking: Arc::new(AtomicBool::new(false)),
            chunks: Arc::new(ChunkTap::new()),
            links: Mutex::new(Vec::new()),
        }
    }

    pub fn apply_settings(&self, settings: &Settings) {
        self.source
            .store(source_index(settings.live_fft.source), Ordering::Relaxed);
        self.threshold
            .store(settings.input.vad_threshold.to_bits(), Ordering::Relaxed);
        for link in self.links().iter() {
            apply_timing(&link.controls, settings);
        }
    }

    fn links(&self) -> MutexGuard<'_, Vec<RecorderLink>> {
        self.links.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Set while the app speaks; every recorder built on this tap pauses then.
    pub fn speaking(&self) -> &Arc<AtomicBool> {
        &self.speaking
    }

    pub fn chunks(&self) -> &Arc<ChunkTap> {
        &self.chunks
    }

    /// The level of the microphone that is listened to now.
    pub fn levels(&self) -> LiveMeterSnapshot {
        self.links()
            .iter()
            .find(|link| self.hears(link.owner))
            .map(|link| link.meter.snapshot())
            .unwrap_or_default()
    }

    /// One recorder per owner; a new one replaces the old.
    fn link(&self, owner: TapOwner, recorder: &AudioRecorder, settings: &Settings) {
        let link = RecorderLink {
            owner,
            meter: recorder.meter(),
            controls: recorder.vad_controls(),
        };
        apply_timing(&link.controls, settings);
        let mut links = self.links();
        links.retain(|link| link.owner != owner);
        links.push(link);
    }

    pub fn set_dictating(&self, dictating: bool) {
        self.dictating.store(dictating, Ordering::Release);
        if !dictating {
            self.voiced.store(false, Ordering::Relaxed);
            self.probability.store(0, Ordering::Relaxed);
        }
    }

    /// Two microphones can be open at once; only one of them is listened to.
    fn hears(&self, owner: TapOwner) -> bool {
        self.dictating.load(Ordering::Relaxed) == (owner == TapOwner::Dictation)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Since the last voiced frame; `None` when there was none after `since`.
    pub fn silence_since(&self, since: Instant) -> Option<Duration> {
        let last = self.last_voiced_ms.load(Ordering::Relaxed);
        let since = since.saturating_duration_since(self.epoch).as_millis();
        (last > 0 && u128::from(last) >= since)
            .then(|| Duration::from_millis(self.now_ms().saturating_sub(last)))
    }

    fn threshold(&self) -> f32 {
        f32::from_bits(self.threshold.load(Ordering::Relaxed))
    }

    fn report_vad(&self, score: Option<f32>, voiced: bool) {
        self.probability
            .store(score.unwrap_or(0.0).to_bits(), Ordering::Relaxed);
        self.voiced.store(voiced, Ordering::Relaxed);
        if voiced {
            self.last_voiced_ms
                .store(self.now_ms().max(1), Ordering::Relaxed);
        }
    }

    /// Audio thread: keeps what fits, and gives the chunk up when the worker is
    /// swapping buffers at this instant.
    pub fn push(&self, samples: &[f32], rate: u32) {
        let mut buffer = match self.buffer.try_lock() {
            Ok(buffer) => buffer,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if buffer.rate != rate {
            buffer.samples.clear();
            buffer.rate = rate;
        }
        let room = TAP_CAPACITY.saturating_sub(buffer.samples.len());
        let kept = samples.len().min(room);
        buffer.samples.extend_from_slice(&samples[..kept]);
    }

    /// Swaps the collected audio into `out` and returns its sample rate.
    fn take(&self, out: &mut Vec<f32>) -> u32 {
        out.clear();
        let mut buffer = self.buffer.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::swap(&mut buffer.samples, out);
        buffer.rate
    }
}

/// Which recorder a sink belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapOwner {
    Dictation,
    Monitor,
}

struct TapSink {
    tap: Arc<ScopeTap>,
    owner: TapOwner,
}

impl TapSink {
    fn wants(&self, source: FftSource) -> bool {
        self.tap.wanted.load(Ordering::Relaxed)
            && self.tap.source.load(Ordering::Relaxed) == source_index(source)
            && self.tap.hears(self.owner)
    }
}

impl AnalysisSink for TapSink {
    fn wants_native(&self) -> bool {
        self.wants(FftSource::Microphone)
    }

    fn wants_denoised(&self) -> bool {
        self.wants(FftSource::Denoised)
    }

    fn wants_processed(&self) -> bool {
        self.wants(FftSource::Processed)
    }

    fn push(&self, samples: &[f32], sample_rate: u32) {
        self.tap.push(samples, sample_rate);
    }
}

/* ───────────────────────── Recorder ───────────────────────── */

/// Stands in for a detector that could not start: everything counts as speech,
/// so nothing the user says is lost.
struct EverythingIsSpeech;

impl FrameVad for EverythingIsSpeech {
    fn sample_rate(&self) -> u32 {
        fs_engine::VAD_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        fs_engine::VAD_FRAME_SAMPLES
    }

    fn process_frame(&mut self, _: &[f32]) -> fs_core::Result<VadDecision> {
        Ok(VadDecision {
            is_speech: true,
            probability: 1.0,
        })
    }

    fn reset(&mut self) {}
}

/// Stands in for a denoiser that could not start.
struct Untouched;

impl FrameDenoiser for Untouched {
    fn sample_rate(&self) -> u32 {
        fs_engine::RNNOISE_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        fs_engine::RNNOISE_FRAME_SAMPLES
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> fs_core::Result<()> {
        let len = input.len().min(output.len());
        output[..len].copy_from_slice(&input[..len]);
        Ok(())
    }

    fn reset(&mut self) {}
}

pub fn voice_detector(threshold: f32, ledger: &FailureLedger) -> Box<dyn FrameVad> {
    match EarshotVadGate::new(
        threshold.clamp(0.05, 0.95),
        fs_engine::VAD_OFFLINE_HANGOVER_MS,
    ) {
        Ok(gate) => Box::new(gate),
        Err(e) => {
            log::error!("The voice detector could not start; keeping all audio: {e}");
            ledger.record("vad", &e);
            Box::new(EverythingIsSpeech)
        }
    }
}

fn denoiser(params: DenoiseParams, ledger: &FailureLedger) -> Box<dyn FrameDenoiser> {
    match RnnoiseDenoiser::new(params) {
        Ok(denoiser) => Box::new(denoiser),
        Err(e) => {
            log::error!("Noise suppression could not start: {e}");
            ledger.record("denoise", &e);
            Box::new(Untouched)
        }
    }
}

/// A recorder with this app's detector, denoiser and tap.
pub fn build_recorder(
    settings: &Settings,
    tap: &Arc<ScopeTap>,
    owner: TapOwner,
    ledger: &Arc<FailureLedger>,
) -> AudioRecorder {
    let input = &settings.input;
    let params = DenoiseParams {
        // The recorder mixes wet and dry itself.
        strength: 1.0,
        vad_threshold: input.denoise_vad_threshold,
        vad_grace_ms: input.denoise_vad_grace_ms,
    };
    let (vad_tap, vad_ledger) = (Arc::clone(tap), Arc::clone(ledger));
    let denoise_ledger = Arc::clone(ledger);
    let report_tap = Arc::clone(tap);
    let speaking = Arc::clone(tap.speaking());
    let recorder = AudioRecorder::new()
        .with_vad_factory(move || {
            // The factory runs on the capture's consumer thread, which makes it
            // the place to raise that thread.
            if !boost_audio_thread() {
                log::debug!("The capture thread keeps its normal priority");
            }
            voice_detector(vad_tap.threshold(), &vad_ledger)
        })
        .with_denoiser_factory(move || denoiser(params, &denoise_ledger))
        .with_analysis_sink(Arc::new(TapSink {
            tap: Arc::clone(tap),
            owner,
        }))
        .with_vad_frame_callback(move |report| {
            if report_tap.hears(owner) {
                report_tap.report_vad(report.score, report.voiced);
            }
        })
        .with_vad_pause_check(move || speaking.load(Ordering::Acquire))
        .with_pre_roll_enabled(owner == TapOwner::Dictation && input.pre_roll_enabled);
    tap.link(owner, &recorder, settings);
    match owner {
        TapOwner::Dictation => recorder.with_chunk_tap(Arc::clone(tap.chunks())),
        TapOwner::Monitor => recorder,
    }
}

/* ───────────────────────── Monitor ───────────────────────── */

/// The microphone kept open for the Live FFT page or the microphone test.
/// Nothing is stored.
///
/// Dropping it ends the thread, which then closes the stream; nobody has to
/// wait for that.
pub struct Monitor {
    _stop: mpsc::Sender<()>,
}

impl Monitor {
    /// Opens the microphone on its own thread. `on_error` runs there when that
    /// fails.
    pub fn start(
        settings: Arc<Settings>,
        tap: Arc<ScopeTap>,
        ledger: Arc<FailureLedger>,
        on_error: impl FnOnce(FsError) + Send + 'static,
    ) -> std::io::Result<Self> {
        let (stop, stopped) = mpsc::channel::<()>();
        std::thread::Builder::new()
            .name("fft-monitor".to_owned())
            .spawn(move || {
                if let Err(e) = listen(&settings, &tap, &ledger, &stopped) {
                    on_error(e);
                }
            })?;
        Ok(Self { _stop: stop })
    }
}

fn listen(
    settings: &Settings,
    tap: &Arc<ScopeTap>,
    ledger: &Arc<FailureLedger>,
    stopped: &mpsc::Receiver<()>,
) -> Result<(), FsError> {
    let fail = |e: Box<dyn std::error::Error>| {
        FsError::new("audio.monitor", e.to_string())
            .with_remedy("Check the microphone and its permissions")
    };
    let input = &settings.input;
    let mut recorder = build_recorder(settings, tap, TapOwner::Monitor, ledger);
    recorder.set_vad_threshold(input.vad_threshold);
    recorder.set_denoise_enabled(input.denoise != DenoiseMode::Off);
    recorder.set_denoise_strength(input.denoise_strength);
    let device = input.microphone.as_deref().and_then(|name| {
        fs_audio::list_input_devices()
            .ok()?
            .into_iter()
            .find(|d| d.name == name)
            .map(|d| d.device)
    });
    recorder.open(device).map_err(fail)?;
    let policy = if input.vad_enabled {
        VadPolicy::Streaming
    } else {
        VadPolicy::Disabled
    };
    // The receiver only says when the first audio arrives.
    let _ready = recorder
        .start_with_options(policy, DEFAULT_SPEECH_PAUSE_HOLD_MS, false, true)
        .map_err(fail)?;
    // Nothing is ever sent: this returns when the owner is dropped.
    let _ = stopped.recv();
    if let Err(e) = recorder.stop() {
        log::warn!("Could not stop the monitor: {e}");
    }
    recorder.close().map_err(fail)
}

/* ───────────────────────── Analysis plan ───────────────────────── */

/// Everything the worker derives its engine from.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopePlan {
    fft: LiveFftSettings,
    scope: OverlayScopeSettings,
}

impl ScopePlan {
    pub fn new(settings: &Settings) -> Self {
        Self {
            fft: settings.live_fft.clone().normalized(),
            scope: settings.overlay_scope.clone().normalized(),
        }
    }

    fn interval(&self) -> Duration {
        Duration::from_secs(1) / self.fft.update_rate_hz.max(1)
    }

    fn engine(&self, rate: f32) -> ScopeEngine {
        match ScopeEngine::new(self.spectrum(rate), self.scope()) {
            Ok(engine) => engine,
            Err(e) => {
                log::warn!("The analyser refused these settings; using its defaults: {e}");
                let fallback = SpectrumConfig {
                    sample_rate: rate,
                    ..SpectrumConfig::default()
                };
                ScopeEngine::new(fallback, ScopeConfig::default())
                    .expect("the analyser accepts its own defaults")
            }
        }
    }

    fn spectrum(&self, rate: f32) -> SpectrumConfig {
        let s = &self.fft;
        let window_sample_count = match s.window_length_mode {
            FftWindowLengthMode::Samples => s.window_samples as usize,
            FftWindowLengthMode::Milliseconds => (s.window_ms * rate / 1000.0).round() as usize,
        }
        .clamp(1, 1 << 20);
        let fft_size = if s.zero_padding {
            s.fft_size as usize
        } else {
            window_sample_count.next_multiple_of(2).max(4)
        };
        let range_db = s.db_range;
        // The analyser has no slow automatic gain; the frame's own peak is its
        // closest reference.
        let reference = match s.db_reference {
            FftDbReference::FramePeak | FftDbReference::Agc => DbReference::FramePeak,
            FftDbReference::Dbfs => DbReference::FullScale,
        };
        SpectrumConfig {
            sample_rate: rate,
            window_sample_count,
            fft_size,
            window: match s.window_type {
                FftWindowType::Kaiser => WindowKind::Kaiser(match s.kaiser_beta_mode {
                    FftKaiserBetaMode::Manual => KaiserBeta::Manual(s.kaiser_beta),
                    FftKaiserBetaMode::Auto => KaiserBeta::Auto { floor_db: range_db },
                }),
                FftWindowType::Hann => WindowKind::Hann,
                FftWindowType::Hamming => WindowKind::Hamming,
                FftWindowType::Blackman => WindowKind::Blackman,
                FftWindowType::BlackmanHarris => WindowKind::BlackmanHarris,
                FftWindowType::Rectangular => WindowKind::Rectangular,
            },
            normalization: match s.magnitude_norm {
                FftMagnitudeNorm::CoherentGain => Normalization::CoherentGain,
                FftMagnitudeNorm::FullScale => Normalization::FullScale,
            },
            // Chroma and Melog have no scale of their own in the analyser yet.
            scale: if s.raw_bins {
                Scale::Linear
            } else {
                match s.scale {
                    FftScale::Log | FftScale::Chroma => Scale::Log,
                    FftScale::Mel | FftScale::Melog => Scale::Mel,
                    FftScale::Erb => Scale::Erb,
                    FftScale::Bark => Scale::Bark,
                    FftScale::Linear => Scale::Linear,
                }
            },
            blend: if s.raw_bins { 0.0 } else { s.warp_blend },
            floor_hertz: s.log_floor_hz,
            max_hertz: s.display_max_hz.max(s.log_floor_hz * 2.0),
            output_bins: if s.raw_bins || s.output_bins_mode == FftOutputBinsMode::Auto {
                OutputBins::Auto
            } else {
                OutputBins::Fixed(s.output_bins as usize)
            },
            interpolation: match s.warp_interpolation {
                FftWarpInterp::Linear => Interpolation::Linear,
                FftWarpInterp::Cubic => Interpolation::Cubic,
            },
            aggregation: match s.warp_aggregation {
                FftWarpAggregation::Off => Aggregation::Off,
                FftWarpAggregation::Peak => Aggregation::Peak,
                FftWarpAggregation::Rms => Aggregation::Rms,
            },
            weighting: match s.weighting {
                FftWeighting::Off => Weighting::Off,
                FftWeighting::A => Weighting::A,
                FftWeighting::C => Weighting::C,
                FftWeighting::Itu468 => Weighting::Itu468,
            },
            level: match s.loudness_mode {
                FftLoudnessMode::Off => Level::Linear,
                FftLoudnessMode::Db => Level::Db {
                    reference,
                    range_db,
                },
                FftLoudnessMode::DbNormalized => Level::DbNormalized {
                    reference,
                    range_db,
                },
            },
            ballistics: s.ballistics_enabled.then(|| self.ballistics()),
            features: s.spectral_features,
            multi_fft: (s.multi_fft_layers >= 2).then(|| MultiFft {
                layers: usize::from(s.multi_fft_layers),
                hop_scaled: s.multi_fft_hop_scaled,
            }),
            ..SpectrumConfig::default()
        }
    }

    fn ballistics(&self) -> Ballistics {
        let s = &self.fft;
        match s.ballistics_mode {
            FftBallisticsMode::Milliseconds => Ballistics {
                attack_milliseconds: s.attack_ms,
                release_milliseconds: s.release_ms,
            },
            FftBallisticsMode::Coefficient => {
                // A coefficient is what one frame keeps of the last one:
                // c = exp(-frame / tau).
                let frame_ms = self.interval().as_secs_f32() * 1000.0;
                let tau = |c: f32| if c > 0.0 { -frame_ms / c.ln() } else { 0.0 };
                Ballistics {
                    attack_milliseconds: tau(s.attack),
                    release_milliseconds: tau(s.release),
                }
            }
        }
    }

    fn scope(&self) -> ScopeConfig {
        let (o, s) = (&self.scope, &self.fft);
        let gain = |on: bool, db: f32| if on { f64::from(db) } else { 0.0 };
        ScopeConfig {
            spectrum_style: match o.spectrum_style {
                OverlayScopeStyle::Area => SpectrumStyle::Area,
                OverlayScopeStyle::Line => SpectrumStyle::Line,
                OverlayScopeStyle::Bars => SpectrumStyle::Bars,
            },
            spectrum_mirror: o.spectrum_mirror,
            peak_hold: o.peak_hold,
            spectrum_signal_scale: o.spectrum_signal_scale,
            wave_samples: o.wave_samples as usize,
            wave_taper_samples: o.wave_taper_samples as usize,
            wave_gain_floor: o.wave_gain_floor,
            wave_signal_scale: o.wave_signal_scale,
            circular_bins: o.circular_bins as usize,
            circular_floor: o.circular_floor,
            circular_gain: o.circular_gain,
            circular_signal_scale: o.circular_signal_scale,
            circular_bars: o.circular_bars,
            circular_show_inner: o.circular_show_inner,
            wave_inside_circular: o.wave_inside_circular,
            eq: ShelfEqParams {
                enabled: s.eq_enabled,
                high_gain_db: gain(s.high_shelf, s.high_gain_db),
                high_cutoff_hz: f64::from(s.high_cutoff_hz),
                low_gain_db: gain(s.low_shelf, s.low_gain_db),
                low_cutoff_hz: f64::from(s.low_cutoff_hz),
                q_factor: f64::from(s.eq_q),
                amount: f64::from(s.eq_amount.clamp(0.0, 1.0)),
            },
            ..ScopeConfig::default()
        }
    }
}

/* ───────────────────────── Scope worker ───────────────────────── */

/// Which pictures are on screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScopeDemand {
    pub scope: bool,
    pub fft: bool,
}

impl ScopeDemand {
    fn any(self) -> bool {
        self.scope || self.fft
    }
}

enum ScopeControl {
    Demand(ScopeDemand),
    Plan(Box<ScopePlan>),
    Shutdown,
}

/// The analysis thread. Dropping it ends the thread.
pub struct ScopeWorker {
    tap: Arc<ScopeTap>,
    control: mpsc::Sender<ScopeControl>,
    demand: ScopeDemand,
    plan: ScopePlan,
    thread: Option<JoinHandle<()>>,
}

/// The reading ends of the two frame buffers.
pub struct ScopeReaders {
    pub scope: TripleBufferReader<ScopeFrame>,
    pub fft: TripleBufferReader<FftFrame>,
}

impl ScopeWorker {
    pub fn start(tap: Arc<ScopeTap>, settings: &Settings) -> std::io::Result<(Self, ScopeReaders)> {
        let plan = ScopePlan::new(settings);
        let (control, commands) = mpsc::channel();
        // The vectors inside grow to size in the first three frames and are
        // reused after that.
        let (scope_out, scope) = TripleBuffer::<ScopeFrame>::with_default();
        let (fft_out, fft) = TripleBuffer::<FftFrame>::with_default();
        let (worker_tap, worker_plan) = (Arc::clone(&tap), plan.clone());
        let thread = std::thread::Builder::new()
            .name("scope".to_owned())
            .spawn(move || run_scope(&worker_tap, &commands, worker_plan, scope_out, fft_out))?;
        let worker = Self {
            tap,
            control,
            demand: ScopeDemand::default(),
            plan,
            thread: Some(thread),
        };
        Ok((worker, ScopeReaders { scope, fft }))
    }

    /// Analyses only what is on screen; nothing at all stops the thread's timer.
    pub fn set_demand(&mut self, demand: ScopeDemand) {
        if demand != self.demand {
            self.demand = demand;
            self.tap.wanted.store(demand.any(), Ordering::Relaxed);
            let _ = self.control.send(ScopeControl::Demand(demand));
        }
    }

    pub fn apply_settings(&mut self, settings: &Settings) {
        self.tap.apply_settings(settings);
        let plan = ScopePlan::new(settings);
        if plan != self.plan {
            self.plan = plan.clone();
            let _ = self.control.send(ScopeControl::Plan(Box::new(plan)));
        }
    }
}

impl Drop for ScopeWorker {
    fn drop(&mut self) {
        let _ = self.control.send(ScopeControl::Shutdown);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!("The scope thread panicked");
        }
    }
}

fn run_scope(
    tap: &ScopeTap,
    commands: &mpsc::Receiver<ScopeControl>,
    mut plan: ScopePlan,
    mut scope_out: TripleBufferWriter<ScopeFrame>,
    mut fft_out: TripleBufferWriter<FftFrame>,
) {
    if !boost_audio_thread() {
        log::debug!("The scope thread keeps its normal priority");
    }
    let started = Instant::now();
    let mut rate = 48_000;
    // Planned on first use: an app that never shows a scope never pays for it.
    let mut engine: Option<ScopeEngine> = None;
    let mut demand = ScopeDemand::default();
    let mut samples = Vec::with_capacity(TAP_CAPACITY);
    let mut seq = 0_u64;
    let mut last_audio = Instant::now();
    let mut idle = true;
    let mut next_tick = Instant::now();

    loop {
        let message = if demand.any() {
            commands.recv_timeout(next_tick.saturating_duration_since(Instant::now()))
        } else {
            commands
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };
        match message {
            Ok(ScopeControl::Demand(wanted)) => {
                if !demand.any() {
                    // What was collected before the pause is stale.
                    tap.take(&mut samples);
                    if let Some(engine) = &mut engine {
                        engine.reset();
                    }
                    last_audio = Instant::now();
                    next_tick = last_audio;
                }
                demand = wanted;
                continue;
            }
            Ok(ScopeControl::Plan(new)) => {
                plan = *new;
                engine = None;
                continue;
            }
            Ok(ScopeControl::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }

        let now = Instant::now();
        let heard_rate = tap.take(&mut samples);
        if samples.is_empty() {
            if now.saturating_duration_since(last_audio) < STARVED_AFTER {
                next_tick = now + plan.interval();
                continue;
            }
            if !idle {
                idle = true;
                seq += 1;
                scope_out.write(|frame| {
                    frame.seq = seq;
                    frame.active = false;
                    frame.vad_active = false;
                });
                fft_out.write(|frame| {
                    frame.seq = seq;
                    frame.active = false;
                    frame.vad_active = false;
                });
            }
            next_tick = now + STARVED_TICK;
            continue;
        }

        last_audio = now;
        idle = false;
        next_tick = now + plan.interval();
        if heard_rate != rate {
            rate = heard_rate;
            engine = None;
        }
        let engine = engine.get_or_insert_with(|| plan.engine(rate as f32));
        engine.set_vad_state(
            tap.voiced.load(Ordering::Relaxed),
            f32::from_bits(tap.probability.load(Ordering::Relaxed)),
            tap.threshold(),
        );
        engine.ingest(&samples, rate);
        let timestamp = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let scope_frame = if demand.scope {
            Some(scope_out.input_mut())
        } else {
            None
        };
        let fft_frame = if demand.fft {
            Some(fft_out.input_mut())
        } else {
            None
        };
        engine.process_into(timestamp, scope_frame, fft_frame);
        // A rebuilt engine starts counting again, and a view would take its
        // first frames for ones it has already drawn.
        seq += 1;
        if demand.scope {
            scope_out.input_mut().seq = seq;
            scope_out.publish();
        }
        if demand.fft {
            fft_out.input_mut().seq = seq;
            fft_out.publish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tap() -> Arc<ScopeTap> {
        Arc::new(ScopeTap::new(&Settings::default()))
    }

    fn sink(tap: &Arc<ScopeTap>, owner: TapOwner) -> TapSink {
        TapSink {
            tap: Arc::clone(tap),
            owner,
        }
    }

    #[test]
    fn a_sink_listens_only_while_something_is_on_screen() {
        let tap = tap();
        let monitor = sink(&tap, TapOwner::Monitor);
        assert!(!monitor.wants_native());
        tap.wanted.store(true, Ordering::Relaxed);
        assert!(monitor.wants_native());
        assert!(!monitor.wants_denoised() && !monitor.wants_processed());
    }

    #[test]
    fn a_dictation_takes_the_scope_over_from_the_monitor() {
        let tap = tap();
        tap.wanted.store(true, Ordering::Relaxed);
        let (dictation, monitor) = (
            sink(&tap, TapOwner::Dictation),
            sink(&tap, TapOwner::Monitor),
        );
        assert!(monitor.wants_native() && !dictation.wants_native());
        tap.set_dictating(true);
        assert!(!monitor.wants_native() && dictation.wants_native());
    }

    #[test]
    fn the_tap_never_grows_and_starts_over_at_a_new_rate() {
        let tap = tap();
        tap.push(&vec![0.5; TAP_CAPACITY + 10], 48_000);
        let mut out = Vec::with_capacity(TAP_CAPACITY);
        assert_eq!(tap.take(&mut out), 48_000);
        assert_eq!(out.len(), TAP_CAPACITY);
        tap.push(&[0.1; 8], 48_000);
        tap.push(&[0.2; 4], 16_000);
        assert_eq!(tap.take(&mut out), 16_000);
        assert_eq!(out, vec![0.2; 4]);
    }

    #[test]
    fn silence_counts_only_after_something_was_said() {
        let tap = tap();
        let before = Instant::now();
        assert_eq!(tap.silence_since(before), None);
        std::thread::sleep(Duration::from_millis(3));
        tap.report_vad(Some(0.9), true);
        assert!(tap.silence_since(before).is_some());
        std::thread::sleep(Duration::from_millis(3));
        assert_eq!(tap.silence_since(Instant::now()), None);
    }

    #[test]
    fn every_setting_the_user_can_reach_plans_an_analyser() {
        let scales = [
            FftScale::Log,
            FftScale::Mel,
            FftScale::Erb,
            FftScale::Bark,
            FftScale::Chroma,
            FftScale::Linear,
            FftScale::Melog,
        ];
        for scale in scales {
            for (raw_bins, zero_padding, layers) in [(false, true, 1), (true, false, 3)] {
                let mut settings = Settings::default();
                settings.live_fft.scale = scale;
                settings.live_fft.raw_bins = raw_bins;
                settings.live_fft.zero_padding = zero_padding;
                settings.live_fft.multi_fft_layers = layers;
                // The awkward corner: a floor above the top of the axis.
                settings.live_fft.log_floor_hz = 5000.0;
                settings.live_fft.display_max_hz = 100.0;
                let plan = ScopePlan::new(&settings);
                let planned = ScopeEngine::new(plan.spectrum(48_000.0), plan.scope());
                assert!(planned.is_ok(), "{scale:?} raw={raw_bins}");
            }
        }
    }

    #[test]
    fn a_coefficient_becomes_the_matching_time_constant() {
        let mut settings = Settings::default();
        settings.live_fft.ballistics_mode = FftBallisticsMode::Coefficient;
        settings.live_fft.update_rate_hz = 50;
        settings.live_fft.attack = 0.0;
        settings.live_fft.release = 0.5;
        let ballistics = ScopePlan::new(&settings).ballistics();
        assert_eq!(ballistics.attack_milliseconds, 0.0);
        let kept = (-20.0 / ballistics.release_milliseconds).exp();
        assert!((kept - 0.5).abs() < 1e-4, "kept {kept}");
    }

    #[test]
    fn the_worker_publishes_frames_with_a_growing_sequence() {
        let tap = tap();
        let (mut worker, mut readers) =
            ScopeWorker::start(Arc::clone(&tap), &Settings::default()).expect("thread starts");
        worker.set_demand(ScopeDemand {
            scope: true,
            fft: true,
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seen = Vec::new();
        while seen.len() < 3 && Instant::now() < deadline {
            tap.push(&[0.25; 480], 48_000);
            std::thread::sleep(Duration::from_millis(5));
            let seq = readers.scope.read().seq;
            if seq > 0 && seen.last() != Some(&seq) {
                seen.push(seq);
            }
        }
        assert!(seen.len() >= 3, "frames arrived: {seen:?}");
        assert!(seen.is_sorted());
        assert!(readers.scope.read().active);
        assert!(!readers.fft.read().bins.is_empty());
    }
}
