//! [`AppRuntime`]: the headless application. Input goes in, [`RuntimeEvent`]s
//! come out, and the front end (window, tray, overlay) only reacts to them.
//!
//! The runtime owns the microphone and the state machine and is driven from one
//! thread. Transcription is slow, so stopping a take returns a [`PendingTake`]
//! to run on a worker; report the result with [`AppRuntime::finish_take`].

pub mod direct_stream;
pub mod files;
pub mod fix;
pub mod live;
pub mod live_mode;
pub mod pipeline;
pub mod streaming;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use fs_audio::{AudioRecorder, StreamRouter, StreamSlotReceiver, VadPolicy};
use fs_core::{FrameVad, FsError, Notice, NoticeSeverity, NoticeSource};
use fs_settings::{AfterInsert, DenoiseMode, InsertMethod, Settings};
use log::{info, warn};

use crate::coordinator::{
    ClaimError, Effect, ExclusiveOwner, InputEdge, Stage, TakeKind, TranscriptionCoordinator,
};
use fix::{Correction, FixLastTake, add_to_dictionary};
use live::{LiveModeController, LiveSegment};
use live_mode::LiveModeSnapshot;
use pipeline::{Engines, Services, TakeContext, TakeOutcome};
use streaming::{LiveStreamEmitter, LiveStreamSink, LiveStreamSnapshot};

/// The application's hands: what the front end does to the desktop.
pub trait Desktop: Send + Sync {
    /// Executable name of the focused application.
    fn foreground_app(&self) -> Option<String>;

    /// Puts `text` at the caret.
    ///
    /// # Errors
    /// When the text could not be delivered.
    fn insert(&self, text: &str, method: InsertMethod, after: AfterInsert) -> Result<(), FsError>;

    /// Replaces `previous`, which was inserted last and still ends at the caret,
    /// with `text`.
    ///
    /// # Errors
    /// When the text could not be replaced.
    fn replace(
        &self,
        previous: &str,
        text: &str,
        method: InsertMethod,
        after: AfterInsert,
    ) -> Result<(), FsError>;
}

/// What one recording produced.
#[derive(Clone, Debug, Default)]
pub struct CapturedTake {
    /// Mono 16 kHz, silence already filtered out.
    pub samples: Vec<f32>,
    pub speech_ms: u64,
    /// From the start request to the first audio; 0 when unknown.
    pub first_sample_ms: u64,
    /// The microphone delivered nothing but zeros.
    pub input_silent: bool,
    /// The microphone's own signal, when `save_raw_audio` asks for it; it is
    /// then what History keeps.
    pub raw: Option<fs_audio::RecordedAudio>,
}

/// The microphone.
pub trait Capture: Send {
    /// # Errors
    /// When recording cannot start.
    fn start(&mut self, settings: &Settings) -> Result<(), FsError>;

    /// # Errors
    /// When the recording cannot be collected.
    fn stop(&mut self) -> Result<CapturedTake, FsError>;

    /// Ends the recording and throws it away.
    fn cancel(&mut self);

    /// Starts unfiltered capture that accumulates nothing; audio is collected
    /// with [`Self::drain_stream`].
    ///
    /// # Errors
    /// When recording cannot start.
    fn start_stream(&mut self, settings: &Settings) -> Result<(), FsError>;

    /// Appends the audio that arrived since the last call.
    fn drain_stream(&mut self, out: &mut Vec<f32>);

    /// Ends a stream, appending what was still in flight.
    fn stop_stream(&mut self, out: &mut Vec<f32>);

    /// Opens or releases the microphone to match the settings; with pre-roll on
    /// it stays open between takes.
    ///
    /// # Errors
    /// When the microphone cannot be opened.
    fn apply_settings(&mut self, settings: &Settings) -> Result<(), FsError>;

    /// Closes a microphone that has been idle too long.
    fn close_if_idle(&mut self, settings: &Settings, now: Instant);
}

/// [`Capture`] on `fs-audio`.
pub struct RecorderCapture {
    recorder: AudioRecorder,
    router: Arc<StreamRouter>,
    stream: Option<StreamSlotReceiver>,
    /// The configured device the open stream was built for.
    opened: Option<Option<String>>,
    /// Settings changed during a recording: the device to open once it ends.
    deferred: Option<Option<String>>,
    first_sample_ms: Arc<AtomicU64>,
    recording: bool,
    last_used: Instant,
}

fn audio_error(code: &'static str, error: impl std::fmt::Display) -> FsError {
    FsError::new(code, error.to_string()).with_remedy("Check the microphone and its permissions")
}

impl RecorderCapture {
    /// `recorder` carries the application's voice-detector and denoiser
    /// factories.
    #[must_use]
    pub fn new(recorder: AudioRecorder) -> Self {
        let router = Arc::new(StreamRouter::default());
        Self {
            recorder: recorder.with_stream_router(Arc::clone(&router)),
            router,
            stream: None,
            opened: None,
            deferred: None,
            first_sample_ms: Arc::new(AtomicU64::new(0)),
            recording: false,
            last_used: Instant::now(),
        }
    }

    fn open(&mut self, wanted: Option<String>) -> Result<(), FsError> {
        if self.opened.as_ref().is_some_and(|opened| *opened != wanted) {
            self.close();
        }
        let device = wanted.as_deref().and_then(|name| {
            let found = fs_audio::list_input_devices()
                .ok()?
                .into_iter()
                .find(|d| d.name == name)
                .map(|d| d.device);
            if found.is_none() {
                warn!("Microphone \"{name}\" was not found; using the default one");
            }
            found
        });
        self.recorder
            .open(device)
            .map_err(|e| audio_error("audio.open", e))?;
        self.opened = Some(wanted);
        Ok(())
    }

    fn close(&mut self) {
        if let Err(e) = self.recorder.close() {
            warn!("Could not close the microphone: {e}");
        }
        self.opened = None;
    }

    fn begin(&mut self, settings: &Settings, policy: VadPolicy, keep: bool) -> Result<(), FsError> {
        let input = &settings.input;
        self.recorder.set_vad_threshold(input.vad_threshold);
        self.recorder
            .set_denoise_enabled(input.denoise != DenoiseMode::Off);
        self.recorder.set_denoise_strength(input.denoise_strength);
        self.recorder.set_pre_roll_enabled(input.pre_roll_enabled);
        let requested = Instant::now();
        self.deferred = None;
        self.open(input.microphone.clone())?;
        let ready = self
            .recorder
            .start_with_options(
                policy,
                fs_audio::DEFAULT_SPEECH_PAUSE_HOLD_MS,
                keep && settings.advanced.save_raw_audio,
                !keep,
            )
            .map_err(|e| audio_error("audio.start", e))?;
        self.recording = true;
        // A new counter, so a late report from the previous take cannot land.
        self.first_sample_ms = Arc::new(AtomicU64::new(0));
        let slot = Arc::clone(&self.first_sample_ms);
        // One short-lived thread per take, ending with the first audio.
        std::thread::spawn(move || {
            if ready.recv().is_ok() {
                let waited = u64::try_from(requested.elapsed().as_millis()).unwrap_or(u64::MAX);
                slot.store(waited, Ordering::Relaxed);
            }
        });
        Ok(())
    }

    fn drain(&mut self, out: &mut Vec<f32>) {
        if let Some(stream) = &mut self.stream {
            while stream.drain_into(out, usize::MAX) > 0 {}
            if stream.take_overflowed() {
                warn!("Streaming audio was dropped: the consumer fell too far behind");
            }
        }
    }
}

impl Capture for RecorderCapture {
    fn start(&mut self, settings: &Settings) -> Result<(), FsError> {
        let policy = if settings.input.vad_enabled {
            VadPolicy::Offline
        } else {
            VadPolicy::Disabled
        };
        self.begin(settings, policy, true)
    }

    fn stop(&mut self) -> Result<CapturedTake, FsError> {
        self.recording = false;
        self.last_used = Instant::now();
        let take = match self.recorder.stop() {
            Ok(mut audio) => Ok(CapturedTake {
                samples: std::mem::take(&mut audio.stt_samples),
                speech_ms: self.recorder.speech_ms(),
                first_sample_ms: self.first_sample_ms.load(Ordering::Relaxed),
                input_silent: self.recorder.input_silent(),
                raw: (!audio.raw_samples.is_empty()).then_some(audio),
            }),
            Err(e) => Err(audio_error("audio.stop", e)),
        };
        // Only after the take is collected: reopening resets the recorder.
        if let Some(wanted) = self.deferred.take()
            && let Err(e) = self.open(wanted)
        {
            warn!("Could not open the newly selected microphone: {e}");
        }
        take
    }

    fn cancel(&mut self) {
        if let Err(e) = self.stop() {
            warn!("Could not cancel the recording: {e}");
        }
    }

    fn start_stream(&mut self, settings: &Settings) -> Result<(), FsError> {
        self.stream = self.router.open(0);
        let started = self.begin(settings, VadPolicy::Disabled, false);
        if started.is_err() {
            self.router.close(0);
            self.stream = None;
        }
        started
    }

    fn drain_stream(&mut self, out: &mut Vec<f32>) {
        self.drain(out);
    }

    fn stop_stream(&mut self, out: &mut Vec<f32>) {
        // Stopping flushes the resampler into the ring, so drain afterwards.
        self.cancel();
        self.drain(out);
        self.router.close(0);
        self.stream = None;
    }

    fn apply_settings(&mut self, settings: &Settings) -> Result<(), FsError> {
        let pre_roll = settings.input.pre_roll_enabled;
        self.recorder.set_pre_roll_enabled(pre_roll);
        self.deferred = None;
        if pre_roll {
            let wanted = settings.input.microphone.clone();
            if self.recording {
                // Reopening now would cut the recording off; `stop` does it.
                self.deferred = Some(wanted);
            } else {
                self.open(wanted)?;
            }
        }
        Ok(())
    }

    fn close_if_idle(&mut self, settings: &Settings, now: Instant) {
        let Some(timeout) = settings.input.mic_idle_timeout_secs else {
            return;
        };
        let idle = now.saturating_duration_since(self.last_used);
        if self.opened.is_some()
            && !self.recording
            && !settings.input.pre_roll_enabled
            && idle >= Duration::from_secs(u64::from(timeout))
        {
            self.close();
        }
    }
}

/// A stopped recording waiting to be transcribed.
pub struct PendingTake {
    pub context: TakeContext,
    pub take: CapturedTake,
}

impl PendingTake {
    /// Runs the whole pipeline; blocking, so call it from a worker thread.
    ///
    /// # Errors
    /// When the primary recognizer fails.
    pub fn run(&self, services: &Services) -> Result<TakeOutcome, FsError> {
        pipeline::run(services, &self.context, &self.take)
    }
}

/// What the front end has to do.
pub enum RuntimeEvent {
    /// The microphone is live: show the indicator.
    Recording(TakeKind),
    /// Run this on a worker thread.
    Process(Box<PendingTake>),
    Cancelled(TakeKind),
    /// Another job owns the microphone.
    Refused(TakeKind, ExclusiveOwner),
    /// Nothing is being recorded; a notice says why.
    StartFailed(TakeKind),
}

/// Audio captured while the speech model was still loading (P0-3).
struct DeferredTake {
    kind: TakeKind,
    settings: Arc<Settings>,
    app: Option<String>,
    cancel: Arc<AtomicBool>,
    take: CapturedTake,
}

/// See the module docs.
pub struct AppRuntime {
    settings: Arc<Settings>,
    services: Arc<Services>,
    engines: Option<Engines>,
    /// True while a speech model is being loaded in the background (P0-3).
    model_loading: bool,
    /// Stopped take buffered while waiting for engines to finish loading.
    deferred_take: Option<DeferredTake>,
    /// Last time the loaded engines were used or loaded, for P0-10 idle unload.
    last_engine_activity: Instant,
    /// Set to `true` when [`Self::idle_tick`] unloads the engines.
    unloaded_on_idle: bool,
    coordinator: TranscriptionCoordinator,
    capture: Box<dyn Capture>,
    /// Cancel flag of the take being recorded or processed.
    cancel: Arc<AtomicBool>,
    fix: FixLastTake,
    live: Option<LiveModeController>,
    live_audio: Vec<f32>,
    live_emitter: LiveStreamEmitter,
}

impl AppRuntime {
    #[must_use]
    pub fn new(
        settings: Arc<Settings>,
        services: Arc<Services>,
        capture: Box<dyn Capture>,
    ) -> Self {
        Self {
            settings,
            services,
            engines: None,
            model_loading: false,
            deferred_take: None,
            last_engine_activity: Instant::now(),
            unloaded_on_idle: false,
            coordinator: TranscriptionCoordinator::new(),
            capture,
            cancel: Arc::new(AtomicBool::new(false)),
            fix: FixLastTake::default(),
            live: None,
            live_audio: Vec::new(),
            live_emitter: LiveStreamEmitter::new(None),
        }
    }

    #[must_use]
    pub fn settings(&self) -> &Arc<Settings> {
        &self.settings
    }

    #[must_use]
    pub fn services(&self) -> &Arc<Services> {
        &self.services
    }

    #[must_use]
    pub fn engines(&self) -> Option<&Engines> {
        self.engines.as_ref()
    }

    #[must_use]
    pub fn stage(&self) -> Stage {
        self.coordinator.stage()
    }

    #[must_use]
    pub fn exclusive_owner(&self) -> Option<ExclusiveOwner> {
        self.coordinator.exclusive_owner()
    }

    /// When [`Self::on_deadline`] next has something to do.
    #[must_use]
    pub fn next_deadline(&self) -> Option<Instant> {
        self.coordinator.next_deadline()
    }

    /// Takes effect for the next take.
    ///
    /// # Errors
    /// When pre-roll is on and the microphone cannot be opened.
    pub fn set_settings(&mut self, settings: Arc<Settings>) -> Result<(), FsError> {
        self.settings = settings;
        self.capture.apply_settings(&self.settings)
    }

    /// The loaded recognizers; `None` while there is no model.
    pub fn set_engines(&mut self, engines: Option<Engines>) {
        if engines.is_some() {
            self.model_loading = false;
            self.last_engine_activity = Instant::now();
            self.unloaded_on_idle = false;
            self.services
                .notices
                .clear_matching(NoticeSource::Engine, Some("engine.loading_buffered"));
        }
        self.engines = engines;
    }

    /// Marks whether a speech model is currently loading in the background
    /// (P0-3). While `true`, recording is allowed to start before `engines`
    /// arrives; if loading later finishes without engines, any buffered take is
    /// aborted cleanly with a notice.
    pub fn set_model_loading(&mut self, loading: bool) {
        self.model_loading = loading;
        if !loading && self.engines.is_none() && self.deferred_take.take().is_some() {
            self.services
                .notices
                .clear_matching(NoticeSource::Engine, Some("engine.loading_buffered"));
            self.services.notices.raise(Notice::new(
                NoticeSource::Engine,
                "engine.load_failed",
                NoticeSeverity::Error,
                "The speech model failed to load; the recorded dictation could not be transcribed",
            ));
            self.coordinator.abort_processing();
        }
    }

    /// Whether a speech model is currently loading in the background.
    #[must_use]
    pub fn is_model_loading(&self) -> bool {
        self.model_loading
    }

    /// Whether a stopped take is buffered waiting for engines to finish loading.
    #[must_use]
    pub fn has_deferred_take(&self) -> bool {
        self.deferred_take.is_some()
    }

    /// Converts a buffered take into a [`PendingTake`] once [`Self::set_engines`]
    /// has provided loaded recognizers.
    pub fn take_deferred_take(&mut self) -> Option<PendingTake> {
        let engines = self.engines.clone()?;
        let deferred = self.deferred_take.take()?;
        self.last_engine_activity = Instant::now();
        self.services
            .notices
            .clear_matching(NoticeSource::Engine, Some("engine.loading_buffered"));
        Some(PendingTake {
            context: TakeContext {
                kind: deferred.kind,
                settings: deferred.settings,
                engines,
                app: deferred.app,
                cancel: deferred.cancel,
            },
            take: deferred.take,
        })
    }

    /// Convenience helper when a background model load finishes: installs
    /// `engines`, clears `model_loading`, and drains any buffered take into a
    /// [`RuntimeEvent::Process`] (or cancels it cleanly if loading failed).
    pub fn finish_model_loading(&mut self, engines: Option<Engines>) -> Option<RuntimeEvent> {
        self.set_engines(engines);
        if let Some(pending) = self.take_deferred_take() {
            return Some(RuntimeEvent::Process(Box::new(pending)));
        }
        if let Some(deferred) = self.deferred_take.as_ref() {
            let kind = deferred.kind;
            self.set_model_loading(false);
            return Some(RuntimeEvent::Cancelled(kind));
        }
        self.model_loading = false;
        None
    }

    /// Registers a sink to receive throttled (`<= 30 Hz`) [`LiveStreamSnapshot`]
    /// updates for `OverlayWindow` and `LiveCanvasView`.
    pub fn set_live_stream_sink(&mut self, sink: Option<LiveStreamSink>) {
        self.live_emitter.set_sink(sink);
    }

    #[must_use]
    pub fn live_stream_sink(&self) -> Option<&LiveStreamSink> {
        self.live_emitter.sink()
    }

    /// Emits a live streaming snapshot through the runtime's `<= 30 Hz`
    /// emitter (`final_frame = true` bypasses the throttle).
    pub fn emit_live_snapshot(
        &mut self,
        snapshot: LiveStreamSnapshot,
        final_frame: bool,
        now: Instant,
    ) -> bool {
        if final_frame {
            self.live_emitter.emit_final(snapshot, now)
        } else {
            self.live_emitter.emit(snapshot, now)
        }
    }

    /// Reports a GPU-to-CPU fallback on the runtime's notices and failure ledger.
    pub fn report_gpu_fallback(&self, model_id: &str, from_backend: &str, reason: &str) {
        pipeline::notify_gpu_fallback(&self.services, model_id, from_backend, reason);
    }

    /// Returns `true` (once) if [`Self::idle_tick`] unloaded the speech model
    /// since the last check.
    pub fn take_unloaded_on_idle(&mut self) -> bool {
        std::mem::take(&mut self.unloaded_on_idle)
    }

    /// Resets the engine idle timer to `now`.
    pub fn mark_engine_active(&mut self, now: Instant) {
        self.last_engine_activity = now;
    }

    /// The opt-in two seconds of audio from before the hotkey. The caller saves
    /// the changed settings.
    ///
    /// # Errors
    /// When the microphone cannot be opened; the setting is still changed.
    pub fn set_pre_roll(&mut self, enabled: bool) -> Result<(), FsError> {
        Arc::make_mut(&mut self.settings).input.pre_roll_enabled = enabled;
        self.capture.apply_settings(&self.settings)
    }

    /// Call now and then to close an idle microphone and unload idle speech
    /// models once `settings.recognition.unload_timeout_secs` has elapsed (P0-10).
    pub fn idle_tick(&mut self, now: Instant) {
        if self.coordinator.is_busy() || self.live.is_some() || self.deferred_take.is_some() {
            self.last_engine_activity = now;
            return;
        }
        self.capture.close_if_idle(&self.settings, now);
        if self.engines.is_some()
            && !self.model_loading
            && let Some(timeout_secs) = self.settings.recognition.unload_timeout_secs
            && timeout_secs > 0
            && now.saturating_duration_since(self.last_engine_activity)
                >= Duration::from_secs(u64::from(timeout_secs))
        {
            info!("Unloading speech model after {timeout_secs}s of inactivity");
            self.engines = None;
            self.unloaded_on_idle = true;
        }
    }

    /// A hotkey edge or an external trigger.
    pub fn handle_input(&mut self, edge: InputEdge, now: Instant) -> Option<RuntimeEvent> {
        let effect = self.coordinator.on_input(edge, now);
        effect.and_then(|effect| self.apply(effect))
    }

    /// Resolves a deferred key release.
    pub fn on_deadline(&mut self, now: Instant) -> Option<RuntimeEvent> {
        let effect = self.coordinator.on_deadline(now);
        effect.and_then(|effect| self.apply(effect))
    }

    /// The cancel hotkey.
    pub fn cancel(&mut self) -> Option<RuntimeEvent> {
        let effect = self.coordinator.cancel();
        effect.and_then(|effect| self.apply(effect))
    }

    /// A worker finished a [`PendingTake`]. The returned event starts the take
    /// that was requested in the meantime, if any.
    pub fn finish_take(
        &mut self,
        result: &Result<TakeOutcome, FsError>,
        now: Instant,
    ) -> Option<RuntimeEvent> {
        self.last_engine_activity = now;
        if let Ok(TakeOutcome::Delivered(delivery)) = result {
            self.fix.remember(delivery, now);
            if self.live_emitter.sink().is_some() {
                let words = delivery.text.split_whitespace().count();
                let snap = LiveStreamSnapshot {
                    committed_text: delivery.text.clone(),
                    partial_text: String::new(),
                    elapsed_ms: delivery.receipt.speech_ms,
                    word_count: words,
                    wpm: LiveStreamSnapshot::compute_wpm(words, delivery.receipt.speech_ms),
                    multi_stt_slots: Vec::new(),
                    merged_text: None,
                    failed_chunks: 0,
                };
                self.live_emitter.emit_final(snap, now);
            }
        }
        let effect = self.coordinator.on_processing_finished();
        effect.and_then(|effect| self.apply(effect))
    }

    /// The text Fix-Last-Take would edit.
    #[must_use]
    pub fn last_take(&self) -> Option<&str> {
        self.fix.last().map(|last| last.text.as_str())
    }

    /// Replaces the last inserted text, and adds words corrected for the second
    /// time to the dictionary. Returns them; the caller then saves
    /// [`Self::settings`].
    ///
    /// # Errors
    /// See [`FixLastTake::apply`].
    pub fn fix_last_take(
        &mut self,
        corrected: &str,
        now: Instant,
    ) -> Result<Vec<Correction>, FsError> {
        let learnt = self
            .fix
            .apply(self.services.desktop.as_ref(), corrected, now)?;
        if !learnt.is_empty() {
            let settings = Arc::make_mut(&mut self.settings);
            add_to_dictionary(&mut settings.recognition.custom_words, &learnt);
        }
        Ok(learnt)
    }

    /// Reserves the microphone and engine for a file batch or another job.
    ///
    /// # Errors
    /// While a dictation or another job is running.
    pub fn claim(&mut self, owner: ExclusiveOwner) -> Result<(), ClaimError> {
        self.coordinator.try_claim_exclusive(owner)?;
        self.last_engine_activity = Instant::now();
        Ok(())
    }

    pub fn release(&mut self, owner: ExclusiveOwner) {
        self.coordinator.release_exclusive(owner);
        self.last_engine_activity = Instant::now();
    }

    /// Starts a Live Mode session. `vad` only places the transcript's cuts.
    ///
    /// # Errors
    /// While something else is running, or when the session cannot be created.
    pub fn start_live_mode(&mut self, vad: Option<Box<dyn FrameVad>>) -> Result<(), FsError> {
        self.claim(ExclusiveOwner::LiveMode)
            .map_err(|e| FsError::new("live.busy", e.to_string()))?;
        let started = LiveModeController::start(
            &self.settings.live_mode,
            &self.services.app_data.join("live_mode"),
            vad,
        )
        .and_then(|controller| {
            self.capture.start_stream(&self.settings)?;
            Ok(controller)
        });
        match started {
            Ok(controller) => {
                self.live = Some(controller);
                Ok(())
            }
            Err(e) => {
                self.release(ExclusiveOwner::LiveMode);
                Err(e)
            }
        }
    }

    #[must_use]
    pub fn live_mode(&mut self) -> Option<&mut LiveModeController> {
        self.live.as_mut()
    }

    /// Point-in-time snapshot of the active Live Mode session, or an inactive
    /// default snapshot when Live Mode is not running.
    #[must_use]
    pub fn live_mode_snapshot(&self, now: Instant) -> LiveModeSnapshot {
        self.live
            .as_ref()
            .map_or_else(LiveModeSnapshot::default, |live| live.snapshot(now))
    }

    /// Exports the active Live Mode transcript to `target` as Markdown.
    ///
    /// # Errors
    /// When Live Mode is not running or `target` cannot be written.
    pub fn export_live_markdown(&self, target: &Path) -> Result<PathBuf, FsError> {
        let Some(live) = &self.live else {
            return Err(FsError::new("live.inactive", "Live Mode is not running"));
        };
        live.export_markdown(target)
    }

    /// Moves captured audio to disk and returns the next segment to transcribe.
    /// Call several times a second while Live Mode runs.
    ///
    /// # Errors
    /// When the audio cannot be written.
    pub fn pump_live(&mut self) -> Result<Option<LiveSegment>, FsError> {
        let Some(live) = &mut self.live else {
            return Ok(None);
        };
        self.live_audio.clear();
        self.capture.drain_stream(&mut self.live_audio);
        live.feed(&self.live_audio)?;
        Ok(live.next_segment())
    }

    /// Ends Live Mode. The controller is handed back with the last segment, so
    /// outstanding texts can still be completed on it.
    ///
    /// # Errors
    /// When the last audio cannot be written. The microphone is released either
    /// way.
    pub fn stop_live_mode(
        &mut self,
    ) -> Result<Option<(LiveModeController, Option<LiveSegment>)>, FsError> {
        let Some(mut live) = self.live.take() else {
            return Ok(None);
        };
        self.live_audio.clear();
        self.capture.stop_stream(&mut self.live_audio);
        self.release(ExclusiveOwner::LiveMode);
        live.feed(&self.live_audio)?;
        let last = live.stop()?;
        Ok(Some((live, last)))
    }

    fn apply(&mut self, effect: Effect) -> Option<RuntimeEvent> {
        match effect {
            Effect::Start(kind) => Some(self.start_take(kind)),
            Effect::Stop(kind) => self.stop_take(kind),
            Effect::Cancel(kind) => {
                self.cancel.store(true, Ordering::Release);
                self.live_emitter.reset();
                if self.deferred_take.take().is_some() {
                    self.services
                        .notices
                        .clear_matching(NoticeSource::Engine, Some("engine.loading_buffered"));
                    self.coordinator.abort_processing();
                } else if !matches!(self.coordinator.stage(), Stage::Processing(_)) {
                    // While processing, the microphone is already closed.
                    self.capture.cancel();
                }
                Some(RuntimeEvent::Cancelled(kind))
            }
            Effect::Refused(kind, owner) => Some(RuntimeEvent::Refused(kind, owner)),
        }
    }

    fn start_take(&mut self, kind: TakeKind) -> RuntimeEvent {
        self.cancel = Arc::new(AtomicBool::new(false));
        self.live_emitter.reset();
        let can_record = self.engines.is_some() || self.model_loading;
        let started = if can_record {
            self.capture.start(&self.settings)
        } else {
            Err(
                FsError::new("engine.no_model", "No speech model is selected")
                    .with_remedy("Pick a model in the settings"),
            )
        };
        self.coordinator.on_start_result(kind, started.is_ok());
        match started {
            Ok(()) => {
                self.last_engine_activity = Instant::now();
                self.services.notices.clear(NoticeSource::Audio);
                RuntimeEvent::Recording(kind)
            }
            Err(e) => {
                let source = if e.code() == "engine.no_model" {
                    NoticeSource::Engine
                } else {
                    NoticeSource::Audio
                };
                self.services
                    .notices
                    .raise(Notice::from_error(source, NoticeSeverity::Error, &e));
                RuntimeEvent::StartFailed(kind)
            }
        }
    }

    fn stop_take(&mut self, kind: TakeKind) -> Option<RuntimeEvent> {
        let take = match self.capture.stop() {
            Ok(take) => take,
            Err(e) => {
                self.services.notices.raise(Notice::from_error(
                    NoticeSource::Audio,
                    NoticeSeverity::Error,
                    &e,
                ));
                let next = self.coordinator.on_processing_finished();
                return next
                    .and_then(|effect| self.apply(effect))
                    .or(Some(RuntimeEvent::Cancelled(kind)));
            }
        };
        if let Some(engines) = self.engines.clone() {
            self.last_engine_activity = Instant::now();
            return Some(RuntimeEvent::Process(Box::new(PendingTake {
                context: TakeContext {
                    kind,
                    settings: Arc::clone(&self.settings),
                    engines,
                    app: self.services.desktop.foreground_app(),
                    cancel: Arc::clone(&self.cancel),
                },
                take,
            })));
        }
        if self.model_loading {
            self.deferred_take = Some(DeferredTake {
                kind,
                settings: Arc::clone(&self.settings),
                app: self.services.desktop.foreground_app(),
                cancel: Arc::clone(&self.cancel),
                take,
            });
            self.services.notices.raise(Notice::new(
                NoticeSource::Engine,
                "engine.loading_buffered",
                NoticeSeverity::Info,
                "Recording saved; waiting for the speech model to finish loading",
            ));
            return None;
        }
        // Nothing to process; free the state machine again.
        let next = self.coordinator.on_processing_finished();
        next.and_then(|effect| self.apply(effect))
            .or(Some(RuntimeEvent::Cancelled(kind)))
    }
}

/// Stand-ins for the recognizer and the desktop, shared by the session tests.
#[cfg(test)]
pub(crate) mod testing {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use fs_core::{FailureLedger, FsError, SttEngine, SttOptions, SttOutput};
    use fs_settings::{AfterInsert, InsertMethod};

    use super::Desktop;
    use super::pipeline::Services;
    use crate::notices::NoticeManager;

    /// Hears the same text in everything.
    pub(crate) struct FakeEngine(pub &'static str);

    impl SttEngine for FakeEngine {
        fn model_id(&self) -> &str {
            "fake"
        }

        fn transcribe(&self, _: &[f32], _: &SttOptions) -> fs_core::Result<SttOutput> {
            Ok(SttOutput {
                text: self.0.to_owned(),
                ..SttOutput::default()
            })
        }
    }

    #[derive(Default)]
    pub(crate) struct FakeDesktop {
        pub log: Mutex<Vec<String>>,
        /// The focused application; "Code.exe" until set.
        pub focus: Mutex<Option<String>>,
    }

    impl Desktop for FakeDesktop {
        fn foreground_app(&self) -> Option<String> {
            let focus = self.focus.lock().unwrap().clone();
            Some(focus.unwrap_or_else(|| "Code.exe".to_owned()))
        }

        fn insert(&self, text: &str, _: InsertMethod, _: AfterInsert) -> Result<(), FsError> {
            self.log.lock().unwrap().push(format!("insert {text}"));
            Ok(())
        }

        fn replace(
            &self,
            previous: &str,
            text: &str,
            _: InsertMethod,
            _: AfterInsert,
        ) -> Result<(), FsError> {
            self.log
                .lock()
                .unwrap()
                .push(format!("replace {previous} -> {text}"));
            Ok(())
        }
    }

    /// Services with no language model and no History.
    pub(crate) fn services(app_data: &Path, desktop: Arc<FakeDesktop>) -> Services {
        Services {
            desktop,
            cleanup: None,
            post_process: None,
            merge: None,
            history: None,
            app_data: app_data.to_path_buf(),
            notices: Arc::new(NoticeManager::new()),
            ledger: Arc::new(FailureLedger::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{FakeDesktop, FakeEngine, services};
    use super::*;
    use crate::util::TempDir;

    struct FakeCapture(u64);

    impl Capture for FakeCapture {
        fn start(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn stop(&mut self) -> Result<CapturedTake, FsError> {
            Ok(CapturedTake {
                samples: vec![0.1; 16_000],
                speech_ms: self.0,
                ..CapturedTake::default()
            })
        }

        fn cancel(&mut self) {}

        fn start_stream(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn drain_stream(&mut self, _: &mut Vec<f32>) {}

        fn stop_stream(&mut self, _: &mut Vec<f32>) {}

        fn apply_settings(&mut self, _: &Settings) -> Result<(), FsError> {
            Ok(())
        }

        fn close_if_idle(&mut self, _: &Settings, _: Instant) {}
    }

    fn runtime(dir: &TempDir, speech_ms: u64) -> (AppRuntime, Arc<FakeDesktop>) {
        let desktop = Arc::new(FakeDesktop::default());
        let services = Arc::new(services(dir.path(), desktop.clone()));
        let runtime = AppRuntime::new(
            Arc::new(Settings::default()),
            services,
            Box::new(FakeCapture(speech_ms)),
        );
        (runtime, desktop)
    }

    fn engines() -> Engines {
        Engines {
            primary: Arc::new(FakeEngine("hello world")),
            extras: Vec::new(),
        }
    }

    fn dictate(runtime: &mut AppRuntime, t: Instant) -> TakeOutcome {
        let edge = InputEdge::external(TakeKind::Dictate);
        assert!(matches!(
            runtime.handle_input(edge, t),
            Some(RuntimeEvent::Recording(_))
        ));
        let Some(RuntimeEvent::Process(pending)) = runtime.handle_input(edge, t) else {
            panic!("the second trigger stops");
        };
        let result = pending.run(runtime.services());
        runtime.finish_take(&result, t);
        result.unwrap()
    }

    #[test]
    fn a_take_is_delivered_and_can_be_fixed() {
        let dir = TempDir::new("runtime");
        let (mut runtime, desktop) = runtime(&dir, 1000);
        runtime.set_engines(Some(engines()));
        let t = Instant::now();
        let TakeOutcome::Delivered(delivery) = dictate(&mut runtime, t) else {
            panic!("expected text");
        };
        assert_eq!(delivery.app.as_deref(), Some("Code.exe"));
        assert_eq!(runtime.last_take(), Some(delivery.text.as_str()));

        runtime.fix_last_take("Hello, world.", t).unwrap();
        assert_eq!(runtime.last_take(), Some("Hello, world."));
        let log = desktop.log.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert!(log[1].ends_with("-> Hello, world."), "{log:?}");
    }

    #[test]
    fn fix_follows_the_application_that_got_the_text() {
        let dir = TempDir::new("runtime-focus");
        let (mut runtime, desktop) = runtime(&dir, 1000);
        runtime.set_engines(Some(engines()));
        let t = Instant::now();
        let edge = InputEdge::external(TakeKind::Dictate);
        runtime.handle_input(edge, t);
        let Some(RuntimeEvent::Process(pending)) = runtime.handle_input(edge, t) else {
            panic!("the second trigger stops");
        };
        // Focus moves while the take is being transcribed.
        *desktop.focus.lock().unwrap() = Some("Slack.exe".to_owned());
        let result = pending.run(runtime.services());
        runtime.finish_take(&result, t);
        let Ok(TakeOutcome::Delivered(delivery)) = result else {
            panic!("expected text");
        };
        assert_eq!(delivery.app.as_deref(), Some("Code.exe"));
        assert_eq!(delivery.inserted_into.as_deref(), Some("Slack.exe"));

        *desktop.focus.lock().unwrap() = None;
        let refused = runtime.fix_last_take("Hello, world.", t).unwrap_err();
        assert_eq!(refused.code(), "fix.other_app");
        *desktop.focus.lock().unwrap() = Some("Slack.exe".to_owned());
        runtime.fix_last_take("Hello, world.", t).unwrap();
    }

    #[test]
    fn silence_never_reaches_a_recognizer() {
        let dir = TempDir::new("runtime-silence");
        let (mut runtime, desktop) = runtime(&dir, 50);
        runtime.set_engines(Some(engines()));
        assert_eq!(dictate(&mut runtime, Instant::now()), TakeOutcome::NoSpeech);
        assert!(desktop.log.lock().unwrap().is_empty());
    }

    #[test]
    fn without_a_model_nothing_records() {
        let dir = TempDir::new("runtime-no-model");
        let (mut runtime, _) = runtime(&dir, 1000);
        let event = runtime.handle_input(InputEdge::external(TakeKind::Dictate), Instant::now());
        assert!(matches!(event, Some(RuntimeEvent::StartFailed(_))));
        assert_eq!(runtime.stage(), Stage::Idle);
        assert!(runtime.services().notices.headline().is_some());
    }

    #[test]
    fn recording_allowed_while_model_loading_and_buffers_until_ready() {
        let dir = TempDir::new("runtime-loading");
        let (mut runtime, desktop) = runtime(&dir, 1000);
        let t = Instant::now();

        runtime.set_model_loading(true);
        let edge = InputEdge::external(TakeKind::Dictate);
        assert!(matches!(
            runtime.handle_input(edge, t),
            Some(RuntimeEvent::Recording(TakeKind::Dictate))
        ));
        assert_eq!(runtime.stage(), Stage::Recording(TakeKind::Dictate));

        // Stopping before engines arrive buffers the audio instead of losing it.
        assert!(runtime.handle_input(edge, t).is_none());
        assert!(runtime.has_deferred_take());
        assert_eq!(runtime.stage(), Stage::Processing(TakeKind::Dictate));

        // Once the model finishes loading, the buffered take runs and delivers.
        let Some(RuntimeEvent::Process(pending)) = runtime.finish_model_loading(Some(engines()))
        else {
            panic!("buffered take should drain into Process");
        };
        assert!(!runtime.has_deferred_take());
        assert!(!runtime.is_model_loading());
        let result = pending.run(runtime.services());
        runtime.finish_take(&result, t);
        assert!(matches!(result, Ok(TakeOutcome::Delivered(_))));
        assert_eq!(runtime.stage(), Stage::Idle);
        assert_eq!(desktop.log.lock().unwrap().len(), 1);
    }

    #[test]
    fn buffered_take_aborts_cleanly_if_model_load_fails_or_cancels() {
        let dir = TempDir::new("runtime-loading-fail");
        let (mut runtime, _) = runtime(&dir, 1000);
        let t = Instant::now();
        let edge = InputEdge::external(TakeKind::Dictate);

        runtime.set_model_loading(true);
        assert!(matches!(
            runtime.handle_input(edge, t),
            Some(RuntimeEvent::Recording(_))
        ));
        assert!(runtime.handle_input(edge, t).is_none());
        assert!(runtime.has_deferred_take());

        // Model load fails -> returns Cancelled, clears buffer, returns to Idle.
        let ev = runtime.finish_model_loading(None);
        assert!(matches!(
            ev,
            Some(RuntimeEvent::Cancelled(TakeKind::Dictate))
        ));
        assert!(!runtime.has_deferred_take());
        assert_eq!(runtime.stage(), Stage::Idle);
        assert!(
            runtime
                .services()
                .notices
                .active()
                .iter()
                .any(|n| n.code.as_str() == "engine.load_failed")
        );

        // User cancel while buffered also returns cleanly to Idle.
        runtime.set_model_loading(true);
        assert!(matches!(
            runtime.handle_input(edge, t),
            Some(RuntimeEvent::Recording(_))
        ));
        assert!(runtime.handle_input(edge, t).is_none());
        assert!(matches!(
            runtime.cancel(),
            Some(RuntimeEvent::Cancelled(TakeKind::Dictate))
        ));
        assert!(!runtime.has_deferred_take());
        assert_eq!(runtime.stage(), Stage::Idle);
    }

    #[test]
    fn idle_tick_unloads_engines_after_timeout_and_skips_when_busy_or_disabled() {
        let dir = TempDir::new("runtime-idle-unload");
        let (mut runtime, _) = runtime(&dir, 1000);
        let mut settings = Settings::default();
        settings.recognition.unload_timeout_secs = Some(60);
        runtime.set_settings(Arc::new(settings.clone())).unwrap();
        runtime.set_engines(Some(engines()));

        let t0 = Instant::now();
        runtime.mark_engine_active(t0);

        // Before timeout: stays loaded.
        runtime.idle_tick(t0 + Duration::from_secs(59));
        assert!(runtime.engines().is_some());
        assert!(!runtime.take_unloaded_on_idle());

        // Busy (exclusive file lease): never unloads even past timeout.
        runtime.claim(ExclusiveOwner::FileTranscription).unwrap();
        runtime.idle_tick(t0 + Duration::from_secs(120));
        assert!(runtime.engines().is_some());
        runtime.release(ExclusiveOwner::FileTranscription);

        // Once idle past timeout: unloads and signals once.
        let t_idle = Instant::now();
        runtime.mark_engine_active(t_idle);
        runtime.idle_tick(t_idle + Duration::from_secs(60));
        assert!(runtime.engines().is_none());
        assert!(runtime.take_unloaded_on_idle());
        assert!(!runtime.take_unloaded_on_idle());

        // Disabled (None): never unloads.
        settings.recognition.unload_timeout_secs = None;
        runtime.set_settings(Arc::new(settings)).unwrap();
        runtime.set_engines(Some(engines()));
        let t2 = Instant::now();
        runtime.mark_engine_active(t2);
        runtime.idle_tick(t2 + Duration::from_secs(3600));
        assert!(runtime.engines().is_some());
    }

    #[test]
    fn live_stream_sink_receives_throttled_updates_and_final_take_delivery() {
        let dir = TempDir::new("runtime-stream-sink");
        let (mut runtime, _) = runtime(&dir, 1000);
        runtime.set_engines(Some(engines()));

        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let store = Arc::clone(&seen);
        runtime.set_live_stream_sink(Some(Arc::new(move |snap| {
            store.lock().unwrap().push(snap);
        })));

        let t0 = Instant::now();
        assert!(runtime.emit_live_snapshot(
            LiveStreamSnapshot {
                partial_text: "hel".to_owned(),
                ..LiveStreamSnapshot::default()
            },
            false,
            t0
        ));
        assert!(!runtime.emit_live_snapshot(
            LiveStreamSnapshot {
                partial_text: "hello".to_owned(),
                ..LiveStreamSnapshot::default()
            },
            false,
            t0 + Duration::from_millis(10)
        ));

        let _ = dictate(&mut runtime, t0 + Duration::from_millis(15));
        let snaps = seen.lock().unwrap();
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].partial_text, "hel");
        assert_eq!(snaps[1].committed_text, "hello world");
    }
}
