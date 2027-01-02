//! [`AppRuntime`]: the headless application. Input goes in, [`RuntimeEvent`]s
//! come out, and the front end (window, tray, overlay) only reacts to them.
//!
//! The runtime owns the microphone and the state machine and is driven from one
//! thread. Transcription is slow, so stopping a take returns a [`PendingTake`]
//! to run on a worker; report the result with [`AppRuntime::finish_take`].

pub mod files;
pub mod fix;
pub mod live;
pub mod pipeline;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use fs_audio::{AudioRecorder, StreamRouter, StreamSlotReceiver, VadPolicy};
use fs_core::{FrameVad, FsError, Notice, NoticeSeverity, NoticeSource};
use fs_settings::{AfterInsert, DenoiseMode, InsertMethod, Settings};
use log::warn;

use crate::coordinator::{
    ClaimError, Effect, ExclusiveOwner, InputEdge, Stage, TakeKind, TranscriptionCoordinator,
};
use fix::{Correction, FixLastTake, add_to_dictionary};
use live::{LiveModeController, LiveSegment};
use pipeline::{Engines, Services, TakeContext, TakeOutcome};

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

/// See the module docs.
pub struct AppRuntime {
    settings: Arc<Settings>,
    services: Arc<Services>,
    engines: Option<Engines>,
    coordinator: TranscriptionCoordinator,
    capture: Box<dyn Capture>,
    /// Cancel flag of the take being recorded or processed.
    cancel: Arc<AtomicBool>,
    fix: FixLastTake,
    live: Option<LiveModeController>,
    live_audio: Vec<f32>,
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
            coordinator: TranscriptionCoordinator::new(),
            capture,
            cancel: Arc::new(AtomicBool::new(false)),
            fix: FixLastTake::default(),
            live: None,
            live_audio: Vec::new(),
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
        self.engines = engines;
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

    /// Call now and then to let an idle microphone close.
    pub fn idle_tick(&mut self, now: Instant) {
        if self.coordinator.stage() == Stage::Idle && self.live.is_none() {
            self.capture.close_if_idle(&self.settings, now);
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
        if let Ok(TakeOutcome::Delivered(delivery)) = result {
            self.fix.remember(delivery, now);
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
        self.coordinator.try_claim_exclusive(owner)
    }

    pub fn release(&mut self, owner: ExclusiveOwner) {
        self.coordinator.release_exclusive(owner);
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
                // While processing, the microphone is already closed.
                if !matches!(self.coordinator.stage(), Stage::Processing(_)) {
                    self.capture.cancel();
                }
                Some(RuntimeEvent::Cancelled(kind))
            }
            Effect::Refused(kind, owner) => Some(RuntimeEvent::Refused(kind, owner)),
        }
    }

    fn start_take(&mut self, kind: TakeKind) -> RuntimeEvent {
        self.cancel = Arc::new(AtomicBool::new(false));
        let started = if self.engines.is_some() {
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
        let take = self.capture.stop();
        let (Ok(take), Some(engines)) = (
            take.inspect_err(|e| {
                self.services.notices.raise(Notice::from_error(
                    NoticeSource::Audio,
                    NoticeSeverity::Error,
                    e,
                ));
            }),
            self.engines.clone(),
        ) else {
            // Nothing to process; free the state machine again.
            let next = self.coordinator.on_processing_finished();
            return next
                .and_then(|effect| self.apply(effect))
                .or(Some(RuntimeEvent::Cancelled(kind)));
        };
        Some(RuntimeEvent::Process(Box::new(PendingTake {
            context: TakeContext {
                kind,
                settings: Arc::clone(&self.settings),
                engines,
                app: self.services.desktop.foreground_app(),
                cancel: Arc::clone(&self.cancel),
            },
            take,
        })))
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
}
