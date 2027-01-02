//! The app's voice: the speech model, its playback, and the flag that keeps
//! every microphone from hearing it.
//!
//! Loading and synthesis block for seconds, so [`Voice::speak`] belongs on a
//! worker thread. Everything else returns at once.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use fs_audio::AudioPlayer;
use fs_core::{FsError, TtsEngine as _, TtsRequest};
use fs_engine::backend::ComputeBudgetManager;
use fs_engine::tts::{AudioCppTtsEngine, HalfDuplexHook, tts_runtime_library_path};
use fs_settings::{Accelerator, Settings, TtsSettings};

use super::desktop::SettingsCell;
use super::engines::preference;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a loaded voice model depends on.
#[derive(Clone, Debug, PartialEq)]
struct VoiceKey {
    model: PathBuf,
    family: Option<String>,
    backend: Accelerator,
}

impl VoiceKey {
    fn new(settings: &TtsSettings) -> Option<Self> {
        let model = settings.model_path.as_deref()?.trim();
        (!model.is_empty()).then(|| Self {
            model: PathBuf::from(model),
            family: settings.family.clone(),
            backend: settings.backend,
        })
    }
}

/// Whose turn it is to speak, and whether the microphone is paused for it.
/// Replacing an utterance ends the one before it, whose end must not open the
/// microphone while the new one plays.
struct Floor {
    /// The current utterance. The flag changes only under this lock.
    turn: Mutex<u64>,
    /// Read by the audio threads.
    muted: Arc<AtomicBool>,
}

impl Floor {
    fn new(muted: Arc<AtomicBool>) -> Self {
        Self {
            turn: Mutex::new(0),
            muted,
        }
    }

    /// Starts a new utterance; earlier ones are over.
    fn take(&self) -> u64 {
        let mut turn = lock(&self.turn);
        *turn += 1;
        self.muted.store(false, Ordering::Release);
        *turn
    }

    fn is_current(&self, ticket: u64) -> bool {
        *lock(&self.turn) == ticket
    }

    fn set_muted(&self, ticket: u64, muted: bool) -> bool {
        let turn = lock(&self.turn);
        let current = *turn == ticket;
        if current {
            self.muted.store(muted, Ordering::Release);
        }
        current
    }

    /// The utterance is about to be heard. `false` when it is no longer wanted.
    fn open(&self, ticket: u64, mute: bool) -> bool {
        self.set_muted(ticket, mute)
    }

    /// The utterance ended; the microphone listens again unless another speaks.
    fn close(&self, ticket: u64) -> bool {
        self.set_muted(ticket, false)
    }
}

/// Whether the app could speak, and why not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceState {
    NotInstalled(String),
    Ready(String),
    Failed(String),
}

pub struct Voice {
    app_data: PathBuf,
    settings: Arc<SettingsCell>,
    player: Arc<AudioPlayer>,
    floor: Arc<Floor>,
    /// Held while loading and synthesizing: one utterance at a time.
    work: Mutex<()>,
    /// Locked only to read or replace the handle, so cancelling never waits.
    loaded: Mutex<Option<(VoiceKey, Arc<AudioCppTtsEngine>)>>,
    failure: Mutex<Option<String>>,
}

impl Voice {
    /// `speaking` is set while the app can be heard and half duplex is on.
    pub fn new(
        app_data: PathBuf,
        settings: Arc<SettingsCell>,
        player: Arc<AudioPlayer>,
        speaking: Arc<AtomicBool>,
    ) -> Self {
        Self {
            app_data,
            settings,
            player,
            floor: Arc::new(Floor::new(speaking)),
            work: Mutex::new(()),
            loaded: Mutex::new(None),
            failure: Mutex::new(None),
        }
    }

    /// Looks at the disk, so ask from a worker thread.
    pub fn state(&self) -> VoiceState {
        voice_state(
            &tts_runtime_library_path(&self.app_data),
            &self.settings.get(),
            lock(&self.failure).clone(),
        )
    }

    /// Speaks `text`, replacing what is being said. Blocks until the audio is
    /// ready; `on_end` runs when playback is over, unless the utterance was
    /// stopped or replaced before.
    ///
    /// # Errors
    /// When there is no voice, or it cannot say this.
    pub fn speak(
        &self,
        text: &str,
        voice: Option<&str>,
        on_end: impl FnOnce() + Send + 'static,
    ) -> Result<(), FsError> {
        let ticket = self.floor.take();
        self.cancel_synthesis();
        self.player.stop_tts();
        let spoken = self.say(ticket, text, voice, on_end);
        // An utterance that was stopped has not failed.
        if self.floor.is_current(ticket) {
            *lock(&self.failure) = spoken.as_ref().err().map(ToString::to_string);
            spoken
        } else {
            Ok(())
        }
    }

    fn say(
        &self,
        ticket: u64,
        text: &str,
        voice: Option<&str>,
        on_end: impl FnOnce() + Send + 'static,
    ) -> Result<(), FsError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(FsError::new("tts.empty", "There is nothing to say"));
        }
        let _work = lock(&self.work);
        if !self.floor.is_current(ticket) {
            return Ok(());
        }
        let settings = self.settings.get();
        let engine = self.engine(&settings.tts)?;
        let voice = voice.unwrap_or(&settings.tts.voice_id).trim();
        let output = engine.synthesize(&TtsRequest {
            text: text.to_owned(),
            voice: (!voice.is_empty()).then(|| voice.to_owned()),
            speed: settings.tts.speed,
        })?;
        if !self.floor.open(ticket, settings.tts.half_duplex) {
            return Ok(());
        }
        let floor = Arc::clone(&self.floor);
        self.player.play_tts(
            output.samples,
            output.sample_rate,
            1,
            1.0,
            settings.app.output_device.as_deref(),
            Some(Box::new(move || {
                if floor.close(ticket) {
                    on_end();
                }
            })),
        );
        Ok(())
    }

    /// Stops speaking, whether the audio is playing or still being made.
    pub fn stop(&self) {
        self.floor.take();
        self.cancel_synthesis();
        self.player.stop_tts();
    }

    fn cancel_synthesis(&self) {
        // With nothing being synthesized there is nothing to cancel, and a
        // request made now could reach the next utterance.
        if self.work.try_lock().is_ok() {
            return;
        }
        let engine = lock(&self.loaded)
            .as_ref()
            .map(|(_, engine)| Arc::clone(engine));
        if let Some(engine) = engine
            && let Err(e) = engine.cancel()
        {
            log::debug!("The synthesis could not be cancelled: {e}");
        }
    }

    fn engine(&self, settings: &TtsSettings) -> Result<Arc<AudioCppTtsEngine>, FsError> {
        if !settings.enabled {
            return Err(FsError::new("tts.disabled", "The voice is switched off")
                .with_remedy("Switch it on under Models & AI"));
        }
        let key = VoiceKey::new(settings).ok_or_else(|| {
            FsError::new("tts.no_model", "No voice model is selected")
                .with_remedy("Choose a voice model under Models & AI")
        })?;
        if let Some((loaded, engine)) = lock(&self.loaded).as_ref()
            && *loaded == key
        {
            return Ok(Arc::clone(engine));
        }
        // Frees the old model before the new one needs the memory.
        *lock(&self.loaded) = None;
        let engine = Arc::new(AudioCppTtsEngine::load(
            &self.app_data,
            &key.model,
            key.family.as_deref(),
            settings.voice_id.clone(),
            preference(key.backend),
            &ComputeBudgetManager::default(),
            // Playback pauses the microphone, not the silent synthesis.
            HalfDuplexHook::new(),
        )?);
        *lock(&self.loaded) = Some((key, Arc::clone(&engine)));
        Ok(engine)
    }
}

fn voice_state(library: &Path, settings: &Settings, failure: Option<String>) -> VoiceState {
    if !library.is_file() {
        return VoiceState::NotInstalled(format!(
            "The voice runtime is not installed ({})",
            library.display()
        ));
    }
    let Some(key) = VoiceKey::new(&settings.tts) else {
        return VoiceState::NotInstalled("No voice model is selected".to_owned());
    };
    if !key.model.exists() {
        return VoiceState::Failed(format!(
            "The voice model is missing ({})",
            key.model.display()
        ));
    }
    match failure {
        Some(why) => VoiceState::Failed(why),
        None => VoiceState::Ready(
            key.model
                .file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_microphone_is_paused_exactly_while_the_app_is_heard() {
        let muted = Arc::new(AtomicBool::new(false));
        let floor = Floor::new(Arc::clone(&muted));
        let first = floor.take();
        assert!(!muted.load(Ordering::Acquire), "synthesis is silent");
        assert!(floor.open(first, true));
        assert!(muted.load(Ordering::Acquire));
        assert!(floor.close(first));
        assert!(!muted.load(Ordering::Acquire));
    }

    #[test]
    fn a_replaced_utterance_does_not_open_the_microphone() {
        let muted = Arc::new(AtomicBool::new(false));
        let floor = Floor::new(Arc::clone(&muted));
        let first = floor.take();
        assert!(floor.open(first, true));
        let second = floor.take();
        assert!(!floor.open(first, true), "the first one is over");
        assert!(floor.open(second, true));
        assert!(!floor.close(first));
        assert!(muted.load(Ordering::Acquire), "the second one is heard");
        assert!(floor.close(second));
        assert!(!muted.load(Ordering::Acquire));
    }

    #[test]
    fn full_duplex_never_pauses_the_microphone() {
        let muted = Arc::new(AtomicBool::new(false));
        let floor = Floor::new(Arc::clone(&muted));
        let turn = floor.take();
        assert!(floor.open(turn, false));
        assert!(!muted.load(Ordering::Acquire));
    }

    #[test]
    fn a_missing_voice_says_what_is_missing() {
        let settings = Settings::default();
        let missing = Path::new("missing").join("library");
        assert!(matches!(
            voice_state(&missing, &settings, None),
            VoiceState::NotInstalled(_)
        ));
        let voice = Voice::new(
            PathBuf::from("missing"),
            Arc::new(SettingsCell::new(Arc::new(settings))),
            Arc::new(AudioPlayer::new()),
            Arc::new(AtomicBool::new(false)),
        );
        let refused = voice.speak("hello", None, || {}).expect_err("no voice");
        assert_eq!(refused.code(), "tts.disabled");
    }
}
