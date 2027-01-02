//! What local agents can ask for. The door checked, granted and bounded every
//! request before it arrives here, on a thread of its own that may block.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fs_app::door::{DEFAULT_DICTATION_MS, DoorBackend, DoorGrants, DoorVerb};
use fs_app::session::files::{AudioDecoder as _, WavDecoder};
use fs_app::session::pipeline::Services;
use fs_core::FsError;
use fs_settings::Settings;
use fs_store::{DiskStatus, HistoryStore, StatisticsRange};
use serde::Serialize;
use serde_json::{Value, json};

use super::audio::ScopeTap;
use super::desktop::SettingsCell;
use super::engines::model_file;
use super::voice::Voice;
use super::{RuntimeCommand, UiEvent, UiSink, transcribe_samples};

/// A one-shot dictation ends after this much silence, once something was said.
const END_OF_SPEECH: Duration = Duration::from_millis(1500);
const SILENCE_POLL: Duration = Duration::from_millis(100);

/// The door cancels a started recording at its limit; this is the runtime's own
/// stop behind that.
const SESSION_BACKSTOP: Duration = Duration::from_secs(5);

const INDICATOR_TIMEOUT: Duration = Duration::from_secs(2);
const ANSWER_TIMEOUT: Duration = Duration::from_secs(10);

type Text = mpsc::Receiver<Result<String, FsError>>;

pub struct AppDoor {
    commands: mpsc::Sender<RuntimeCommand>,
    settings: Arc<SettingsCell>,
    ui: UiSink,
    tap: Arc<ScopeTap>,
    services: Arc<Services>,
    models: PathBuf,
    /// The text of a recording started with `DictateStart`.
    session: Mutex<Option<Text>>,
    voice: Option<Arc<Voice>>,
}

fn unsupported() -> FsError {
    FsError::new("door.unsupported", "This version cannot do that yet")
}

fn closing() -> FsError {
    FsError::new("app.closing", "The application is closing")
}

fn encode(value: impl Serialize) -> Result<Value, FsError> {
    serde_json::to_value(value).map_err(|e| FsError::new("door.encode", e.to_string()))
}

fn limit(max_duration_ms: Option<u64>) -> Duration {
    Duration::from_millis(max_duration_ms.unwrap_or(DEFAULT_DICTATION_MS))
}

impl AppDoor {
    pub fn new(
        commands: mpsc::Sender<RuntimeCommand>,
        settings: Arc<SettingsCell>,
        ui: UiSink,
        tap: Arc<ScopeTap>,
        services: Arc<Services>,
        models: PathBuf,
    ) -> Self {
        Self {
            commands,
            settings,
            ui,
            tap,
            services,
            models,
            session: Mutex::new(None),
            voice: None,
        }
    }

    /// Lets agents speak through the app's voice.
    pub fn with_voice(mut self, voice: Option<Arc<Voice>>) -> Self {
        self.voice = voice;
        self
    }

    fn voice(&self) -> Result<&Arc<Voice>, FsError> {
        self.voice.as_ref().ok_or_else(unsupported)
    }

    fn send(&self, command: RuntimeCommand) -> Result<(), FsError> {
        self.commands.send(command).map_err(|_| closing())
    }

    /// Asks the runtime thread and waits for its answer.
    fn ask<T>(
        &self,
        command: impl FnOnce(mpsc::Sender<T>) -> RuntimeCommand,
    ) -> Result<T, FsError> {
        let (reply, answer) = mpsc::channel();
        self.send(command(reply))?;
        answer.recv_timeout(ANSWER_TIMEOUT).map_err(|_| closing())
    }

    /// Starts a recording; its text arrives once it was stopped and transcribed.
    fn start(&self, limit: Duration) -> Result<Text, FsError> {
        let (text, answer) = mpsc::channel();
        self.ask(|started| RuntimeCommand::DoorStart {
            limit,
            started,
            text,
        })??;
        Ok(answer)
    }

    fn dictate_once(&self, limit: Duration) -> Result<Value, FsError> {
        let started = Instant::now();
        let text = self.start(limit)?;
        let mut stopping = false;
        loop {
            match text.recv_timeout(SILENCE_POLL) {
                Ok(text) => return Ok(json!({ "text": text? })),
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(closing()),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if !stopping
                && self
                    .tap
                    .silence_since(started)
                    .is_some_and(|silence| silence >= END_OF_SPEECH)
            {
                stopping = true;
                self.send(RuntimeCommand::DoorStop)?;
            }
        }
    }

    fn swap_session(&self, text: Option<Text>) -> Option<Text> {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *session, text)
    }

    fn history(&self) -> Result<&HistoryStore, FsError> {
        self.services
            .history
            .as_ref()
            .ok_or_else(|| FsError::new("history.unavailable", "The history is not available"))
    }

    fn list_models(&self) -> Result<Value, FsError> {
        let models: Vec<_> = fs_store::catalog()
            .iter()
            .map(|model| {
                model.to_model_info(&DiskStatus {
                    is_downloaded: model_file(&self.models, &model.id).is_some(),
                    is_downloading: false,
                    partial_size: 0,
                })
            })
            .collect();
        Ok(json!({
            "selected": self.settings.get().recognition.model,
            "models": encode(models)?,
        }))
    }

    fn statistics(&self, days: u32) -> Result<Value, FsError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
            * 1000.0;
        encode(self.history()?.summarize_statistics(StatisticsRange {
            start_ms: now - f64::from(days) * 86_400_000.0,
            end_ms: now,
        })?)
    }

    fn transcribe_file(&self, path: &Path, language: Option<&str>) -> Result<Value, FsError> {
        let samples = WavDecoder.decode_16k_mono(path)?;
        let lease = self.ask(RuntimeCommand::Claim)??;
        let mut settings = Settings::clone(&lease.settings);
        if let Some(language) = language {
            settings.recognition.selected_language = language.to_owned();
        }
        Ok(json!({ "text": transcribe_samples(&lease, &settings, &samples)? }))
    }
}

impl DoorBackend for AppDoor {
    fn grants(&self) -> DoorGrants {
        DoorGrants::from_settings(&self.settings.get())
    }

    fn set_mic_indicator(&self, on: bool) -> Result<(), FsError> {
        let (shown, answer) = mpsc::channel();
        (self.ui)(UiEvent::Indicator { on, shown });
        // Hiding needs no proof, and may be asked for while the app closes.
        if !on || answer.recv_timeout(INDICATOR_TIMEOUT) == Ok(true) {
            return Ok(());
        }
        Err(FsError::new(
            "door.indicator",
            "The microphone indicator could not be shown, so nothing was recorded",
        ))
    }

    fn perform(&self, verb: &DoorVerb) -> Result<Value, FsError> {
        match verb {
            DoorVerb::Status => self.ask(RuntimeCommand::Status),
            DoorVerb::Explain => Ok(json!({
                "status": self.ask(RuntimeCommand::Status)?,
                "notices": encode(self.services.notices.active())?,
                "failures": self.services.ledger.format_detail(),
            })),
            DoorVerb::ListModels => self.list_models(),
            DoorVerb::TranscribeFile { path, language } => {
                self.transcribe_file(Path::new(path), language.as_deref())
            }
            DoorVerb::ReadHistory {
                query: Some(query),
                limit,
            } => encode(self.history()?.search_entries(query, *limit)?),
            DoorVerb::ReadHistory { query: None, limit } => {
                encode(self.history()?.get_entries(None, Some(*limit))?)
            }
            DoorVerb::Stats { days } => self.statistics(*days),
            DoorVerb::DictateOnce { max_duration_ms } => self.dictate_once(limit(*max_duration_ms)),
            DoorVerb::DictateStart { max_duration_ms } => {
                let text = self.start(limit(*max_duration_ms) + SESSION_BACKSTOP)?;
                self.swap_session(Some(text));
                Ok(json!({ "recording": true }))
            }
            DoorVerb::DictateStop => {
                let text = self.swap_session(None);
                self.send(RuntimeCommand::DoorStop)?;
                match text {
                    Some(text) => {
                        let text = text.recv().map_err(|_| closing())??;
                        Ok(json!({ "text": text }))
                    }
                    // A one-shot dictation: its own caller gets the text.
                    None => Ok(json!({ "stopping": true })),
                }
            }
            DoorVerb::DictateCancel => {
                self.swap_session(None);
                self.send(RuntimeCommand::DoorCancel)?;
                Ok(json!({ "cancelled": true }))
            }
            DoorVerb::Ping => Ok(json!({})),
            DoorVerb::Speak { text, voice } => {
                let speaker = self.voice()?;
                let ui = Arc::clone(&self.ui);
                // First: a short utterance can be over before `speak` returns.
                (self.ui)(UiEvent::Speaking(true));
                // Answers once the audio is ready and playing.
                let spoken = speaker.speak(text, voice.as_deref(), move || {
                    ui(UiEvent::Speaking(false));
                });
                if spoken.is_err() {
                    (self.ui)(UiEvent::Speaking(false));
                }
                spoken?;
                Ok(json!({ "speaking": true }))
            }
            DoorVerb::StopSpeaking => {
                self.voice()?.stop();
                (self.ui)(UiEvent::Speaking(false));
                Ok(json!({ "speaking": false }))
            }
            DoorVerb::ModelSelect { .. } => Err(unsupported()),
        }
    }
}

#[cfg(test)]
mod tests {
    use fs_app::notices::NoticeManager;
    use fs_app::session::Desktop;
    use fs_core::FailureLedger;
    use fs_settings::{AfterInsert, InsertMethod};

    use super::*;

    struct NoDesktop;

    impl Desktop for NoDesktop {
        fn foreground_app(&self) -> Option<String> {
            None
        }

        fn insert(&self, _: &str, _: InsertMethod, _: AfterInsert) -> Result<(), FsError> {
            Ok(())
        }

        fn replace(
            &self,
            _: &str,
            _: &str,
            _: InsertMethod,
            _: AfterInsert,
        ) -> Result<(), FsError> {
            Ok(())
        }
    }

    fn door(ui: UiSink) -> (Arc<AppDoor>, mpsc::Receiver<RuntimeCommand>) {
        let settings = Arc::new(Settings::default());
        let (commands, inbox) = mpsc::channel();
        let services = Services {
            desktop: Arc::new(NoDesktop),
            cleanup: None,
            post_process: None,
            merge: None,
            history: None,
            app_data: PathBuf::from("missing"),
            notices: Arc::new(NoticeManager::new()),
            ledger: Arc::new(FailureLedger::new()),
        };
        let door = AppDoor::new(
            commands,
            Arc::new(SettingsCell::new(Arc::clone(&settings))),
            ui,
            Arc::new(ScopeTap::new(&settings)),
            Arc::new(services),
            PathBuf::from("missing"),
        );
        (Arc::new(door), inbox)
    }

    #[test]
    fn recording_needs_an_indicator_that_is_really_shown() {
        let answering = |shown: bool| -> UiSink {
            Arc::new(move |event: UiEvent| {
                if let UiEvent::Indicator { shown: reply, .. } = event {
                    let _ = reply.send(shown);
                }
            })
        };
        assert!(door(answering(true)).0.set_mic_indicator(true).is_ok());
        let (refusing, _inbox) = door(answering(false));
        let error = refusing.set_mic_indicator(true).expect_err("not shown");
        assert_eq!(error.code(), "door.indicator");
        assert!(refusing.set_mic_indicator(false).is_ok());
    }

    #[test]
    fn a_stopped_session_returns_its_text() {
        let (door, inbox) = door(Arc::new(|_: UiEvent| {}));
        let runtime = std::thread::spawn(move || {
            let mut text = None;
            while let Ok(command) = inbox.recv() {
                match command {
                    RuntimeCommand::DoorStart {
                        started,
                        text: reply,
                        ..
                    } => {
                        text = Some(reply);
                        started.send(Ok(())).expect("the door waits");
                    }
                    RuntimeCommand::DoorStop => {
                        let text: mpsc::Sender<_> = text.take().expect("started before");
                        text.send(Ok("hello".to_owned())).expect("the door waits");
                        return;
                    }
                    _ => panic!("unexpected command"),
                }
            }
        });
        let started = door.perform(&DoorVerb::DictateStart {
            max_duration_ms: None,
        });
        assert_eq!(started.expect("started")["recording"], true);
        let stopped = door.perform(&DoorVerb::DictateStop).expect("stopped");
        assert_eq!(stopped["text"], "hello");
        runtime.join().expect("the runtime ends");
    }

    #[test]
    fn a_closed_app_and_an_unknown_wish_are_errors() {
        let (door, inbox) = door(Arc::new(|_: UiEvent| {}));
        drop(inbox);
        let closed = door.perform(&DoorVerb::Status).expect_err("closed");
        assert_eq!(closed.code(), "app.closing");
        let unsupported = door.perform(&DoorVerb::StopSpeaking).expect_err("no voice");
        assert_eq!(unsupported.code(), "door.unsupported");
    }
}
