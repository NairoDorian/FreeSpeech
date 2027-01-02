//! Text while the user is still speaking: the preview of a dictation, and the
//! segments of a Live Mode session.
//!
//! Both run on threads that exist only for their recording, and hand their
//! text to the runtime thread as messages.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use fs_app::coordinator::TakeKind;
use fs_app::session::live::{LiveModeController, LiveSegment};
use fs_app::session::live_mode::LiveModeSnapshot;
use fs_app::session::pipeline::{Engines, transcribe_all};
use fs_app::session::streaming::{LiveStreamSnapshot, MultiSttSlotSnapshot, MultiSttSlotStatus};
use fs_audio::ChunkTap;
use fs_core::{FailureLedger, FsError};
use fs_engine::TranscribeEngine;
use fs_engine::streaming::StreamConfig;
use fs_settings::Settings;

use super::RuntimeCommand;

/// How often a preview hands the collected speech to the recognizer. The
/// recognizer answers each time at most once, so this also bounds the updates.
const PREVIEW_TICK: Duration = Duration::from_millis(40);

/// How often a Live Mode session writes its audio and looks for a segment.
pub const LIVE_TICK: Duration = Duration::from_millis(200);

/// How often the clock of a Live Mode session is shown.
const LIVE_SHOW: Duration = Duration::from_secs(1);

/* ───────────────────────── Dictation preview ───────────────────────── */

/// A live decode of the recording beside the real one, which runs at the end.
/// Dropping it ends the thread.
pub struct Preview {
    _stop: mpsc::Sender<()>,
}

/// The stream's settings for the primary recognizer.
fn stream_config(model_id: &str, settings: &Settings, ledger: &Arc<FailureLedger>) -> StreamConfig {
    let recognition = &settings.recognition;
    let language = recognition.selected_language.trim();
    let automatic = language.is_empty() || language.eq_ignore_ascii_case("auto");
    StreamConfig {
        language: (!automatic).then(|| language.to_owned()),
        allowed_languages: if automatic {
            recognition.spoken_languages.clone()
        } else {
            Vec::new()
        },
        translate_to_english: recognition.translate_to_english,
        custom_words: recognition.custom_words.clone(),
        ..StreamConfig::with_ledger(model_id, Arc::clone(ledger))
    }
}

impl Preview {
    /// Starts decoding what `tap` hears from now on. `take` comes back with
    /// every text, so a late one can be told from the next take's.
    pub fn start(
        engine: Arc<TranscribeEngine>,
        model_id: &str,
        tap: Arc<ChunkTap>,
        settings: &Settings,
        ledger: &Arc<FailureLedger>,
        take: u64,
        commands: mpsc::Sender<RuntimeCommand>,
    ) -> std::io::Result<Self> {
        let config = stream_config(model_id, settings, ledger);
        let (stop, stopped) = mpsc::channel::<()>();
        // Before the thread runs, so no word is missed while it starts.
        let token = tap.begin();
        let listening = Arc::clone(&tap);
        let spawned = std::thread::Builder::new()
            .name("live-preview".to_owned())
            .spawn(move || {
                let tap = &listening;
                if let Err(e) = preview(&engine, config, tap, token, take, commands, &stopped) {
                    // The take itself is transcribed at its end either way.
                    log::warn!("No live preview for this take: {e}");
                }
                listening.end(token);
            });
        if let Err(e) = spawned {
            tap.end(token);
            return Err(e);
        }
        Ok(Self { _stop: stop })
    }
}

fn preview(
    engine: &TranscribeEngine,
    config: StreamConfig,
    tap: &ChunkTap,
    token: u64,
    take: u64,
    commands: mpsc::Sender<RuntimeCommand>,
    stopped: &mpsc::Receiver<()>,
) -> Result<(), FsError> {
    let stream = engine.start_stream(config, move |heard| {
        let _ = commands.send(RuntimeCommand::PreviewText {
            take,
            committed: heard.committed,
            partial: heard.tentative,
        });
    })?;
    let mut heard = Vec::new();
    // Nothing is ever sent: the owner drops its end when the recording stops.
    while stopped.recv_timeout(PREVIEW_TICK) == Err(mpsc::RecvTimeoutError::Timeout) {
        heard.clear();
        if tap.take_into(token, &mut heard) > 0 {
            stream.try_feed(Arc::from(heard.as_slice()))?;
        }
    }
    stream.cancel();
    Ok(())
}

/// What the overlay shows of a take that is being recorded or processed.
pub fn take_snapshot(
    kind: TakeKind,
    engines: Option<&Engines>,
    committed: String,
    partial: String,
    elapsed: Duration,
    status: &MultiSttSlotStatus,
) -> LiveStreamSnapshot {
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let word_count = LiveStreamSnapshot::compute_word_count(&committed, &partial);
    let multi_stt_slots = match engines {
        Some(engines) if kind == TakeKind::MultiStt => {
            let extras = engines
                .extras
                .iter()
                .map(|extra| (extra.slot + 2, extra.engine.model_id()));
            std::iter::once((1, engines.primary.model_id()))
                .chain(extras)
                .map(|(number, model_id)| MultiSttSlotSnapshot {
                    model_id: model_id.to_owned(),
                    label: format!("Model {number}"),
                    text: String::new(),
                    status: status.clone(),
                })
                .collect()
        }
        _ => Vec::new(),
    };
    LiveStreamSnapshot {
        committed_text: committed,
        partial_text: partial,
        elapsed_ms,
        word_count,
        wpm: LiveStreamSnapshot::compute_wpm(word_count, elapsed_ms),
        multi_stt_slots,
        merged_text: None,
        failed_chunks: 0,
    }
}

/* ───────────────────────── Live Mode ───────────────────────── */

/// A Live Mode session, from its start until the last segment is written.
pub struct LiveSession {
    /// Tells a late text from one of the next session.
    pub id: u64,
    /// `None` once the recording stopped; the thread then ends by itself.
    segments: Option<mpsc::Sender<LiveSegment>>,
    /// Segments whose text has not come back yet.
    outstanding: usize,
    /// The session after the recording stopped; the runtime owns it before.
    stopped: Option<LiveModeController>,
    shown: Option<Instant>,
}

impl LiveSession {
    /// Starts the thread that transcribes this session's segments.
    pub fn start(
        id: u64,
        settings: Arc<Settings>,
        engines: Engines,
        ledger: Arc<FailureLedger>,
        commands: mpsc::Sender<RuntimeCommand>,
    ) -> std::io::Result<Self> {
        let (segments, inbox) = mpsc::channel::<LiveSegment>();
        std::thread::Builder::new()
            .name("live-stt".to_owned())
            .spawn(move || {
                while let Ok(segment) = inbox.recv() {
                    let text = transcribe_all(
                        &settings,
                        &engines,
                        false,
                        &segment.samples,
                        settings.text.remove_fillers,
                        &ledger,
                    )
                    .map(|heard| heard.primary().to_owned())
                    .inspect_err(|e| {
                        log::error!("A Live Mode segment was not transcribed: {e}");
                        ledger.record("live-mode", e);
                    })
                    // The audio is in the session's folder; the text goes on.
                    .unwrap_or_default();
                    let answer = RuntimeCommand::SegmentText {
                        session: id,
                        seq: segment.seq,
                        text,
                    };
                    if commands.send(answer).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            id,
            segments: Some(segments),
            outstanding: 0,
            stopped: None,
            shown: None,
        })
    }

    pub fn is_recording(&self) -> bool {
        self.segments.is_some()
    }

    /// Whether texts are still on their way.
    pub fn is_finishing(&self) -> bool {
        self.segments.is_none() && self.outstanding > 0
    }

    pub fn transcribe(&mut self, segment: LiveSegment) {
        if let Some(segments) = &self.segments
            && segments.send(segment).is_ok()
        {
            self.outstanding += 1;
        }
    }

    /// The recording is over. `last` is still transcribed.
    pub fn stop(&mut self, session: LiveModeController, last: Option<LiveSegment>) {
        if let Some(last) = last {
            self.transcribe(last);
        }
        self.segments = None;
        self.stopped = Some(session);
    }

    /// Ends without a session to complete: it could not be closed.
    pub fn abandon(&mut self) {
        self.segments = None;
        self.outstanding = 0;
    }

    /// Writes a segment's text. `active` is the session while it records.
    pub fn complete(
        &mut self,
        active: Option<&mut LiveModeController>,
        seq: u64,
        text: &str,
    ) -> Result<(), FsError> {
        self.outstanding = self.outstanding.saturating_sub(1);
        self.shown = None;
        match active.or(self.stopped.as_mut()) {
            Some(session) => session.complete(seq, text).map(drop),
            None => Ok(()),
        }
    }

    /// Whether the clock should be shown again.
    pub fn is_due(&mut self, now: Instant) -> bool {
        let due = self
            .shown
            .is_none_or(|at| now.saturating_duration_since(at) >= LIVE_SHOW);
        if due {
            self.shown = Some(now);
        }
        due
    }

    /// The stopped session as it is now.
    pub fn snapshot(&self, now: Instant) -> Option<LiveModeSnapshot> {
        self.stopped.as_ref().map(|session| session.snapshot(now))
    }

    pub fn export(&self, target: &Path) -> Result<PathBuf, FsError> {
        self.stopped.as_ref().map_or_else(
            || {
                Err(FsError::new(
                    "live.nothing",
                    "There is no session to export",
                ))
            },
            |session| session.export_markdown(target),
        )
    }
}

#[cfg(test)]
mod tests {
    use fs_app::session::pipeline::ExtraEngine;
    use fs_core::{SttEngine, SttOptions, SttOutput};

    use super::*;

    struct Named(&'static str);

    impl SttEngine for Named {
        fn model_id(&self) -> &str {
            self.0
        }

        fn transcribe(&self, _: &[f32], _: &SttOptions) -> fs_core::Result<SttOutput> {
            Ok(SttOutput::default())
        }
    }

    fn engines() -> Engines {
        Engines {
            primary: Arc::new(Named("first")),
            extras: vec![ExtraEngine {
                slot: 2,
                engine: Arc::new(Named("fourth")),
            }],
        }
    }

    #[test]
    fn a_pinned_language_needs_no_list_and_automatic_uses_it() {
        let ledger = Arc::new(FailureLedger::new());
        let mut settings = Settings::default();
        settings.recognition.spoken_languages = vec!["en".to_owned(), "fr".to_owned()];
        settings.recognition.selected_language = "auto".to_owned();
        let config = stream_config("model", &settings, &ledger);
        assert_eq!(config.language, None);
        assert_eq!(config.allowed_languages, ["en", "fr"]);
        settings.recognition.selected_language = "fr".to_owned();
        let config = stream_config("model", &settings, &ledger);
        assert_eq!(config.language.as_deref(), Some("fr"));
        assert!(config.allowed_languages.is_empty());
    }

    #[test]
    fn only_a_multi_stt_take_shows_its_models_by_number() {
        let engines = engines();
        let snapshot = |kind| {
            take_snapshot(
                kind,
                Some(&engines),
                "hello big".to_owned(),
                "world".to_owned(),
                Duration::from_secs(60),
                &MultiSttSlotStatus::Pending,
            )
        };
        let plain = snapshot(TakeKind::Dictate);
        assert!(plain.multi_stt_slots.is_empty());
        assert_eq!(plain.word_count, 3);
        let labels: Vec<_> = snapshot(TakeKind::MultiStt)
            .multi_stt_slots
            .into_iter()
            .map(|slot| (slot.label, slot.model_id))
            .collect();
        assert_eq!(
            labels,
            [
                ("Model 1".to_owned(), "first".to_owned()),
                ("Model 4".to_owned(), "fourth".to_owned()),
            ]
        );
    }

    #[test]
    fn a_session_without_a_recording_has_nothing_to_export() {
        let (commands, _inbox) = mpsc::channel();
        let mut session = LiveSession::start(
            1,
            Arc::new(Settings::default()),
            engines(),
            Arc::new(FailureLedger::new()),
            commands,
        )
        .expect("the thread starts");
        assert!(session.is_recording() && !session.is_finishing());
        let now = Instant::now();
        assert!(session.is_due(now), "the first look always shows");
        assert!(!session.is_due(now));
        session.abandon();
        assert!(!session.is_recording() && !session.is_finishing());
        let refused = session.export(Path::new("unused")).expect_err("no session");
        assert_eq!(refused.code(), "live.nothing");
    }
}
