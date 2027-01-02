//! Every command of the main window, and the ones about dictation, sound, the
//! history and files. The view has often shown the change already; what is done
//! here makes it true.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use fs_app::session::files::{FileProgress, FileStatus};
use fs_audio::{AudioPlayer, ChimeCue, ChimeTheme};
use fs_core::{NoticeSeverity, NoticeSource};
use fs_platform::dialog::FilePicker;
use fs_platform::hotkey::{HotkeyError, HotkeyRecordEvent, HotkeyRecorder, normalize_hotkey};
use fs_platform::media_mute::SystemAudioMuteGuard;
use fs_settings::{InsertMethod, Settings, SoundTheme};
use fs_store::HistoryEntry;
use fs_ui::shell::{
    AudioPlaybackState, FileJob, FileJobStatus, FixRecord, HotkeyRecordingState, HotkeySlot,
    SettingChange, ShellCommand,
};
use gpui_kit::{AsyncApp, ClipboardItem};

use super::{Shell, TakeStage, library};

/// Long enough for the start sound to be heard before the system is muted.
const CHIME_LENGTH: Duration = Duration::from_millis(400);
/// How long another application needs to get the focus back.
const REFOCUS: Duration = Duration::from_millis(300);
/// Thirty pictures a second of the level meter and the playback position.
const TICK: Duration = Duration::from_millis(33);
/// What is left of the highest level after each tick.
const PEAK_DECAY: f32 = 0.96;
/// The level meter's floor, in decibels below full scale.
const METER_RANGE_DB: f32 = 60.0;

/// A shortcut being pressed for one of the slots.
pub(super) struct HotkeyCapture {
    id: u64,
    slot: HotkeySlot,
    /// Dropping it ends the recording.
    _recorder: HotkeyRecorder,
}

impl Shell {
    /// Does what the main window asks for. Nothing here waits: dialogs, the
    /// disk and the network answer through an event.
    ///
    /// Every command is named, so a new button cannot be forgotten here.
    #[deny(clippy::wildcard_enum_match_arm)]
    pub(super) fn on_shell_command(&mut self, cx: &mut AsyncApp, command: ShellCommand) {
        match command {
            ShellCommand::Setting(change) => self.apply_setting(cx, &change),
            ShellCommand::SetVadTiming {
                prefill_ms,
                hang_ms,
            } => self.change_settings(cx, |settings| {
                settings.input.vad_prefill_ms = prefill_ms;
                settings.input.vad_hang_ms = hang_ms;
            }),

            ShellCommand::ToggleDictation => self.toggle_recording(),
            ShellCommand::CancelDictation => self.runtime.cancel(),
            ShellCommand::StartHotkeyRecord(slot) => self.record_hotkey(cx, slot),
            ShellCommand::CancelHotkeyRecord => {
                self.hotkey = None;
                self.show_hotkey(cx, None);
            }
            // The view opened its field for the text that is pushed here.
            ShellCommand::RequestFixLastTake => self.push_snapshot(cx),
            ShellCommand::FixLastTake { replacement } => {
                self.step_aside(cx);
                self.later(cx, REFOCUS, move |shell, _| {
                    shell.runtime.fix_last_take(replacement);
                });
            }

            ShellCommand::PreviewChime(theme) => self.chime(theme, ChimeCue::Start),
            ShellCommand::ToggleMicTest => {
                self.mic_test = !self.mic_test;
                self.sync_monitor(cx);
                self.start_ticking(cx);
                self.push_snapshot(cx);
            }

            ShellCommand::SearchHistory(query) => {
                query.trim().clone_into(&mut self.history_query);
                self.refresh_history(cx);
            }
            ShellCommand::CopyHistory(id) => {
                if let Some(text) = self.text_of(id) {
                    copy(cx, text);
                }
            }
            ShellCommand::RepasteHistory(id) => self.repaste(cx, id),
            ShellCommand::SaveHistoryToRecall(id) => self.save_to_recall(cx, id),
            ShellCommand::DeleteHistory(id) => self.delete_history(cx, id),
            ShellCommand::UndoDeleteHistory(id) => self.undo_delete(cx, id),
            ShellCommand::RetryHistory(id) => self.retry_history(cx, id),
            ShellCommand::ToggleHistorySaved(id) => self.with_store(
                cx,
                move |store| store.toggle_saved(id),
                |shell, cx, _| shell.refresh_history(cx),
            ),
            ShellCommand::PlayHistoryAudio(id) => self.play_history(cx, id),
            ShellCommand::PauseHistoryAudio => {
                self.runtime.player().pause();
                self.update_playback(cx);
            }
            ShellCommand::ResumeHistoryAudio => {
                self.runtime.player().resume();
                self.start_ticking(cx);
            }
            ShellCommand::SeekHistoryAudio { id, position_ms } => {
                if self.playing == Some(id) {
                    let player = self.runtime.player();
                    let length = player.playback_state().duration_ms.max(1);
                    player.seek((position_ms as f64 / length as f64) as f32);
                    self.update_playback(cx);
                }
            }
            ShellCommand::StopHistoryAudio => self.stop_playback(cx),

            ShellCommand::PickFiles => {
                let dialog = FilePicker::new("Select audio files").pick_audio_files("Audio files");
                let answer = async move { Some(dialog.await) };
                self.pick(cx, answer, |shell, cx, paths| shell.queue_files(cx, paths));
            }
            ShellCommand::QueueFiles(paths) => self.queue_files(cx, paths),
            ShellCommand::RemoveQueuedFile(path) => {
                self.view.file_queue.retain(|job| job.path != path);
                self.push_snapshot(cx);
            }
            ShellCommand::ClearFileQueue => {
                self.view
                    .file_queue
                    .retain(|job| job.status == FileJobStatus::Running);
                self.push_snapshot(cx);
            }
            ShellCommand::StartFileQueue => self.start_files(cx),
            ShellCommand::CancelFileQueue => self.runtime.cancel_files(),
            ShellCommand::ExportTranscripts => self.export_transcripts(cx),

            ShellCommand::StartLiveMode => self.runtime.start_live_mode(),
            ShellCommand::StopLiveMode => self.runtime.stop_live_mode(),
            ShellCommand::ExportLiveSession => {
                let dialog = FilePicker::new("Export the live transcript").save_file(
                    "live-transcript.md",
                    "Markdown",
                    "md",
                );
                self.pick(cx, dialog, |shell, _, target| {
                    shell.runtime.export_live_mode(target);
                });
            }

            ShellCommand::UnlockRecall(secret) => self.unlock_recall(cx, secret),
            ShellCommand::LockRecall => self.lock_recall(cx),
            ShellCommand::EncryptRecall(secret) => self.encrypt_recall(cx, secret),
            ShellCommand::DecryptRecall(secret) => self.decrypt_recall(cx, secret),
            ShellCommand::OpenNote(id) => self.open_note(cx, id),
            ShellCommand::NewNote => self.new_note(cx),
            ShellCommand::SaveNote { id, body } => self.save_note(cx, id, body),
            ShellCommand::UpdateNoteMeta { id, title, tags } => {
                self.describe_note(cx, id, title, tags);
            }
            ShellCommand::DeleteNote(id) => self.delete_note(cx, id),
            ShellCommand::ExportRecall => self.export_recall(cx),

            ShellCommand::DownloadModel(id) => self.download_model(cx, id),
            ShellCommand::CancelDownload(id) => self.cancel_download(cx, &id),
            ShellCommand::DeleteModel(id) => self.delete_model(cx, id),
            ShellCommand::UnloadModel => self.runtime.unload_model(),
            ShellCommand::InstallCudaAddon => self.install_cuda(),
            ShellCommand::StartLlama => self.start_llama(),
            ShellCommand::StopLlama => self.stop_llama(cx),

            ShellCommand::StartLiteRt => self.start_litert(),
            ShellCommand::StopLiteRt => self.stop_litert(cx),
            ShellCommand::SelectLiteRtPreset(id) => self.select_litert_preset(cx, &id),
            ShellCommand::DownloadLiteRtPreset(id) => self.download_litert_preset(&id),
            ShellCommand::ImportLiteRtModel => self.import_litert_model(cx),
            ShellCommand::SetLiteRtBackend(backend) => {
                self.change_litert(cx, |litert| litert.backend = backend);
            }
            ShellCommand::SetLiteRtSpeculative(on) => {
                self.change_litert(cx, |litert| litert.speculative_decoding = on);
            }

            ShellCommand::RefreshCliModels => self.refresh_cli_models(cx),
            ShellCommand::TestCliAgent(id) => self.test_cli_agent(cx, id),

            ShellCommand::SelectVoice(id) => {
                self.change_settings(cx, |settings| settings.tts.voice_id = id);
            }
            ShellCommand::SpeakText(text) => self.speak(cx, text),
            ShellCommand::StopSpeaking => self.stop_speaking(cx),
            ShellCommand::TestVoice => {
                self.speak(cx, "This is how I sound when I read to you.".to_owned());
            }

            ShellCommand::StartOverlayPreview => {
                self.preview_requested = true;
                self.sync_monitor(cx);
            }
            ShellCommand::StopOverlayPreview => {
                self.preview_requested = false;
                self.sync_monitor(cx);
            }
            ShellCommand::StartLiveFft => {
                self.live_fft_requested = true;
                self.sync_monitor(cx);
            }
            ShellCommand::StopLiveFft => {
                self.live_fft_requested = false;
                self.sync_monitor(cx);
            }

            ShellCommand::SetReleaseChannel(channel) => {
                if let Some(channel) = channel.setting() {
                    self.change_settings(cx, |settings| settings.app.update_channel = channel);
                }
                self.push_snapshot(cx);
            }
            ShellCommand::CheckForUpdates => self.check_for_updates(cx),
            ShellCommand::InstallUpdate => self.install_update(cx),
            // The view wrote them to the clipboard itself.
            ShellCommand::CopyDiagnostics => log::debug!("The diagnostics were copied"),
            ShellCommand::DismissNotice { source, code } => {
                self.runtime.notices().dismiss(source, &code);
                self.push_snapshot(cx);
            }
            ShellCommand::OpenLink(url) => {
                if url.starts_with("https://") || url.starts_with("http://") {
                    cx.update(|cx| cx.open_url(&url));
                }
            }
        }
        self.write_probe(cx);
    }

    /// Waits for a dialog beside the event loop, and for nothing when it is
    /// dismissed.
    pub(super) fn pick<T: Send + 'static>(
        &self,
        cx: &AsyncApp,
        dialog: impl Future<Output = Option<T>> + 'static,
        then: impl FnOnce(&mut Self, &mut AsyncApp, T) + Send + 'static,
    ) {
        let events = self.events.clone();
        cx.spawn(async move |_| {
            if let Some(answer) = dialog.await {
                events.post(move |shell, cx| then(shell, cx, answer));
            }
        })
        .detach();
    }

    /* ── Settings and hotkeys ── */

    /// The view applied the same change to its own settings, so it is told only
    /// once the changes stop: a slider would jump back otherwise.
    fn apply_setting(&mut self, cx: &mut AsyncApp, change: &SettingChange) {
        if let SettingChange::Hotkey(slot, hotkey) = change {
            self.view.hotkey_errors.remove(slot);
            if let Some(problem) = hotkey_problem(&self.settings, *slot, hotkey) {
                self.view.hotkey_errors.insert(*slot, problem.to_string());
                self.push_snapshot(cx);
                return;
            }
        }
        self.change_settings(cx, |settings| change.apply(settings));
    }

    fn record_hotkey(&mut self, cx: &mut AsyncApp, slot: HotkeySlot) {
        // Ends the recording of another slot first.
        self.hotkey = None;
        self.captures += 1;
        let id = self.captures;
        self.view.hotkey_errors.remove(&slot);
        let state = |error| HotkeyRecordingState {
            slot,
            live_keys: String::new(),
            error,
        };
        match self.runtime.hotkeys().start_recording() {
            Ok((recorder, heard)) => {
                self.hotkey = Some(HotkeyCapture {
                    id,
                    slot,
                    _recorder: recorder,
                });
                let events = self.events.clone();
                cx.spawn(async move |_| {
                    while let Ok(event) = heard.recv().await {
                        events.post(move |shell, cx| shell.hotkey_heard(cx, id, event));
                    }
                })
                .detach();
                self.show_hotkey(cx, Some(state(None)));
            }
            Err(e) => {
                self.view.hotkey_errors.insert(slot, e.to_string());
                self.show_hotkey(cx, None);
                self.push_snapshot(cx);
            }
        }
    }

    fn hotkey_heard(&mut self, cx: &mut AsyncApp, id: u64, event: HotkeyRecordEvent) {
        let Some(slot) = self
            .hotkey
            .as_ref()
            .filter(|capture| capture.id == id)
            .map(|capture| capture.slot)
        else {
            return;
        };
        match event {
            HotkeyRecordEvent::Pressed(keys) => self.show_hotkey(
                cx,
                Some(HotkeyRecordingState {
                    slot,
                    live_keys: keys,
                    error: None,
                }),
            ),
            HotkeyRecordEvent::Committed(hotkey) => {
                self.hotkey = None;
                self.show_hotkey(cx, None);
                self.apply_setting(cx, &SettingChange::Hotkey(slot, hotkey));
                self.push_snapshot(cx);
            }
            HotkeyRecordEvent::Cancelled => {
                self.hotkey = None;
                self.show_hotkey(cx, None);
            }
        }
    }

    fn show_hotkey(&mut self, cx: &mut AsyncApp, recording: Option<HotkeyRecordingState>) {
        self.view.hotkey_recording.clone_from(&recording);
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| root.set_hotkey_recording(recording, cx));
        }
    }

    /* ── Sound ── */

    fn chime(&self, theme: SoundTheme, cue: ChimeCue) {
        play_chime(
            self.runtime.player(),
            &self.settings,
            &self.paths.data,
            theme,
            cue,
        );
    }

    fn is_recording_take(&self, take: u64) -> bool {
        self.take == take && matches!(self.stage, TakeStage::Recording(_))
    }

    /// The start sound, and then silence for the microphone's sake.
    pub(super) fn recording_began(&mut self, cx: &mut AsyncApp) {
        self.stop_playback(cx);
        self.take += 1;
        let take = self.take;
        let app = &self.settings.app;
        let mut delay = Duration::ZERO;
        if app.audio_feedback {
            self.chime(app.sound_theme, ChimeCue::Start);
            delay = CHIME_LENGTH;
        }
        if app.mute_while_recording {
            self.later(cx, delay, move |shell, cx| shell.mute(cx, take));
        }
        self.start_ticking(cx);
    }

    fn mute(&mut self, cx: &mut AsyncApp, take: u64) {
        if !self.is_recording_take(take) {
            return;
        }
        self.work(
            cx,
            SystemAudioMuteGuard::engage,
            move |shell, cx, guard| match guard {
                Ok(guard) if shell.is_recording_take(take) => shell.mute = Some(guard),
                // The take ended meanwhile; unmuting waits for the audio service.
                Ok(guard) => shell.work(cx, move || drop(guard), |_, _, ()| {}),
                Err(e) => log::warn!("The system audio could not be muted: {e:#}"),
            },
        );
    }

    /// Unmutes the system, then plays the stop sound so that it is heard.
    pub(super) fn recording_stopped(&mut self, cx: &mut AsyncApp) {
        let guard = self.mute.take();
        let settings = Arc::clone(&self.settings);
        if guard.is_none() && !settings.app.audio_feedback {
            return;
        }
        let player = Arc::clone(self.runtime.player());
        let data = self.paths.data.clone();
        self.work(
            cx,
            move || {
                drop(guard);
                if settings.app.audio_feedback {
                    let theme = settings.app.sound_theme;
                    play_chime(&player, &settings, &data, theme, ChimeCue::Stop);
                }
            },
            |_, _, ()| {},
        );
    }

    /// Keeps the level meter and the playback position moving for as long as
    /// one of them has something to show.
    pub(super) fn start_ticking(&mut self, cx: &mut AsyncApp) {
        if !self.ticking {
            self.ticking = true;
            self.tick(cx);
        }
    }

    fn tick(&mut self, cx: &mut AsyncApp) {
        let plays = self.update_playback(cx);
        let listens = self.mic_test
            || self.view.live.is_active
            || matches!(self.stage, TakeStage::Recording(_));
        let goes_on = self.main.is_some() && (plays || listens);
        if goes_on && listens {
            let heard = self.tap.levels();
            let level = meter(heard.rms);
            let peak = meter(heard.peak).max(self.view.peak_level * PEAK_DECAY);
            self.show_levels(cx, level, heard.is_speaking, peak);
        } else if self.view.peak_level > 0.0 {
            self.show_levels(cx, 0.0, false, 0.0);
        }
        self.ticking = goes_on;
        if goes_on {
            self.later(cx, TICK, Self::tick);
        }
    }

    fn show_levels(&mut self, cx: &mut AsyncApp, level: f32, speaking: bool, peak: f32) {
        self.view.input_level = level;
        self.view.is_speaking = speaking;
        self.view.peak_level = peak;
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| {
                root.set_levels(level, speaking, peak, cx);
            });
        }
    }

    /* ── History ── */

    fn entry(&self, id: i32) -> Option<&HistoryEntry> {
        self.view.history.iter().find(|entry| entry.id == id)
    }

    fn text_of(&self, id: i32) -> Option<String> {
        self.entry(id)
            .map(|entry| library::entry_text(entry).to_owned())
            .filter(|text| !text.trim().is_empty())
    }

    /// Gives the focus back to the application the user came from.
    fn step_aside(&self, cx: &mut AsyncApp) {
        if let Some(main) = &self.main {
            main.update(cx, |_, window, _| window.minimize_window());
        }
    }

    fn repaste(&mut self, cx: &mut AsyncApp, id: i32) {
        let Some(text) = self.text_of(id) else {
            return;
        };
        let after = self.settings.text.after_insert;
        let method = match self.settings.text.insert_method {
            // Asked for by hand, so it is inserted whatever takes do.
            InsertMethod::None => InsertMethod::PasteRestore,
            method => method,
        };
        let desktop = Arc::clone(self.runtime.desktop());
        self.step_aside(cx);
        self.later(cx, REFOCUS, move |shell, cx| {
            shell.work(
                cx,
                move || desktop.insert(&text, method, after),
                |shell, _, inserted| {
                    if let Err(e) = inserted {
                        shell.report(NoticeSource::Platform, &e);
                    }
                },
            );
        });
    }

    /// Hides the entry. It is deleted once it can no longer be restored: when
    /// another one is deleted, the window closes, or the app ends.
    fn delete_history(&mut self, cx: &mut AsyncApp, id: i32) {
        self.commit_delete();
        self.pending_delete = Some(id);
        if self.playing == Some(id) {
            self.stop_playback(cx);
        }
        self.view.history.retain(|entry| entry.id != id);
        if let Some((_, ids)) = &mut self.view.history_results {
            ids.retain(|found| *found != id);
        }
        self.push_snapshot(cx);
    }

    pub(super) fn commit_delete(&mut self) {
        if let Some(id) = self.pending_delete.take() {
            self.runtime.delete_history(id);
        }
    }

    fn undo_delete(&mut self, cx: &mut AsyncApp, id: i32) {
        if self.pending_delete == Some(id) {
            self.pending_delete = None;
        } else {
            self.raise(
                NoticeSource::App,
                NoticeSeverity::Warning,
                "history.gone",
                "This entry was deleted for good and cannot be restored",
            );
        }
        self.refresh_history(cx);
    }

    fn retry_history(&mut self, cx: &mut AsyncApp, id: i32) {
        let Some(recording) = self.recording_of(id) else {
            return;
        };
        let looked_at = recording.clone();
        self.work(
            cx,
            move || looked_at.is_file(),
            move |shell, _, exists| {
                if exists {
                    shell.runtime.retry_history(id, recording);
                } else {
                    shell.no_recording();
                }
            },
        );
    }

    /// Where the entry's recording would be.
    fn recording_of(&self, id: i32) -> Option<PathBuf> {
        let name = &self.entry(id)?.file_name;
        if name.is_empty() {
            self.no_recording();
            return None;
        }
        Some(self.paths.recordings().join(name))
    }

    fn no_recording(&self) {
        self.raise(
            NoticeSource::App,
            NoticeSeverity::Warning,
            "history.no_recording",
            "This entry has no recording any more",
        );
    }

    fn play_history(&mut self, cx: &mut AsyncApp, id: i32) {
        let Some(recording) = self.recording_of(id) else {
            return self.stop_playback(cx);
        };
        self.play_request += 1;
        let request = self.play_request;
        let player = Arc::clone(self.runtime.player());
        let device = self.settings.app.output_device.clone();
        self.work(
            cx,
            // Returns once the device is open, not when the sound is over.
            move || player.play_wav_file(&recording, 1.0, device.as_deref()),
            move |shell, cx, started| match started {
                Ok(()) if shell.play_request == request => {
                    shell.playing = Some(id);
                    shell.start_ticking(cx);
                }
                // Stopped while it was starting, with nothing started since.
                Ok(()) if shell.playing.is_none() => shell.runtime.player().stop(),
                Ok(()) => {}
                Err(e) => {
                    shell.raise(
                        NoticeSource::Audio,
                        NoticeSeverity::Error,
                        "history.playback",
                        format!("The recording cannot be played: {e:#}"),
                    );
                    if shell.play_request == request {
                        shell.stop_playback(cx);
                    }
                }
            },
        );
    }

    pub(super) fn stop_playback(&mut self, cx: &mut AsyncApp) {
        self.play_request += 1;
        self.runtime.player().stop();
        if self.playing.take().is_some() || self.view.playback != AudioPlaybackState::default() {
            self.show_playback(cx, AudioPlaybackState::default());
        }
    }

    /// Shows where the playback is. Returns whether it moves on.
    fn update_playback(&mut self, cx: &mut AsyncApp) -> bool {
        let Some(id) = self.playing else {
            return false;
        };
        let now = self.runtime.player().playback_state();
        if !now.is_playing && !now.is_paused {
            self.playing = None;
            self.show_playback(cx, AudioPlaybackState::default());
            return false;
        }
        self.show_playback(
            cx,
            AudioPlaybackState {
                entry_id: Some(id),
                is_playing: now.is_playing,
                is_paused: now.is_paused,
                position_ms: now.position_ms,
                duration_ms: now.duration_ms,
            },
        );
        now.is_playing
    }

    fn show_playback(&mut self, cx: &mut AsyncApp, playback: AudioPlaybackState) {
        self.view.playback = playback.clone();
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| root.set_audio_playback(playback, cx));
        }
    }

    /* ── Corrections ── */

    pub(super) fn take_fixed(
        &mut self,
        cx: &mut AsyncApp,
        before: String,
        after: String,
        learned: Vec<String>,
    ) {
        self.change_settings(cx, |settings| {
            let words = &mut settings.recognition.custom_words;
            for word in &learned {
                if !words.contains(word) {
                    words.push(word.clone());
                }
            }
        });
        self.view.last_take_text.clone_from(&after);
        self.view.fix_history.push(FixRecord {
            before,
            after,
            learned,
        });
        self.refresh_history(cx);
        self.push_snapshot(cx);
    }

    /// A notice says why; the text is not lost.
    pub(super) fn take_not_fixed(&mut self, cx: &mut AsyncApp, text: String) {
        copy(cx, text);
        log::info!("The corrected text was copied to the clipboard instead");
        self.push_snapshot(cx);
    }

    /* ── Files ── */

    pub(super) fn queue_files(&mut self, cx: &mut AsyncApp, paths: Vec<PathBuf>) {
        for path in paths {
            if !self.view.file_queue.iter().any(|job| job.path == path) {
                self.view.file_queue.push(FileJob::queued(path));
            }
        }
        self.push_snapshot(cx);
    }

    fn start_files(&mut self, cx: &mut AsyncApp) {
        let mut paths = Vec::new();
        for job in &mut self.view.file_queue {
            if !matches!(job.status, FileJobStatus::Running | FileJobStatus::Done) {
                *job = FileJob::queued(job.path.clone());
                paths.push(job.path.clone());
            }
        }
        self.transcribe_files(cx, paths);
    }

    pub(super) fn transcribe_files(&mut self, cx: &mut AsyncApp, paths: Vec<PathBuf>) {
        if !paths.is_empty() {
            self.view.is_file_job_running = true;
            self.runtime.transcribe_files(paths);
        }
        self.push_snapshot(cx);
    }

    pub(super) fn file_moved_on(&mut self, cx: &mut AsyncApp, progress: FileProgress) {
        track_file(&mut self.view.file_queue, &progress);
        if progress.status == FileStatus::Done
            && let Some(output) = progress.output
        {
            self.transcripts.insert(progress.path, output);
        }
        self.push_snapshot(cx);
    }

    fn export_transcripts(&mut self, cx: &mut AsyncApp) {
        let files: Vec<_> = self
            .view
            .file_queue
            .iter()
            .filter_map(|job| self.transcripts.get_key_value(&job.path))
            .map(|(source, output)| (source.clone(), output.clone()))
            .collect();
        if files.is_empty() {
            self.raise(
                NoticeSource::App,
                NoticeSeverity::Info,
                "files.none_done",
                "No file has been transcribed yet",
            );
            return;
        }
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Export transcripts")
            .add_filter("Text", &["txt"])
            .add_filter("Markdown", &["md"])
            .add_filter("JSON", &["json"])
            .set_file_name("transcripts.txt")
            .save_file();
        let answer = async move { dialog.await.map(PathBuf::from) };
        self.pick(cx, answer, move |shell, cx, target| {
            shell.work(
                cx,
                move || library::export_transcripts(&files, &target).map(|()| target),
                |shell, _, written| match written {
                    Ok(target) => shell.raise(
                        NoticeSource::App,
                        NoticeSeverity::Info,
                        "files.exported",
                        format!("The transcripts were exported to {}", target.display()),
                    ),
                    Err(e) => shell.report(NoticeSource::App, &e),
                },
            );
        });
    }
}

pub(super) fn copy(cx: &mut AsyncApp, text: String) {
    cx.update(|cx| cx.write_to_clipboard(ClipboardItem::new_string(text)));
}

fn play_chime(
    player: &AudioPlayer,
    settings: &Settings,
    data: &Path,
    theme: SoundTheme,
    cue: ChimeCue,
) {
    let theme = match theme {
        SoundTheme::Marimba => ChimeTheme::Marimba,
        SoundTheme::Pop => ChimeTheme::Pop,
        SoundTheme::Custom => ChimeTheme::Custom,
    };
    player.play_chime(
        theme,
        cue,
        Some(data),
        settings.app.audio_feedback_volume,
        settings.app.output_device.as_deref(),
    );
}

/// Where a linear level belongs on a meter that is even in decibels.
fn meter(level: f32) -> f32 {
    let decibels = 20.0 * level.max(1e-6).log10();
    ((decibels + METER_RANGE_DB) / METER_RANGE_DB).clamp(0.0, 1.0)
}

fn hotkey_of(settings: &Settings, slot: HotkeySlot) -> &str {
    let input = &settings.input;
    match slot {
        HotkeySlot::Transcribe => &input.hotkey,
        HotkeySlot::Cancel => &input.cancel_hotkey,
        HotkeySlot::PostProcess => input.post_process_hotkey.as_deref().unwrap_or_default(),
        HotkeySlot::MultiStt => input.multi_stt_hotkey.as_deref().unwrap_or_default(),
        HotkeySlot::LiveMode => input.live_mode_hotkey.as_deref().unwrap_or_default(),
        HotkeySlot::FixLastTake => input.fix_last_take_hotkey.as_deref().unwrap_or_default(),
    }
}

/// Why `slot` cannot have `hotkey`. An empty one switches the shortcut off.
fn hotkey_problem(settings: &Settings, slot: HotkeySlot, hotkey: &str) -> Option<HotkeyError> {
    if hotkey.trim().is_empty() {
        return None;
    }
    let wanted = match normalize_hotkey(hotkey) {
        Ok(wanted) => wanted,
        Err(e) => return Some(e),
    };
    let taken_by = HotkeySlot::ALL.into_iter().find(|other| {
        *other != slot
            && normalize_hotkey(hotkey_of(settings, *other)).is_ok_and(|taken| taken == wanted)
    })?;
    Some(HotkeyError::InUse {
        hotkey: wanted,
        binding_id: taken_by.label().to_owned(),
    })
}

/// Brings the queue up to date with a running file job. A queued folder gives
/// way to the files found in it.
fn track_file(queue: &mut Vec<FileJob>, progress: &FileProgress) {
    let at = queue
        .iter()
        .position(|job| job.path == progress.path)
        .unwrap_or_else(|| {
            queue.retain(|job| {
                job.status != FileJobStatus::Queued || !progress.path.starts_with(&job.path)
            });
            queue.push(FileJob::queued(progress.path.clone()));
            queue.len() - 1
        });
    let job = &mut queue[at];
    job.status = match progress.status {
        FileStatus::Queued => FileJobStatus::Queued,
        FileStatus::Decoding
        | FileStatus::Transcribing
        | FileStatus::Merging
        | FileStatus::PostProcessing
        | FileStatus::Saving => FileJobStatus::Running,
        FileStatus::Done => FileJobStatus::Done,
        FileStatus::Failed => FileJobStatus::Failed(
            progress
                .error
                .clone()
                .unwrap_or_else(|| "It could not be transcribed".to_owned()),
        ),
        FileStatus::Cancelled => FileJobStatus::Cancelled,
    };
    job.progress = match progress.status {
        FileStatus::Done => 1.0,
        _ if progress.segments > 0 => {
            (progress.segment as f32 / progress.segments as f32).clamp(0.0, 1.0)
        }
        _ => job.progress,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, status: FileStatus, segment: usize) -> FileProgress {
        FileProgress {
            path: PathBuf::from(path),
            status,
            segment,
            segments: 4,
            output: None,
            error: (status == FileStatus::Failed).then(|| "broken".to_owned()),
            batch_finished: false,
        }
    }

    #[test]
    fn the_meter_is_even_in_decibels_and_stays_in_range() {
        assert_eq!(meter(0.0), 0.0);
        assert_eq!(meter(f32::NAN), 0.0);
        assert!((meter(0.1) - 2.0 / 3.0).abs() < 1e-4, "-20 dB");
        assert!((meter(1.0) - 1.0).abs() < 1e-6);
        assert!((meter(9.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_taken_or_meaningless_hotkey_is_refused() {
        let mut settings = Settings::default();
        settings.input.hotkey = "ctrl+shift+d".to_owned();
        settings.input.live_mode_hotkey = Some("ctrl+alt+l".to_owned());
        let problem = |slot, hotkey| hotkey_problem(&settings, slot, hotkey);

        let taken = problem(HotkeySlot::FixLastTake, "Shift+Ctrl+D");
        assert!(matches!(
            taken,
            Some(HotkeyError::InUse { ref binding_id, .. })
                if *binding_id == HotkeySlot::Transcribe.label()
        ));
        assert!(problem(HotkeySlot::MultiStt, "ctrl+alt+l").is_some());
        assert!(problem(HotkeySlot::MultiStt, "no such key").is_some());
        // Keeping its own shortcut, a free one, and none at all are fine.
        assert!(problem(HotkeySlot::Transcribe, "ctrl+shift+d").is_none());
        assert!(problem(HotkeySlot::MultiStt, "ctrl+alt+m").is_none());
        assert!(problem(HotkeySlot::MultiStt, " ").is_none());
    }

    #[test]
    fn a_queued_folder_gives_way_to_its_files() {
        let mut queue = vec![
            FileJob::queued(PathBuf::from("talks")),
            FileJob::queued(PathBuf::from("memo.wav")),
        ];
        track_file(
            &mut queue,
            &file("talks/a.wav", FileStatus::Transcribing, 1),
        );
        let paths: Vec<_> = queue.iter().map(|job| job.path.clone()).collect();
        assert_eq!(
            paths,
            [PathBuf::from("memo.wav"), PathBuf::from("talks/a.wav")]
        );
        assert_eq!(queue[1].status, FileJobStatus::Running);
        assert!((queue[1].progress - 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_file_keeps_its_progress_and_says_how_it_ended() {
        let mut queue = vec![FileJob::queued(PathBuf::from("a.wav"))];
        track_file(&mut queue, &file("a.wav", FileStatus::Transcribing, 2));
        track_file(&mut queue, &file("a.wav", FileStatus::Done, 0));
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].status, FileJobStatus::Done);
        assert!((queue[0].progress - 1.0).abs() < 1e-6);
        track_file(&mut queue, &file("a.wav", FileStatus::Failed, 0));
        assert_eq!(queue[0].status, FileJobStatus::Failed("broken".to_owned()));
        track_file(&mut queue, &file("a.wav", FileStatus::Cancelled, 0));
        assert_eq!(queue[0].status, FileJobStatus::Cancelled);
    }
}
