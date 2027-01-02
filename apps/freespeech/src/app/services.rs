//! What the app fetches, starts or talks to: speech models, language-model
//! servers and agents, the voice, and its own updates.
//!
//! Each long job has a thread of its own that ends with the job.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use fs_app::llm::{AgyCompletion, ClaudeCodeCompletion, Completion as _, Gemma4Preset};
use fs_app::validator::PromptPair;
use fs_core::{FsError, NoticeSeverity, NoticeSource};
use fs_settings::{LiteRtSettings, Settings};
use fs_store::DownloadEvent;
use fs_ui::shell::{
    CliModelOption, DownloadProgress, LlamaRunState, LocalServerViewState, TtsReadiness,
    TtsSnapshot, UpdateState, VoiceOption,
};
use fs_update::CheckOutcome;
use gpui_kit::AsyncApp;

use super::library::{self, PendingUpdate, Programs, Server};
use super::{Events, Failure, Shell, TakeStage};
use crate::models::{self, ModelShelf};
use crate::runtime_wiring::{LLAMA_START, ModelState, voice::VoiceState};

/// How often the servers are looked at while the main window shows them.
const SERVER_POLL: Duration = Duration::from_secs(1);
/// A model that was just unloaded may hold its file for a moment.
const DELETE_ATTEMPTS: u32 = 10;
const DELETE_PAUSE: Duration = Duration::from_millis(300);
/// Long enough for the start to be over before the network is used.
const STARTUP_UPDATE_CHECK: Duration = Duration::from_secs(15);
/// The notice about a new version.
const UPDATE_AVAILABLE: &str = "update.available";

/// A model on its way.
pub(super) struct Download {
    cancel: Arc<AtomicBool>,
    /// Asked for again while the cancelled attempt was still ending.
    again: bool,
}

/// Ends what the old flag was for and returns a new one.
fn renew(flag: &mut Arc<AtomicBool>) -> Arc<AtomicBool> {
    flag.store(true, Ordering::Release);
    *flag = Arc::new(AtomicBool::new(false));
    Arc::clone(flag)
}

/// Whether the look at startup is still wanted: the user may have switched it
/// off or looked themselves meanwhile.
fn wants_startup_check(settings: &Settings, now: &UpdateState) -> bool {
    settings.app.update_checks && *now == UpdateState::Unknown
}

impl Shell {
    /// Runs `job` on a thread of its own. Returns whether it started.
    pub(super) fn thread(&self, name: &str, job: impl FnOnce() + Send + 'static) -> bool {
        let started = std::thread::Builder::new().name(name.to_owned()).spawn(job);
        if let Err(e) = &started {
            self.raise(
                NoticeSource::App,
                NoticeSeverity::Error,
                "app.thread",
                format!("{name} could not start: {e}"),
            );
        }
        started.is_ok()
    }

    /* ── Speech models ── */

    pub(super) fn refresh_models(&self, cx: &AsyncApp) {
        let folder = self.paths.models();
        let selected = self.settings.recognition.model.clone();
        self.work(
            cx,
            move || models::shelf(&folder, &selected),
            |shell, cx, shelf| {
                shell.take_shelf(shelf);
                shell.push_snapshot(cx);
            },
        );
    }

    fn take_shelf(&mut self, mut shelf: ModelShelf) {
        for quant in shelf.quants.values_mut().flatten() {
            quant.is_downloading = self.is_downloading(&quant.model_id);
        }
        for model in &mut shelf.models {
            model.is_downloading = self.is_downloading(&model.id);
        }
        self.view.models = shelf.models;
        self.view.model_quants = shelf.quants;
    }

    fn is_downloading(&self, id: &str) -> bool {
        self.downloads
            .get(id)
            .is_some_and(|download| !download.cancel.load(Ordering::Acquire))
    }

    pub(super) fn download_model(&mut self, cx: &mut AsyncApp, id: String) {
        if let Some(running) = self.downloads.get_mut(&id) {
            running.again = running.cancel.load(Ordering::Acquire);
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let (folder, events) = (self.paths.models(), self.events.clone());
        let (flag, name) = (Arc::clone(&cancel), id.clone());
        let started = self.thread("model-download", move || {
            let (moved_on, of) = (events.clone(), name.clone());
            let done = models::download(&folder, &name, &flag, move |event| {
                let id = of.clone();
                moved_on.post(move |shell, cx| shell.download_moved_on(cx, id, &event));
            });
            events.post(move |shell, cx| shell.download_ended(cx, name, done));
        });
        if started {
            let download = Download {
                cancel,
                again: false,
            };
            self.downloads.insert(id.clone(), download);
            self.show_download(cx, id, DownloadProgress::default());
            self.refresh_models(cx);
        }
    }

    fn download_moved_on(&mut self, cx: &mut AsyncApp, id: String, event: &DownloadEvent) {
        if !self.is_downloading(&id) {
            return;
        }
        match event {
            DownloadEvent::Progress(now) => {
                let total = (now.total > 0).then_some(now.total);
                let fraction = total.map_or(0.0, |total| now.downloaded as f64 / total as f64);
                let progress = DownloadProgress {
                    fraction: fraction as f32,
                    bytes_done: now.downloaded,
                    bytes_total: total,
                };
                self.show_download(cx, id, progress);
            }
            DownloadEvent::VerificationStarted { .. } => {}
            DownloadEvent::VerificationCompleted { .. } => {
                self.view.verified_models.insert(id);
            }
        }
    }

    fn show_download(&mut self, cx: &mut AsyncApp, id: String, progress: DownloadProgress) {
        self.view.downloads.insert(id.clone(), progress.fraction);
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| {
                root.set_download_progress(id.clone(), &progress, cx);
            });
        }
        self.view.download_details.insert(id, progress);
    }

    fn hide_download(&mut self, id: &str) {
        self.view.downloads.remove(id);
        self.view.download_details.remove(id);
    }

    fn download_ended(&mut self, cx: &mut AsyncApp, id: String, done: Result<bool, FsError>) {
        let again = self
            .downloads
            .remove(&id)
            .is_some_and(|download| download.again);
        self.hide_download(&id);
        match done {
            // A model that failed to load because it was missing gets another
            // chance with the next take.
            Ok(true) => {
                if self.model == ModelState::Failed && self.settings.recognition.model == id {
                    self.runtime.unload_model();
                }
            }
            Ok(false) => {}
            Err(e) => self.report(NoticeSource::Engine, &e),
        }
        if again {
            self.download_model(cx, id);
        }
        self.push_snapshot(cx);
        self.refresh_models(cx);
    }

    pub(super) fn cancel_download(&mut self, cx: &mut AsyncApp, id: &str) {
        if let Some(download) = self.downloads.get_mut(id) {
            download.cancel.store(true, Ordering::Release);
            download.again = false;
        }
        self.hide_download(id);
        self.push_snapshot(cx);
    }

    pub(super) fn delete_model(&mut self, cx: &mut AsyncApp, id: String) {
        self.cancel_download(cx, &id);
        let settings = &self.settings;
        let extras = settings.multi_stt.extra_model_ids();
        if settings.recognition.model == id || extras.iter().flatten().any(|extra| *extra == id) {
            self.runtime.unload_model();
        }
        let (folder, name) = (self.paths.models(), id.clone());
        self.work(
            cx,
            move || delete_patiently(&folder, &name),
            move |shell, cx, deleted| {
                match deleted {
                    Ok(()) => {
                        shell.view.verified_models.remove(&id);
                        if shell.settings.recognition.model == id {
                            shell.change_settings(cx, |settings| {
                                settings.recognition.model.clear();
                            });
                        }
                    }
                    Err(e) => shell.report(NoticeSource::Engine, &e),
                }
                shell.push_snapshot(cx);
                shell.refresh_models(cx);
            },
        );
    }

    /// The memory is worth showing once a model is in it.
    pub(super) fn refresh_vram(&self, cx: &AsyncApp) {
        self.work(cx, library::vram, |shell, cx, vram| {
            shell.view.vram_used_mb = vram.map(|(used, _)| used);
            shell.view.vram_total_mb = vram.map(|(_, total)| total);
            shell.push_snapshot(cx);
        });
    }

    pub(super) fn install_cuda(&self) {
        self.raise(
            NoticeSource::Engine,
            NoticeSeverity::Info,
            "engine.cuda_lookup",
            "Looking for the CUDA package that fits this graphics card",
        );
        let (data, events) = (self.paths.data.clone(), self.events.clone());
        self.thread("cuda-install", move || {
            let version = crate::cli::build_info().version;
            let installed = library::install_cuda(&data, version, |offer| {
                let megabytes = offer.module_mb + offer.runtime_mb;
                let text = format!("Downloading CUDA for {} ({megabytes} MB)", offer.gpu);
                events.post(move |shell, _| {
                    shell.raise(
                        NoticeSource::Engine,
                        NoticeSeverity::Info,
                        "engine.cuda_download",
                        text,
                    );
                });
            });
            events.post(move |shell, _| match installed {
                Ok(text) => shell.raise(
                    NoticeSource::Engine,
                    NoticeSeverity::Info,
                    "engine.cuda_installed",
                    text,
                ),
                Err(e) => shell.report(NoticeSource::Engine, &e),
            });
        });
    }

    /* ── Local servers ── */

    /// Looks at the servers now and every second until the main window of this
    /// moment closes.
    pub(super) fn watch_servers(&self, cx: &AsyncApp) {
        let window = self.main_generation;
        let brain = self.runtime.brain().clone();
        self.work(
            cx,
            move || (Server::llama(&brain.llama), Server::litert(&brain.litert)),
            move |shell, cx, (llama, litert)| {
                if !shell.shows(window) {
                    return;
                }
                shell.show_servers(cx, llama, litert);
                shell.later(cx, SERVER_POLL, move |shell, cx| {
                    if shell.shows(window) {
                        shell.watch_servers(cx);
                    }
                });
            },
        );
    }

    fn shows(&self, window: u64) -> bool {
        self.main.is_some() && self.main_generation == window
    }

    fn show_servers(&mut self, cx: &mut AsyncApp, llama: Server, litert: Server) {
        let settings = &self.settings.litert;
        let is_up = matches!(litert.state, LlamaRunState::Starting | LlamaRunState::Ready);
        let litert = LocalServerViewState {
            state: litert.state,
            port: settings.port,
            binary_found: self.view.litert.binary_found,
            active_model: is_up.then(|| litert_model(settings)),
            log_tail: litert.log_tail,
        };
        if litert != self.view.litert {
            self.view.litert = litert.clone();
            if let Some(main) = &self.main {
                main.update(cx, |root, _, cx| root.set_litert_status(litert, cx));
            }
        }
        let shown = &mut self.view.llama;
        if shown.state != llama.state || shown.log_tail != llama.log_tail {
            shown.state = llama.state;
            shown.log_tail = llama.log_tail;
            self.push_snapshot(cx);
        }
    }

    pub(super) fn start_llama(&mut self) {
        let cancel = renew(&mut self.llama_start);
        let llama = Arc::clone(&self.runtime.brain().llama);
        let (settings, events) = (Arc::clone(&self.settings), self.events.clone());
        self.thread("llama-start", move || {
            let started = llama
                .start(&settings.llama)
                .and_then(|()| llama.wait_ready(LLAMA_START, &cancel));
            report_unless(&cancel, &events, started);
        });
    }

    pub(super) fn stop_llama(&mut self, cx: &AsyncApp) {
        renew(&mut self.llama_start);
        let llama = Arc::clone(&self.runtime.brain().llama);
        self.work(cx, move || llama.stop(), |_, _, ()| {});
    }

    /// Starts the LiteRT server, or starts it again when its settings changed.
    pub(super) fn start_litert(&mut self) {
        let cancel = renew(&mut self.litert_start);
        let litert = Arc::clone(&self.runtime.brain().litert);
        let mut settings = self.settings.litert.clone();
        // The user asks for it now, whatever happens on demand.
        settings.start_on_demand = true;
        let events = self.events.clone();
        self.thread("litert-start", move || {
            let started = litert.ensure_running(&settings, &cancel).map(drop);
            report_unless(&cancel, &events, started);
        });
    }

    pub(super) fn stop_litert(&mut self, cx: &AsyncApp) {
        renew(&mut self.litert_start);
        let litert = Arc::clone(&self.runtime.brain().litert);
        self.work(cx, move || litert.stop(), |_, _, ()| {});
    }

    /// Changes the LiteRT settings and lets a running server take them over.
    pub(super) fn change_litert(
        &mut self,
        cx: &mut AsyncApp,
        change: impl FnOnce(&mut LiteRtSettings),
    ) {
        self.change_settings(cx, |settings| change(&mut settings.litert));
        let state = &self.view.litert.state;
        if matches!(state, LlamaRunState::Starting | LlamaRunState::Ready) {
            self.start_litert();
        }
        self.push_snapshot(cx);
    }

    /// The Gemma model `id` names. A notice says so when there is none.
    fn litert_preset(&self, id: &str) -> Option<&'static Gemma4Preset> {
        let preset = fs_app::llm::find_gemma4_preset(id);
        if preset.is_none() {
            self.raise(
                NoticeSource::App,
                NoticeSeverity::Error,
                "llm.unknown_preset",
                format!("There is no model named {id}"),
            );
        }
        preset
    }

    pub(super) fn select_litert_preset(&mut self, cx: &mut AsyncApp, id: &str) {
        if let Some(preset) = self.litert_preset(id) {
            self.change_litert(cx, |litert| use_preset(litert, preset));
        }
    }

    /// Fetches a Gemma model with the `litert-lm` program and then uses it.
    /// Asking again, for this model or another, ends the download before.
    pub(super) fn download_litert_preset(&mut self, id: &str) {
        let Some(preset) = self.litert_preset(id) else {
            return;
        };
        let cancel = renew(&mut self.litert_download);
        self.raise(
            NoticeSource::App,
            NoticeSeverity::Info,
            "llm.litert_downloading",
            format!(
                "Downloading {} ({}) via litert-lm...",
                preset.id, preset.approx_size_gb
            ),
        );
        let (settings, events) = (self.settings.litert.clone(), self.events.clone());
        self.thread("litert-download", move || {
            let done = fs_app::llm::import_preset_via_cli(&settings, preset, &cancel);
            events.post(move |shell, cx| {
                // Whoever ended it knows.
                if cancel.load(Ordering::Acquire) {
                    return;
                }
                match done {
                    Ok(model) => {
                        log::info!("litert-lm imported {model}");
                        shell.raise(
                            NoticeSource::App,
                            NoticeSeverity::Info,
                            "llm.litert_downloaded",
                            format!("{} was downloaded and is used from now on", preset.id),
                        );
                        shell.change_litert(cx, |litert| use_preset(litert, preset));
                        shell.refresh_programs(cx);
                    }
                    Err(e) => shell.report(NoticeSource::App, &e),
                }
            });
        });
    }

    pub(super) fn import_litert_model(&self, cx: &AsyncApp) {
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Import a Gemma model")
            .add_filter("LiteRT and GGUF models", &["litertlm", "task", "gguf"])
            .pick_file();
        let answer = async move { dialog.await.map(PathBuf::from) };
        self.pick(cx, answer, |shell, _, source| {
            shell.copy_litert_model(source)
        });
    }

    fn copy_litert_model(&self, source: PathBuf) {
        self.raise(
            NoticeSource::App,
            NoticeSeverity::Info,
            "llm.importing",
            format!("Importing {}", source.display()),
        );
        let (folder, events) = (self.paths.models(), self.events.clone());
        self.thread("model-import", move || {
            let imported = fs_app::llm::import_gemma_model(&source, &folder);
            events.post(move |shell, cx| match imported {
                Ok(path) => {
                    let path = path.display().to_string();
                    shell.raise(
                        NoticeSource::App,
                        NoticeSeverity::Info,
                        "llm.imported",
                        format!("The model was imported to {path}"),
                    );
                    shell.change_litert(cx, |litert| litert.model_path = Some(path));
                }
                Err(e) => shell.report(NoticeSource::App, &e),
            });
        });
    }

    /* ── Subscription agents ── */

    /// Looks which of the programs the app can use are installed.
    pub(super) fn refresh_programs(&self, cx: &AsyncApp) {
        let settings = Arc::clone(&self.settings);
        self.work(
            cx,
            move || library::programs(&settings),
            |shell, cx, found| {
                shell.take_programs(found);
                shell.push_snapshot(cx);
            },
        );
    }

    fn take_programs(&mut self, found: Programs) {
        self.view.agy_available = found.agy;
        self.view.claude_available = found.claude;
        self.view.litert.binary_found = found.litert;
    }

    pub(super) fn refresh_cli_models(&self, cx: &AsyncApp) {
        let settings = Arc::clone(&self.settings);
        self.work(
            cx,
            move || {
                let found = library::programs(&settings);
                let models = found.agy.then(|| library::agy_models(&settings.cli_agent));
                (found, models)
            },
            |shell, cx, (found, models)| {
                let known = (shell.view.agy_available, shell.view.claude_available);
                shell.take_programs(found);
                match models {
                    Some(Ok(models)) => shell.show_cli_models(cx, models),
                    Some(Err(e)) => shell.report(NoticeSource::App, &e),
                    None => shell.raise(
                        NoticeSource::App,
                        NoticeSeverity::Info,
                        "llm.cli_not_found",
                        "The agy command was not found, so its models cannot be listed",
                    ),
                }
                if known != (found.agy, found.claude) {
                    shell.push_snapshot(cx);
                }
            },
        );
    }

    fn show_cli_models(&mut self, cx: &mut AsyncApp, agy: Vec<CliModelOption>) {
        self.view.agy_models.clone_from(&agy);
        // The claude command cannot list its models; the known ones stay.
        let claude = self.view.claude_models.clone();
        if let Some(main) = &self.main {
            main.update(cx, |root, _, cx| root.set_cli_models(agy, claude, cx));
        }
    }

    pub(super) fn test_cli_agent(&mut self, cx: &mut AsyncApp, id: String) {
        let settings = self.settings.cli_agent.clone();
        self.view.provider_test_status = None;
        self.push_snapshot(cx);
        let events = self.events.clone();
        self.thread("agent-test", move || {
            let prompt = PromptPair {
                system: "You are a connection test.".to_owned(),
                user: "Reply with OK".to_owned(),
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let asked = Instant::now();
            let answer = match id.as_str() {
                "cli_agy" => AgyCompletion::new(settings).complete(&prompt, &cancel),
                "cli_claude" => ClaudeCodeCompletion::new(settings).complete(&prompt, &cancel),
                other => Err(FsError::new(
                    "llm.unknown_agent",
                    format!("There is no agent named {other}"),
                )),
            };
            let seconds = asked.elapsed().as_secs_f32();
            events.post(move |shell, cx| shell.agent_answered(cx, id, answer, seconds));
        });
    }

    fn agent_answered(
        &mut self,
        cx: &mut AsyncApp,
        id: String,
        answer: Result<String, FsError>,
        seconds: f32,
    ) {
        let (ok, text) = match answer {
            Ok(_) => (true, format!("Answered in {seconds:.1} s")),
            Err(e) => {
                self.report(NoticeSource::App, &e);
                (false, e.message().to_owned())
            }
        };
        if ok {
            self.raise(
                NoticeSource::App,
                NoticeSeverity::Info,
                "llm.agent_ok",
                text.clone(),
            );
        }
        self.view.provider_test_status = Some((id, ok, text));
        self.push_snapshot(cx);
    }

    /* ── Voice ── */

    pub(super) fn refresh_voice(&self, cx: &AsyncApp) {
        let voice = Arc::clone(self.runtime.voice());
        self.work(
            cx,
            move || voice.state(),
            |shell, cx, state| {
                shell.take_voice(state);
                shell.push_snapshot(cx);
            },
        );
    }

    fn take_voice(&mut self, state: VoiceState) {
        let (readiness, detail) = match state {
            VoiceState::NotInstalled(why) => (TtsReadiness::NotInstalled, why),
            VoiceState::Ready(what) => (TtsReadiness::Ready, what),
            VoiceState::Failed(why) => (TtsReadiness::Failed, why),
        };
        self.view.tts_runtime_available = readiness != TtsReadiness::NotInstalled;
        self.view.tts_voices = if readiness == TtsReadiness::Ready {
            voices(&self.settings.tts.voice_id)
        } else {
            Vec::new()
        };
        self.view.tts = TtsSnapshot {
            readiness,
            detail,
            voices: self.view.tts_voices.iter().map(|v| v.id.clone()).collect(),
            selected_voice: Some(self.settings.tts.voice_id.clone()),
        };
    }

    pub(super) fn speak(&mut self, cx: &mut AsyncApp, text: String) {
        if text.trim().is_empty() {
            return;
        }
        self.speech += 1;
        let turn = self.speech;
        self.view.tts_speaking = true;
        self.push_snapshot(cx);
        let voice = Arc::clone(self.runtime.voice());
        let events = self.events.clone();
        let started = self.thread("speak", move || {
            let ended = events.clone();
            let spoken = voice.speak(&text, None, move || {
                ended.post(move |shell, cx| shell.speech_ended(cx, turn));
            });
            events.post(move |shell, cx| {
                if let Err(e) = spoken {
                    shell.report(NoticeSource::Engine, &e);
                    shell.speech_ended(cx, turn);
                }
                // The voice is loaded by now, or has said why not.
                shell.refresh_voice(cx);
            });
        });
        if !started {
            self.speech_ended(cx, turn);
        }
    }

    fn speech_ended(&mut self, cx: &mut AsyncApp, turn: u64) {
        if self.speech == turn {
            self.view.tts_speaking = false;
            self.push_snapshot(cx);
        }
    }

    pub(super) fn stop_speaking(&mut self, cx: &mut AsyncApp) {
        self.speaking_elsewhere(cx, false);
        let voice = Arc::clone(self.runtime.voice());
        self.work(cx, move || voice.stop(), |_, _, ()| {});
    }

    /// Somebody else has the voice now, or nobody: what the shell said before
    /// is over.
    pub(super) fn speaking_elsewhere(&mut self, cx: &mut AsyncApp, speaking: bool) {
        self.speech += 1;
        self.view.tts_speaking = speaking;
        self.push_snapshot(cx);
    }

    /* ── Updates ── */

    fn show_update(&mut self, cx: &mut AsyncApp, state: UpdateState) {
        self.view.update.state = state;
        self.push_snapshot(cx);
    }

    /// Nothing found or fetched for another channel is of use any more.
    pub(super) fn forget_update(&mut self) {
        renew(&mut self.update_cancel);
        self.update = None;
        self.staged = None;
        self.view.update.state = UpdateState::Unknown;
        self.runtime
            .notices()
            .dismiss(NoticeSource::Updater, UPDATE_AVAILABLE);
    }

    /// Looks for an update once, a while after the start. Nobody asked, so no
    /// window opens: a notice tells of a new version, and a failed look is only
    /// shown where updates are.
    pub(super) fn schedule_update_check(&self, cx: &AsyncApp) {
        let wanted = self.settings.app.update_checks && !fs_update::disabled_by_environment();
        if self.headless || !wanted {
            return;
        }
        self.later(cx, STARTUP_UPDATE_CHECK, |shell, cx| {
            if wants_startup_check(&shell.settings, &shell.view.update.state) {
                shell.look_for_updates(cx, true);
            }
        });
    }

    pub(super) fn check_for_updates(&mut self, cx: &mut AsyncApp) {
        self.look_for_updates(cx, false);
    }

    /// `announce` raises a notice for a new version.
    fn look_for_updates(&mut self, cx: &mut AsyncApp, announce: bool) {
        self.forget_update();
        self.show_update(cx, UpdateState::Checking);
        let cancel = Arc::clone(&self.update_cancel);
        let flag = Arc::clone(&cancel);
        let channel = self.view.update.channel;
        self.work(
            cx,
            move || {
                library::update_checker(channel)?
                    .check_for_update(&flag)
                    .map_err(|e| e.to_string())
            },
            move |shell, cx, found| {
                if !cancel.load(Ordering::Acquire) {
                    shell.update_found(cx, found, announce);
                }
            },
        );
    }

    fn update_found(
        &mut self,
        cx: &mut AsyncApp,
        found: Result<CheckOutcome, String>,
        announce: bool,
    ) {
        let state = match found {
            Ok(CheckOutcome::UpToDate | CheckOutcome::Ahead(_)) => UpdateState::UpToDate,
            Ok(CheckOutcome::Available(update)) => {
                let version = update.version.to_string();
                self.update = Some(update);
                if announce {
                    self.raise(
                        NoticeSource::Updater,
                        NoticeSeverity::Info,
                        UPDATE_AVAILABLE,
                        format!("Version {version} is available. Install it from the System page"),
                    );
                }
                UpdateState::Available { version }
            }
            // Shown, but a development build is not replaced.
            Ok(CheckOutcome::DevBuild(update)) => UpdateState::Available {
                version: update.version.to_string(),
            },
            Err(reason) => UpdateState::Failed { reason },
        };
        self.show_update(cx, state);
    }

    /// The first time fetches the update and checks its signature, the second
    /// ends the app and installs it.
    pub(super) fn install_update(&mut self, cx: &mut AsyncApp) {
        if let Some(staged) = self.staged.clone() {
            return self.apply_update(staged);
        }
        if matches!(self.view.update.state, UpdateState::Downloading { .. }) {
            return;
        }
        let Some(update) = self.update.clone() else {
            self.raise(
                NoticeSource::Updater,
                NoticeSeverity::Info,
                "update.none",
                "A development build is not updated. Build the new version instead",
            );
            return;
        };
        let cancel = renew(&mut self.update_cancel);
        let channel = self.view.update.channel;
        let events = self.events.clone();
        self.show_update(cx, UpdateState::Downloading { fraction: 0.0 });
        let started = self.thread("update-download", move || {
            let mut shown = 0.0;
            let fetched = library::update_checker(channel).and_then(|checker| {
                let verified = checker.download_and_verify(&update, &cancel, &mut |progress| {
                    let Some(total) = progress.total.filter(|total| *total > 0) else {
                        return;
                    };
                    let fraction = (progress.downloaded as f64 / total as f64) as f32;
                    if fraction - shown >= 0.01 {
                        shown = fraction;
                        let flag = Arc::clone(&cancel);
                        events.post(move |shell, cx| {
                            if !flag.load(Ordering::Acquire) {
                                shell.show_update(cx, UpdateState::Downloading { fraction });
                            }
                        });
                    }
                });
                let artifact = verified.map_err(|e| e.to_string())?;
                Ok(PendingUpdate { checker, artifact })
            });
            let version = update.version.to_string();
            events.post(move |shell, cx| {
                if cancel.load(Ordering::Acquire) {
                    return;
                }
                let state = match fetched {
                    Ok(staged) => {
                        shell.staged = Some(staged);
                        UpdateState::ReadyToInstall { version }
                    }
                    Err(reason) => UpdateState::Failed { reason },
                };
                shell.show_update(cx, state);
            });
        });
        if !started {
            self.forget_update();
            self.push_snapshot(cx);
        }
    }

    /// Ends the app; `main` runs the installer once nothing is in use.
    fn apply_update(&mut self, staged: PendingUpdate) {
        let busy = self.stage != TakeStage::Idle
            || self.view.live.is_active
            || self.view.is_file_job_running;
        if busy {
            self.raise(
                NoticeSource::Updater,
                NoticeSeverity::Warning,
                "update.busy",
                "The update can be installed once the recording or transcription is over",
            );
            return;
        }
        self.fatal = Some(Failure::Update(Box::new(staged)));
    }

    /// The app ends: nothing is fetched or started any more.
    pub(super) fn cancel_jobs(&mut self) {
        for download in self.downloads.values() {
            download.cancel.store(true, Ordering::Release);
        }
        let flags = [
            &self.llama_start,
            &self.litert_start,
            &self.litert_download,
            &self.update_cancel,
        ];
        for flag in flags {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Voices that come with the models the app can read with: id, label, language.
const KNOWN_VOICES: [(&str, &str, Option<&str>); 8] = [
    ("af_heart", "Heart (Kokoro)", Some("en-US")),
    ("af_bella", "Bella (Kokoro)", Some("en-US")),
    ("am_adam", "Adam (Kokoro)", Some("en-US")),
    ("am_michael", "Michael (Kokoro)", Some("en-US")),
    ("bf_emma", "Emma (Kokoro)", Some("en-GB")),
    ("bm_george", "George (Kokoro)", Some("en-GB")),
    ("F2", "F2 (TinyVoca)", None),
    ("M2", "M2 (TinyVoca)", None),
];

/// The voices to choose from. The runtime cannot list what a model offers, so
/// these are the model's own default, the well-known ones, and the one in the
/// settings.
fn voices(configured: &str) -> Vec<VoiceOption> {
    let voice = |id: &str, label: &str, language: Option<&str>| VoiceOption {
        id: id.to_owned(),
        label: label.to_owned(),
        language: language.map(str::to_owned),
    };
    let mut voices = vec![voice("", "Default", None)];
    voices.extend(KNOWN_VOICES.map(|(id, label, language)| voice(id, label, language)));
    let configured = configured.trim();
    if !voices.iter().any(|known| known.id == configured) {
        voices.push(voice(configured, configured, None));
    }
    voices
}

/// Makes the server run `preset`.
fn use_preset(litert: &mut LiteRtSettings, preset: &Gemma4Preset) {
    preset.repo.clone_into(&mut litert.model_repo);
    preset.filename.clone_into(&mut litert.model_file);
    // An imported file would win over the preset.
    litert.model_path = None;
}

fn report_unless(cancel: &AtomicBool, events: &Events, started: Result<(), FsError>) {
    if let Err(e) = started
        && !cancel.load(Ordering::Acquire)
    {
        events.post(move |shell, _| shell.report(NoticeSource::App, &e));
    }
}

fn delete_patiently(folder: &Path, id: &str) -> Result<(), FsError> {
    let mut left = DELETE_ATTEMPTS;
    loop {
        left -= 1;
        match models::delete(folder, id) {
            Err(_) if left > 0 => std::thread::sleep(DELETE_PAUSE),
            done => return done,
        }
    }
}

/// The model the server runs, without its folder and extension.
fn litert_model(settings: &LiteRtSettings) -> String {
    let file = settings
        .model_path
        .as_deref()
        .filter(|path| !path.trim().is_empty())
        .unwrap_or(&settings.model_file);
    Path::new(file).file_stem().map_or_else(
        || file.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_attempt_ends_the_one_before() {
        let mut current = Arc::new(AtomicBool::new(false));
        let first = renew(&mut current);
        assert!(!first.load(Ordering::Acquire));
        let second = renew(&mut current);
        assert!(first.load(Ordering::Acquire), "the first one is cancelled");
        assert!(!second.load(Ordering::Acquire));
        assert!(Arc::ptr_eq(&second, &current));
    }

    #[test]
    fn an_imported_model_is_named_before_the_preset() {
        let mut settings = LiteRtSettings {
            model_file: "gemma-4-E4B-it.litertlm".to_owned(),
            model_path: None,
            ..LiteRtSettings::default()
        };
        assert_eq!(litert_model(&settings), "gemma-4-E4B-it");
        settings.model_path = Some("models/litert/mine.task".to_owned());
        assert_eq!(litert_model(&settings), "mine");
        settings.model_path = Some("  ".to_owned());
        assert_eq!(litert_model(&settings), "gemma-4-E4B-it");
    }

    #[test]
    fn the_models_own_voice_can_always_be_chosen() {
        let ids = |configured| -> Vec<String> {
            let offered = voices(configured);
            offered.into_iter().map(|voice| voice.id).collect()
        };
        let offered = [
            "",
            "af_heart",
            "af_bella",
            "am_adam",
            "am_michael",
            "bf_emma",
            "bm_george",
            "F2",
            "M2",
        ];
        assert_eq!(ids(""), offered);
        assert_eq!(ids("  "), offered);
        // One that is offered already is not offered twice.
        assert_eq!(ids("bf_emma"), offered);
        let with_own = ids("aria");
        assert_eq!(with_own[..offered.len()], offered);
        assert_eq!(with_own[offered.len()..], ["aria"]);
    }

    #[test]
    fn a_downloaded_preset_wins_over_an_imported_file() {
        let preset = fs_app::llm::find_gemma4_preset("gemma-4-E2B-it").expect("a known model");
        let mut settings = LiteRtSettings {
            model_path: Some("models/litert/mine.task".to_owned()),
            ..LiteRtSettings::default()
        };
        use_preset(&mut settings, preset);
        assert_eq!(settings.model_repo, preset.repo);
        assert_eq!(settings.model_file, preset.filename);
        assert_eq!(settings.model_path, None);
        assert_eq!(litert_model(&settings), preset.id);
    }

    #[test]
    fn updates_are_only_looked_for_at_startup_when_wanted_and_not_known_yet() {
        let mut settings = Settings::default();
        assert!(wants_startup_check(&settings, &UpdateState::Unknown));
        // The user was faster: their check or download goes on.
        assert!(!wants_startup_check(&settings, &UpdateState::Checking));
        let downloading = UpdateState::Downloading { fraction: 0.5 };
        assert!(!wants_startup_check(&settings, &downloading));
        settings.app.update_checks = false;
        assert!(!wants_startup_check(&settings, &UpdateState::Unknown));
    }
}
