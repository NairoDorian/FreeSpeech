//! What the shell shows, read from the disk, the system or another program.
//!
//! Everything here may block: the shell calls it from a worker thread and gets
//! the result back as an event.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use fs_app::llm::{LiteRtSupervisor, LlamaSupervisor, ServerStatus};
use fs_core::FsError;
use fs_engine::gpu_addons::{self, CudaAddonOffer, CudaAddonStatus, CudaAddonUnavailable};
use fs_settings::{CliAgentSettings, Settings};
use fs_store::{
    HistoryEntry, HistoryStore, RecallEncryptionStatus, RecallNoteMeta, StatisticsRange,
    StatisticsSummary,
};
use fs_ui::shell::{CliModelOption, DayBucket, LlamaRunState, ReleaseChannel};

/// How many entries the history list holds, and how many a search returns.
const HISTORY_ROWS: u32 = 100;
const STATISTICS_DAYS: f64 = 30.0;
const DAY_MS: f64 = 86_400_000.0;
/// Lines of a server's output worth showing.
const LOG_TAIL: usize = 40;

/* ───────────────────────── History ───────────────────────── */

#[derive(Default)]
pub struct History {
    pub entries: Vec<HistoryEntry>,
    /// The query and what it found, best match first.
    pub results: Option<(String, Vec<i32>)>,
    /// What the language model took for the newest entry.
    pub last_llm_ms: Option<u64>,
}

/// The newest entries and, with a `query`, what it finds. `hidden` is an entry
/// that is about to be deleted.
pub fn history(store: &HistoryStore, query: &str, hidden: Option<i32>) -> Result<History, FsError> {
    let mut entries = store.get_entries(None, Some(HISTORY_ROWS))?.entries;
    let last_llm_ms = entries
        .first()
        .and_then(|entry| entry.post_processing_latency_ms)
        .map(|ms| ms.max(0.0) as u64);
    let results = if query.is_empty() {
        None
    } else {
        let hits = store.search_entries(query, HISTORY_ROWS)?;
        let ids = hits
            .iter()
            .map(|hit| hit.entry.id)
            .filter(|id| Some(*id) != hidden)
            .collect();
        for hit in hits {
            if !entries.iter().any(|entry| entry.id == hit.entry.id) {
                entries.push(hit.entry);
            }
        }
        Some((query.to_owned(), ids))
    };
    entries.retain(|entry| Some(entry.id) != hidden);
    Ok(History {
        entries,
        results,
        last_llm_ms,
    })
}

/// What an entry delivered: the polished text, or else the transcript.
pub fn entry_text(entry: &HistoryEntry) -> &str {
    entry
        .post_processed_text
        .as_deref()
        .filter(|text| !text.trim().is_empty())
        .unwrap_or(&entry.transcription_text)
}

pub struct Statistics {
    pub summary: StatisticsSummary,
    pub daily: Vec<DayBucket>,
}

/// The last thirty days.
pub fn statistics(store: &HistoryStore, now_ms: f64) -> Result<Statistics, FsError> {
    let start_ms = (now_ms - STATISTICS_DAYS * DAY_MS).max(0.0);
    let range = || StatisticsRange {
        start_ms,
        end_ms: now_ms,
    };
    let daily = store
        .daily_statistics(range())?
        .into_iter()
        .map(|day| DayBucket {
            // "2027-01-02" as "01-02": the chart has no room for the year.
            label: day.date.get(5..).unwrap_or(&day.date).to_owned(),
            dictations: day.dictations,
            words: day.words,
            wpm: day.avg_wpm,
        })
        .collect();
    Ok(Statistics {
        summary: store.summarize_statistics(range())?,
        daily,
    })
}

/* ───────────────────────── Devices ───────────────────────── */

pub fn microphones() -> Vec<String> {
    match fs_audio::list_input_devices() {
        Ok(devices) => devices.into_iter().map(|device| device.name).collect(),
        Err(e) => {
            log::warn!("The microphones could not be listed: {e}");
            Vec::new()
        }
    }
}

/// Used and total megabytes of the GPU with the most memory.
pub fn vram() -> Option<(u32, u32)> {
    let megabytes = |bytes: u64| u32::try_from(bytes / (1024 * 1024)).unwrap_or(u32::MAX);
    fs_engine::list_compute_devices()
        .iter()
        .filter(|device| device.is_gpu() && device.memory_total > 0)
        .max_by_key(|device| device.memory_total)
        .map(|device| {
            let used = device.memory_total.saturating_sub(device.memory_free);
            (megabytes(used), megabytes(device.memory_total))
        })
}

/* ───────────────────────── Language models ───────────────────────── */

/// Which of the programs the app can work with are installed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Programs {
    pub agy: bool,
    pub claude: bool,
    pub litert: bool,
}

pub fn programs(settings: &Settings) -> Programs {
    let path = |configured: &Option<String>| configured.clone().unwrap_or_default();
    let cli = &settings.cli_agent;
    Programs {
        agy: fs_app::llm::probe_agy_binary(&path(&cli.agy_binary)).is_some(),
        claude: fs_app::llm::probe_claude_binary(&path(&cli.claude_binary)).is_some(),
        litert: fs_app::llm::probe_litert_binary(&path(&settings.litert.binary_path)).is_some(),
    }
}

/// The models the `agy` subscription offers.
pub fn agy_models(settings: &CliAgentSettings) -> Result<Vec<CliModelOption>, FsError> {
    let binary = settings.agy_binary.as_deref().unwrap_or_default();
    let models = fs_app::llm::discover_agy_models(binary)?;
    Ok(models
        .into_iter()
        .map(|model| CliModelOption {
            id: model.id,
            label: model.label,
            family: (!model.provider.is_empty()).then_some(model.provider),
        })
        .collect())
}

/// The models a Claude subscription offers. The `claude` command cannot list
/// them.
pub fn claude_models() -> Vec<CliModelOption> {
    [
        ("claude-sonnet-5-6", "Claude Sonnet 5.6 (Fast)"),
        ("claude-opus-5-6", "Claude Opus 5.6 (Deep Reasoning)"),
    ]
    .into_iter()
    .map(|(id, label)| CliModelOption {
        id: id.to_owned(),
        label: label.to_owned(),
        family: Some("Anthropic".to_owned()),
    })
    .collect()
}

/// A supervised server: how it is, and the end of its output.
#[derive(Clone, Debug, PartialEq)]
pub struct Server {
    pub state: LlamaRunState,
    pub log_tail: Vec<String>,
}

impl Server {
    fn new(status: ServerStatus, mut log: Vec<String>) -> Self {
        let state = match status {
            ServerStatus::Stopped => LlamaRunState::Stopped,
            ServerStatus::Starting => LlamaRunState::Starting,
            ServerStatus::Ready => LlamaRunState::Ready,
            ServerStatus::Failed(why) => LlamaRunState::Failed(why),
        };
        let older = log.len().saturating_sub(LOG_TAIL);
        log.drain(..older);
        Self {
            state,
            log_tail: log,
        }
    }

    pub fn llama(supervisor: &LlamaSupervisor) -> Self {
        Self::new(supervisor.status(), supervisor.logs())
    }

    pub fn litert(supervisor: &LiteRtSupervisor) -> Self {
        Self::new(supervisor.status(), supervisor.logs())
    }
}

/* ───────────────────────── CUDA ───────────────────────── */

fn nvidia_gpus() -> Vec<gpu_addons::NvidiaGpu> {
    let mut command = Command::new("nvidia-smi");
    command
        .args(["--query-gpu=name,compute_cap", "--format=csv,noheader"])
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        // CREATE_NO_WINDOW
        command.creation_flags(0x0800_0000);
    }
    match command.output() {
        Ok(output) => parse_gpus(&String::from_utf8_lossy(&output.stdout)),
        Err(e) => {
            log::info!("nvidia-smi does not run: {e}");
            Vec::new()
        }
    }
}

/// Reads lines like `NVIDIA GeForce RTX 4090, 8.9`.
fn parse_gpus(listing: &str) -> Vec<gpu_addons::NvidiaGpu> {
    listing
        .lines()
        .filter_map(|line| {
            let (name, capability) = line.rsplit_once(',')?;
            let capability = capability.trim();
            let (major, minor) = capability.split_once('.')?;
            let (major, minor): (u32, u32) = (major.parse().ok()?, minor.parse().ok()?);
            Some(gpu_addons::NvidiaGpu {
                name: name.trim().to_owned(),
                compute_capability: capability.to_owned(),
                sm: major * 10 + minor,
            })
        })
        .collect()
}

fn no_cuda(why: &CudaAddonStatus) -> FsError {
    let message = match why.unavailable {
        _ if why.installing => "The CUDA package is being installed already",
        Some(CudaAddonUnavailable::Platform) => "There is no CUDA package for this system",
        Some(CudaAddonUnavailable::NoNvidiaGpu) => "No NVIDIA graphics card was found",
        Some(CudaAddonUnavailable::NotPublished) => "This version has no CUDA package",
        Some(CudaAddonUnavailable::OtherBuild) => "The CUDA package was made for another build",
        Some(CudaAddonUnavailable::NoPackageForGpu) => "No CUDA package fits this graphics card",
        Some(CudaAddonUnavailable::DriverTooOld) => "The NVIDIA driver is too old for CUDA",
        Some(CudaAddonUnavailable::LookupFailed) => "The CUDA package could not be looked up",
        None => "No CUDA package is offered",
    };
    FsError::new("engine.cuda_unavailable", message)
}

/// Fetches and installs the CUDA package that fits this machine. `on_offer`
/// learns what is about to be downloaded. Returns what to tell the user.
pub fn install_cuda(
    data: &Path,
    version: &str,
    on_offer: impl FnOnce(&CudaAddonOffer),
) -> Result<&'static str, FsError> {
    let status = gpu_addons::get_cuda_addon_status(data, version, &nvidia_gpus(), None, true);
    if status.active.is_some() {
        return Ok("CUDA is in use already");
    }
    if status.restart_required {
        return Ok("The CUDA package is installed. Restart the app to use it");
    }
    let Some(offer) = &status.offer else {
        return Err(no_cuda(&status));
    };
    on_offer(offer);
    let mut logged = 0;
    gpu_addons::install_cuda_addon(data, version, &offer.arch, |progress| {
        let tenths = (progress.downloaded_bytes * 10)
            .checked_div(progress.total_bytes)
            .unwrap_or(0);
        if tenths != logged {
            logged = tenths;
            log::info!("CUDA {} {}: {tenths}0 %", progress.phase, progress.part);
        }
    })?;
    Ok("The CUDA package is installed. Restart the app to use it")
}

/* ───────────────────────── Recall ───────────────────────── */

/// Whether the vault is encrypted, and its notes.
pub fn vault(root: &Path) -> (RecallEncryptionStatus, Vec<RecallNoteMeta>) {
    let encryption = RecallEncryptionStatus {
        enabled: fs_store::is_encrypted(root),
        unlocked: fs_store::is_unlocked(),
    };
    let notes = match fs_store::list_notes_any(root) {
        Ok((notes, _)) => notes,
        Err(e) => {
            log::warn!("The Recall notes could not be listed: {e}");
            Vec::new()
        }
    };
    (encryption, notes)
}

/// Creates `name` in `parent`, or `name-2`, `name-3`, … when it is taken.
fn new_folder(parent: &Path, name: &str) -> Result<PathBuf, String> {
    for number in 1..1000 {
        let folder = if number == 1 {
            parent.join(name)
        } else {
            parent.join(format!("{name}-{number}"))
        };
        match std::fs::create_dir(&folder) {
            Ok(()) => return Ok(folder),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("Could not create {}: {e}", folder.display())),
        }
    }
    Err(format!("{} holds too many exports", parent.display()))
}

/// Writes the notes as plain Markdown into a new folder inside `parent`.
/// Returns what to tell the user.
pub fn export_recall(root: &Path, parent: &Path) -> Result<String, String> {
    let encrypted = fs_store::is_encrypted(root);
    if encrypted && !fs_store::is_unlocked() {
        return Err("Unlock the vault before exporting it".to_owned());
    }
    let folder = new_folder(parent, "recall-export")?;
    if !encrypted {
        let report = fs_store::export_decrypted_vault(root, "", &folder)?;
        return Ok(format!(
            "{} notes and {} recordings were exported to {}",
            report.notes_exported,
            report.audio_exported,
            folder.display()
        ));
    }
    let (notes, _) = fs_store::list_notes_any(root)?;
    for note in &notes {
        let content = fs_store::read_note_any(root, &note.id)?;
        let path = folder.join(format!("{}.md", note.id));
        let tags = if note.tags.is_empty() {
            String::new()
        } else {
            format!("Tags: {}\n\n", note.tags.join(", "))
        };
        std::fs::write(
            &path,
            format!("# {}\n\n{tags}{}\n", note.title, content.body),
        )
        .map_err(|e| format!("Could not write {}: {e}", path.display()))?;
    }
    Ok(format!(
        "{} notes were exported, unencrypted and without their recordings, to {}",
        notes.len(),
        folder.display()
    ))
}

/* ───────────────────────── Transcripts ───────────────────────── */

/// Writes several transcripts into one file, in the format its extension asks
/// for: JSON, Markdown, or plain text.
pub fn export_transcripts(files: &[(PathBuf, PathBuf)], target: &Path) -> Result<(), FsError> {
    let mut texts = Vec::with_capacity(files.len());
    for (source, output) in files {
        let text = std::fs::read_to_string(output).map_err(|e| {
            FsError::from_io(
                "files.export",
                format!("Could not read {}", output.display()),
                e,
            )
        })?;
        let name = source
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        texts.push((name, text));
    }
    let extension = target
        .extension()
        .map(|extension| extension.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    std::fs::write(target, join_transcripts(&texts, &extension)).map_err(|e| {
        FsError::from_io(
            "files.export",
            format!("Could not write {}", target.display()),
            e,
        )
    })
}

fn join_transcripts(texts: &[(String, String)], extension: &str) -> String {
    let sections = |mark: &str| {
        texts
            .iter()
            .map(|(name, text)| format!("{mark}{name}\n\n{}\n", text.trim()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    match extension {
        "json" => {
            let list: Vec<_> = texts
                .iter()
                .map(|(name, text)| serde_json::json!({ "file": name, "text": text.trim() }))
                .collect();
            format!("{:#}\n", serde_json::Value::Array(list))
        }
        "md" => sections("## "),
        _ => sections(""),
    }
}

/* ───────────────────────── Updates ───────────────────────── */

/// The updater of this build, looking at `channel`.
pub fn update_checker(channel: ReleaseChannel) -> Result<fs_update::UpdateChecker, String> {
    let info = crate::cli::build_info();
    let installation = fs_update::Installation::detect().map_err(|e| e.to_string())?;
    let target = installation.target(info.gpu_backend);
    let version = fs_update::Version::parse(info.version)
        .unwrap_or_else(|_| fs_update::Version::new(0, 0, 0));
    Ok(fs_update::UpdateChecker::new(fs_update::UpdaterConfig {
        running: fs_update::RunningBuild {
            version,
            commit: info.commit.to_owned(),
            commit_time: info.commit_time,
            channel: info.channel.to_owned(),
            dev_build: info.debug_assertions || info.channel == "local",
        },
        channel: match channel {
            ReleaseChannel::Stable => fs_update::Channel::Stable,
            ReleaseChannel::Weekly => fs_update::Channel::Weekly,
            ReleaseChannel::Nightly => fs_update::Channel::Nightly,
            ReleaseChannel::Dev => fs_update::Channel::Dev,
        },
        installation,
        target,
        public_key: fs_update::PUBLIC_KEY.to_owned(),
        manifest_url: None,
    }))
}

/// A verified update, to be installed once the app has ended.
#[derive(Clone)]
pub struct PendingUpdate {
    pub checker: fs_update::UpdateChecker,
    pub artifact: fs_update::VerifiedArtifact,
}

impl PendingUpdate {
    /// Starts the installer, which starts the new version. Exit right after.
    pub fn install(&self) -> Result<(), String> {
        self.checker
            .install_and_restart(&self.artifact, fs_update::InstallerUi::Passive, &[])
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_cards_are_read_from_the_listing() {
        let gpus = parse_gpus("NVIDIA GeForce RTX 4090, 8.9\nTesla, V100, 7.0\nbroken line\n");
        let found: Vec<_> = gpus.iter().map(|gpu| (gpu.name.as_str(), gpu.sm)).collect();
        assert_eq!(
            found,
            [("NVIDIA GeForce RTX 4090", 89), ("Tesla, V100", 70)]
        );
        assert!(parse_gpus("").is_empty());
    }

    #[test]
    fn the_claude_models_can_be_told_apart() {
        let models = claude_models();
        let ids: Vec<_> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(ids, ["claude-sonnet-5-6", "claude-opus-5-6"]);
        assert_eq!(models[0].label, "Claude Sonnet 5.6 (Fast)");
        assert_eq!(models[1].label, "Claude Opus 5.6 (Deep Reasoning)");
    }

    #[test]
    fn only_the_end_of_a_long_log_is_kept() {
        let log: Vec<_> = (0..100).map(|line| line.to_string()).collect();
        let server = Server::new(ServerStatus::Ready, log);
        assert_eq!(server.log_tail.len(), LOG_TAIL);
        assert_eq!(server.log_tail.last().map(String::as_str), Some("99"));
        let quiet = Server::new(ServerStatus::Stopped, vec!["one".to_owned()]);
        assert_eq!(quiet.log_tail, ["one"]);
    }

    #[test]
    fn transcripts_join_in_every_format() {
        let texts = [
            ("a.wav".to_owned(), "Hello \"you\"\n".to_owned()),
            ("b.wav".to_owned(), "World".to_owned()),
        ];
        let plain = join_transcripts(&texts, "txt");
        assert_eq!(plain, "a.wav\n\nHello \"you\"\n\nb.wav\n\nWorld\n");
        assert!(join_transcripts(&texts, "md").starts_with("## a.wav\n\n"));
        let json: serde_json::Value =
            serde_json::from_str(&join_transcripts(&texts, "json")).expect("valid JSON");
        assert_eq!(json[0]["text"], "Hello \"you\"");
        assert_eq!(json[1]["file"], "b.wav");
    }

    #[test]
    fn an_export_never_reuses_a_folder() {
        let parent = std::env::temp_dir().join(format!("fs-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&parent);
        std::fs::create_dir_all(&parent).expect("a folder");
        let first = new_folder(&parent, "notes").expect("created");
        let second = new_folder(&parent, "notes").expect("created");
        assert_eq!(first, parent.join("notes"));
        assert_eq!(second, parent.join("notes-2"));
        let _ = std::fs::remove_dir_all(&parent);
    }
}
