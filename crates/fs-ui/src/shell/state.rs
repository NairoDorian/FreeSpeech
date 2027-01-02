//! The shell's view model, its typed commands and the rules that need no window.
//!
//! The host (`apps/freespeech`) owns the truth. It hands the shell a [`ShellSnapshot`] and
//! receives [`ShellCommand`]s back. A setting the user changes is applied to the shell's own copy
//! at once, so the control answers without waiting for the host; the host persists the same
//! [`SettingChange`] through [`SettingChange::apply`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use fs_core::{FailureRecord, LatencyReceipt, Notice, NoticeSource, SecretText, TranscriptToken};
use fs_settings::{
    Accelerator, ActivationMode, AfterInsert, AppOverride, CliAgentSettings, DenoiseMode,
    FileTranscriptionSettings, HistoryRetention, InsertMethod, LiteRtBackend, LiteRtSettings,
    LiveFftSettings, LiveModeSettings, LlamaSettings, LlmPrompt, MAX_UI_SCALE, MAX_VAD_HANG_MS,
    MAX_VAD_PREFILL_MS, MAX_VAD_THRESHOLD, MIN_UI_SCALE, MIN_VAD_THRESHOLD, MultiSttSettings,
    OverlayAnchor, OverlayMode, OverlayScopeSettings, Settings, SoundTheme, Theme, TtsSettings,
    TypographySettings, UpdateChannel, is_hex_color,
};
use fs_store::{
    HistoryEntry, ModelInfo, RecallEncryptionStatus, RecallNoteMeta, StatisticsSummary,
};
use gpui_kit::component::IconName;

/// Receives every command the shell emits.
pub type CommandSink = Arc<dyn Fn(ShellCommand) + Send + Sync>;

/* ───────────────────────── Navigation ───────────────────────── */

/// The eight workspaces of the shell, in rail order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkspaceId {
    #[default]
    Dictate,
    Transcribe,
    ModelsAi,
    AudioPipeline,
    VisualsOverlay,
    Appearance,
    Statistics,
    System,
}

impl WorkspaceId {
    pub const ALL: [Self; 8] = [
        Self::Dictate,
        Self::Transcribe,
        Self::ModelsAi,
        Self::AudioPipeline,
        Self::VisualsOverlay,
        Self::Appearance,
        Self::Statistics,
        Self::System,
    ];

    /// Position in the rail, from zero.
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::Dictate => 0,
            Self::Transcribe => 1,
            Self::ModelsAi => 2,
            Self::AudioPipeline => 3,
            Self::VisualsOverlay => 4,
            Self::Appearance => 5,
            Self::Statistics => 6,
            Self::System => 7,
        }
    }

    /// The workspace `Ctrl+digit` opens.
    #[must_use]
    pub fn from_digit(digit: u32) -> Option<Self> {
        let index = usize::try_from(digit).ok()?.checked_sub(1)?;
        Self::ALL.get(index).copied()
    }

    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Self::Dictate => "Dictate",
            Self::Transcribe => "Transcribe",
            Self::ModelsAi => "Models & AI",
            Self::AudioPipeline => "Audio & Pipeline",
            Self::VisualsOverlay => "Visuals & Overlay",
            Self::Appearance => "Appearance",
            Self::Statistics => "Statistics",
            Self::System => "System",
        }
    }

    /// One-line description shown below the workspace page heading.
    #[must_use]
    pub fn subtitle(self) -> &'static str {
        match self {
            Self::Dictate => "Global hotkeys, live level check, insertion rules and Fix-Last-Take",
            Self::Transcribe => {
                "History playback, batch file queue, live sessions and Recall vault"
            }
            Self::ModelsAi => {
                "Speech models, Multi-STT, cloud/local brains, Gemma 4 LiteRT, CLI agents and TTS"
            }
            Self::AudioPipeline => "Microphone, voice activity timing, RNNoise and feedback chimes",
            Self::VisualsOverlay => {
                "Recording overlay card, smooth scopes, Live FFT and Live Canvas"
            }
            Self::Appearance => "Theme, accent color, UI scale and typefaces",
            Self::Statistics => {
                "Daily usage trends, decode latency percentiles and model breakdown"
            }
            Self::System => "Updates, build diagnostics, local MCP grants and shortcuts",
        }
    }

    /// The verified bundled kit SVG icon for this workspace.
    #[must_use]
    pub fn icon(self) -> IconName {
        match self {
            Self::Dictate => IconName::Mic,
            Self::Transcribe => IconName::FileText,
            Self::ModelsAi => IconName::Cpu,
            Self::AudioPipeline => IconName::Settings2,
            Self::VisualsOverlay => IconName::LayoutDashboard,
            Self::Appearance => IconName::Palette,
            Self::Statistics => IconName::ChartPie,
            Self::System => IconName::Settings,
        }
    }

    /// The key hint on the rail.
    #[must_use]
    pub fn badge(self) -> &'static str {
        match self {
            Self::Dictate => "^1",
            Self::Transcribe => "^2",
            Self::ModelsAi => "^3",
            Self::AudioPipeline => "^4",
            Self::VisualsOverlay => "^5",
            Self::Appearance => "^6",
            Self::Statistics => "^7",
            Self::System => "^8",
        }
    }

    /// Human-readable shortcut hint for tooltips.
    #[must_use]
    pub fn shortcut_hint(self) -> &'static str {
        match self {
            Self::Dictate => "Ctrl+1",
            Self::Transcribe => "Ctrl+2",
            Self::ModelsAi => "Ctrl+3",
            Self::AudioPipeline => "Ctrl+4",
            Self::VisualsOverlay => "Ctrl+5",
            Self::Appearance => "Ctrl+6",
            Self::Statistics => "Ctrl+7",
            Self::System => "Ctrl+8",
        }
    }

    /// Debug selector of the rail entry.
    #[must_use]
    pub fn rail_selector(self) -> &'static str {
        match self {
            Self::Dictate => "rail-dictate",
            Self::Transcribe => "rail-transcribe",
            Self::ModelsAi => "rail-models",
            Self::AudioPipeline => "rail-audio",
            Self::VisualsOverlay => "rail-visuals",
            Self::Appearance => "rail-appearance",
            Self::Statistics => "rail-statistics",
            Self::System => "rail-system",
        }
    }

    /// Debug selector of the workspace's page.
    #[must_use]
    pub fn page_selector(self) -> &'static str {
        match self {
            Self::Dictate => "ws-dictate",
            Self::Transcribe => "ws-transcribe",
            Self::ModelsAi => "ws-models",
            Self::AudioPipeline => "ws-audio",
            Self::VisualsOverlay => "ws-visuals",
            Self::Appearance => "ws-appearance",
            Self::Statistics => "ws-statistics",
            Self::System => "ws-system",
        }
    }
}

/// A sub-tab enum: its choices in order, with a label and a debug selector each.
macro_rules! sub_tabs {
    ($(#[$doc:meta])* $name:ident { $($variant:ident => ($label:literal, $selector:literal)),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub enum $name {
            #[default]
            $($variant),+
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            #[must_use]
            pub fn label(self) -> &'static str {
                match self { $(Self::$variant => $label),+ }
            }

            #[must_use]
            pub fn selector(self) -> &'static str {
                match self { $(Self::$variant => $selector),+ }
            }
        }
    };
}

sub_tabs! {
    /// Tabs of the Transcribe workspace.
    TranscribeTab {
        History => ("History", "tab-history"),
        Files => ("File Transcription", "tab-files"),
        Live => ("Live Mode", "tab-live"),
        Recall => ("Recall Vault", "tab-recall"),
    }
}

sub_tabs! {
    /// Tabs of the Models & AI workspace.
    ModelsTab {
        Catalog => ("Catalog", "tab-catalog"),
        MultiStt => ("Multi-STT", "tab-multi-stt"),
        PostProcess => ("Brain & Post-Process", "tab-post-process"),
        Voice => ("Voice / TTS", "tab-voice"),
    }
}

sub_tabs! {
    /// Tabs of the Visuals & Overlay workspace.
    VisualsTab {
        Overlay => ("Overlay & Scope", "tab-overlay"),
        LiveFft => ("Live FFT", "tab-live-fft"),
        Canvas => ("Live Canvas", "tab-canvas"),
    }
}

/// The popovers of the status bar. One is open at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusPopover {
    Engine,
    Audio,
    Latency,
    Notices,
}

impl StatusPopover {
    pub const ALL: [Self; 4] = [Self::Engine, Self::Audio, Self::Latency, Self::Notices];

    /// Debug selector of the status bar segment.
    #[must_use]
    pub fn segment_selector(self) -> &'static str {
        match self {
            Self::Engine => "status-engine",
            Self::Audio => "status-audio",
            Self::Latency => "status-latency",
            Self::Notices => "status-notices",
        }
    }

    /// Debug selector of the open popover.
    #[must_use]
    pub fn panel_selector(self) -> &'static str {
        match self {
            Self::Engine => "popover-engine",
            Self::Audio => "popover-audio",
            Self::Latency => "popover-latency",
            Self::Notices => "popover-notices",
        }
    }
}

/* ───────────────────────── View-model records ───────────────────────── */

/// What dictation is doing right now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DictationPhase {
    #[default]
    Idle,
    Recording,
    Transcribing,
}

/// The release channel shown by the updater card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReleaseChannel {
    #[default]
    Stable,
    Weekly,
    Nightly,
    Dev,
}

impl ReleaseChannel {
    pub const ALL: [Self; 4] = [Self::Stable, Self::Weekly, Self::Nightly, Self::Dev];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Stable => "Stable",
            Self::Weekly => "Weekly",
            Self::Nightly => "Nightly",
            Self::Dev => "Dev",
        }
    }

    /// The persisted update channel setting.
    #[must_use]
    pub fn setting(self) -> Option<UpdateChannel> {
        match self {
            Self::Stable => Some(UpdateChannel::Stable),
            Self::Weekly => Some(UpdateChannel::Weekly),
            Self::Nightly => Some(UpdateChannel::Nightly),
            Self::Dev => Some(UpdateChannel::Dev),
        }
    }
}

/// Where the updater stands.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum UpdateState {
    #[default]
    Unknown,
    Checking,
    UpToDate,
    Available {
        version: String,
    },
    Downloading {
        fraction: f32,
    },
    ReadyToInstall {
        version: String,
    },
    Failed {
        reason: String,
    },
}

/// What the updater card shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UpdateStatusSnapshot {
    pub channel: ReleaseChannel,
    pub state: UpdateState,
}

/// Build and machine facts for the diagnostics card. The host fills it in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuildDiagnosticsSnapshot {
    pub version: String,
    pub commit: String,
    pub build_date: String,
    pub target: String,
    pub cpu_name: String,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    /// How the scheduler hints are applied, in words.
    pub qos: String,
    pub is_portable: bool,
    pub is_autostart_registered: bool,
    pub data_dir: String,
}

/// The local door (`fs-door` / `fs-mcp`) as it runs now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorStatusSnapshot {
    pub is_door_running: bool,
    pub is_mcp_running: bool,
    pub clients: u32,
}

/// A hotkey the shell can rebind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotkeySlot {
    Transcribe,
    Cancel,
    PostProcess,
    MultiStt,
    LiveMode,
    FixLastTake,
}

impl HotkeySlot {
    pub const ALL: [Self; 6] = [
        Self::Transcribe,
        Self::Cancel,
        Self::PostProcess,
        Self::MultiStt,
        Self::LiveMode,
        Self::FixLastTake,
    ];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Transcribe => "Dictate",
            Self::Cancel => "Cancel",
            Self::PostProcess => "Dictate + post-process",
            Self::MultiStt => "Multi-STT",
            Self::LiveMode => "Live Mode",
            Self::FixLastTake => "Fix last take",
        }
    }

    #[must_use]
    pub fn selector_slug(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Cancel => "cancel",
            Self::PostProcess => "post-process",
            Self::MultiStt => "multi-stt",
            Self::LiveMode => "live-mode",
            Self::FixLastTake => "fix-last-take",
        }
    }
}

/// Live state while the platform hotkey listener is capturing a new chord.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyRecordingState {
    pub slot: HotkeySlot,
    /// Keys currently held (e.g. `"ctrl+shift"`).
    pub live_keys: String,
    /// Inline conflict or validation error (e.g. `HotkeyError::InUse`).
    pub error: Option<String>,
}

/// Playback state for the single active History audio player.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioPlaybackState {
    pub entry_id: Option<i32>,
    pub is_playing: bool,
    pub is_paused: bool,
    pub position_ms: u64,
    pub duration_ms: u64,
}

/// Detailed progress of one active model download.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DownloadProgress {
    pub fraction: f32,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
}

/// One quantization option displayed inside a model card's quant picker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelQuantOption {
    pub model_id: String,
    pub quant: String,
    pub size_mb: u32,
    pub is_downloaded: bool,
    pub is_downloading: bool,
}

/// Curated Gemma 4 `.litertlm` preset displayed by the LiteRT-LM card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmaPresetInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub repo: &'static str,
    pub filename: &'static str,
    pub approx_gb: &'static str,
    pub recommended: bool,
}

/// Curated Gemma 4 presets matching `fs-app::llm::litert::GEMMA4_PRESETS`.
pub const GEMMA4_PRESETS: &[GemmaPresetInfo] = &[
    GemmaPresetInfo {
        id: "gemma-4-E2B-it",
        label: "Gemma 4 E2B",
        repo: "litert-community/gemma-4-E2B-it-litert-lm",
        filename: "gemma-4-E2B-it.litertlm",
        approx_gb: "~2.3 GB",
        recommended: false,
    },
    GemmaPresetInfo {
        id: "gemma-4-E4B-it",
        label: "Gemma 4 E4B",
        repo: "litert-community/gemma-4-E4B-it-litert-lm",
        filename: "gemma-4-E4B-it.litertlm",
        approx_gb: "~3.5 GB",
        recommended: true,
    },
    GemmaPresetInfo {
        id: "gemma-4-12B-it",
        label: "Gemma 4 12B",
        repo: "litert-community/gemma-4-12B-it-litert-lm",
        filename: "gemma-4-12B-it.litertlm",
        approx_gb: "~7.5 GB",
        recommended: false,
    },
    GemmaPresetInfo {
        id: "gemma-4-26B-A4B-it",
        label: "Gemma 4 26B A4B",
        repo: "litert-community/gemma-4-26B-A4B-it-litert-lm",
        filename: "gemma-4-26B-A4B-it.litertlm",
        approx_gb: "~16.9 GB",
        recommended: false,
    },
];

/// Status snapshot for a supervised local inference server (`litert-lm` / `llama-server`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LocalServerViewState {
    pub state: LlamaRunState,
    pub port: u16,
    pub binary_found: bool,
    pub active_model: Option<String>,
    pub log_tail: Vec<String>,
}

/// One model option returned by `agy models` or configured for `claude`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliModelOption {
    pub id: String,
    pub label: String,
    pub family: Option<String>,
}

/// One voice option exposed by the `audiocpp` TTS runtime.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VoiceOption {
    pub id: String,
    pub label: String,
    pub language: Option<String>,
}

/// One correction the user made with Fix-Last-Take.
#[derive(Clone, Debug, PartialEq)]
pub struct FixRecord {
    pub before: String,
    pub after: String,
    /// Words added to the custom vocabulary from this correction.
    pub learned: Vec<String>,
}

/// Where one queued audio file stands.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum FileJobStatus {
    #[default]
    Queued,
    Running,
    Done,
    Cancelled,
    Failed(String),
}

/// One file of the transcription queue.
#[derive(Clone, Debug, PartialEq)]
pub struct FileJob {
    pub path: PathBuf,
    pub status: FileJobStatus,
    /// `0.0..=1.0`.
    pub progress: f32,
}

impl FileJob {
    #[must_use]
    pub fn queued(path: PathBuf) -> Self {
        Self {
            path,
            status: FileJobStatus::Queued,
            progress: 0.0,
        }
    }
}

/// The continuous session of Live Mode.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveSessionSnapshot {
    pub is_active: bool,
    pub elapsed_ms: u64,
    pub chunk_index: u32,
    pub segments: Vec<String>,
    pub tentative: String,
    pub folder: String,
}

/// A note opened in the Recall editor.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenNote {
    pub id: String,
    pub body: String,
}

/// The Recall vault as the host reports it.
#[derive(Clone, Debug, PartialEq)]
pub struct RecallSnapshot {
    pub encryption: RecallEncryptionStatus,
    pub notes: Vec<RecallNoteMeta>,
    pub open: Option<OpenNote>,
    pub unlock_error: Option<String>,
}

impl Default for RecallSnapshot {
    fn default() -> Self {
        Self {
            encryption: RecallEncryptionStatus {
                enabled: false,
                unlocked: false,
            },
            notes: Vec::new(),
            open: None,
            unlock_error: None,
        }
    }
}

impl RecallSnapshot {
    /// Whether the vault is encrypted and no key is held.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.encryption.enabled && !self.encryption.unlocked
    }
}

/// The supervised local llama-server or LiteRT-LM server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LlamaRunState {
    #[default]
    Stopped,
    Starting,
    Ready,
    Failed(String),
}

/// What the Post-Process tab shows about the local llama-server.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LlamaStatusSnapshot {
    pub state: LlamaRunState,
    pub log_tail: Vec<String>,
    /// Replies the anti-hallucination validator refused this session.
    pub validator_rejections: u32,
}

/// Whether the text-to-speech runtime can be used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TtsReadiness {
    #[default]
    NotInstalled,
    Loading,
    Ready,
    Failed,
}

/// The audiocpp seam.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TtsSnapshot {
    pub readiness: TtsReadiness,
    pub detail: String,
    pub voices: Vec<String>,
    pub selected_voice: Option<String>,
}

/// One day of the statistics charts.
#[derive(Clone, Debug, PartialEq)]
pub struct DayBucket {
    pub label: String,
    pub dictations: u32,
    pub words: u64,
    pub wpm: f32,
}

/// Everything the shell shows. The host replaces it, whole or field by field.
#[derive(Clone, Debug)]
pub struct ShellSnapshot {
    pub settings: Settings,
    pub system_is_dark: bool,

    /* Engine and audio. */
    pub backend: Accelerator,
    pub is_model_loaded: bool,
    pub vram_used_mb: Option<u32>,
    pub vram_total_mb: Option<u32>,
    pub microphones: Vec<String>,
    pub input_level: f32,
    pub peak_level: f32,
    pub is_speaking: bool,
    pub mic_test_active: bool,
    pub phase: DictationPhase,
    pub vad_prefill_ms: u32,
    pub vad_hang_ms: u32,

    /* The last take. */
    pub last_receipt: Option<LatencyReceipt>,
    pub last_llm_ms: Option<u64>,
    pub last_take_text: String,
    pub fix_history: Vec<FixRecord>,
    pub live_mode_hotkey: String,
    pub fix_last_take_hotkey: String,
    pub hotkey_recording: Option<HotkeyRecordingState>,
    pub hotkey_errors: BTreeMap<HotkeySlot, String>,

    /* Health. */
    pub notices: Vec<Notice>,
    pub failures: Vec<FailureRecord>,
    pub door: DoorStatusSnapshot,
    /// The flight recorder's text, one line per record.
    pub flight_log: String,

    /* History, files, live mode, notes. */
    pub history: Vec<HistoryEntry>,
    /// Token confidences by history id, for Visible Doubt.
    pub history_tokens: BTreeMap<i32, Vec<TranscriptToken>>,
    /// The store's answer to a search: the query and the matching ids in rank order.
    pub history_results: Option<(String, Vec<i32>)>,
    pub playback: AudioPlaybackState,
    pub file_queue: Vec<FileJob>,
    pub is_file_job_running: bool,
    pub live: LiveSessionSnapshot,
    pub recall: RecallSnapshot,

    /* Models & AI. */
    pub models: Vec<ModelInfo>,
    /// Available quantizations per model id. When absent, the single `ModelInfo` is shown.
    pub model_quants: BTreeMap<String, Vec<ModelQuantOption>>,
    /// Download progress by model id, `0.0..=1.0`.
    pub downloads: BTreeMap<String, f32>,
    /// Detailed download byte progress by model id.
    pub download_details: BTreeMap<String, DownloadProgress>,
    /// Models whose SHA-256 was checked and matched.
    pub verified_models: BTreeSet<String>,
    pub llama: LlamaStatusSnapshot,
    pub litert: LocalServerViewState,
    pub agy_available: bool,
    pub claude_available: bool,
    pub agy_models: Vec<CliModelOption>,
    pub claude_models: Vec<CliModelOption>,
    pub provider_test_status: Option<(String, bool, String)>,

    /* Voice / TTS. */
    pub tts: TtsSnapshot,
    pub tts_runtime_available: bool,
    pub tts_speaking: bool,
    pub tts_voices: Vec<VoiceOption>,

    /* Statistics. */
    pub statistics: Option<StatisticsSummary>,
    pub daily: Vec<DayBucket>,
    pub latency_p99_ms: Option<f64>,

    /* System. */
    pub diagnostics: BuildDiagnosticsSnapshot,
    pub update: UpdateStatusSnapshot,
}

impl Default for ShellSnapshot {
    fn default() -> Self {
        Self {
            settings: Settings::default(),
            system_is_dark: true,
            backend: Accelerator::Auto,
            is_model_loaded: false,
            vram_used_mb: None,
            vram_total_mb: None,
            microphones: Vec::new(),
            input_level: 0.0,
            peak_level: 0.0,
            is_speaking: false,
            mic_test_active: false,
            phase: DictationPhase::Idle,
            vad_prefill_ms: 450,
            vad_hang_ms: 1650,
            last_receipt: None,
            last_llm_ms: None,
            last_take_text: String::new(),
            fix_history: Vec::new(),
            live_mode_hotkey: String::new(),
            fix_last_take_hotkey: String::new(),
            hotkey_recording: None,
            hotkey_errors: BTreeMap::new(),
            notices: Vec::new(),
            failures: Vec::new(),
            door: DoorStatusSnapshot::default(),
            flight_log: String::new(),
            history: Vec::new(),
            history_tokens: BTreeMap::new(),
            history_results: None,
            playback: AudioPlaybackState::default(),
            file_queue: Vec::new(),
            is_file_job_running: false,
            live: LiveSessionSnapshot::default(),
            recall: RecallSnapshot::default(),
            models: Vec::new(),
            model_quants: BTreeMap::new(),
            downloads: BTreeMap::new(),
            download_details: BTreeMap::new(),
            verified_models: BTreeSet::new(),
            llama: LlamaStatusSnapshot::default(),
            litert: LocalServerViewState::default(),
            agy_available: false,
            claude_available: false,
            agy_models: Vec::new(),
            claude_models: Vec::new(),
            provider_test_status: None,
            tts: TtsSnapshot::default(),
            tts_runtime_available: false,
            tts_speaking: false,
            tts_voices: Vec::new(),
            statistics: None,
            daily: Vec::new(),
            latency_p99_ms: None,
            diagnostics: BuildDiagnosticsSnapshot::default(),
            update: UpdateStatusSnapshot::default(),
        }
    }
}

impl ShellSnapshot {
    /// The display name of the selected model, or its id when the catalog does not know it.
    #[must_use]
    pub fn active_model_name(&self) -> String {
        let id = self.settings.recognition.model.as_str();
        if id.is_empty() {
            return "No model".to_owned();
        }
        self.models
            .iter()
            .find(|model| model.id == id)
            .map_or_else(|| id.to_owned(), |model| model.name.clone())
    }

    /// The microphone in use, as a label.
    #[must_use]
    pub fn microphone_name(&self) -> String {
        self.settings
            .input
            .microphone
            .clone()
            .unwrap_or_else(|| "System default".to_owned())
    }

    /// Models that run beside the primary one when Multi-STT is on.
    #[must_use]
    pub fn multi_stt_active_count(&self) -> usize {
        if !self.settings.multi_stt.enabled {
            return 0;
        }
        self.settings
            .multi_stt
            .extra_model_ids()
            .iter()
            .flatten()
            .count()
    }

    /// History entries for `query`, newest first, or the store's rank order when it answered.
    #[must_use]
    pub fn history_matching(&self, query: &str) -> Vec<&HistoryEntry> {
        let query = query.trim();
        if query.is_empty() {
            return self.history.iter().collect();
        }
        if let Some((answered, ids)) = &self.history_results
            && answered == query
        {
            return ids
                .iter()
                .filter_map(|id| self.history.iter().find(|entry| entry.id == *id))
                .collect();
        }
        // Until the store answers, narrow what is already loaded.
        let needle = query.to_lowercase();
        self.history
            .iter()
            .filter(|entry| {
                entry.title.to_lowercase().contains(&needle)
                    || entry.transcription_text.to_lowercase().contains(&needle)
                    || entry
                        .post_processed_text
                        .as_deref()
                        .is_some_and(|text| text.to_lowercase().contains(&needle))
            })
            .collect()
    }
}

/* ───────────────────────── Commands ───────────────────────── */

/// One setting the user changed.
#[derive(Clone, Debug, PartialEq)]
pub enum SettingChange {
    Hotkey(HotkeySlot, String),
    Activation(ActivationMode),
    InsertMethod(InsertMethod),
    AfterInsert(AfterInsert),
    PreRoll(bool),
    RemoveFillers(bool),
    CustomWords(Vec<String>),
    /// `None` removes the application's rule.
    AppRule {
        app: String,
        rule: Option<AppOverride>,
    },
    Microphone(Option<String>),
    VadEnabled(bool),
    VadThreshold(f32),
    VadPrefillMs(u32),
    VadHangMs(u32),
    Denoise(DenoiseMode),
    DenoiseStrength(f32),
    AudioFeedback(bool),
    SoundTheme(SoundTheme),
    AudioFeedbackVolume(f32),
    MuteWhileRecording(bool),
    SelectedLanguage(String),
    TranslateToEnglish(bool),
    SpokenLanguages(Vec<String>),
    Model(String),
    Accelerator(Accelerator),
    ModelBackend {
        model_id: String,
        backend: Option<Accelerator>,
    },
    UnloadTimeout(Option<u32>),
    MultiStt(MultiSttSettings),
    Llama(LlamaSettings),
    LiteRt(LiteRtSettings),
    LiteRtBackend(LiteRtBackend),
    LiteRtSpeculative(bool),
    CliAgent(CliAgentSettings),
    Tts(TtsSettings),
    PostProcessProvider(String),
    PostProcessProviderUrl {
        provider_id: String,
        base_url: String,
    },
    PostProcessApiKey {
        provider_id: String,
        key: SecretText,
    },
    PostProcessModel {
        provider_id: String,
        model: String,
    },
    SelectedPrompt(Option<String>),
    Prompts(Vec<LlmPrompt>),
    OverlayMode(OverlayMode),
    OverlayAnchor(OverlayAnchor),
    ClickThrough(bool),
    OverlayScope(OverlayScopeSettings),
    LiveFft(Box<LiveFftSettings>),
    Theme(Theme),
    Accent(String),
    UiScale(f32),
    Typography(TypographySettings),
    HistoryRetention {
        retention: HistoryRetention,
        days: u32,
    },
    FileTranscription(FileTranscriptionSettings),
    LiveMode(LiveModeSettings),
    UpdateChannel(UpdateChannel),
    McpEnabled(bool),
    McpGrant(McpVerb, bool),
    Autostart(bool),
    StartHidden(bool),
    UpdateChecks(bool),
}

/// A verb the local MCP server may be allowed to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpVerb {
    StartRecording,
    StopRecording,
    GetStatus,
    ReadHistory,
    TranscribeFile,
}

impl McpVerb {
    pub const ALL: [Self; 5] = [
        Self::StartRecording,
        Self::StopRecording,
        Self::GetStatus,
        Self::ReadHistory,
        Self::TranscribeFile,
    ];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::StartRecording => "start_recording",
            Self::StopRecording => "stop_recording",
            Self::GetStatus => "get_status",
            Self::ReadHistory => "read_history",
            Self::TranscribeFile => "transcribe_file",
        }
    }

    /// What allowing the verb lets a local client do.
    #[must_use]
    pub fn consent_text(self) -> &'static str {
        match self {
            Self::StartRecording => "Lets a local client open the microphone",
            Self::StopRecording => "Lets a local client end a recording",
            Self::GetStatus => "Lets a local client read the app's state",
            Self::ReadHistory => "Lets a local client read your transcripts",
            Self::TranscribeFile => "Lets a local client transcribe files it names",
        }
    }

    #[must_use]
    pub fn selector(self) -> &'static str {
        match self {
            Self::StartRecording => "grant-start-recording",
            Self::StopRecording => "grant-stop-recording",
            Self::GetStatus => "grant-get-status",
            Self::ReadHistory => "grant-read-history",
            Self::TranscribeFile => "grant-transcribe-file",
        }
    }

    #[must_use]
    pub fn is_granted(self, settings: &Settings) -> bool {
        let grants = &settings.app.mcp_grants;
        match self {
            Self::StartRecording => grants.start_recording,
            Self::StopRecording => grants.stop_recording,
            Self::GetStatus => grants.get_status,
            Self::ReadHistory => grants.read_history,
            Self::TranscribeFile => grants.transcribe_file,
        }
    }
}

impl SettingChange {
    /// Writes the change into `settings`, clamped to the ranges the schema allows.
    pub fn apply(&self, settings: &mut Settings) {
        match self {
            Self::Hotkey(slot, binding) => match slot {
                HotkeySlot::Transcribe => settings.input.hotkey.clone_from(binding),
                HotkeySlot::Cancel => settings.input.cancel_hotkey.clone_from(binding),
                HotkeySlot::PostProcess => {
                    settings.input.post_process_hotkey = non_empty(binding);
                }
                HotkeySlot::MultiStt => settings.input.multi_stt_hotkey = non_empty(binding),
                HotkeySlot::LiveMode => settings.input.live_mode_hotkey = non_empty(binding),
                HotkeySlot::FixLastTake => settings.input.fix_last_take_hotkey = non_empty(binding),
            },
            Self::Activation(mode) => settings.input.activation = *mode,
            Self::InsertMethod(method) => settings.text.insert_method = *method,
            Self::AfterInsert(after) => settings.text.after_insert = *after,
            Self::PreRoll(on) => settings.input.pre_roll_enabled = *on,
            Self::RemoveFillers(on) => settings.text.remove_fillers = *on,
            Self::CustomWords(words) => settings.recognition.custom_words.clone_from(words),
            Self::AppRule { app, rule } => match rule {
                Some(rule) => {
                    settings.apps.insert(app.clone(), *rule);
                }
                None => {
                    settings.apps.remove(app);
                }
            },
            Self::Microphone(name) => settings.input.microphone.clone_from(name),
            Self::VadEnabled(on) => settings.input.vad_enabled = *on,
            Self::VadThreshold(value) => {
                settings.input.vad_threshold = value.clamp(MIN_VAD_THRESHOLD, MAX_VAD_THRESHOLD);
            }
            Self::VadPrefillMs(ms) => {
                settings.input.vad_prefill_ms = (*ms).min(MAX_VAD_PREFILL_MS);
            }
            Self::VadHangMs(ms) => {
                settings.input.vad_hang_ms = (*ms).min(MAX_VAD_HANG_MS);
            }
            Self::Denoise(mode) => settings.input.denoise = *mode,
            Self::DenoiseStrength(value) => {
                settings.input.denoise_strength = value.clamp(0.0, 1.0);
            }
            Self::AudioFeedback(on) => settings.app.audio_feedback = *on,
            Self::SoundTheme(theme) => settings.app.sound_theme = *theme,
            Self::AudioFeedbackVolume(volume) => {
                settings.app.audio_feedback_volume = if volume.is_finite() {
                    volume.clamp(0.0, 1.0)
                } else {
                    0.6
                };
            }
            Self::MuteWhileRecording(on) => settings.app.mute_while_recording = *on,
            Self::SelectedLanguage(code) => {
                let code = code.trim();
                settings.recognition.selected_language = if code.is_empty() {
                    "auto".to_owned()
                } else {
                    code.to_lowercase()
                };
            }
            Self::TranslateToEnglish(on) => settings.recognition.translate_to_english = *on,
            Self::SpokenLanguages(codes) => {
                settings.recognition.spoken_languages.clone_from(codes);
            }
            Self::Model(id) => settings.recognition.model.clone_from(id),
            Self::Accelerator(accelerator) => settings.recognition.accelerator = *accelerator,
            Self::ModelBackend { model_id, backend } => match backend {
                Some(accel) => {
                    settings
                        .recognition
                        .per_model_backends
                        .insert(model_id.clone(), *accel);
                }
                None => {
                    settings.recognition.per_model_backends.remove(model_id);
                }
            },
            Self::UnloadTimeout(secs) => settings.recognition.unload_timeout_secs = *secs,
            Self::MultiStt(multi) => settings.multi_stt = multi.clone(),
            Self::Llama(llama) => settings.llama = llama.clone(),
            Self::LiteRt(litert) => settings.litert = litert.clone().normalized(),
            Self::LiteRtBackend(backend) => settings.litert.backend = *backend,
            Self::LiteRtSpeculative(on) => settings.litert.speculative_decoding = *on,
            Self::CliAgent(agent) => settings.cli_agent = agent.clone().normalized(),
            Self::Tts(tts) => settings.tts = tts.clone().normalized(),
            Self::PostProcessProvider(id) => {
                settings.text.post_process_provider_id = Some(id.clone());
            }
            Self::PostProcessProviderUrl {
                provider_id,
                base_url,
            } => {
                if let Some(provider) = settings
                    .text
                    .post_process_providers
                    .iter_mut()
                    .find(|p| p.id == *provider_id)
                {
                    provider.base_url = base_url.trim().to_owned();
                }
            }
            Self::PostProcessApiKey { provider_id, key } => {
                let value = key.expose().trim();
                if value.is_empty() {
                    settings.text.post_process_api_keys.remove(provider_id);
                } else {
                    settings
                        .text
                        .post_process_api_keys
                        .insert(provider_id.clone(), value.to_owned());
                }
            }
            Self::PostProcessModel { provider_id, model } => {
                let value = model.trim();
                if value.is_empty() {
                    settings.text.post_process_models.remove(provider_id);
                } else {
                    settings
                        .text
                        .post_process_models
                        .insert(provider_id.clone(), value.to_owned());
                }
            }
            Self::SelectedPrompt(id) => {
                settings.text.post_process_selected_prompt_id.clone_from(id);
            }
            Self::Prompts(prompts) => settings.text.post_process_prompts.clone_from(prompts),
            Self::OverlayMode(mode) => settings.app.overlay_mode = *mode,
            Self::OverlayAnchor(anchor) => settings.app.overlay_anchor = *anchor,
            Self::ClickThrough(on) => settings.app.overlay_click_through = *on,
            Self::OverlayScope(scope) => settings.overlay_scope = scope.clone(),
            Self::LiveFft(fft) => settings.live_fft = (**fft).clone(),
            Self::Theme(theme) => settings.interface.theme = *theme,
            Self::Accent(hex) => {
                if is_hex_color(hex) {
                    settings
                        .interface
                        .colors
                        .insert("accent".to_owned(), hex.clone());
                }
            }
            Self::UiScale(scale) => {
                settings.interface.scale = scale.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
            }
            Self::Typography(typography) => settings.typography = typography.clone(),
            Self::HistoryRetention { retention, days } => {
                settings.app.history_retention = *retention;
                settings.app.history_retention_days = *days;
            }
            Self::FileTranscription(files) => settings.file_transcription = files.clone(),
            Self::LiveMode(live) => settings.live_mode = live.clone(),
            Self::UpdateChannel(channel) => settings.app.update_channel = *channel,
            Self::McpEnabled(on) => settings.app.mcp_enabled = *on,
            Self::McpGrant(verb, on) => {
                let grants = &mut settings.app.mcp_grants;
                match verb {
                    McpVerb::StartRecording => grants.start_recording = *on,
                    McpVerb::StopRecording => grants.stop_recording = *on,
                    McpVerb::GetStatus => grants.get_status = *on,
                    McpVerb::ReadHistory => grants.read_history = *on,
                    McpVerb::TranscribeFile => grants.transcribe_file = *on,
                }
            }
            Self::Autostart(on) => settings.app.start_at_login = *on,
            Self::StartHidden(on) => settings.app.start_hidden = *on,
            Self::UpdateChecks(on) => settings.app.update_checks = *on,
        }
    }
}

fn non_empty(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// Everything the shell asks of the host.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ShellCommand {
    Setting(SettingChange),
    /// Voice-detector timing mirrored for hosts that listen to the dedicated command.
    SetVadTiming {
        prefill_ms: u32,
        hang_ms: u32,
    },

    /* Dictation & hotkeys. */
    ToggleDictation,
    CancelDictation,
    StartHotkeyRecord(HotkeySlot),
    CancelHotkeyRecord,
    /// The user asked to correct the last take; the shell has opened its own field for it.
    RequestFixLastTake,
    /// The last take should have read `replacement`.
    FixLastTake {
        replacement: String,
    },

    /* Audio & chimes. */
    PreviewChime(SoundTheme),
    ToggleMicTest,

    /* History. */
    SearchHistory(String),
    CopyHistory(i32),
    RepasteHistory(i32),
    SaveHistoryToRecall(i32),
    DeleteHistory(i32),
    UndoDeleteHistory(i32),
    RetryHistory(i32),
    ToggleHistorySaved(i32),
    PlayHistoryAudio(i32),
    PauseHistoryAudio,
    ResumeHistoryAudio,
    SeekHistoryAudio {
        id: i32,
        position_ms: u64,
    },
    StopHistoryAudio,

    /* Files. */
    PickFiles,
    QueueFiles(Vec<PathBuf>),
    RemoveQueuedFile(PathBuf),
    ClearFileQueue,
    StartFileQueue,
    CancelFileQueue,
    ExportTranscripts,

    /* Live Mode. */
    StartLiveMode,
    StopLiveMode,
    ExportLiveSession,

    /* Recall. */
    UnlockRecall(SecretText),
    LockRecall,
    EncryptRecall(SecretText),
    DecryptRecall(SecretText),
    OpenNote(String),
    NewNote,
    SaveNote {
        id: String,
        body: String,
    },
    UpdateNoteMeta {
        id: String,
        title: String,
        tags: Vec<String>,
    },
    DeleteNote(String),
    ExportRecall,

    /* Models. */
    DownloadModel(String),
    CancelDownload(String),
    DeleteModel(String),
    UnloadModel,
    InstallCudaAddon,
    StartLlama,
    StopLlama,

    /* LiteRT-LM (Gemma 4). */
    StartLiteRt,
    StopLiteRt,
    SelectLiteRtPreset(String),
    /// Fetches a curated preset (by id) from its repository.
    DownloadLiteRtPreset(String),
    ImportLiteRtModel,
    SetLiteRtBackend(LiteRtBackend),
    SetLiteRtSpeculative(bool),

    /* Monthly-sub CLI agents. */
    RefreshCliModels,
    TestCliAgent(String),

    /* Voice / TTS (audiocpp). */
    SelectVoice(String),
    SpeakText(String),
    StopSpeaking,
    TestVoice,

    /* Visuals. */
    StartOverlayPreview,
    StopOverlayPreview,
    StartLiveFft,
    StopLiveFft,

    /* System. */
    SetReleaseChannel(ReleaseChannel),
    CheckForUpdates,
    InstallUpdate,
    CopyDiagnostics,
    DismissNotice {
        source: NoticeSource,
        code: String,
    },
    OpenLink(String),
}

/* ───────────────────────── Small rules ───────────────────────── */

/// Characters typed into a list field, split on commas and newlines, without blanks or repeats.
#[must_use]
pub fn parse_list(text: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    text.split([',', '\n'])
        .map(str::trim)
        .filter(|item| !item.is_empty() && seen.insert(item.to_lowercase()))
        .map(str::to_owned)
        .collect()
}

/// The words of `after` that `before` does not have, which Fix-Last-Take can learn.
#[must_use]
pub fn learned_words(before: &str, after: &str) -> Vec<String> {
    fn words(text: &str) -> impl Iterator<Item = &str> {
        text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-'))
            .filter(|word| !word.is_empty())
    }
    let known: BTreeSet<String> = words(before).map(str::to_lowercase).collect();
    let mut seen = BTreeSet::new();
    words(after)
        .filter(|word| {
            let lower = word.to_lowercase();
            !known.contains(&lower) && seen.insert(lower)
        })
        .map(str::to_owned)
        .collect()
}

/// A duration as `m:ss`, or `h:mm:ss` from one hour.
#[must_use]
pub fn format_duration(ms: u64) -> String {
    let secs = ms / 1000;
    let (hours, minutes, seconds) = (secs / 3600, (secs / 60) % 60, secs % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

/// Human-readable size from megabytes.
#[must_use]
pub fn format_mb(mb: u32) -> String {
    if mb >= 1024 {
        format!("{:.1} GB", f64::from(mb) / 1024.0)
    } else {
        format!("{mb} MB")
    }
}

/// Human-readable byte count.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.0} MB", b / MB)
    } else if bytes >= 1024 {
        format!("{:.0} KB", b / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Splits a hotkey chord string (e.g. `"ctrl+shift+space"`) into display keycaps.
#[must_use]
pub fn parse_hotkey_caps(binding: &str) -> Vec<String> {
    binding
        .split('+')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => "Ctrl".to_owned(),
            "shift" => "Shift".to_owned(),
            "alt" | "option" => "Alt".to_owned(),
            "super" | "win" | "meta" | "cmd" => "Win".to_owned(),
            "esc" | "escape" => "Esc".to_owned(),
            "space" => "Space".to_owned(),
            "enter" | "return" => "Enter".to_owned(),
            "tab" => "Tab".to_owned(),
            "backspace" => "Backspace".to_owned(),
            "delete" | "del" => "Delete".to_owned(),
            other if other.len() == 1 => other.to_ascii_uppercase(),
            other if other.starts_with('f') && other[1..].bytes().all(|b| b.is_ascii_digit()) => {
                other.to_ascii_uppercase()
            }
            other => {
                let mut chars = other.chars();
                match chars.next() {
                    Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            }
        })
        .collect()
}

/// Human-readable name for a BCP-47 / ISO language code.
#[must_use]
pub fn language_name(code: &str) -> &'static str {
    match code.trim().to_ascii_lowercase().as_str() {
        "auto" => "Auto-detect",
        "en" => "English",
        "fr" => "French",
        "de" => "German",
        "es" => "Spanish",
        "it" => "Italian",
        "pt" => "Portuguese",
        "nl" => "Dutch",
        "pl" => "Polish",
        "ru" => "Russian",
        "uk" => "Ukrainian",
        "zh" => "Chinese",
        "zh-hans" => "Chinese (Simplified)",
        "zh-hant" => "Chinese (Traditional)",
        "ja" => "Japanese",
        "ko" => "Korean",
        "ar" => "Arabic",
        "hi" => "Hindi",
        "tr" => "Turkish",
        "sv" => "Swedish",
        "da" => "Danish",
        "no" | "nb" => "Norwegian",
        "fi" => "Finnish",
        "cs" => "Czech",
        "el" => "Greek",
        "he" => "Hebrew",
        "vi" => "Vietnamese",
        "th" => "Thai",
        "id" => "Indonesian",
        "ro" => "Romanian",
        "hu" => "Hungarian",
        _ => "Custom",
    }
}
