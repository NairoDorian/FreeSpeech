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
    Accelerator, ActivationMode, AfterInsert, AppOverride, DenoiseMode, FileTranscriptionSettings,
    HistoryRetention, InsertMethod, LiveFftSettings, LiveModeSettings, LlamaSettings, LlmPrompt,
    MAX_UI_SCALE, MAX_VAD_THRESHOLD, MIN_UI_SCALE, MIN_VAD_THRESHOLD, MultiSttSettings,
    OverlayAnchor, OverlayMode, OverlayScopeSettings, Settings, Theme, TypographySettings,
    UpdateChannel, is_hex_color,
};
use fs_store::{
    HistoryEntry, ModelInfo, RecallEncryptionStatus, RecallNoteMeta, StatisticsSummary,
};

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
        PostProcess => ("Post-Process & Llama", "tab-post-process"),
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
            Self::Transcribe => "Transcribe",
            Self::Cancel => "Cancel",
            Self::PostProcess => "Transcribe + post-process",
            Self::MultiStt => "Multi-STT",
            Self::LiveMode => "Live Mode",
            Self::FixLastTake => "Fix last take",
        }
    }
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

/// The supervised local llama-server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LlamaRunState {
    #[default]
    Stopped,
    Starting,
    Ready,
    Failed(String),
}

/// What the Post-Process tab shows about the local server.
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
    pub is_speaking: bool,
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
    pub file_queue: Vec<FileJob>,
    pub is_file_job_running: bool,
    pub live: LiveSessionSnapshot,
    pub recall: RecallSnapshot,

    /* Models. */
    pub models: Vec<ModelInfo>,
    /// Download progress by model id, `0.0..=1.0`.
    pub downloads: BTreeMap<String, f32>,
    /// Models whose SHA-256 was checked and matched.
    pub verified_models: BTreeSet<String>,
    pub llama: LlamaStatusSnapshot,
    pub tts: TtsSnapshot,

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
            is_speaking: false,
            phase: DictationPhase::Idle,
            vad_prefill_ms: 450,
            vad_hang_ms: 1650,
            last_receipt: None,
            last_llm_ms: None,
            last_take_text: String::new(),
            fix_history: Vec::new(),
            live_mode_hotkey: String::new(),
            fix_last_take_hotkey: String::new(),
            notices: Vec::new(),
            failures: Vec::new(),
            door: DoorStatusSnapshot::default(),
            flight_log: String::new(),
            history: Vec::new(),
            history_tokens: BTreeMap::new(),
            history_results: None,
            file_queue: Vec::new(),
            is_file_job_running: false,
            live: LiveSessionSnapshot::default(),
            recall: RecallSnapshot::default(),
            models: Vec::new(),
            downloads: BTreeMap::new(),
            verified_models: BTreeSet::new(),
            llama: LlamaStatusSnapshot::default(),
            tts: TtsSnapshot::default(),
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
    Denoise(DenoiseMode),
    DenoiseStrength(f32),
    AudioFeedback(bool),
    MuteWhileRecording(bool),
    SpokenLanguages(Vec<String>),
    Model(String),
    Accelerator(Accelerator),
    UnloadTimeout(Option<u32>),
    MultiStt(MultiSttSettings),
    Llama(LlamaSettings),
    PostProcessProvider(String),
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
    ///
    /// The Live Mode and Fix-Last-Take hotkeys have no field in the settings schema, so those two
    /// leave `settings` as it is.
    pub fn apply(&self, settings: &mut Settings) {
        match self {
            Self::Hotkey(slot, binding) => match slot {
                HotkeySlot::Transcribe => settings.input.hotkey.clone_from(binding),
                HotkeySlot::Cancel => settings.input.cancel_hotkey.clone_from(binding),
                HotkeySlot::PostProcess => {
                    settings.input.post_process_hotkey = non_empty(binding);
                }
                HotkeySlot::MultiStt => settings.input.multi_stt_hotkey = non_empty(binding),
                HotkeySlot::LiveMode | HotkeySlot::FixLastTake => {}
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
            Self::Denoise(mode) => settings.input.denoise = *mode,
            Self::DenoiseStrength(value) => {
                settings.input.denoise_strength = value.clamp(0.0, 1.0);
            }
            Self::AudioFeedback(on) => settings.app.audio_feedback = *on,
            Self::MuteWhileRecording(on) => settings.app.mute_while_recording = *on,
            Self::SpokenLanguages(codes) => {
                settings.recognition.spoken_languages.clone_from(codes);
            }
            Self::Model(id) => settings.recognition.model.clone_from(id),
            Self::Accelerator(accelerator) => settings.recognition.accelerator = *accelerator,
            Self::UnloadTimeout(secs) => settings.recognition.unload_timeout_secs = *secs,
            Self::MultiStt(multi) => settings.multi_stt = multi.clone(),
            Self::Llama(llama) => settings.llama = llama.clone(),
            Self::PostProcessProvider(id) => {
                settings.text.post_process_provider_id = Some(id.clone());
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
    /// Voice-detector timing, which the settings schema does not hold.
    SetVadTiming {
        prefill_ms: u32,
        hang_ms: u32,
    },

    /* Dictation. */
    ToggleDictation,
    CancelDictation,
    /// The user asked to correct the last take; the shell has opened its own field for it.
    RequestFixLastTake,
    /// The last take should have read `replacement`.
    FixLastTake {
        replacement: String,
    },

    /* History. */
    SearchHistory(String),
    CopyHistory(i32),
    RepasteHistory(i32),
    SaveHistoryToRecall(i32),
    DeleteHistory(i32),
    ToggleHistorySaved(i32),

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
    OpenNote(String),
    NewNote,
    SaveNote {
        id: String,
        body: String,
    },
    DeleteNote(String),
    ExportRecall,

    /* Models. */
    DownloadModel(String),
    CancelDownload(String),
    DeleteModel(String),
    UnloadModel,
    StartLlama,
    StopLlama,
    SelectVoice(String),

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
