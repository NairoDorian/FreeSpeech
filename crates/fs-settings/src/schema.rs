//! Typed settings schema for `config.toml`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use toml::Table;

use crate::rich::{
    CliAgentSettings, FileTranscriptionSettings, LiteRtSettings, LiveFftSettings, LiveModeSettings,
    LlamaSettings, LlmPrompt, MultiSttSettings, OverlayScopeSettings, RecallSettings,
    StreamingLatencyPreset, TtsSettings, TypographySettings, default_post_process_prompts,
    default_post_process_providers,
};

pub const DEFAULT_HOTKEY: &str = "ctrl+space";
pub const DEFAULT_CANCEL_HOTKEY: &str = "escape";
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.35;
pub const DEFAULT_VAD_PREFILL_MS: u32 = 450;
pub const DEFAULT_VAD_HANG_MS: u32 = 1650;
pub const MAX_VAD_PREFILL_MS: u32 = 2000;
pub const MAX_VAD_HANG_MS: u32 = 5000;
pub const DEFAULT_AUDIO_FEEDBACK_VOLUME: f32 = 0.6;
pub const MIN_VAD_THRESHOLD: f32 = 0.05;
pub const MAX_VAD_THRESHOLD: f32 = 0.95;
pub const DEFAULT_UNLOAD_TIMEOUT_SECS: u32 = 300;
pub const DEFAULT_HISTORY_RETENTION_DAYS: u32 = 90;
pub const DEFAULT_HISTORY_LIMIT: u32 = 500;
pub const DEFAULT_MIC_IDLE_TIMEOUT_SECS: u32 = 30;
pub const DEFAULT_SELECTED_LANGUAGE: &str = "auto";
pub const DEFAULT_LANGUAGE_DETECTION_WINDOW_SECS: u32 = 5;
pub const DEFAULT_PASTE_DELAY_MS: u32 = 60;
pub const DEFAULT_INTERFACE_LANGUAGE: &str = "en";
pub const DEFAULT_UI_SCALE: f32 = 1.0;
pub const MIN_UI_SCALE: f32 = 0.7;
pub const MAX_UI_SCALE: f32 = 1.6;
pub const DEFAULT_HOLD_THRESHOLD_MS: u32 = 300;
pub const MIN_HOLD_THRESHOLD_MS: u32 = 50;
pub const MAX_HOLD_THRESHOLD_MS: u32 = 2000;
pub const MIN_STREAMING_CHUNK_MS: u32 = 80;
pub const MAX_STREAMING_CHUNK_MS: u32 = 2000;

/// Recognized color override keys under `[interface.colors]`.
pub const INTERFACE_COLOR_KEYS: &[&str] = &[
    "ground", "raised", "field", "line", "text", "text_dim", "accent", "notice", "danger",
];

/// Returns `true` if `value` is a `#rrggbb` ASCII hex color.
pub fn is_hex_color(value: &str) -> bool {
    value
        .strip_prefix('#')
        .is_some_and(|hex| hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Complete settings loaded from `config.toml`.
///
/// Equality compares only typed fields; preserved unknown TOML keys are stored internally
/// so round-tripping saves never drops unrecognized sections or future keys.
#[derive(Clone, Debug, Default)]
pub struct Settings {
    pub input: InputSettings,
    pub recognition: RecognitionSettings,
    pub text: TextSettings,
    pub app: AppSettings,
    pub interface: InterfaceSettings,
    pub apps: BTreeMap<String, AppOverride>,
    pub advanced: AdvancedSettings,
    pub overlay_scope: OverlayScopeSettings,
    pub live_fft: LiveFftSettings,
    pub multi_stt: MultiSttSettings,
    pub live_mode: LiveModeSettings,
    pub file_transcription: FileTranscriptionSettings,
    pub recall: RecallSettings,
    pub llama: LlamaSettings,
    pub typography: TypographySettings,
    pub litert: LiteRtSettings,
    pub cli_agent: CliAgentSettings,
    pub tts: TtsSettings,
    /// Raw TOML table preserving unknown sections and keys across save cycles.
    pub(crate) raw: Table,
}

impl PartialEq for Settings {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.recognition == other.recognition
            && self.text == other.text
            && self.app == other.app
            && self.interface == other.interface
            && self.apps == other.apps
            && self.advanced == other.advanced
            && self.overlay_scope == other.overlay_scope
            && self.live_fft == other.live_fft
            && self.multi_stt == other.multi_stt
            && self.live_mode == other.live_mode
            && self.file_transcription == other.file_transcription
            && self.recall == other.recall
            && self.llama == other.llama
            && self.typography == other.typography
            && self.litert == other.litert
            && self.cli_agent == other.cli_agent
            && self.tts == other.tts
    }
}

impl Settings {
    /// Resolves effective text rules for `app_name` (e.g. `"Code.exe"`), trying an exact
    /// match first and then an ASCII case-insensitive match.
    pub fn resolve_text_for_app(&self, app_name: Option<&str>) -> ResolvedTextSettings {
        let override_entry = app_name.and_then(|name| {
            self.apps.get(name).or_else(|| {
                self.apps
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(name))
                    .map(|(_, v)| v)
            })
        });
        let base = &self.text;
        match override_entry {
            Some(rule) => ResolvedTextSettings {
                remove_fillers: rule.remove_fillers.unwrap_or(base.remove_fillers),
                insert_method: rule.insert_method.unwrap_or(base.insert_method),
                after_insert: rule.after_insert.unwrap_or(base.after_insert),
                cleanup_enabled: rule.cleanup_enabled.unwrap_or(base.cleanup_enabled),
            },
            None => ResolvedTextSettings {
                remove_fillers: base.remove_fillers,
                insert_method: base.insert_method,
                after_insert: base.after_insert,
                cleanup_enabled: base.cleanup_enabled,
            },
        }
    }
}

/// Effective text-handling behavior after applying any matching `[apps."..."]` override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedTextSettings {
    pub remove_fillers: bool,
    pub insert_method: InsertMethod,
    pub after_insert: AfterInsert,
    pub cleanup_enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputSettings {
    pub hotkey: String,
    pub activation: ActivationMode,
    pub cancel_hotkey: String,
    pub post_process_hotkey: Option<String>,
    pub multi_stt_hotkey: Option<String>,
    pub live_mode_hotkey: Option<String>,
    pub fix_last_take_hotkey: Option<String>,
    pub microphone: Option<String>,
    pub vad_enabled: bool,
    pub denoise: DenoiseMode,
    pub denoise_strength: f32,
    pub denoise_vad_threshold: f32,
    pub denoise_vad_grace_ms: u32,
    pub vad_threshold: f32,
    /// Audio kept from before the detector first reports speech.
    pub vad_prefill_ms: u32,
    /// Audio kept after the detector stops reporting speech.
    pub vad_hang_ms: u32,
    pub mic_idle_timeout_secs: Option<u32>,
    pub pre_roll_enabled: bool,
}

impl Default for InputSettings {
    fn default() -> Self {
        Self {
            hotkey: DEFAULT_HOTKEY.to_owned(),
            activation: ActivationMode::Both,
            cancel_hotkey: DEFAULT_CANCEL_HOTKEY.to_owned(),
            post_process_hotkey: None,
            multi_stt_hotkey: None,
            live_mode_hotkey: None,
            fix_last_take_hotkey: None,
            microphone: None,
            vad_enabled: true,
            denoise: DenoiseMode::Off,
            denoise_strength: 1.0,
            denoise_vad_threshold: 0.0,
            denoise_vad_grace_ms: 200,
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            vad_prefill_ms: DEFAULT_VAD_PREFILL_MS,
            vad_hang_ms: DEFAULT_VAD_HANG_MS,
            mic_idle_timeout_secs: Some(DEFAULT_MIC_IDLE_TIMEOUT_SECS),
            pre_roll_enabled: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationMode {
    Hold,
    Toggle,
    #[default]
    Both,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoiseMode {
    #[default]
    Off,
    Standard,
    Aggressive,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageDetectionMode {
    #[default]
    WhenNeeded,
    Always,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecognitionSettings {
    pub model: String,
    pub verifier_model: Option<String>,
    pub latency_preset: LatencyPreset,
    pub accelerator: Accelerator,
    pub gpu_device: Option<String>,
    pub unload_timeout_secs: Option<u32>,
    pub selected_language: String,
    pub spoken_languages: Vec<String>,
    pub language_detection: LanguageDetectionMode,
    pub language_detection_window_secs: u32,
    pub translate_to_english: bool,
    pub chinese_script: ChineseScript,
    pub custom_words: Vec<String>,
    pub per_model_latency_presets: BTreeMap<String, StreamingLatencyPreset>,
    /// Backend override per model id; a model with no entry follows `accelerator`.
    pub per_model_backends: BTreeMap<String, Accelerator>,
}

impl Default for RecognitionSettings {
    fn default() -> Self {
        Self {
            model: String::new(),
            verifier_model: None,
            latency_preset: LatencyPreset::Balanced,
            accelerator: Accelerator::Auto,
            gpu_device: None,
            unload_timeout_secs: Some(DEFAULT_UNLOAD_TIMEOUT_SECS),
            selected_language: DEFAULT_SELECTED_LANGUAGE.to_owned(),
            spoken_languages: Vec::new(),
            language_detection: LanguageDetectionMode::WhenNeeded,
            language_detection_window_secs: DEFAULT_LANGUAGE_DETECTION_WINDOW_SECS,
            translate_to_english: false,
            chinese_script: ChineseScript::Off,
            custom_words: Vec::new(),
            per_model_latency_presets: BTreeMap::new(),
            per_model_backends: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatencyPreset {
    Fast,
    #[default]
    Balanced,
    Accurate,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accelerator {
    #[default]
    Auto,
    Cuda,
    Vulkan,
    Metal,
    Cpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChineseScript {
    #[default]
    Off,
    Simplified,
    #[serde(alias = "traditional")]
    TraditionalTw,
    TraditionalHk,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostProcessProviderConfig {
    pub id: String,
    pub label: String,
    pub base_url: String,
    pub allow_base_url_edit: bool,
    pub models_endpoint: Option<String>,
    pub supports_structured_output: bool,
    pub api_format: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextSettings {
    pub remove_fillers: bool,
    pub insert_method: InsertMethod,
    pub after_insert: AfterInsert,
    pub paste_delay_ms: u32,
    pub paste_delay_after_ms: u32,
    pub cleanup_enabled: bool,
    pub cleanup_endpoint: String,
    pub cleanup_model: String,
    pub cleanup_prompt: String,
    pub cleanup_local_gguf: Option<String>,
    pub append_markdown_path: Option<String>,
    pub post_process_provider_id: Option<String>,
    pub post_process_providers: Vec<PostProcessProviderConfig>,
    pub post_process_api_keys: BTreeMap<String, String>,
    pub post_process_models: BTreeMap<String, String>,
    pub post_process_prompts: Vec<LlmPrompt>,
    pub post_process_selected_prompt_id: Option<String>,
}

impl Default for TextSettings {
    fn default() -> Self {
        Self {
            remove_fillers: true,
            insert_method: InsertMethod::PasteRestore,
            after_insert: AfterInsert::Nothing,
            paste_delay_ms: DEFAULT_PASTE_DELAY_MS,
            paste_delay_after_ms: DEFAULT_PASTE_DELAY_MS,
            cleanup_enabled: false,
            cleanup_endpoint: String::new(),
            cleanup_model: String::new(),
            cleanup_prompt: String::new(),
            cleanup_local_gguf: None,
            append_markdown_path: None,
            post_process_provider_id: None,
            post_process_providers: default_post_process_providers(),
            post_process_api_keys: BTreeMap::new(),
            post_process_models: BTreeMap::new(),
            post_process_prompts: default_post_process_prompts(),
            post_process_selected_prompt_id: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsertMethod {
    #[default]
    PasteRestore,
    PasteKeep,
    Type,
    DirectStreaming,
    None,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfterInsert {
    #[default]
    Nothing,
    Space,
    Newline,
    Enter,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryRetention {
    Never,
    PreserveLimit,
    Days3,
    Weeks2,
    Months1,
    #[default]
    Months3,
    Days(u32),
}

/// Start / stop sound set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoundTheme {
    #[default]
    Marimba,
    Pop,
    Custom,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub overlay_mode: OverlayMode,
    pub overlay_anchor: OverlayAnchor,
    pub overlay_click_through: bool,
    pub audio_feedback: bool,
    pub sound_theme: SoundTheme,
    /// Feedback sound volume, `0.0..=1.0`.
    pub audio_feedback_volume: f32,
    pub mute_while_recording: bool,
    pub output_device: Option<String>,
    pub start_at_login: bool,
    pub start_hidden: bool,
    pub history_retention: HistoryRetention,
    pub history_retention_days: u32,
    pub history_limit: u32,
    pub update_channel: UpdateChannel,
    pub update_checks: bool,
    pub interface_language: String,
    pub mcp_enabled: bool,
    pub mcp_grants: McpGrants,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            overlay_mode: OverlayMode::Live,
            overlay_anchor: OverlayAnchor::Bottom,
            overlay_click_through: false,
            audio_feedback: false,
            sound_theme: SoundTheme::Marimba,
            audio_feedback_volume: DEFAULT_AUDIO_FEEDBACK_VOLUME,
            mute_while_recording: false,
            output_device: None,
            start_at_login: false,
            start_hidden: false,
            history_retention: HistoryRetention::Months3,
            history_retention_days: DEFAULT_HISTORY_RETENTION_DAYS,
            history_limit: DEFAULT_HISTORY_LIMIT,
            update_channel: UpdateChannel::Stable,
            update_checks: true,
            interface_language: DEFAULT_INTERFACE_LANGUAGE.to_owned(),
            mcp_enabled: false,
            mcp_grants: McpGrants::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayMode {
    Off,
    Pill,
    #[default]
    Live,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayAnchor {
    Top,
    #[default]
    Bottom,
    Custom {
        x: i32,
        y: i32,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateChannel {
    #[default]
    Stable,
    Weekly,
    Nightly,
    Dev,
}

/// Per-verb capability grants for the local MCP server. Every grant defaults to `false`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpGrants {
    pub start_recording: bool,
    pub stop_recording: bool,
    pub get_status: bool,
    pub read_history: bool,
    pub transcribe_file: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InterfaceSettings {
    pub theme: Theme,
    pub corner_style: CornerStyle,
    pub scale: f32,
    pub colors: BTreeMap<String, String>,
}

impl Default for InterfaceSettings {
    fn default() -> Self {
        Self {
            theme: Theme::Dark,
            corner_style: CornerStyle::Square,
            scale: DEFAULT_UI_SCALE,
            colors: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Theme {
    #[default]
    Dark,
    Light,
    System,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CornerStyle {
    #[default]
    Square,
    Sharp,
}

/// Per-application overrides stored under `[apps."Code.exe"]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppOverride {
    pub cleanup_enabled: Option<bool>,
    pub after_insert: Option<AfterInsert>,
    pub insert_method: Option<InsertMethod>,
    pub remove_fillers: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdvancedSettings {
    pub hold_threshold_ms: u32,
    pub streaming_chunk_ms: Option<u32>,
    pub save_raw_audio: bool,
}

impl Default for AdvancedSettings {
    fn default() -> Self {
        Self {
            hold_threshold_ms: DEFAULT_HOLD_THRESHOLD_MS,
            streaming_chunk_ms: None,
            save_raw_audio: false,
        }
    }
}
