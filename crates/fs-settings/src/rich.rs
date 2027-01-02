//! Rich Ultimate Edition settings sections.
//!
//! Preserved verbatim from schema v11: [`OverlayScopeSettings`], [`LiveFftSettings`],
//! [`MultiSttSettings`], [`LiveModeSettings`], [`FileTranscriptionSettings`],
//! [`RecallSettings`], [`LlamaSettings`], and [`TypographySettings`].
//!
//! Added by the new edition: [`LiteRtSettings`], [`CliAgentSettings`], [`TtsSettings`],
//! and the built-in post-processing providers and prompts.

use serde::{Deserialize, Serialize};

use crate::schema::{Accelerator, PostProcessProviderConfig};

/* ───────────────────────── Shared types ───────────────────────── */

/// Text file format written by File Transcription and Live Mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptOutputFormat {
    #[default]
    Txt,
    Md,
}

impl TranscriptOutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Md => "md",
        }
    }
}

/// Reusable prompt template (e.g. Multi-STT merge prompt).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmPrompt {
    pub id: String,
    pub name: String,
    pub prompt: String,
}

/// Per-slot latency preset for native streaming models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingLatencyPreset {
    Fastest,
    Fast,
    Balanced,
    #[default]
    Accurate,
}

/* ───────────────────────── Multi-STT ───────────────────────── */

pub const MULTI_STT_MAX_EXTRA_MODELS: usize = 8;
pub const DEFAULT_MULTI_STT_EXTRA_MODELS: usize = 3;

/// One extra Multi-STT model slot (slot `n` corresponds to Model `n + 2` / `${output{n+2}}`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiSttExtraModel {
    pub model_id: Option<String>,
    pub language: Option<String>,
    pub translate: bool,
    pub latency_preset: Option<StreamingLatencyPreset>,
    pub chunk_ms: Option<u32>,
}

fn default_multi_stt_extra_models() -> Vec<MultiSttExtraModel> {
    vec![MultiSttExtraModel::default(); DEFAULT_MULTI_STT_EXTRA_MODELS]
}

fn default_true() -> bool {
    true
}

fn default_streaming_pause_ms() -> u32 {
    1000
}

fn default_streaming_context_chunks() -> u32 {
    1
}

/// Neutral default Multi-STT merge prompt with model-neutral slot labels.
///
/// Replaces the legacy prompt that hard-coded slot 1 as `"WORST SCORE, TRUST LAST"`
/// regardless of which model was loaded.
pub fn default_multi_stt_merge_prompt() -> LlmPrompt {
    LlmPrompt {
        id: "default_merge_and_clean".to_owned(),
        name: "Merge and Clean".to_owned(),
        prompt: concat!(
            "Role: You are a multi-source speech-to-text consensus and cleanup engine. ",
            "Compare the candidate transcripts below without assuming any fixed rank between models, ",
            "reconcile disagreements using grammar, context, and cross-model agreement, ",
            "resolve self-corrections to the speaker's final intended wording, ",
            "preserve the original spoken language(s), remove filler words, and apply natural punctuation.\n\n",
            "Output ONLY the final merged and cleaned transcript with no preamble or commentary.\n\n",
            "=== CANDIDATE TRANSCRIPTS ===\n",
            "Transcript 1 (Primary model):\n\"\"\"\n${output1}\n\"\"\"\n\n",
            "Transcript 2 (Model 2):\n\"\"\"\n${output2}\n\"\"\"\n\n",
            "Transcript 3 (Model 3):\n\"\"\"\n${output3}\n\"\"\"\n\n",
            "Transcript 4 (Model 4):\n\"\"\"\n${output4}\n\"\"\"\n\n",
            "Final cleaned transcript:\n",
        )
        .to_owned(),
    }
}

/// Multi-STT configuration (primary + up to 8 parallel extra models + optional streaming merge).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiSttSettings {
    pub enabled: bool,
    pub extra_models: Vec<MultiSttExtraModel>,
    pub keep_extra_models_loaded: bool,
    /// Explicit field-level default (`None`) so clearing the prompt in TOML stays cleared.
    /// Fresh installs (`MultiSttSettings::default()`) start with [`default_multi_stt_merge_prompt`].
    #[serde(default)]
    pub merge_prompt: Option<LlmPrompt>,
    pub streaming_first_enabled: bool,
    pub streaming_pause_ms: u32,
    pub streaming_context_chunks: u32,
    pub streaming_multi_enabled: bool,
    pub streaming_multi_debug_view: bool,
}

impl Default for MultiSttSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            extra_models: default_multi_stt_extra_models(),
            keep_extra_models_loaded: default_true(),
            merge_prompt: Some(default_multi_stt_merge_prompt()),
            streaming_first_enabled: false,
            streaming_pause_ms: default_streaming_pause_ms(),
            streaming_context_chunks: default_streaming_context_chunks(),
            streaming_multi_enabled: false,
            streaming_multi_debug_view: false,
        }
    }
}

impl MultiSttSettings {
    pub fn normalized(mut self) -> Self {
        self.extra_models.truncate(MULTI_STT_MAX_EXTRA_MODELS);
        for slot in &mut self.extra_models {
            slot.model_id = clean_opt_string(slot.model_id.take());
            slot.language = clean_opt_string(slot.language.take());
            if let Some(ms) = slot.chunk_ms {
                slot.chunk_ms = Some(ms.clamp(80, 2000));
            }
        }
        self.streaming_pause_ms = self.streaming_pause_ms.clamp(100, 10_000);
        self.streaming_context_chunks = self.streaming_context_chunks.min(10);
        self
    }

    pub fn extra_model_ids(&self) -> Vec<Option<String>> {
        self.extra_models
            .iter()
            .take(MULTI_STT_MAX_EXTRA_MODELS)
            .map(|slot| slot.model_id.clone().filter(|id| !id.trim().is_empty()))
            .collect()
    }
}

/* ───────────────────────── File Transcription ───────────────────────── */

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileTranscriptionMode {
    #[default]
    Simple,
    PostProcess,
    MultiStt,
    MultiSttPostProcess,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FileTranscriptionSettings {
    pub mode: FileTranscriptionMode,
    pub output_dir: Option<String>,
    pub output_format: TranscriptOutputFormat,
    pub overwrite_existing: bool,
    pub include_subfolders: bool,
    pub max_segment_minutes: u32,
    pub save_to_history: bool,
}

impl Default for FileTranscriptionSettings {
    fn default() -> Self {
        Self {
            mode: FileTranscriptionMode::Simple,
            output_dir: None,
            output_format: TranscriptOutputFormat::Txt,
            overwrite_existing: false,
            include_subfolders: true,
            max_segment_minutes: 10,
            save_to_history: false,
        }
    }
}

impl FileTranscriptionSettings {
    pub fn normalized(mut self) -> Self {
        self.max_segment_minutes = self.max_segment_minutes.clamp(1, 60);
        self.output_dir = clean_opt_string(self.output_dir);
        self
    }
}

/* ───────────────────────── Live Mode ───────────────────────── */

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveTranscriptGranularity {
    #[default]
    Character,
    Word,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveModeSettings {
    pub output_dir: Option<String>,
    pub chunk_minutes: u32,
    pub transcript_format: TranscriptOutputFormat,
    pub granularity: LiveTranscriptGranularity,
    pub save_audio: bool,
    pub prefer_silence_boundary: bool,
}

impl Default for LiveModeSettings {
    fn default() -> Self {
        Self {
            output_dir: None,
            chunk_minutes: 5,
            transcript_format: TranscriptOutputFormat::Txt,
            granularity: LiveTranscriptGranularity::Character,
            save_audio: true,
            prefer_silence_boundary: true,
        }
    }
}

impl LiveModeSettings {
    pub fn normalized(mut self) -> Self {
        self.chunk_minutes = self.chunk_minutes.clamp(1, 60);
        self.output_dir = clean_opt_string(self.output_dir);
        self
    }
}

/* ───────────────────────── Recall Vault ───────────────────────── */

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecallSettings {
    pub output_dir: Option<String>,
}

impl RecallSettings {
    pub fn normalized(mut self) -> Self {
        self.output_dir = clean_opt_string(self.output_dir);
        self
    }
}

/* ───────────────────────── Local llama-server ───────────────────────── */

pub const DEFAULT_LLAMA_PORT: u16 = 18080;

/// Returns `true` for versioned CUDA build labels like `"cuda-13.5"` or `"cuda-12.4"`.
pub fn is_cuda_build_label(backend: &str) -> bool {
    backend
        .strip_prefix("cuda-")
        .and_then(|v| v.split_once('.'))
        .is_some_and(|(maj, min)| {
            !maj.is_empty()
                && !min.is_empty()
                && maj.bytes().all(|b| b.is_ascii_digit())
                && min.bytes().all(|b| b.is_ascii_digit())
        })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaSettings {
    pub server_dir: Option<String>,
    pub model_path: Option<String>,
    pub draft_model_path: Option<String>,
    pub mmproj_path: Option<String>,
    pub mmproj_enabled: bool,
    pub port: u16,
    pub context_size: u32,
    pub gpu_layers: i32,
    pub threads: i32,
    pub flash_attn: bool,
    pub reasoning: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub spec_draft_n_max: u32,
    pub alias: String,
    pub extra_args: String,
    pub custom_args: Option<String>,
    pub attn_rot_disable: bool,
    pub autostart: bool,
    pub start_on_demand: bool,
    pub stop_on_exit: bool,
    pub backend: String,
    pub channel: String,
    pub include_cudart: bool,
}

impl Default for LlamaSettings {
    fn default() -> Self {
        Self {
            server_dir: None,
            model_path: None,
            draft_model_path: None,
            mmproj_path: None,
            mmproj_enabled: false,
            port: DEFAULT_LLAMA_PORT,
            context_size: 8192,
            gpu_layers: -1,
            threads: -1,
            flash_attn: true,
            reasoning: false,
            temperature: 0.05,
            top_p: 0.35,
            top_k: 64,
            min_p: 0.0,
            spec_draft_n_max: 4,
            alias: "gemma-4-E2B-Q4-MTP".to_owned(),
            extra_args: String::new(),
            custom_args: None,
            attn_rot_disable: true,
            autostart: false,
            start_on_demand: true,
            stop_on_exit: true,
            backend: "auto".to_owned(),
            channel: "latest".to_owned(),
            include_cudart: false,
        }
    }
}

impl LlamaSettings {
    pub fn normalized(mut self) -> Self {
        self.server_dir = clean_opt_string(self.server_dir);
        self.model_path = clean_opt_string(self.model_path);
        self.draft_model_path = clean_opt_string(self.draft_model_path);
        self.mmproj_path = clean_opt_string(self.mmproj_path);
        self.custom_args = clean_opt_string(self.custom_args);
        if self.port < 1024 {
            self.port = DEFAULT_LLAMA_PORT;
        }
        self.context_size = self.context_size.clamp(512, 262_144);
        self.gpu_layers = self.gpu_layers.max(-1);
        self.threads = self.threads.max(-1);
        self.temperature = finite_clamp(self.temperature, 0.05, 0.0, 2.0);
        self.top_p = finite_clamp(self.top_p, 0.35, 0.0, 1.0);
        self.min_p = finite_clamp(self.min_p, 0.0, 0.0, 1.0);
        self.top_k = self.top_k.min(1000);
        self.spec_draft_n_max = self.spec_draft_n_max.clamp(1, 16);
        let alias = self.alias.trim();
        self.alias = if alias.is_empty() {
            "gemma-4-E2B-Q4-MTP".to_owned()
        } else {
            alias.to_owned()
        };
        if !["auto", "cuda", "vulkan", "cpu"].contains(&self.backend.as_str())
            && !is_cuda_build_label(&self.backend)
        {
            self.backend = "auto".to_owned();
        }
        if !["latest", "stable", "nightly"].contains(&self.channel.as_str()) {
            self.channel = "latest".to_owned();
        }
        self
    }
}

/* ───────────────────────── LiteRT-LM ───────────────────────── */

pub const DEFAULT_LITERT_PORT: u16 = 18081;
pub const DEFAULT_LITERT_MODEL_REPO: &str = "litert-community/gemma-4-E4B-it-litert-lm";
pub const DEFAULT_LITERT_MODEL_FILE: &str = "gemma-4-E4B-it.litertlm";

/// Compute backend requested from LiteRT-LM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiteRtBackend {
    #[default]
    Auto,
    Gpu,
    #[serde(rename = "tensorrt_rtx")]
    TensorRtRtx,
    Vulkan,
    #[serde(rename = "directx12")]
    DirectX12,
    #[serde(rename = "openvino_npu")]
    OpenVinoNpu,
    #[serde(rename = "coreml")]
    CoreMl,
    Cpu,
}

/// The local LiteRT-LM server (`[litert]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiteRtSettings {
    pub binary_path: Option<String>,
    pub model_path: Option<String>,
    pub model_repo: String,
    pub model_file: String,
    pub backend: LiteRtBackend,
    pub speculative_decoding: bool,
    pub port: u16,
    pub start_on_demand: bool,
    pub stop_on_exit: bool,
    /// Seconds without a request before the server is stopped; `0` keeps it running.
    pub idle_timeout_secs: u64,
    pub max_tokens: u32,
}

impl Default for LiteRtSettings {
    fn default() -> Self {
        Self {
            binary_path: None,
            model_path: None,
            model_repo: DEFAULT_LITERT_MODEL_REPO.to_owned(),
            model_file: DEFAULT_LITERT_MODEL_FILE.to_owned(),
            backend: LiteRtBackend::Auto,
            speculative_decoding: true,
            port: DEFAULT_LITERT_PORT,
            start_on_demand: true,
            stop_on_exit: true,
            idle_timeout_secs: 600,
            max_tokens: 2048,
        }
    }
}

impl LiteRtSettings {
    pub fn normalized(mut self) -> Self {
        self.binary_path = clean_opt_string(self.binary_path);
        self.model_path = clean_opt_string(self.model_path);
        self.model_repo = non_empty_or(&self.model_repo, DEFAULT_LITERT_MODEL_REPO);
        self.model_file = non_empty_or(&self.model_file, DEFAULT_LITERT_MODEL_FILE);
        if self.port < 1024 {
            self.port = DEFAULT_LITERT_PORT;
        }
        self.idle_timeout_secs = self.idle_timeout_secs.min(86_400);
        self.max_tokens = self.max_tokens.clamp(64, 32_768);
        self
    }
}

/* ───────────────────────── Subscription CLI agents ───────────────────────── */

pub const DEFAULT_AGY_MODEL: &str = "gemini-4-neon-medium";
pub const DEFAULT_CLAUDE_MODEL: &str = "claude-sonnet-5-6";
pub const DEFAULT_AGENT_EFFORT: &str = "medium";

/// The `agy` and `claude` command-line agents used as post-processing backends
/// on a monthly subscription (`[cli_agent]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CliAgentSettings {
    pub agy_binary: Option<String>,
    pub agy_model: String,
    pub agy_effort: String,
    pub agy_timeout_secs: u64,
    pub claude_binary: Option<String>,
    pub claude_model: String,
    pub claude_effort: String,
    pub claude_timeout_secs: u64,
}

impl Default for CliAgentSettings {
    fn default() -> Self {
        Self {
            agy_binary: None,
            agy_model: DEFAULT_AGY_MODEL.to_owned(),
            agy_effort: DEFAULT_AGENT_EFFORT.to_owned(),
            agy_timeout_secs: 60,
            claude_binary: None,
            claude_model: DEFAULT_CLAUDE_MODEL.to_owned(),
            claude_effort: DEFAULT_AGENT_EFFORT.to_owned(),
            claude_timeout_secs: 60,
        }
    }
}

impl CliAgentSettings {
    pub fn normalized(mut self) -> Self {
        self.agy_binary = clean_opt_string(self.agy_binary);
        self.agy_model = non_empty_or(&self.agy_model, DEFAULT_AGY_MODEL);
        self.agy_effort = non_empty_or(&self.agy_effort, DEFAULT_AGENT_EFFORT);
        self.agy_timeout_secs = self.agy_timeout_secs.clamp(5, 600);
        self.claude_binary = clean_opt_string(self.claude_binary);
        self.claude_model = non_empty_or(&self.claude_model, DEFAULT_CLAUDE_MODEL);
        self.claude_effort = non_empty_or(&self.claude_effort, DEFAULT_AGENT_EFFORT);
        self.claude_timeout_secs = self.claude_timeout_secs.clamp(5, 600);
        self
    }
}

/* ───────────────────────── Text-to-speech (audiocpp) ───────────────────────── */

pub const MIN_TTS_SPEED: f32 = 0.5;
pub const MAX_TTS_SPEED: f32 = 2.0;

/// Read-aloud voice settings (`[tts]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsSettings {
    pub enabled: bool,
    pub model_path: Option<String>,
    pub family: Option<String>,
    /// Empty selects the model's own default voice.
    pub voice_id: String,
    pub speed: f32,
    pub backend: Accelerator,
    /// Pause capture while speech is playing, so the voice is not transcribed.
    pub half_duplex: bool,
    pub read_aloud_after_merge: bool,
}

impl Default for TtsSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: None,
            family: None,
            voice_id: String::new(),
            speed: 1.0,
            backend: Accelerator::Auto,
            half_duplex: true,
            read_aloud_after_merge: false,
        }
    }
}

impl TtsSettings {
    pub fn normalized(mut self) -> Self {
        self.model_path = clean_opt_string(self.model_path);
        self.family = clean_opt_string(self.family);
        self.voice_id = self.voice_id.trim().to_owned();
        self.speed = finite_clamp(self.speed, 1.0, MIN_TTS_SPEED, MAX_TTS_SPEED);
        self
    }
}

/* ───────────────────────── Post-processing defaults ───────────────────────── */

fn provider(id: &str, label: &str, base_url: &str, api_format: &str) -> PostProcessProviderConfig {
    PostProcessProviderConfig {
        id: id.to_owned(),
        label: label.to_owned(),
        base_url: base_url.to_owned(),
        allow_base_url_edit: false,
        models_endpoint: Some("/models".to_owned()),
        supports_structured_output: false,
        api_format: api_format.to_owned(),
    }
}

fn hosted_provider(id: &str, label: &str, base_url: &str) -> PostProcessProviderConfig {
    PostProcessProviderConfig {
        supports_structured_output: true,
        ..provider(id, label, base_url, "openai")
    }
}

fn local_provider(
    id: &str,
    label: &str,
    base_url: &str,
    api_format: &str,
) -> PostProcessProviderConfig {
    PostProcessProviderConfig {
        allow_base_url_edit: true,
        ..provider(id, label, base_url, api_format)
    }
}

/// A command-line agent: its API format is its own id and it has no model list.
fn cli_provider(id: &str, label: &str, base_url: &str) -> PostProcessProviderConfig {
    PostProcessProviderConfig {
        models_endpoint: None,
        ..provider(id, label, base_url, id)
    }
}

/// The providers a fresh install offers. None is selected until the user picks one.
pub fn default_post_process_providers() -> Vec<PostProcessProviderConfig> {
    vec![
        hosted_provider("openai", "OpenAI", "https://api.openai.com/v1"),
        provider(
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com/v1",
            "anthropic",
        ),
        hosted_provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1"),
        local_provider(
            "ollama",
            "Ollama (Local)",
            "http://127.0.0.1:11434/v1",
            "openai",
        ),
        local_provider(
            "local_llama",
            "Local llama-server",
            &format!("http://127.0.0.1:{DEFAULT_LLAMA_PORT}/v1"),
            "openai",
        ),
        local_provider(
            "local_litert",
            "LiteRT-LM (Gemma 4)",
            &format!("http://127.0.0.1:{DEFAULT_LITERT_PORT}/v1"),
            "litert",
        ),
        cli_provider("cli_agy", "Antigravity CLI (Monthly Sub)", "cli://agy"),
        cli_provider(
            "cli_claude",
            "Claude Code CLI (Monthly Sub)",
            "cli://claude",
        ),
    ]
}

/// The post-processing prompts a fresh install offers.
pub fn default_post_process_prompts() -> Vec<LlmPrompt> {
    vec![
        LlmPrompt {
            id: "default_clean_punctuate".to_owned(),
            name: "Clean & Punctuate".to_owned(),
            prompt: concat!(
                "Clean up the dictated transcript below. Fix punctuation, capitalization and ",
                "obvious recognition errors, remove filler words and stutters, and resolve ",
                "self-corrections to what the speaker finally meant. Keep the original ",
                "language(s) and wording; never translate, summarize or answer it.\n\n",
                "Output only the cleaned transcript.\n\n",
                "Transcript:\n\"\"\"\n${output}\n\"\"\"\n",
            )
            .to_owned(),
        },
        LlmPrompt {
            id: "default_concise_email".to_owned(),
            name: "Concise Email".to_owned(),
            prompt: concat!(
                "Rewrite the dictated transcript below as a short, polite email in the ",
                "speaker's own language. Keep every fact, name, number and request; add ",
                "nothing that was not said, and do not invent a recipient or signature.\n\n",
                "Output only the email body.\n\n",
                "Transcript:\n\"\"\"\n${output}\n\"\"\"\n",
            )
            .to_owned(),
        },
    ]
}

/* ───────────────────────── Overlay Scope ───────────────────────── */

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayScopeStyle {
    #[default]
    Area,
    Line,
    Bars,
}

pub const MIN_OVERLAY_WAVE_SAMPLES: u32 = 256;
pub const MAX_OVERLAY_WAVE_SAMPLES: u32 = 16_384;
pub const MIN_OVERLAY_VIEW_WIDTH: u32 = 32;
pub const MAX_OVERLAY_VIEW_WIDTH: u32 = 160;
pub const MIN_OVERLAY_VIEW_HEIGHT: u32 = 14;
pub const MAX_OVERLAY_VIEW_HEIGHT: u32 = 48;
pub const MIN_OVERLAY_CIRCULAR_BINS: u32 = 12;
pub const MAX_OVERLAY_CIRCULAR_BINS: u32 = 240;
pub const MIN_OVERLAY_CIRCULAR_GAIN: f32 = 0.05;
pub const MAX_OVERLAY_CIRCULAR_GAIN: f32 = 8.0;
pub const MIN_OVERLAY_CIRCULAR_FLOOR: f32 = 0.0;
pub const MAX_OVERLAY_CIRCULAR_FLOOR: f32 = 0.9;
pub const MIN_OVERLAY_CIRCULAR_SIZE: u32 = 32;
pub const MAX_OVERLAY_CIRCULAR_SIZE: u32 = 400;
pub const MIN_OVERLAY_VIEW_SCALE: u32 = 50;
pub const MAX_OVERLAY_VIEW_SCALE: u32 = 400;
pub const MIN_OVERLAY_SIGNAL_SCALE: f32 = 0.1;
pub const MAX_OVERLAY_SIGNAL_SCALE: f32 = 10.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayScopeSettings {
    pub show_spectrum: bool,
    pub show_wave: bool,
    pub spectrum_style: OverlayScopeStyle,
    pub spectrum_mirror: bool,
    pub peak_hold: bool,
    pub wave_samples: u32,
    pub wave_taper_samples: u32,
    pub wave_gain_floor: f32,
    pub view_width: u32,
    pub view_height: u32,
    pub show_circular: bool,
    pub circular_bars: bool,
    pub circular_bins: u32,
    pub circular_gain: f32,
    pub circular_floor: f32,
    pub circular_size: u32,
    pub circular_background: bool,
    pub spectrum_scale: u32,
    pub wave_scale: u32,
    pub spectrum_signal_scale: f32,
    pub wave_signal_scale: f32,
    pub circular_signal_scale: f32,
    pub wave_inside_circular: bool,
    pub circular_show_inner: bool,
}

impl Default for OverlayScopeSettings {
    fn default() -> Self {
        Self {
            show_spectrum: true,
            show_wave: true,
            spectrum_style: OverlayScopeStyle::Area,
            spectrum_mirror: true,
            peak_hold: false,
            wave_samples: 4096,
            wave_taper_samples: 512,
            wave_gain_floor: 0.02,
            view_width: 48,
            view_height: 22,
            show_circular: false,
            circular_bars: true,
            circular_bins: 48,
            circular_gain: 2.0,
            circular_floor: 0.15,
            circular_size: 64,
            circular_background: false,
            spectrum_scale: 100,
            wave_scale: 100,
            spectrum_signal_scale: 1.0,
            wave_signal_scale: 1.0,
            circular_signal_scale: 1.0,
            wave_inside_circular: false,
            circular_show_inner: true,
        }
    }
}

impl OverlayScopeSettings {
    pub fn normalized(mut self) -> Self {
        let d = Self::default();
        self.wave_samples = self
            .wave_samples
            .clamp(MIN_OVERLAY_WAVE_SAMPLES, MAX_OVERLAY_WAVE_SAMPLES);
        self.wave_taper_samples = self.wave_taper_samples.min(self.wave_samples / 2);
        self.wave_gain_floor = finite_clamp(self.wave_gain_floor, d.wave_gain_floor, 0.001, 0.5);
        self.view_width = self
            .view_width
            .clamp(MIN_OVERLAY_VIEW_WIDTH, MAX_OVERLAY_VIEW_WIDTH);
        self.view_height = self
            .view_height
            .clamp(MIN_OVERLAY_VIEW_HEIGHT, MAX_OVERLAY_VIEW_HEIGHT);
        self.circular_bins = self
            .circular_bins
            .clamp(MIN_OVERLAY_CIRCULAR_BINS, MAX_OVERLAY_CIRCULAR_BINS);
        self.circular_gain = finite_clamp(
            self.circular_gain,
            d.circular_gain,
            MIN_OVERLAY_CIRCULAR_GAIN,
            MAX_OVERLAY_CIRCULAR_GAIN,
        );
        self.circular_floor = finite_clamp(
            self.circular_floor,
            d.circular_floor,
            MIN_OVERLAY_CIRCULAR_FLOOR,
            MAX_OVERLAY_CIRCULAR_FLOOR,
        );
        self.circular_size = self
            .circular_size
            .clamp(MIN_OVERLAY_CIRCULAR_SIZE, MAX_OVERLAY_CIRCULAR_SIZE);
        self.spectrum_scale = self
            .spectrum_scale
            .clamp(MIN_OVERLAY_VIEW_SCALE, MAX_OVERLAY_VIEW_SCALE);
        self.wave_scale = self
            .wave_scale
            .clamp(MIN_OVERLAY_VIEW_SCALE, MAX_OVERLAY_VIEW_SCALE);
        self.spectrum_signal_scale = finite_clamp(
            self.spectrum_signal_scale,
            d.spectrum_signal_scale,
            MIN_OVERLAY_SIGNAL_SCALE,
            MAX_OVERLAY_SIGNAL_SCALE,
        );
        self.wave_signal_scale = finite_clamp(
            self.wave_signal_scale,
            d.wave_signal_scale,
            MIN_OVERLAY_SIGNAL_SCALE,
            MAX_OVERLAY_SIGNAL_SCALE,
        );
        self.circular_signal_scale = finite_clamp(
            self.circular_signal_scale,
            d.circular_signal_scale,
            MIN_OVERLAY_SIGNAL_SCALE,
            MAX_OVERLAY_SIGNAL_SCALE,
        );
        self
    }

    pub fn spectrum_view_w(&self) -> u32 {
        self.view_width * self.spectrum_scale / 100
    }

    pub fn wave_view_w(&self) -> u32 {
        self.view_width * self.wave_scale / 100
    }

    pub fn view_height_px(&self) -> u32 {
        let mut h = 0u32;
        if self.show_spectrum {
            h = h.max(self.view_height * self.spectrum_scale / 100);
        }
        let wave_inside =
            self.wave_inside_circular && self.show_circular && !self.circular_background;
        if self.show_wave && !wave_inside {
            h = h.max(self.view_height * self.wave_scale / 100);
        }
        if self.show_circular && !self.circular_background {
            h = h.max(self.circular_size);
        }
        h
    }

    pub fn block_width_px(&self) -> u32 {
        let mut views = 0u32;
        let mut w = 0u32;
        if self.show_spectrum {
            views += 1;
            w += self.spectrum_view_w();
        }
        let wave_inside =
            self.wave_inside_circular && self.show_circular && !self.circular_background;
        if self.show_wave && !wave_inside {
            views += 1;
            w += self.wave_view_w();
        }
        if self.show_circular && !self.circular_background {
            views += 1;
            w += self.circular_size;
        }
        if views == 0 {
            0
        } else {
            w + 6 * (views - 1) + 8
        }
    }
}

/* ───────────────────────── Live FFT ───────────────────────── */

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftSource {
    #[default]
    Microphone,
    Denoised,
    Processed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftScale {
    #[default]
    Log,
    Mel,
    Erb,
    Bark,
    Chroma,
    Linear,
    Melog,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftWarpInterp {
    #[default]
    Linear,
    Cubic,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftWindowLengthMode {
    #[default]
    Samples,
    Milliseconds,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftWindowType {
    #[default]
    Kaiser,
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris,
    Rectangular,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftWeighting {
    #[default]
    Off,
    A,
    C,
    Itu468,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftMagnitudeNorm {
    #[default]
    CoherentGain,
    FullScale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftLoudnessMode {
    Off,
    #[default]
    Db,
    DbNormalized,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftDbReference {
    FramePeak,
    #[default]
    Dbfs,
    Agc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftBallisticsMode {
    Coefficient,
    #[default]
    Milliseconds,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftOutputBinsMode {
    #[default]
    Fixed,
    Auto,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftWarpAggregation {
    Off,
    #[default]
    Peak,
    Rms,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftPreset {
    #[default]
    Visual60,
    Visual120,
    Analysis,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftKaiserBetaMode {
    #[default]
    Manual,
    Auto,
}

pub const FFT_SIZES: [u32; 7] = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
pub const MIN_FFT_OUTPUT_BINS: u32 = 8;
pub const MAX_FFT_OUTPUT_BINS: u32 = 65536;
pub const MIN_FFT_WINDOW_SAMPLES: u32 = 1;
pub const MAX_FFT_WINDOW_SAMPLES: u32 = 65536;
pub const MIN_FFT_WINDOW_MS: f32 = 0.1;
pub const MAX_FFT_WINDOW_MS: f32 = 5000.0;
pub const MIN_FFT_UPDATE_RATE_HZ: u32 = 5;
pub const MAX_FFT_UPDATE_RATE_HZ: u32 = 60;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveFftSettings {
    pub source: FftSource,
    pub raw_bins: bool,
    pub scale: FftScale,
    pub warp_interpolation: FftWarpInterp,
    pub warp_aggregation: FftWarpAggregation,
    pub display_max_hz: f32,
    pub output_bins_mode: FftOutputBinsMode,
    pub output_bins: u32,
    pub warp_blend: f32,
    pub log_floor_hz: f32,
    pub window_length_mode: FftWindowLengthMode,
    pub window_samples: u32,
    pub window_ms: f32,
    pub zero_padding: bool,
    pub fft_size: u32,
    pub eq_enabled: bool,
    pub high_shelf: bool,
    pub low_shelf: bool,
    pub high_gain_db: f32,
    pub high_cutoff_hz: f32,
    pub low_gain_db: f32,
    pub low_cutoff_hz: f32,
    pub eq_q: f32,
    pub eq_amount: f32,
    pub window_type: FftWindowType,
    pub kaiser_beta_mode: FftKaiserBetaMode,
    pub kaiser_beta: f32,
    pub weighting: FftWeighting,
    pub magnitude_norm: FftMagnitudeNorm,
    pub loudness_mode: FftLoudnessMode,
    pub db_reference: FftDbReference,
    pub db_range: f32,
    pub ballistics_enabled: bool,
    pub ballistics_mode: FftBallisticsMode,
    pub attack: f32,
    pub release: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub async_analysis: bool,
    pub update_rate_hz: u32,
    pub spectral_features: bool,
    pub show_vad: bool,
    pub fft_preset: FftPreset,
    pub multi_fft_layers: u8,
    pub multi_fft_hop_scaled: bool,
}

impl Default for LiveFftSettings {
    fn default() -> Self {
        Self {
            source: FftSource::Microphone,
            raw_bins: false,
            scale: FftScale::Log,
            warp_interpolation: FftWarpInterp::Linear,
            warp_aggregation: FftWarpAggregation::Peak,
            display_max_hz: 24_000.0,
            output_bins_mode: FftOutputBinsMode::Fixed,
            output_bins: 1024,
            warp_blend: 0.963,
            log_floor_hz: 20.0,
            window_length_mode: FftWindowLengthMode::Samples,
            window_samples: 3175,
            window_ms: 72.0,
            zero_padding: true,
            fft_size: 16_384,
            eq_enabled: false,
            high_shelf: true,
            low_shelf: true,
            high_gain_db: 6.0,
            high_cutoff_hz: 1000.0,
            low_gain_db: 0.0,
            low_cutoff_hz: 200.0,
            eq_q: 0.707,
            eq_amount: 1.0,
            window_type: FftWindowType::Kaiser,
            kaiser_beta_mode: FftKaiserBetaMode::Manual,
            kaiser_beta: 15.0,
            weighting: FftWeighting::Off,
            magnitude_norm: FftMagnitudeNorm::CoherentGain,
            loudness_mode: FftLoudnessMode::Db,
            db_reference: FftDbReference::Dbfs,
            db_range: 90.0,
            ballistics_enabled: true,
            ballistics_mode: FftBallisticsMode::Milliseconds,
            attack: 0.0,
            release: 0.0,
            attack_ms: 15.0,
            release_ms: 250.0,
            async_analysis: true,
            update_rate_hz: 30,
            spectral_features: false,
            show_vad: false,
            fft_preset: FftPreset::Visual60,
            multi_fft_layers: 1,
            multi_fft_hop_scaled: true,
        }
    }
}

impl LiveFftSettings {
    pub fn raw_defaults() -> Self {
        Self {
            loudness_mode: FftLoudnessMode::Off,
            db_reference: FftDbReference::FramePeak,
            db_range: 80.0,
            ballistics_enabled: false,
            ballistics_mode: FftBallisticsMode::Coefficient,
            attack_ms: 50.0,
            release_ms: 200.0,
            ..Self::default()
        }
    }

    pub fn normalized(mut self) -> Self {
        let d = Self::default();
        self.display_max_hz = finite_clamp(self.display_max_hz, d.display_max_hz, 100.0, 192_000.0);
        self.output_bins = self
            .output_bins
            .clamp(MIN_FFT_OUTPUT_BINS, MAX_FFT_OUTPUT_BINS);
        self.warp_blend = finite_clamp(self.warp_blend, d.warp_blend, 0.0, 1.0);
        self.log_floor_hz = finite_clamp(self.log_floor_hz, d.log_floor_hz, 1.0, 5000.0);
        self.window_samples = self
            .window_samples
            .clamp(MIN_FFT_WINDOW_SAMPLES, MAX_FFT_WINDOW_SAMPLES);
        self.window_ms = finite_clamp(
            self.window_ms,
            d.window_ms,
            MIN_FFT_WINDOW_MS,
            MAX_FFT_WINDOW_MS,
        );
        if !FFT_SIZES.contains(&self.fft_size) {
            self.fft_size = d.fft_size;
        }
        self.high_gain_db = finite_clamp(self.high_gain_db, d.high_gain_db, -24.0, 24.0);
        self.high_cutoff_hz = finite_clamp(self.high_cutoff_hz, d.high_cutoff_hz, 20.0, 20_000.0);
        self.low_gain_db = finite_clamp(self.low_gain_db, d.low_gain_db, -24.0, 24.0);
        self.low_cutoff_hz = finite_clamp(self.low_cutoff_hz, d.low_cutoff_hz, 20.0, 5000.0);
        self.eq_q = finite_clamp(self.eq_q, d.eq_q, 0.1, 4.0);
        self.eq_amount = finite_clamp(self.eq_amount, d.eq_amount, 0.0, 5.0);
        self.kaiser_beta = finite_clamp(self.kaiser_beta, d.kaiser_beta, 0.0, 100.0);
        self.db_range = finite_clamp(self.db_range, d.db_range, 10.0, 160.0);
        self.attack = finite_clamp(self.attack, d.attack, 0.0, 0.99);
        self.release = finite_clamp(self.release, d.release, 0.0, 0.99);
        self.attack_ms = finite_clamp(self.attack_ms, d.attack_ms, 0.0, 2000.0);
        self.release_ms = finite_clamp(self.release_ms, d.release_ms, 0.0, 5000.0);
        self.update_rate_hz = self
            .update_rate_hz
            .clamp(MIN_FFT_UPDATE_RATE_HZ, MAX_FFT_UPDATE_RATE_HZ);
        self.multi_fft_layers = self.multi_fft_layers.clamp(1, 6);
        self
    }
}

/* ───────────────────────── Typography ───────────────────────── */

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TypographySettings {
    pub ui: String,
    pub menus: String,
    pub overlay: String,
    pub transcript: String,
    pub mono: String,
}

impl Default for TypographySettings {
    fn default() -> Self {
        Self {
            ui: "Libron".to_owned(),
            menus: "inherit".to_owned(),
            overlay: "inherit".to_owned(),
            transcript: "inherit".to_owned(),
            mono: "inherit".to_owned(),
        }
    }
}

impl TypographySettings {
    pub fn normalized(mut self) -> Self {
        let d = Self::default();
        for (value, fallback) in [
            (&mut self.ui, d.ui),
            (&mut self.menus, d.menus),
            (&mut self.overlay, d.overlay),
            (&mut self.transcript, d.transcript),
            (&mut self.mono, d.mono),
        ] {
            let trimmed = value.trim();
            *value = if trimmed.is_empty()
                || trimmed.chars().count() > 128
                || trimmed.chars().any(char::is_control)
            {
                fallback
            } else {
                trimmed.to_owned()
            };
        }
        if self.ui == "inherit" {
            self.ui = "Libron".to_owned();
        }
        self
    }
}

fn clean_opt_string(value: Option<String>) -> Option<String> {
    value.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

fn non_empty_or(value: &str, fallback: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn finite_clamp(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}
