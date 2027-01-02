#![forbid(unsafe_code)]
//! Pure-Rust TOML settings for the GPUI workspace.
//!
//! - Every setting has a default; missing keys or invalid values warn and fall back cleanly.
//! - Unknown keys and tables written by newer or older builds survive saves untouched.
//! - One-time legacy `settings_store.json` (schema v11) migration preserves `.v10.bak`.
//! - [`audit`] tracks every setting key for `every_setting_acts` CI enforcement.

pub mod audit;
pub mod migrate_v11;
pub mod rich;
pub mod schema;
pub mod store;

pub use audit::{ALL_SETTING_KEYS, SettingConsumer, SettingUsageRegistry};
pub use migrate_v11::{MigrationReport, import_v11_json, import_v11_value, migrate_legacy_file};
pub use rich::{
    CliAgentSettings, DEFAULT_AGENT_EFFORT, DEFAULT_AGY_MODEL, DEFAULT_CLAUDE_MODEL,
    DEFAULT_LITERT_MODEL_FILE, DEFAULT_LITERT_MODEL_REPO, DEFAULT_LITERT_PORT, LiteRtBackend,
    LiteRtSettings, MAX_TTS_SPEED, MIN_TTS_SPEED, TtsSettings, default_post_process_prompts,
    default_post_process_providers,
};
pub use rich::{
    DEFAULT_LLAMA_PORT, DEFAULT_MULTI_STT_EXTRA_MODELS, FFT_SIZES, FftBallisticsMode,
    FftDbReference, FftKaiserBetaMode, FftLoudnessMode, FftMagnitudeNorm, FftOutputBinsMode,
    FftPreset, FftScale, FftSource, FftWarpAggregation, FftWarpInterp, FftWeighting,
    FftWindowLengthMode, FftWindowType, FileTranscriptionMode, FileTranscriptionSettings,
    LiveFftSettings, LiveModeSettings, LiveTranscriptGranularity, LlamaSettings, LlmPrompt,
    MAX_FFT_OUTPUT_BINS, MAX_FFT_UPDATE_RATE_HZ, MAX_FFT_WINDOW_MS, MAX_FFT_WINDOW_SAMPLES,
    MAX_OVERLAY_CIRCULAR_BINS, MAX_OVERLAY_CIRCULAR_FLOOR, MAX_OVERLAY_CIRCULAR_GAIN,
    MAX_OVERLAY_CIRCULAR_SIZE, MAX_OVERLAY_SIGNAL_SCALE, MAX_OVERLAY_VIEW_HEIGHT,
    MAX_OVERLAY_VIEW_SCALE, MAX_OVERLAY_VIEW_WIDTH, MAX_OVERLAY_WAVE_SAMPLES, MIN_FFT_OUTPUT_BINS,
    MIN_FFT_UPDATE_RATE_HZ, MIN_FFT_WINDOW_MS, MIN_FFT_WINDOW_SAMPLES, MIN_OVERLAY_CIRCULAR_BINS,
    MIN_OVERLAY_CIRCULAR_FLOOR, MIN_OVERLAY_CIRCULAR_GAIN, MIN_OVERLAY_CIRCULAR_SIZE,
    MIN_OVERLAY_SIGNAL_SCALE, MIN_OVERLAY_VIEW_HEIGHT, MIN_OVERLAY_VIEW_SCALE,
    MIN_OVERLAY_VIEW_WIDTH, MIN_OVERLAY_WAVE_SAMPLES, MULTI_STT_MAX_EXTRA_MODELS,
    MultiSttExtraModel, MultiSttSettings, OverlayScopeSettings, OverlayScopeStyle, RecallSettings,
    StreamingLatencyPreset, TranscriptOutputFormat, TypographySettings,
    default_multi_stt_merge_prompt, is_cuda_build_label,
};
pub use schema::{
    Accelerator, ActivationMode, AdvancedSettings, AfterInsert, AppOverride, AppSettings,
    ChineseScript, CornerStyle, DEFAULT_AUDIO_FEEDBACK_VOLUME, DEFAULT_HISTORY_LIMIT,
    DEFAULT_LANGUAGE_DETECTION_WINDOW_SECS, DEFAULT_MIC_IDLE_TIMEOUT_SECS, DEFAULT_PASTE_DELAY_MS,
    DEFAULT_SELECTED_LANGUAGE, DEFAULT_VAD_HANG_MS, DEFAULT_VAD_PREFILL_MS, DenoiseMode,
    HistoryRetention, INTERFACE_COLOR_KEYS, InputSettings, InsertMethod, InterfaceSettings,
    LanguageDetectionMode, LatencyPreset, MAX_HOLD_THRESHOLD_MS, MAX_STREAMING_CHUNK_MS,
    MAX_UI_SCALE, MAX_VAD_HANG_MS, MAX_VAD_PREFILL_MS, MAX_VAD_THRESHOLD, MIN_HOLD_THRESHOLD_MS,
    MIN_STREAMING_CHUNK_MS, MIN_UI_SCALE, MIN_VAD_THRESHOLD, McpGrants, OverlayAnchor, OverlayMode,
    PostProcessProviderConfig, RecognitionSettings, ResolvedTextSettings, Settings, SoundTheme,
    TextSettings, Theme, UpdateChannel, is_hex_color,
};
pub use store::{LoadResult, load, parse_toml, save};
