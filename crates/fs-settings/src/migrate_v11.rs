//! One-time lossless importer from legacy Tauri `settings_store.json` (schema v11).
//!
//! Accepts both the wrapped `{"settings": {...}}` store shape and a flat root JSON object.
//! Migrates core settings plus every Ultimate Edition section (`overlay_scope`, `live_fft`,
//! `multi_stt`, `live_mode`, `file_transcription`, `recall`, `llama`, `typography`), silently
//! ignores truly dead/legacy keys (`log_level`, `custom_filler_words`, `settings_schema_version`,
//! `whats_new_*`, `multi_stt_performance_mode_*`, `clamshell_microphone`, `experimental_enabled`),
//! and never deletes the legacy file.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use log::{debug, info};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::rich::{
    FileTranscriptionSettings, LiveFftSettings, LiveModeSettings, LlamaSettings, LlmPrompt,
    MultiSttExtraModel, OverlayScopeSettings, RecallSettings, StreamingLatencyPreset,
    TypographySettings,
};

use crate::schema::{
    Accelerator, ActivationMode, AfterInsert, ChineseScript, DenoiseMode, HistoryRetention,
    InsertMethod, LanguageDetectionMode, MAX_HOLD_THRESHOLD_MS, MAX_STREAMING_CHUNK_MS,
    MAX_UI_SCALE, MAX_VAD_THRESHOLD, MIN_HOLD_THRESHOLD_MS, MIN_STREAMING_CHUNK_MS, MIN_UI_SCALE,
    MIN_VAD_THRESHOLD, OverlayAnchor, OverlayMode, PostProcessProviderConfig, Settings, SoundTheme,
    Theme, UpdateChannel, is_hex_color,
};
use crate::store;

/// Summary returned when [`migrate_legacy_file`] imports a legacy store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationReport {
    pub config_path: PathBuf,
    pub backup_path: PathBuf,
    pub ignored_keys: Vec<String>,
}

/// Imports a legacy `settings_store.json` string into [`Settings`].
pub fn import_v11_json(raw: &str) -> Result<(Settings, Vec<String>)> {
    let value: Value =
        serde_json::from_str(raw).context("failed to parse legacy settings_store.json")?;
    Ok(import_v11_value(&value))
}

/// Imports a parsed legacy JSON value (either `{"settings": {...}}` or flat root object).
pub fn import_v11_value(value: &Value) -> (Settings, Vec<String>) {
    let root = value
        .as_object()
        .and_then(|obj| obj.get("settings").and_then(Value::as_object).or(Some(obj)));
    let Some(obj) = root else {
        return (Settings::default(), Vec::new());
    };

    let mut s = Settings::default();
    let mut ignored = Vec::new();

    // Record dropped v0.11 keys quietly (non-fatal).
    for key in obj.keys() {
        if is_dropped_v11_key(key) {
            ignored.push(key.clone());
        }
    }

    // Legacy frozen wire value: "handy_keys" selects the native keyboard backend; recognized
    // here purely so the importer acknowledges it without warning.
    if obj.get("keyboard_implementation").and_then(Value::as_str) == Some("handy_keys") {
        debug!("v11 migration: mapped legacy keyboard_implementation=\"handy_keys\" to native");
    }

    map_input(obj, &mut s);
    map_recognition(obj, &mut s);
    map_text(obj, &mut s);
    map_app(obj, &mut s);
    map_interface(obj, &mut s);
    map_advanced(obj, &mut s);
    map_rich(obj, &mut s);

    (s, ignored)
}

/// Performs a one-time migration from `legacy_json_path` to `config_toml_path`.
///
/// No-ops and returns `Ok(None)` when `config_toml_path` already exists or the legacy file
/// is absent. Copies (never deletes) `legacy_json_path` to `<legacy_json_path>.v10.bak`.
pub fn migrate_legacy_file(
    legacy_json_path: &Path,
    config_toml_path: &Path,
) -> Result<Option<MigrationReport>> {
    if config_toml_path.exists() || !legacy_json_path.exists() {
        return Ok(None);
    }

    let raw = fs::read_to_string(legacy_json_path)
        .with_context(|| format!("failed to read legacy store {}", legacy_json_path.display()))?;
    let (settings, ignored_keys) = import_v11_json(&raw)?;

    let backup_name = format!(
        "{}.v10.bak",
        legacy_json_path.file_name().map_or_else(
            || "settings_store.json".to_owned(),
            |n| n.to_string_lossy().into_owned()
        )
    );
    let backup_path = legacy_json_path.with_file_name(backup_name);
    if !backup_path.exists() {
        fs::copy(legacy_json_path, &backup_path).with_context(|| {
            format!(
                "failed to preserve legacy backup {} -> {}",
                legacy_json_path.display(),
                backup_path.display()
            )
        })?;
    }

    store::save(config_toml_path, &settings)?;
    info!(
        "migrated legacy settings {} -> {} (backup preserved at {})",
        legacy_json_path.display(),
        config_toml_path.display(),
        backup_path.display()
    );

    Ok(Some(MigrationReport {
        config_path: config_toml_path.to_path_buf(),
        backup_path,
        ignored_keys,
    }))
}

fn is_dropped_v11_key(key: &str) -> bool {
    matches!(
        key,
        "log_level"
            | "custom_filler_words"
            | "settings_schema_version"
            | "whats_new_last_seen_version"
            | "show_whats_new_on_update"
            | "clamshell_microphone"
            | "experimental_enabled"
    ) || key.starts_with("whats_new_")
        || key.starts_with("multi_stt_performance_mode_")
}

fn map_input(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(bindings) = obj.get("bindings").and_then(Value::as_object) {
        if let Some(hotkey) = binding_value(bindings, "transcribe") {
            s.input.hotkey = hotkey;
        }
        if let Some(cancel) = binding_value(bindings, "cancel") {
            s.input.cancel_hotkey = cancel;
        }
        // Legacy `post_process_enabled` gated this hotkey only: a binding left on a
        // disabled feature must not start sending dictation to an LLM.
        if obj.get("post_process_enabled").and_then(Value::as_bool) == Some(true)
            && let Some(pp) = binding_value(bindings, "transcribe_with_post_process")
        {
            s.input.post_process_hotkey = (!pp.is_empty()).then_some(pp);
        }
        if let Some(ms) = binding_value(bindings, "multi_stt_transcribe") {
            s.input.multi_stt_hotkey = (!ms.is_empty()).then_some(ms);
        }
    }

    match obj.get("shortcut_activation").and_then(Value::as_str) {
        Some("push_to_talk") => s.input.activation = ActivationMode::Hold,
        Some("toggle") => s.input.activation = ActivationMode::Toggle,
        Some("hold_or_toggle") => s.input.activation = ActivationMode::Both,
        None => {
            if let Some(ptt) = obj.get("push_to_talk").and_then(Value::as_bool) {
                s.input.activation = if ptt {
                    ActivationMode::Hold
                } else {
                    ActivationMode::Toggle
                };
            }
        }
        _ => {}
    }

    if let Some(mic) = opt_non_empty_str(obj, "selected_microphone") {
        s.input.microphone = Some(mic);
    }
    if let Some(vad_on) = obj.get("vad_enabled").and_then(Value::as_bool) {
        s.input.vad_enabled = vad_on;
    }
    if let Some(denoise) = obj.get("denoise_enabled").and_then(Value::as_bool) {
        s.input.denoise = if denoise {
            DenoiseMode::Standard
        } else {
            DenoiseMode::Off
        };
    }
    if let Some(strength) = obj.get("denoise_strength").and_then(Value::as_f64) {
        let v = strength as f32;
        if v.is_finite() {
            s.input.denoise_strength = v.clamp(0.0, 1.0);
        }
    }
    if let Some(thr) = obj.get("denoise_vad_threshold").and_then(Value::as_f64) {
        let v = thr as f32;
        if v.is_finite() {
            s.input.denoise_vad_threshold = v.clamp(0.0, 1.0);
        }
    }
    if let Some(grace) = obj
        .get("denoise_vad_grace_ms")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.input.denoise_vad_grace_ms = grace.min(2000);
    }
    if obj.get("mic_idle_infinite").and_then(Value::as_bool) == Some(true) {
        s.input.mic_idle_timeout_secs = None;
    } else if let Some(val) = obj
        .get("mic_idle_timeout_value")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        let mult = match obj.get("mic_idle_timeout_unit").and_then(Value::as_str) {
            Some("minutes") => 60u32,
            _ => 1u32,
        };
        s.input.mic_idle_timeout_secs = Some(val.saturating_mul(mult));
    }

    if let Some(threshold) = obj.get("vad_threshold_earshot").and_then(Value::as_f64) {
        let t = threshold as f32;
        if t.is_finite() {
            s.input.vad_threshold = t.clamp(MIN_VAD_THRESHOLD, MAX_VAD_THRESHOLD);
        }
    }
}

fn map_recognition(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(model) = opt_non_empty_str(obj, "selected_model") {
        s.recognition.model = model;
    }

    if let Some(backends) = obj.get("per_model_backends").and_then(Value::as_object) {
        for (model_id, backend) in backends {
            if let Some(accelerator) = backend.as_str().and_then(legacy_backend) {
                s.recognition
                    .per_model_backends
                    .insert(model_id.clone(), accelerator);
            }
        }
    }

    match obj.get("transcribe_accelerator").and_then(Value::as_str) {
        Some("cpu") => s.recognition.accelerator = Accelerator::Cpu,
        Some("auto" | "gpu") => s.recognition.accelerator = Accelerator::Auto,
        _ => {}
    }

    // Per-model override for the primary model takes precedence when named.
    if let Some(&accelerator) = s.recognition.per_model_backends.get(&s.recognition.model) {
        s.recognition.accelerator = accelerator;
    }

    // Ignore 0.1-era integer registry indices; keep only string device selectors.
    if let Some(device) = obj.get("transcribe_gpu_device").and_then(Value::as_str) {
        let trimmed = device.trim();
        if !trimmed.is_empty() {
            s.recognition.gpu_device = Some(trimmed.to_owned());
        }
    }

    if let Some(timeout) = obj.get("model_unload_timeout").and_then(Value::as_str) {
        s.recognition.unload_timeout_secs = match timeout {
            "never" => None,
            "immediately" => Some(0),
            "sec15" => Some(15),
            "min2" => Some(120),
            "min5" => Some(300),
            "min10" => Some(600),
            "min15" => Some(900),
            "hour1" => Some(3600),
            _ => s.recognition.unload_timeout_secs,
        };
    }

    if let Some(langs) = obj.get("spoken_languages").and_then(Value::as_array) {
        s.recognition.spoken_languages = normalize_spoken_languages(langs);
    }
    if let Some(lang) = opt_non_empty_str(obj, "selected_language") {
        s.recognition.selected_language = match lang.as_str() {
            "zh-Hans" | "zh-Hant" => "zh".to_owned(),
            _ => lang,
        };
    }
    match obj.get("language_detection").and_then(Value::as_str) {
        Some("when_needed") => s.recognition.language_detection = LanguageDetectionMode::WhenNeeded,
        Some("always") => s.recognition.language_detection = LanguageDetectionMode::Always,
        _ => {}
    }
    if let Some(win) = obj
        .get("language_detection_window_secs")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.recognition.language_detection_window_secs = win.clamp(1, 30);
    }
    if let Some(presets) = obj
        .get("native_streaming_latency_presets")
        .and_then(Value::as_object)
    {
        for (model_id, val) in presets {
            if let Ok(preset) = serde_json::from_value::<StreamingLatencyPreset>(val.clone()) {
                s.recognition
                    .per_model_latency_presets
                    .insert(model_id.clone(), preset);
            }
        }
    }

    if let Some(translate) = obj.get("translate_to_english").and_then(Value::as_bool) {
        s.recognition.translate_to_english = translate;
    }

    match obj.get("chinese_script").and_then(Value::as_str) {
        Some("as_transcribed" | "off") => s.recognition.chinese_script = ChineseScript::Off,
        Some("simplified") => s.recognition.chinese_script = ChineseScript::Simplified,
        Some("traditional_tw" | "traditional") => {
            s.recognition.chinese_script = ChineseScript::TraditionalTw;
        }
        Some("traditional_hk") => s.recognition.chinese_script = ChineseScript::TraditionalHk,
        None => match obj.get("selected_language").and_then(Value::as_str) {
            Some("zh-Hans") => s.recognition.chinese_script = ChineseScript::Simplified,
            Some("zh-Hant") => s.recognition.chinese_script = ChineseScript::TraditionalTw,
            _ => {}
        },
        _ => {}
    }

    if let Some(words) = obj.get("custom_words").and_then(Value::as_array) {
        s.recognition.custom_words = words
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect();
    }
}

fn map_text(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(remove) = obj
        .get("filler_word_removal_enabled")
        .and_then(Value::as_bool)
    {
        s.text.remove_fillers = remove;
    }

    let keep_clipboard =
        obj.get("clipboard_handling").and_then(Value::as_str) == Some("copy_to_clipboard");
    if let Some(method) = obj.get("paste_method").and_then(Value::as_str) {
        s.text.insert_method = match method {
            "direct" => InsertMethod::Type,
            "direct_streaming" => InsertMethod::DirectStreaming,
            "none" => InsertMethod::None,
            "ctrl_v" | "shift_insert" | "ctrl_shift_v" => {
                if keep_clipboard {
                    InsertMethod::PasteKeep
                } else {
                    InsertMethod::PasteRestore
                }
            }
            _ => s.text.insert_method,
        };
    }
    if let Some(ms) = obj
        .get("paste_delay_ms")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.text.paste_delay_ms = ms;
    }
    if let Some(ms) = obj
        .get("paste_delay_after_ms")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.text.paste_delay_after_ms = ms;
    }

    let auto_submit = obj
        .get("auto_submit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let newline = obj
        .get("append_trailing_newline")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let space = obj
        .get("append_trailing_space")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if auto_submit {
        s.text.after_insert = AfterInsert::Enter;
    } else if newline {
        s.text.after_insert = AfterInsert::Newline;
    } else if space {
        s.text.after_insert = AfterInsert::Space;
    }

    // `post_process_enabled` is deliberately not mapped to `cleanup_enabled`: it only
    // gated the separate post-process hotkey (see `map_input`), while `cleanup_enabled`
    // sends every plain dictation to an LLM.
    let provider_id = opt_non_empty_str(obj, "post_process_provider_id");
    s.text.post_process_provider_id = provider_id.clone();
    let mut legacy_base_url = None;
    if let Some(providers) = obj.get("post_process_providers").and_then(Value::as_array) {
        for entry in providers {
            if let Ok(cfg) = serde_json::from_value::<PostProcessProviderConfig>(entry.clone()) {
                if provider_id.as_deref() == Some(cfg.id.as_str()) {
                    legacy_base_url = Some(cfg.base_url.clone());
                }
                // The user's entry replaces the built-in one with the same id.
                match s
                    .text
                    .post_process_providers
                    .iter_mut()
                    .find(|p| p.id == cfg.id)
                {
                    Some(existing) => {
                        let mut cfg = cfg;
                        // A store older than `api_format` keeps the built-in's format.
                        if cfg.api_format.is_empty() {
                            cfg.api_format.clone_from(&existing.api_format);
                        }
                        *existing = cfg;
                    }
                    None => s.text.post_process_providers.push(cfg),
                }
            }
        }
    }
    if let Some(keys) = obj.get("post_process_api_keys").and_then(Value::as_object) {
        for (k, v) in keys {
            if let Some(secret) = v.as_str() {
                s.text
                    .post_process_api_keys
                    .insert(k.clone(), secret.to_owned());
            }
        }
    }
    if let Some(models) = obj.get("post_process_models").and_then(Value::as_object) {
        for (k, v) in models {
            if let Some(m) = v.as_str() {
                s.text.post_process_models.insert(k.clone(), m.to_owned());
            }
        }
    }
    if let Some(ref pid) = provider_id {
        if let Some(base_url) = legacy_base_url {
            s.text.cleanup_endpoint = base_url;
        }
        if let Some(model) = s.text.post_process_models.get(pid) {
            s.text.cleanup_model = model.clone();
        }
    }

    if let Some(prompts) = obj.get("post_process_prompts").and_then(Value::as_array) {
        // The user's list replaces the built-in prompts, so deleted ones stay deleted.
        s.text.post_process_prompts = prompts
            .iter()
            .filter_map(|entry| serde_json::from_value::<LlmPrompt>(entry.clone()).ok())
            .collect();
        let selected_id = opt_non_empty_str(obj, "post_process_selected_prompt_id");
        s.text.post_process_selected_prompt_id = selected_id.clone();
        let chosen = selected_id
            .as_deref()
            .and_then(|id| s.text.post_process_prompts.iter().find(|p| p.id == id))
            .or_else(|| s.text.post_process_prompts.first());
        if let Some(prompt) = chosen {
            s.text.cleanup_prompt = prompt.prompt.clone();
        }
    }

    if let Some(local_gguf) = obj
        .get("llama")
        .and_then(Value::as_object)
        .and_then(|l| opt_non_empty_str(l, "model_path"))
    {
        s.text.cleanup_local_gguf = Some(local_gguf);
    }
}

fn map_app(obj: &Map<String, Value>, s: &mut Settings) {
    let raw_position = obj.get("overlay_position").and_then(Value::as_str);
    match obj.get("overlay_style").and_then(Value::as_str) {
        Some("none") => s.app.overlay_mode = OverlayMode::Off,
        Some("minimal") => s.app.overlay_mode = OverlayMode::Pill,
        Some("live") => s.app.overlay_mode = OverlayMode::Live,
        None if raw_position == Some("none") => s.app.overlay_mode = OverlayMode::Off,
        _ => {}
    }

    let manual_pos = obj
        .get("recording_overlay_use_manual_position")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if manual_pos {
        let x = obj
            .get("recording_overlay_custom_x_px")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(0);
        let y = obj
            .get("recording_overlay_custom_y_px")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(0);
        s.app.overlay_anchor = OverlayAnchor::Custom { x, y };
    } else {
        match raw_position {
            Some("top") => s.app.overlay_anchor = OverlayAnchor::Top,
            Some("bottom" | "none") => s.app.overlay_anchor = OverlayAnchor::Bottom,
            _ => {}
        }
    }

    if let Some(v) = obj.get("audio_feedback").and_then(Value::as_bool) {
        s.app.audio_feedback = v;
    }
    match obj.get("sound_theme").and_then(Value::as_str) {
        Some("marimba") => s.app.sound_theme = SoundTheme::Marimba,
        Some("pop") => s.app.sound_theme = SoundTheme::Pop,
        Some("custom") => s.app.sound_theme = SoundTheme::Custom,
        _ => {}
    }
    if let Some(volume) = obj.get("audio_feedback_volume").and_then(Value::as_f64) {
        let v = volume as f32;
        if v.is_finite() {
            s.app.audio_feedback_volume = v.clamp(0.0, 1.0);
        }
    }
    if let Some(v) = obj.get("mute_while_recording").and_then(Value::as_bool) {
        s.app.mute_while_recording = v;
    }
    if let Some(out_dev) = opt_non_empty_str(obj, "selected_output_device") {
        s.app.output_device = Some(out_dev);
    }
    if let Some(v) = obj.get("autostart_enabled").and_then(Value::as_bool) {
        s.app.start_at_login = v;
    }
    if let Some(v) = obj.get("start_hidden").and_then(Value::as_bool) {
        s.app.start_hidden = v;
    }
    if let Some(limit) = obj
        .get("history_limit")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.app.history_limit = limit;
    }
    if let Some(period) = obj
        .get("recording_retention_period")
        .and_then(Value::as_str)
    {
        match period {
            "never" => s.app.history_retention = HistoryRetention::Never,
            "preserve_limit" => s.app.history_retention = HistoryRetention::PreserveLimit,
            "days3" => {
                s.app.history_retention = HistoryRetention::Days3;
                s.app.history_retention_days = 3;
            }
            "weeks2" => {
                s.app.history_retention = HistoryRetention::Weeks2;
                s.app.history_retention_days = 14;
            }
            "months1" => {
                s.app.history_retention = HistoryRetention::Months1;
                s.app.history_retention_days = 30;
            }
            "months3" => {
                s.app.history_retention = HistoryRetention::Months3;
                s.app.history_retention_days = 90;
            }
            _ => {}
        }
    }
    if let Some(channel) = obj.get("update_channel").and_then(Value::as_str) {
        s.app.update_channel = match channel {
            "stable" => UpdateChannel::Stable,
            "weekly" => UpdateChannel::Weekly,
            "nightly" => UpdateChannel::Nightly,
            "dev" => UpdateChannel::Dev,
            _ => s.app.update_channel,
        };
    }
    if let Some(v) = obj.get("update_checks_enabled").and_then(Value::as_bool) {
        s.app.update_checks = v;
    }
    if let Some(lang) = opt_non_empty_str(obj, "app_language") {
        s.app.interface_language = lang;
    }
}

fn map_interface(obj: &Map<String, Value>, s: &mut Settings) {
    match obj.get("theme").and_then(Value::as_str) {
        Some("dark") => s.interface.theme = Theme::Dark,
        Some("light") => s.interface.theme = Theme::Light,
        Some("system") => s.interface.theme = Theme::System,
        _ => {}
    }
    if let Some(scale) = obj.get("ui_scale").and_then(Value::as_f64) {
        let sc = scale as f32;
        if sc.is_finite() {
            s.interface.scale = sc.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
        }
    }
    // Skip legacy v11 default accents so migrated users receive the new
    // Precision Acoustic electric-cyan identity while preserving genuine custom accents.
    const LEGACY_DEFAULT_ACCENTS: &[&str] = &["#6366f1", "#faa2ca", "#ef6f9e", "#f472b6"];
    if let Some(accent) = opt_non_empty_str(obj, "custom_accent_color")
        && is_hex_color(&accent)
        && !LEGACY_DEFAULT_ACCENTS
            .iter()
            .any(|legacy| accent.eq_ignore_ascii_case(legacy))
    {
        s.interface.colors.insert("accent".into(), accent);
    }
}

fn map_advanced(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(ms) = obj
        .get("hold_threshold_ms")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        s.advanced.hold_threshold_ms = ms.clamp(MIN_HOLD_THRESHOLD_MS, MAX_HOLD_THRESHOLD_MS);
    }

    if !s.recognition.model.is_empty()
        && let Some(chunk_ms) = obj
            .get("native_streaming_chunk_ms")
            .and_then(Value::as_object)
            .and_then(|m| m.get(&s.recognition.model))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
        && (MIN_STREAMING_CHUNK_MS..=MAX_STREAMING_CHUNK_MS).contains(&chunk_ms)
    {
        s.advanced.streaming_chunk_ms = Some(chunk_ms);
    }

    if let Some(raw_audio) = obj.get("save_raw_audio").and_then(Value::as_bool) {
        s.advanced.save_raw_audio = raw_audio;
    }
}

fn map_rich(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(v) = obj.get("overlay_scope") {
        s.overlay_scope = salvage_json::<OverlayScopeSettings>(v).normalized();
    }
    if let Some(v) = obj.get("live_fft") {
        s.live_fft = salvage_json::<LiveFftSettings>(v).normalized();
    }
    if let Some(v) = obj.get("live_mode") {
        s.live_mode = salvage_json::<LiveModeSettings>(v).normalized();
    }
    if let Some(v) = obj.get("file_transcription") {
        s.file_transcription = salvage_json::<FileTranscriptionSettings>(v).normalized();
    }
    if let Some(v) = obj.get("recall") {
        s.recall = salvage_json::<RecallSettings>(v).normalized();
    }
    if let Some(v) = obj.get("llama") {
        let mut llama = salvage_json::<LlamaSettings>(v);
        if matches!(llama.backend.as_str(), "cuda-13.4" | "cuda-12.4") {
            llama.backend = "cuda".to_owned();
        }
        s.llama = llama.normalized();
    }
    if let Some(v) = obj.get("typography") {
        s.typography = salvage_json::<TypographySettings>(v).normalized();
    }

    map_multi_stt(obj, s);
}

fn map_multi_stt(obj: &Map<String, Value>, s: &mut Settings) {
    if let Some(v) = obj.get("multi_stt_enabled").and_then(Value::as_bool) {
        s.multi_stt.enabled = v;
    }
    if let Some(v) = obj
        .get("multi_stt_keep_extra_models_loaded")
        .and_then(Value::as_bool)
    {
        s.multi_stt.keep_extra_models_loaded = v;
    }
    if let Some(extras) = obj.get("multi_stt_extra_models").and_then(Value::as_array) {
        let mut parsed = Vec::with_capacity(extras.len());
        for slot in extras {
            // Preserve slot position on invalid entries so ${outputN} numbering never shifts.
            parsed.push(
                serde_json::from_value::<MultiSttExtraModel>(slot.clone()).unwrap_or_default(),
            );
        }
        if !parsed.is_empty() {
            s.multi_stt.extra_models = parsed;
        }
    } else if (2..=4).any(|n| obj.contains_key(&format!("multi_stt_model_{n}"))) {
        s.multi_stt.extra_models = (2..=4)
            .map(|n| MultiSttExtraModel {
                model_id: opt_non_empty_str(obj, &format!("multi_stt_model_{n}")),
                language: opt_non_empty_str(obj, &format!("multi_stt_language_model_{n}")),
                translate: obj
                    .get(&format!("multi_stt_translate_model_{n}"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                ..Default::default()
            })
            .collect();
    }

    if let Some(prompt_val) = obj.get("multi_stt_merge_prompt") {
        if prompt_val.is_null() {
            s.multi_stt.merge_prompt = None;
        } else if let Ok(prompt) = serde_json::from_value::<LlmPrompt>(prompt_val.clone()) {
            s.multi_stt.merge_prompt = Some(prompt);
        }
    }

    if let Some(v) = obj
        .get("multi_stt_streaming_first_enabled")
        .and_then(Value::as_bool)
    {
        s.multi_stt.streaming_first_enabled = v;
    }
    if let Some(v) = obj
        .get("multi_stt_streaming_pause_ms")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
    {
        s.multi_stt.streaming_pause_ms = v;
    }
    if let Some(v) = obj
        .get("multi_stt_streaming_context_chunks")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
    {
        s.multi_stt.streaming_context_chunks = v;
    }
    if let Some(v) = obj
        .get("multi_stt_streaming_multi_enabled")
        .and_then(Value::as_bool)
    {
        s.multi_stt.streaming_multi_enabled = v;
    }
    if let Some(v) = obj
        .get("multi_stt_streaming_multi_debug_view")
        .and_then(Value::as_bool)
    {
        s.multi_stt.streaming_multi_debug_view = v;
    }

    s.multi_stt = std::mem::take(&mut s.multi_stt).normalized();
}

fn salvage_json<T>(raw: &Value) -> T
where
    T: Default + Serialize + DeserializeOwned,
{
    if let Ok(parsed) = serde_json::from_value::<T>(raw.clone()) {
        return parsed;
    }
    let Some(obj) = raw.as_object() else {
        return T::default();
    };
    let mut merged = serde_json::to_value(T::default()).unwrap_or(Value::Object(Map::new()));
    let Some(merged_obj) = merged.as_object_mut() else {
        return T::default();
    };
    for (k, v) in obj {
        let prev = merged_obj.insert(k.clone(), v.clone());
        if serde_json::from_value::<T>(Value::Object(merged_obj.clone())).is_err() {
            match prev {
                Some(old) => {
                    merged_obj.insert(k.clone(), old);
                }
                None => {
                    merged_obj.remove(k);
                }
            }
        }
    }
    serde_json::from_value(merged).unwrap_or_default()
}

/// Maps a legacy per-model backend name; `auto` and unsupported names mean no override.
fn legacy_backend(name: &str) -> Option<Accelerator> {
    match name {
        "cpu" => Some(Accelerator::Cpu),
        "cuda" => Some(Accelerator::Cuda),
        "vulkan" | "vulkan_nvidia" | "vulkan_intel" => Some(Accelerator::Vulkan),
        "metal" => Some(Accelerator::Metal),
        _ => None,
    }
}

fn binding_value(bindings: &Map<String, Value>, id: &str) -> Option<String> {
    let entry = bindings.get(id)?.as_object()?;
    entry
        .get("current_binding")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
}

fn opt_non_empty_str(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn normalize_spoken_languages(items: &[Value]) -> Vec<String> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(raw) = item.as_str() else { continue };
        let code = match raw.trim() {
            "zh-Hans" | "zh-Hant" => "zh",
            other => other,
        };
        if code.is_empty() || code.eq_ignore_ascii_case("auto") {
            continue;
        }
        if !out
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(code))
        {
            out.push(code.to_owned());
        }
    }
    out
}
