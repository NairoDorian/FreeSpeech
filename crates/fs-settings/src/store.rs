//! Unknown-key-preserving TOML load/save with resilient per-field fallback and atomic writes.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use log::warn;
use serde::Serialize;
use serde::de::DeserializeOwned;
use toml::{Table, Value};

use crate::rich::{
    CliAgentSettings, FileTranscriptionSettings, LiteRtSettings, LiveFftSettings, LiveModeSettings,
    LlamaSettings, LlmPrompt, MultiSttSettings, OverlayScopeSettings, RecallSettings,
    StreamingLatencyPreset, TtsSettings, TypographySettings,
};
use crate::schema::{
    Accelerator, AdvancedSettings, AppOverride, AppSettings, INTERFACE_COLOR_KEYS, InputSettings,
    InterfaceSettings, MAX_HOLD_THRESHOLD_MS, MAX_STREAMING_CHUNK_MS, MAX_UI_SCALE,
    MAX_VAD_HANG_MS, MAX_VAD_PREFILL_MS, MAX_VAD_THRESHOLD, MIN_HOLD_THRESHOLD_MS,
    MIN_STREAMING_CHUNK_MS, MIN_UI_SCALE, MIN_VAD_THRESHOLD, McpGrants, OverlayAnchor,
    PostProcessProviderConfig, RecognitionSettings, Settings, TextSettings, is_hex_color,
};

/// Result of loading or parsing a `config.toml` file.
#[derive(Clone, Debug)]
pub struct LoadResult {
    pub settings: Settings,
    pub warnings: Vec<String>,
    pub was_corrupt: bool,
    pub read_failed: bool,
}

/// Parses TOML text into [`Settings`], preserving unknown keys/tables and falling back
/// per field on invalid values instead of failing startup.
pub fn parse_toml(input: &str) -> LoadResult {
    let table: Table = match input.parse() {
        Ok(table) => table,
        Err(err) => {
            let msg = format!("malformed settings TOML ({err}); using defaults");
            warn!("{msg}");
            return LoadResult {
                settings: Settings::default(),
                warnings: vec![msg],
                was_corrupt: true,
                read_failed: false,
            };
        }
    };

    let mut warnings = Vec::new();
    let input_cfg = read_input(section_table(&table, "input", &mut warnings), &mut warnings);
    let recognition = read_recognition(
        section_table(&table, "recognition", &mut warnings),
        &mut warnings,
    );
    let text = read_text(section_table(&table, "text", &mut warnings), &mut warnings);
    let app = read_app(section_table(&table, "app", &mut warnings), &mut warnings);
    let interface = read_interface(
        section_table(&table, "interface", &mut warnings),
        &mut warnings,
    );
    let apps = read_apps(section_table(&table, "apps", &mut warnings), &mut warnings);
    let advanced = read_advanced(
        section_table(&table, "advanced", &mut warnings),
        &mut warnings,
    );
    let overlay_scope =
        read_section_salvaging::<OverlayScopeSettings>(&table, "overlay_scope", &mut warnings)
            .normalized();
    let live_fft =
        read_section_salvaging::<LiveFftSettings>(&table, "live_fft", &mut warnings).normalized();
    let multi_stt =
        read_section_salvaging::<MultiSttSettings>(&table, "multi_stt", &mut warnings).normalized();
    let live_mode =
        read_section_salvaging::<LiveModeSettings>(&table, "live_mode", &mut warnings).normalized();
    let file_transcription = read_section_salvaging::<FileTranscriptionSettings>(
        &table,
        "file_transcription",
        &mut warnings,
    )
    .normalized();
    let recall =
        read_section_salvaging::<RecallSettings>(&table, "recall", &mut warnings).normalized();
    let llama =
        read_section_salvaging::<LlamaSettings>(&table, "llama", &mut warnings).normalized();
    let typography =
        read_section_salvaging::<TypographySettings>(&table, "typography", &mut warnings)
            .normalized();
    let litert =
        read_section_salvaging::<LiteRtSettings>(&table, "litert", &mut warnings).normalized();
    let cli_agent =
        read_section_salvaging::<CliAgentSettings>(&table, "cli_agent", &mut warnings).normalized();
    let tts = read_section_salvaging::<TtsSettings>(&table, "tts", &mut warnings).normalized();

    LoadResult {
        settings: Settings {
            input: input_cfg,
            recognition,
            text,
            app,
            interface,
            apps,
            advanced,
            overlay_scope,
            live_fft,
            multi_stt,
            live_mode,
            file_transcription,
            recall,
            llama,
            typography,
            litert,
            cli_agent,
            tts,
            raw: table,
        },
        warnings,
        was_corrupt: false,
        read_failed: false,
    }
}

/// Loads `config.toml` from `path`. Missing files return defaults with no warnings.
/// Malformed or non-UTF-8 files are copied to `<path>.corrupt.<unix_ts>` and return defaults.
pub fn load(path: &Path) -> LoadResult {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return LoadResult {
                settings: Settings::default(),
                warnings: Vec::new(),
                was_corrupt: false,
                read_failed: false,
            };
        }
        Err(err) => {
            let msg = format!("failed to read settings at {}: {err}", path.display());
            warn!("{msg}");
            return LoadResult {
                settings: Settings::default(),
                warnings: vec![msg],
                was_corrupt: false,
                read_failed: true,
            };
        }
    };

    let Ok(text) = std::str::from_utf8(&bytes) else {
        let backup = backup_corrupt_file(path, &bytes);
        let msg = format!(
            "settings file {} is not valid UTF-8; backed up to {} and using defaults",
            path.display(),
            backup.map_or_else(
                |_| "<backup failed>".to_owned(),
                |p| p.display().to_string()
            )
        );
        warn!("{msg}");
        return LoadResult {
            settings: Settings::default(),
            warnings: vec![msg],
            was_corrupt: true,
            read_failed: false,
        };
    };

    let mut result = parse_toml(text);
    if result.was_corrupt {
        match backup_corrupt_file(path, &bytes) {
            Ok(backup) => {
                let note = format!("backed up corrupt settings to {}", backup.display());
                warn!("{note}");
                result.warnings.push(note);
            }
            Err(err) => {
                let note = format!("failed to back up corrupt settings: {err}");
                warn!("{note}");
                result.warnings.push(note);
            }
        }
    }
    result
}

/// Atomically writes `settings` to `path` via a sibling `.tmp` file, `sync_all`, and rename.
pub fn save(path: &Path, settings: &Settings) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create settings dir {}", parent.display()))?;
    }

    let tmp_path = temp_path_for(path);
    let content = settings.to_toml();

    let mut file = File::create(&tmp_path)
        .with_context(|| format!("failed to create temp settings file {}", tmp_path.display()))?;
    file.write_all(content.as_bytes())
        .and_then(|()| file.sync_all())
        .with_context(|| format!("failed to write temp settings file {}", tmp_path.display()))?;
    drop(file);

    if let Err(err) = rename_retrying(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to rename {} -> {}",
                tmp_path.display(),
                path.display()
            )
        });
    }

    Ok(())
}

impl Settings {
    /// Serializes `self` to TOML while preserving all unknown sections and keys.
    pub fn to_toml(&self) -> String {
        let mut table = self.raw.clone();

        let mut input = take_subtable(&mut table, "input");
        set_value(
            &mut input,
            "hotkey",
            Value::String(self.input.hotkey.clone()),
        );
        set_enum(&mut input, "activation", self.input.activation);
        set_value(
            &mut input,
            "cancel_hotkey",
            Value::String(self.input.cancel_hotkey.clone()),
        );
        set_opt_string(
            &mut input,
            "post_process_hotkey",
            self.input.post_process_hotkey.as_deref(),
        );
        set_opt_string(
            &mut input,
            "multi_stt_hotkey",
            self.input.multi_stt_hotkey.as_deref(),
        );
        set_opt_string(
            &mut input,
            "live_mode_hotkey",
            self.input.live_mode_hotkey.as_deref(),
        );
        set_opt_string(
            &mut input,
            "fix_last_take_hotkey",
            self.input.fix_last_take_hotkey.as_deref(),
        );
        set_opt_string(&mut input, "microphone", self.input.microphone.as_deref());
        set_value(
            &mut input,
            "vad_enabled",
            Value::Boolean(self.input.vad_enabled),
        );
        set_enum(&mut input, "denoise", self.input.denoise);
        set_value(
            &mut input,
            "denoise_strength",
            Value::Float(f64::from(self.input.denoise_strength)),
        );
        set_value(
            &mut input,
            "denoise_vad_threshold",
            Value::Float(f64::from(self.input.denoise_vad_threshold)),
        );
        set_value(
            &mut input,
            "denoise_vad_grace_ms",
            Value::Integer(i64::from(self.input.denoise_vad_grace_ms)),
        );
        set_value(
            &mut input,
            "vad_threshold",
            Value::Float(f64::from(self.input.vad_threshold)),
        );
        set_value(
            &mut input,
            "vad_prefill_ms",
            Value::Integer(i64::from(self.input.vad_prefill_ms)),
        );
        set_value(
            &mut input,
            "vad_hang_ms",
            Value::Integer(i64::from(self.input.vad_hang_ms)),
        );
        set_opt_timeout(
            &mut input,
            "mic_idle_timeout_secs",
            self.input.mic_idle_timeout_secs,
        );
        set_value(
            &mut input,
            "pre_roll_enabled",
            Value::Boolean(self.input.pre_roll_enabled),
        );
        table.insert("input".into(), Value::Table(input));

        let mut recognition = take_subtable(&mut table, "recognition");
        set_value(
            &mut recognition,
            "model",
            Value::String(self.recognition.model.clone()),
        );
        set_opt_string(
            &mut recognition,
            "verifier_model",
            self.recognition.verifier_model.as_deref(),
        );
        set_enum(
            &mut recognition,
            "latency_preset",
            self.recognition.latency_preset,
        );
        set_enum(
            &mut recognition,
            "accelerator",
            self.recognition.accelerator,
        );
        set_opt_string(
            &mut recognition,
            "gpu_device",
            self.recognition.gpu_device.as_deref(),
        );
        set_opt_timeout(
            &mut recognition,
            "unload_timeout_secs",
            self.recognition.unload_timeout_secs,
        );
        set_value(
            &mut recognition,
            "selected_language",
            Value::String(self.recognition.selected_language.clone()),
        );
        set_string_vec(
            &mut recognition,
            "spoken_languages",
            &self.recognition.spoken_languages,
        );
        set_enum(
            &mut recognition,
            "language_detection",
            self.recognition.language_detection,
        );
        set_value(
            &mut recognition,
            "language_detection_window_secs",
            Value::Integer(i64::from(self.recognition.language_detection_window_secs)),
        );
        set_value(
            &mut recognition,
            "translate_to_english",
            Value::Boolean(self.recognition.translate_to_english),
        );
        set_enum(
            &mut recognition,
            "chinese_script",
            self.recognition.chinese_script,
        );
        set_string_vec(
            &mut recognition,
            "custom_words",
            &self.recognition.custom_words,
        );
        if self.recognition.per_model_latency_presets.is_empty() {
            recognition.remove("per_model_latency_presets");
        } else {
            let mut presets = Table::new();
            for (model_id, preset) in &self.recognition.per_model_latency_presets {
                set_enum(&mut presets, model_id, *preset);
            }
            recognition.insert("per_model_latency_presets".into(), Value::Table(presets));
        }
        // Entries this build cannot read (a newer backend name) are kept as written.
        let mut backends: Table = take_subtable(&mut recognition, "per_model_backends")
            .into_iter()
            .filter(|(_, v)| v.clone().try_into::<Accelerator>().is_err())
            .collect();
        for (model_id, backend) in &self.recognition.per_model_backends {
            set_enum(&mut backends, model_id, *backend);
        }
        if !backends.is_empty() {
            recognition.insert("per_model_backends".into(), Value::Table(backends));
        }
        table.insert("recognition".into(), Value::Table(recognition));

        let mut text = take_subtable(&mut table, "text");
        set_value(
            &mut text,
            "remove_fillers",
            Value::Boolean(self.text.remove_fillers),
        );
        set_enum(&mut text, "insert_method", self.text.insert_method);
        set_enum(&mut text, "after_insert", self.text.after_insert);
        set_value(
            &mut text,
            "paste_delay_ms",
            Value::Integer(i64::from(self.text.paste_delay_ms)),
        );
        set_value(
            &mut text,
            "paste_delay_after_ms",
            Value::Integer(i64::from(self.text.paste_delay_after_ms)),
        );
        set_value(
            &mut text,
            "cleanup_enabled",
            Value::Boolean(self.text.cleanup_enabled),
        );
        set_value(
            &mut text,
            "cleanup_endpoint",
            Value::String(self.text.cleanup_endpoint.clone()),
        );
        set_value(
            &mut text,
            "cleanup_model",
            Value::String(self.text.cleanup_model.clone()),
        );
        set_value(
            &mut text,
            "cleanup_prompt",
            Value::String(self.text.cleanup_prompt.clone()),
        );
        set_opt_string(
            &mut text,
            "cleanup_local_gguf",
            self.text.cleanup_local_gguf.as_deref(),
        );
        set_opt_string(
            &mut text,
            "append_markdown_path",
            self.text.append_markdown_path.as_deref(),
        );
        set_opt_string(
            &mut text,
            "post_process_provider_id",
            self.text.post_process_provider_id.as_deref(),
        );
        // An emptied list is written as `[]`: a missing key means "the built-in defaults".
        if let Ok(v) = Value::try_from(&self.text.post_process_providers) {
            text.insert("post_process_providers".into(), v);
        }
        set_string_map(
            &mut text,
            "post_process_api_keys",
            &self.text.post_process_api_keys,
        );
        set_string_map(
            &mut text,
            "post_process_models",
            &self.text.post_process_models,
        );
        if let Ok(v) = Value::try_from(&self.text.post_process_prompts) {
            text.insert("post_process_prompts".into(), v);
        }
        set_opt_string(
            &mut text,
            "post_process_selected_prompt_id",
            self.text.post_process_selected_prompt_id.as_deref(),
        );
        table.insert("text".into(), Value::Table(text));

        let mut app = take_subtable(&mut table, "app");
        set_enum(&mut app, "overlay_mode", self.app.overlay_mode);
        set_value(
            &mut app,
            "overlay_anchor",
            encode_overlay_anchor(self.app.overlay_anchor),
        );
        set_value(
            &mut app,
            "overlay_click_through",
            Value::Boolean(self.app.overlay_click_through),
        );
        set_value(
            &mut app,
            "audio_feedback",
            Value::Boolean(self.app.audio_feedback),
        );
        set_enum(&mut app, "sound_theme", self.app.sound_theme);
        set_value(
            &mut app,
            "audio_feedback_volume",
            Value::Float(f64::from(self.app.audio_feedback_volume)),
        );
        set_value(
            &mut app,
            "mute_while_recording",
            Value::Boolean(self.app.mute_while_recording),
        );
        set_opt_string(&mut app, "output_device", self.app.output_device.as_deref());
        set_value(
            &mut app,
            "start_at_login",
            Value::Boolean(self.app.start_at_login),
        );
        set_value(
            &mut app,
            "start_hidden",
            Value::Boolean(self.app.start_hidden),
        );
        set_enum(&mut app, "history_retention", self.app.history_retention);
        set_value(
            &mut app,
            "history_retention_days",
            Value::Integer(i64::from(self.app.history_retention_days)),
        );
        set_value(
            &mut app,
            "history_limit",
            Value::Integer(i64::from(self.app.history_limit)),
        );
        set_enum(&mut app, "update_channel", self.app.update_channel);
        set_value(
            &mut app,
            "update_checks",
            Value::Boolean(self.app.update_checks),
        );
        set_value(
            &mut app,
            "interface_language",
            Value::String(self.app.interface_language.clone()),
        );
        set_value(
            &mut app,
            "mcp_enabled",
            Value::Boolean(self.app.mcp_enabled),
        );
        let mut grants = take_subtable(&mut app, "mcp_grants");
        let g = self.app.mcp_grants;
        for (k, v) in [
            ("start_recording", g.start_recording),
            ("stop_recording", g.stop_recording),
            ("get_status", g.get_status),
            ("read_history", g.read_history),
            ("transcribe_file", g.transcribe_file),
        ] {
            grants.insert(k.into(), Value::Boolean(v));
        }
        app.insert("mcp_grants".into(), Value::Table(grants));
        table.insert("app".into(), Value::Table(app));

        let mut interface = take_subtable(&mut table, "interface");
        set_enum(&mut interface, "theme", self.interface.theme);
        set_enum(&mut interface, "corner_style", self.interface.corner_style);
        set_value(
            &mut interface,
            "scale",
            Value::Float(f64::from(self.interface.scale)),
        );
        let mut colors = take_subtable(&mut interface, "colors");
        for known_key in INTERFACE_COLOR_KEYS {
            if !self.interface.colors.contains_key(*known_key) {
                colors.remove(*known_key);
            }
        }
        for (k, v) in &self.interface.colors {
            colors.insert(k.clone(), Value::String(v.clone()));
        }
        if colors.is_empty() {
            interface.remove("colors");
        } else {
            interface.insert("colors".into(), Value::Table(colors));
        }
        table.insert("interface".into(), Value::Table(interface));

        let old_apps = take_subtable(&mut table, "apps");
        if !self.apps.is_empty() {
            let mut apps = Table::new();
            for (app_name, rule) in &self.apps {
                let mut entry = old_apps
                    .get(app_name)
                    .and_then(Value::as_table)
                    .cloned()
                    .unwrap_or_default();
                set_opt_bool(&mut entry, "cleanup_enabled", rule.cleanup_enabled);
                set_opt_enum(&mut entry, "after_insert", rule.after_insert);
                set_opt_enum(&mut entry, "insert_method", rule.insert_method);
                set_opt_bool(&mut entry, "remove_fillers", rule.remove_fillers);
                apps.insert(app_name.clone(), Value::Table(entry));
            }
            table.insert("apps".into(), Value::Table(apps));
        }

        let mut advanced = take_subtable(&mut table, "advanced");
        set_value(
            &mut advanced,
            "hold_threshold_ms",
            Value::Integer(i64::from(self.advanced.hold_threshold_ms)),
        );
        match self.advanced.streaming_chunk_ms {
            Some(ms) => {
                advanced.insert("streaming_chunk_ms".into(), Value::Integer(i64::from(ms)));
            }
            None => {
                advanced.remove("streaming_chunk_ms");
            }
        }
        set_value(
            &mut advanced,
            "save_raw_audio",
            Value::Boolean(self.advanced.save_raw_audio),
        );
        table.insert("advanced".into(), Value::Table(advanced));

        merge_section_preserving_unknown(&mut table, "overlay_scope", &self.overlay_scope, &[]);
        merge_section_preserving_unknown(&mut table, "live_fft", &self.live_fft, &[]);
        merge_section_preserving_unknown(
            &mut table,
            "multi_stt",
            &self.multi_stt,
            &["merge_prompt"],
        );
        merge_section_preserving_unknown(&mut table, "live_mode", &self.live_mode, &["output_dir"]);
        merge_section_preserving_unknown(
            &mut table,
            "file_transcription",
            &self.file_transcription,
            &["output_dir"],
        );
        merge_section_preserving_unknown(&mut table, "recall", &self.recall, &["output_dir"]);
        merge_section_preserving_unknown(
            &mut table,
            "llama",
            &self.llama,
            &[
                "server_dir",
                "model_path",
                "draft_model_path",
                "mmproj_path",
                "custom_args",
            ],
        );
        merge_section_preserving_unknown(&mut table, "typography", &self.typography, &[]);
        merge_section_preserving_unknown(
            &mut table,
            "litert",
            &self.litert,
            &["binary_path", "model_path"],
        );
        merge_section_preserving_unknown(
            &mut table,
            "cli_agent",
            &self.cli_agent,
            &["agy_binary", "claude_binary"],
        );
        merge_section_preserving_unknown(&mut table, "tts", &self.tts, &["model_path", "family"]);

        format!("# Settings (config.toml). Unknown keys are preserved on save.\n{table}")
    }
}

fn section_table<'a>(root: &'a Table, name: &str, warnings: &mut Vec<String>) -> Option<&'a Table> {
    match root.get(name) {
        None => None,
        Some(Value::Table(t)) => Some(t),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "[{name}] expected a table, got {}; using defaults",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn read_input(section: Option<&Table>, warnings: &mut Vec<String>) -> InputSettings {
    let d = InputSettings::default();
    let Some(s) = section else { return d };
    InputSettings {
        hotkey: read_string(s, "input", "hotkey", &d.hotkey, warnings),
        activation: read_typed(s, "input", "activation", d.activation, warnings),
        cancel_hotkey: read_string(s, "input", "cancel_hotkey", &d.cancel_hotkey, warnings),
        post_process_hotkey: read_opt_string(s, "input", "post_process_hotkey", warnings),
        multi_stt_hotkey: read_opt_string(s, "input", "multi_stt_hotkey", warnings),
        live_mode_hotkey: read_opt_string(s, "input", "live_mode_hotkey", warnings),
        fix_last_take_hotkey: read_opt_string(s, "input", "fix_last_take_hotkey", warnings),
        microphone: read_opt_string(s, "input", "microphone", warnings),
        vad_enabled: read_bool(s, "input", "vad_enabled", d.vad_enabled, warnings),
        denoise: read_typed(s, "input", "denoise", d.denoise, warnings),
        denoise_strength: read_f32_range(
            s,
            "input",
            "denoise_strength",
            0.0,
            1.0,
            d.denoise_strength,
            warnings,
        ),
        denoise_vad_threshold: read_f32_range(
            s,
            "input",
            "denoise_vad_threshold",
            0.0,
            1.0,
            d.denoise_vad_threshold,
            warnings,
        ),
        denoise_vad_grace_ms: read_u32(
            s,
            "input",
            "denoise_vad_grace_ms",
            d.denoise_vad_grace_ms,
            warnings,
        )
        .min(2000),
        vad_threshold: read_f32_range(
            s,
            "input",
            "vad_threshold",
            MIN_VAD_THRESHOLD,
            MAX_VAD_THRESHOLD,
            d.vad_threshold,
            warnings,
        ),
        vad_prefill_ms: read_u32(s, "input", "vad_prefill_ms", d.vad_prefill_ms, warnings)
            .min(MAX_VAD_PREFILL_MS),
        vad_hang_ms: read_u32(s, "input", "vad_hang_ms", d.vad_hang_ms, warnings)
            .min(MAX_VAD_HANG_MS),
        mic_idle_timeout_secs: read_opt_timeout(
            s,
            "input",
            "mic_idle_timeout_secs",
            d.mic_idle_timeout_secs,
            warnings,
        ),
        pre_roll_enabled: read_bool(s, "input", "pre_roll_enabled", d.pre_roll_enabled, warnings),
    }
}

fn read_recognition(section: Option<&Table>, warnings: &mut Vec<String>) -> RecognitionSettings {
    let d = RecognitionSettings::default();
    let Some(s) = section else { return d };
    let unload_timeout_secs = read_opt_timeout(
        s,
        "recognition",
        "unload_timeout_secs",
        d.unload_timeout_secs,
        warnings,
    );
    let per_model_latency_presets = match s.get("per_model_latency_presets") {
        None => BTreeMap::new(),
        Some(Value::Table(tbl)) => {
            let mut out = BTreeMap::new();
            for (model_id, val) in tbl {
                match val.clone().try_into::<StreamingLatencyPreset>() {
                    Ok(preset) => {
                        out.insert(model_id.clone(), preset);
                    }
                    Err(_) => push_warning(
                        warnings,
                        format!(
                            "recognition.per_model_latency_presets.{model_id} = {val} is invalid; ignored"
                        ),
                    ),
                }
            }
            out
        }
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "recognition.per_model_latency_presets expected table, got {}; using empty",
                    other.type_str()
                ),
            );
            BTreeMap::new()
        }
    };

    RecognitionSettings {
        model: read_string(s, "recognition", "model", &d.model, warnings),
        verifier_model: read_opt_string(s, "recognition", "verifier_model", warnings),
        latency_preset: read_typed(
            s,
            "recognition",
            "latency_preset",
            d.latency_preset,
            warnings,
        ),
        accelerator: read_typed(s, "recognition", "accelerator", d.accelerator, warnings),
        gpu_device: read_opt_string(s, "recognition", "gpu_device", warnings),
        unload_timeout_secs,
        selected_language: read_string(
            s,
            "recognition",
            "selected_language",
            &d.selected_language,
            warnings,
        ),
        spoken_languages: read_string_vec(
            s,
            "recognition",
            "spoken_languages",
            &d.spoken_languages,
            warnings,
        ),
        language_detection: read_typed(
            s,
            "recognition",
            "language_detection",
            d.language_detection,
            warnings,
        ),
        language_detection_window_secs: read_u32(
            s,
            "recognition",
            "language_detection_window_secs",
            d.language_detection_window_secs,
            warnings,
        )
        .clamp(1, 30),
        translate_to_english: read_bool(
            s,
            "recognition",
            "translate_to_english",
            d.translate_to_english,
            warnings,
        ),
        chinese_script: read_typed(
            s,
            "recognition",
            "chinese_script",
            d.chinese_script,
            warnings,
        ),
        custom_words: read_string_vec(s, "recognition", "custom_words", &d.custom_words, warnings),
        per_model_latency_presets,
        per_model_backends: read_enum_map(s, "recognition", "per_model_backends", warnings),
    }
}

fn read_text(section: Option<&Table>, warnings: &mut Vec<String>) -> TextSettings {
    let d = TextSettings::default();
    let Some(s) = section else { return d };
    let post_process_providers = match s.get("post_process_providers") {
        None => d.post_process_providers,
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(
                |v| match v.clone().try_into::<PostProcessProviderConfig>() {
                    Ok(cfg) => Some(cfg),
                    Err(_) => {
                        push_warning(
                            warnings,
                            "text.post_process_providers contains invalid entry; ignored"
                                .to_owned(),
                        );
                        None
                    }
                },
            )
            .collect(),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "text.post_process_providers expected array, got {}; using defaults",
                    other.type_str()
                ),
            );
            d.post_process_providers
        }
    };
    let post_process_prompts = match s.get("post_process_prompts") {
        None => d.post_process_prompts,
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| match v.clone().try_into::<LlmPrompt>() {
                Ok(p) => Some(p),
                Err(_) => {
                    push_warning(
                        warnings,
                        "text.post_process_prompts contains invalid entry; ignored".to_owned(),
                    );
                    None
                }
            })
            .collect(),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "text.post_process_prompts expected array, got {}; using defaults",
                    other.type_str()
                ),
            );
            d.post_process_prompts
        }
    };
    TextSettings {
        remove_fillers: read_bool(s, "text", "remove_fillers", d.remove_fillers, warnings),
        insert_method: read_typed(s, "text", "insert_method", d.insert_method, warnings),
        after_insert: read_typed(s, "text", "after_insert", d.after_insert, warnings),
        paste_delay_ms: read_u32(s, "text", "paste_delay_ms", d.paste_delay_ms, warnings),
        paste_delay_after_ms: read_u32(
            s,
            "text",
            "paste_delay_after_ms",
            d.paste_delay_after_ms,
            warnings,
        ),
        cleanup_enabled: read_bool(s, "text", "cleanup_enabled", d.cleanup_enabled, warnings),
        cleanup_endpoint: read_string(s, "text", "cleanup_endpoint", &d.cleanup_endpoint, warnings),
        cleanup_model: read_string(s, "text", "cleanup_model", &d.cleanup_model, warnings),
        cleanup_prompt: read_string(s, "text", "cleanup_prompt", &d.cleanup_prompt, warnings),
        cleanup_local_gguf: read_opt_string(s, "text", "cleanup_local_gguf", warnings),
        append_markdown_path: read_opt_string(s, "text", "append_markdown_path", warnings),
        post_process_provider_id: read_opt_string(s, "text", "post_process_provider_id", warnings),
        post_process_providers,
        post_process_api_keys: read_string_map(s, "text", "post_process_api_keys", warnings),
        post_process_models: read_string_map(s, "text", "post_process_models", warnings),
        post_process_prompts,
        post_process_selected_prompt_id: read_opt_string(
            s,
            "text",
            "post_process_selected_prompt_id",
            warnings,
        ),
    }
}

fn read_app(section: Option<&Table>, warnings: &mut Vec<String>) -> AppSettings {
    let d = AppSettings::default();
    let Some(s) = section else { return d };
    let overlay_anchor = match s.get("overlay_anchor") {
        None => d.overlay_anchor,
        Some(v) => decode_overlay_anchor(v).unwrap_or_else(|| {
            push_warning(
                warnings,
                format!("app.overlay_anchor = {v} is invalid; using default"),
            );
            d.overlay_anchor
        }),
    };
    let mcp_grants = match s.get("mcp_grants") {
        None => d.mcp_grants,
        Some(Value::Table(g)) => McpGrants {
            start_recording: read_bool(
                g,
                "app.mcp_grants",
                "start_recording",
                d.mcp_grants.start_recording,
                warnings,
            ),
            stop_recording: read_bool(
                g,
                "app.mcp_grants",
                "stop_recording",
                d.mcp_grants.stop_recording,
                warnings,
            ),
            get_status: read_bool(
                g,
                "app.mcp_grants",
                "get_status",
                d.mcp_grants.get_status,
                warnings,
            ),
            read_history: read_bool(
                g,
                "app.mcp_grants",
                "read_history",
                d.mcp_grants.read_history,
                warnings,
            ),
            transcribe_file: read_bool(
                g,
                "app.mcp_grants",
                "transcribe_file",
                d.mcp_grants.transcribe_file,
                warnings,
            ),
        },
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "app.mcp_grants expected table, got {}; keeping all grants false",
                    other.type_str()
                ),
            );
            d.mcp_grants
        }
    };

    AppSettings {
        overlay_mode: read_typed(s, "app", "overlay_mode", d.overlay_mode, warnings),
        overlay_anchor,
        overlay_click_through: read_bool(
            s,
            "app",
            "overlay_click_through",
            d.overlay_click_through,
            warnings,
        ),
        audio_feedback: read_bool(s, "app", "audio_feedback", d.audio_feedback, warnings),
        sound_theme: read_typed(s, "app", "sound_theme", d.sound_theme, warnings),
        audio_feedback_volume: read_f32_clamped(
            s,
            "app",
            "audio_feedback_volume",
            0.0,
            1.0,
            d.audio_feedback_volume,
            warnings,
        ),
        mute_while_recording: read_bool(
            s,
            "app",
            "mute_while_recording",
            d.mute_while_recording,
            warnings,
        ),
        output_device: read_opt_string(s, "app", "output_device", warnings),
        start_at_login: read_bool(s, "app", "start_at_login", d.start_at_login, warnings),
        start_hidden: read_bool(s, "app", "start_hidden", d.start_hidden, warnings),
        history_retention: read_typed(s, "app", "history_retention", d.history_retention, warnings),
        history_retention_days: read_u32(
            s,
            "app",
            "history_retention_days",
            d.history_retention_days,
            warnings,
        ),
        history_limit: read_u32(s, "app", "history_limit", d.history_limit, warnings),
        update_channel: read_typed(s, "app", "update_channel", d.update_channel, warnings),
        update_checks: read_bool(s, "app", "update_checks", d.update_checks, warnings),
        interface_language: read_string(
            s,
            "app",
            "interface_language",
            &d.interface_language,
            warnings,
        ),
        mcp_enabled: read_bool(s, "app", "mcp_enabled", d.mcp_enabled, warnings),
        mcp_grants,
    }
}

fn read_interface(section: Option<&Table>, warnings: &mut Vec<String>) -> InterfaceSettings {
    let d = InterfaceSettings::default();
    let Some(s) = section else { return d };
    let mut colors = BTreeMap::new();
    match s.get("colors") {
        None => {}
        Some(Value::Table(tbl)) => {
            for (k, v) in tbl {
                if !INTERFACE_COLOR_KEYS.contains(&k.as_str()) {
                    push_warning(
                        warnings,
                        format!("interface.colors.{k} is not a recognized palette key; ignored"),
                    );
                    continue;
                }
                match v.as_str() {
                    Some(hex) if is_hex_color(hex) => {
                        // Drop the unedited legacy v11 indigo default (`#6366f1`) that earlier
                        // migrations copied over so users receive FreeSpeech's electric-cyan
                        // identity; any other custom accent color is preserved verbatim.
                        if k == "accent" && hex.eq_ignore_ascii_case("#6366f1") {
                            continue;
                        }
                        colors.insert(k.clone(), hex.to_owned());
                    }
                    _ => push_warning(
                        warnings,
                        format!("interface.colors.{k} = {v} is not a #rrggbb hex color; ignored"),
                    ),
                }
            }
        }
        Some(other) => push_warning(
            warnings,
            format!(
                "interface.colors expected table, got {}; using defaults",
                other.type_str()
            ),
        ),
    }

    InterfaceSettings {
        theme: read_typed(s, "interface", "theme", d.theme, warnings),
        corner_style: read_typed(s, "interface", "corner_style", d.corner_style, warnings),
        scale: read_f32_range(
            s,
            "interface",
            "scale",
            MIN_UI_SCALE,
            MAX_UI_SCALE,
            d.scale,
            warnings,
        ),
        colors,
    }
}

fn read_apps(section: Option<&Table>, warnings: &mut Vec<String>) -> BTreeMap<String, AppOverride> {
    let mut out = BTreeMap::new();
    let Some(s) = section else { return out };
    for (app_name, value) in s {
        let Some(entry) = value.as_table() else {
            push_warning(
                warnings,
                format!(
                    "apps.{app_name} expected table, got {}; ignored",
                    value.type_str()
                ),
            );
            continue;
        };
        let scope = format!("apps.{app_name}");
        out.insert(
            app_name.clone(),
            AppOverride {
                cleanup_enabled: read_opt_bool(entry, &scope, "cleanup_enabled", warnings),
                after_insert: read_opt_typed(entry, &scope, "after_insert", warnings),
                insert_method: read_opt_typed(entry, &scope, "insert_method", warnings),
                remove_fillers: read_opt_bool(entry, &scope, "remove_fillers", warnings),
            },
        );
    }
    out
}

fn read_advanced(section: Option<&Table>, warnings: &mut Vec<String>) -> AdvancedSettings {
    let d = AdvancedSettings::default();
    let Some(s) = section else { return d };
    let hold_threshold_ms = match s.get("hold_threshold_ms") {
        None => d.hold_threshold_ms,
        Some(Value::Integer(n))
            if (i64::from(MIN_HOLD_THRESHOLD_MS)..=i64::from(MAX_HOLD_THRESHOLD_MS))
                .contains(n) =>
        {
            *n as u32
        }
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "advanced.hold_threshold_ms = {other} out of range {MIN_HOLD_THRESHOLD_MS}..={MAX_HOLD_THRESHOLD_MS}; using {}",
                    d.hold_threshold_ms
                ),
            );
            d.hold_threshold_ms
        }
    };
    let streaming_chunk_ms = match s.get("streaming_chunk_ms") {
        None => d.streaming_chunk_ms,
        Some(Value::Integer(n))
            if (i64::from(MIN_STREAMING_CHUNK_MS)..=i64::from(MAX_STREAMING_CHUNK_MS))
                .contains(n) =>
        {
            Some(*n as u32)
        }
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "advanced.streaming_chunk_ms = {other} out of range {MIN_STREAMING_CHUNK_MS}..={MAX_STREAMING_CHUNK_MS}; using None"
                ),
            );
            None
        }
    };
    AdvancedSettings {
        hold_threshold_ms,
        streaming_chunk_ms,
        save_raw_audio: read_bool(s, "advanced", "save_raw_audio", d.save_raw_audio, warnings),
    }
}

fn push_warning(warnings: &mut Vec<String>, msg: String) {
    warn!("{msg}");
    warnings.push(msg);
}

fn read_string(
    table: &Table,
    section: &str,
    key: &str,
    default: &str,
    warnings: &mut Vec<String>,
) -> String {
    match table.get(key) {
        None => default.to_owned(),
        Some(Value::String(v)) => v.clone(),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected string, got {}; using default",
                    other.type_str()
                ),
            );
            default.to_owned()
        }
    }
}

fn read_opt_string(
    table: &Table,
    section: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> Option<String> {
    match table.get(key) {
        None => None,
        Some(Value::String(v)) => Some(v.clone()).filter(|s| !s.is_empty()),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected string, got {}; using None",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn read_bool(
    table: &Table,
    section: &str,
    key: &str,
    default: bool,
    warnings: &mut Vec<String>,
) -> bool {
    match table.get(key) {
        None => default,
        Some(Value::Boolean(v)) => *v,
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected boolean, got {}; using {default}",
                    other.type_str()
                ),
            );
            default
        }
    }
}

fn read_opt_bool(
    table: &Table,
    section: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> Option<bool> {
    match table.get(key) {
        None => None,
        Some(Value::Boolean(v)) => Some(*v),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected boolean, got {}; ignoring override",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn read_u32(
    table: &Table,
    section: &str,
    key: &str,
    default: u32,
    warnings: &mut Vec<String>,
) -> u32 {
    match table.get(key) {
        None => default,
        Some(Value::Integer(n)) => u32::try_from(*n).unwrap_or_else(|_| {
            push_warning(
                warnings,
                format!("{section}.{key} = {n} out of u32 range; using {default}"),
            );
            default
        }),
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected integer, got {}; using {default}",
                    other.type_str()
                ),
            );
            default
        }
    }
}

fn read_f32_range(
    table: &Table,
    section: &str,
    key: &str,
    min: f32,
    max: f32,
    default: f32,
    warnings: &mut Vec<String>,
) -> f32 {
    let raw = match table.get(key) {
        None => return default,
        Some(Value::Float(f)) => *f as f32,
        Some(Value::Integer(i)) => *i as f32,
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected number, got {}; using {default}",
                    other.type_str()
                ),
            );
            return default;
        }
    };
    if raw.is_finite() && (min..=max).contains(&raw) {
        raw
    } else {
        push_warning(
            warnings,
            format!("{section}.{key} = {raw} out of range {min}..={max}; using {default}"),
        );
        default
    }
}

/// Like [`read_f32_range`], but an out-of-range number is pulled to the nearest bound.
fn read_f32_clamped(
    table: &Table,
    section: &str,
    key: &str,
    min: f32,
    max: f32,
    default: f32,
    warnings: &mut Vec<String>,
) -> f32 {
    let raw = match table.get(key) {
        None => return default,
        Some(Value::Float(f)) => *f as f32,
        Some(Value::Integer(i)) => *i as f32,
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected number, got {}; using {default}",
                    other.type_str()
                ),
            );
            return default;
        }
    };
    if !raw.is_finite() {
        push_warning(
            warnings,
            format!("{section}.{key} = {raw} is not finite; using {default}"),
        );
        return default;
    }
    if !(min..=max).contains(&raw) {
        push_warning(
            warnings,
            format!("{section}.{key} = {raw} out of range {min}..={max}; clamped"),
        );
    }
    raw.clamp(min, max)
}

/// Reads a `model id = enum` table, skipping (with a warning) entries that do not parse.
fn read_enum_map<T: DeserializeOwned>(
    table: &Table,
    section: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> BTreeMap<String, T> {
    let mut out = BTreeMap::new();
    match table.get(key) {
        None => {}
        Some(Value::Table(tbl)) => {
            for (k, v) in tbl {
                match v.clone().try_into::<T>() {
                    Ok(parsed) => {
                        out.insert(k.clone(), parsed);
                    }
                    Err(_) => push_warning(
                        warnings,
                        format!("{section}.{key}.{k} = {v} is invalid; ignored"),
                    ),
                }
            }
        }
        Some(other) => push_warning(
            warnings,
            format!(
                "{section}.{key} expected table, got {}; using empty",
                other.type_str()
            ),
        ),
    }
    out
}

fn read_string_vec(
    table: &Table,
    section: &str,
    key: &str,
    default: &[String],
    warnings: &mut Vec<String>,
) -> Vec<String> {
    match table.get(key) {
        None => default.to_vec(),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item.as_str() {
                    Some(s) => out.push(s.to_owned()),
                    None => {
                        push_warning(
                            warnings,
                            format!(
                                "{section}.{key} contains non-string entry {item}; using default"
                            ),
                        );
                        return default.to_vec();
                    }
                }
            }
            out
        }
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected array of strings, got {}; using default",
                    other.type_str()
                ),
            );
            default.to_vec()
        }
    }
}

fn read_typed<T: DeserializeOwned>(
    table: &Table,
    section: &str,
    key: &str,
    default: T,
    warnings: &mut Vec<String>,
) -> T {
    let Some(val) = table.get(key) else {
        return default;
    };
    match val.clone().try_into::<T>() {
        Ok(parsed) => parsed,
        Err(_) => {
            push_warning(
                warnings,
                format!("{section}.{key} = {val} is invalid; using default"),
            );
            default
        }
    }
}

fn read_opt_typed<T: DeserializeOwned>(
    table: &Table,
    section: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> Option<T> {
    let val = table.get(key)?;
    match val.clone().try_into::<T>() {
        Ok(parsed) => Some(parsed),
        Err(_) => {
            push_warning(
                warnings,
                format!("{section}.{key} = {val} is invalid; ignoring override"),
            );
            None
        }
    }
}

fn decode_overlay_anchor(value: &Value) -> Option<OverlayAnchor> {
    match value {
        Value::String(s) => match s.as_str() {
            "top" => Some(OverlayAnchor::Top),
            "bottom" => Some(OverlayAnchor::Bottom),
            _ => None,
        },
        Value::Table(t) => {
            let coords = t.get("custom").and_then(Value::as_table).unwrap_or(t);
            let x = i32::try_from(coords.get("x")?.as_integer()?).ok()?;
            let y = i32::try_from(coords.get("y")?.as_integer()?).ok()?;
            Some(OverlayAnchor::Custom { x, y })
        }
        _ => None,
    }
}

fn encode_overlay_anchor(anchor: OverlayAnchor) -> Value {
    match anchor {
        OverlayAnchor::Top => Value::String("top".into()),
        OverlayAnchor::Bottom => Value::String("bottom".into()),
        OverlayAnchor::Custom { x, y } => {
            let mut coords = Table::new();
            coords.insert("x".into(), Value::Integer(i64::from(x)));
            coords.insert("y".into(), Value::Integer(i64::from(y)));
            let mut outer = Table::new();
            outer.insert("custom".into(), Value::Table(coords));
            Value::Table(outer)
        }
    }
}

fn take_subtable(parent: &mut Table, key: &str) -> Table {
    match parent.remove(key) {
        Some(Value::Table(t)) => t,
        _ => Table::new(),
    }
}

fn set_value(table: &mut Table, key: &str, value: Value) {
    table.insert(key.into(), value);
}

fn set_enum<T: Serialize>(table: &mut Table, key: &str, value: T) {
    if let Ok(encoded) = Value::try_from(value) {
        table.insert(key.into(), encoded);
    }
}

fn set_opt_enum<T: Serialize>(table: &mut Table, key: &str, value: Option<T>) {
    match value.and_then(|v| Value::try_from(v).ok()) {
        Some(encoded) => {
            table.insert(key.into(), encoded);
        }
        None => {
            table.remove(key);
        }
    }
}

fn set_opt_bool(table: &mut Table, key: &str, value: Option<bool>) {
    match value {
        Some(b) => {
            table.insert(key.into(), Value::Boolean(b));
        }
        None => {
            table.remove(key);
        }
    }
}

fn set_opt_string(table: &mut Table, key: &str, value: Option<&str>) {
    match value.filter(|s| !s.is_empty()) {
        Some(s) => {
            table.insert(key.into(), Value::String(s.to_owned()));
        }
        None => {
            table.remove(key);
        }
    }
}

fn set_string_vec(table: &mut Table, key: &str, values: &[String]) {
    let arr = values.iter().cloned().map(Value::String).collect();
    table.insert(key.into(), Value::Array(arr));
}

fn set_opt_timeout(table: &mut Table, key: &str, value: Option<u32>) {
    let encoded = match value {
        Some(secs) => Value::Integer(i64::from(secs)),
        None => Value::Integer(-1),
    };
    table.insert(key.into(), encoded);
}

fn read_opt_timeout(
    table: &Table,
    section: &str,
    key: &str,
    default: Option<u32>,
    warnings: &mut Vec<String>,
) -> Option<u32> {
    match table.get(key) {
        None => default,
        Some(Value::Integer(-1)) => None,
        Some(Value::Integer(n)) => match u32::try_from(*n) {
            Ok(secs) => Some(secs),
            Err(_) => {
                push_warning(
                    warnings,
                    format!("{section}.{key} = {n} out of range (use -1 for never); using default"),
                );
                default
            }
        },
        Some(other) => {
            push_warning(
                warnings,
                format!(
                    "{section}.{key} expected integer, got {}; using default",
                    other.type_str()
                ),
            );
            default
        }
    }
}

fn set_string_map(table: &mut Table, key: &str, map: &BTreeMap<String, String>) {
    if map.is_empty() {
        table.remove(key);
    } else {
        let tbl: Table = map
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        table.insert(key.into(), Value::Table(tbl));
    }
}

fn read_string_map(
    table: &Table,
    section: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    match table.get(key) {
        None => {}
        Some(Value::Table(tbl)) => {
            for (k, v) in tbl {
                if let Some(s) = v.as_str() {
                    out.insert(k.clone(), s.to_owned());
                } else {
                    // Never log value contents (table may hold API keys).
                    push_warning(
                        warnings,
                        format!("{section}.{key}.{k} expected string; ignored"),
                    );
                }
            }
        }
        Some(other) => push_warning(
            warnings,
            format!(
                "{section}.{key} expected table, got {}; using empty",
                other.type_str()
            ),
        ),
    }
    out
}

fn temp_path_for(path: &Path) -> PathBuf {
    let name = path.file_name().map_or_else(
        || "config.toml".to_owned(),
        |n| n.to_string_lossy().into_owned(),
    );
    path.with_file_name(format!("{name}.tmp"))
}

fn backup_corrupt_file(path: &Path, bytes: &[u8]) -> Result<PathBuf> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let name = path.file_name().map_or_else(
        || "config.toml".to_owned(),
        |n| n.to_string_lossy().into_owned(),
    );
    let mut candidate = path.with_file_name(format!("{name}.corrupt.{ts}"));
    let mut suffix = 2u32;
    while candidate.exists() {
        candidate = path.with_file_name(format!("{name}.corrupt.{ts}-{suffix}"));
        suffix += 1;
    }
    fs::write(&candidate, bytes)?;
    Ok(candidate)
}

fn rename_retrying(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut delay = Duration::from_millis(5);
    for attempt in 0..6 {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) if attempt < 5 && err.kind() == ErrorKind::PermissionDenied => {
                thread::sleep(delay);
                delay *= 2;
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!("loop returns on final attempt")
}

/// Deserializes a rich section table, falling back field-by-field if any entry is invalid.
/// Preserves valid sibling entries and logs a warning for every rejected field.
fn read_section_salvaging<T>(root: &Table, section: &str, warnings: &mut Vec<String>) -> T
where
    T: Default + Serialize + DeserializeOwned,
{
    let Some(raw_section) = root.get(section) else {
        return T::default();
    };
    let Some(sub) = raw_section.as_table() else {
        push_warning(
            warnings,
            format!(
                "[{section}] expected a table, got {}; using defaults",
                raw_section.type_str()
            ),
        );
        return T::default();
    };

    if let Ok(parsed) = Value::Table(sub.clone()).try_into::<T>() {
        return parsed;
    }

    let mut merged = Value::try_from(T::default())
        .ok()
        .and_then(|v| v.as_table().cloned())
        .unwrap_or_default();
    // Respect field-level #[serde(default)] when a key such as multi_stt.merge_prompt is omitted.
    if section == "multi_stt" && !sub.contains_key("merge_prompt") {
        merged.remove("merge_prompt");
    }

    for (key, value) in sub {
        let prev = merged.insert(key.clone(), value.clone());
        if Value::Table(merged.clone()).try_into::<T>().is_err() {
            push_warning(
                warnings,
                format!("{section}.{key} = {value} is invalid; using default"),
            );
            match prev {
                Some(old) => {
                    merged.insert(key.clone(), old);
                }
                None => {
                    merged.remove(key);
                }
            }
        }
    }

    Value::Table(merged).try_into::<T>().unwrap_or_else(|err| {
        push_warning(
            warnings,
            format!("[{section}] failed to salvage ({err}); using defaults"),
        );
        T::default()
    })
}

/// Writes typed fields of `value` into `root[section]`, preserving unknown keys inside that
/// section and clearing any `remove_if_none` keys omitted by serde serialization.
fn merge_section_preserving_unknown<T: Serialize>(
    root: &mut Table,
    section: &str,
    value: &T,
    remove_if_none: &[&str],
) {
    let mut sub = take_subtable(root, section);
    if let Ok(Value::Table(encoded)) = Value::try_from(value) {
        for key in remove_if_none {
            if !encoded.contains_key(*key) {
                sub.remove(*key);
            }
        }
        for (k, v) in encoded {
            sub.insert(k, v);
        }
    }
    root.insert(section.into(), Value::Table(sub));
}
