//! Registry of every setting key so CI can fail when any setting lacks a real consumer.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use toml::Table;

use crate::schema::Settings;

/// Every leaf key in [`Settings`], formatted as `section.key`.
pub const ALL_SETTING_KEYS: &[&str] = &[
    // [input]
    "input.hotkey",
    "input.activation",
    "input.cancel_hotkey",
    "input.post_process_hotkey",
    "input.multi_stt_hotkey",
    "input.live_mode_hotkey",
    "input.fix_last_take_hotkey",
    "input.microphone",
    "input.vad_enabled",
    "input.denoise",
    "input.denoise_strength",
    "input.denoise_vad_threshold",
    "input.denoise_vad_grace_ms",
    "input.vad_threshold",
    "input.vad_prefill_ms",
    "input.vad_hang_ms",
    "input.mic_idle_timeout_secs",
    "input.pre_roll_enabled",
    // [recognition]
    "recognition.model",
    "recognition.verifier_model",
    "recognition.latency_preset",
    "recognition.accelerator",
    "recognition.gpu_device",
    "recognition.unload_timeout_secs",
    "recognition.selected_language",
    "recognition.spoken_languages",
    "recognition.language_detection",
    "recognition.language_detection_window_secs",
    "recognition.translate_to_english",
    "recognition.chinese_script",
    "recognition.custom_words",
    "recognition.per_model_latency_presets",
    "recognition.per_model_backends",
    // [text]
    "text.remove_fillers",
    "text.insert_method",
    "text.after_insert",
    "text.paste_delay_ms",
    "text.paste_delay_after_ms",
    "text.cleanup_enabled",
    "text.cleanup_endpoint",
    "text.cleanup_model",
    "text.cleanup_prompt",
    "text.cleanup_local_gguf",
    "text.append_markdown_path",
    "text.post_process_provider_id",
    "text.post_process_providers",
    "text.post_process_api_keys",
    "text.post_process_models",
    "text.post_process_prompts",
    "text.post_process_selected_prompt_id",
    // [app]
    "app.overlay_mode",
    "app.overlay_anchor",
    "app.overlay_click_through",
    "app.audio_feedback",
    "app.sound_theme",
    "app.audio_feedback_volume",
    "app.mute_while_recording",
    "app.output_device",
    "app.start_at_login",
    "app.start_hidden",
    "app.history_retention",
    "app.history_retention_days",
    "app.history_limit",
    "app.update_channel",
    "app.update_checks",
    "app.interface_language",
    "app.mcp_enabled",
    "app.mcp_grants.start_recording",
    "app.mcp_grants.stop_recording",
    "app.mcp_grants.get_status",
    "app.mcp_grants.read_history",
    "app.mcp_grants.transcribe_file",
    // [interface]
    "interface.theme",
    "interface.corner_style",
    "interface.scale",
    "interface.colors",
    // [apps]
    "apps",
    // [advanced]
    "advanced.hold_threshold_ms",
    "advanced.streaming_chunk_ms",
    "advanced.save_raw_audio",
    // [overlay_scope]
    "overlay_scope.show_spectrum",
    "overlay_scope.show_wave",
    "overlay_scope.spectrum_style",
    "overlay_scope.spectrum_mirror",
    "overlay_scope.peak_hold",
    "overlay_scope.wave_samples",
    "overlay_scope.wave_taper_samples",
    "overlay_scope.wave_gain_floor",
    "overlay_scope.view_width",
    "overlay_scope.view_height",
    "overlay_scope.show_circular",
    "overlay_scope.circular_bars",
    "overlay_scope.circular_bins",
    "overlay_scope.circular_gain",
    "overlay_scope.circular_floor",
    "overlay_scope.circular_size",
    "overlay_scope.circular_background",
    "overlay_scope.spectrum_scale",
    "overlay_scope.wave_scale",
    "overlay_scope.spectrum_signal_scale",
    "overlay_scope.wave_signal_scale",
    "overlay_scope.circular_signal_scale",
    "overlay_scope.wave_inside_circular",
    "overlay_scope.circular_show_inner",
    // [live_fft]
    "live_fft.source",
    "live_fft.raw_bins",
    "live_fft.scale",
    "live_fft.warp_interpolation",
    "live_fft.warp_aggregation",
    "live_fft.display_max_hz",
    "live_fft.output_bins_mode",
    "live_fft.output_bins",
    "live_fft.warp_blend",
    "live_fft.log_floor_hz",
    "live_fft.window_length_mode",
    "live_fft.window_samples",
    "live_fft.window_ms",
    "live_fft.zero_padding",
    "live_fft.fft_size",
    "live_fft.eq_enabled",
    "live_fft.high_shelf",
    "live_fft.low_shelf",
    "live_fft.high_gain_db",
    "live_fft.high_cutoff_hz",
    "live_fft.low_gain_db",
    "live_fft.low_cutoff_hz",
    "live_fft.eq_q",
    "live_fft.eq_amount",
    "live_fft.window_type",
    "live_fft.kaiser_beta_mode",
    "live_fft.kaiser_beta",
    "live_fft.weighting",
    "live_fft.magnitude_norm",
    "live_fft.loudness_mode",
    "live_fft.db_reference",
    "live_fft.db_range",
    "live_fft.ballistics_enabled",
    "live_fft.ballistics_mode",
    "live_fft.attack",
    "live_fft.release",
    "live_fft.attack_ms",
    "live_fft.release_ms",
    "live_fft.async_analysis",
    "live_fft.update_rate_hz",
    "live_fft.spectral_features",
    "live_fft.show_vad",
    "live_fft.fft_preset",
    "live_fft.multi_fft_layers",
    "live_fft.multi_fft_hop_scaled",
    // [multi_stt]
    "multi_stt.enabled",
    "multi_stt.extra_models",
    "multi_stt.keep_extra_models_loaded",
    "multi_stt.merge_prompt",
    "multi_stt.streaming_first_enabled",
    "multi_stt.streaming_pause_ms",
    "multi_stt.streaming_context_chunks",
    "multi_stt.streaming_multi_enabled",
    "multi_stt.streaming_multi_debug_view",
    // [live_mode]
    "live_mode.output_dir",
    "live_mode.chunk_minutes",
    "live_mode.transcript_format",
    "live_mode.granularity",
    "live_mode.save_audio",
    "live_mode.prefer_silence_boundary",
    // [file_transcription]
    "file_transcription.mode",
    "file_transcription.output_dir",
    "file_transcription.output_format",
    "file_transcription.overwrite_existing",
    "file_transcription.include_subfolders",
    "file_transcription.max_segment_minutes",
    "file_transcription.save_to_history",
    // [recall]
    "recall.output_dir",
    // [llama]
    "llama.server_dir",
    "llama.model_path",
    "llama.draft_model_path",
    "llama.mmproj_path",
    "llama.mmproj_enabled",
    "llama.port",
    "llama.context_size",
    "llama.gpu_layers",
    "llama.threads",
    "llama.flash_attn",
    "llama.reasoning",
    "llama.temperature",
    "llama.top_p",
    "llama.top_k",
    "llama.min_p",
    "llama.spec_draft_n_max",
    "llama.alias",
    "llama.extra_args",
    "llama.custom_args",
    "llama.attn_rot_disable",
    "llama.autostart",
    "llama.start_on_demand",
    "llama.stop_on_exit",
    "llama.backend",
    "llama.channel",
    "llama.include_cudart",
    // [typography]
    "typography.ui",
    "typography.menus",
    "typography.overlay",
    "typography.transcript",
    "typography.mono",
    // [litert]
    "litert.binary_path",
    "litert.model_path",
    "litert.model_repo",
    "litert.model_file",
    "litert.backend",
    "litert.speculative_decoding",
    "litert.port",
    "litert.start_on_demand",
    "litert.stop_on_exit",
    "litert.idle_timeout_secs",
    "litert.max_tokens",
    // [cli_agent]
    "cli_agent.agy_binary",
    "cli_agent.agy_model",
    "cli_agent.agy_effort",
    "cli_agent.agy_timeout_secs",
    "cli_agent.claude_binary",
    "cli_agent.claude_model",
    "cli_agent.claude_effort",
    "cli_agent.claude_timeout_secs",
    // [tts]
    "tts.enabled",
    "tts.model_path",
    "tts.family",
    "tts.voice_id",
    "tts.speed",
    "tts.backend",
    "tts.half_duplex",
    "tts.read_aloud_after_merge",
];

/// Proof that a setting key is actually acted on by production code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingConsumer {
    pub key: &'static str,
    pub file: &'static str,
    pub snippet: &'static str,
}

/// Helper used by `tests/every_setting_acts.rs` to fail CI if any setting has no live consumer.
#[derive(Clone, Debug, Default)]
pub struct SettingUsageRegistry {
    consumers: Vec<SettingConsumer>,
    exempt_record_only: Vec<&'static str>,
}

impl SettingUsageRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        mut self,
        key: &'static str,
        file: &'static str,
        snippet: &'static str,
    ) -> Self {
        self.consumers.push(SettingConsumer { key, file, snippet });
        self
    }

    pub fn register_all(mut self, items: impl IntoIterator<Item = SettingConsumer>) -> Self {
        self.consumers.extend(items);
        self
    }

    /// Marks a key that is intentionally persisted metadata only (not acted on).
    pub fn allow_record_only(mut self, key: &'static str) -> Self {
        self.exempt_record_only.push(key);
        self
    }

    /// Verifies that every key in `ALL_SETTING_KEYS` is accounted for, no key is unknown or
    /// duplicated, and every registered `(file, snippet)` exists under `repo_root`.
    pub fn verify_against_root(&self, repo_root: &Path) -> Result<(), Vec<String>> {
        let known: BTreeSet<&str> = ALL_SETTING_KEYS.iter().copied().collect();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut faults = Vec::new();

        for consumer in &self.consumers {
            if !known.contains(consumer.key) {
                faults.push(format!("{}: no such setting", consumer.key));
            }
            if !seen.insert(consumer.key) {
                faults.push(format!("{}: registered more than once", consumer.key));
            }
            let full_path = repo_root.join(consumer.file);
            match fs::read_to_string(&full_path) {
                Ok(source) => {
                    if !source.contains(consumer.snippet) {
                        faults.push(format!(
                            "{}: `{}` not found in {}",
                            consumer.key, consumer.snippet, consumer.file
                        ));
                    }
                }
                Err(err) => faults.push(format!(
                    "{}: failed to read {} ({err})",
                    consumer.key, consumer.file
                )),
            }
        }

        for key in &self.exempt_record_only {
            if !known.contains(key) {
                faults.push(format!("{key}: exempt key does not exist"));
            }
            if !seen.insert(key) {
                faults.push(format!("{key}: exempt key is already registered"));
            }
        }

        for missing in known.difference(&seen) {
            faults.push(format!("{missing}: no registered consumer"));
        }

        if faults.is_empty() {
            Ok(())
        } else {
            Err(faults)
        }
    }
}

/// Flattens a populated [`Settings`] TOML representation into dotted leaf keys.
pub fn populated_setting_keys() -> BTreeSet<String> {
    let mut s = Settings::default();
    s.input.post_process_hotkey = Some("ctrl+shift+space".into());
    s.input.multi_stt_hotkey = Some("ctrl+alt+space".into());
    s.input.live_mode_hotkey = Some("ctrl+shift+l".into());
    s.input.fix_last_take_hotkey = Some("ctrl+shift+f".into());
    s.input.microphone = Some("Mic".into());
    s.recognition.verifier_model = Some("verifier".into());
    s.recognition.gpu_device = Some("gpu0".into());
    s.recognition
        .per_model_latency_presets
        .insert("model-a".into(), crate::rich::StreamingLatencyPreset::Fast);
    s.recognition
        .per_model_backends
        .insert("model-a".into(), crate::schema::Accelerator::Cpu);
    s.text.cleanup_local_gguf = Some("model.gguf".into());
    s.text.append_markdown_path = Some("notes.md".into());
    s.text.post_process_provider_id = Some("openai".into());
    s.text
        .post_process_providers
        .push(crate::schema::PostProcessProviderConfig::default());
    s.text
        .post_process_api_keys
        .insert("openai".into(), "test".into());
    s.text
        .post_process_models
        .insert("openai".into(), "gpt".into());
    s.text
        .post_process_prompts
        .push(crate::rich::LlmPrompt::default());
    s.text.post_process_selected_prompt_id = Some("p1".into());
    s.app.output_device = Some("Speakers".into());
    s.interface.colors.insert("accent".into(), "#1fe0ff".into());
    s.advanced.streaming_chunk_ms = Some(320);
    s.live_mode.output_dir = Some("live".into());
    s.file_transcription.output_dir = Some("files".into());
    s.recall.output_dir = Some("recall".into());
    s.llama.server_dir = Some("llama".into());
    s.llama.model_path = Some("model.gguf".into());
    s.llama.draft_model_path = Some("draft.gguf".into());
    s.llama.mmproj_path = Some("mmproj.gguf".into());
    s.llama.custom_args = Some("--ctx-size 4096".into());
    s.litert.binary_path = Some("litert-lm".into());
    s.litert.model_path = Some("model.litertlm".into());
    s.cli_agent.agy_binary = Some("agy".into());
    s.cli_agent.claude_binary = Some("claude".into());
    s.tts.model_path = Some("voice.gguf".into());
    s.tts.family = Some("kokoro".into());

    let table: Table = s
        .to_toml()
        .parse()
        .expect("default settings serialize to TOML");
    let mut out = BTreeSet::new();
    for (section, val) in &table {
        let Some(sub) = val.as_table() else { continue };
        for (key, inner) in sub {
            if section == "app" && key == "mcp_grants" {
                if let Some(grants) = inner.as_table() {
                    for grant_key in grants.keys() {
                        out.insert(format!("{section}.{key}.{grant_key}"));
                    }
                }
            } else {
                out.insert(format!("{section}.{key}"));
            }
        }
    }
    out.insert("apps".into());
    out
}
