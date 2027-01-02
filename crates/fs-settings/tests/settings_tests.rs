use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_settings::{
    ALL_SETTING_KEYS, Accelerator, ActivationMode, AfterInsert, AppOverride, ChineseScript,
    CliAgentSettings, CornerStyle, DenoiseMode, FftPreset, FftScale, HistoryRetention,
    InsertMethod, LanguageDetectionMode, LatencyPreset, LiteRtBackend, LiteRtSettings, McpGrants,
    OverlayAnchor, OverlayMode, OverlayScopeStyle, SettingUsageRegistry, Settings, SoundTheme,
    StreamingLatencyPreset, Theme, TtsSettings, UpdateChannel, audit,
    default_multi_stt_merge_prompt, import_v11_json, load, migrate_legacy_file, parse_toml, save,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fs-settings-{label}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn defaults_match_locked_spec() {
    let s = Settings::default();
    assert_eq!(s.input.hotkey, "ctrl+space");
    assert_eq!(s.input.activation, ActivationMode::Both);
    assert_eq!(s.input.cancel_hotkey, "escape");
    assert_eq!(s.input.microphone, None);
    assert_eq!(s.input.denoise, DenoiseMode::Off);
    assert!((s.input.vad_threshold - 0.35).abs() < f32::EPSILON);
    assert!(!s.input.pre_roll_enabled);

    assert_eq!(s.recognition.verifier_model, None);
    assert_eq!(s.recognition.latency_preset, LatencyPreset::Balanced);
    assert_eq!(s.recognition.accelerator, Accelerator::Auto);
    assert_eq!(s.recognition.unload_timeout_secs, Some(300));
    assert_eq!(s.recognition.chinese_script, ChineseScript::Off);

    assert!(s.text.remove_fillers);
    assert_eq!(s.text.insert_method, InsertMethod::PasteRestore);
    assert_eq!(s.text.after_insert, AfterInsert::Nothing);
    assert!(!s.text.cleanup_enabled);

    assert_eq!(s.app.overlay_mode, OverlayMode::Live);
    assert_eq!(s.app.overlay_anchor, OverlayAnchor::Bottom);
    assert_eq!(s.app.history_retention_days, 90);
    assert_eq!(s.app.update_channel, UpdateChannel::Stable);
    assert!(s.app.update_checks);
    assert_eq!(s.app.interface_language, "en");
    assert!(!s.app.mcp_enabled);
    assert_eq!(
        s.app.mcp_grants,
        McpGrants {
            start_recording: false,
            stop_recording: false,
            get_status: false,
            read_history: false,
            transcribe_file: false,
        }
    );

    assert_eq!(s.interface.theme, Theme::Dark);
    assert_eq!(s.interface.corner_style, CornerStyle::Square);
    assert!((s.interface.scale - 1.0).abs() < f32::EPSILON);
    assert_eq!(s.advanced.hold_threshold_ms, 300);
    assert_eq!(s.advanced.streaming_chunk_ms, None);
    assert!(!s.advanced.save_raw_audio);
}

#[test]
fn unknown_keys_and_sections_survive_save() {
    let raw = r#"
top_level_future = "keep-me"

[input]
hotkey = "alt+space"
future_input_flag = true

[app]
overlay_mode = "pill"
future_note = 42

[apps."Code.exe"]
cleanup_enabled = false
future_app_rule = "preserve"

[future_section]
nested = [1, 2, 3]
"#;

    let res = parse_toml(raw);
    assert!(res.warnings.is_empty(), "{:?}", res.warnings);
    assert!(!res.was_corrupt);

    let mut settings = res.settings;
    assert_eq!(settings.input.hotkey, "alt+space");
    assert_eq!(settings.app.overlay_mode, OverlayMode::Pill);

    settings.input.hotkey = "ctrl+shift+space".into();
    settings.recognition.custom_words = vec!["GPUI".into()];

    let saved = settings.to_toml();
    assert!(saved.contains("top_level_future = \"keep-me\""), "{saved}");
    assert!(saved.contains("future_input_flag = true"), "{saved}");
    assert!(saved.contains("future_note = 42"), "{saved}");
    assert!(saved.contains("future_app_rule = \"preserve\""), "{saved}");
    assert!(saved.contains("[future_section]"), "{saved}");
    assert!(saved.contains("hotkey = \"ctrl+shift+space\""), "{saved}");

    let reparsed = parse_toml(&saved);
    assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
    assert_eq!(reparsed.settings, settings);
}

#[test]
fn invalid_fields_and_bad_hex_colors_warn_and_fall_back() {
    let raw = r##"
[input]
hotkey = 123
activation = "telepathy"
vad_threshold = 9.9
pre_roll_enabled = "yes"

[recognition]
accelerator = "quantum"
unload_timeout_secs = -5
spoken_languages = ["en", 7]

[app]
overlay_anchor = "middle"
history_retention_days = -10
mcp_grants = "all"

[interface]
scale = 5.0

[interface.colors]
accent = "cyan"
unknown_slot = "#1fe0ff"
ground = "#000000"

[apps."Code.exe"]
cleanup_enabled = "nope"
after_insert = "space"

[advanced]
hold_threshold_ms = 10
streaming_chunk_ms = 99999
"##;

    let res = parse_toml(raw);
    assert!(!res.was_corrupt);
    assert!(res.warnings.len() >= 14, "warnings: {:?}", res.warnings);

    let s = res.settings;
    assert_eq!(s.input, Settings::default().input);
    assert_eq!(s.recognition, Settings::default().recognition);
    assert_eq!(s.app, Settings::default().app);
    assert!((s.interface.scale - 1.0).abs() < f32::EPSILON);
    assert_eq!(s.interface.colors.len(), 1);
    assert_eq!(s.interface.colors["ground"], "#000000");

    // Valid sibling override in [apps."Code.exe"] survives bad cleanup_enabled.
    let code = s.apps.get("Code.exe").expect("Code.exe rule kept");
    assert_eq!(code.cleanup_enabled, None);
    assert_eq!(code.after_insert, Some(AfterInsert::Space));
    assert_eq!(s.advanced, Settings::default().advanced);
}

#[test]
fn per_app_overrides_resolve_exact_and_case_insensitive() {
    let mut settings = Settings::default();
    settings.text.remove_fillers = true;
    settings.text.insert_method = InsertMethod::PasteRestore;
    settings.text.after_insert = AfterInsert::Space;
    settings.text.cleanup_enabled = true;

    settings.apps.insert(
        "Code.exe".into(),
        AppOverride {
            cleanup_enabled: Some(false),
            after_insert: Some(AfterInsert::Nothing),
            insert_method: None,
            remove_fillers: Some(false),
        },
    );

    let exact = settings.resolve_text_for_app(Some("Code.exe"));
    assert!(!exact.cleanup_enabled);
    assert_eq!(exact.after_insert, AfterInsert::Nothing);
    assert_eq!(exact.insert_method, InsertMethod::PasteRestore);
    assert!(!exact.remove_fillers);

    let ci = settings.resolve_text_for_app(Some("code.exe"));
    assert_eq!(ci, exact);

    let other = settings.resolve_text_for_app(Some("notepad.exe"));
    assert!(other.cleanup_enabled);
    assert_eq!(other.after_insert, AfterInsert::Space);
    assert!(other.remove_fillers);
}

#[test]
fn overlay_anchor_round_trips_and_accepts_compact_table() {
    let mut s = Settings::default();
    for anchor in [
        OverlayAnchor::Top,
        OverlayAnchor::Bottom,
        OverlayAnchor::Custom { x: -240, y: 48 },
    ] {
        s.app.overlay_anchor = anchor;
        let reparsed = parse_toml(&s.to_toml());
        assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
        assert_eq!(reparsed.settings.app.overlay_anchor, anchor);
    }

    let compact = parse_toml("[app]\noverlay_anchor = { x = 12, y = -30 }\n");
    assert!(compact.warnings.is_empty(), "{:?}", compact.warnings);
    assert_eq!(
        compact.settings.app.overlay_anchor,
        OverlayAnchor::Custom { x: 12, y: -30 }
    );
}

#[test]
fn atomic_save_and_corrupt_backup_on_malformed_file() {
    let dir = unique_temp_dir("corrupt");
    let path = dir.join("config.toml");

    // Missing file returns clean defaults.
    let missing = load(&path);
    assert!(missing.warnings.is_empty());
    assert!(!missing.was_corrupt);

    // Malformed TOML triggers .corrupt.<ts> backup and returns defaults.
    let bad = "this is not valid toml [[[[";
    fs::write(&path, bad).unwrap();
    let corrupt = load(&path);
    assert!(corrupt.was_corrupt);
    assert!(!corrupt.warnings.is_empty());

    let backups: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("config.toml.corrupt."))
        .collect();
    assert_eq!(backups.len(), 1, "backups: {backups:?}");
    assert_eq!(fs::read_to_string(dir.join(&backups[0])).unwrap(), bad);

    // Atomic save writes cleanly and leaves no .tmp file behind.
    let mut s = Settings::default();
    s.recognition.model = "whisper-large-v3-turbo".into();
    save(&path, &s).unwrap();
    assert!(!dir.join("config.toml.tmp").exists());
    let loaded = load(&path);
    assert!(!loaded.was_corrupt);
    assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
    assert_eq!(loaded.settings.recognition.model, "whisper-large-v3-turbo");

    // Non-UTF-8 bytes also back up safely.
    let raw_bytes = b"\xff\xfe\x00\x01broken";
    fs::write(&path, raw_bytes).unwrap();
    let utf8_bad = load(&path);
    assert!(utf8_bad.was_corrupt);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_v11_migration_wrapped_and_preserves_backup() {
    let dir = unique_temp_dir("migrate-v11");
    let legacy = dir.join("settings_store.json");
    let config = dir.join("config.toml");

    let fixture = r##"{
        "settings": {
            "settings_schema_version": 11,
            "bindings": {
                "transcribe": {
                    "id": "transcribe",
                    "name": "Transcribe",
                    "description": "d",
                    "default_binding": "ctrl+space",
                    "current_binding": ""
                },
                "cancel": {
                    "id": "cancel",
                    "name": "Cancel",
                    "description": "d",
                    "default_binding": "escape",
                    "current_binding": "ctrl+escape"
                }
            },
            "keyboard_implementation": "handy_keys",
            "shortcut_activation": "push_to_talk",
            "hold_threshold_ms": 420,
            "selected_microphone": "Shure MV7",
            "denoise_enabled": true,
            "vad_threshold_earshot": 0.45,
            "selected_model": "davidxifeng/Confucius4-R2T2-gguf/r2t2-q4_k_m.gguf",
            "transcribe_accelerator": "gpu",
            "per_model_backends": {
                "davidxifeng/Confucius4-R2T2-gguf/r2t2-q4_k_m.gguf": "cuda"
            },
            "transcribe_gpu_device": 0,
            "model_unload_timeout": "min10",
            "spoken_languages": ["en", " zh-Hant ", "auto", "EN", "zh"],
            "translate_to_english": true,
            "chinese_script": "traditional",
            "custom_words": [" GPUI ", "", "FreeSpeech"],
            "filler_word_removal_enabled": false,
            "paste_method": "ctrl_v",
            "clipboard_handling": "copy_to_clipboard",
            "append_trailing_space": true,
            "post_process_enabled": true,
            "post_process_provider_id": "custom",
            "post_process_providers": [
                { "id": "custom", "base_url": "http://127.0.0.1:18080/v1" }
            ],
            "post_process_models": { "custom": "gemma-4-e2b" },
            "post_process_selected_prompt_id": "p1",
            "post_process_prompts": [
                { "id": "p1", "name": "Clean", "prompt": "Clean transcript." }
            ],
            "llama": { "model_path": "C:/models/gemma.gguf" },
            "overlay_position": "none",
            "audio_feedback": true,
            "mute_while_recording": true,
            "autostart_enabled": true,
            "start_hidden": true,
            "recording_retention_period": "weeks2",
            "update_channel": "nightly",
            "update_checks_enabled": false,
            "app_language": "fr",
            "theme": "light",
            "ui_scale": 1.25,
            "custom_accent_color": "#1fe0ff",
            "native_streaming_chunk_ms": {
                "davidxifeng/Confucius4-R2T2-gguf/r2t2-q4_k_m.gguf": 240
            },
            "save_raw_audio": true,
            "live_fft": { "fft_size": 32768, "scale": "mel", "show_vad": true },
            "overlay_scope": { "show_circular": true, "circular_bins": 96, "spectrum_style": "bars" },
            "live_mode": { "chunk_minutes": 15, "granularity": "word" },
            "file_transcription": { "mode": "multi_stt", "max_segment_minutes": 20, "save_to_history": true },
            "recall": { "output_dir": "D:/vault" },
            "typography": { "ui": "Inter", "mono": "JetBrains Mono" },
            "multi_stt_enabled": true,
            "multi_stt_keep_extra_models_loaded": false,
            "multi_stt_extra_models": [
                { "model_id": "m2", "language": "fr", "translate": true, "latency_preset": "fastest", "chunk_ms": 160 }
            ],
            "multi_stt_streaming_first_enabled": true,
            "multi_stt_streaming_pause_ms": 900,
            "multi_stt_streaming_context_chunks": 2,
            "multi_stt_streaming_multi_enabled": true,
            "multi_stt_streaming_multi_debug_view": true,
            "multi_stt_performance_mode_enabled": true,
            "custom_filler_words": ["basically"],
            "experimental_enabled": true,
            "whats_new_last_seen_version": "0.11.0",
            "log_level": 2,
            "clamshell_microphone": "Built-in"
        }
    }"##;

    fs::write(&legacy, fixture).unwrap();
    let report = migrate_legacy_file(&legacy, &config)
        .unwrap()
        .expect("migration should run");

    assert!(
        legacy.exists(),
        "legacy settings_store.json must never be deleted"
    );
    assert_eq!(report.backup_path, dir.join("settings_store.json.v10.bak"));
    assert_eq!(fs::read_to_string(&report.backup_path).unwrap(), fixture);

    for dropped in [
        "settings_schema_version",
        "multi_stt_performance_mode_enabled",
        "custom_filler_words",
        "experimental_enabled",
        "whats_new_last_seen_version",
        "log_level",
        "clamshell_microphone",
    ] {
        assert!(
            report.ignored_keys.iter().any(|k| k == dropped),
            "expected {dropped} in {:?}",
            report.ignored_keys
        );
    }
    for kept in [
        "live_fft",
        "overlay_scope",
        "live_mode",
        "file_transcription",
        "recall",
        "typography",
        "multi_stt_streaming_first_enabled",
    ] {
        assert!(
            !report.ignored_keys.iter().any(|k| k == kept),
            "rich setting {kept} must not be dropped"
        );
    }

    let loaded = load(&config);
    assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
    let s = loaded.settings;

    // Intentionally empty current_binding must stay empty (never fall back to default_binding).
    assert_eq!(s.input.hotkey, "");
    assert_eq!(s.input.cancel_hotkey, "ctrl+escape");
    assert_eq!(s.input.activation, ActivationMode::Hold);
    assert_eq!(s.input.microphone.as_deref(), Some("Shure MV7"));
    assert_eq!(s.input.denoise, DenoiseMode::Standard);
    assert!((s.input.vad_threshold - 0.45).abs() < 1e-5);

    assert_eq!(
        s.recognition.model,
        "davidxifeng/Confucius4-R2T2-gguf/r2t2-q4_k_m.gguf"
    );
    assert_eq!(s.recognition.accelerator, Accelerator::Cuda);
    assert_eq!(s.recognition.gpu_device, None);
    assert_eq!(s.recognition.unload_timeout_secs, Some(600));
    assert_eq!(s.recognition.spoken_languages, vec!["en", "zh"]);
    assert!(s.recognition.translate_to_english);
    assert_eq!(s.recognition.chinese_script, ChineseScript::TraditionalTw);
    assert_eq!(s.recognition.custom_words, vec!["GPUI", "FreeSpeech"]);

    assert!(!s.text.remove_fillers);
    assert_eq!(s.text.insert_method, InsertMethod::PasteKeep);
    assert_eq!(s.text.after_insert, AfterInsert::Space);
    // Legacy post_process_enabled = true never turns on cleanup of plain dictation.
    assert!(!s.text.cleanup_enabled);
    assert_eq!(s.text.cleanup_endpoint, "http://127.0.0.1:18080/v1");
    assert_eq!(s.text.post_process_prompts.len(), 1);
    assert_eq!(
        s.recognition.per_model_backends[&s.recognition.model],
        Accelerator::Cuda
    );
    assert_eq!(s.text.cleanup_model, "gemma-4-e2b");
    assert_eq!(s.text.cleanup_prompt, "Clean transcript.");
    assert_eq!(
        s.text.cleanup_local_gguf.as_deref(),
        Some("C:/models/gemma.gguf")
    );

    assert_eq!(s.app.overlay_mode, OverlayMode::Off);
    assert_eq!(s.app.overlay_anchor, OverlayAnchor::Bottom);
    assert!(s.app.audio_feedback);
    assert!(s.app.mute_while_recording);
    assert!(s.app.start_at_login);
    assert!(s.app.start_hidden);
    assert_eq!(s.app.history_retention, HistoryRetention::Weeks2);
    assert_eq!(s.app.history_retention_days, 14);
    assert_eq!(s.app.update_channel, UpdateChannel::Nightly);
    assert!(!s.app.update_checks);
    assert_eq!(s.app.interface_language, "fr");

    assert_eq!(s.interface.theme, Theme::Light);
    assert!((s.interface.scale - 1.25).abs() < 1e-5);
    assert_eq!(s.interface.colors["accent"], "#1fe0ff");

    assert_eq!(s.advanced.hold_threshold_ms, 420);
    assert_eq!(s.advanced.streaming_chunk_ms, Some(240));
    assert!(s.advanced.save_raw_audio);

    assert_eq!(s.live_fft.fft_size, 32768);
    assert_eq!(s.live_fft.scale, FftScale::Mel);
    assert!(s.live_fft.show_vad);
    assert!(s.overlay_scope.show_circular);
    assert_eq!(s.overlay_scope.circular_bins, 96);
    assert_eq!(s.overlay_scope.spectrum_style, OverlayScopeStyle::Bars);
    assert_eq!(s.live_mode.chunk_minutes, 15);
    assert_eq!(s.file_transcription.max_segment_minutes, 20);
    assert!(s.file_transcription.save_to_history);
    assert_eq!(s.recall.output_dir.as_deref(), Some("D:/vault"));
    assert_eq!(s.typography.ui, "Inter");
    assert_eq!(s.typography.mono, "JetBrains Mono");
    assert!(s.multi_stt.enabled);
    assert!(!s.multi_stt.keep_extra_models_loaded);
    assert_eq!(s.multi_stt.extra_models.len(), 1);
    assert_eq!(
        s.multi_stt.extra_models[0].latency_preset,
        Some(StreamingLatencyPreset::Fastest)
    );
    assert!(s.multi_stt.streaming_first_enabled);
    assert_eq!(s.multi_stt.streaming_pause_ms, 900);
    assert_eq!(s.multi_stt.streaming_context_chunks, 2);
    assert!(s.multi_stt.streaming_multi_enabled);
    assert!(s.multi_stt.streaming_multi_debug_view);

    // Second run is a no-op once config.toml exists.
    assert!(migrate_legacy_file(&legacy, &config).unwrap().is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_stt_default_prompt_is_neutral_and_clearing_persists() {
    let prompt = default_multi_stt_merge_prompt();
    assert!(!prompt.prompt.contains("WORST SCORE"));
    assert!(!prompt.prompt.contains("TRUST LAST"));
    assert!(!prompt.prompt.contains("TRUST 1ST"));
    assert!(prompt.prompt.contains("${output1}"));
    assert!(prompt.prompt.contains("${output2}"));

    let mut s = Settings::default();
    assert!(s.multi_stt.merge_prompt.is_some());
    s.multi_stt.merge_prompt = None;
    let reparsed = parse_toml(&s.to_toml());
    assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
    assert_eq!(reparsed.settings.multi_stt.merge_prompt, None);
}

#[test]
fn rich_sections_preserve_unknown_keys_and_salvage_bad_fields() {
    let raw = r#"
[live_fft]
fft_size = 9999
update_rate_hz = 45
future_fft_knob = "keep"

[overlay_scope]
circular_bins = 128
spectrum_style = "invalid_style"
future_scope_knob = true

[llama]
port = 80
backend = "cuda-13.5"
future_llama_knob = 7
"#;

    let res = parse_toml(raw);
    assert!(
        res.warnings
            .iter()
            .any(|w| w.contains("overlay_scope.spectrum_style")),
        "{:?}",
        res.warnings
    );
    let mut s = res.settings;
    // Normalized bounds applied after parse.
    assert_eq!(s.live_fft.fft_size, 16_384);
    assert_eq!(s.live_fft.update_rate_hz, 45);
    assert_eq!(s.overlay_scope.circular_bins, 128);
    assert_eq!(s.overlay_scope.spectrum_style, OverlayScopeStyle::Area);
    assert_eq!(s.llama.port, 18080);
    assert_eq!(s.llama.backend, "cuda-13.5");

    s.llama.model_path = Some("C:/models/a.gguf".into());
    let saved = s.to_toml();
    assert!(saved.contains("future_fft_knob = \"keep\""), "{saved}");
    assert!(saved.contains("future_scope_knob = true"), "{saved}");
    assert!(saved.contains("future_llama_knob = 7"), "{saved}");

    // Clearing optional llama path removes it from TOML.
    s.llama.model_path = None;
    let cleared = s.to_toml();
    assert!(!cleared.contains("model_path"), "{cleared}");
}

#[test]
fn legacy_flat_multi_stt_slots_and_cuda_label_migrate() {
    let raw = r#"{
        "multi_stt_model_3": "model-three",
        "multi_stt_language_model_3": "de",
        "multi_stt_translate_model_4": true,
        "llama": { "backend": "cuda-12.4" },
        "typography": { "ui": "inherit" }
    }"#;
    let (s, ignored) = import_v11_json(raw).unwrap();
    assert!(ignored.is_empty());
    assert_eq!(s.multi_stt.extra_models.len(), 3);
    assert_eq!(s.multi_stt.extra_models[0].model_id, None);
    assert_eq!(
        s.multi_stt.extra_models[1].model_id.as_deref(),
        Some("model-three")
    );
    assert_eq!(s.multi_stt.extra_models[1].language.as_deref(), Some("de"));
    assert!(s.multi_stt.extra_models[2].translate);
    assert_eq!(s.llama.backend, "cuda");
    assert_eq!(s.typography.ui, "Libron");
}

#[test]
fn review_fixes_retention_timeouts_insert_methods_delete_and_read_failed() {
    // 1. Never / PreserveLimit retention + history_limit preserved on v11 import.
    let (never, _) = import_v11_json(
        r#"{ "recording_retention_period": "never", "history_limit": 2500, "paste_method": "none" }"#,
    )
    .unwrap();
    assert_eq!(never.app.history_retention, HistoryRetention::Never);
    assert_eq!(never.app.history_limit, 2500);
    assert_eq!(never.text.insert_method, InsertMethod::None);

    let (limit, _) = import_v11_json(
        r#"{ "recording_retention_period": "preserve_limit", "paste_method": "direct_streaming", "language_detection": "always", "language_detection_window_secs": 8, "mic_idle_infinite": true, "vad_enabled": false, "denoise_strength": 0.6, "paste_delay_ms": 95, "selected_output_device": "DAC", "post_process_api_keys": { "openai": "sk-test" } }"#,
    )
    .unwrap();
    assert_eq!(limit.app.history_retention, HistoryRetention::PreserveLimit);
    assert_eq!(limit.text.insert_method, InsertMethod::DirectStreaming);
    assert_eq!(
        limit.recognition.language_detection,
        LanguageDetectionMode::Always
    );
    assert_eq!(limit.recognition.language_detection_window_secs, 8);
    assert_eq!(limit.input.mic_idle_timeout_secs, None);
    assert!(!limit.input.vad_enabled);
    assert!((limit.input.denoise_strength - 0.6).abs() < 1e-5);
    assert_eq!(limit.text.paste_delay_ms, 95);
    assert_eq!(limit.app.output_device.as_deref(), Some("DAC"));
    assert_eq!(limit.text.post_process_api_keys["openai"], "sk-test");

    // 2. unload_timeout_secs = None persists as -1 and reloads as None (not Some(300)).
    let mut s = Settings::default();
    s.recognition.unload_timeout_secs = None;
    s.input.mic_idle_timeout_secs = None;
    s.live_fft.fft_preset = FftPreset::Analysis;
    s.live_fft.multi_fft_layers = 4;
    s.live_fft.multi_fft_hop_scaled = false;
    let toml_text = s.to_toml();
    assert!(
        toml_text.contains("unload_timeout_secs = -1"),
        "{toml_text}"
    );
    assert!(
        toml_text.contains("mic_idle_timeout_secs = -1"),
        "{toml_text}"
    );
    let reparsed = parse_toml(&toml_text);
    assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
    assert_eq!(reparsed.settings.recognition.unload_timeout_secs, None);
    assert_eq!(reparsed.settings.input.mic_idle_timeout_secs, None);
    assert_eq!(reparsed.settings.live_fft.fft_preset, FftPreset::Analysis);
    assert_eq!(reparsed.settings.live_fft.multi_fft_layers, 4);
    assert!(!reparsed.settings.live_fft.multi_fft_hop_scaled);

    // 3. Deleted [apps] rule does not resurrect; unknown [interface.colors] key survives.
    let raw = r##"
[interface.colors]
accent = "#1fe0ff"
future_tint = "#abcdef"

[apps."Keep.exe"]
cleanup_enabled = false
future_keep = 1

[apps."Remove.exe"]
cleanup_enabled = true
"##;
    let mut loaded = parse_toml(raw).settings;
    loaded.apps.remove("Remove.exe");
    loaded.interface.colors.remove("accent");
    let saved = loaded.to_toml();
    assert!(!saved.contains("Remove.exe"), "{saved}");
    assert!(saved.contains("Keep.exe"), "{saved}");
    assert!(saved.contains("future_keep = 1"), "{saved}");
    assert!(saved.contains("future_tint = \"#abcdef\""), "{saved}");
    assert!(!saved.contains("accent ="), "{saved}");

    // 4. Invalid Multi-STT slot preserves ${outputN} positional indexing.
    let (ms, _) = import_v11_json(
        r#"{ "multi_stt_extra_models": [ "bad-slot", { "model_id": "slot-3-model" } ] }"#,
    )
    .unwrap();
    assert_eq!(ms.multi_stt.extra_models.len(), 2);
    assert_eq!(ms.multi_stt.extra_models[0].model_id, None);
    assert_eq!(
        ms.multi_stt.extra_models[1].model_id.as_deref(),
        Some("slot-3-model")
    );

    // 5. Transient I/O read failure sets read_failed = true and was_corrupt = false.
    let dir = unique_temp_dir("read-failed");
    let res = load(&dir); // directory path fails fs::read with EISDIR / AccessDenied
    assert!(res.read_failed);
    assert!(!res.was_corrupt);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn flat_root_v11_json_and_legacy_language_script_migrate() {
    let flat = r#"{
        "selected_model": "sense-voice",
        "selected_language": "zh-Hans",
        "overlay_position": "top",
        "push_to_talk": false,
        "transcribe_gpu_device": "cuda:0",
        "custom_words": ["Rust"]
    }"#;

    let (s, ignored) = import_v11_json(flat).unwrap();
    assert!(ignored.is_empty());
    assert_eq!(s.recognition.model, "sense-voice");
    assert_eq!(s.recognition.chinese_script, ChineseScript::Simplified);
    assert_eq!(s.recognition.gpu_device.as_deref(), Some("cuda:0"));
    assert_eq!(s.recognition.custom_words, vec!["Rust"]);
    assert_eq!(s.app.overlay_mode, OverlayMode::Live);
    assert_eq!(s.app.overlay_anchor, OverlayAnchor::Top);
    assert_eq!(s.input.activation, ActivationMode::Toggle);
}

#[test]
fn default_providers_and_prompts_are_offered_but_not_selected() {
    let s = Settings::default();
    let ids: Vec<&str> = s
        .text
        .post_process_providers
        .iter()
        .map(|p| p.id.as_str())
        .collect();
    assert_eq!(
        ids,
        [
            "openai",
            "anthropic",
            "openrouter",
            "ollama",
            "local_llama",
            "local_litert",
            "cli_agy",
            "cli_claude",
        ]
    );
    let names: Vec<&str> = s
        .text
        .post_process_prompts
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(names, ["Clean & Punctuate", "Concise Email"]);
    assert_eq!(s.text.post_process_provider_id, None);
    assert_eq!(s.text.post_process_selected_prompt_id, None);

    // A [text] table without the lists gets the defaults; emptied lists stay empty.
    let partial = parse_toml("[text]\nremove_fillers = false\n").settings;
    assert_eq!(partial.text.post_process_providers.len(), 8);
    assert_eq!(partial.text.post_process_prompts.len(), 2);

    let mut cleared = Settings::default();
    cleared.text.post_process_providers.clear();
    cleared.text.post_process_prompts.clear();
    let reparsed = parse_toml(&cleared.to_toml());
    assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
    assert!(reparsed.settings.text.post_process_providers.is_empty());
    assert!(reparsed.settings.text.post_process_prompts.is_empty());
}

#[test]
fn migration_gates_post_process_hotkey_and_merges_providers_by_id() {
    let legacy = |enabled: bool| {
        format!(
            r#"{{
                "post_process_enabled": {enabled},
                "bindings": {{
                    "transcribe_with_post_process": {{ "current_binding": "ctrl+shift+space" }}
                }},
                "post_process_providers": [
                    {{ "id": "openai", "base_url": "https://proxy.example/v1" }},
                    {{ "id": "groq", "base_url": "https://api.groq.com/openai/v1" }}
                ],
                "update_channel": "weekly",
                "sound_theme": "pop",
                "audio_feedback_volume": 0.8
            }}"#
        )
    };

    let (off, _) = import_v11_json(&legacy(false)).unwrap();
    assert_eq!(off.input.post_process_hotkey, None);
    assert!(!off.text.cleanup_enabled);

    let (on, _) = import_v11_json(&legacy(true)).unwrap();
    assert_eq!(
        on.input.post_process_hotkey.as_deref(),
        Some("ctrl+shift+space")
    );
    assert!(!on.text.cleanup_enabled);

    let openai: Vec<_> = on
        .text
        .post_process_providers
        .iter()
        .filter(|p| p.id == "openai")
        .collect();
    assert_eq!(openai.len(), 1);
    assert_eq!(openai[0].base_url, "https://proxy.example/v1");
    assert_eq!(on.text.post_process_providers.len(), 9);
    assert_eq!(on.app.update_channel, UpdateChannel::Weekly);
    assert_eq!(on.app.sound_theme, SoundTheme::Pop);
    assert!((on.app.audio_feedback_volume - 0.8).abs() < 1e-5);
}

#[test]
fn new_edition_settings_default_round_trip_and_normalize() {
    let d = Settings::default();
    assert_eq!(d.litert.port, 18081);
    assert_eq!(d.litert.backend, LiteRtBackend::Auto);
    assert!(d.litert.speculative_decoding);
    assert_eq!(d.litert.idle_timeout_secs, 600);
    assert_eq!(d.cli_agent.agy_model, "gemini-4-neon-medium");
    assert_eq!(d.cli_agent.claude_model, "claude-sonnet-5-6");
    assert!(d.tts.half_duplex);
    assert!(!d.tts.enabled);
    assert_eq!(d.app.sound_theme, SoundTheme::Marimba);
    assert!((d.app.audio_feedback_volume - 0.6).abs() < f32::EPSILON);
    assert_eq!(d.input.vad_prefill_ms, 450);
    assert_eq!(d.input.vad_hang_ms, 1650);

    let mut s = Settings::default();
    s.input.live_mode_hotkey = Some("ctrl+shift+l".into());
    s.input.fix_last_take_hotkey = Some("ctrl+shift+f".into());
    s.input.vad_prefill_ms = 300;
    s.input.vad_hang_ms = 900;
    s.recognition
        .per_model_backends
        .insert("org/model.gguf".into(), Accelerator::Vulkan);
    s.app.update_channel = UpdateChannel::Weekly;
    s.app.sound_theme = SoundTheme::Custom;
    s.app.audio_feedback_volume = 0.25;
    s.litert = LiteRtSettings {
        binary_path: Some("C:/litert/lit.exe".into()),
        backend: LiteRtBackend::TensorRtRtx,
        ..LiteRtSettings::default()
    };
    s.cli_agent = CliAgentSettings {
        claude_binary: Some("claude".into()),
        agy_timeout_secs: 90,
        ..CliAgentSettings::default()
    };
    s.tts = TtsSettings {
        enabled: true,
        family: Some("kokoro".into()),
        speed: 1.5,
        backend: Accelerator::Cuda,
        ..TtsSettings::default()
    };
    let saved = s.to_toml();
    assert!(saved.contains("update_channel = \"weekly\""), "{saved}");
    assert!(saved.contains("backend = \"tensorrt_rtx\""), "{saved}");
    let reparsed = parse_toml(&saved);
    assert!(reparsed.warnings.is_empty(), "{:?}", reparsed.warnings);
    assert_eq!(reparsed.settings, s);

    // Clearing an optional path removes it; unknown keys and backends survive.
    let raw = r#"
[recognition.per_model_backends]
"known-model" = "cpu"
"future-model" = "quantum"

[litert]
binary_path = "old.exe"
port = 5
future_knob = 1

[tts]
speed = 9.0

[app]
audio_feedback_volume = 4.0
"#;
    let mut loaded = parse_toml(raw).settings;
    assert_eq!(loaded.litert.port, 18081);
    assert!((loaded.tts.speed - 2.0).abs() < f32::EPSILON);
    assert!((loaded.app.audio_feedback_volume - 1.0).abs() < f32::EPSILON);
    assert_eq!(loaded.recognition.per_model_backends.len(), 1);
    loaded.litert.binary_path = None;
    loaded.recognition.per_model_backends.clear();
    let saved = loaded.to_toml();
    assert!(!saved.contains("old.exe"), "{saved}");
    assert!(saved.contains("future_knob = 1"), "{saved}");
    assert!(saved.contains("quantum"), "{saved}");
    assert!(!saved.contains("known-model"), "{saved}");
}

#[test]
fn audit_keys_match_serialized_schema_and_registry_catches_faults() {
    let declared: BTreeSet<String> = ALL_SETTING_KEYS.iter().map(|k| (*k).to_owned()).collect();
    assert_eq!(
        declared.len(),
        ALL_SETTING_KEYS.len(),
        "duplicate entry in ALL_SETTING_KEYS"
    );
    let populated = audit::populated_setting_keys();
    assert_eq!(declared, populated);

    let dir = unique_temp_dir("audit");
    fs::write(dir.join("consumer.rs"), "let _ = settings.input.hotkey;").unwrap();

    let mut registry = SettingUsageRegistry::new()
        .register("input.hotkey", "consumer.rs", "settings.input.hotkey")
        .register("input.hotkey", "consumer.rs", "settings.input.hotkey")
        .register("bogus.key", "consumer.rs", "missing");
    for key in ALL_SETTING_KEYS {
        if *key != "input.hotkey" && *key != "input.activation" {
            registry = registry.allow_record_only(key);
        }
    }

    let faults = registry.verify_against_root(&dir).unwrap_err();
    assert!(
        faults
            .iter()
            .any(|f| f.contains("registered more than once")),
        "{faults:?}"
    );
    assert!(
        faults
            .iter()
            .any(|f| f.contains("bogus.key: no such setting")),
        "{faults:?}"
    );
    assert!(
        faults
            .iter()
            .any(|f| f.contains("input.activation: no registered consumer")),
        "{faults:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}
