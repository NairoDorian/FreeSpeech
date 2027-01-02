//! Tests of the shell: the rules that need no window first, then headless window tests.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use fs_audio::{FftFrame, ScopeFrame, TripleBuffer};
use fs_core::{
    FailureRecord, LatencyReceipt, Notice, NoticeSeverity, NoticeSource, SecretText,
    TranscriptToken, identity,
};
use fs_settings::{
    ActivationMode, AfterInsert, DenoiseMode, InsertMethod, MAX_VAD_THRESHOLD, MIN_UI_SCALE,
    MULTI_STT_MAX_EXTRA_MODELS, MultiSttExtraModel, Settings, Theme, UpdateChannel,
};
use fs_store::{
    DurationMetricSummary, HistoryEntry, MIN_PASSPHRASE_LEN, ModelBackendStats, ModelInfo,
    ModelSource, MultiSttCandidate, RecallEncryptionStatus, RecallNoteMeta, StatisticsRange,
    StatisticsSummary,
};
use gpui_kit::base::Root;
use gpui_kit::{
    App, AppContext as _, Context, Entity, Modifiers, TestAppContext, VisualTestContext, Window,
    point, px, size,
};
use log::Level;

use super::command_palette::palette_entries;
use super::log_console::ConsoleState;
use super::status_bar::{real_time_factor, receipt_strip};
use super::ws_models::model_matches;
use super::ws_statistics::bar_areas;
use super::ws_system::{diagnostics_report, upstream_name, upstream_watch_url};
use super::ws_transcribe::differing_words;
use super::{
    CommandSink, DayBucket, FileJob, HotkeySlot, McpVerb, ModelsTab, OpenNote, PaletteAction,
    ReleaseChannel, SettingChange, ShellCommand, ShellReaders, ShellSnapshot, StatusPopover,
    TranscribeTab, UltimateShellView, UpdateState, VisualsTab, WorkspaceId, filter_entries,
    format_duration, fuzzy_score, learned_words, parse_flight_log, parse_list,
};
use crate::overlay_scope::Area;
use crate::{share_fft_reader, share_scope_reader};

/* ───────────────────────── Fixtures ───────────────────────── */

const FLIGHT_LOG: &str = "2027-01-02 10:00:00 TRACE fs_audio: frame
2027-01-02 10:00:01 DEBUG fs_engine: decode
2027-01-02 10:00:02 INFO fs_app: ready
2027-01-02 10:00:03 WARN fs_platform: paste retried
2027-01-02 10:00:04 ERROR fs_engine: backend lost
a continuation line";

fn model(id: &str, name: &str, is_downloaded: bool) -> ModelInfo {
    ModelInfo {
        id: id.to_owned(),
        name: name.to_owned(),
        description: format!("{name} speech model"),
        filename: format!("{id}.gguf"),
        source: ModelSource::Local,
        size_mb: 1500,
        is_downloaded,
        is_downloading: false,
        partial_size: 0,
        accuracy_score: 0.8,
        speed_score: 0.6,
        supports_translation: true,
        is_recommended: is_downloaded,
        supported_languages: vec!["en".to_owned(), "fr".to_owned()],
        supports_language_selection: true,
        is_custom: false,
        supports_streaming: true,
        supports_language_detection: true,
        native_streaming_latency_kind: None,
    }
}

fn receipt() -> LatencyReceipt {
    LatencyReceipt {
        hotkey_to_first_sample_ms: 20,
        speech_ms: 1000,
        transcribe_ms: 250,
        paste_ms: 30,
        wpm: 150.0,
    }
}

fn entry(id: i32, text: &str) -> HistoryEntry {
    HistoryEntry {
        id,
        file_name: format!("take-{id}.wav"),
        timestamp: 1_800_000_000.0,
        saved: false,
        title: format!("Take {id}"),
        transcription_text: text.to_owned(),
        post_processed_text: None,
        post_process_prompt: None,
        post_process_requested: false,
        model_id: Some("parakeet".to_owned()),
        engine: None,
        audio_duration_ms: Some(1200.0),
        speech_duration_ms: Some(1000.0),
        sample_rate_hz: Some(16_000),
        word_count: Some(2),
        transcription_latency_ms: Some(250.0),
        post_processing_latency_ms: None,
        language: Some("en".to_owned()),
        language_source: None,
        mode: None,
        extra_models: None,
        latency_receipt: Some(receipt()),
        multi_stt_candidates: Some(vec![MultiSttCandidate {
            model_id: "whisper".to_owned(),
            engine: None,
            text: format!("{text} indeed"),
            latency_ms: Some(400.0),
            error: None,
            selected: false,
        }]),
    }
}

fn note(id: &str, title: &str, tag: &str) -> RecallNoteMeta {
    RecallNoteMeta {
        id: id.to_owned(),
        title: title.to_owned(),
        created_ms: 1_800_000_000_000,
        updated_ms: 1_800_000_000_000,
        tags: vec![tag.to_owned()],
        word_count: 3,
        source: None,
        audio_file: None,
    }
}

fn statistics() -> StatisticsSummary {
    let latency = DurationMetricSummary {
        sample_count: 12,
        minimum_ms: Some(100.0),
        average_ms: Some(260.0),
        p50_ms: Some(250.0),
        p95_ms: Some(480.0),
        p99_ms: Some(610.0),
        maximum_ms: Some(700.0),
    };
    StatisticsSummary {
        range: StatisticsRange {
            start_ms: 0.0,
            end_ms: 1.0,
        },
        transcription_count: 12,
        total_words: 340,
        average_words: Some(28.3),
        total_audio_duration_ms: 95_000.0,
        average_audio_duration_ms: Some(7900.0),
        approximate_words_per_minute: Some(148.0),
        current_streak_days: 4,
        transcription_latency: latency.clone(),
        post_processing_latency: DurationMetricSummary::default(),
        by_model_backend: vec![ModelBackendStats {
            model_id: "parakeet".to_owned(),
            backend: "cuda".to_owned(),
            transcription_count: 12,
            total_words: 340,
            transcription_latency: latency,
            rtf_average: Some(0.12),
            rtf_p50: Some(0.11),
            rtf_p95: Some(0.2),
        }],
    }
}

/// A snapshot with something for every page to draw.
fn populated() -> ShellSnapshot {
    let mut snapshot = ShellSnapshot::default();
    snapshot.settings.recognition.model = "parakeet".to_owned();
    snapshot.models = vec![
        model("parakeet", "Parakeet", true),
        model("whisper", "Whisper", true),
        model("moonshine", "Moonshine", false),
    ];
    snapshot.microphones = vec!["Desk microphone".to_owned()];
    snapshot.last_receipt = Some(receipt());
    snapshot.last_llm_ms = Some(100);
    snapshot.last_take_text = "hello post gres".to_owned();
    snapshot.history = vec![entry(1, "alpha beta"), entry(2, "gamma delta")];
    snapshot.history_tokens.insert(
        1,
        vec![TranscriptToken {
            text: "beta".to_owned(),
            confidence: Some(0.2),
            start_ms: None,
            end_ms: None,
        }],
    );
    snapshot.file_queue = vec![FileJob::queued(PathBuf::from("talk.wav"))];
    snapshot.live.is_active = true;
    snapshot.live.segments = vec!["first segment".to_owned()];
    snapshot.live.tentative = "and then".to_owned();
    snapshot.recall.notes = vec![note("n1", "Groceries", "home"), note("n2", "Plan", "work")];
    snapshot.recall.open = Some(OpenNote {
        id: "n1".to_owned(),
        body: "# Groceries\n- bread".to_owned(),
    });
    snapshot.notices = vec![Notice::new(
        NoticeSource::Engine,
        "engine.fallback",
        NoticeSeverity::Warning,
        "Running on the CPU",
    )];
    snapshot.failures = vec![FailureRecord {
        timestamp_ms: 1_800_000_000_000,
        rung: "cuda-backend".to_owned(),
        reason: "driver missing".to_owned(),
    }];
    snapshot.flight_log = FLIGHT_LOG.to_owned();
    snapshot.llama.log_tail = vec!["server is listening".to_owned()];
    snapshot.tts.voices = vec!["Aria".to_owned()];
    snapshot.statistics = Some(statistics());
    snapshot.daily = vec![
        DayBucket {
            label: "Mon".to_owned(),
            dictations: 3,
            words: 90,
            wpm: 140.0,
        },
        DayBucket {
            label: "Tue".to_owned(),
            dictations: 9,
            words: 250,
            wpm: 155.0,
        },
    ];
    snapshot.latency_p99_ms = Some(650.0);
    snapshot.diagnostics.version = "1.2.3".to_owned();
    snapshot.diagnostics.commit = "abc1234".to_owned();
    snapshot
}

/* ───────────────────────── Harness ───────────────────────── */

struct Shell<'a> {
    view: Entity<UltimateShellView>,
    log: Arc<Mutex<Vec<ShellCommand>>>,
    cx: &'a mut VisualTestContext,
}

/// A shell in a window of 1280 by 800.
fn open(cx: &mut TestAppContext, snapshot: ShellSnapshot) -> Shell<'_> {
    cx.update(gpui_kit::init);
    let log: Arc<Mutex<Vec<ShellCommand>>> = Arc::default();
    let sink: CommandSink = {
        let log = Arc::clone(&log);
        Arc::new(move |command: ShellCommand| log.lock().unwrap().push(command))
    };
    let (_scope_writer, scope_reader) = TripleBuffer::<ScopeFrame>::with_default();
    let (_fft_writer, fft_reader) = TripleBuffer::<FftFrame>::with_default();
    let readers = ShellReaders {
        scope: share_scope_reader(scope_reader),
        fft: share_fft_reader(fft_reader),
    };
    let mut shell = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| UltimateShellView::new(snapshot, readers, sink, window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let mut shell = Shell {
        view: shell.expect("the window built the shell"),
        log,
        cx,
    };
    shell.cx.update(|window, _| window.activate_window());
    shell.resize(1280.0, 800.0);
    shell
}

/// A shell tall enough that no page has to scroll, so every control can be pressed.
fn open_tall(cx: &mut TestAppContext, snapshot: ShellSnapshot) -> Shell<'_> {
    let mut shell = open(cx, snapshot);
    shell.resize(1280.0, 2600.0);
    shell
}

impl Shell<'_> {
    fn resize(&mut self, width: f32, height: f32) {
        self.cx.simulate_resize(size(px(width), px(height)));
        self.cx.run_until_parked();
    }

    fn run<R>(
        &mut self,
        action: impl FnOnce(&mut UltimateShellView, &mut Window, &mut Context<UltimateShellView>) -> R,
    ) -> R {
        let view = self.view.clone();
        let out = self
            .cx
            .update(|window, cx| view.update(cx, |view, cx| action(view, window, cx)));
        self.cx.run_until_parked();
        out
    }

    fn read<R>(&mut self, look: impl FnOnce(&UltimateShellView, &App) -> R) -> R {
        let view = self.view.clone();
        self.cx.update(|_, cx| {
            let cx: &App = cx;
            look(view.read(cx), cx)
        })
    }

    fn key(&mut self, keys: &str) {
        self.cx.simulate_keystrokes(keys);
        self.cx.run_until_parked();
    }

    fn type_text(&mut self, text: &str) {
        self.cx.simulate_input(text);
        self.cx.run_until_parked();
    }

    /// Whether `selector` is painted. Selectors only exist in debug builds.
    fn on_screen(&mut self, selector: &'static str) -> bool {
        self.cx.debug_bounds(selector).is_some()
    }

    fn expect_on_screen(&mut self, selector: &'static str) {
        assert!(
            self.on_screen(selector) || !cfg!(debug_assertions),
            "{selector} is not on screen"
        );
    }

    /// Presses an element. Returns whether this build could find it.
    fn click(&mut self, selector: &'static str) -> bool {
        self.expect_on_screen(selector);
        let Some(bounds) = self.cx.debug_bounds(selector) else {
            return false;
        };
        let middle = point(
            bounds.origin.x + bounds.size.width * 0.5,
            bounds.origin.y + bounds.size.height * 0.5,
        );
        self.cx.simulate_click(middle, Modifiers::none());
        self.cx.run_until_parked();
        true
    }

    fn commands(&self) -> Vec<ShellCommand> {
        self.log.lock().unwrap().clone()
    }

    fn sent(&self, command: &ShellCommand) -> bool {
        self.commands().contains(command)
    }

    fn settings(&mut self) -> Settings {
        self.read(|view, _| view.snapshot().settings.clone())
    }

    fn workspace(&mut self) -> WorkspaceId {
        self.read(|view, _| view.workspace())
    }

    fn popover(&mut self) -> Option<StatusPopover> {
        self.read(|view, _| view.popover())
    }

    fn palette_open(&mut self) -> bool {
        self.read(|view, _| view.is_palette_open())
    }

    fn console_open(&mut self) -> bool {
        self.read(|view, _| view.is_console_open())
    }

    /// Draws every workspace and every sub-tab.
    fn tour(&mut self) {
        for workspace in WorkspaceId::ALL {
            self.run(|view, window, cx| view.show_workspace(workspace, window, cx));
            assert_eq!(self.workspace(), workspace);
            self.expect_on_screen(workspace.page_selector());
            self.expect_on_screen("status-bar");
        }
        for tab in TranscribeTab::ALL {
            self.run(|view, window, cx| view.show_transcribe(*tab, window, cx));
            self.expect_on_screen("ws-transcribe");
        }
        for tab in ModelsTab::ALL {
            self.run(|view, window, cx| view.show_models(*tab, window, cx));
            self.expect_on_screen("ws-models");
        }
        for tab in VisualsTab::ALL {
            self.run(|view, window, cx| view.show_visuals(*tab, window, cx));
            self.expect_on_screen("ws-visuals");
        }
    }
}

/* ───────────────────────── Rules without a window ───────────────────────── */

#[test]
fn workspaces_number_one_to_eight_with_unique_names() {
    let mut titles = BTreeSet::new();
    let mut selectors = BTreeSet::new();
    for (index, workspace) in WorkspaceId::ALL.into_iter().enumerate() {
        let digit = u32::try_from(index).unwrap() + 1;
        assert_eq!(workspace.index(), index);
        assert_eq!(WorkspaceId::from_digit(digit), Some(workspace));
        assert_eq!(workspace.badge(), format!("^{digit}"));
        assert!(titles.insert(workspace.title()));
        assert!(selectors.insert(workspace.rail_selector()));
        assert!(selectors.insert(workspace.page_selector()));
    }
    assert_eq!(WorkspaceId::from_digit(0), None);
    assert_eq!(WorkspaceId::from_digit(9), None);
}

#[test]
fn sub_tabs_have_unique_selectors() {
    let selectors: Vec<&str> = TranscribeTab::ALL
        .iter()
        .map(|tab| tab.selector())
        .chain(ModelsTab::ALL.iter().map(|tab| tab.selector()))
        .chain(VisualsTab::ALL.iter().map(|tab| tab.selector()))
        .collect();
    let unique: BTreeSet<&str> = selectors.iter().copied().collect();
    assert_eq!(unique.len(), selectors.len());
    assert_eq!(selectors.len(), 11);
}

#[test]
fn numbers_are_clamped_to_the_schema_ranges() {
    let mut settings = Settings::default();
    SettingChange::VadThreshold(5.0).apply(&mut settings);
    SettingChange::UiScale(0.1).apply(&mut settings);
    SettingChange::DenoiseStrength(3.0).apply(&mut settings);
    assert_eq!(settings.input.vad_threshold, MAX_VAD_THRESHOLD);
    assert_eq!(settings.interface.scale, MIN_UI_SCALE);
    assert_eq!(settings.input.denoise_strength, 1.0);
}

#[test]
fn only_a_hex_colour_becomes_the_accent() {
    let mut settings = Settings::default();
    let before = settings.interface.colors.clone();
    SettingChange::Accent("teal".to_owned()).apply(&mut settings);
    assert_eq!(settings.interface.colors, before);
    SettingChange::Accent("#7c5cff".to_owned()).apply(&mut settings);
    assert_eq!(
        settings.interface.colors.get("accent").map(String::as_str),
        Some("#7c5cff")
    );
}

#[test]
fn every_mcp_grant_starts_off_and_is_granted_alone() {
    let fresh = Settings::default();
    assert!(!fresh.app.mcp_enabled);
    assert!(
        McpVerb::ALL
            .into_iter()
            .all(|verb| !verb.is_granted(&fresh))
    );
    for verb in McpVerb::ALL {
        let mut settings = Settings::default();
        SettingChange::McpGrant(verb, true).apply(&mut settings);
        let granted: Vec<McpVerb> = McpVerb::ALL
            .into_iter()
            .filter(|other| other.is_granted(&settings))
            .collect();
        assert_eq!(granted, vec![verb]);
    }
}

#[test]
fn hotkey_changes_reach_all_schema_fields() {
    let mut settings = Settings::default();
    SettingChange::Hotkey(HotkeySlot::PostProcess, "ctrl+alt+p".to_owned()).apply(&mut settings);
    assert_eq!(
        settings.input.post_process_hotkey.as_deref(),
        Some("ctrl+alt+p")
    );
    SettingChange::Hotkey(HotkeySlot::PostProcess, "  ".to_owned()).apply(&mut settings);
    assert_eq!(settings.input.post_process_hotkey, None);

    SettingChange::Hotkey(HotkeySlot::LiveMode, "f9".to_owned()).apply(&mut settings);
    SettingChange::Hotkey(HotkeySlot::FixLastTake, "f8".to_owned()).apply(&mut settings);
    assert_eq!(settings.input.live_mode_hotkey.as_deref(), Some("f9"));
    assert_eq!(settings.input.fix_last_take_hotkey.as_deref(), Some("f8"));
}

#[test]
fn lists_are_split_trimmed_and_deduplicated() {
    assert_eq!(parse_list("a, b,,A\nc "), vec!["a", "b", "c"]);
    assert!(parse_list(" ,\n").is_empty());
}

#[test]
fn fix_last_take_learns_only_new_words() {
    assert_eq!(
        learned_words("i use post gress", "I use Postgres, postgres"),
        vec!["Postgres"]
    );
    assert!(learned_words("same words", "Same words").is_empty());
}

#[test]
fn durations_read_as_clock_times() {
    assert_eq!(format_duration(0), "0:00");
    assert_eq!(format_duration(61_000), "1:01");
    assert_eq!(format_duration(3_661_000), "1:01:01");
}

#[test]
fn history_follows_the_store_rank_once_it_answers() {
    let mut snapshot = populated();
    let ids = |snapshot: &ShellSnapshot, query: &str| -> Vec<i32> {
        snapshot
            .history_matching(query)
            .iter()
            .map(|entry| entry.id)
            .collect()
    };
    assert_eq!(ids(&snapshot, ""), vec![1, 2]);
    assert_eq!(ids(&snapshot, "ALPHA"), vec![1]);
    snapshot.history_results = Some(("alpha".to_owned(), vec![2, 1]));
    assert_eq!(ids(&snapshot, "alpha"), vec![2, 1]);
    // An answer to another query is not this query's answer.
    assert_eq!(ids(&snapshot, "gamma"), vec![2]);
}

#[test]
fn a_whole_word_beats_scattered_letters() {
    let whole = fuzzy_score("stat", "Statistics").unwrap();
    let scattered = fuzzy_score("stat", "s t a t").unwrap();
    assert!(whole > scattered);
    assert_eq!(fuzzy_score("xyz", "abc"), None);
    assert_eq!(fuzzy_score("", "anything"), Some(0));
}

#[test]
fn an_empty_query_keeps_the_palette_order() {
    let entries = palette_entries(&populated());
    assert_eq!(filter_entries(entries.clone(), ""), entries);
    assert!(filter_entries(entries, "qqqqzz").is_empty());
}

#[test]
fn the_palette_offers_every_page_and_each_downloaded_model() {
    let entries = palette_entries(&populated());
    for workspace in WorkspaceId::ALL {
        let action = PaletteAction::Workspace(workspace);
        assert!(entries.iter().any(|entry| entry.action == action));
    }
    for tab in TranscribeTab::ALL {
        let action = PaletteAction::Transcribe(*tab);
        assert!(entries.iter().any(|entry| entry.action == action));
    }
    assert!(entries.iter().any(|entry| entry.title == "Use Parakeet"));
    assert!(!entries.iter().any(|entry| entry.title == "Use Moonshine"));
}

#[test]
fn log_lines_carry_their_level_and_chips_only_hide_them() {
    let lines = parse_flight_log(FLIGHT_LOG);
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[0].level, Some(Level::Trace));
    assert_eq!(lines[4].level, Some(Level::Error));
    assert_eq!(lines[5].level, None);

    let mut console = ConsoleState::default();
    console.toggle(Level::Info);
    let visible = console.visible(FLIGHT_LOG, "");
    assert_eq!(visible.len(), 5);
    assert!(visible.iter().all(|line| line.level != Some(Level::Info)));
    console.toggle(Level::Info);
    assert_eq!(console.visible(FLIGHT_LOG, "").len(), 6);
    assert_eq!(console.visible(FLIGHT_LOG, "PASTE").len(), 1);
}

#[test]
fn the_latency_strip_adds_the_llm_time() {
    assert_eq!(receipt_strip(None, None), "No take yet");
    let strip = receipt_strip(Some(&receipt()), Some(100));
    assert!(strip.contains("STT 250 ms"), "{strip}");
    assert!(strip.contains("LLM 100 ms"), "{strip}");
    assert!(strip.contains("total 1400 ms"), "{strip}");
    assert!(strip.contains("RTF 0.25"), "{strip}");
    let silent = LatencyReceipt {
        speech_ms: 0,
        ..receipt()
    };
    assert_eq!(real_time_factor(&silent), None);
}

#[test]
fn bars_scale_to_the_largest_value() {
    let area = Area {
        x: 0.0,
        y: 0.0,
        w: 100.0,
        h: 50.0,
    };
    let bars = bar_areas(area, &[1.0, 2.0, 0.0, 4.0]);
    assert_eq!(bars.len(), 4);
    assert_eq!(bars[0].h, 12.5);
    assert_eq!(bars[2].h, 0.0);
    assert_eq!(bars[3].h, 50.0);
    assert_eq!(bars[3].y, 0.0);
    assert!(bars.iter().all(|bar| bar.w == 23.0));
    assert!(bar_areas(area, &[]).is_empty());
    assert!(bar_areas(area, &[0.0, 0.0]).is_empty());
    assert!(bar_areas(Area { h: 0.0, ..area }, &[1.0]).is_empty());
}

#[test]
fn candidate_diffs_mark_only_new_words() {
    let candidate = "The cat sat down";
    let ranges = differing_words("the cat sat.", candidate);
    assert_eq!(ranges.len(), 1);
    assert_eq!(&candidate[ranges[0].clone()], "down");
}

#[test]
fn models_are_found_by_name_id_or_description() {
    let parakeet = model("parakeet-v3", "Parakeet", true);
    assert!(model_matches(&parakeet, ""));
    assert!(model_matches(&parakeet, "PARA"));
    assert!(model_matches(&parakeet, "v3"));
    assert!(model_matches(&parakeet, "speech model"));
    assert!(!model_matches(&parakeet, "whisper"));
}

#[test]
fn diagnostics_hold_no_secret() {
    let mut snapshot = populated();
    snapshot
        .settings
        .text
        .post_process_api_keys
        .insert("openai".to_owned(), "sk-testkeytestkeytestkey".to_owned());
    snapshot.failures[0].reason = "Authorization: Bearer abcdefghij0123456789".to_owned();
    SettingChange::McpGrant(McpVerb::GetStatus, true).apply(&mut snapshot.settings);
    let report = diagnostics_report(&snapshot);
    assert!(report.contains(identity::NAME));
    assert!(report.contains("get_status"));
    assert!(!report.contains("testkeytestkey"));
    assert!(!report.contains("abcdefghij0123456789"));
}

#[test]
fn attribution_comes_from_the_identity_module() {
    let upstream = upstream_name();
    assert!(!upstream.is_empty());
    assert!(!upstream.contains(' '));
    assert_ne!(upstream, identity::NAME);
    assert!(upstream_watch_url().starts_with(identity::REPO_URL));
}

#[test]
fn the_weekly_channel_maps_to_its_persisted_value() {
    assert_eq!(
        ReleaseChannel::Weekly.setting(),
        Some(UpdateChannel::Weekly)
    );
    assert_eq!(
        ReleaseChannel::Nightly.setting(),
        Some(UpdateChannel::Nightly)
    );
}

#[test]
fn the_snapshot_names_the_model_and_counts_the_extras() {
    let mut snapshot = ShellSnapshot::default();
    snapshot.settings.recognition.model = String::new();
    assert_eq!(snapshot.active_model_name(), "No model");
    snapshot.settings.recognition.model = "unlisted".to_owned();
    assert_eq!(snapshot.active_model_name(), "unlisted");

    snapshot.settings.multi_stt.extra_models = vec![
        MultiSttExtraModel {
            model_id: Some("whisper".to_owned()),
            ..MultiSttExtraModel::default()
        },
        MultiSttExtraModel::default(),
    ];
    assert_eq!(snapshot.multi_stt_active_count(), 0);
    snapshot.settings.multi_stt.enabled = true;
    assert_eq!(snapshot.multi_stt_active_count(), 1);
}

/* ───────────────────────── Rendering ───────────────────────── */

#[gpui_kit::test]
fn every_page_draws_at_1280x800(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.tour();
}

#[gpui_kit::test]
fn every_page_draws_at_960x640(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.resize(960.0, 640.0);
    shell.tour();
}

#[gpui_kit::test]
fn every_page_draws_with_nothing_to_show(cx: &mut TestAppContext) {
    let mut shell = open(cx, ShellSnapshot::default());
    shell.tour();
}

/* ───────────────────────── Navigation ───────────────────────── */

#[gpui_kit::test]
fn control_digits_open_the_eight_workspaces(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    let keys = [
        "ctrl-2", "ctrl-3", "ctrl-4", "ctrl-5", "ctrl-6", "ctrl-7", "ctrl-8", "ctrl-1",
    ];
    for (step, keys) in keys.into_iter().enumerate() {
        shell.key(keys);
        assert_eq!(shell.workspace(), WorkspaceId::ALL[(step + 1) % 8]);
    }
}

#[gpui_kit::test]
fn the_rail_opens_a_workspace(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    for workspace in WorkspaceId::ALL {
        if !shell.click(workspace.rail_selector()) {
            return;
        }
        assert_eq!(shell.workspace(), workspace);
    }
}

#[gpui_kit::test]
fn control_k_filters_and_enter_runs_the_first_match(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-k");
    assert!(shell.palette_open());
    shell.expect_on_screen("palette");
    shell.type_text("statistics");
    let first = shell.read(|view, cx| view.palette_matches(cx).remove(0));
    assert_eq!(
        first.action,
        PaletteAction::Workspace(WorkspaceId::Statistics)
    );
    shell.key("enter");
    assert!(!shell.palette_open());
    assert_eq!(shell.workspace(), WorkspaceId::Statistics);
}

#[gpui_kit::test]
fn escape_closes_the_palette_and_keeps_the_page(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-3");
    shell.key("ctrl-k");
    shell.key("escape");
    assert!(!shell.palette_open());
    assert_eq!(shell.workspace(), WorkspaceId::ModelsAi);
    // The keyboard is back with the shell.
    shell.key("ctrl-4");
    assert_eq!(shell.workspace(), WorkspaceId::AudioPipeline);
}

#[gpui_kit::test]
fn arrows_move_the_selection_and_wrap(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-k");
    let count = shell.read(|view, cx| view.palette_matches(cx).len());
    shell.key("down");
    assert_eq!(shell.read(|view, _| view.palette_selected), 1);
    shell.key("up up");
    assert_eq!(shell.read(|view, _| view.palette_selected), count - 1);
}

#[gpui_kit::test]
fn pressing_a_palette_row_runs_it(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-k");
    // The third row is the third workspace.
    if !shell.click("palette-row-2") {
        return;
    }
    assert!(!shell.palette_open());
    assert_eq!(shell.workspace(), WorkspaceId::ModelsAi);
}

#[gpui_kit::test]
fn enter_with_no_match_leaves_the_palette_open(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-k");
    shell.type_text("qqqqzz");
    shell.key("enter");
    assert!(shell.palette_open());
}

#[gpui_kit::test]
fn a_palette_setting_is_applied_and_sent(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("ctrl-k");
    shell.type_text("light theme");
    shell.key("enter");
    assert_eq!(shell.settings().interface.theme, Theme::Light);
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::Theme(Theme::Light))));
}

#[gpui_kit::test]
fn control_k_works_from_inside_a_text_field(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, window, cx| {
        view.show_transcribe(TranscribeTab::History, window, cx);
        view.fields
            .history_search
            .update(cx, |state, cx| state.focus(window, cx));
    });
    shell.key("ctrl-k");
    assert!(shell.palette_open());
}

/* ───────────────────────── Log console ───────────────────────── */

#[gpui_kit::test]
fn f12_opens_and_closes_the_console(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("f12");
    assert!(shell.console_open());
    shell.expect_on_screen("console");
    shell.key("f12");
    assert!(!shell.console_open());
    assert!(!shell.on_screen("console"));
}

#[gpui_kit::test]
fn level_chips_hide_lines_without_changing_the_log(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("f12");
    if !shell.click("log-info") {
        return;
    }
    assert_eq!(shell.read(|view, cx| view.console_lines(cx).len()), 5);
    assert_eq!(
        shell.read(|view, _| view.snapshot().flight_log.clone()),
        FLIGHT_LOG
    );
    shell.click("log-error");
    assert_eq!(shell.read(|view, cx| view.console_lines(cx).len()), 4);
    shell.click("log-info");
    assert_eq!(shell.read(|view, cx| view.console_lines(cx).len()), 5);
}

#[gpui_kit::test]
fn the_console_searches_and_copies_what_it_shows(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("f12");
    shell.run(|view, window, cx| {
        view.fields
            .log_search
            .update(cx, |state, cx| state.set_value("fs_engine", window, cx));
    });
    assert_eq!(shell.read(|view, cx| view.console_lines(cx).len()), 2);
    shell.run(|view, _, cx| view.copy_console(cx));
    let copied = shell
        .cx
        .read_from_clipboard()
        .and_then(|item| item.text())
        .unwrap_or_default();
    assert_eq!(copied.lines().count(), 2);
    assert!(copied.contains("backend lost"));
}

/* ───────────────────────── Status bar ───────────────────────── */

#[gpui_kit::test]
fn each_status_popover_opens_and_closes(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    for popover in StatusPopover::ALL {
        if !shell.click(popover.segment_selector()) {
            return;
        }
        assert_eq!(shell.popover(), Some(popover));
        shell.expect_on_screen(popover.panel_selector());
        shell.click("popover-close");
        assert_eq!(shell.popover(), None);
    }
}

#[gpui_kit::test]
fn one_popover_is_open_at_a_time(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Engine, cx));
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Latency, cx));
    assert_eq!(shell.popover(), Some(StatusPopover::Latency));
    assert!(!shell.on_screen("popover-engine"));
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Latency, cx));
    assert_eq!(shell.popover(), None);
}

#[gpui_kit::test]
fn escape_closes_the_popover_before_the_console(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.key("f12");
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Audio, cx));
    shell.key("escape");
    assert_eq!(shell.popover(), None);
    assert!(shell.console_open());
    shell.key("escape");
    assert!(!shell.console_open());
}

#[gpui_kit::test]
fn fix_last_take_asks_takes_the_text_and_learns(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Latency, cx));
    if !shell.click("popover-fix-last-take") {
        return;
    }
    assert!(shell.sent(&ShellCommand::RequestFixLastTake));
    assert_eq!(shell.workspace(), WorkspaceId::Dictate);
    assert_eq!(shell.popover(), None);

    shell.type_text("hello postgres");
    shell.key("enter");
    assert!(shell.sent(&ShellCommand::FixLastTake {
        replacement: "hello postgres".to_owned()
    }));
    let words = shell.settings().recognition.custom_words;
    assert!(words.iter().any(|word| word == "postgres"), "{words:?}");
    let fixes = shell.read(|view, _| view.snapshot().fix_history.clone());
    assert_eq!(fixes.len(), 1);
    assert_eq!(fixes[0].before, "hello post gres");
}

#[gpui_kit::test]
fn a_notice_is_dismissed_from_its_popover(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Notices, cx));
    if !shell.click("notice-dismiss-0") {
        return;
    }
    assert!(shell.sent(&ShellCommand::DismissNotice {
        source: NoticeSource::Engine,
        code: "engine.fallback".to_owned(),
    }));
    assert!(shell.read(|view, _| view.snapshot().notices.is_empty()));
}

#[gpui_kit::test]
fn the_engine_popover_switches_the_model(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Engine, cx));
    if !shell.click("quick-model-1") {
        return;
    }
    assert_eq!(shell.settings().recognition.model, "whisper");
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::Model(
        "whisper".to_owned()
    ))));
    shell.click("popover-unload");
    assert!(shell.sent(&ShellCommand::UnloadModel));
}

#[gpui_kit::test]
fn the_audio_popover_changes_noise_suppression_and_pre_roll(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| view.toggle_popover(StatusPopover::Audio, cx));
    if !shell.click("popover-denoise-standard") {
        return;
    }
    shell.click("popover-pre-roll");
    let input = shell.settings().input;
    assert_eq!(input.denoise, DenoiseMode::Standard);
    assert!(input.pre_roll_enabled);
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::PreRoll(true))));
}

/* ───────────────────────── Dictate ───────────────────────── */

#[gpui_kit::test]
fn dictate_chips_change_and_send_settings(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    if !shell.click("activation-hold") {
        return;
    }
    shell.click("paste-streaming");
    shell.click("after-enter");
    let settings = shell.settings();
    assert_eq!(settings.input.activation, ActivationMode::Hold);
    assert_eq!(settings.text.insert_method, InsertMethod::DirectStreaming);
    assert_eq!(settings.text.after_insert, AfterInsert::Enter);
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::Activation(
        ActivationMode::Hold
    ))));
}

#[gpui_kit::test]
fn a_hotkey_recorder_starts_and_cancels_on_escape(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    if !shell.click("hotkey-record-4") {
        return;
    }
    assert!(shell.sent(&ShellCommand::StartHotkeyRecord(HotkeySlot::LiveMode)));
    shell.key("escape");
    assert!(shell.sent(&ShellCommand::CancelHotkeyRecord));
    assert!(shell.read(|view, _| view.snapshot().hotkey_recording.is_none()));
}

#[gpui_kit::test]
fn an_application_rule_is_added_by_name(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| {
        view.fields
            .app_rule
            .update(cx, |state, cx| state.focus(window, cx));
    });
    shell.type_text("editor");
    shell.key("enter");
    assert!(shell.settings().apps.contains_key("editor"));
}

/* ───────────────────────── Transcribe ───────────────────────── */

#[gpui_kit::test]
fn typing_a_history_search_sends_the_query(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, window, cx| {
        view.show_transcribe(TranscribeTab::History, window, cx);
        view.fields
            .history_search
            .update(cx, |state, cx| state.focus(window, cx));
    });
    shell.type_text("gamma");
    let last_query = shell.commands().into_iter().rev().find_map(|command| {
        if let ShellCommand::SearchHistory(query) = command {
            Some(query)
        } else {
            None
        }
    });
    assert_eq!(last_query.as_deref(), Some("gamma"));
}

#[gpui_kit::test]
fn history_cards_send_their_actions(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::History, window, cx));
    if !shell.click("history-copy-0") {
        return;
    }
    shell.click("history-repaste-0");
    shell.click("history-recall-0");
    shell.click("history-save-0");
    assert!(shell.sent(&ShellCommand::CopyHistory(1)));
    assert!(shell.sent(&ShellCommand::RepasteHistory(1)));
    assert!(shell.sent(&ShellCommand::SaveHistoryToRecall(1)));
    assert!(shell.sent(&ShellCommand::ToggleHistorySaved(1)));
    assert!(shell.read(|view, _| view.snapshot().history[0].saved));
    shell.click("history-delete-0");
    assert!(shell.sent(&ShellCommand::DeleteHistory(1)));
    assert_eq!(shell.read(|view, _| view.snapshot().history.len()), 1);
}

#[gpui_kit::test]
fn candidates_expand_and_fold(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::History, window, cx));
    if !shell.click("history-candidates-0") {
        return;
    }
    assert!(shell.read(|view, _| view.expanded_history.contains(&1)));
    shell.click("history-candidates-0");
    assert!(shell.read(|view, _| view.expanded_history.is_empty()));
}

#[gpui_kit::test]
fn a_file_is_queued_once(cx: &mut TestAppContext) {
    let mut shell = open(cx, ShellSnapshot::default());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::Files, window, cx));
    let first = PathBuf::from("a.wav");
    let second = PathBuf::from("b.mp3");
    let dropped = [first.clone(), first.clone(), second.clone()];
    shell.run(|view, _, cx| view.queue_files(&dropped, cx));
    shell.run(|view, _, cx| view.queue_files(&dropped[..1], cx));
    let queued: Vec<ShellCommand> = shell
        .commands()
        .into_iter()
        .filter(|command| matches!(command, ShellCommand::QueueFiles(_)))
        .collect();
    assert_eq!(queued, vec![ShellCommand::QueueFiles(vec![first, second])]);
    shell.expect_on_screen("file-job-1");
    assert!(!shell.on_screen("file-job-2"));
}

#[gpui_kit::test]
fn a_locked_vault_takes_the_passphrase_once(cx: &mut TestAppContext) {
    let mut snapshot = populated();
    snapshot.recall.encryption = RecallEncryptionStatus {
        enabled: true,
        unlocked: false,
    };
    let mut shell = open(cx, snapshot);
    shell.run(|view, window, cx| {
        view.show_transcribe(TranscribeTab::Recall, window, cx);
        view.fields
            .passphrase
            .update(cx, |state, cx| state.focus(window, cx));
    });
    shell.expect_on_screen("recall-locked");
    assert!(!shell.on_screen("recall-editor"));
    shell.type_text("hunter22");
    shell.key("enter");
    assert!(shell.sent(&ShellCommand::UnlockRecall(SecretText::new(
        "hunter22".to_owned()
    ))));
    assert!(shell.read(|view, cx| view.fields.passphrase.read(cx).value().is_empty()));
}

#[gpui_kit::test]
fn a_short_or_mismatched_passphrase_does_not_encrypt(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    let long = "a".repeat(MIN_PASSPHRASE_LEN);
    shell.run(|view, window, cx| {
        view.fields
            .passphrase
            .update(cx, |state, cx| state.set_value("a", window, cx));
        view.encrypt_recall(window, cx);
    });
    assert!(shell.commands().is_empty());

    let typed = long.clone();
    shell.run(|view, window, cx| {
        view.fields
            .passphrase
            .update(cx, |state, cx| state.set_value(typed, window, cx));
        view.fields
            .passphrase_confirm
            .update(cx, |state, cx| state.set_value("mismatch", window, cx));
        view.encrypt_recall(window, cx);
    });
    assert!(shell.commands().is_empty());
    assert!(shell.read(|view, _| view.recall_error.is_some()));

    let typed = long.clone();
    let confirm = long.clone();
    shell.run(|view, window, cx| {
        view.fields
            .passphrase
            .update(cx, |state, cx| state.set_value(typed, window, cx));
        view.fields
            .passphrase_confirm
            .update(cx, |state, cx| state.set_value(confirm, window, cx));
        view.encrypt_recall(window, cx);
    });
    assert!(shell.sent(&ShellCommand::EncryptRecall(SecretText::new(long))));
}

#[gpui_kit::test]
fn a_note_is_edited_previewed_and_saved(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::Recall, window, cx));
    shell.run(|view, window, cx| {
        view.fields
            .note_body
            .update(cx, |state, cx| state.set_value("edited body", window, cx));
    });
    if !shell.click("note-preview") {
        return;
    }
    shell.expect_on_screen("note-rendered");
    shell.click("note-edit");
    assert!(!shell.on_screen("note-rendered"));
    shell.click("note-save");
    assert!(shell.sent(&ShellCommand::SaveNote {
        id: "n1".to_owned(),
        body: "edited body".to_owned(),
    }));
}

#[gpui_kit::test]
fn a_newly_opened_note_fills_the_editor(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, window, cx| {
        view.update_snapshot(
            |snapshot| {
                snapshot.recall.open = Some(OpenNote {
                    id: "n2".to_owned(),
                    body: "the plan".to_owned(),
                });
            },
            window,
            cx,
        );
    });
    let body = shell.read(|view, cx| view.fields.note_body.read(cx).value().to_string());
    assert_eq!(body, "the plan");
}

/* ───────────────────────── Models & AI ───────────────────────── */

#[gpui_kit::test]
fn multi_stt_slots_stay_between_one_and_eight(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    for _ in 0..MULTI_STT_MAX_EXTRA_MODELS + 2 {
        shell.run(|view, _, cx| view.add_multi_stt_slot(cx));
    }
    let count = shell.settings().multi_stt.extra_models.len();
    assert_eq!(count, MULTI_STT_MAX_EXTRA_MODELS);
    for _ in 0..MULTI_STT_MAX_EXTRA_MODELS + 2 {
        shell.run(|view, _, cx| view.remove_multi_stt_slot(0, cx));
    }
    assert_eq!(shell.settings().multi_stt.extra_models.len(), 1);
    assert!(
        shell
            .commands()
            .iter()
            .any(|command| matches!(command, ShellCommand::Setting(SettingChange::MultiStt(_))))
    );
}

#[gpui_kit::test]
fn the_slot_matrix_adds_and_fills_slots(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_models(ModelsTab::MultiStt, window, cx));
    let before = shell.settings().multi_stt.extra_models.len();
    if !shell.click("slot-add") {
        return;
    }
    assert_eq!(shell.settings().multi_stt.extra_models.len(), before + 1);
    shell.click("slot-model-0");
    assert_eq!(
        shell.settings().multi_stt.extra_models[0]
            .model_id
            .as_deref(),
        Some("parakeet")
    );
    shell.click("slot-model-0");
    assert_eq!(
        shell.settings().multi_stt.extra_models[0]
            .model_id
            .as_deref(),
        Some("whisper")
    );
    shell.click("slot-remove-0");
    assert_eq!(shell.settings().multi_stt.extra_models.len(), before);
}

#[gpui_kit::test]
fn the_catalog_downloads_and_searches(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_models(ModelsTab::Catalog, window, cx));
    if !shell.click("model-download-2") {
        return;
    }
    assert!(shell.sent(&ShellCommand::DownloadModel("moonshine".to_owned())));
    assert!(shell.read(|view, _| view.snapshot().downloads.contains_key("moonshine")));
    shell.click("model-cancel-2");
    assert!(shell.sent(&ShellCommand::CancelDownload("moonshine".to_owned())));

    shell.run(|view, window, cx| {
        view.fields
            .model_search
            .update(cx, |state, cx| state.focus(window, cx));
    });
    shell.type_text("whisper");
    shell.expect_on_screen("model-card-0");
    assert!(!shell.on_screen("model-card-1"));
}

/* ───────────────────────── Audio ───────────────────────── */

#[gpui_kit::test]
fn a_ladder_preset_moves_the_voice_threshold(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| {
        view.show_workspace(WorkspaceId::AudioPipeline, window, cx);
    });
    if !shell.click("shell-vad-threshold-preset-1") {
        return;
    }
    assert_eq!(shell.settings().input.vad_threshold, 0.5);
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::VadThreshold(0.5))));
}

#[gpui_kit::test]
fn spoken_languages_are_added_once(cx: &mut TestAppContext) {
    let mut shell = open(cx, ShellSnapshot::default());
    let codes = ["FR", "fr", "auto", "de"].map(str::to_owned).to_vec();
    shell.run(|view, _, cx| view.add_language_codes(codes, cx));
    assert_eq!(
        shell.settings().recognition.spoken_languages,
        vec!["fr".to_owned(), "de".to_owned()]
    );
}

/* ───────────────────────── Visuals ───────────────────────── */

#[gpui_kit::test]
fn the_visual_tabs_start_and_stop_the_analyser(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, window, cx| view.show_visuals(VisualsTab::Overlay, window, cx));
    shell.expect_on_screen("overlay-preview");
    if !shell.click("tab-live-fft") {
        return;
    }
    shell.expect_on_screen("embed-fft");
    // Privacy: opening the page must not open the microphone.
    assert!(!shell.sent(&ShellCommand::StartLiveFft));
    shell.click("fft-listen-toggle");
    assert!(shell.sent(&ShellCommand::StartLiveFft));
    assert!(shell.read(|view, _| view.is_fft_listening()));
    assert!(!shell.sent(&ShellCommand::StopLiveFft));
    shell.click("tab-canvas");
    shell.expect_on_screen("embed-canvas");
    assert!(shell.sent(&ShellCommand::StopLiveFft));
    assert!(!shell.read(|view, _| view.is_fft_listening()));
    assert_eq!(shell.read(|view, _| view.visuals_tab()), VisualsTab::Canvas);
}

#[gpui_kit::test]
fn the_microphone_opens_only_when_asked(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    let listens = |shell: &Shell<'_>| {
        shell
            .commands()
            .into_iter()
            .filter(|command| {
                matches!(
                    command,
                    ShellCommand::StartLiveFft | ShellCommand::StopLiveFft
                )
            })
            .collect::<Vec<_>>()
    };
    // Visiting the page and leaving it again touches nothing.
    shell.run(|view, window, cx| view.show_visuals(VisualsTab::LiveFft, window, cx));
    shell.run(|view, window, cx| view.show_workspace(WorkspaceId::Dictate, window, cx));
    assert!(listens(&shell).is_empty());

    shell.run(|view, window, cx| view.show_visuals(VisualsTab::LiveFft, window, cx));
    if !shell.click("fft-listen-toggle") {
        return;
    }
    shell.click("fft-listen-toggle");
    assert_eq!(
        listens(&shell),
        vec![ShellCommand::StartLiveFft, ShellCommand::StopLiveFft]
    );
    // Leaving while listening closes it.
    shell.click("fft-listen-toggle");
    shell.key("ctrl-1");
    assert_eq!(listens(&shell).len(), 4);
    assert!(!shell.read(|view, _| view.is_fft_listening()));
}

#[gpui_kit::test]
fn the_sidebar_collapses_and_keeps_its_entries(cx: &mut TestAppContext) {
    let mut snapshot = populated();
    snapshot.vram_used_mb = Some(2458);
    snapshot.vram_total_mb = Some(8192);
    let mut shell = open(cx, snapshot);
    shell.expect_on_screen("rail-vram");
    let wide = shell.cx.debug_bounds("rail");
    if !shell.click("rail-collapse-toggle") {
        return;
    }
    assert!(shell.read(|view, _| view.is_rail_collapsed()));
    let narrow = shell.cx.debug_bounds("rail");
    if let (Some(wide), Some(narrow)) = (wide, narrow) {
        assert!(narrow.size.width < wide.size.width);
    }
    for selector in ["rail-live-canvas", "rail-model", "rail-mic", "rail-vram"] {
        shell.expect_on_screen(selector);
    }
    for workspace in WorkspaceId::ALL {
        shell.click(workspace.rail_selector());
        assert_eq!(shell.workspace(), workspace);
    }
    shell.click("rail-mic");
    assert_eq!(shell.popover(), Some(StatusPopover::Audio));
    shell.click("popover-close");
    shell.click("rail-collapse-toggle");
    assert!(!shell.read(|view, _| view.is_rail_collapsed()));
}

#[gpui_kit::test]
fn the_live_canvas_button_fills_the_window_and_gives_it_back(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    if !shell.click("rail-live-canvas") {
        return;
    }
    assert!(shell.read(|view, _| view.is_full_canvas()));
    assert_eq!(shell.workspace(), WorkspaceId::VisualsOverlay);
    assert_eq!(shell.read(|view, _| view.visuals_tab()), VisualsTab::Canvas);
    shell.expect_on_screen("full-canvas");
    assert!(!shell.on_screen("rail"));
    assert!(!shell.on_screen("status-bar"));
    // The controls wait in the telemetry drawer.
    assert!(!shell.on_screen("canvas-mode-0"));
    shell.click("canvas-telemetry-toggle");
    shell.expect_on_screen("canvas-mode-0");
    shell.click("canvas-start-stop");
    assert!(shell.sent(&ShellCommand::StopLiveMode));

    shell.click("canvas-exit-full");
    assert!(!shell.read(|view, _| view.is_full_canvas()));
    shell.expect_on_screen("status-bar");

    shell.click("rail-live-canvas");
    shell.key("escape");
    assert!(!shell.read(|view, _| view.is_full_canvas()));

    // Going to another page leaves the full canvas too.
    shell.click("rail-live-canvas");
    shell.key("ctrl-2");
    assert!(!shell.read(|view, _| view.is_full_canvas()));
    assert_eq!(shell.workspace(), WorkspaceId::Transcribe);
}

#[gpui_kit::test]
fn the_litert_card_downloads_the_chosen_preset(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_models(ModelsTab::PostProcess, window, cx));
    if !shell.click("litert-download-preset") {
        return;
    }
    assert!(shell.sent(&ShellCommand::DownloadLiteRtPreset(
        "gemma-4-E4B-it".to_owned()
    )));
    shell.click("litert-preset-0");
    shell.click("litert-download-preset");
    assert!(shell.sent(&ShellCommand::DownloadLiteRtPreset(
        "gemma-4-E2B-it".to_owned()
    )));
}

#[gpui_kit::test]
fn the_overlay_controls_preview_and_change_the_scope(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_visuals(VisualsTab::Overlay, window, cx));
    if !shell.click("preview-start") {
        return;
    }
    assert!(shell.sent(&ShellCommand::StartOverlayPreview));
    shell.click("preview-stop");
    assert!(shell.sent(&ShellCommand::StopOverlayPreview));
    let wave = shell.settings().overlay_scope.show_wave;
    shell.click("scope-wave");
    assert_eq!(shell.settings().overlay_scope.show_wave, !wave);
    let behind = shell.settings().overlay_scope.circular_background;
    shell.click("scope-circular-background");
    assert_eq!(shell.settings().overlay_scope.circular_background, !behind);
}

/* ───────────────────────── Statistics and System ───────────────────────── */

#[gpui_kit::test]
fn statistics_draw_empty_and_filled_charts(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, ShellSnapshot::default());
    shell.run(|view, window, cx| view.show_workspace(WorkspaceId::Statistics, window, cx));
    for selector in [
        "stats-tiles",
        "chart-dictations",
        "chart-words",
        "chart-wpm",
        "chart-latency",
        "card-breakdown",
    ] {
        shell.expect_on_screen(selector);
    }
    assert!(!shell.on_screen("stats-model-0"));
    shell.run(|view, window, cx| {
        view.update_snapshot(
            |snapshot| {
                let filled = populated();
                snapshot.statistics = filled.statistics;
                snapshot.daily = filled.daily;
                snapshot.latency_p99_ms = filled.latency_p99_ms;
            },
            window,
            cx,
        );
    });
    shell.expect_on_screen("stats-model-0");
}

#[gpui_kit::test]
fn an_mcp_grant_needs_its_own_switch(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_workspace(WorkspaceId::System, window, cx));
    if !shell.click("mcp-enabled") {
        return;
    }
    let settings = shell.settings();
    assert!(settings.app.mcp_enabled);
    assert!(
        McpVerb::ALL
            .into_iter()
            .all(|verb| !verb.is_granted(&settings))
    );
    shell.click("grant-read-history");
    assert!(shell.sent(&ShellCommand::Setting(SettingChange::McpGrant(
        McpVerb::ReadHistory,
        true
    ))));
    let settings = shell.settings();
    assert!(McpVerb::ReadHistory.is_granted(&settings));
    assert!(!McpVerb::StartRecording.is_granted(&settings));
}

#[gpui_kit::test]
fn install_is_offered_only_when_there_is_an_update(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_workspace(WorkspaceId::System, window, cx));
    if !shell.click("update-check") {
        return;
    }
    assert!(shell.sent(&ShellCommand::CheckForUpdates));
    assert!(!shell.on_screen("update-install"));
    shell.run(|view, window, cx| {
        view.update_snapshot(
            |snapshot| {
                snapshot.update.state = UpdateState::Available {
                    version: "9.9.9".to_owned(),
                };
            },
            window,
            cx,
        );
    });
    shell.click("update-install");
    assert!(shell.sent(&ShellCommand::InstallUpdate));
}

#[gpui_kit::test]
fn diagnostics_are_copied_from_the_system_page(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_workspace(WorkspaceId::System, window, cx));
    if !shell.click("system-copy-diagnostics") {
        return;
    }
    assert!(shell.sent(&ShellCommand::CopyDiagnostics));
    let copied = shell
        .cx
        .read_from_clipboard()
        .and_then(|item| item.text())
        .unwrap_or_default();
    assert!(copied.contains("1.2.3"));
    assert!(copied.contains("abc1234"));
}

/* ───────────────────────── Wave D2 additions ───────────────────────── */

#[test]
fn hotkey_caps_parse_cleanly() {
    assert_eq!(
        super::parse_hotkey_caps("ctrl+shift+space"),
        vec!["Ctrl", "Shift", "Space"]
    );
    assert_eq!(super::parse_hotkey_caps("f9"), vec!["F9"]);
    assert_eq!(super::parse_hotkey_caps("alt+k"), vec!["Alt", "K"]);
    assert!(super::parse_hotkey_caps("   ").is_empty());
}

#[test]
fn language_names_are_human_readable() {
    assert_eq!(super::language_name("auto"), "Auto-detect");
    assert_eq!(super::language_name("en"), "English");
    assert_eq!(super::language_name("fr"), "French");
    assert_eq!(super::language_name("ja"), "Japanese");
    assert_eq!(super::language_name("xx"), "Custom");
}

#[test]
fn format_mb_and_bytes_are_clean() {
    assert_eq!(super::format_mb(512), "512 MB");
    assert_eq!(super::format_mb(2048), "2.0 GB");
    assert_eq!(super::format_bytes(512), "512 B");
    assert_eq!(super::format_bytes(2048), "2 KB");
    assert_eq!(super::format_bytes(5 * 1024 * 1024), "5 MB");
}

#[test]
fn gemma4_presets_match_expected_tiers() {
    let ids: Vec<&str> = super::GEMMA4_PRESETS.iter().map(|p| p.id).collect();
    assert_eq!(
        ids,
        vec![
            "gemma-4-E2B-it",
            "gemma-4-E4B-it",
            "gemma-4-12B-it",
            "gemma-4-26B-A4B-it"
        ]
    );
    for preset in super::GEMMA4_PRESETS {
        assert_eq!(preset.filename, format!("{}.litertlm", preset.id));
        assert_eq!(
            preset.repo,
            format!("litert-community/{}-litert-lm", preset.id)
        );
    }
    assert!(
        super::GEMMA4_PRESETS
            .iter()
            .any(|p| p.recommended && p.id == "gemma-4-E4B-it")
    );
}

#[test]
fn setting_change_litert_backend_and_speculative() {
    let mut settings = Settings::default();
    SettingChange::LiteRtBackend(fs_settings::LiteRtBackend::Vulkan).apply(&mut settings);
    SettingChange::LiteRtSpeculative(false).apply(&mut settings);
    assert_eq!(settings.litert.backend, fs_settings::LiteRtBackend::Vulkan);
    assert!(!settings.litert.speculative_decoding);
}

#[test]
fn setting_change_cli_agent_settings_normalize() {
    let mut settings = Settings::default();
    let mut cli = settings.cli_agent.clone();
    cli.agy_model = "gemini-4-neon-high".to_owned();
    cli.agy_timeout_secs = 9999;
    SettingChange::CliAgent(cli).apply(&mut settings);
    assert_eq!(settings.cli_agent.agy_model, "gemini-4-neon-high");
    assert_eq!(settings.cli_agent.agy_timeout_secs, 600);
}

#[test]
fn setting_change_tts_settings_clamp_speed() {
    let mut settings = Settings::default();
    let mut tts = settings.tts.clone();
    tts.speed = 9.0;
    tts.half_duplex = false;
    SettingChange::Tts(tts).apply(&mut settings);
    assert_eq!(settings.tts.speed, fs_settings::MAX_TTS_SPEED);
    assert!(!settings.tts.half_duplex);
}

#[test]
fn setting_change_audio_feedback_volume_and_sound_theme() {
    let mut settings = Settings::default();
    SettingChange::SoundTheme(fs_settings::SoundTheme::Pop).apply(&mut settings);
    SettingChange::AudioFeedbackVolume(2.5).apply(&mut settings);
    assert_eq!(settings.app.sound_theme, fs_settings::SoundTheme::Pop);
    assert_eq!(settings.app.audio_feedback_volume, 1.0);
    SettingChange::AudioFeedbackVolume(f32::NAN).apply(&mut settings);
    assert_eq!(settings.app.audio_feedback_volume, 0.6);
}

#[test]
fn setting_change_selected_language_and_translate() {
    let mut settings = Settings::default();
    SettingChange::SelectedLanguage("FR".to_owned()).apply(&mut settings);
    SettingChange::TranslateToEnglish(true).apply(&mut settings);
    assert_eq!(settings.recognition.selected_language, "fr");
    assert!(settings.recognition.translate_to_english);
    SettingChange::SelectedLanguage("  ".to_owned()).apply(&mut settings);
    assert_eq!(settings.recognition.selected_language, "auto");
}

#[test]
fn setting_change_model_backend_override() {
    let mut settings = Settings::default();
    SettingChange::ModelBackend {
        model_id: "whisper".to_owned(),
        backend: Some(fs_settings::Accelerator::Cuda),
    }
    .apply(&mut settings);
    assert_eq!(
        settings.recognition.per_model_backends.get("whisper"),
        Some(&fs_settings::Accelerator::Cuda)
    );
    SettingChange::ModelBackend {
        model_id: "whisper".to_owned(),
        backend: None,
    }
    .apply(&mut settings);
    assert!(
        !settings
            .recognition
            .per_model_backends
            .contains_key("whisper")
    );
}

#[test]
fn setting_change_vad_prefill_and_hang_clamp() {
    let mut settings = Settings::default();
    SettingChange::VadPrefillMs(99999).apply(&mut settings);
    SettingChange::VadHangMs(99999).apply(&mut settings);
    assert_eq!(
        settings.input.vad_prefill_ms,
        fs_settings::MAX_VAD_PREFILL_MS
    );
    assert_eq!(settings.input.vad_hang_ms, fs_settings::MAX_VAD_HANG_MS);
}

#[test]
fn setting_change_update_channel_weekly() {
    let mut settings = Settings::default();
    SettingChange::UpdateChannel(UpdateChannel::Weekly).apply(&mut settings);
    assert_eq!(settings.app.update_channel, UpdateChannel::Weekly);
    assert_eq!(
        ReleaseChannel::Weekly.setting(),
        Some(UpdateChannel::Weekly)
    );
}

#[test]
fn setting_change_provider_url_model_and_api_key() {
    let mut settings = Settings::default();
    SettingChange::PostProcessProviderUrl {
        provider_id: "ollama".to_owned(),
        base_url: "http://127.0.0.1:11435/v1".to_owned(),
    }
    .apply(&mut settings);
    SettingChange::PostProcessModel {
        provider_id: "ollama".to_owned(),
        model: "gemma4:e4b".to_owned(),
    }
    .apply(&mut settings);
    SettingChange::PostProcessApiKey {
        provider_id: "openai".to_owned(),
        key: SecretText::new("sk-test123"),
    }
    .apply(&mut settings);
    assert_eq!(
        settings
            .text
            .post_process_providers
            .iter()
            .find(|p| p.id == "ollama")
            .map(|p| p.base_url.as_str()),
        Some("http://127.0.0.1:11435/v1")
    );
    assert_eq!(
        settings
            .text
            .post_process_models
            .get("ollama")
            .map(String::as_str),
        Some("gemma4:e4b")
    );
    assert!(settings.text.post_process_api_keys.contains_key("openai"));
}

#[test]
fn workspace_icons_and_shortcuts_are_defined() {
    for ws in WorkspaceId::ALL {
        assert!(!ws.subtitle().is_empty());
        assert!(ws.shortcut_hint().starts_with("Ctrl+"));
        let _ = ws.icon();
    }
}

#[test]
fn palette_entries_include_shortcuts_and_new_actions() {
    let entries = palette_entries(&ShellSnapshot::default());
    assert!(entries.iter().any(|e| e.shortcut == Some("Ctrl+1")));
    assert!(entries.iter().any(|e| e.shortcut == Some("F12")));
    assert!(
        entries
            .iter()
            .any(|e| e.action == PaletteAction::RefreshCliModels)
    );
    assert!(entries.iter().any(|e| e.action == PaletteAction::TestVoice));
    assert!(
        entries
            .iter()
            .any(|e| e.action == PaletteAction::ToggleMicTest)
    );
}

#[test]
fn shell_snapshot_default_has_all_wave_d2_fields() {
    let snap = ShellSnapshot::default();
    assert_eq!(snap.peak_level, 0.0);
    assert!(!snap.mic_test_active);
    assert!(!snap.agy_available);
    assert!(!snap.claude_available);
    assert!(!snap.tts_runtime_available);
    assert!(!snap.tts_speaking);
    assert!(snap.hotkey_recording.is_none());
    assert!(snap.playback.entry_id.is_none());
}

#[test]
fn release_channel_all_includes_weekly() {
    assert_eq!(ReleaseChannel::ALL.len(), 4);
    assert!(ReleaseChannel::ALL.contains(&ReleaseChannel::Weekly));
}

#[test]
fn audio_playback_state_defaults_stopped() {
    let pb = super::AudioPlaybackState::default();
    assert!(!pb.is_playing);
    assert!(!pb.is_paused);
    assert_eq!(pb.position_ms, 0);
    assert_eq!(pb.duration_ms, 0);
}

#[gpui_kit::test]
fn lightweight_set_levels_updates_peak_and_speech(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| {
        view.set_levels(0.42, true, 0.78, cx);
    });
    assert!((shell.read(|v, _| v.snapshot().input_level) - 0.42).abs() < 1e-4);
    assert!((shell.read(|v, _| v.snapshot().peak_level) - 0.78).abs() < 1e-4);
    assert!(shell.read(|v, _| v.snapshot().is_speaking));
}

#[gpui_kit::test]
fn lightweight_set_download_progress_tracks_bytes(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| {
        view.set_download_progress("moonshine".to_owned(), 0.5, 500, Some(1000), cx);
    });
    assert_eq!(
        shell.read(|v, _| v.snapshot().downloads.get("moonshine").copied()),
        Some(0.5)
    );
    assert_eq!(
        shell.read(|v, _| {
            v.snapshot()
                .download_details
                .get("moonshine")
                .map(|d| (d.bytes_done, d.bytes_total))
        }),
        Some((500, Some(1000)))
    );
}

#[gpui_kit::test]
fn lightweight_set_live_stream_updates_segments(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| {
        view.set_live_stream("hello world".to_owned(), "partial".to_owned(), cx);
    });
    assert_eq!(
        shell.read(|v, _| v.snapshot().live.segments.clone()),
        vec!["hello world".to_owned()]
    );
    assert_eq!(
        shell.read(|v, _| v.snapshot().live.tentative.clone()),
        "partial"
    );
}

#[gpui_kit::test]
fn lightweight_set_audio_playback_updates_player(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    let pb = super::AudioPlaybackState {
        entry_id: Some(7),
        is_playing: true,
        is_paused: false,
        position_ms: 4_000,
        duration_ms: 18_000,
    };
    shell.run(|view, _, cx| view.set_audio_playback(pb.clone(), cx));
    assert_eq!(shell.read(|v, _| v.snapshot().playback.clone()), pb);
}

#[gpui_kit::test]
fn lightweight_set_hotkey_recording_stores_errors(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| {
        view.set_hotkey_recording(
            Some(super::HotkeyRecordingState {
                slot: HotkeySlot::Transcribe,
                live_keys: "ctrl+shift".to_owned(),
                error: Some("Already in use".to_owned()),
            }),
            cx,
        );
    });
    assert_eq!(
        shell.read(|v, _| v
            .snapshot()
            .hotkey_errors
            .get(&HotkeySlot::Transcribe)
            .cloned()),
        Some("Already in use".to_owned())
    );
    shell.run(|view, _, cx| view.set_hotkey_recording(None, cx));
    assert!(shell.read(|v, _| v.snapshot().hotkey_recording.is_none()));
}

#[gpui_kit::test]
fn lightweight_set_litert_and_cli_models_update_snapshot(cx: &mut TestAppContext) {
    let mut shell = open(cx, populated());
    shell.run(|view, _, cx| {
        view.set_litert_status(
            super::LocalServerViewState {
                state: super::LlamaRunState::Ready,
                port: 18081,
                binary_found: true,
                active_model: Some("gemma-4-E4B-it.litertlm".to_owned()),
                log_tail: vec!["ready".to_owned()],
            },
            cx,
        );
        view.set_cli_models(
            vec![super::CliModelOption {
                id: "gemini-4-neon-medium".to_owned(),
                label: "Neon Medium".to_owned(),
                family: Some("gemini".to_owned()),
            }],
            vec![super::CliModelOption {
                id: "claude-sonnet-5-6".to_owned(),
                label: "Sonnet 5.6".to_owned(),
                family: Some("claude".to_owned()),
            }],
            cx,
        );
    });
    assert_eq!(
        shell.read(|v, _| v.snapshot().litert.state.clone()),
        super::LlamaRunState::Ready
    );
    assert_eq!(shell.read(|v, _| v.snapshot().agy_models.len()), 1);
    assert_eq!(shell.read(|v, _| v.snapshot().claude_models.len()), 1);
}

#[gpui_kit::test]
fn history_delete_shows_undo_and_restores_entry(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::History, window, cx));
    if !shell.click("history-delete-0") {
        return;
    }
    assert!(shell.sent(&ShellCommand::DeleteHistory(1)));
    assert!(shell.on_screen("history-undo"));
    shell.click("history-undo");
    assert!(shell.sent(&ShellCommand::UndoDeleteHistory(1)));
    assert_eq!(shell.read(|v, _| v.snapshot().history.len()), 2);
}

#[gpui_kit::test]
fn history_audio_player_emits_play_pause_stop(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_transcribe(TranscribeTab::History, window, cx));
    if !shell.click("history-play-0") {
        return;
    }
    assert!(shell.sent(&ShellCommand::PlayHistoryAudio(1)));
    shell.click("history-play-0");
    assert!(shell.sent(&ShellCommand::PauseHistoryAudio));
    shell.click("history-stop-0");
    assert!(shell.sent(&ShellCommand::StopHistoryAudio));
}

#[gpui_kit::test]
fn model_delete_requires_two_step_confirmation(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_models(ModelsTab::Catalog, window, cx));
    if !shell.click("model-delete-0") {
        return;
    }
    assert!(
        !shell
            .commands()
            .iter()
            .any(|c| matches!(c, ShellCommand::DeleteModel(_)))
    );
    assert!(shell.on_screen("model-delete-confirm-0"));
    shell.click("model-delete-confirm-0");
    assert!(
        shell
            .commands()
            .iter()
            .any(|c| matches!(c, ShellCommand::DeleteModel(_)))
    );
}

#[gpui_kit::test]
fn post_process_hub_renders_litert_cli_and_tts(cx: &mut TestAppContext) {
    let mut shell = open_tall(cx, populated());
    shell.run(|view, window, cx| view.show_models(ModelsTab::PostProcess, window, cx));
    shell.expect_on_screen("card-litert");
    shell.expect_on_screen("card-cli-agents");
    shell.expect_on_screen("card-llama");
    shell.run(|view, window, cx| view.show_models(ModelsTab::Voice, window, cx));
    shell.expect_on_screen("card-tts");
}
