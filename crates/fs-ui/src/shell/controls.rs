//! The shell's long-lived child entities: text fields and value ladders.

use std::rc::Rc;

use gpui_kit::component::input::{InputEvent, InputState, TextareaState};
use gpui_kit::{AppContext as _, Context, Entity, Subscription, Window};

use super::UltimateShellView;
use super::state::{HotkeySlot, ShellSnapshot};
use crate::theme::ThemeTokens;
use crate::value_ladder::{LadderSpec, ValueLadder, tidy};

/// A number the shell sets with a ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dial {
    VadThreshold,
    VadPrefill,
    VadHang,
    DenoiseStrength,
    ChimeVolume,
    UiScale,
    RetentionDays,
    LiveChunkMinutes,
    SegmentMinutes,
    StreamingPause,
    ContextChunks,
    LlamaTemperature,
    AgyTimeout,
    TtsSpeed,
    WaveSamples,
}

impl Dial {
    const ALL: [Self; 15] = [
        Self::VadThreshold,
        Self::VadPrefill,
        Self::VadHang,
        Self::DenoiseStrength,
        Self::ChimeVolume,
        Self::UiScale,
        Self::RetentionDays,
        Self::LiveChunkMinutes,
        Self::SegmentMinutes,
        Self::StreamingPause,
        Self::ContextChunks,
        Self::LlamaTemperature,
        Self::AgyTimeout,
        Self::TtsSpeed,
        Self::WaveSamples,
    ];

    fn index(self) -> usize {
        Self::ALL.iter().position(|dial| *dial == self).unwrap_or(0)
    }

    fn spec(self) -> LadderSpec {
        let (id, label, range, step, decimals, unit, presets): (
            &'static str,
            &'static str,
            (f64, f64),
            f64,
            u32,
            &'static str,
            &[f64],
        ) = match self {
            Self::VadThreshold => (
                "shell-vad-threshold",
                "Threshold",
                (0.05, 0.95),
                0.01,
                2,
                "",
                &[0.3, 0.5, 0.7],
            ),
            Self::VadPrefill => (
                "shell-vad-prefill",
                "Prefill",
                (0.0, 2000.0),
                50.0,
                0,
                " ms",
                &[150.0, 450.0],
            ),
            Self::VadHang => (
                "shell-vad-hang",
                "Hang time",
                (0.0, 5000.0),
                50.0,
                0,
                " ms",
                &[450.0, 1650.0],
            ),
            Self::DenoiseStrength => (
                "shell-denoise",
                "Strength",
                (0.0, 1.0),
                0.05,
                2,
                "",
                &[0.5, 1.0],
            ),
            Self::ChimeVolume => (
                "shell-chime-volume",
                "Volume",
                (0.0, 1.0),
                0.05,
                2,
                "",
                &[0.3, 0.6, 1.0],
            ),
            Self::UiScale => (
                "shell-ui-scale",
                "UI scale",
                (0.7, 1.6),
                0.05,
                2,
                "x",
                &[0.85, 1.0, 1.25],
            ),
            Self::RetentionDays => (
                "shell-retention",
                "Keep for",
                (1.0, 365.0),
                1.0,
                0,
                " days",
                &[30.0, 90.0, 365.0],
            ),
            Self::LiveChunkMinutes => (
                "shell-live-chunk",
                "Chunk",
                (1.0, 60.0),
                1.0,
                0,
                " min",
                &[5.0, 15.0],
            ),
            Self::SegmentMinutes => (
                "shell-segment",
                "Segment",
                (1.0, 60.0),
                1.0,
                0,
                " min",
                &[5.0, 10.0],
            ),
            Self::StreamingPause => (
                "shell-stream-pause",
                "Pause",
                (100.0, 10_000.0),
                100.0,
                0,
                " ms",
                &[500.0, 1000.0],
            ),
            Self::ContextChunks => (
                "shell-stream-context",
                "Context",
                (0.0, 3.0),
                1.0,
                0,
                " chunks",
                &[0.0, 1.0, 3.0],
            ),
            Self::LlamaTemperature => (
                "shell-llama-temp",
                "Temperature",
                (0.0, 2.0),
                0.05,
                2,
                "",
                &[0.05, 0.7],
            ),
            Self::AgyTimeout => (
                "shell-agy-timeout",
                "CLI timeout",
                (5.0, 600.0),
                5.0,
                0,
                " s",
                &[30.0, 60.0, 120.0],
            ),
            Self::TtsSpeed => (
                "shell-tts-speed",
                "Speech rate",
                (0.5, 2.0),
                0.05,
                2,
                "x",
                &[0.8, 1.0, 1.25, 1.5],
            ),
            Self::WaveSamples => (
                "shell-wave-samples",
                "Wave window",
                (256.0, 16_384.0),
                256.0,
                0,
                " smp",
                &[1024.0, 4096.0],
            ),
        };
        LadderSpec {
            id,
            label: label.into(),
            min: range.0,
            max: range.1,
            step,
            decimals,
            unit,
            is_whole: decimals == 0,
            presets: presets.to_vec(),
        }
    }

    /// The value the ladder shows for `snapshot`.
    pub(super) fn value_in(self, snapshot: &ShellSnapshot) -> f64 {
        let settings = &snapshot.settings;
        match self {
            Self::VadThreshold => tidy(settings.input.vad_threshold),
            Self::VadPrefill => f64::from(snapshot.vad_prefill_ms),
            Self::VadHang => f64::from(snapshot.vad_hang_ms),
            Self::DenoiseStrength => tidy(settings.input.denoise_strength),
            Self::ChimeVolume => tidy(settings.app.audio_feedback_volume),
            Self::UiScale => tidy(settings.interface.scale),
            Self::RetentionDays => f64::from(settings.app.history_retention_days),
            Self::LiveChunkMinutes => f64::from(settings.live_mode.chunk_minutes),
            Self::SegmentMinutes => f64::from(settings.file_transcription.max_segment_minutes),
            Self::StreamingPause => f64::from(settings.multi_stt.streaming_pause_ms),
            Self::ContextChunks => f64::from(settings.multi_stt.streaming_context_chunks),
            Self::LlamaTemperature => tidy(settings.llama.temperature),
            Self::AgyTimeout => snapshot.settings.cli_agent.agy_timeout_secs as f64,
            Self::TtsSpeed => tidy(settings.tts.speed),
            Self::WaveSamples => f64::from(settings.overlay_scope.wave_samples),
        }
    }
}

/// One ladder per [`Dial`].
pub(super) struct Dials {
    ladders: Vec<Entity<ValueLadder>>,
}

impl Dials {
    pub(super) fn new(
        snapshot: &ShellSnapshot,
        tokens: ThemeTokens,
        cx: &mut Context<UltimateShellView>,
    ) -> Self {
        let ladders = Dial::ALL
            .into_iter()
            .map(|dial| {
                let view = cx.entity().downgrade();
                let value = dial.value_in(snapshot);
                cx.new(|cx| {
                    ValueLadder::new(
                        dial.spec(),
                        value,
                        tokens,
                        Rc::new(move |value, window, cx| {
                            let _ = view.update(cx, |this, cx| {
                                this.turn_dial(dial, value, window, cx);
                            });
                        }),
                        cx,
                    )
                })
            })
            .collect();
        Self { ladders }
    }

    pub(super) fn ladder(&self, dial: Dial) -> Entity<ValueLadder> {
        self.ladders[dial.index()].clone()
    }

    /// Shows the snapshot's values. Never call this from inside a ladder's own callback.
    pub(super) fn sync(&self, snapshot: &ShellSnapshot, cx: &mut Context<UltimateShellView>) {
        for (dial, ladder) in Dial::ALL.into_iter().zip(&self.ladders) {
            let value = dial.value_in(snapshot);
            ladder.update(cx, |ladder, cx| ladder.set_value(value, cx));
        }
    }

    pub(super) fn set_tokens(&self, tokens: ThemeTokens, cx: &mut Context<UltimateShellView>) {
        for ladder in &self.ladders {
            ladder.update(cx, |ladder, cx| ladder.set_tokens(tokens, cx));
        }
    }
}

/// Every text field of the shell.
pub(super) struct Fields {
    pub palette: Entity<InputState>,
    pub log_search: Entity<InputState>,
    pub history_search: Entity<InputState>,
    pub model_search: Entity<InputState>,
    pub fix_take: Entity<InputState>,
    pub custom_word: Entity<InputState>,
    pub app_rule: Entity<InputState>,
    pub language: Entity<InputState>,
    pub accent: Entity<InputState>,
    pub ui_font: Entity<InputState>,
    pub mono_font: Entity<InputState>,
    pub passphrase: Entity<InputState>,
    pub passphrase_confirm: Entity<InputState>,
    pub note_title: Entity<InputState>,
    pub note_tags: Entity<InputState>,
    pub note_body: Entity<TextareaState>,
    pub merge_prompt: Entity<TextareaState>,
    pub provider_url: Entity<InputState>,
    pub provider_key: Entity<InputState>,
    pub provider_model: Entity<InputState>,
    pub prompt_name: Entity<InputState>,
    pub prompt_body: Entity<TextareaState>,
    pub llama_model: Entity<InputState>,
    pub llama_port: Entity<InputState>,
    pub litert_model: Entity<InputState>,
    pub litert_port: Entity<InputState>,
    pub tts_test_text: Entity<InputState>,
    /// In the order of [`HotkeySlot::ALL`].
    pub hotkeys: Vec<Entity<InputState>>,
}

fn field(
    placeholder: &'static str,
    value: &str,
    window: &mut Window,
    cx: &mut Context<UltimateShellView>,
) -> Entity<InputState> {
    let value = value.to_owned();
    cx.new(|cx| {
        let mut state = InputState::new(window, cx).placeholder(placeholder);
        state.set_value(value, window, cx);
        state
    })
}

/// The hotkey `slot` is bound to.
pub(super) fn hotkey_of(snapshot: &ShellSnapshot, slot: HotkeySlot) -> String {
    let input = &snapshot.settings.input;
    match slot {
        HotkeySlot::Transcribe => input.hotkey.clone(),
        HotkeySlot::Cancel => input.cancel_hotkey.clone(),
        HotkeySlot::PostProcess => input.post_process_hotkey.clone().unwrap_or_default(),
        HotkeySlot::MultiStt => input.multi_stt_hotkey.clone().unwrap_or_default(),
        HotkeySlot::LiveMode => input
            .live_mode_hotkey
            .clone()
            .unwrap_or_else(|| snapshot.live_mode_hotkey.clone()),
        HotkeySlot::FixLastTake => input
            .fix_last_take_hotkey
            .clone()
            .unwrap_or_else(|| snapshot.fix_last_take_hotkey.clone()),
    }
}

/// The merge prompt's text, empty when the user cleared it.
fn merge_prompt_of(snapshot: &ShellSnapshot) -> String {
    snapshot
        .settings
        .multi_stt
        .merge_prompt
        .as_ref()
        .map(|prompt| prompt.prompt.clone())
        .unwrap_or_default()
}

fn active_provider_fields(snapshot: &ShellSnapshot) -> (String, String) {
    let text = &snapshot.settings.text;
    let Some(pid) = text.post_process_provider_id.as_deref() else {
        return (String::new(), String::new());
    };
    let url = text
        .post_process_providers
        .iter()
        .find(|p| p.id == pid)
        .map(|p| p.base_url.clone())
        .unwrap_or_default();
    let model = text
        .post_process_models
        .get(pid)
        .cloned()
        .unwrap_or_default();
    (url, model)
}

fn active_note_meta(snapshot: &ShellSnapshot) -> (String, String) {
    let Some(open) = &snapshot.recall.open else {
        return (String::new(), String::new());
    };
    let Some(meta) = snapshot.recall.notes.iter().find(|n| n.id == open.id) else {
        return (String::new(), String::new());
    };
    (meta.title.clone(), meta.tags.join(", "))
}

impl Fields {
    pub(super) fn new(
        snapshot: &ShellSnapshot,
        window: &mut Window,
        cx: &mut Context<UltimateShellView>,
    ) -> Self {
        let settings = &snapshot.settings;
        let hotkeys = HotkeySlot::ALL
            .into_iter()
            .map(|slot| field("Not bound", &hotkey_of(snapshot, slot), window, cx))
            .collect();
        let (note_title_val, note_tags_val) = active_note_meta(snapshot);
        let note_text = snapshot
            .recall
            .open
            .as_ref()
            .map(|note| note.body.clone())
            .unwrap_or_default();
        let note_body = cx.new(|cx| {
            let mut state = TextareaState::new(window, cx)
                .placeholder("Write the note in Markdown")
                .rows(10)
                .soft_wrap(true);
            state.set_value(note_text, window, cx);
            state
        });
        let prompt_text = merge_prompt_of(snapshot);
        let merge_prompt = cx.new(|cx| {
            let mut state = TextareaState::new(window, cx)
                .placeholder("Merge prompt; ${output} is the primary model's text")
                .rows(8)
                .soft_wrap(true);
            state.set_value(prompt_text, window, cx);
            state
        });
        let (provider_url_val, provider_model_val) = active_provider_fields(snapshot);
        let prompt_body = cx.new(|cx| {
            TextareaState::new(window, cx)
                .placeholder("Prompt template; use ${output} for the transcript")
                .rows(5)
                .soft_wrap(true)
        });
        let passphrase = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Vault passphrase")
                .masked(true)
        });
        let passphrase_confirm = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Confirm passphrase")
                .masked(true)
        });
        let provider_key = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Paste API key (stored securely)")
                .masked(true)
        });
        Self {
            palette: field("Type a command or a page", "", window, cx),
            log_search: field("Find in the log", "", window, cx),
            history_search: field("Search transcripts", "", window, cx),
            model_search: field("Search models by name, id, or language", "", window, cx),
            fix_take: field("Type the correct text, then Enter", "", window, cx),
            custom_word: field("Add a word, then Enter", "", window, cx),
            app_rule: field("Application executable (e.g. Code.exe)", "", window, cx),
            language: field("Language code, e.g. fr", "", window, cx),
            accent: field("#1fe0ff", "", window, cx),
            ui_font: field("Interface font", &settings.typography.ui, window, cx),
            mono_font: field("Mono font", &settings.typography.mono, window, cx),
            passphrase,
            passphrase_confirm,
            note_title: field("Note title", &note_title_val, window, cx),
            note_tags: field("Tags (comma separated)", &note_tags_val, window, cx),
            note_body,
            merge_prompt,
            provider_url: field("https://api.openai.com/v1", &provider_url_val, window, cx),
            provider_key,
            provider_model: field("Model id", &provider_model_val, window, cx),
            prompt_name: field("Prompt name", "", window, cx),
            prompt_body,
            llama_model: field(
                "Path to a GGUF model",
                settings.llama.model_path.as_deref().unwrap_or(""),
                window,
                cx,
            ),
            llama_port: field("Port", &settings.llama.port.to_string(), window, cx),
            litert_model: field(
                "Path to a .litertlm model",
                settings.litert.model_path.as_deref().unwrap_or(""),
                window,
                cx,
            ),
            litert_port: field("Port", &settings.litert.port.to_string(), window, cx),
            tts_test_text: field(
                "Sample phrase to speak",
                "Voice synthesis is ready.",
                window,
                cx,
            ),
            hotkeys,
        }
    }

    /// Wires the fields to the view.
    pub(super) fn subscribe(
        &self,
        window: &mut Window,
        cx: &mut Context<UltimateShellView>,
    ) -> Vec<Subscription> {
        let mut subscriptions = vec![
            on_change(&self.palette, window, cx, UltimateShellView::palette_typed),
            on_change(&self.log_search, window, cx, UltimateShellView::redraw),
            on_change(&self.model_search, window, cx, UltimateShellView::redraw),
            on_change(
                &self.history_search,
                window,
                cx,
                UltimateShellView::search_typed,
            ),
            on_enter(&self.fix_take, window, cx, UltimateShellView::fix_last_take),
            on_enter(
                &self.custom_word,
                window,
                cx,
                UltimateShellView::add_custom_word,
            ),
            on_enter(&self.app_rule, window, cx, UltimateShellView::add_app_rule),
            on_enter(&self.language, window, cx, UltimateShellView::add_language),
            on_enter(
                &self.accent,
                window,
                cx,
                UltimateShellView::apply_typed_accent,
            ),
            on_enter(&self.ui_font, window, cx, UltimateShellView::apply_fonts),
            on_enter(&self.mono_font, window, cx, UltimateShellView::apply_fonts),
            on_enter(
                &self.passphrase,
                window,
                cx,
                UltimateShellView::unlock_recall,
            ),
            on_enter(
                &self.passphrase_confirm,
                window,
                cx,
                UltimateShellView::encrypt_recall,
            ),
            on_enter(
                &self.note_title,
                window,
                cx,
                UltimateShellView::save_note_meta,
            ),
            on_enter(
                &self.note_tags,
                window,
                cx,
                UltimateShellView::save_note_meta,
            ),
            on_enter(
                &self.provider_url,
                window,
                cx,
                UltimateShellView::apply_provider_fields,
            ),
            on_enter(
                &self.provider_model,
                window,
                cx,
                UltimateShellView::apply_provider_fields,
            ),
            on_enter(
                &self.provider_key,
                window,
                cx,
                UltimateShellView::apply_provider_key,
            ),
            on_enter(
                &self.llama_model,
                window,
                cx,
                UltimateShellView::apply_llama_fields,
            ),
            on_enter(
                &self.llama_port,
                window,
                cx,
                UltimateShellView::apply_llama_fields,
            ),
            on_enter(
                &self.litert_model,
                window,
                cx,
                UltimateShellView::apply_litert_fields,
            ),
            on_enter(
                &self.litert_port,
                window,
                cx,
                UltimateShellView::apply_litert_fields,
            ),
            on_enter(
                &self.tts_test_text,
                window,
                cx,
                UltimateShellView::speak_sample_text,
            ),
        ];
        for (slot, input) in HotkeySlot::ALL.into_iter().zip(&self.hotkeys) {
            subscriptions.push(cx.subscribe_in(
                input,
                window,
                move |view, _, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. }) {
                        view.commit_hotkey(slot, window, cx);
                    }
                },
            ));
        }
        subscriptions
    }

    /// Writes the snapshot into the fields, leaving a field the user is in untouched.
    pub(super) fn sync(
        &self,
        snapshot: &ShellSnapshot,
        window: &mut Window,
        cx: &mut Context<UltimateShellView>,
    ) {
        let settings = &snapshot.settings;
        let (provider_url, provider_model) = active_provider_fields(snapshot);
        let (note_title, note_tags) = active_note_meta(snapshot);
        let mut pairs: Vec<(&Entity<InputState>, String)> = vec![
            (&self.ui_font, settings.typography.ui.clone()),
            (&self.mono_font, settings.typography.mono.clone()),
            (&self.provider_url, provider_url),
            (&self.provider_model, provider_model),
            (&self.note_title, note_title),
            (&self.note_tags, note_tags),
            (
                &self.llama_model,
                settings.llama.model_path.clone().unwrap_or_default(),
            ),
            (&self.llama_port, settings.llama.port.to_string()),
            (
                &self.litert_model,
                settings.litert.model_path.clone().unwrap_or_default(),
            ),
            (&self.litert_port, settings.litert.port.to_string()),
        ];
        for (slot, input) in HotkeySlot::ALL.into_iter().zip(&self.hotkeys) {
            pairs.push((input, hotkey_of(snapshot, slot)));
        }
        for (input, value) in pairs {
            write_if_idle(input, value, window, cx);
        }
        let prompt = merge_prompt_of(snapshot);
        {
            use gpui_kit::Focusable as _;
            if !self
                .merge_prompt
                .read(cx)
                .focus_handle(cx)
                .is_focused(window)
            {
                self.merge_prompt.update(cx, |state, cx| {
                    if state.value().as_ref() != prompt.as_str() {
                        state.set_value(prompt, window, cx);
                    }
                });
            }
        }
    }
}

fn write_if_idle(
    input: &Entity<InputState>,
    value: String,
    window: &mut Window,
    cx: &mut Context<UltimateShellView>,
) {
    use gpui_kit::Focusable as _;
    if input.read(cx).focus_handle(cx).is_focused(window) {
        return;
    }
    input.update(cx, |state, cx| {
        if state.value().as_ref() != value.as_str() {
            state.set_value(value, window, cx);
        }
    });
}

type FieldAction = fn(&mut UltimateShellView, &mut Window, &mut Context<UltimateShellView>);

fn on_change(
    input: &Entity<InputState>,
    window: &mut Window,
    cx: &mut Context<UltimateShellView>,
    action: FieldAction,
) -> Subscription {
    cx.subscribe_in(
        input,
        window,
        move |view, _, event: &InputEvent, window, cx| {
            if matches!(event, InputEvent::Change) {
                action(view, window, cx);
            }
        },
    )
}

fn on_enter(
    input: &Entity<InputState>,
    window: &mut Window,
    cx: &mut Context<UltimateShellView>,
    action: FieldAction,
) -> Subscription {
    cx.subscribe_in(
        input,
        window,
        move |view, _, event: &InputEvent, window, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                action(view, window, cx);
            }
        },
    )
}
