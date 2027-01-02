//! Workspace 1, Dictate: press-to-bind hotkeys, live level/VAD check, language,
//! insertion rules, per-app rules and Fix-Last-Take.

use fs_settings::{ActivationMode, AfterInsert, AppOverride, InsertMethod};
use gpui_kit::component::IconName;
use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
    Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::controls::hotkey_of;
use super::parts;
use super::state::{
    FixRecord, HotkeySlot, SettingChange, ShellCommand, language_name, learned_words,
    parse_hotkey_caps, parse_list,
};

/// How many corrections the page lists.
const LISTED_FIXES: usize = 6;

const ACTIVATIONS: [(ActivationMode, &str, &str); 3] = [
    (ActivationMode::Toggle, "Toggle", "activation-toggle"),
    (ActivationMode::Hold, "Hold", "activation-hold"),
    (ActivationMode::Both, "Both", "activation-both"),
];

const INSERT_METHODS: [(InsertMethod, &str, &str); 5] = [
    (InsertMethod::PasteRestore, "Ctrl+V", "paste-ctrl-v"),
    (InsertMethod::PasteKeep, "Ctrl+V, keep", "paste-keep"),
    (InsertMethod::Type, "Direct", "paste-direct"),
    (
        InsertMethod::DirectStreaming,
        "Direct streaming",
        "paste-streaming",
    ),
    (InsertMethod::None, "Clipboard only", "paste-clipboard-only"),
];

const AFTER_INSERTS: [(AfterInsert, &str, &str); 4] = [
    (AfterInsert::Nothing, "Nothing", "after-nothing"),
    (AfterInsert::Space, "Space", "after-space"),
    (AfterInsert::Newline, "Newline", "after-newline"),
    (AfterInsert::Enter, "Press Enter", "after-enter"),
];

const QUICK_LANGUAGES: [&str; 8] = ["auto", "en", "fr", "de", "es", "zh", "ja", "ko"];

fn insert_label(method: InsertMethod) -> &'static str {
    INSERT_METHODS
        .into_iter()
        .find(|(have, _, _)| *have == method)
        .map_or("?", |(_, label, _)| label)
}

fn after_label(after: AfterInsert) -> &'static str {
    AFTER_INSERTS
        .into_iter()
        .find(|(have, _, _)| *have == after)
        .map_or("?", |(_, label, _)| label)
}

/// The next choice of an override: inherit, then each value, then inherit again.
fn next_override<T: Copy + PartialEq>(current: Option<T>, choices: &[T]) -> Option<T> {
    match current {
        None => choices.first().copied(),
        Some(value) => choices
            .iter()
            .position(|choice| *choice == value)
            .and_then(|at| choices.get(at + 1))
            .copied(),
    }
}

fn override_text(name: &str, value: Option<&str>) -> String {
    format!("{name}: {}", value.unwrap_or("inherit"))
}

impl UltimateShellView {
    pub(super) fn render_dictate(&self, cx: &Context<Self>) -> Div {
        parts::column()
            .child(self.hotkey_card(cx))
            .child(self.dictate_level_card(cx))
            .child(self.dictate_language_card(cx))
            .child(self.insert_card(cx))
            .child(self.fix_card(cx))
            .child(self.words_card(cx))
            .child(self.app_rules_card(cx))
    }

    fn hotkey_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let recording = self.snapshot.hotkey_recording.as_ref();
        let rows = HotkeySlot::ALL
            .into_iter()
            .enumerate()
            .map(|(index, slot)| {
                let bound = hotkey_of(&self.snapshot, slot);
                let is_recording = recording.is_some_and(|r| r.slot == slot);
                let live_keys = recording
                    .filter(|r| r.slot == slot)
                    .map(|r| r.live_keys.as_str())
                    .unwrap_or("");
                let error = self.snapshot.hotkey_errors.get(&slot).cloned().or_else(|| {
                    recording
                        .filter(|r| r.slot == slot)
                        .and_then(|r| r.error.clone())
                });

                let caps_el = if is_recording {
                    let live_caps = parse_hotkey_caps(live_keys);
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(parts::sz(4.0))
                        .when(live_caps.is_empty(), |r| {
                            r.child(
                                parts::note("Listening… press keys, Esc to cancel", &tokens)
                                    .text_color(tokens.accent),
                            )
                        })
                        .children(live_caps.into_iter().map(parts::keycap))
                } else {
                    let caps = parse_hotkey_caps(&bound);
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(parts::sz(4.0))
                        .when(caps.is_empty(), |r| {
                            r.child(parts::note("Not bound", &tokens))
                        })
                        .children(caps.into_iter().map(parts::keycap))
                };

                let record_btn = if is_recording {
                    parts::button_with(
                        format!("hotkey-record-{index}"),
                        "Cancel",
                        Some(IconName::Close),
                        parts::ButtonVariant::Danger,
                        tokens.danger,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.snapshot.hotkey_recording = None;
                        this.emit(ShellCommand::CancelHotkeyRecord);
                        cx.notify();
                    }))
                } else {
                    parts::button(
                        format!("hotkey-record-{index}"),
                        "Record",
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.snapshot.hotkey_errors.remove(&slot);
                        this.snapshot.hotkey_recording = Some(super::state::HotkeyRecordingState {
                            slot,
                            live_keys: String::new(),
                            error: None,
                        });
                        this.emit(ShellCommand::StartHotkeyRecord(slot));
                        cx.notify();
                    }))
                };

                let clear_btn = (!bound.is_empty() && !is_recording).then(|| {
                    parts::icon_button(
                        format!("hotkey-clear-{index}"),
                        IconName::Close,
                        tokens.warning,
                        "Clear binding",
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.snapshot.hotkey_errors.remove(&slot);
                        match slot {
                            HotkeySlot::LiveMode => this.snapshot.live_mode_hotkey.clear(),
                            HotkeySlot::FixLastTake => this.snapshot.fix_last_take_hotkey.clear(),
                            _ => {}
                        }
                        this.commit(SettingChange::Hotkey(slot, String::new()), cx);
                    }))
                });

                parts::column()
                    .gap(parts::sz(3.0))
                    .child(
                        parts::field(slot.label(), &tokens)
                            .child(
                                div()
                                    .debug_selector(move || format!("hotkey-{index}"))
                                    .min_w(parts::sz(180.0))
                                    .min_h(parts::sz(28.0))
                                    .px(parts::sz(8.0))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .bg(tokens.raised)
                                    .border_1()
                                    .border_color(if is_recording {
                                        tokens.accent
                                    } else if error.is_some() {
                                        tokens.danger
                                    } else {
                                        tokens.hairline
                                    })
                                    .rounded(px(tokens.radius))
                                    .child(caps_el),
                            )
                            .child(record_btn)
                            .children(clear_btn),
                    )
                    .when_some(error, |col, msg| {
                        col.child(div().pl(parts::sz(140.0)).child(parts::status_badge(
                            msg,
                            tokens.danger,
                            &tokens,
                        )))
                    })
            });

        let activation = self.snapshot.settings.input.activation;
        let modes = ACTIVATIONS.into_iter().map(|(mode, label, selector)| {
            parts::chip(selector, label, mode == activation, &tokens).on_click(
                cx.listener(move |this, _, _, cx| this.commit(SettingChange::Activation(mode), cx)),
            )
        });
        let pre_roll = self.snapshot.settings.input.pre_roll_enabled;
        parts::card_header(
            "card-hotkeys",
            "Global hotkeys",
            "Click Record and press your chord — releases commit immediately, Esc cancels.",
            None,
            &tokens,
        )
        .children(rows)
        .child(parts::hairline(&tokens))
        .child(parts::field("Activation", &tokens).children(modes))
        .child(
            parts::toggle(
                "dictate-pre-roll",
                "Keep the last 2 s before the hotkey (pre-roll)",
                pre_roll,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::PreRoll(!pre_roll), cx);
            })),
        )
    }

    fn dictate_level_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let input = &self.snapshot.settings.input;
        let (strip, test_btn) = parts::level_vad_meter(
            "dictate",
            self.snapshot.input_level,
            self.snapshot.peak_level,
            input.vad_threshold,
            self.snapshot.is_speaking,
            self.snapshot.mic_test_active,
            &self.faces.mono,
            &tokens,
        );
        let btn = test_btn.on_click(cx.listener(|this, _, _, cx| {
            this.snapshot.mic_test_active = !this.snapshot.mic_test_active;
            this.emit(ShellCommand::ToggleMicTest);
            cx.notify();
        }));
        parts::card_header(
            "card-dictate-level",
            "Microphone level & VAD check",
            "Amber line marks the VAD threshold; microphone stays closed unless testing or recording.",
            Some(div().child(btn)),
            &tokens,
        )
        .child(strip)
    }

    fn dictate_language_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let selected = self.snapshot.settings.recognition.selected_language.clone();
        let translate = self.snapshot.settings.recognition.translate_to_english;
        let chips = QUICK_LANGUAGES.into_iter().map(|code| {
            let is_on = selected.eq_ignore_ascii_case(code);
            parts::chip(
                format!("dictate-lang-{code}"),
                language_name(code),
                is_on,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::SelectedLanguage(code.to_owned()), cx);
            }))
        });
        parts::card_header(
            "card-dictate-lang",
            "Recognition language",
            "Choose a primary spoken language or let the model auto-detect it.",
            None,
            &tokens,
        )
        .child(parts::field("Primary", &tokens).children(chips))
        .child(
            parts::toggle(
                "dictate-translate-en",
                "Translate speech to English",
                translate,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::TranslateToEnglish(!translate), cx);
            })),
        )
    }

    fn insert_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let text = &self.snapshot.settings.text;
        let method = text.insert_method;
        let after = text.after_insert;
        let fillers = text.remove_fillers;
        let methods = INSERT_METHODS.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == method, &tokens).on_click(cx.listener(
                move |this, _, _, cx| this.commit(SettingChange::InsertMethod(choice), cx),
            ))
        });
        let afters = AFTER_INSERTS.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == after, &tokens).on_click(cx.listener(
                move |this, _, _, cx| this.commit(SettingChange::AfterInsert(choice), cx),
            ))
        });
        parts::card_header(
            "card-insert",
            "Insert text",
            "Choose how recognized text lands in the focused window.",
            None,
            &tokens,
        )
        .child(parts::field("Method", &tokens).children(methods))
        .child(parts::field("Then", &tokens).children(afters))
        .child(
            parts::toggle("dictate-fillers", "Remove filler words", fillers, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::RemoveFillers(!fillers), cx);
                }),
            ),
        )
    }

    fn fix_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let last = &self.snapshot.last_take_text;
        let history = self
            .snapshot
            .fix_history
            .iter()
            .rev()
            .take(LISTED_FIXES)
            .map(|fix| {
                let learned = if fix.learned.is_empty() {
                    String::new()
                } else {
                    format!("  (learned {})", fix.learned.join(", "))
                };
                parts::note(format!("{} → {}{learned}", fix.before, fix.after), &tokens)
            });
        parts::card_header(
            "card-fix",
            "Fix-Last-Take",
            "Correct the last dictation and automatically add new vocabulary words.",
            None,
            &tokens,
        )
        .child(parts::text(
            if last.is_empty() {
                "No take yet".to_owned()
            } else {
                last.clone()
            },
            &tokens,
        ))
        .child(
            parts::row()
                .child(
                    div()
                        .debug_selector(|| "fix-input".to_owned())
                        .flex_1()
                        .min_w(px(0.0))
                        .child(Input::new(&self.fields.fix_take)),
                )
                .child(
                    parts::button_with(
                        "fix-apply",
                        "Apply",
                        Some(IconName::Check),
                        parts::ButtonVariant::Primary,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.fix_last_take(window, cx))),
                ),
        )
        .children(history)
    }

    fn words_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let words =
            self.snapshot
                .settings
                .recognition
                .custom_words
                .iter()
                .enumerate()
                .map(|(index, word)| {
                    parts::chip(format!("word-{index}"), format!("{word} ×"), false, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut words = this.snapshot.settings.recognition.custom_words.clone();
                            if index < words.len() {
                                words.remove(index);
                                this.commit(SettingChange::CustomWords(words), cx);
                            }
                        }))
                });
        parts::card_header(
            "card-words",
            "Custom vocabulary",
            "Names, acronyms and domain terms biased during recognition.",
            None,
            &tokens,
        )
        .child(parts::row().gap(parts::sz(4.0)).children(words))
        .child(
            div()
                .debug_selector(|| "word-input".to_owned())
                .w(parts::sz(280.0))
                .child(Input::new(&self.fields.custom_word)),
        )
    }

    fn app_rules_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let rules = self
            .snapshot
            .settings
            .apps
            .iter()
            .enumerate()
            .map(|(index, (app, rule))| {
                let rule = *rule;
                let insert = app.clone();
                let after = app.clone();
                let cleanup = app.clone();
                let fillers = app.clone();
                let remove = app.clone();
                let flag = |value: Option<bool>| value.map(|on| if on { "on" } else { "off" });
                parts::row()
                    .child(
                        div()
                            .w(parts::sz(132.0))
                            .flex_none()
                            .child(parts::text(app.clone(), &tokens)),
                    )
                    .child(
                        parts::button(
                            format!("rule-insert-{index}"),
                            override_text("insert", rule.insert_method.map(insert_label)),
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let choices = INSERT_METHODS.map(|(method, _, _)| method);
                            this.set_rule(&insert, cx, |rule| {
                                rule.insert_method = next_override(rule.insert_method, &choices);
                            });
                        })),
                    )
                    .child(
                        parts::button(
                            format!("rule-after-{index}"),
                            override_text("then", rule.after_insert.map(after_label)),
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let choices = AFTER_INSERTS.map(|(after, _, _)| after);
                            this.set_rule(&after, cx, |rule| {
                                rule.after_insert = next_override(rule.after_insert, &choices);
                            });
                        })),
                    )
                    .child(
                        parts::button(
                            format!("rule-cleanup-{index}"),
                            override_text("cleanup", flag(rule.cleanup_enabled)),
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.set_rule(&cleanup, cx, |rule| {
                                rule.cleanup_enabled =
                                    next_override(rule.cleanup_enabled, &[true, false]);
                            });
                        })),
                    )
                    .child(
                        parts::button(
                            format!("rule-fillers-{index}"),
                            override_text("fillers", flag(rule.remove_fillers)),
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.set_rule(&fillers, cx, |rule| {
                                rule.remove_fillers =
                                    next_override(rule.remove_fillers, &[true, false]);
                            });
                        })),
                    )
                    .child(
                        parts::button_with(
                            format!("rule-remove-{index}"),
                            "Remove",
                            Some(IconName::Delete),
                            parts::ButtonVariant::Danger,
                            tokens.danger,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.commit(
                                SettingChange::AppRule {
                                    app: remove.clone(),
                                    rule: None,
                                },
                                cx,
                            );
                        })),
                    )
            });
        parts::card_header(
            "card-rules",
            "Per-app rules",
            "Override insertion, cleanup and filler removal for specific applications.",
            None,
            &tokens,
        )
        .children(rules)
        .child(
            div()
                .debug_selector(|| "rule-input".to_owned())
                .w(parts::sz(280.0))
                .child(Input::new(&self.fields.app_rule)),
        )
    }

    /// Edits the rule of `app` and keeps it.
    fn set_rule(&mut self, app: &str, cx: &mut Context<Self>, edit: impl FnOnce(&mut AppOverride)) {
        let mut rule = self
            .snapshot
            .settings
            .apps
            .get(app)
            .copied()
            .unwrap_or_default();
        edit(&mut rule);
        self.commit(
            SettingChange::AppRule {
                app: app.to_owned(),
                rule: Some(rule),
            },
            cx,
        );
    }

    pub(super) fn add_app_rule(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let app = self.fields.app_rule.read(cx).value().trim().to_owned();
        if app.is_empty() {
            return;
        }
        if !self.snapshot.settings.apps.contains_key(&app) {
            self.commit(
                SettingChange::AppRule {
                    app,
                    rule: Some(AppOverride::default()),
                },
                cx,
            );
        }
        self.fields
            .app_rule
            .update(cx, |state, cx| state.set_value("", window, cx));
    }

    pub(super) fn add_custom_word(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.fields.custom_word.read(cx).value();
        let mut words = self.snapshot.settings.recognition.custom_words.clone();
        let count = words.len();
        for word in parse_list(&typed) {
            if !words.iter().any(|have| have.eq_ignore_ascii_case(&word)) {
                words.push(word);
            }
        }
        if words.len() != count {
            self.commit(SettingChange::CustomWords(words), cx);
        }
        self.fields
            .custom_word
            .update(cx, |state, cx| state.set_value("", window, cx));
    }

    pub(super) fn commit_hotkey(
        &mut self,
        slot: HotkeySlot,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(input) = HotkeySlot::ALL
            .into_iter()
            .zip(&self.fields.hotkeys)
            .find_map(|(have, input)| (have == slot).then_some(input))
        else {
            return;
        };
        let binding = input.read(cx).value().trim().to_owned();
        match slot {
            HotkeySlot::LiveMode => self.snapshot.live_mode_hotkey.clone_from(&binding),
            HotkeySlot::FixLastTake => self.snapshot.fix_last_take_hotkey.clone_from(&binding),
            _ => {}
        }
        self.commit(SettingChange::Hotkey(slot, binding), cx);
        window.focus(&self.focus, cx);
    }

    /// Takes the typed correction of the last take and learns its new words.
    pub(super) fn fix_last_take(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.snapshot.last_take_text.is_empty() {
            return;
        }
        let replacement = self.fields.fix_take.read(cx).value().trim().to_owned();
        if replacement.is_empty() {
            return;
        }
        let before = std::mem::replace(&mut self.snapshot.last_take_text, replacement.clone());
        let learned = learned_words(&before, &replacement);
        if !before.is_empty() && !learned.is_empty() {
            let mut words = self.snapshot.settings.recognition.custom_words.clone();
            for word in &learned {
                if !words.iter().any(|have| have.eq_ignore_ascii_case(word)) {
                    words.push(word.clone());
                }
            }
            self.commit(SettingChange::CustomWords(words), cx);
        }
        self.snapshot.fix_history.push(FixRecord {
            learned: if before.is_empty() {
                Vec::new()
            } else {
                learned
            },
            before,
            after: replacement.clone(),
        });
        self.emit(ShellCommand::FixLastTake { replacement });
        self.fields
            .fix_take
            .update(cx, |state, cx| state.set_value("", window, cx));
        cx.notify();
    }
}
