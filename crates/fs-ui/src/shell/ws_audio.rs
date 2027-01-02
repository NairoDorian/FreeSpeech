//! Workspace 4, Audio & Pipeline: the microphone, shared live level/VAD meter,
//! voice detection timing, RNNoise suppression, spoken languages and feedback chimes.

use fs_settings::{DenoiseMode, SoundTheme};
use gpui_kit::component::IconName;
use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
    Styled as _, Window, div,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{SettingChange, ShellCommand, language_name, parse_list};
use super::status_bar::denoise_label;

/// Common languages offered beside the field, displayed by human-readable name.
const COMMON_LANGUAGES: [(&str, &str); 6] = [
    ("en", "suggest-en"),
    ("fr", "suggest-fr"),
    ("de", "suggest-de"),
    ("es", "suggest-es"),
    ("zh", "suggest-zh"),
    ("ja", "suggest-ja"),
];

const CHIME_THEMES: [(SoundTheme, &str, &str); 3] = [
    (SoundTheme::Marimba, "Marimba", "chime-marimba"),
    (SoundTheme::Pop, "Pop", "chime-pop"),
    (SoundTheme::Custom, "Custom", "chime-custom"),
];

impl UltimateShellView {
    pub(super) fn render_audio(&self, cx: &Context<Self>) -> Div {
        parts::column()
            .child(self.device_card(cx))
            .child(self.vad_card(cx))
            .child(self.noise_card(cx))
            .child(self.language_card(cx))
            .child(self.feedback_card(cx))
    }

    fn device_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let chosen = self.snapshot.settings.input.microphone.clone();
        let default = parts::chip("mic-default", "System default", chosen.is_none(), &tokens)
            .on_click(cx.listener(|this, _, _, cx| {
                this.commit(SettingChange::Microphone(None), cx);
            }));
        let devices = self
            .snapshot
            .microphones
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let is_on = chosen.as_ref() == Some(name);
                let device = name.clone();
                parts::chip(format!("mic-{index}"), name.clone(), is_on, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::Microphone(Some(device.clone())), cx);
                    }),
                )
            });
        let (meter_strip, test_btn) = parts::level_vad_meter(
            "audio",
            self.snapshot.input_level,
            self.snapshot.peak_level,
            self.snapshot.settings.input.vad_threshold,
            self.snapshot.is_speaking,
            self.snapshot.mic_test_active,
            &self.faces.mono,
            &tokens,
        );
        let test_btn = test_btn.on_click(cx.listener(|this, _, _, cx| {
            this.snapshot.mic_test_active = !this.snapshot.mic_test_active;
            this.emit(ShellCommand::ToggleMicTest);
            cx.notify();
        }));
        parts::card_header(
            "card-device",
            "Input device",
            "Pick your microphone and test live input levels with the amber VAD threshold marker.",
            Some(div().child(test_btn)),
            &tokens,
        )
        .child(parts::row().child(default).children(devices))
        .child(meter_strip)
    }

    fn vad_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let enabled = self.snapshot.settings.input.vad_enabled;
        parts::card_header(
            "card-vad",
            "Voice activity detection",
            "Skip silent segments before decoding and tune lead-in / trailing margins.",
            None,
            &tokens,
        )
        .child(
            parts::toggle(
                "audio-vad",
                "Drop silence before decoding",
                enabled,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::VadEnabled(!enabled), cx);
            })),
        )
        .child(self.dials.ladder(Dial::VadThreshold))
        .child(self.dials.ladder(Dial::VadPrefill))
        .child(self.dials.ladder(Dial::VadHang))
    }

    fn noise_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let chosen = self.snapshot.settings.input.denoise;
        let modes = [
            (DenoiseMode::Off, "denoise-off"),
            (DenoiseMode::Standard, "denoise-standard"),
            (DenoiseMode::Aggressive, "denoise-aggressive"),
        ]
        .into_iter()
        .map(|(mode, selector)| {
            parts::chip(selector, denoise_label(mode), mode == chosen, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::Denoise(mode), cx);
                }),
            )
        });
        parts::card_header(
            "card-noise",
            "RNNoise suppression",
            "Suppress steady background noise (fans, keyboard, hum) before recognition.",
            None,
            &tokens,
        )
        .child(parts::row().children(modes))
        .child(self.dials.ladder(Dial::DenoiseStrength))
    }

    fn language_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let spoken = &self.snapshot.settings.recognition.spoken_languages;
        let chosen = spoken.iter().enumerate().map(|(index, code)| {
            let label = format!("{} ×", language_name(code));
            parts::chip(format!("language-{index}"), label, true, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut codes = this.snapshot.settings.recognition.spoken_languages.clone();
                    if index < codes.len() {
                        codes.remove(index);
                        this.commit(SettingChange::SpokenLanguages(codes), cx);
                    }
                },
            ))
        });
        let suggestions = COMMON_LANGUAGES
            .into_iter()
            .filter(|(code, _)| !spoken.iter().any(|have| have == code))
            .map(|(code, selector)| {
                parts::chip(selector, language_name(code), false, &tokens).on_click(cx.listener(
                    move |this, _, _, cx| this.add_language_codes(vec![code.to_owned()], cx),
                ))
            });
        parts::card_header(
            "card-languages",
            "Languages I speak",
            "Restrict auto-detection to the languages you actually dictate in.",
            None,
            &tokens,
        )
        .child(parts::row().children(chosen))
        .when(spoken.is_empty(), |card| {
            card.child(parts::note(
                "None listed: every language the model knows is allowed",
                &tokens,
            ))
        })
        .child(
            parts::row().children(suggestions).child(
                div()
                    .debug_selector(|| "language-input".to_owned())
                    .w(parts::sz(220.0))
                    .child(Input::new(&self.fields.language)),
            ),
        )
    }

    fn feedback_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let app = &self.snapshot.settings.app;
        let chimes = app.audio_feedback;
        let theme = app.sound_theme;
        let mute = app.mute_while_recording;
        let theme_chips = CHIME_THEMES.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, chimes && choice == theme, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    if !this.snapshot.settings.app.audio_feedback {
                        this.commit(SettingChange::AudioFeedback(true), cx);
                    }
                    this.commit(SettingChange::SoundTheme(choice), cx);
                },
            ))
        });
        let off_chip = parts::chip("chime-off", "Off", !chimes, &tokens).on_click(cx.listener(
            |this, _, _, cx| {
                this.commit(SettingChange::AudioFeedback(false), cx);
            },
        ));
        parts::card_header(
            "card-feedback",
            "Chimes & feedback",
            "Subtle audio cues when recording starts and finishes.",
            Some(
                div().child(
                    parts::button_with(
                        "chime-preview",
                        "Preview chime",
                        Some(IconName::Bell),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::PreviewChime(theme));
                    })),
                ),
            ),
            &tokens,
        )
        .child(
            parts::toggle("audio-chimes", "Start and stop chimes", chimes, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::AudioFeedback(!chimes), cx);
                }),
            ),
        )
        .child(
            parts::field("Theme", &tokens)
                .children(theme_chips)
                .child(off_chip),
        )
        .child(self.dials.ladder(Dial::ChimeVolume))
        .child(
            parts::toggle("audio-mute", "Mute speakers while recording", mute, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::MuteWhileRecording(!mute), cx);
                }),
            ),
        )
    }

    /// Adds codes to the spoken languages, lower-cased and once each.
    pub fn add_language_codes(&mut self, codes: Vec<String>, cx: &mut Context<Self>) {
        let mut spoken = self.snapshot.settings.recognition.spoken_languages.clone();
        let count = spoken.len();
        for code in codes {
            let code = code.to_lowercase();
            if code != "auto" && !spoken.contains(&code) {
                spoken.push(code);
            }
        }
        if spoken.len() != count {
            self.commit(SettingChange::SpokenLanguages(spoken), cx);
        }
    }

    pub(super) fn add_language(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.fields.language.read(cx).value();
        self.add_language_codes(parse_list(&typed), cx);
        self.fields
            .language
            .update(cx, |state, cx| state.set_value("", window, cx));
    }
}
