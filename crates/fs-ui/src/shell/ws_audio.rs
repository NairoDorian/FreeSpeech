//! Workspace 4, Audio & Pipeline: the microphone, voice detection, noise suppression,
//! spoken languages and the sounds around a recording.

use fs_settings::DenoiseMode;
use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
    Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{SettingChange, parse_list};
use super::status_bar::denoise_label;

/// Codes offered beside the field, so the common ones take one press.
const COMMON_LANGUAGES: [(&str, &str); 6] = [
    ("en", "suggest-en"),
    ("fr", "suggest-fr"),
    ("de", "suggest-de"),
    ("es", "suggest-es"),
    ("zh", "suggest-zh"),
    ("ja", "suggest-ja"),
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
        parts::named_card("card-device", "Input device", &tokens)
            .child(parts::row().child(default).children(devices))
            .child(
                parts::row()
                    .child(parts::note("Input level", &tokens))
                    .child(parts::meter(
                        self.snapshot.input_level,
                        tokens.voice(self.snapshot.is_speaking),
                        320.0,
                        &tokens,
                    ))
                    .child(parts::note(
                        if self.snapshot.is_speaking {
                            "speech"
                        } else {
                            "quiet"
                        },
                        &tokens,
                    )),
            )
    }

    fn vad_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let enabled = self.snapshot.settings.input.vad_enabled;
        parts::named_card("card-vad", "Voice activity detection", &tokens)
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
        parts::named_card("card-noise", "RNNoise suppression", &tokens)
            .child(parts::row().children(modes))
            .child(self.dials.ladder(Dial::DenoiseStrength))
    }

    fn language_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let spoken = &self.snapshot.settings.recognition.spoken_languages;
        let chosen = spoken.iter().enumerate().map(|(index, code)| {
            parts::chip(
                format!("language-{index}"),
                format!("{code} ×"),
                true,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                let mut codes = this.snapshot.settings.recognition.spoken_languages.clone();
                if index < codes.len() {
                    codes.remove(index);
                    this.commit(SettingChange::SpokenLanguages(codes), cx);
                }
            }))
        });
        let suggestions = COMMON_LANGUAGES
            .into_iter()
            .filter(|(code, _)| !spoken.iter().any(|have| have == code))
            .map(|(code, selector)| {
                parts::chip(selector, code, false, &tokens).on_click(cx.listener(
                    move |this, _, _, cx| this.add_language_codes(vec![code.to_owned()], cx),
                ))
            });
        parts::named_card("card-languages", "Languages I speak", &tokens)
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
                        .w(px(200.0))
                        .child(Input::new(&self.fields.language)),
                ),
            )
    }

    fn feedback_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let chimes = self.snapshot.settings.app.audio_feedback;
        let mute = self.snapshot.settings.app.mute_while_recording;
        parts::named_card("card-feedback", "Feedback", &tokens)
            .child(
                parts::toggle("audio-chimes", "Start and stop chimes", chimes, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::AudioFeedback(!chimes), cx);
                    }),
                ),
            )
            .child(
                parts::toggle("audio-mute", "Mute speakers while recording", mute, &tokens)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::MuteWhileRecording(!mute), cx);
                    })),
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
