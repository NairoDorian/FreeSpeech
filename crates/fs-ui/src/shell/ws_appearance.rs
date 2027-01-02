//! Workspace 6, Appearance: theme, accent, scale, typefaces and a preview of the tokens.

use fs_settings::{Theme, is_hex_color};
use gpui_kit::component::input::Input;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, SharedString,
    StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::SettingChange;
use crate::theme::parse_hex_color;

const ACCENTS: [(&str, &str); 6] = [
    ("#1fe0ff", "accent-0"),
    ("#7c5cff", "accent-1"),
    ("#ff4d8d", "accent-2"),
    ("#ffb020", "accent-3"),
    ("#3ddc84", "accent-4"),
    ("#ff5c5c", "accent-5"),
];

const UI_FONTS: [(&str, &str); 3] = [
    ("Libron", "font-libron"),
    ("Segoe UI", "font-segoe"),
    ("Inter", "font-inter"),
];

const MONO_FONTS: [(&str, &str); 3] = [
    ("inherit", "mono-inherit"),
    ("Consolas", "mono-consolas"),
    ("Cascadia Mono", "mono-cascadia"),
];

const THEMES: [(Theme, &str, &str); 3] = [
    (Theme::Dark, "AMOLED Dark", "theme-dark"),
    (Theme::Light, "Light", "theme-light"),
    (Theme::System, "System", "theme-system"),
];

impl UltimateShellView {
    pub(super) fn render_appearance(&self, cx: &Context<Self>) -> Div {
        parts::column()
            .child(self.theme_card(cx))
            .child(self.type_card(cx))
            .child(self.tokens_card())
    }

    fn theme_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let interface = &self.snapshot.settings.interface;
        let theme = interface.theme;
        let accent = interface
            .colors
            .get("accent")
            .map_or_else(|| ACCENTS[0].0.to_owned(), Clone::clone);
        let themes = THEMES.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == theme, &tokens).on_click(cx.listener(
                move |this, _, window, cx| {
                    this.commit_style(SettingChange::Theme(choice), window, cx);
                },
            ))
        });
        let swatches = ACCENTS.into_iter().map(|(hex, selector)| {
            let color = parse_hex_color(hex).unwrap_or(tokens.accent);
            let is_on = accent.eq_ignore_ascii_case(hex);
            div()
                .id(selector)
                .debug_selector(move || selector.to_owned())
                .w(parts::sz(24.0))
                .h(parts::sz(24.0))
                .bg(color)
                .border_2()
                .border_color(if is_on { tokens.text } else { tokens.hairline })
                .rounded(px(tokens.radius))
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.commit_style(SettingChange::Accent(hex.to_owned()), window, cx);
                }))
        });
        parts::card_header(
            "card-theme",
            "Theme and accent",
            "Switch between AMOLED Dark, Light or System appearance and scale the full UI.",
            None,
            &tokens,
        )
        .child(parts::field("Theme", &tokens).children(themes))
        .child(
            parts::field("Accent", &tokens).children(swatches).child(
                div()
                    .debug_selector(|| "accent-input".to_owned())
                    .w(parts::sz(124.0))
                    .child(Input::new(&self.fields.accent)),
            ),
        )
        .child(self.dials.ladder(Dial::UiScale))
    }

    fn type_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let typography = &self.snapshot.settings.typography;
        let fonts = UI_FONTS.into_iter().map(|(family, selector)| {
            parts::chip(selector, family, typography.ui == family, &tokens).on_click(cx.listener(
                move |this, _, window, cx| {
                    let mut typography = this.snapshot.settings.typography.clone();
                    family.clone_into(&mut typography.ui);
                    this.commit_style(SettingChange::Typography(typography), window, cx);
                },
            ))
        });
        let monos = MONO_FONTS.into_iter().map(|(family, selector)| {
            parts::chip(selector, family, typography.mono == family, &tokens).on_click(cx.listener(
                move |this, _, window, cx| {
                    let mut typography = this.snapshot.settings.typography.clone();
                    family.clone_into(&mut typography.mono);
                    this.commit_style(SettingChange::Typography(typography), window, cx);
                },
            ))
        });
        parts::card_header(
            "card-type",
            "Typefaces",
            "Configure interface font and monospace font used for tabular timers, dB, Hz and stats.",
            None,
            &tokens,
        )
        .child(
            parts::field("Interface", &tokens)
                .children(fonts)
                .child(div().w(parts::sz(180.0)).child(Input::new(&self.fields.ui_font))),
        )
        .child(
            parts::field("Monospace", &tokens)
                .children(monos)
                .child(div().w(parts::sz(180.0)).child(Input::new(&self.fields.mono_font))),
        )
    }

    fn tokens_card(&self) -> Div {
        let tokens = self.tokens;
        let swatches = [
            ("ground", tokens.ground),
            ("raised", tokens.raised),
            ("panel", tokens.panel),
            ("line", tokens.hairline),
            ("text", tokens.text),
            ("dim", tokens.dim),
            ("accent", tokens.accent),
            ("warning", tokens.warning),
            ("danger", tokens.danger),
            ("ok", tokens.ok),
        ]
        .into_iter()
        .map(|(name, color)| {
            parts::column()
                .gap(parts::sz(3.0))
                .items_center()
                .child(
                    div()
                        .w(parts::sz(40.0))
                        .h(parts::sz(24.0))
                        .bg(color)
                        .border_1()
                        .border_color(tokens.hairline)
                        .rounded(px(tokens.radius)),
                )
                .child(
                    div()
                        .text_size(parts::sz(parts::type_px::MICRO))
                        .text_color(tokens.dim)
                        .child(name),
                )
        });
        parts::card_header(
            "card-tokens",
            "Design tokens",
            "Live preview of the compact square palette and active scale.",
            None,
            &tokens,
        )
        .child(parts::row().children(swatches))
        .child(parts::mono_text(
            SharedString::from(format!(
                "radius {:.0} px · hairline 1 px · scale {:.2}×",
                tokens.radius, self.snapshot.settings.interface.scale
            )),
            &self.faces.mono,
            parts::type_px::LABEL,
            tokens.dim,
        ))
    }

    pub(super) fn apply_typed_accent(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.fields.accent.read(cx).value().trim().to_lowercase();
        let hex = if typed.starts_with('#') {
            typed
        } else {
            format!("#{typed}")
        };
        if !is_hex_color(&hex) {
            return;
        }
        self.fields
            .accent
            .update(cx, |state, cx| state.set_value("", window, cx));
        self.commit_style(SettingChange::Accent(hex), window, cx);
    }

    pub(super) fn apply_fonts(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ui = self.fields.ui_font.read(cx).value().trim().to_owned();
        let mono = self.fields.mono_font.read(cx).value().trim().to_owned();
        let mut typography = self.snapshot.settings.typography.clone();
        if !ui.is_empty() {
            typography.ui = ui;
        }
        if !mono.is_empty() {
            typography.mono = mono;
        }
        if typography != self.snapshot.settings.typography {
            self.commit_style(SettingChange::Typography(typography), window, cx);
        }
    }
}
