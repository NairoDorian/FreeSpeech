//! Workspace 5, Visuals & Overlay: the real overlay card, analyser and canvas, embedded.

use fs_settings::{OverlayAnchor, OverlayMode, OverlayScopeSettings, OverlayScopeStyle};
use gpui_kit::component::IconName;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
    Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{SettingChange, ShellCommand, VisualsTab};
use crate::recording_overlay::OverlayCard;

/// Height of the box the overlay card is previewed in (1× logical pixels).
const PREVIEW_HEIGHT: f32 = 180.0;

impl UltimateShellView {
    pub(super) fn render_visuals(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let tabs = VisualsTab::ALL.iter().map(|tab| {
            let tab = *tab;
            parts::chip(
                tab.selector(),
                tab.label(),
                tab == self.visuals_tab,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, window, cx| this.show_visuals(tab, window, cx)))
        });
        let page = parts::column().child(parts::row().children(tabs));
        match self.visuals_tab {
            VisualsTab::Overlay => page.child(self.overlay_tab(cx)),
            VisualsTab::LiveFft => page
                .flex_1()
                .min_h(px(0.0))
                .child(self.fft_listen_bar(cx))
                .child(
                    div()
                        .debug_selector(|| "embed-fft".to_owned())
                        .flex_1()
                        .min_h(px(0.0))
                        .child(self.live_fft.clone()),
                ),
            VisualsTab::Canvas => page.flex_1().min_h(px(0.0)).child(
                div()
                    .debug_selector(|| "embed-canvas".to_owned())
                    .flex_1()
                    .min_h(px(0.0))
                    .child(self.canvas.clone()),
            ),
        }
    }

    /// The Live FFT page's microphone switch and the plain statement of whether it is open.
    fn fft_listen_bar(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let listening = self.is_fft_listening;
        let (label, icon, variant) = if listening {
            (
                "Stop listening",
                IconName::Square,
                parts::ButtonVariant::Danger,
            )
        } else {
            (
                "Start listening",
                IconName::Mic,
                parts::ButtonVariant::Primary,
            )
        };
        let (status, tone) = if listening {
            ("Listening — live microphone spectrum active", tokens.accent)
        } else {
            (
                "Microphone closed — click Start listening to inspect live spectrum",
                tokens.dim,
            )
        };
        div()
            .debug_selector(|| "fft-listen-bar".to_owned())
            .flex()
            .flex_row()
            .flex_wrap()
            .flex_none()
            .items_center()
            .gap(parts::sz(10.0))
            .p(parts::sz(8.0))
            .bg(tokens.panel)
            .border_1()
            .border_color(if listening {
                tokens.accent
            } else {
                tokens.hairline
            })
            .rounded(px(tokens.radius))
            .child(
                parts::button_with(
                    "fft-listen-toggle",
                    label,
                    Some(icon),
                    variant,
                    tokens.accent,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.set_fft_listening(!listening, window, cx);
                })),
            )
            .child(
                div()
                    .flex_none()
                    .w(parts::sz(6.0))
                    .h(parts::sz(6.0))
                    .bg(tone),
            )
            .child(parts::note(status, &tokens))
    }

    fn edit_scope(&mut self, cx: &mut Context<Self>, edit: impl FnOnce(&mut OverlayScopeSettings)) {
        let mut scope = self.snapshot.settings.overlay_scope.clone();
        edit(&mut scope);
        self.commit(SettingChange::OverlayScope(scope), cx);
        self.refresh_overlay(cx);
    }

    fn set_overlay_mode(&mut self, mode: OverlayMode, window: &mut Window, cx: &mut Context<Self>) {
        self.commit(SettingChange::OverlayMode(mode), cx);
        let card = match mode {
            OverlayMode::Pill => OverlayCard::Minimal,
            OverlayMode::Live => OverlayCard::Live,
            OverlayMode::Off => return,
        };
        self.overlay
            .update(cx, |view, cx| view.set_card(card, window, cx));
    }

    fn overlay_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let app = &self.snapshot.settings.app;
        let scope = &self.snapshot.settings.overlay_scope;
        let anchor = app.overlay_anchor;
        let mode = app.overlay_mode;
        let click_through = app.overlay_click_through;
        let spectrum = scope.show_spectrum;
        let wave = scope.show_wave;
        let circular = scope.show_circular;
        let behind = scope.circular_background;
        let inside = scope.wave_inside_circular;
        let style = scope.spectrum_style;

        let anchors = [
            (OverlayAnchor::Top, "Top", "anchor-top"),
            (OverlayAnchor::Bottom, "Bottom", "anchor-bottom"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == anchor, &tokens).on_click(cx.listener(
                move |this, _, _, cx| this.commit(SettingChange::OverlayAnchor(choice), cx),
            ))
        });
        let modes = [
            (OverlayMode::Off, "Off", "overlay-off"),
            (OverlayMode::Pill, "Pill", "overlay-pill"),
            (OverlayMode::Live, "Live card", "overlay-card"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == mode, &tokens).on_click(
                cx.listener(move |this, _, window, cx| this.set_overlay_mode(choice, window, cx)),
            )
        });
        let styles = [
            (OverlayScopeStyle::Area, "Area", "style-area"),
            (OverlayScopeStyle::Line, "Line", "style-line"),
            (OverlayScopeStyle::Bars, "Bars", "style-bars"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == style, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.edit_scope(cx, |scope| scope.spectrum_style = choice);
                },
            ))
        });
        let custom = matches!(anchor, OverlayAnchor::Custom { .. })
            .then(|| parts::note("Custom position", &tokens));

        parts::column()
            .child(
                div()
                    .debug_selector(|| "overlay-preview".to_owned())
                    .flex()
                    .flex_row()
                    .justify_center()
                    .items_center()
                    .h(parts::sz(PREVIEW_HEIGHT))
                    .flex_none()
                    .bg(tokens.raised)
                    .border_1()
                    .border_color(tokens.hairline)
                    .rounded(px(tokens.radius))
                    .child(self.overlay.clone()),
            )
            .child(
                parts::row()
                    .child(
                        parts::button_with(
                            "preview-start",
                            "Preview with microphone",
                            Some(IconName::Mic),
                            parts::ButtonVariant::Primary,
                            tokens.ok,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.is_preview_running = true;
                            this.emit(ShellCommand::StartOverlayPreview);
                        })),
                    )
                    .child(
                        parts::button_with(
                            "preview-stop",
                            "Stop preview",
                            Some(IconName::Square),
                            parts::ButtonVariant::Danger,
                            tokens.warning,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.is_preview_running = false;
                            this.emit(ShellCommand::StopOverlayPreview);
                        })),
                    ),
            )
            .child(
                parts::card_header(
                    "card-overlay",
                    "Overlay window",
                    "Choose the floating card style, screen edge and pointer pass-through.",
                    None,
                    &tokens,
                )
                .child(parts::field("Card", &tokens).children(modes))
                .child(
                    parts::field("Anchor", &tokens)
                        .children(anchors)
                        .children(custom),
                )
                .child(
                    parts::toggle(
                        "overlay-click-through",
                        "Click-through",
                        click_through,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::ClickThrough(!click_through), cx);
                    })),
                ),
            )
            .child(
                parts::card_header(
                    "card-scope",
                    "Scope visualizer",
                    "Enable smooth linear spectrum, waveform envelope or circular FFT ring.",
                    None,
                    &tokens,
                )
                .child(
                    parts::field("Views", &tokens)
                        .child(
                            parts::chip("scope-linear", "Linear", spectrum, &tokens).on_click(
                                cx.listener(move |this, _, _, cx| {
                                    this.edit_scope(cx, |scope| {
                                        scope.show_spectrum = !spectrum;
                                    });
                                }),
                            ),
                        )
                        .child(parts::chip("scope-wave", "Wave", wave, &tokens).on_click(
                            cx.listener(move |this, _, _, cx| {
                                this.edit_scope(cx, |scope| scope.show_wave = !wave);
                            }),
                        ))
                        .child(
                            parts::chip("scope-circular", "Circular", circular, &tokens).on_click(
                                cx.listener(move |this, _, _, cx| {
                                    this.edit_scope(cx, |scope| {
                                        scope.show_circular = !circular;
                                    });
                                }),
                            ),
                        ),
                )
                .child(parts::field("Spectrum", &tokens).children(styles))
                .child(
                    parts::toggle(
                        "scope-circular-background",
                        "Circular as background",
                        behind,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.edit_scope(cx, |scope| scope.circular_background = !behind);
                    })),
                )
                .child(
                    parts::toggle(
                        "scope-wave-inside",
                        "Wave inside the circle",
                        inside,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.edit_scope(cx, |scope| scope.wave_inside_circular = !inside);
                    })),
                )
                .child(self.dials.ladder(Dial::WaveSamples)),
            )
    }
}
