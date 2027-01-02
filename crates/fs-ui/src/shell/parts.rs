//! Noodle-crafted building blocks of the shell, sized in `rems` so `ui_scale` scales cleanly.
//!
//! Hairlines stay at `px(1.0)` for crisp borders. Controls use 28 px height (at 1×), hover/active
//! states, disabled opacity (`0.45`), dot+word status badges, SVG icons from `gpui_kit::component`,
//! and `Kbd` keycaps. A control's id doubles as its debug selector.

use gpui_kit::component::kbd::Kbd;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Div, FontWeight, InteractiveElement as _, IntoElement, ParentElement as _, Rems, Rgba,
    SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, div, px, relative, rems,
};

use crate::theme::{ThemeTokens, mix};

/// Opacity for disabled controls, matching Noodle's `UNAVAILABLE_OPACITY`.
pub(super) const UNAVAILABLE_OPACITY: f32 = 0.45;

/// Shell type ramp in logical pixels at 1× scale (converted via [`sz`] to `rems`).
pub(super) mod type_px {
    pub const PAGE_TITLE: f32 = 18.0;
    pub const CARD_TITLE: f32 = 13.0;
    pub const BODY: f32 = 13.0;
    pub const LABEL: f32 = 11.0;
    pub const MICRO: f32 = 10.0;
}

/// Converts a 1× logical pixel measurement to `rems` so `window.rem_size()` scales the entire
/// shell when the user adjusts `ui_scale`.
#[inline]
#[must_use]
pub(super) fn sz(px_1x: f32) -> Rems {
    rems(px_1x / 16.0)
}

/// Noodle hover highlight tint.
#[inline]
pub(super) fn hover_bg(tokens: &ThemeTokens) -> Rgba {
    mix(tokens.panel, tokens.accent, 0.14)
}

/// Noodle subtle selection tint.
#[inline]
pub(super) fn selection_bg(tokens: &ThemeTokens) -> Rgba {
    tokens.accent.alpha(0.18)
}

/// Button emphasis variants matching Noodle's control craft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ButtonVariant {
    Default,
    Primary,
    Ghost,
    Danger,
}

/// A 28 px (at 1×) bordered button. `tone` is its border/text highlight while hovered.
pub(super) fn button(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    tone: Rgba,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    button_with(selector, label, None, ButtonVariant::Default, tone, tokens)
}

/// A 28 px button with an optional leading icon and explicit emphasis variant.
pub(super) fn button_with(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    leading_icon: Option<IconName>,
    variant: ButtonVariant,
    tone: Rgba,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let (bg, border, fg, hover_fill, hover_border, hover_fg) = match variant {
        ButtonVariant::Primary => (
            tokens.accent,
            tokens.accent,
            tokens.on_accent(),
            mix(tokens.accent, tokens.text, 0.12),
            mix(tokens.accent, tokens.text, 0.12),
            tokens.on_accent(),
        ),
        ButtonVariant::Danger => (
            tokens.danger.alpha(0.12),
            tokens.danger.alpha(0.55),
            tokens.danger,
            tokens.danger.alpha(0.22),
            tokens.danger,
            tokens.danger,
        ),
        ButtonVariant::Ghost => (
            tokens.ground.alpha(0.0),
            tokens.hairline.alpha(0.0),
            tokens.dim,
            hover_bg(tokens),
            tokens.hairline,
            tokens.text,
        ),
        ButtonVariant::Default => (
            tokens.raised,
            tokens.hairline,
            tokens.text,
            hover_bg(tokens),
            tone,
            tokens.text,
        ),
    };
    let active_bg = mix(hover_fill, tokens.accent, 0.16);
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .justify_center()
        .gap(sz(5.0))
        .h(sz(28.0))
        .px(sz(10.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .rounded(px(tokens.radius))
        .text_size(sz(type_px::LABEL))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(fg)
        .cursor_pointer()
        .hover(move |style| {
            style
                .bg(hover_fill)
                .border_color(hover_border)
                .text_color(hover_fg)
        })
        .active(move |style| style.bg(active_bg))
        .when_some(leading_icon, |el, icon| {
            el.child(Icon::new(icon).xsmall().text_color(fg))
        })
        .child(label.into())
}

/// A compact square icon button with a tooltip.
pub(super) fn icon_button(
    selector: impl Into<String>,
    icon: IconName,
    tone: Rgba,
    tip: &'static str,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let lit = tokens.text;
    let fill = hover_bg(tokens);
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .w(sz(28.0))
        .h(sz(28.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .text_color(tokens.dim)
        .cursor_pointer()
        .hover(move |style| style.bg(fill).border_color(tone).text_color(lit))
        .active(move |style| style.bg(mix(fill, tone, 0.16)))
        .tooltip(move |window, cx| Tooltip::new(tip).build(window, cx))
        .child(Icon::new(icon).xsmall().text_color(tokens.dim))
}

/// One choice of a chip strip; the chosen one is highlighted with the accent.
pub(super) fn chip(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    is_on: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let accent = tokens.accent;
    let hover = hover_bg(tokens);
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .gap(sz(4.0))
        .h(sz(24.0))
        .px(sz(8.0))
        .border_1()
        .border_color(if is_on { accent } else { tokens.hairline })
        .rounded(px(tokens.radius))
        .bg(if is_on { accent } else { tokens.raised })
        .text_size(sz(type_px::LABEL))
        .font_weight(if is_on {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .text_color(if is_on {
            tokens.on_accent()
        } else {
            tokens.dim
        })
        .cursor_pointer()
        .hover(move |style| {
            let style = style.border_color(accent);
            if is_on { style } else { style.bg(hover) }
        })
        .child(label.into())
}

/// A switch with its label: a square track that fills with the accent when on.
pub(super) fn toggle(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    is_on: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let accent = tokens.accent;
    let track_bg = if is_on {
        accent.alpha(0.20)
    } else {
        tokens.raised
    };
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .gap(sz(8.0))
        .py(sz(2.0))
        .cursor_pointer()
        .text_size(sz(type_px::BODY))
        .text_color(tokens.text)
        .hover(move |s| s.text_color(accent))
        .child(
            div()
                .flex_none()
                .w(sz(26.0))
                .h(sz(14.0))
                .p(px(2.0))
                .flex()
                .flex_row()
                .items_center()
                .bg(track_bg)
                .border_1()
                .border_color(if is_on { accent } else { tokens.hairline })
                .rounded(px(tokens.radius))
                .when(is_on, |track| track.justify_end())
                .child(
                    div()
                        .w(sz(8.0))
                        .h_full()
                        .rounded(px(tokens.radius))
                        .bg(if is_on { accent } else { tokens.dim }),
                ),
        )
        .child(label.into())
}

/// A horizontal, wrapping row.
pub(super) fn row() -> Div {
    div()
        .flex()
        .flex_row()
        .flex_wrap()
        .items_center()
        .gap(sz(8.0))
}

/// A vertical stack.
pub(super) fn column() -> Div {
    div().flex().flex_col().gap(sz(10.0))
}

/// Workspace page heading (18 px semibold + concise subtitle).
pub(super) fn page_header(
    icon: IconName,
    title: impl Into<SharedString>,
    subtitle: impl Into<SharedString>,
    tokens: &ThemeTokens,
) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_none()
        .gap(sz(2.0))
        .pb(sz(4.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(sz(8.0))
                .child(Icon::new(icon).small().text_color(tokens.accent))
                .child(
                    div()
                        .text_size(sz(type_px::PAGE_TITLE))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(tokens.text)
                        .child(title.into()),
                ),
        )
        .child(
            div()
                .text_size(sz(type_px::LABEL))
                .text_color(tokens.dim)
                .child(subtitle.into()),
        )
}

/// A titled block with Noodle's 14 px padding, 10 px gaps and 13 px semibold full-ink header.
pub(super) fn card(title: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_none()
        .gap(sz(10.0))
        .p(sz(14.0))
        .bg(tokens.panel)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .child(
            div()
                .text_size(sz(type_px::CARD_TITLE))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tokens.text)
                .child(title.into()),
        )
}

/// A card with a debug selector, for tests and for jumps.
pub(super) fn named_card(
    selector: &'static str,
    title: impl Into<SharedString>,
    tokens: &ThemeTokens,
) -> Div {
    card(title, tokens).debug_selector(move || selector.to_owned())
}

/// A Noodle card with description text and an optional right-aligned action slot.
pub(super) fn card_header(
    selector: &'static str,
    title: impl Into<SharedString>,
    description: impl Into<SharedString>,
    action: Option<Div>,
    tokens: &ThemeTokens,
) -> Div {
    let title_str = title.into();
    let desc_str = description.into();
    div()
        .debug_selector(move || selector.to_owned())
        .flex()
        .flex_col()
        .flex_none()
        .gap(sz(10.0))
        .p(sz(14.0))
        .bg(tokens.panel)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .child(
            div()
                .flex()
                .flex_row()
                .items_start()
                .justify_between()
                .gap(sz(10.0))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.0))
                        .flex()
                        .flex_col()
                        .gap(sz(2.0))
                        .child(
                            div()
                                .text_size(sz(type_px::CARD_TITLE))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(tokens.text)
                                .child(title_str),
                        )
                        .child(
                            div()
                                .text_size(sz(type_px::LABEL))
                                .text_color(tokens.dim)
                                .child(desc_str),
                        ),
                )
                .when_some(action, |head, act| head.child(act)),
        )
}

/// Collapsible section toggle modeled after Noodle's inspector chevrons.
pub(super) fn collapsible_header(
    selector: impl Into<String>,
    title: impl Into<SharedString>,
    is_open: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let icon = if is_open {
        IconName::ChevronDown
    } else {
        IconName::ChevronRight
    };
    let hover = hover_bg(tokens);
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_row()
        .items_center()
        .gap(sz(6.0))
        .h(sz(24.0))
        .px(sz(4.0))
        .rounded(px(tokens.radius))
        .cursor_pointer()
        .hover(move |s| s.bg(hover))
        .child(Icon::new(icon).xsmall().text_color(tokens.dim))
        .child(
            div()
                .text_size(sz(type_px::LABEL))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tokens.dim)
                .child(title.into()),
        )
}

/// Body text (13 px).
pub(super) fn text(content: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .text_size(sz(type_px::BODY))
        .text_color(tokens.text)
        .child(content.into())
}

/// Secondary label text (11 px).
pub(super) fn note(content: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .text_size(sz(type_px::LABEL))
        .text_color(tokens.dim)
        .child(content.into())
}

/// Monospaced tabular numeric/timing/stat readout.
pub(super) fn mono_text(
    content: impl Into<SharedString>,
    mono_font: &SharedString,
    size_px: f32,
    color: Rgba,
) -> Div {
    div()
        .font_family(mono_font.clone())
        .text_size(sz(size_px))
        .text_color(color)
        .child(content.into())
}

/// A small tag bordered in `tone`.
pub(super) fn badge(content: impl Into<SharedString>, tone: Rgba, tokens: &ThemeTokens) -> Div {
    div()
        .flex_none()
        .px(sz(5.0))
        .py(sz(1.0))
        .border_1()
        .border_color(tone.alpha(0.65))
        .bg(tone.alpha(0.10))
        .rounded(px(tokens.radius))
        .text_size(sz(type_px::MICRO))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(tone)
        .child(content.into())
}

/// Noodle status badge: colored dot + word.
pub(super) fn status_badge(
    content: impl Into<SharedString>,
    tone: Rgba,
    tokens: &ThemeTokens,
) -> Div {
    div()
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .gap(sz(5.0))
        .px(sz(6.0))
        .py(sz(2.0))
        .bg(tone.alpha(0.10))
        .border_1()
        .border_color(tone.alpha(0.45))
        .rounded(px(tokens.radius))
        .child(
            div()
                .flex_none()
                .w(sz(6.0))
                .h(sz(6.0))
                .rounded(px(99.0))
                .bg(tone),
        )
        .child(
            div()
                .text_size(sz(type_px::MICRO))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tone)
                .child(content.into()),
        )
}

/// A kit `Kbd` keycap rendered for hotkey chords.
pub(super) fn keycap(label: impl Into<SharedString>) -> impl IntoElement {
    Kbd::label(label)
}

/// An empty state with icon, one concise sentence, and an optional action button.
pub(super) fn empty_state(
    icon: IconName,
    message: impl Into<SharedString>,
    action: Option<gpui_kit::AnyElement>,
    tokens: &ThemeTokens,
) -> Div {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(sz(8.0))
        .p(sz(20.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .child(Icon::new(icon).small().text_color(tokens.dim))
        .child(
            div()
                .text_size(sz(type_px::LABEL))
                .text_color(tokens.dim)
                .child(message.into()),
        )
        .when_some(action, |box_el, act| box_el.child(act))
}

/// A label on the left, a control on the right.
pub(super) fn field(label: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    row().child(
        div()
            .w(sz(132.0))
            .flex_none()
            .text_size(sz(type_px::LABEL))
            .text_color(tokens.dim)
            .child(label.into()),
    )
}

/// A thin bar filled to `fraction`.
pub(super) fn meter(fraction: f32, tone: Rgba, width: f32, tokens: &ThemeTokens) -> Div {
    let fraction = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    div()
        .flex_none()
        .w(sz(width))
        .h(sz(6.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .overflow_hidden()
        .child(div().h_full().w(relative(fraction)).bg(tone))
}

/// Shared Live Input Level & VAD Meter used by both Dictate and Audio workspaces.
/// Shows live level bar, peak-hold marker, VAD threshold marker, speech/silence badge,
/// and an explicit "Test mic" button (never opens the microphone silently).
#[allow(clippy::too_many_arguments)]
pub(super) fn level_vad_meter(
    selector_prefix: &'static str,
    level: f32,
    peak: f32,
    threshold: f32,
    is_speaking: bool,
    is_testing: bool,
    mono_font: &SharedString,
    tokens: &ThemeTokens,
) -> (Div, Stateful<Div>) {
    let clamped_level = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clamped_peak = if peak.is_finite() {
        peak.clamp(clamped_level, 1.0)
    } else {
        clamped_level
    };
    let clamped_thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        0.35
    };
    let fill_tone = if is_speaking {
        tokens.accent
    } else {
        tokens.ok.alpha(0.75)
    };
    let db = if clamped_level > 0.0001 {
        20.0 * clamped_level.log10()
    } else {
        -60.0
    };
    let bar = div()
        .relative()
        .flex_1()
        .min_w(sz(120.0))
        .h(sz(10.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .overflow_hidden()
        .child(div().h_full().w(relative(clamped_level)).bg(fill_tone))
        .when(clamped_peak > 0.01, |track| {
            track.child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative((clamped_peak * 0.99).min(0.99)))
                    .w(px(2.0))
                    .bg(tokens.text),
            )
        })
        .child(
            div()
                .absolute()
                .top_0()
                .bottom_0()
                .left(relative((clamped_thresh * 0.99).min(0.99)))
                .w(px(2.0))
                .bg(tokens.warning),
        );
    let badge = if is_speaking {
        status_badge("speech", tokens.accent, tokens)
    } else if is_testing {
        status_badge("silence", tokens.dim, tokens)
    } else {
        status_badge("idle", tokens.dim, tokens)
    };
    let test_btn = button_with(
        format!("{selector_prefix}-mic-test"),
        if is_testing { "Stop test" } else { "Test mic" },
        Some(if is_testing {
            IconName::Square
        } else {
            IconName::Mic
        }),
        if is_testing {
            ButtonVariant::Danger
        } else {
            ButtonVariant::Default
        },
        tokens.accent,
        tokens,
    );
    let strip = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(sz(8.0))
        .w_full()
        .child(bar)
        .child(mono_text(
            format!("{db:>5.1} dB"),
            mono_font,
            type_px::MICRO,
            tokens.dim,
        ))
        .child(badge);
    (strip, test_btn)
}

/// A one-pixel rule.
pub(super) fn hairline(tokens: &ThemeTokens) -> Div {
    div().flex_none().h(px(1.0)).w_full().bg(tokens.hairline)
}
