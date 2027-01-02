//! Compact square building blocks of the shell. A control's id is its debug selector; the caller
//! adds what a press does.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Div, FontWeight, InteractiveElement as _, ParentElement as _, Rgba, SharedString, Stateful,
    Styled as _, div, px, relative,
};

use crate::theme::{ThemeTokens, space, text_size};

/// A bordered button. `tone` is its border while hovered.
pub(super) fn button(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    tone: Rgba,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let lit = tokens.text;
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex_none()
        .px(px(8.0))
        .py(px(space::XS + 1.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .text_size(px(text_size::LABEL))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(tokens.dim)
        .cursor_pointer()
        .hover(move |style| style.border_color(tone).text_color(lit))
        .child(label.into())
}

/// One choice of a set; the chosen one is filled with the accent.
pub(super) fn chip(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    is_on: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let accent = tokens.accent;
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex_none()
        .px(px(space::M))
        .py(px(space::XS))
        .border_1()
        .border_color(if is_on { accent } else { tokens.hairline })
        .rounded(px(tokens.radius))
        .bg(if is_on { accent } else { tokens.raised })
        .text_size(px(text_size::LABEL))
        .text_color(if is_on {
            tokens.on_accent()
        } else {
            tokens.dim
        })
        .cursor_pointer()
        .hover(move |style| style.border_color(accent))
        .child(label.into())
}

/// A switch with its label: a small square that fills when on.
pub(super) fn toggle(
    selector: impl Into<String>,
    label: impl Into<SharedString>,
    is_on: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let selector = selector.into();
    let accent = tokens.accent;
    div()
        .id(SharedString::from(selector.clone()))
        .debug_selector(move || selector)
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .gap(px(space::M))
        .cursor_pointer()
        .text_size(px(text_size::BODY))
        .text_color(tokens.text)
        .child(
            div()
                .flex_none()
                .w(px(22.0))
                .h(px(12.0))
                .p(px(1.0))
                .flex()
                .flex_row()
                .border_1()
                .border_color(if is_on { accent } else { tokens.hairline })
                .rounded(px(tokens.radius))
                .when(is_on, |track| track.justify_end())
                .child(
                    div()
                        .w(px(8.0))
                        .h_full()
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
        .gap(px(space::M))
}

/// A vertical stack.
pub(super) fn column() -> Div {
    div().flex().flex_col().gap(px(space::M))
}

/// A titled block with a hairline border.
pub(super) fn card(title: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_none()
        .gap(px(space::M))
        .p(px(space::L))
        .bg(tokens.panel)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .child(
            div()
                .text_size(px(text_size::LABEL))
                .font_weight(FontWeight::BOLD)
                .text_color(tokens.dim)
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

/// Body text.
pub(super) fn text(content: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .text_size(px(text_size::BODY))
        .text_color(tokens.text)
        .child(content.into())
}

/// Secondary text.
pub(super) fn note(content: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    div()
        .text_size(px(text_size::LABEL))
        .text_color(tokens.dim)
        .child(content.into())
}

/// A small tag bordered in `tone`.
pub(super) fn badge(content: impl Into<SharedString>, tone: Rgba, tokens: &ThemeTokens) -> Div {
    div()
        .flex_none()
        .px(px(space::S))
        .border_1()
        .border_color(tone)
        .rounded(px(tokens.radius))
        .text_size(px(text_size::MICRO))
        .text_color(tone)
        .child(content.into())
}

/// A label on the left, a control on the right.
pub(super) fn field(label: impl Into<SharedString>, tokens: &ThemeTokens) -> Div {
    row().child(
        div()
            .w(px(128.0))
            .flex_none()
            .text_size(px(text_size::LABEL))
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
        .w(px(width))
        .h(px(6.0))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .child(div().h_full().w(relative(fraction)).bg(tone))
}

/// A one-pixel rule.
pub(super) fn hairline(tokens: &ThemeTokens) -> Div {
    div().flex_none().h(px(1.0)).w_full().bg(tokens.hairline)
}
