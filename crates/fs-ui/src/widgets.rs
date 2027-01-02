//! Square micro-controls shared by the views.

use std::rc::Rc;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Div, ElementId, FontWeight, InteractiveElement as _, ParentElement as _, Rgba,
    SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use crate::theme::{ThemeTokens, UNAVAILABLE_OPACITY, mix, space, text_size};

/// A host callback behind a button. Runs outside the view's own update, so it may update the view.
pub type ViewAction = Rc<dyn Fn(&mut Window, &mut App)>;

/// A bordered text button. `tone` is its border colour while hovered. `id` doubles as the debug
/// selector.
pub(crate) fn text_button(
    id: &'static str,
    label: impl Into<SharedString>,
    tone: Rgba,
    scale: f32,
    tokens: &ThemeTokens,
    action: Option<ViewAction>,
) -> Stateful<Div> {
    let lit = tokens.text;
    let glow = tokens.hover_glow();
    let active_bg = mix(tokens.raised, tone, 0.22);
    let is_enabled = action.is_some();
    div()
        .id(id)
        .debug_selector(move || id.to_owned())
        .flex_none()
        .px(px(8.0 * scale))
        .py(px(3.0 * scale))
        .bg(tokens.raised)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .text_size(px(text_size::LABEL * scale))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(tokens.dim)
        .when(!is_enabled, |button| button.opacity(UNAVAILABLE_OPACITY))
        .when(is_enabled, |button| {
            button
                .cursor_pointer()
                .hover(move |style| style.bg(glow).border_color(tone).text_color(lit))
                .active(move |style| style.bg(active_bg).border_color(tone).text_color(lit))
        })
        .when_some(action, |button, action| {
            button.on_click(move |_, window, cx| action(window, cx))
        })
        .child(label.into())
}

/// Compact pill button pairing a tiny leading geometric glyph/dot with a label.
pub(crate) fn status_pill(
    id: &'static str,
    label: impl Into<SharedString>,
    dot_color: Rgba,
    is_on: bool,
    tokens: &ThemeTokens,
    action: Option<ViewAction>,
) -> Stateful<Div> {
    let lit = tokens.text;
    let active_bg = mix(tokens.raised, dot_color, 0.24);
    let border = if is_on { dot_color } else { tokens.hairline };
    let bg = if is_on {
        dot_color.alpha(0.16)
    } else {
        tokens.raised
    };
    let has_action = action.is_some();
    div()
        .id(id)
        .debug_selector(move || id.to_owned())
        .flex()
        .flex_row()
        .flex_none()
        .items_center()
        .gap(px(space::S))
        .px(px(space::M))
        .py(px(space::XS))
        .bg(bg)
        .border_1()
        .border_color(border)
        .rounded(px(tokens.radius))
        .text_size(px(text_size::LABEL))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(if is_on { lit } else { tokens.dim })
        .when(!has_action, |pill| pill.opacity(UNAVAILABLE_OPACITY))
        .when(has_action, |pill| {
            pill.cursor_pointer()
                .hover(move |style| style.border_color(dot_color).text_color(lit))
                .active(move |style| style.bg(active_bg))
        })
        .when_some(action, |pill, action| {
            pill.on_click(move |_, window, cx| action(window, cx))
        })
        .child(status_dot(dot_color, 6.0, 1.0, true))
        .child(label.into())
}

/// One choice of a chip strip; the caller adds what a press does.
pub(crate) fn chip(
    id: impl Into<ElementId>,
    selector: String,
    label: &'static str,
    is_on: bool,
    tokens: &ThemeTokens,
) -> Stateful<Div> {
    let accent = tokens.accent;
    let glow = tokens.hover_glow();
    div()
        .id(id)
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
        .hover(move |style| {
            if is_on {
                style.border_color(accent)
            } else {
                style.bg(glow).border_color(accent)
            }
        })
        .child(label)
}

/// A labelled row of chips.
pub(crate) fn chip_strip(
    label: &'static str,
    tokens: &ThemeTokens,
    chips: Vec<Stateful<Div>>,
) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(space::S))
        .child(
            div()
                .flex_none()
                .text_size(px(text_size::LABEL))
                .text_color(tokens.dim)
                .child(label),
        )
        .children(chips)
}

/// A square or round status indicator dot.
pub(crate) fn status_dot(color: Rgba, diameter: f32, scale: f32, is_round: bool) -> Div {
    let side = diameter * scale;
    div()
        .flex_none()
        .w(px(side))
        .h(px(side))
        .rounded(px(if is_round { side * 0.5 } else { 1.0 }))
        .bg(color)
}

/// The voice-activity dot.
pub(crate) fn voice_dot(is_speaking: bool, scale: f32, tokens: &ThemeTokens) -> Div {
    div()
        .flex_none()
        .w(px(7.0 * scale))
        .h(px(7.0 * scale))
        .rounded(px(tokens.radius))
        .bg(tokens.voice(is_speaking))
}
