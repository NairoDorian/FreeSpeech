//! The FreeSpeech **Resonant Acoustic Frame** brand mark and lockup.
//!
//! Pure GPUI vector geometry matching `xtask/src/icons.rs` (single design language across
//! the window icon, system tray, sidebar lockup, and Live Canvas):
//! - Architectural obsidian square plate (`#0b0e11`) framed by four precision corner
//!   aperture brackets (L-shaped registration marks).
//! - Five vertical acoustic frequency bars arranged in an asymmetric harmonic crest at
//!   `size_px >= 24.0`, optically simplified to three bold bars below `24.0` so tiny
//!   renderings stay razor-sharp.
//! - Live state tinting: electric cyan when idle, signal crimson while recording,
//!   precision amber while transcribing or warning.

use fs_core::identity;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{Div, FontWeight, ParentElement as _, Rgba, Styled as _, div, px, rems, rgb};

use crate::theme::{ThemeTokens, mix};

/// Live operational state reflected by the brand mark's acoustic tint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BrandState {
    #[default]
    Idle,
    Recording,
    Transcribing,
    Warning,
}

/// Resolved three-tone palette for the Resonant Acoustic Frame emblem.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MarkPalette {
    plate: Rgba,
    hairline: Rgba,
    bracket: Rgba,
    bar_peak: Rgba,
    bar_mid: Rgba,
    bar_outer: Rgba,
}

fn mark_palette(state: BrandState, tokens: &ThemeTokens) -> MarkPalette {
    // Keep the emblem's obsidian plate rich and grounded in both dark and light themes,
    // and pair it with high-contrast dark-plate hues (matching `xtask/src/icons.rs`) so
    // contrast stays >= 5.9:1 even when the surrounding shell is in light mode.
    let plate = rgb(0x0b_0e_11);
    let hairline = rgb(0x1f_2b_36);
    let idle_accent = if tokens.is_dark {
        tokens.accent
    } else {
        rgb(0x1f_e0_ff)
    };
    let rec_red = rgb(0xff_4d_5e);
    let warn_amber = rgb(0xf0_b8_4c);
    match state {
        BrandState::Idle => MarkPalette {
            plate,
            hairline,
            bracket: idle_accent,
            bar_peak: mix(idle_accent, rgb(0xff_ff_ff), 0.28),
            bar_mid: idle_accent,
            bar_outer: mix(idle_accent, plate, 0.32),
        },
        BrandState::Recording => MarkPalette {
            plate,
            hairline: mix(rec_red, plate, 0.55),
            bracket: rec_red,
            bar_peak: mix(rec_red, rgb(0xff_ff_ff), 0.28),
            bar_mid: rec_red,
            bar_outer: mix(rec_red, plate, 0.34),
        },
        BrandState::Transcribing | BrandState::Warning => MarkPalette {
            plate,
            hairline: mix(warn_amber, plate, 0.55),
            bracket: warn_amber,
            bar_peak: mix(warn_amber, rgb(0xff_ff_ff), 0.24),
            bar_mid: warn_amber,
            bar_outer: mix(warn_amber, plate, 0.34),
        },
    }
}

/// Renders the **Resonant Acoustic Frame** emblem at `size_px` logical pixels.
///
/// Below `24.0` px the mark switches to its 3-bar optical variant so small taskbar/header
/// icons never smudge.
#[must_use]
pub fn brand_mark(size_px: f32, state: BrandState, tokens: &ThemeTokens) -> Div {
    let size = size_px.clamp(14.0, 128.0);
    let palette = mark_palette(state, tokens);
    let corner_len = (size * 0.24).clamp(3.0, 16.0);
    let corner_thick = (size * 0.08).clamp(1.25, 3.0);
    let inner_pad = (size * 0.20).clamp(2.5, 16.0);
    let bar_area_h = (size - inner_pad * 2.0).max(6.0);

    let (ratios, colors): (&[f32], &[Rgba]) = if size >= 24.0 {
        (
            &[0.36, 0.72, 1.00, 0.64, 0.32],
            &[
                palette.bar_outer,
                palette.bar_mid,
                palette.bar_peak,
                palette.bar_mid,
                palette.bar_outer,
            ],
        )
    } else {
        (
            &[0.54, 1.00, 0.54],
            &[palette.bar_mid, palette.bar_peak, palette.bar_mid],
        )
    };

    let bar_w = if size >= 24.0 {
        (size * 0.082).clamp(2.0, 9.0)
    } else {
        (size * 0.145).clamp(2.0, 4.0)
    };
    let bar_gap = if size >= 24.0 {
        (size * 0.055).clamp(1.0, 6.0)
    } else {
        (size * 0.095).clamp(1.25, 3.0)
    };

    let bars = ratios.iter().zip(colors.iter()).map(|(&ratio, &color)| {
        let h = (bar_area_h * ratio).max(2.0);
        div().flex_none().w(px(bar_w)).h(px(h)).bg(color)
    });

    div()
        .relative()
        .flex_none()
        .w(px(size))
        .h(px(size))
        .bg(palette.plate)
        .border_1()
        .border_color(palette.hairline)
        .rounded(px(tokens.radius))
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(bar_gap))
        // Top-left aperture corner
        .child(
            div()
                .absolute()
                .top(px(-1.0))
                .left(px(-1.0))
                .w(px(corner_len))
                .h(px(corner_thick))
                .bg(palette.bracket),
        )
        .child(
            div()
                .absolute()
                .top(px(-1.0))
                .left(px(-1.0))
                .w(px(corner_thick))
                .h(px(corner_len))
                .bg(palette.bracket),
        )
        // Top-right aperture corner
        .child(
            div()
                .absolute()
                .top(px(-1.0))
                .right(px(-1.0))
                .w(px(corner_len))
                .h(px(corner_thick))
                .bg(palette.bracket),
        )
        .child(
            div()
                .absolute()
                .top(px(-1.0))
                .right(px(-1.0))
                .w(px(corner_thick))
                .h(px(corner_len))
                .bg(palette.bracket),
        )
        // Bottom-left aperture corner
        .child(
            div()
                .absolute()
                .bottom(px(-1.0))
                .left(px(-1.0))
                .w(px(corner_len))
                .h(px(corner_thick))
                .bg(palette.bracket),
        )
        .child(
            div()
                .absolute()
                .bottom(px(-1.0))
                .left(px(-1.0))
                .w(px(corner_thick))
                .h(px(corner_len))
                .bg(palette.bracket),
        )
        // Bottom-right aperture corner
        .child(
            div()
                .absolute()
                .bottom(px(-1.0))
                .right(px(-1.0))
                .w(px(corner_len))
                .h(px(corner_thick))
                .bg(palette.bracket),
        )
        .child(
            div()
                .absolute()
                .bottom(px(-1.0))
                .right(px(-1.0))
                .w(px(corner_thick))
                .h(px(corner_len))
                .bg(palette.bracket),
        )
        // Resonant acoustic frequency bars
        .children(bars)
}

/// Renders the sidebar brand header lockup (emblem + wordmark when expanded, or centered
/// emblem when the rail is collapsed).
#[must_use]
pub fn brand_lockup(state: BrandState, collapsed: bool, tokens: &ThemeTokens) -> Div {
    let status_color = match state {
        BrandState::Idle => tokens.accent,
        BrandState::Recording => tokens.danger,
        BrandState::Transcribing | BrandState::Warning => tokens.warning,
    };
    let status_text = match state {
        BrandState::Idle => "READY",
        BrandState::Recording => "REC",
        BrandState::Transcribing => "SYNC",
        BrandState::Warning => "WARN",
    };

    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(9.0))
        .min_w(px(0.0))
        .child(brand_mark(28.0, state, tokens))
        .when(!collapsed, |row| {
            row.child(
                div()
                    .flex()
                    .flex_col()
                    .min_w(px(0.0))
                    .gap(px(1.0))
                    .child(
                        div()
                            .text_size(rems(14.0 / 16.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(tokens.text)
                            .whitespace_nowrap()
                            .overflow_hidden()
                            .child(identity::NAME),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(5.0))
                            .child(div().flex_none().w(px(5.0)).h(px(5.0)).bg(status_color))
                            .child(
                                div()
                                    .text_size(rems(10.0 / 16.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(tokens.dim)
                                    .whitespace_nowrap()
                                    .child(status_text),
                            ),
                    ),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_reflect_each_live_brand_state() {
        let tokens = ThemeTokens::default();
        let idle = mark_palette(BrandState::Idle, &tokens);
        let rec = mark_palette(BrandState::Recording, &tokens);
        let busy = mark_palette(BrandState::Transcribing, &tokens);
        assert_eq!(idle.bracket, tokens.accent);
        assert_eq!(rec.bracket, tokens.danger);
        assert_eq!(busy.bracket, tokens.warning);
        assert_ne!(idle.bar_peak, idle.bar_outer);
    }
}
