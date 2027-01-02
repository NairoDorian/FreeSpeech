//! The collapsible sidebar: brand lockup, the Live Canvas button, the eight workspaces and the
//! hardware telemetry strip.
//!
//! It is [`RAIL_WIDTH`] wide, or [`RAIL_COLLAPSED_WIDTH`] once collapsed to icons with tooltips.
//! Every entry keeps its debug selector in both shapes.

use std::time::Duration;

use fs_core::NoticeSeverity;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Animation, AnimationExt as _, Context, Div, FontWeight, InteractiveElement as _,
    ParentElement as _, SharedString, Stateful, StatefulInteractiveElement as _, Styled as _, div,
    pulsating_between, px, relative,
};

use super::parts;
use super::state::{DictationPhase, StatusPopover, WorkspaceId};
use super::{RAIL_COLLAPSED_WIDTH, RAIL_WIDTH, TOP_BAR_HEIGHT, UltimateShellView};
use crate::brand::{BrandState, brand_lockup};

/// Share of VRAM in use from which the meter turns amber.
const VRAM_WARNING_FRACTION: f32 = 0.85;
const LIVE_PULSE_PERIOD: Duration = Duration::from_millis(1400);

impl UltimateShellView {
    /// The sidebar's width now, logical pixels at 1× scale.
    pub(super) fn rail_width(&self) -> f32 {
        if self.is_rail_collapsed {
            RAIL_COLLAPSED_WIDTH
        } else {
            RAIL_WIDTH
        }
    }

    /// Collapses the sidebar to its icons, or expands it again.
    pub fn toggle_rail(&mut self, cx: &mut Context<Self>) {
        self.is_rail_collapsed = !self.is_rail_collapsed;
        cx.notify();
    }

    /// What the brand mark's tint says: the dictation phase first, then unresolved notices.
    fn brand_state(&self) -> BrandState {
        match self.snapshot.phase {
            DictationPhase::Recording => BrandState::Recording,
            DictationPhase::Transcribing => BrandState::Transcribing,
            DictationPhase::Idle => {
                let has_problem = self
                    .snapshot
                    .notices
                    .iter()
                    .any(|notice| notice.severity != NoticeSeverity::Info);
                if has_problem {
                    BrandState::Warning
                } else {
                    BrandState::Idle
                }
            }
        }
    }

    pub(super) fn render_rail(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        div()
            .debug_selector(|| "rail".to_owned())
            .flex_none()
            .w(parts::sz(self.rail_width()))
            .h_full()
            .min_h(px(0.0))
            .flex()
            .flex_col()
            .bg(tokens.raised)
            .border_r_1()
            .border_color(tokens.hairline)
            .child(self.rail_header(cx))
            .child(self.live_canvas_button(cx))
            .child(self.rail_nav(cx))
            .child(parts::hairline(&tokens))
            .child(self.rail_telemetry(cx))
    }

    fn rail_header(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let collapsed = self.is_rail_collapsed;
        let (icon, tip) = if collapsed {
            (IconName::PanelLeftOpen, "Expand sidebar")
        } else {
            (IconName::PanelLeftClose, "Collapse sidebar")
        };
        let lockup = brand_lockup(self.brand_state(), collapsed, &tokens);
        let toggle = parts::icon_button("rail-collapse-toggle", icon, tokens.accent, tip, &tokens)
            .on_click(cx.listener(|this, _, _, cx| this.toggle_rail(cx)));
        div()
            .flex()
            .flex_none()
            .items_center()
            .border_b_1()
            .border_color(tokens.hairline)
            .when(collapsed, |header| {
                header.flex_col().gap(parts::sz(6.0)).py(parts::sz(10.0))
            })
            .when(!collapsed, |header| {
                header
                    .flex_row()
                    .justify_between()
                    .gap(parts::sz(8.0))
                    .h(parts::sz(TOP_BAR_HEIGHT))
                    .px(parts::sz(10.0))
            })
            .child(lockup)
            .child(toggle)
    }

    /// The one prominent action of the sidebar: the full-bleed Live Canvas.
    fn live_canvas_button(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let collapsed = self.is_rail_collapsed;
        let accent = tokens.accent;
        let hover = accent.alpha(0.20);
        let active = accent.alpha(0.28);
        let pulse = self.snapshot.live.is_active.then(|| {
            div()
                .debug_selector(|| "rail-live-pulse".to_owned())
                .flex_none()
                .w(parts::sz(6.0))
                .h(parts::sz(6.0))
                .bg(accent)
                .with_animation(
                    "rail-live-pulse",
                    Animation::new(LIVE_PULSE_PERIOD)
                        .repeat()
                        .with_easing(pulsating_between(0.25, 1.0)),
                    |dot, strength| dot.opacity(strength),
                )
        });
        let button = div()
            .id("rail-live-canvas")
            .debug_selector(|| "rail-live-canvas".to_owned())
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .justify_center()
            .gap(parts::sz(7.0))
            .h(parts::sz(34.0))
            .bg(accent.alpha(0.10))
            .border_1()
            .border_color(accent)
            .rounded(px(tokens.radius))
            .text_size(parts::sz(parts::type_px::LABEL))
            .font_weight(FontWeight::BOLD)
            .text_color(accent)
            .cursor_pointer()
            .hover(move |style| style.bg(hover))
            .active(move |style| style.bg(active))
            .when(collapsed, |button| {
                button
                    .w(parts::sz(34.0))
                    .tooltip(|window, cx| Tooltip::new("Live Canvas").build(window, cx))
            })
            .when(!collapsed, |button| button.w_full())
            .child(Icon::new(IconName::Maximize).xsmall().text_color(accent))
            .when(!collapsed, |button| button.child("LIVE CANVAS"))
            .children(pulse)
            .on_click(cx.listener(|this, _, window, cx| this.set_full_canvas(true, window, cx)));
        div()
            .flex()
            .flex_none()
            .justify_center()
            .px(parts::sz(if collapsed { 0.0 } else { 10.0 }))
            .pt(parts::sz(10.0))
            .pb(parts::sz(8.0))
            .child(button)
    }

    fn rail_nav(&self, cx: &Context<Self>) -> Stateful<Div> {
        let tokens = self.tokens;
        let collapsed = self.is_rail_collapsed;
        let hover = parts::hover_bg(&tokens);
        let wash = tokens.accent.alpha(0.10);
        let entries = WorkspaceId::ALL.into_iter().map(|workspace| {
            let is_on = workspace == self.workspace;
            let selector = workspace.rail_selector();
            let tip = format!("{} ({})", workspace.title(), workspace.shortcut_hint());
            let edge = if is_on {
                tokens.accent
            } else {
                tokens.accent.alpha(0.0)
            };
            let ink = if is_on { tokens.text } else { tokens.dim };
            let icon_color = if is_on { tokens.accent } else { tokens.dim };
            let label = (!collapsed).then(|| {
                div()
                    .flex_1()
                    .min_w(px(0.0))
                    .truncate()
                    .text_size(parts::sz(parts::type_px::BODY))
                    .font_weight(if is_on {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(ink)
                    .child(workspace.title())
            });
            div()
                .id(selector)
                .debug_selector(move || selector.to_owned())
                .flex()
                .flex_row()
                .flex_none()
                .items_center()
                .h(parts::sz(34.0))
                .border_l_2()
                .border_color(edge)
                .when(collapsed, |entry| entry.justify_center())
                .when(!collapsed, |entry| {
                    entry.gap(parts::sz(10.0)).px(parts::sz(12.0))
                })
                .when(is_on, |entry| entry.bg(wash))
                .cursor_pointer()
                .hover(move |style| style.bg(hover))
                .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
                .child(Icon::new(workspace.icon()).small().text_color(icon_color))
                .children(label)
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.show_workspace(workspace, window, cx);
                }))
        });
        // Scrolls when a large UI scale leaves less room than the eight entries need.
        div()
            .id("rail-nav")
            .flex_1()
            .min_h(px(0.0))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .children(entries)
    }

    /// Active model, active microphone and, when the host reports it, VRAM in use.
    fn rail_telemetry(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let collapsed = self.is_rail_collapsed;
        let model_name = self.snapshot.active_model_name();
        let mic_name = self.snapshot.microphone_name();
        let vram = match (self.snapshot.vram_used_mb, self.snapshot.vram_total_mb) {
            (Some(used), Some(total)) if total > 0 => Some((used, total)),
            _ => None,
        };
        let meter = vram.map(|(used, total)| {
            let fraction = (used as f32 / total as f32).clamp(0.0, 1.0);
            let tone = if fraction >= VRAM_WARNING_FRACTION {
                tokens.warning
            } else {
                tokens.accent
            };
            let gb = |mb: u32| f64::from(mb) / 1024.0;
            let readout = (!collapsed).then(|| {
                parts::mono_text(
                    format!("VRAM {:.1} / {:.1} GB", gb(used), gb(total)),
                    &self.faces.mono,
                    parts::type_px::MICRO,
                    tokens.dim,
                )
            });
            div()
                .debug_selector(|| "rail-vram".to_owned())
                .flex()
                .flex_col()
                .flex_none()
                .gap(parts::sz(4.0))
                .when(collapsed, |column| column.w(parts::sz(32.0)))
                .when(!collapsed, |column| column.px(parts::sz(10.0)))
                .children(readout)
                .child(
                    div()
                        .h(px(3.0))
                        .w_full()
                        .bg(tokens.hairline)
                        .child(div().h_full().w(relative(fraction)).bg(tone)),
                )
        });
        let (model, mic) = if collapsed {
            (
                self.rail_icon("rail-model", IconName::Cpu, model_name.into()),
                self.rail_icon("rail-mic", IconName::Mic, mic_name.into()),
            )
        } else {
            let wide = |selector: &'static str, label: String, icon: IconName| {
                parts::button_with(
                    selector,
                    label,
                    Some(icon),
                    parts::ButtonVariant::Ghost,
                    tokens.accent,
                    &tokens,
                )
                .justify_start()
                .overflow_hidden()
                .whitespace_nowrap()
            };
            (
                wide("rail-model", model_name, IconName::Cpu),
                wide("rail-mic", mic_name, IconName::Mic),
            )
        };
        div()
            .flex()
            .flex_col()
            .flex_none()
            .gap(parts::sz(5.0))
            .p(parts::sz(8.0))
            .when(collapsed, |strip| strip.items_center())
            .child(model.on_click(cx.listener(|this, _, _, cx| {
                this.toggle_popover(StatusPopover::Engine, cx);
            })))
            .child(mic.on_click(cx.listener(|this, _, _, cx| {
                this.toggle_popover(StatusPopover::Audio, cx);
            })))
            .children(meter)
    }

    /// A square icon whose tooltip carries the name the expanded sidebar would spell out.
    fn rail_icon(
        &self,
        selector: &'static str,
        icon: IconName,
        tip: SharedString,
    ) -> Stateful<Div> {
        let tokens = self.tokens;
        let hover = parts::hover_bg(&tokens);
        div()
            .id(selector)
            .debug_selector(move || selector.to_owned())
            .flex()
            .flex_none()
            .items_center()
            .justify_center()
            .w(parts::sz(32.0))
            .h(parts::sz(28.0))
            .rounded(px(tokens.radius))
            .cursor_pointer()
            .hover(move |style| style.bg(hover))
            .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
            .child(Icon::new(icon).xsmall().text_color(tokens.dim))
    }
}
