//! A number that is set by dragging, scrolling, arrow keys or a press on a preset.
//!
//! - Drag sideways: one step for every [`PIXELS_PER_STEP`]; Shift takes ten at a time, Alt a tenth.
//! - Middle button, or Alt and the left one: the ladder opens, a column of step sizes. The
//!   pointer's height picks the step and its sideways travel takes steps of it. Changing rung
//!   never moves the value.
//! - Wheel, arrows, Page Up / Down, Home / End; Escape during a drag puts the old value back.
//!
//! [`LadderModel`] holds the ladder's rules without GPUI, so each of them is a unit test. It is a
//! port of Noodle's value ladder.

use std::rc::Rc;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Bounds, ClickEvent, Context, DispatchPhase, FocusHandle, InteractiveElement as _,
    IntoElement, KeyDownEvent, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement as _, Pixels, Point, Render, ScrollEvent, SharedString,
    StatefulInteractiveElement as _, Styled as _, Window, anchored, canvas, deferred, div, point,
    px,
};

use crate::theme::{ThemeTokens, mix, space, text_size};

/// Sideways travel, logical pixels, that makes one step.
pub const PIXELS_PER_STEP: f32 = 8.0;
/// Height of one rung of the open ladder, logical pixels.
pub const RUNG_HEIGHT: f32 = 22.0;
/// Steps that make one turn of the dial drawn on the chosen rung.
pub const STEPS_PER_DIAL_TURN: i64 = 20;
/// A number's rungs, the coarsest first.
pub const NUMBER_RUNGS: [f64; 6] = [100.0, 10.0, 1.0, 0.1, 0.01, 0.001];
/// A whole number's rungs, the coarsest first.
pub const WHOLE_RUNGS: [f64; 4] = [1000.0, 100.0, 10.0, 1.0];
/// Wheel travel, logical pixels, that makes one step.
const SCROLL_PIXELS_PER_STEP: f32 = 20.0;
/// Most decimals a value keeps: past them a float's noise shows.
const MOST_DECIMALS: u32 = 9;
/// Most decimals the control prints.
const MOST_SHOWN_DECIMALS: u32 = 4;
const LADDER_WIDTH: f32 = 132.0;

/// The end of its range that held the value back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldAt {
    Low,
    High,
}

/// An open ladder: its rungs, the one the pointer is on, and the value reached.
#[derive(Clone, Debug, PartialEq)]
pub struct LadderModel {
    rungs: &'static [f64],
    starting_rung: usize,
    active_rung: usize,
    press_y: f32,
    rung_chosen_at_x: f32,
    value_when_chosen: f64,
    value: f64,
    is_whole: bool,
    range: (f64, f64),
    held_at: Option<HeldAt>,
    steps: i64,
}

impl LadderModel {
    /// A ladder opened at `press` on `value`, on the rung nearest a tenth of the range.
    #[must_use]
    pub fn open(value: f64, is_whole: bool, range: (f64, f64), press: [f32; 2]) -> Self {
        let rungs: &'static [f64] = if is_whole {
            &WHOLE_RUNGS
        } else {
            &NUMBER_RUNGS
        };
        let starting_rung = starting_rung_for(rungs, range.1 - range.0);
        Self {
            rungs,
            starting_rung,
            active_rung: starting_rung,
            press_y: press[1],
            rung_chosen_at_x: press[0],
            value_when_chosen: value,
            value,
            is_whole,
            range,
            held_at: None,
            steps: 0,
        }
    }

    /// Follows the pointer and returns the value reached. A new rung counts from where it was
    /// chosen, so choosing one never moves the value.
    pub fn follow_pointer(&mut self, x: f32, y: f32) -> f64 {
        let rung = self.rung_under(y);
        if rung != self.active_rung {
            self.active_rung = rung;
            self.rung_chosen_at_x = x;
            self.value_when_chosen = self.value;
            self.steps = 0;
            return self.value;
        }
        self.steps = ((x - self.rung_chosen_at_x) / PIXELS_PER_STEP).trunc() as i64;
        let step = self.rungs[self.active_rung];
        let raw = self.value_when_chosen + self.steps as f64 * step;
        let reached = if self.is_whole {
            raw.round()
        } else {
            let decimals = decimals_of(step).max(decimals_of(self.value_when_chosen));
            round_to_decimals(raw, decimals)
        };
        let (low, high) = self.range;
        (self.value, self.held_at) = if reached < low {
            (low, Some(HeldAt::Low))
        } else if reached > high {
            (high, Some(HeldAt::High))
        } else {
            (reached, None)
        };
        self.value
    }

    /// The rung at height `y`: coarser ones above the press, finer below, the last one past
    /// either end.
    #[must_use]
    pub fn rung_under(&self, y: f32) -> usize {
        let rows = ((y - self.press_y) / RUNG_HEIGHT).round() as i64;
        (self.starting_rung as i64 + rows).clamp(0, self.rungs.len() as i64 - 1) as usize
    }

    #[must_use]
    pub fn rungs(&self) -> &[f64] {
        self.rungs
    }

    #[must_use]
    pub fn starting_rung(&self) -> usize {
        self.starting_rung
    }

    #[must_use]
    pub fn active_rung(&self) -> usize {
        self.active_rung
    }

    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    #[must_use]
    pub fn held_at(&self) -> Option<HeldAt> {
        self.held_at
    }

    /// Steps taken on the chosen rung; negative to the left.
    #[must_use]
    pub fn steps(&self) -> i64 {
        self.steps
    }

    /// How far round its dial the chosen rung has gone, `-1.0..=1.0`.
    #[must_use]
    pub fn dial_turn(&self) -> f32 {
        (self.steps % STEPS_PER_DIAL_TURN) as f32 / STEPS_PER_DIAL_TURN as f32
    }
}

/// The rung whose step is nearest a tenth of `span`.
#[must_use]
pub fn starting_rung_for(rungs: &[f64], span: f64) -> usize {
    let span = if span.is_finite() && span > 0.0 {
        span
    } else {
        1.0
    };
    let order = span.log10().floor() - 1.0;
    let distance = |step: f64| (step.log10() - order).abs();
    rungs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| distance(**a).total_cmp(&distance(**b)))
        .map_or(0, |(index, _)| index)
}

/// The fewest decimals that write `value` to within a billionth of its size.
#[must_use]
pub fn decimals_of(value: f64) -> u32 {
    let tolerance = 1e-9 * value.abs().max(1.0);
    (0..=MOST_DECIMALS)
        .find(|&decimals| (round_to_decimals(value, decimals) - value).abs() <= tolerance)
        .unwrap_or(MOST_DECIMALS)
}

/// `value` rounded to `decimals` places, half away from zero.
#[must_use]
pub fn round_to_decimals(value: f64, decimals: u32) -> f64 {
    let scale = 10_f64.powi(decimals as i32);
    (value * scale).round() / scale
}

/// A setting kept in 32 bits without the noise it has in 64: `0.35`, not `0.3499999940395355`.
#[must_use]
pub fn tidy(value: f32) -> f64 {
    round_to_decimals(f64::from(value), 5)
}

/// What a control sets: its range, step, unit and presets.
#[derive(Clone, Debug, PartialEq)]
pub struct LadderSpec {
    /// Element id and debug selector; the parts are `<id>-value`, `<id>-less`, `<id>-more` and
    /// `<id>-preset-<n>`.
    pub id: &'static str,
    pub label: SharedString,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    /// Fewest decimals shown; a finer value shows more.
    pub decimals: u32,
    /// Written after the number, with the space it needs.
    pub unit: &'static str,
    pub is_whole: bool,
    pub presets: Vec<f64>,
}

impl LadderSpec {
    /// `value` as this control may hold it. A value that is no number becomes the minimum.
    #[must_use]
    pub fn settle(&self, value: f64) -> f64 {
        if value.is_nan() {
            return self.min;
        }
        let held = value.clamp(self.min, self.max);
        let settled = if self.is_whole {
            held.round()
        } else {
            round_to_decimals(held, MOST_DECIMALS)
        };
        // Adding zero turns -0 into 0.
        settled + 0.0
    }

    /// `value` with its unit: `-6.0 dB`.
    #[must_use]
    pub fn format(&self, value: f64) -> String {
        let decimals = decimals_of(value)
            .min(MOST_SHOWN_DECIMALS)
            .max(self.decimals) as usize;
        format!("{value:.decimals$}{}", self.unit)
    }
}

/// Called with each new value, outside the parent's own update.
pub type LadderChange = Rc<dyn Fn(f64, &mut Window, &mut App)>;

enum Drag {
    Scrub {
        from_x: f32,
        from_value: f64,
        factor: f64,
    },
    Ladder {
        model: LadderModel,
        press: Point<Pixels>,
    },
}

/// The control. The parent keeps the entity and hears of changes through [`LadderChange`].
pub struct ValueLadder {
    spec: LadderSpec,
    value: f64,
    tokens: ThemeTokens,
    on_change: LadderChange,
    focus: FocusHandle,
    drag: Option<Drag>,
    value_before_drag: f64,
    scrolled: f32,
}

impl ValueLadder {
    pub fn new(
        spec: LadderSpec,
        value: f64,
        tokens: ThemeTokens,
        on_change: LadderChange,
        cx: &mut Context<Self>,
    ) -> Self {
        let value = spec.settle(value);
        Self {
            spec,
            value,
            tokens,
            on_change,
            focus: cx.focus_handle(),
            drag: None,
            value_before_drag: value,
            scrolled: 0.0,
        }
    }

    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Takes a value set elsewhere, without calling back. Ignored while the user holds the control.
    pub fn set_value(&mut self, value: f64, cx: &mut Context<Self>) {
        let value = self.spec.settle(value);
        if self.drag.is_none() && value != self.value {
            self.value = value;
            cx.notify();
        }
    }

    pub fn set_tokens(&mut self, tokens: ThemeTokens, cx: &mut Context<Self>) {
        if self.tokens != tokens {
            self.tokens = tokens;
            cx.notify();
        }
    }

    fn change_to(&mut self, value: f64, window: &mut Window, cx: &mut Context<Self>) {
        let value = self.spec.settle(value);
        if value == self.value {
            return;
        }
        self.value = value;
        cx.notify();
        let on_change = Rc::clone(&self.on_change);
        on_change(value, window, cx);
    }

    fn take_steps(&mut self, steps: f64, window: &mut Window, cx: &mut Context<Self>) {
        let step = self.spec.step * steps;
        let decimals = decimals_of(step).max(decimals_of(self.value));
        self.change_to(round_to_decimals(self.value + step, decimals), window, cx);
    }

    fn on_press(&mut self, ev: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        self.value_before_drag = self.value;
        let x = f32::from(ev.position.x);
        let opens_ladder = ev.button == MouseButton::Middle || ev.modifiers.alt;
        self.drag = Some(if opens_ladder {
            Drag::Ladder {
                model: LadderModel::open(
                    self.value,
                    self.spec.is_whole,
                    (self.spec.min, self.spec.max),
                    [x, f32::from(ev.position.y)],
                ),
                press: ev.position,
            }
        } else {
            Drag::Scrub {
                from_x: x,
                from_value: self.value,
                factor: step_factor(ev.modifiers),
            }
        });
        cx.stop_propagation();
        cx.notify();
    }

    fn on_drag(&mut self, ev: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        if ev.pressed_button.is_none() {
            // Let go over another window, which did not tell this one.
            self.end_drag(cx);
            return;
        }
        let (x, y) = (f32::from(ev.position.x), f32::from(ev.position.y));
        let step = self.spec.step;
        let value = self.value;
        let reached = match &mut self.drag {
            None => return,
            Some(Drag::Ladder { model, .. }) => {
                let reached = model.follow_pointer(x, y);
                cx.notify();
                reached
            }
            Some(Drag::Scrub {
                from_x,
                from_value,
                factor,
            }) => {
                let wanted = step_factor(ev.modifiers);
                if wanted != *factor {
                    (*from_x, *from_value, *factor) = (x, value, wanted);
                }
                let steps = f64::from(((x - *from_x) / PIXELS_PER_STEP).trunc());
                let step = step * *factor;
                let decimals = decimals_of(step).max(decimals_of(*from_value));
                round_to_decimals(*from_value + steps * step, decimals)
            }
        };
        self.change_to(reached, window, cx);
    }

    fn on_release(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.end_drag(cx);
    }

    fn end_drag(&mut self, cx: &mut Context<Self>) {
        if self.drag.take().is_some() {
            cx.notify();
        }
    }

    fn on_wheel(&mut self, ev: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        // Never hijack page scrolling when the pointer merely passes over a ladder; require
        // explicit focus or a modifier key.
        let has_mod = ev.modifiers.shift || ev.modifiers.control || ev.modifiers.alt;
        if !self.focus.is_focused(window) && !has_mod {
            return;
        }
        cx.stop_propagation();
        self.scrolled += f32::from(ev.delta.pixel_delta(px(SCROLL_PIXELS_PER_STEP)).y);
        let steps = (self.scrolled / SCROLL_PIXELS_PER_STEP).trunc();
        if steps != 0.0 {
            self.scrolled -= steps * SCROLL_PIXELS_PER_STEP;
            self.take_steps(f64::from(steps) * step_factor(ev.modifiers), window, cx);
        }
    }

    fn on_key(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let factor = step_factor(ev.keystroke.modifiers);
        match ev.keystroke.key.as_str() {
            "right" | "up" => self.take_steps(factor, window, cx),
            "left" | "down" => self.take_steps(-factor, window, cx),
            "pageup" => self.take_steps(10.0, window, cx),
            "pagedown" => self.take_steps(-10.0, window, cx),
            "home" => self.change_to(self.spec.min, window, cx),
            "end" => self.change_to(self.spec.max, window, cx),
            "escape" if self.drag.is_some() => {
                self.end_drag(cx);
                self.change_to(self.value_before_drag, window, cx);
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    /// The open ladder, its starting rung centred on the press.
    fn ladder_column(&self, model: &LadderModel, press: Point<Pixels>) -> impl IntoElement + use<> {
        let tokens = self.tokens;
        let value = self.spec.format(self.value);
        let rungs = model.rungs().iter().enumerate().map(|(index, step)| {
            let is_active = index == model.active_rung();
            let label = format!("{step:.0$}", decimals_of(*step) as usize);
            let dial = model.dial_turn();
            div()
                .relative()
                .h(px(RUNG_HEIGHT))
                .px(px(space::M))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .text_color(if is_active { tokens.accent } else { tokens.dim })
                .child(label)
                .when(is_active, |rung| {
                    rung.bg(mix(tokens.panel, tokens.accent, 0.16))
                        .child(
                            div()
                                .text_color(if model.held_at().is_some() {
                                    tokens.warning
                                } else {
                                    tokens.text
                                })
                                .child(value.clone()),
                        )
                        .child(
                            div()
                                .absolute()
                                .bottom_0()
                                .h(px(2.0))
                                .left(px(LADDER_WIDTH * 0.5 * (1.0 + dial.min(0.0))))
                                .w(px(LADDER_WIDTH * 0.5 * dial.abs()))
                                .bg(if dial < 0.0 { tokens.danger } else { tokens.ok }),
                        )
                })
        });
        let column = div()
            .w(px(LADDER_WIDTH))
            .bg(tokens.panel)
            .border_1()
            .border_color(tokens.hairline)
            .rounded(px(tokens.radius))
            .text_size(px(text_size::LABEL))
            .children(rungs);
        let above = RUNG_HEIGHT * (model.starting_rung() as f32 + 0.5);
        let at = point(press.x - px(LADDER_WIDTH * 0.5), press.y - px(above + 1.0));
        deferred(anchored().position(at).child(column)).with_priority(4)
    }
}

/// Shift takes ten steps at a time and Alt a tenth of one.
fn step_factor(modifiers: Modifiers) -> f64 {
    if modifiers.shift {
        10.0
    } else if modifiers.alt {
        0.1
    } else {
        1.0
    }
}

impl Render for ValueLadder {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tokens = self.tokens;
        let id = self.spec.id;
        let is_held = self.drag.is_some();
        let is_lit = is_held || self.focus.is_focused(window);

        let nudge = |part: &'static str, sign: &'static str, steps: f64, cx: &mut Context<Self>| {
            div()
                .id((id, usize::from(steps > 0.0)))
                .debug_selector(move || format!("{id}-{part}"))
                .flex_none()
                .px(px(space::S))
                .text_color(tokens.dim)
                .cursor_pointer()
                .hover(move |style| style.text_color(tokens.accent))
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    this.take_steps(steps, window, cx);
                }))
                .child(sign)
        };
        let less = nudge("less", "−", -1.0, cx);
        let more = nudge("more", "+", 1.0, cx);

        // While held, the window's own listeners follow the pointer wherever it goes.
        let follower = is_held.then(|| {
            let moved = cx.entity().downgrade();
            let released = moved.clone();
            canvas(
                |_, _: &mut Window, _: &mut App| {},
                move |_: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
                    window.on_mouse_event(move |ev: &MouseMoveEvent, phase, window, cx| {
                        if phase == DispatchPhase::Bubble {
                            let _ = moved.update(cx, |this, cx| this.on_drag(ev, window, cx));
                        }
                    });
                    window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                        if phase == DispatchPhase::Bubble {
                            let _ = released.update(cx, |this, cx| this.end_drag(cx));
                        }
                    });
                },
            )
            .absolute()
            .size_0()
        });
        let ladder = match &self.drag {
            Some(Drag::Ladder { model, press }) => Some(self.ladder_column(model, *press)),
            _ => None,
        };

        let presets: Vec<_> = self
            .spec
            .presets
            .iter()
            .enumerate()
            .map(|(index, &preset)| {
                let is_set = preset == self.value;
                div()
                    // The two nudges have the first two numbers.
                    .id((id, index + 2))
                    .debug_selector(move || format!("{id}-preset-{index}"))
                    .flex_none()
                    .px(px(space::S))
                    .text_size(px(text_size::MICRO))
                    .text_color(if is_set { tokens.accent } else { tokens.dim })
                    .cursor_pointer()
                    .hover(move |style| style.text_color(tokens.text))
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.change_to(preset, window, cx);
                    }))
                    .child(format!("{preset:.0$}", decimals_of(preset) as usize))
            })
            .collect();

        div()
            .id(id)
            .debug_selector(move || id.to_owned())
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .on_scroll(cx.listener(Self::on_wheel))
            .relative()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(space::S))
            .text_size(px(text_size::LABEL))
            .child(
                div()
                    .flex_none()
                    .text_color(tokens.dim)
                    .child(self.spec.label.clone()),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .flex_none()
                    .bg(tokens.raised)
                    .border_1()
                    .border_color(if is_lit {
                        tokens.accent
                    } else {
                        tokens.hairline
                    })
                    .rounded(px(tokens.radius))
                    .child(less)
                    .child(
                        div()
                            .id(SharedString::from(format!("{id}-value")))
                            .debug_selector(move || format!("{id}-value"))
                            .min_w(px(52.0))
                            .py(px(space::XS))
                            .text_center()
                            .text_color(tokens.text)
                            .cursor_pointer()
                            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_press))
                            .on_mouse_down(MouseButton::Middle, cx.listener(Self::on_press))
                            // A click quicker than a frame ends before the follower listens.
                            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_release))
                            .on_mouse_up(MouseButton::Middle, cx.listener(Self::on_release))
                            .child(self.spec.format(self.value)),
                    )
                    .child(more),
            )
            .children(presets)
            .children(follower)
            .children(ladder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ladder(value: f64, span: f64) -> LadderModel {
        // The range is wide and its lower end far off, so nothing holds the value.
        let mut model = LadderModel::open(value, false, (0.0, span), [100.0, 200.0]);
        model.range = (-1e6, 1e6);
        model
    }

    fn spec() -> LadderSpec {
        LadderSpec {
            id: "tilt",
            label: "Tilt".into(),
            min: -12.0,
            max: 12.0,
            step: 0.5,
            decimals: 1,
            unit: " dB",
            is_whole: false,
            presets: vec![0.0],
        }
    }

    #[test]
    fn a_ladder_opens_on_the_rung_nearest_a_tenth_of_the_span() {
        let step = |span| {
            let model = ladder(0.0, span);
            model.rungs()[model.starting_rung()]
        };
        assert_eq!(step(1.0), 0.1);
        assert_eq!(step(100.0), 10.0);
        assert_eq!(step(4096.0), 100.0);
        assert_eq!(step(0.05), 0.001);
        assert_eq!(step(f64::NAN), 0.1);
    }

    #[test]
    fn eight_pixels_make_a_step() {
        let mut model = ladder(0.5, 1.0);
        assert_eq!(model.follow_pointer(107.9, 200.0), 0.5);
        assert_eq!(model.follow_pointer(124.0, 200.0), 0.8);
        assert_eq!(model.follow_pointer(84.0, 200.0), 0.3);
        assert_eq!(model.steps(), -2);
    }

    #[test]
    fn a_new_rung_never_moves_the_value() {
        let mut model = ladder(0.5, 1.0);
        model.follow_pointer(124.0, 200.0);
        assert_eq!(model.follow_pointer(124.0, 200.0 - RUNG_HEIGHT), 0.8);
        assert_eq!(model.rungs()[model.active_rung()], 1.0);
        assert_eq!(model.follow_pointer(140.0, 178.0), 2.8);
        assert_eq!(model.follow_pointer(140.0, 222.0), 2.8);
        assert_eq!(model.follow_pointer(148.0, 222.0), 2.81);
    }

    #[test]
    fn the_value_keeps_its_decimals_and_no_float_noise() {
        assert_eq!(ladder(0.537, 1.0).follow_pointer(124.0, 200.0), 0.837);
        assert_eq!(ladder(0.1, 1.0).follow_pointer(116.0, 200.0), 0.3);
        assert_eq!(tidy(0.35), 0.35);
        assert_eq!(decimals_of(tidy(0.35)), 2);
    }

    #[test]
    fn a_whole_number_stays_whole() {
        let mut model = LadderModel::open(7.0, true, (0.0, 100.0), [0.0, 0.0]);
        assert_eq!(model.rungs()[model.starting_rung()], 10.0);
        assert_eq!(model.follow_pointer(16.0, 0.0), 27.0);
        assert_eq!(model.follow_pointer(16.0, 500.0), 27.0);
        assert_eq!(model.follow_pointer(40.0, 500.0), 30.0);
    }

    #[test]
    fn the_range_holds_and_says_which_end_did() {
        let mut model = LadderModel::open(0.9, false, (0.0, 1.0), [100.0, 200.0]);
        assert_eq!(model.follow_pointer(180.0, 200.0), 1.0);
        assert_eq!(model.held_at(), Some(HeldAt::High));
        assert_eq!(model.follow_pointer(108.0, 200.0), 1.0);
        assert_eq!(model.held_at(), None);
        assert_eq!(model.follow_pointer(-100.0, 200.0), 0.0);
        assert_eq!(model.held_at(), Some(HeldAt::Low));
    }

    #[test]
    fn the_dial_turns_once_every_twenty_steps() {
        let mut model = ladder(0.0, 1.0);
        model.follow_pointer(180.0, 200.0);
        assert!((model.dial_turn() - 0.5).abs() < 1e-6);
        model.follow_pointer(260.0, 200.0);
        assert!(model.dial_turn().abs() < 1e-6);
        model.follow_pointer(60.0, 200.0);
        assert!((model.dial_turn() + 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_spec_settles_and_writes_its_values() {
        let spec = spec();
        assert_eq!(spec.settle(99.0), 12.0);
        assert_eq!(spec.settle(f64::NEG_INFINITY), -12.0);
        assert_eq!(spec.settle(f64::NAN), -12.0);
        assert_eq!(spec.format(spec.settle(-0.0)), "0.0 dB");
        assert_eq!(spec.format(-6.0), "-6.0 dB");
        assert_eq!(spec.format(1.25), "1.25 dB");
        let layers = LadderSpec {
            is_whole: true,
            decimals: 0,
            unit: "",
            ..spec
        };
        assert_eq!(layers.format(layers.settle(2.6)), "3");
    }
}
