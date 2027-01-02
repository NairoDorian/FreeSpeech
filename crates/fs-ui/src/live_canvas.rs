//! Live Canvas: the dictation in large type over a full-bleed analyser.
//!
//! Words arrive one at a time and settle from the accent into the text colour. When the model
//! rewrites words that are already on screen, only the characters that changed light up again; the
//! rest stay where they are.
//!
//! The **épuré** presentation ([`LiveCanvasView::set_epure`]) is the full-bleed variant: true
//! black, the circular scope with its inner waveform, white committed text with an electric-cyan
//! tentative tail, and every control folded into a `TELEMETRY` drawer.
//!
//! **Cost.** One frame callback while the view is active. It repaints for a new scope `seq`, a new
//! word or a fade that moved on by one of its [`FADE_STEPS`]; the text is laid out again only for
//! the last two.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::time::{Duration, Instant};

use fs_settings::OverlayScopeSettings;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AppContext as _, ClickEvent, ClipboardItem, Context, Div, Entity, FontWeight,
    InteractiveElement as _, IntoElement, ParentElement as _, Render, Rgba, SharedString,
    StatefulInteractiveElement as _, Styled as _, Window, div, px, rgb,
};

use crate::overlay_scope::{OverlayScopeConfig, ScopeMode, ScopeReader, overlay_scope, poll_scope};
use crate::recording_overlay::{MAX_SLOTS, SlotStatus, SttSlot};
use crate::stream_reveal::{
    CanvasTranscript, canvas_correction, char_index_ranges, floor_boundary, step_canvas_word,
};
use crate::theme::{ThemeTokens, Typefaces, mix, space, text_size};
use crate::transcript_text::{
    TranscriptContent, TranscriptLayout, TranscriptStyle, transcript_canvas,
};
use crate::value_ladder::{LadderSpec, ValueLadder, tidy};
use crate::widgets::{ViewAction, chip, chip_strip, status_dot, status_pill, text_button};

/// Time between two words while the text is caught up.
const WORD_INTERVAL: Duration = Duration::from_millis(45);
/// Hidden text, in bytes, for which one more word is shown per interval.
const BACKLOG_PER_WORD: usize = 80;
/// Most intervals made up for at once after a stall.
const MAX_INTERVALS_PER_FRAME: u32 = 4;
/// How long a new word takes to settle.
const FADE: Duration = Duration::from_millis(260);
/// Colours a word passes through while it settles.
pub const FADE_STEPS: u32 = 8;
const MIN_FONT_SIZE: f32 = 14.0;
const MAX_FONT_SIZE: f32 = 96.0;
const DEFAULT_OPACITY: f32 = 0.35;
const CARET_BLINK_PERIOD: Duration = Duration::from_millis(530);

/// A stretch of text on its way to the text colour.
#[derive(Clone, Debug, PartialEq)]
struct Fade {
    range: Range<usize>,
    since: Instant,
    /// Steps done, as last painted.
    step: u32,
}

impl Fade {
    fn step_at(&self, now: Instant) -> u32 {
        let passed = now.saturating_duration_since(self.since).as_millis() as u64;
        let step = passed * u64::from(FADE_STEPS) / FADE.as_millis() as u64;
        step.min(u64::from(FADE_STEPS)) as u32
    }
}

/// The Live Canvas page.
pub struct LiveCanvasView {
    reader: ScopeReader,
    tokens: ThemeTokens,
    faces: Typefaces,
    scope_settings: OverlayScopeSettings,
    mode: ScopeMode,
    opacity: f32,
    font_size: f32,
    font_ladder: Entity<ValueLadder>,
    opacity_ladder: Entity<ValueLadder>,

    is_active: bool,
    is_poll_armed: bool,
    last_seq: u64,
    repaints: u64,

    is_session_active: bool,
    is_chromeless: bool,
    is_epure: bool,
    is_telemetry_open: bool,
    /// The scope mode to give back when the épuré presentation ends.
    mode_before_epure: ScopeMode,
    /// Bytes of the volatile tail at the end of `target`.
    tail_len: usize,
    reduced_motion: bool,
    caret_on: bool,
    last_caret_at: Option<Instant>,
    on_start_stop: Option<ViewAction>,
    on_export: Option<ViewAction>,
    slots: Vec<SttSlot>,

    transcript: CanvasTranscript,
    /// Bytes of the running chunk's stream, and how many of them Clear has hidden.
    stream_bytes: usize,
    cleared_bytes: usize,
    target: String,
    shown: String,
    last_word: Option<Instant>,
    fades: Vec<Fade>,
    content: Rc<TranscriptContent>,
    layout: Rc<RefCell<TranscriptLayout>>,
}

impl LiveCanvasView {
    /// An inactive canvas; [`Self::set_active`] starts it.
    pub fn new(
        reader: ScopeReader,
        scope_settings: OverlayScopeSettings,
        tokens: ThemeTokens,
        faces: Typefaces,
        cx: &mut Context<Self>,
    ) -> Self {
        let view = cx.entity().downgrade();
        let sized = view.clone();
        let font_ladder = cx.new(|cx| {
            ValueLadder::new(
                LadderSpec {
                    id: "canvas-size",
                    label: "Size".into(),
                    min: tidy(MIN_FONT_SIZE),
                    max: tidy(MAX_FONT_SIZE),
                    step: 2.0,
                    decimals: 0,
                    unit: " px",
                    is_whole: true,
                    presets: vec![24.0, 34.0, 56.0],
                },
                tidy(text_size::DISPLAY),
                tokens,
                Rc::new(move |value, _, cx| {
                    let _ = sized.update(cx, |this, cx| this.change_font_size(value as f32, cx));
                }),
                cx,
            )
        });
        let opacity_ladder = cx.new(|cx| {
            ValueLadder::new(
                LadderSpec {
                    id: "canvas-opacity",
                    label: "Scope".into(),
                    min: 0.0,
                    max: 100.0,
                    step: 5.0,
                    decimals: 0,
                    unit: " %",
                    is_whole: true,
                    presets: vec![0.0, 35.0, 100.0],
                },
                f64::from(DEFAULT_OPACITY * 100.0),
                tokens,
                Rc::new(move |value, _, cx| {
                    let _ = view.update(cx, |this, cx| {
                        this.change_opacity(value as f32 / 100.0, cx);
                    });
                }),
                cx,
            )
        });
        Self {
            reader,
            tokens,
            faces,
            scope_settings,
            mode: ScopeMode::default(),
            opacity: DEFAULT_OPACITY,
            font_size: text_size::DISPLAY,
            font_ladder,
            opacity_ladder,
            is_active: false,
            is_poll_armed: false,
            last_seq: 0,
            repaints: 0,
            is_session_active: false,
            is_chromeless: false,
            is_epure: false,
            is_telemetry_open: false,
            mode_before_epure: ScopeMode::default(),
            tail_len: 0,
            reduced_motion: false,
            caret_on: true,
            last_caret_at: None,
            on_start_stop: None,
            on_export: None,
            slots: Vec::new(),
            transcript: CanvasTranscript::default(),
            stream_bytes: 0,
            cleared_bytes: 0,
            target: String::new(),
            shown: String::new(),
            last_word: None,
            fades: Vec::new(),
            content: Rc::new(TranscriptContent::new(String::new(), tokens.text)),
            layout: Rc::default(),
        }
    }

    /* ───────── Host interface ───────── */

    /// Starts or stops polling. A canvas that is not on screen must be inactive.
    pub fn set_active(&mut self, is_active: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.is_active = is_active;
        if is_active {
            self.arm_poll(window, cx);
        } else {
            // Nothing will reveal the rest any more, so it does not stop half way.
            self.show_everything();
        }
        cx.notify();
    }

    /// A new session: everything of the last one goes.
    pub fn begin_session(&mut self, cx: &mut Context<Self>) {
        self.stream_bytes = 0;
        self.cleared_bytes = 0;
        self.transcript.clear();
        self.empty(cx);
    }

    /// Takes the running chunk's stream: what the model will not rewrite, and its volatile tail.
    pub fn set_stream(&mut self, committed: &str, tentative: &str, cx: &mut Context<Self>) {
        self.stream_bytes = committed.len() + tentative.len();
        let (committed, tentative) = skip_bytes(committed, tentative, self.cleared_bytes);
        let target = self.transcript.stream(committed, tentative);
        let tail_moved = self.set_tail(tentative.len());
        self.retarget(target, Instant::now(), cx);
        self.retint_if(tail_moved, cx);
    }

    /// Takes the running chunk's final text; the next stream continues after it.
    pub fn finish_chunk(&mut self, text: &str, cx: &mut Context<Self>) {
        let target = self.transcript.finish(text, self.cleared_bytes);
        self.stream_bytes = 0;
        self.cleared_bytes = 0;
        let tail_moved = self.set_tail(0);
        self.retarget(target, Instant::now(), cx);
        self.retint_if(tail_moved, cx);
    }

    /// Hides everything said so far. What is said next appears on an empty canvas, even within
    /// the running chunk.
    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.cleared_bytes = self.stream_bytes;
        self.transcript.clear();
        self.empty(cx);
    }

    /// Puts the whole transcript, hidden words included, on the clipboard.
    pub fn copy(&self, cx: &mut Context<Self>) {
        if !self.target.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(self.target.clone()));
        }
    }

    pub fn set_mode(&mut self, mode: ScopeMode, cx: &mut Context<Self>) {
        if self.mode != mode {
            self.mode = mode;
            cx.notify();
        }
    }

    #[must_use]
    pub fn mode(&self) -> ScopeMode {
        self.mode
    }

    /// Sets the type size in logical pixels, its control included.
    pub fn set_font_size(&mut self, size: f32, cx: &mut Context<Self>) {
        self.change_font_size(size, cx);
        let size = tidy(self.font_size);
        self.font_ladder
            .update(cx, |ladder, cx| ladder.set_value(size, cx));
    }

    #[must_use]
    pub fn font_size(&self) -> f32 {
        self.font_size
    }

    /// Sets the analyser's strength (`0.0..=1.0`), its control included.
    pub fn set_scope_opacity(&mut self, opacity: f32, cx: &mut Context<Self>) {
        self.change_opacity(opacity, cx);
        let percent = tidy(self.opacity * 100.0);
        self.opacity_ladder
            .update(cx, |ladder, cx| ladder.set_value(percent, cx));
    }

    #[must_use]
    pub fn scope_opacity(&self) -> f32 {
        self.opacity
    }

    pub fn set_theme(&mut self, tokens: ThemeTokens, faces: Typefaces, cx: &mut Context<Self>) {
        self.tokens = tokens;
        self.faces = faces;
        self.repaint_theme(cx);
    }

    /// Hands the ladders the colours being painted and lays the words out again.
    fn repaint_theme(&mut self, cx: &mut Context<Self>) {
        let tokens = self.paint_tokens();
        for ladder in [&self.font_ladder, &self.opacity_ladder] {
            ladder.update(cx, |ladder, cx| ladder.set_tokens(tokens, cx));
        }
        self.layout = Rc::default();
        self.rebuild_content();
        cx.notify();
    }

    /// The theme's colours, or in the épuré presentation the dark palette on true black.
    fn paint_tokens(&self) -> ThemeTokens {
        if !self.is_epure {
            return self.tokens;
        }
        let dark = if self.tokens.is_dark {
            self.tokens
        } else {
            ThemeTokens::amoled()
        };
        ThemeTokens {
            ground: rgb(0x00_00_00),
            ..dark
        }
    }

    /// Enters or leaves the full-bleed épuré presentation. Entering shows the circular scope with
    /// the telemetry drawer folded; leaving gives the previous scope mode back.
    pub fn set_epure(&mut self, epure: bool, cx: &mut Context<Self>) {
        if self.is_epure == epure {
            return;
        }
        self.is_epure = epure;
        self.is_telemetry_open = false;
        if epure {
            self.mode_before_epure = self.mode;
            self.mode = ScopeMode::Circular;
        } else {
            self.mode = self.mode_before_epure;
        }
        self.repaint_theme(cx);
    }

    #[must_use]
    pub fn is_epure(&self) -> bool {
        self.is_epure
    }

    /// Opens or folds the épuré presentation's drawer of controls.
    pub fn toggle_telemetry(&mut self, cx: &mut Context<Self>) {
        self.is_telemetry_open = !self.is_telemetry_open;
        cx.notify();
    }

    #[must_use]
    pub fn is_telemetry_open(&self) -> bool {
        self.is_telemetry_open
    }

    /// The words on screen.
    #[must_use]
    pub fn shown_text(&self) -> &str {
        &self.shown
    }

    /// Everything said, words still to appear included.
    #[must_use]
    pub fn full_text(&self) -> &str {
        &self.target
    }

    /// Repaints the poll has asked for since the view was made.
    #[must_use]
    pub fn repaints(&self) -> u64 {
        self.repaints
    }

    pub fn set_on_start_stop(&mut self, action: Option<ViewAction>) {
        self.on_start_stop = action;
    }

    pub fn set_on_export(&mut self, action: Option<ViewAction>) {
        self.on_export = action;
    }

    pub fn set_session_active(&mut self, active: bool, cx: &mut Context<Self>) {
        if self.is_session_active != active {
            self.is_session_active = active;
            self.caret_on = true;
            self.last_caret_at = None;
            cx.notify();
        }
    }

    #[must_use]
    pub fn is_session_active(&self) -> bool {
        self.is_session_active
    }

    /// Toggles compact chromeless mode (hides the bottom toolbar and leaves a tiny corner pill).
    pub fn set_chromeless(&mut self, chromeless: bool, cx: &mut Context<Self>) {
        if self.is_chromeless != chromeless {
            self.is_chromeless = chromeless;
            self.rebuild_content();
            cx.notify();
        }
    }

    #[must_use]
    pub fn is_chromeless(&self) -> bool {
        self.is_chromeless
    }

    pub fn set_reduced_motion(&mut self, reduced: bool, cx: &mut Context<Self>) {
        if self.reduced_motion != reduced {
            self.reduced_motion = reduced;
            if reduced {
                self.caret_on = true;
                self.last_caret_at = None;
                self.fades.clear();
                self.rebuild_content();
            }
            cx.notify();
        }
    }

    #[must_use]
    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    pub fn set_slots(&mut self, mut slots: Vec<SttSlot>, cx: &mut Context<Self>) {
        slots.truncate(MAX_SLOTS);
        if self.slots != slots {
            self.slots = slots;
            cx.notify();
        }
    }

    #[must_use]
    pub fn slots(&self) -> &[SttSlot] {
        &self.slots
    }

    /* ───────── Changes ───────── */

    // The two below answer a ladder from within its own update, so they must not touch it.

    fn change_font_size(&mut self, size: f32, cx: &mut Context<Self>) {
        let size = if size.is_finite() {
            size.clamp(MIN_FONT_SIZE, MAX_FONT_SIZE)
        } else {
            text_size::DISPLAY
        };
        if size != self.font_size {
            self.font_size = size;
            cx.notify();
        }
    }

    fn change_opacity(&mut self, opacity: f32, cx: &mut Context<Self>) {
        let opacity = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            DEFAULT_OPACITY
        };
        if opacity != self.opacity {
            self.opacity = opacity;
            cx.notify();
        }
    }

    fn empty(&mut self, cx: &mut Context<Self>) {
        self.target.clear();
        self.tail_len = 0;
        self.show_everything();
        cx.notify();
    }

    /// Records the volatile tail's length. Returns whether what is painted changes with it.
    fn set_tail(&mut self, len: usize) -> bool {
        let moved = self.tail_len != len;
        self.tail_len = len;
        moved && (self.is_epure || self.is_chromeless)
    }

    fn retint_if(&mut self, moved: bool, cx: &mut Context<Self>) {
        if moved {
            self.rebuild_content();
            cx.notify();
        }
    }

    /// Where the tinted tail starts in the words on screen; only the full-bleed presentations
    /// tint it.
    fn tail_from(&self) -> Option<usize> {
        if !(self.is_epure || self.is_chromeless) || self.tail_len == 0 {
            return None;
        }
        let from = self.target.len().checked_sub(self.tail_len)?;
        (from < self.shown.len()).then(|| floor_boundary(&self.shown, from))
    }

    fn retarget(&mut self, target: String, now: Instant, cx: &mut Context<Self>) {
        if target == self.target {
            return;
        }
        self.target = target;
        if !self.is_active {
            self.show_everything();
            cx.notify();
        } else if self.correct(now) {
            cx.notify();
        }
    }

    /// Applies a rewrite of words already on screen. Returns whether there was one.
    fn correct(&mut self, now: Instant) -> bool {
        let Some(fix) = canvas_correction(&self.shown, &self.target) else {
            return false;
        };
        self.shown = fix.corrected;
        // The old fades' places may have moved.
        self.fades.clear();
        for range in char_index_ranges(&self.shown, &fix.new_changed) {
            self.fades.push(Fade {
                range,
                since: now,
                step: 0,
            });
        }
        self.rebuild_content();
        true
    }

    fn show_everything(&mut self) {
        self.shown.clone_from(&self.target);
        self.last_word = None;
        self.fades.clear();
        self.rebuild_content();
    }

    /* ───────── Polling ───────── */

    fn arm_poll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_poll_armed {
            self.is_poll_armed = true;
            cx.on_next_frame(window, Self::poll_frame);
        }
    }

    fn poll_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.is_poll_armed = false;
        if self.is_active {
            self.poll_once(cx);
            self.arm_poll(window, cx);
        }
    }

    /// Looks for anything new and repaints only then. Returns whether it did.
    pub fn poll_once(&mut self, cx: &mut Context<Self>) -> bool {
        self.poll_at(Instant::now(), cx)
    }

    pub(crate) fn poll_at(&mut self, now: Instant, cx: &mut Context<Self>) -> bool {
        // A scope that cannot be seen is no reason to repaint.
        let has_frame = poll_scope(&self.reader, &mut self.last_seq) && self.opacity > 0.0;
        let has_words = self.reveal_due_words(now);
        let has_faded = self.step_fades(now);
        let has_caret = self.tick_caret(now);
        if has_words || has_faded {
            self.rebuild_content();
        }
        let has_news = has_frame || has_words || has_faded || has_caret;
        if has_news {
            self.repaints += 1;
            cx.notify();
        }
        has_news
    }

    fn tick_caret(&mut self, now: Instant) -> bool {
        if !self.is_active || !self.is_session_active || self.reduced_motion {
            self.last_caret_at = None;
            return false;
        }
        let last = match self.last_caret_at {
            Some(last) => last,
            None => {
                self.last_caret_at = Some(now);
                return false;
            }
        };
        if now.saturating_duration_since(last) >= CARET_BLINK_PERIOD {
            self.last_caret_at = Some(now);
            self.caret_on = !self.caret_on;
            true
        } else {
            false
        }
    }

    fn reveal_due_words(&mut self, now: Instant) -> bool {
        if self.shown.len() >= self.target.len() {
            self.last_word = None;
            return false;
        }
        let due = match self.last_word {
            // The first word after a pause does not wait.
            None => {
                self.last_word = Some(now);
                1
            }
            Some(last) => {
                let passed = now.saturating_duration_since(last).as_millis();
                let due = (passed / WORD_INTERVAL.as_millis()) as u32;
                self.last_word = Some(last + WORD_INTERVAL * due);
                due.min(MAX_INTERVALS_PER_FRAME)
            }
        };
        let backlog = self.target.len() - self.shown.len();
        let words = due as usize * (1 + backlog / BACKLOG_PER_WORD);
        let mut has_changed = false;
        for _ in 0..words {
            let Some(word) = step_canvas_word(&self.shown, &self.target) else {
                break;
            };
            let start = self.shown.len();
            self.shown.push_str(word);
            if !self.reduced_motion {
                self.fades.push(Fade {
                    range: start..self.shown.len(),
                    since: now,
                    step: 0,
                });
            }
            has_changed = true;
        }
        has_changed
    }

    fn step_fades(&mut self, now: Instant) -> bool {
        let mut has_changed = false;
        self.fades.retain_mut(|fade| {
            let step = fade.step_at(now);
            has_changed |= step != fade.step;
            fade.step = step;
            step < FADE_STEPS
        });
        has_changed
    }

    /// Makes the painted content from the words and their fades.
    fn rebuild_content(&mut self) {
        let tokens = self.paint_tokens();
        let mut content = TranscriptContent::new(self.shown.clone(), tokens.text);
        let tail_from = self.tail_from();
        if let Some(from) = tail_from {
            content.spans.push((from..self.shown.len(), tokens.accent));
        }
        // A later span wins, so a settling word overrides the tail and ends on its colour.
        content.spans.extend(self.fades.iter().map(|fade| {
            let color = if tail_from.is_some_and(|from| fade.range.start >= from) {
                let t = fade.step as f32 / FADE_STEPS as f32;
                tokens.accent.alpha(0.3 + 0.7 * t)
            } else {
                fade_color(fade.step, &tokens)
            };
            (fade.range.clone(), color)
        }));
        self.content = Rc::new(content);
    }

    /* ───────── Parts ───────── */

    fn scope_config(&self) -> OverlayScopeConfig {
        OverlayScopeConfig {
            opacity: self.opacity,
            reduced_motion: self.reduced_motion,
            ..OverlayScopeConfig::single(self.mode, &self.scope_settings)
        }
    }

    fn telemetry_toggle(&self, cx: &mut Context<Self>) -> Div {
        let tokens = self.paint_tokens();
        let is_open = self.is_telemetry_open;
        let icon = if is_open {
            IconName::ChevronDown
        } else {
            IconName::ChevronUp
        };
        let lit = tokens.text;
        let accent = tokens.accent;
        div()
            .relative()
            .flex()
            .flex_none()
            .justify_center()
            .py(px(space::M))
            .child(
                div()
                    .id("canvas-telemetry-toggle")
                    .debug_selector(|| "canvas-telemetry-toggle".to_owned())
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(space::M))
                    .px(px(space::L))
                    .py(px(space::S))
                    .bg(tokens.ground)
                    .border_1()
                    .border_color(if is_open { accent } else { tokens.hairline })
                    .rounded(px(tokens.radius))
                    .text_size(px(text_size::LABEL))
                    .font_weight(FontWeight::BOLD)
                    .text_color(if is_open { accent } else { tokens.dim })
                    .cursor_pointer()
                    .hover(move |style| style.border_color(accent).text_color(lit))
                    .child(Icon::new(icon).xsmall())
                    .child("TELEMETRY")
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.toggle_telemetry(cx))),
            )
    }

    fn slot_drawer(&self) -> Div {
        let tokens = self.paint_tokens();
        let mono = self.faces.mono.clone();
        div()
            .debug_selector(|| "canvas-slot-drawer".to_owned())
            .relative()
            .flex()
            .flex_row()
            .flex_wrap()
            .flex_none()
            .gap(px(space::S))
            .px(px(space::L))
            .py(px(space::S))
            .bg(tokens.ground.alpha(0.76))
            .border_t_1()
            .border_color(tokens.hairline)
            .children(self.slots.iter().enumerate().map(|(index, slot)| {
                let tone = match slot.status {
                    SlotStatus::Waiting => tokens.dim,
                    SlotStatus::Loading => tokens.warning,
                    SlotStatus::Streaming => tokens.accent,
                    SlotStatus::Done => tokens.ok,
                    SlotStatus::Failed => tokens.danger,
                };
                let status = match slot.latency_ms {
                    Some(ms) => format!("{} · {ms} ms", slot.status.label()),
                    None => slot.status.label().to_owned(),
                };
                div()
                    .debug_selector(move || format!("canvas-slot-{index}"))
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .min_w(px(140.0))
                    .max_w(px(260.0))
                    .flex_1()
                    .px(px(space::S))
                    .py(px(space::XS))
                    .bg(tokens.raised)
                    .border_1()
                    .border_color(if slot.status == SlotStatus::Failed {
                        tokens.danger
                    } else {
                        tokens.hairline
                    })
                    .rounded(px(tokens.radius))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(space::S))
                            .text_size(px(text_size::MICRO))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(tokens.text)
                                    .child(slot.label.clone()),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_none()
                                    .items_center()
                                    .gap(px(3.0))
                                    .font_family(mono.clone())
                                    .text_color(tone)
                                    .child(status_dot(tone, 4.0, 1.0, true))
                                    .child(status),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .truncate()
                            .text_size(px(text_size::LABEL))
                            .text_color(if slot.text.is_empty() {
                                tokens.dim
                            } else {
                                tokens.text
                            })
                            .child(if slot.text.is_empty() {
                                SharedString::from("…")
                            } else {
                                slot.text.clone()
                            }),
                    )
            }))
    }

    fn controls(&self, cx: &mut Context<Self>) -> Div {
        let tokens = self.paint_tokens();
        let modes = ScopeMode::ALL
            .into_iter()
            .enumerate()
            .map(|(index, mode)| {
                chip(
                    ("canvas-mode", index),
                    format!("canvas-mode-{index}"),
                    mode.label(),
                    mode == self.mode,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.set_mode(mode, cx);
                }))
            })
            .collect();
        let view = cx.entity().downgrade();
        let cleared = view.clone();
        let compact = view.clone();
        let copy: ViewAction = Rc::new(move |_, cx| {
            let _ = view.update(cx, |this, cx| this.copy(cx));
        });
        let clear: ViewAction = Rc::new(move |_, cx| {
            let _ = cleared.update(cx, |this, cx| this.clear(cx));
        });
        let toggle_compact: ViewAction = Rc::new(move |_, cx| {
            let _ = compact.update(cx, |this, cx| this.set_chromeless(!this.is_chromeless, cx));
        });
        let session_label = if self.is_session_active {
            "Stop live"
        } else {
            "Start live"
        };
        let session_dot = if self.is_session_active {
            tokens.danger
        } else {
            tokens.ok
        };
        div()
            .relative()
            .flex()
            .flex_row()
            .flex_wrap()
            .flex_none()
            .items_center()
            .gap(px(space::L))
            .p(px(space::L))
            .bg(tokens.ground.alpha(0.82))
            .border_t_1()
            .border_color(tokens.hairline)
            .when_some(self.on_start_stop.clone(), |bar, action| {
                bar.child(status_pill(
                    "canvas-start-stop",
                    session_label,
                    session_dot,
                    self.is_session_active,
                    &tokens,
                    Some(action),
                ))
            })
            .child(chip_strip("Mode", &tokens, modes))
            .child(self.font_ladder.clone())
            .child(self.opacity_ladder.clone())
            .child(div().flex_1())
            .child(text_button(
                "canvas-copy",
                "Copy",
                tokens.accent,
                1.0,
                &tokens,
                Some(copy),
            ))
            .when_some(self.on_export.clone(), |bar, action| {
                bar.child(text_button(
                    "canvas-export",
                    "Export",
                    tokens.accent,
                    1.0,
                    &tokens,
                    Some(action),
                ))
            })
            .child(text_button(
                "canvas-clear",
                "Clear",
                tokens.danger,
                1.0,
                &tokens,
                Some(clear),
            ))
            .when(!self.is_epure, |bar| {
                bar.child(text_button(
                    "canvas-chromeless-toggle",
                    "Compact",
                    tokens.highlight,
                    1.0,
                    &tokens,
                    Some(toggle_compact),
                ))
            })
    }
}

impl Render for LiveCanvasView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tokens = self.paint_tokens();
        let show_chrome = if self.is_epure {
            self.is_telemetry_open
        } else {
            !self.is_chromeless
        };
        // The épuré ring floats clear of the window's edges.
        let scope_inset = if self.is_epure { space::XL * 3.0 } else { 0.0 };
        let style = TranscriptStyle {
            size: self.font_size,
            leading: self.font_size * 1.35,
            doubt: tokens.warning,
            is_centred: true,
        };
        let scope = overlay_scope(Rc::clone(&self.reader), self.scope_config(), tokens)
            .absolute()
            .top(px(scope_inset))
            .bottom(px(scope_inset))
            .left_0()
            .right_0();
        let words =
            transcript_canvas(Rc::clone(&self.content), Rc::clone(&self.layout), style).size_full();
        let show_caret = self.is_session_active && (self.reduced_motion || self.caret_on);
        let expand_pill = (self.is_chromeless && !self.is_epure).then(|| {
            let view = cx.entity().downgrade();
            let expand: ViewAction = Rc::new(move |_, cx| {
                let _ = view.update(cx, |this, cx| this.set_chromeless(false, cx));
            });
            div()
                .absolute()
                .top(px(space::M))
                .right(px(space::M))
                .child(text_button(
                    "canvas-chromeless-toggle",
                    "Controls",
                    tokens.accent,
                    1.0,
                    &tokens,
                    Some(expand),
                ))
        });
        div()
            .debug_selector(|| "live-canvas".to_owned())
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(tokens.ground)
            .text_color(tokens.text)
            .font_family(self.faces.ui.clone())
            .child(scope)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .px(px(space::XL * 2.0))
                    .py(px(space::XL))
                    .font_family(self.faces.transcript.clone())
                    .child(words)
                    .when(show_caret, |box_| {
                        box_.child(
                            div()
                                .absolute()
                                .right(px(space::XL * 1.5))
                                .bottom(px(space::XL))
                                .w(px(3.0))
                                .h(px((self.font_size * 0.7).max(12.0)))
                                .bg(tokens.accent),
                        )
                    }),
            )
            .children(expand_pill)
            .when(show_chrome && !self.slots.is_empty(), |canvas| {
                canvas.child(self.slot_drawer())
            })
            .when(show_chrome, |canvas| canvas.child(self.controls(cx)))
            .when(self.is_epure, |canvas| {
                canvas.child(self.telemetry_toggle(cx))
            })
    }
}

/// The colour of a word `step` steps into its fade: a faint accent first, the text colour last.
fn fade_color(step: u32, tokens: &ThemeTokens) -> Rgba {
    let t = step as f32 / FADE_STEPS as f32;
    mix(tokens.accent, tokens.text, t).alpha(0.3 + 0.7 * t)
}

/// A stream cut in two, without its first `skip` bytes.
fn skip_bytes<'a>(committed: &'a str, tentative: &'a str, skip: usize) -> (&'a str, &'a str) {
    let from_committed = floor_boundary(committed, skip);
    let rest = skip.saturating_sub(committed.len());
    (
        &committed[from_committed..],
        &tentative[floor_boundary(tentative, rest)..],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cleared_prefix_is_skipped_across_the_seam() {
        assert_eq!(skip_bytes("one ", "two", 0), ("one ", "two"));
        assert_eq!(skip_bytes("one ", "two", 4), ("", "two"));
        assert_eq!(skip_bytes("one ", "two", 6), ("", "o"));
        assert_eq!(skip_bytes("one ", "two", 99), ("", ""));
        assert_eq!(skip_bytes("天气", "", 4), ("气", ""));
    }

    #[test]
    fn a_fade_ends_on_the_text_colour() {
        let tokens = ThemeTokens::default();
        assert!(fade_color(0, &tokens).a < 0.5);
        let last = fade_color(FADE_STEPS, &tokens);
        assert!((last.r - tokens.text.r).abs() < 1e-5);
        assert!((last.a - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_fade_moves_in_whole_steps() {
        let start = Instant::now();
        let fade = Fade {
            range: 0..1,
            since: start,
            step: 0,
        };
        assert_eq!(fade.step_at(start), 0);
        assert_eq!(fade.step_at(start + FADE / 2), FADE_STEPS / 2);
        assert_eq!(fade.step_at(start + FADE * 5), FADE_STEPS);
    }
}
