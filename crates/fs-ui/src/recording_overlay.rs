//! The floating recording overlay: a minimal pill, a live streaming card and a notice card.
//!
//! The view never activates or focuses its window; it only paints and calls back. Showing, moving
//! and hiding the native window is the host's job, outside GPUI updates.
//!
//! **Cost.** While the overlay is active one frame callback polls the scope's triple buffer per
//! vsync. It repaints only when the scope's `seq` changed, the reveal moved or the clock's second
//! did; a hidden overlay and a notice poll nothing.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::time::{Duration, Instant};

use fs_core::{LatencyReceipt, Notice, NoticeSeverity, TranscriptToken};
use fs_platform::overlay::{TEXT_SCALE_MAX, TEXT_SCALE_MIN};
use fs_settings::{MULTI_STT_MAX_EXTRA_MODELS, Settings};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, FontWeight, InteractiveElement as _, IntoElement, MouseButton,
    ParentElement as _, Render, Rgba, SharedString, Stateful, StatefulInteractiveElement as _,
    Styled as _, Window, div, linear_color_stop, linear_gradient, px, relative,
};

use crate::overlay_scope::{OverlayScopeConfig, ScopeReader, overlay_scope, poll_scope};
use crate::stream_reveal::{
    DEFAULT_DOUBT_THRESHOLD, DEFAULT_REVEAL_SPEED, StreamReveal, classify_tokens, doubt_ranges,
    reveal_stride,
};
use crate::theme::{ThemeTokens, Typefaces, mix, space, text_size};
use crate::transcript_text::{
    TranscriptContent, TranscriptLayout, TranscriptStyle, transcript_canvas,
};
use crate::widgets::{ViewAction, status_dot, text_button, voice_dot};

/// Logical width of the pill.
pub const PILL_WIDTH: f32 = 340.0;
/// Least logical height of the pill; a taller scope makes it grow.
pub const PILL_HEIGHT: f32 = 44.0;
/// Logical width of the live and notice cards.
pub const CARD_WIDTH: f32 = 460.0;
const LIVE_HEIGHT: f32 = 148.0;
/// Scope height [`LIVE_HEIGHT`] has room for; a taller one makes the card grow.
const LIVE_SCOPE_HEIGHT: f32 = 24.0;
const NOTICE_HEIGHT: f32 = 112.0;
const SLOT_HEIGHT: f32 = 42.0;
const MERGED_BLOCK_HEIGHT: f32 = 44.0;
const SLOTS_PER_ROW: usize = 3;
/// Period of the subtle blink / arming pulse.
const BLINK_PERIOD: Duration = Duration::from_millis(530);
/// Step period of the transcribing / polishing indicator.
const SPINNER_PERIOD: Duration = Duration::from_millis(180);
/// The primary model and every extra one.
pub const MAX_SLOTS: usize = 1 + MULTI_STT_MAX_EXTRA_MODELS;
/// Ground opacity while the window is composited with its own alpha.
const COMPOSITED_ALPHA: f32 = 0.94;
/// Most reveal ticks made up for at once after a stall.
const MAX_TICKS_PER_FRAME: usize = 8;

/// How the live transcript appears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevealOptions {
    /// Off: each update lands at once.
    pub is_animated: bool,
    /// Reveal ticks per second.
    pub speed: u32,
    /// Whether text already on screen may be retyped, or a rewrite lands as one block.
    pub back_correction: bool,
}

impl Default for RevealOptions {
    fn default() -> Self {
        Self {
            is_animated: true,
            speed: DEFAULT_REVEAL_SPEED,
            back_correction: false,
        }
    }
}

/// What the overlay looks like.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayOptions {
    pub tokens: ThemeTokens,
    pub faces: Typefaces,
    pub scope: OverlayScopeConfig,
    pub reveal: RevealOptions,
    /// Tokens scored below this are underlined with dots.
    pub doubt_threshold: f32,
    /// Whether the window has per-pixel alpha. Without it the card is opaque and square, and the
    /// compositor rounds the window.
    pub uses_direct_composition: bool,
}

impl Default for OverlayOptions {
    fn default() -> Self {
        Self {
            tokens: ThemeTokens::default(),
            faces: Typefaces::default(),
            scope: OverlayScopeConfig::default(),
            reveal: RevealOptions::default(),
            doubt_threshold: DEFAULT_DOUBT_THRESHOLD,
            uses_direct_composition: true,
        }
    }
}

impl OverlayOptions {
    /// The user's fonts and scope, painted with `tokens`.
    #[must_use]
    pub fn from_settings(settings: &Settings, tokens: ThemeTokens) -> Self {
        Self {
            tokens,
            faces: Typefaces::from_settings(&settings.typography),
            scope: OverlayScopeConfig::from_settings(&settings.overlay_scope),
            ..Self::default()
        }
    }
}

/// What the overlay's controls do. A control without an action is not drawn.
#[derive(Clone, Default)]
pub struct OverlayActions {
    pub on_cancel: Option<ViewAction>,
    pub on_stop: Option<ViewAction>,
    pub on_dismiss: Option<ViewAction>,
    /// The notice's own button.
    pub on_notice_action: Option<ViewAction>,
    /// The grip was pressed: the host starts moving the window, without activating it.
    pub on_drag_start: Option<ViewAction>,
}

/// Where one model of a Multi-STT session stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotStatus {
    #[default]
    Waiting,
    Loading,
    Streaming,
    Done,
    Failed,
}

impl SlotStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Waiting => "waiting",
            Self::Loading => "loading",
            Self::Streaming => "live",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    fn color(self, tokens: &ThemeTokens) -> Rgba {
        match self {
            Self::Waiting => tokens.dim,
            Self::Loading => tokens.warning,
            Self::Streaming => tokens.accent,
            Self::Done => tokens.ok,
            Self::Failed => tokens.danger,
        }
    }
}

/// One cell of the Multi-STT grid.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SttSlot {
    pub label: SharedString,
    pub status: SlotStatus,
    pub text: SharedString,
    pub latency_ms: Option<u64>,
}

/// A notice and the label of its own button, if it has one.
#[derive(Clone, Debug, PartialEq)]
pub struct NoticeCard {
    pub notice: Notice,
    pub action: Option<SharedString>,
}

/// High-level lifecycle phase rendered by the overlay card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlayPhase {
    #[default]
    Idle,
    /// Microphone is warming up; shows a subtle pulsing accent dot.
    Arming,
    /// Actively capturing and streaming speech.
    Listening,
    /// Audio stopped and the STT engine is finalizing text.
    Transcribing,
    /// Post-processing / LLM cleanup is refining the transcript.
    Polishing,
}

impl OverlayPhase {
    #[must_use]
    pub const fn label(self) -> Option<&'static str> {
        match self {
            Self::Idle => None,
            Self::Arming => Some("Arming…"),
            Self::Listening => None,
            Self::Transcribing => Some("Transcribing…"),
            Self::Polishing => Some("Polishing…"),
        }
    }

    #[must_use]
    pub const fn is_working(self) -> bool {
        matches!(self, Self::Transcribing | Self::Polishing)
    }
}

/// Which card is shown.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum OverlayCard {
    #[default]
    Minimal,
    Live,
    Notice(Box<NoticeCard>),
}

/// The overlay window's content.
pub struct RecordingOverlayView {
    reader: ScopeReader,
    options: OverlayOptions,
    actions: OverlayActions,
    card: OverlayCard,
    phase: OverlayPhase,
    text_scale: f32,
    reduced_motion: bool,

    is_active: bool,
    is_poll_armed: bool,
    last_seq: u64,
    repaints: u64,
    anim_step: u64,
    last_anim_at: Option<Instant>,

    started_at: Option<Instant>,
    elapsed_seconds: u64,
    model: SharedString,
    receipt: Option<LatencyReceipt>,
    failed_chunks: u32,
    merged_text: Option<SharedString>,

    target: String,
    committed_bytes: usize,
    doubts: Vec<Range<usize>>,
    reveal: StreamReveal,
    last_tick: Option<Instant>,
    content: Rc<TranscriptContent>,
    layout: Rc<RefCell<TranscriptLayout>>,
    slots: Vec<SttSlot>,
}

impl RecordingOverlayView {
    /// An inactive pill; [`Self::set_active`] starts it.
    #[must_use]
    pub fn new(reader: ScopeReader, options: OverlayOptions, actions: OverlayActions) -> Self {
        let content = TranscriptContent::new(String::new(), options.tokens.dim);
        Self {
            reader,
            options,
            actions,
            card: OverlayCard::default(),
            phase: OverlayPhase::default(),
            text_scale: TEXT_SCALE_MIN,
            reduced_motion: false,
            is_active: false,
            is_poll_armed: false,
            last_seq: 0,
            repaints: 0,
            anim_step: 0,
            last_anim_at: None,
            started_at: None,
            elapsed_seconds: 0,
            model: SharedString::default(),
            receipt: None,
            failed_chunks: 0,
            merged_text: None,
            target: String::new(),
            committed_bytes: 0,
            doubts: Vec::new(),
            reveal: StreamReveal::default(),
            last_tick: None,
            content: Rc::new(content),
            layout: Rc::default(),
            slots: Vec::new(),
        }
    }

    /* ───────── Host interface ───────── */

    /// Starts or stops polling. A hidden overlay must be inactive.
    pub fn set_active(&mut self, is_active: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.is_active = is_active;
        if is_active {
            self.arm_poll(window, cx);
        } else {
            // Nothing will tick the reveal any more, so it does not stop half way.
            self.last_anim_at = None;
            self.show_whole_transcript();
        }
        cx.notify();
    }

    /// Shows `card`. Leaving a notice resumes the polling it paused.
    pub fn set_card(&mut self, card: OverlayCard, window: &mut Window, cx: &mut Context<Self>) {
        self.card = card;
        if self.is_active {
            self.arm_poll(window, cx);
        }
        cx.notify();
    }

    #[must_use]
    pub fn card(&self) -> &OverlayCard {
        &self.card
    }

    /// Updates the lifecycle indicator (arming pulse, listening caret, working spinner).
    pub fn set_phase(&mut self, phase: OverlayPhase, cx: &mut Context<Self>) {
        if self.phase != phase {
            self.phase = phase;
            self.anim_step = 0;
            self.last_anim_at = None;
            cx.notify();
        }
    }

    #[must_use]
    pub fn phase(&self) -> OverlayPhase {
        self.phase
    }

    /// Records how many chunks failed to merge/transcribe in the current session.
    pub fn set_failed_chunks(&mut self, count: u32, cx: &mut Context<Self>) {
        if self.failed_chunks != count {
            self.failed_chunks = count;
            cx.notify();
        }
    }

    #[must_use]
    pub fn failed_chunks(&self) -> u32 {
        self.failed_chunks
    }

    /// Sets an explicit merged Multi-STT result shown distinctly below the slot columns.
    pub fn set_merged_text(&mut self, text: Option<SharedString>, cx: &mut Context<Self>) {
        if self.merged_text != text {
            self.merged_text = text;
            cx.notify();
        }
    }

    #[must_use]
    pub fn merged_text(&self) -> Option<&SharedString> {
        self.merged_text.as_ref()
    }

    /// Disables pulsing dots, blinking carets, spinner stepping, and scope outer glow.
    pub fn set_reduced_motion(&mut self, reduced: bool, cx: &mut Context<Self>) {
        if self.reduced_motion != reduced {
            self.reduced_motion = reduced;
            if reduced {
                self.last_anim_at = None;
            }
            cx.notify();
        }
    }

    #[must_use]
    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    /// Live speaking pace in words per minute, when at least one word and one second elapsed.
    #[must_use]
    pub fn live_wpm(&self) -> Option<u32> {
        let words = self.content.text.split_whitespace().count();
        compute_wpm(self.elapsed_seconds, words)
    }

    /// A new recording: the clock starts and the last one's texts go.
    pub fn begin_session(&mut self, model: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.started_at = Some(Instant::now());
        self.elapsed_seconds = 0;
        self.phase = OverlayPhase::Listening;
        self.model = model.into();
        self.receipt = None;
        self.failed_chunks = 0;
        self.merged_text = None;
        self.slots.clear();
        self.target.clear();
        self.committed_bytes = 0;
        self.doubts.clear();
        self.show_whole_transcript();
        cx.notify();
    }

    /// The recording ended: the clock stops where it is and the badge shows the timings.
    pub fn end_session(&mut self, receipt: Option<LatencyReceipt>, cx: &mut Context<Self>) {
        self.started_at = None;
        self.phase = OverlayPhase::Idle;
        self.last_anim_at = None;
        self.receipt = receipt;
        cx.notify();
    }

    /// Takes the stream's text, cut where the model stops being sure, and the scored tokens.
    pub fn set_transcript(
        &mut self,
        committed: &str,
        tentative: &str,
        tokens: &[TranscriptToken],
        cx: &mut Context<Self>,
    ) {
        self.target.clear();
        self.target.push_str(committed);
        self.target.push_str(tentative);
        self.committed_bytes = committed.len();
        self.doubts = doubt_ranges(&classify_tokens(
            &self.target,
            tokens,
            self.options.doubt_threshold,
        ));
        if self.options.reveal.is_animated && self.is_active {
            // The seam may have moved under text that is already on screen.
            if self.target.starts_with(self.reveal.shown()) {
                self.rebuild_content();
            }
        } else {
            self.show_whole_transcript();
        }
        cx.notify();
    }

    /// Replaces the Multi-STT grid: the primary model first, then the extra ones.
    pub fn set_slots(&mut self, mut slots: Vec<SttSlot>, cx: &mut Context<Self>) {
        slots.truncate(MAX_SLOTS);
        if self.slots != slots {
            self.slots = slots;
            cx.notify();
        }
    }

    /// Replaces one cell. An index without a cell is ignored: its session is over.
    pub fn set_slot(&mut self, index: usize, slot: SttSlot, cx: &mut Context<Self>) {
        if let Some(shown) = self.slots.get_mut(index)
            && *shown != slot
        {
            *shown = slot;
            cx.notify();
        }
    }

    #[must_use]
    pub fn slots(&self) -> &[SttSlot] {
        &self.slots
    }

    pub fn set_options(&mut self, mut options: OverlayOptions, cx: &mut Context<Self>) {
        // Preserve the detected DirectComposition runtime flag across settings/theme updates.
        options.uses_direct_composition = self.options.uses_direct_composition;
        if self.options != options {
            self.options = options;
            self.layout = Rc::default();
            self.rebuild_content();
            cx.notify();
        }
    }

    pub fn set_uses_direct_composition(&mut self, value: bool, cx: &mut Context<Self>) {
        if self.options.uses_direct_composition != value {
            self.options.uses_direct_composition = value;
            cx.notify();
        }
    }

    #[must_use]
    pub fn uses_direct_composition(&self) -> bool {
        self.options.uses_direct_composition
    }

    /// Takes the OS accessibility text scale.
    pub fn set_text_scale(&mut self, scale: f32, cx: &mut Context<Self>) {
        let scale = if scale.is_finite() {
            scale.clamp(TEXT_SCALE_MIN, TEXT_SCALE_MAX)
        } else {
            TEXT_SCALE_MIN
        };
        if (self.text_scale - scale).abs() > 0.005 {
            self.text_scale = scale;
            cx.notify();
        }
    }

    #[must_use]
    pub fn text_scale(&self) -> f32 {
        self.text_scale
    }

    /// Logical size the current card wants, before the text scale, which
    /// `fs_platform::overlay::compute_overlay_rect` applies itself.
    #[must_use]
    pub fn preferred_size(&self) -> [f32; 2] {
        match &self.card {
            OverlayCard::Minimal => {
                let [_, scope_height] = self.options.scope.block_size();
                [PILL_WIDTH, PILL_HEIGHT.max(scope_height + 2.0 * space::M)]
            }
            OverlayCard::Live => {
                let rows = self.slots.len().div_ceil(SLOTS_PER_ROW);
                let [_, scope_height] = self.options.scope.block_size();
                let merged_extra = if !self.slots.is_empty() && self.merged_text.is_some() {
                    MERGED_BLOCK_HEIGHT + space::S
                } else {
                    0.0
                };
                [
                    CARD_WIDTH,
                    LIVE_HEIGHT
                        + (scope_height - LIVE_SCOPE_HEIGHT).max(0.0)
                        + rows as f32 * (SLOT_HEIGHT + space::S)
                        + merged_extra,
                ]
            }
            OverlayCard::Notice(_) => [CARD_WIDTH, NOTICE_HEIGHT],
        }
    }

    /// The transcript on screen.
    #[must_use]
    pub fn shown_text(&self) -> &str {
        &self.content.text
    }

    /// The stretches on screen that are underlined as doubtful.
    pub fn doubted_text(&self) -> impl Iterator<Item = &str> + '_ {
        let text = self.content.text.as_str();
        self.content.doubts.iter().map(move |at| &text[at.clone()])
    }

    /// Repaints the poll has asked for since the view was made.
    #[must_use]
    pub fn repaints(&self) -> u64 {
        self.repaints
    }

    /* ───────── Polling ───────── */

    fn arm_poll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_poll_armed && !matches!(self.card, OverlayCard::Notice(_)) {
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
        let now = Instant::now();
        let has_frame = poll_scope(&self.reader, &mut self.last_seq);
        let has_text = self.card == OverlayCard::Live && self.tick_reveal(now);
        let has_second = self.tick_clock(now);
        let has_motion = self.tick_motion(now);
        let has_news = has_frame || has_text || has_second || has_motion;
        if has_news {
            self.repaints += 1;
            cx.notify();
        }
        has_news
    }

    fn needs_motion(&self) -> bool {
        self.is_active
            && !self.reduced_motion
            && !matches!(self.card, OverlayCard::Notice(_))
            && (self.phase == OverlayPhase::Arming
                || self.phase.is_working()
                || (self.phase == OverlayPhase::Listening && self.card == OverlayCard::Live))
    }

    fn tick_motion(&mut self, now: Instant) -> bool {
        if !self.needs_motion() {
            self.last_anim_at = None;
            return false;
        }
        let period = if self.phase.is_working() {
            SPINNER_PERIOD
        } else {
            BLINK_PERIOD
        };
        let last = match self.last_anim_at {
            Some(last) => last,
            None => {
                self.last_anim_at = Some(now);
                return false;
            }
        };
        if now.saturating_duration_since(last) >= period {
            self.last_anim_at = Some(now);
            self.anim_step = self.anim_step.wrapping_add(1);
            true
        } else {
            false
        }
    }

    fn tick_clock(&mut self, now: Instant) -> bool {
        let Some(started_at) = self.started_at else {
            return false;
        };
        let seconds = now.saturating_duration_since(started_at).as_secs();
        std::mem::replace(&mut self.elapsed_seconds, seconds) != seconds
    }

    fn tick_reveal(&mut self, now: Instant) -> bool {
        if self.reveal.shown() == self.target {
            self.last_tick = None;
            return false;
        }
        let speed = match self.options.reveal.speed {
            0 => DEFAULT_REVEAL_SPEED,
            speed => speed,
        };
        let tick = Duration::from_secs(1) / speed;
        let last = self.last_tick.unwrap_or(now);
        let due = (now.saturating_duration_since(last).as_nanos() / tick.as_nanos().max(1)) as u32;
        // What is left of a tick is carried over, so the speed does not depend on the display's.
        self.last_tick = Some(last + tick * due);
        self.reveal_ticks((due as usize).min(MAX_TICKS_PER_FRAME))
    }

    fn reveal_ticks(&mut self, ticks: usize) -> bool {
        if ticks == 0 {
            return false;
        }
        let options = self.options.reveal;
        let wanted = self.target.chars().count();
        let mut has_changed = false;
        for _ in 0..ticks {
            let hidden = wanted.saturating_sub(self.reveal.revealed());
            let stride = reveal_stride(hidden, options.speed);
            has_changed |= self
                .reveal
                .advance(&self.target, stride, options.back_correction);
        }
        if has_changed {
            self.rebuild_content();
        }
        has_changed
    }

    fn show_whole_transcript(&mut self) {
        self.reveal.finish(&self.target);
        self.last_tick = None;
        self.rebuild_content();
    }

    /// Makes the painted content from the reveal. The old one's layout goes with it.
    fn rebuild_content(&mut self) {
        let tokens = self.options.tokens;
        let shown = self.reveal.shown();
        let (committed, _) = self.reveal.split(self.committed_bytes);
        let mut content = TranscriptContent::new(shown.to_owned(), tokens.dim);
        content.spans.push((0..committed.len(), tokens.text));
        content.doubts = self
            .doubts
            .iter()
            .filter(|doubt| doubt.start < shown.len())
            .map(|doubt| doubt.start..doubt.end.min(shown.len()))
            .filter(|doubt| {
                shown.is_char_boundary(doubt.start) && shown.is_char_boundary(doubt.end)
            })
            .collect();
        if *self.content != content {
            self.content = Rc::new(content);
        }
    }

    /* ───────── Parts ───────── */

    fn is_speaking(&self) -> bool {
        self.reader.borrow().peek().vad_active
    }

    /// The card's outline. Without per-pixel alpha it is opaque and square.
    fn surface(&self, id: &'static str, border: Rgba) -> Stateful<Div> {
        let (ground, radius) =
            card_surface(self.options.uses_direct_composition, &self.options.tokens);
        let scale = self.text_scale;
        div()
            .id(id)
            .debug_selector(move || id.to_owned())
            .size_full()
            .overflow_hidden()
            .px(px(space::L * scale))
            .py(px(space::M * scale))
            .bg(ground)
            .border_1()
            .border_color(border)
            .rounded(px(radius))
            .font_family(self.options.faces.overlay.clone())
            .text_size(px(text_size::BODY * scale))
            .text_color(self.options.tokens.text)
    }

    /// Six dots the window is dragged by.
    fn grip(&self) -> Option<Stateful<Div>> {
        let action = self.actions.on_drag_start.clone()?;
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let dot = move || {
            div()
                .w(px(2.0 * scale))
                .h(px(2.0 * scale))
                .rounded(px(scale))
                .bg(tokens.dim)
        };
        let column = move || {
            div()
                .flex()
                .flex_col()
                .gap(px(2.0 * scale))
                .children([dot(), dot(), dot()])
        };
        let glow = tokens.hover_glow();
        Some(
            div()
                .id("overlay-grip")
                .debug_selector(|| "overlay-grip".to_owned())
                .flex()
                .flex_row()
                .flex_none()
                .gap(px(2.0 * scale))
                .p(px(3.0 * scale))
                .rounded(px(tokens.radius))
                .cursor_pointer()
                .hover(move |style| style.bg(glow))
                .on_mouse_down(MouseButton::Left, move |_, window, cx| action(window, cx))
                .children([column(), column()]),
        )
    }

    /// Arming pulsing dot, working 3-bar spinner, or standard voice-activity dot.
    fn phase_indicator(&self) -> Div {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        match self.phase {
            OverlayPhase::Arming => {
                let pulse = if self.reduced_motion || self.anim_step.is_multiple_of(2) {
                    1.0
                } else {
                    0.35
                };
                status_dot(tokens.accent.alpha(pulse), 8.0, scale, true)
            }
            OverlayPhase::Transcribing | OverlayPhase::Polishing => {
                let active_bar = if self.reduced_motion {
                    1
                } else {
                    (self.anim_step % 3) as usize
                };
                let bar_color = if self.phase == OverlayPhase::Polishing {
                    tokens.highlight
                } else {
                    tokens.accent
                };
                div()
                    .flex()
                    .flex_row()
                    .flex_none()
                    .items_center()
                    .gap(px(2.0 * scale))
                    .children((0..3).map(|idx| {
                        let lit = idx == active_bar;
                        div()
                            .w(px(2.5 * scale))
                            .h(px((if lit { 10.0 } else { 5.0 }) * scale))
                            .rounded(px(scale))
                            .bg(if lit {
                                bar_color
                            } else {
                                tokens.dim.alpha(0.45)
                            })
                    }))
            }
            OverlayPhase::Idle | OverlayPhase::Listening => {
                voice_dot(self.is_speaking(), scale, &tokens)
            }
        }
    }

    /// Compact phase label ("Arming…", "Transcribing…", "Polishing…") when applicable.
    fn phase_badge(&self) -> Option<Div> {
        let label = self.phase.label()?;
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let tone = match self.phase {
            OverlayPhase::Arming => tokens.accent,
            OverlayPhase::Transcribing => tokens.warning,
            OverlayPhase::Polishing => tokens.highlight,
            OverlayPhase::Idle | OverlayPhase::Listening => tokens.dim,
        };
        Some(
            div()
                .flex_none()
                .px(px(space::S * scale))
                .py(px(1.0 * scale))
                .border_1()
                .border_color(tone.alpha(0.55))
                .rounded(px(tokens.radius))
                .text_size(px(text_size::MICRO * scale))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tone)
                .child(label),
        )
    }

    /// Subtle warning badge rendered when one or more Multi-STT / live chunks failed.
    fn failed_chunks_badge(&self) -> Option<Div> {
        if self.failed_chunks == 0 {
            return None;
        }
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let text = if self.failed_chunks == 1 {
            "1 failed".to_owned()
        } else {
            format!("{} failed", self.failed_chunks)
        };
        Some(
            div()
                .debug_selector(|| "overlay-failed-chunks".to_owned())
                .flex()
                .flex_row()
                .flex_none()
                .items_center()
                .gap(px(3.0 * scale))
                .px(px(space::S * scale))
                .py(px(1.0 * scale))
                .bg(tokens.warning.alpha(0.14))
                .border_1()
                .border_color(tokens.warning.alpha(0.65))
                .rounded(px(tokens.radius))
                .text_size(px(text_size::MICRO * scale))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tokens.warning)
                .child(status_dot(tokens.warning, 5.0, scale, true))
                .child(text),
        )
    }

    /// Compact tabular-monospace elapsed timer + live WPM readout (`00:12 · 142 wpm`).
    fn clock(&self) -> Div {
        let words = self.content.text.split_whitespace().count();
        let text = format_speech_stats(self.elapsed_seconds, words);
        div()
            .flex_none()
            .font_family(self.options.faces.mono.clone())
            .text_size(px(text_size::LABEL * self.text_scale))
            .text_color(self.options.tokens.text)
            .child(text)
    }

    /// The model, and how long its last answer took.
    fn badge(&self) -> Option<Div> {
        let latency = self.receipt.map(|receipt| receipt.transcribe_ms);
        let words = match (self.model.is_empty(), latency) {
            (true, None) => return None,
            (true, Some(ms)) => SharedString::from(format!("{ms} ms")),
            (false, None) => self.model.clone(),
            (false, Some(ms)) => SharedString::from(format!("{} · {ms} ms", self.model)),
        };
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        Some(
            div()
                .flex_none()
                .max_w(px(112.0 * scale))
                .truncate()
                .px(px(space::S * scale))
                .border_1()
                .border_color(tokens.hairline)
                .rounded(px(tokens.radius))
                .text_size(px(text_size::MICRO * scale))
                .text_color(tokens.dim)
                .child(words),
        )
    }

    fn button(
        &self,
        id: &'static str,
        label: impl Into<SharedString>,
        tone: Rgba,
        action: &Option<ViewAction>,
    ) -> Option<Stateful<Div>> {
        let action = action.clone()?;
        let (scale, tokens) = (self.text_scale, &self.options.tokens);
        Some(text_button(id, label, tone, scale, tokens, Some(action)))
    }

    fn action_pill(
        &self,
        id: &'static str,
        label: &'static str,
        tone: Rgba,
        is_stop_square: bool,
        action: &Option<ViewAction>,
    ) -> Option<Stateful<Div>> {
        let action = action.clone()?;
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let lit = tokens.text;
        let glow = tokens.hover_glow();
        let active_bg = mix(tokens.raised, tone, 0.24);
        let glyph = if is_stop_square {
            div()
                .flex_none()
                .w(px(6.0 * scale))
                .h(px(6.0 * scale))
                .rounded(px(1.0))
                .bg(tone)
                .into_any_element()
        } else {
            div()
                .flex_none()
                .text_size(px(text_size::LABEL * scale))
                .text_color(tone)
                .child("×")
                .into_any_element()
        };
        Some(
            div()
                .id(id)
                .debug_selector(move || id.to_owned())
                .flex()
                .flex_row()
                .flex_none()
                .items_center()
                .gap(px(space::S * scale))
                .px(px(6.0 * scale))
                .py(px(2.5 * scale))
                .bg(tokens.raised)
                .border_1()
                .border_color(tokens.hairline)
                .rounded(px(tokens.radius))
                .text_size(px(text_size::LABEL * scale))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tokens.dim)
                .cursor_pointer()
                .hover(move |style| style.bg(glow).border_color(tone).text_color(lit))
                .active(move |style| style.bg(active_bg).border_color(tone).text_color(lit))
                .on_click(move |_, window, cx| action(window, cx))
                .child(glyph)
                .child(label),
        )
    }

    /// The views inside the card; the background ring is [`Self::background`]'s.
    fn scope_config(&self) -> OverlayScopeConfig {
        OverlayScopeConfig {
            scale: self.text_scale,
            reduced_motion: self.reduced_motion,
            ..self.options.scope.without_background()
        }
    }

    /// The circular figure behind the whole card. Add it first, so everything else is on top.
    fn background(&self) -> Option<Div> {
        let mut config = self.options.scope.background_layer()?;
        config.reduced_motion = self.reduced_motion;
        let scope = overlay_scope(Rc::clone(&self.reader), config, self.options.tokens);
        Some(
            div()
                .debug_selector(|| "overlay-background".to_owned())
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .child(scope.size_full()),
        )
    }

    /* ───────── Cards ───────── */

    fn minimal_card(&self) -> AnyElement {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let config = self.scope_config();
        let [_, height] = config.block_size();
        self.surface("overlay-minimal", tokens.hairline)
            .relative()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(space::M * scale))
            .children(self.background())
            .children(self.grip())
            .child(self.phase_indicator())
            .children(self.phase_badge())
            .child(
                overlay_scope(Rc::clone(&self.reader), config, tokens)
                    .flex_1()
                    .min_w_0()
                    .h(px(height.max(1.0))),
            )
            .child(self.clock())
            .children(self.failed_chunks_badge())
            .children(self.badge())
            .children(self.action_pill(
                "overlay-cancel",
                "Cancel",
                tokens.danger,
                false,
                &self.actions.on_cancel,
            ))
            .into_any_element()
    }

    fn live_card(&self) -> AnyElement {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let config = self.scope_config();
        let [width, height] = config.block_size();
        let (ground, _) = card_surface(self.options.uses_direct_composition, &tokens);
        let header = div()
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .gap(px(space::M * scale))
            .children(self.grip())
            .child(self.phase_indicator())
            .children(self.phase_badge())
            .when(width > 0.0, |header| {
                header.child(
                    overlay_scope(Rc::clone(&self.reader), config, tokens)
                        // A wide scope narrows before it pushes the buttons off the card.
                        .flex_shrink_1()
                        .min_w_0()
                        .w(px(width))
                        .h(px(height)),
                )
            })
            .child(self.clock())
            .children(self.failed_chunks_badge())
            .children(self.badge())
            .child(div().flex_1())
            .children(self.action_pill(
                "overlay-stop",
                "Stop",
                tokens.accent,
                true,
                &self.actions.on_stop,
            ))
            .children(self.action_pill(
                "overlay-cancel",
                "Cancel",
                tokens.danger,
                false,
                &self.actions.on_cancel,
            ));
        let size = text_size::TRANSCRIPT * scale;
        let style = TranscriptStyle {
            size,
            leading: size * 1.4,
            doubt: tokens.warning,
            is_centred: false,
        };
        let show_caret = self.is_active
            && matches!(self.phase, OverlayPhase::Arming | OverlayPhase::Listening)
            && (self.reduced_motion || self.anim_step.is_multiple_of(2));
        let has_text = !self.content.text.is_empty();
        let placeholder = match self.phase {
            OverlayPhase::Arming => "Warming up microphone…",
            OverlayPhase::Transcribing => "Transcribing…",
            OverlayPhase::Polishing => "Polishing transcript…",
            OverlayPhase::Idle | OverlayPhase::Listening => "Listening…",
        };
        let transcript = div()
            .debug_selector(|| "overlay-transcript".to_owned())
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_hidden()
            .font_family(self.options.faces.transcript.clone())
            .child(if !has_text {
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(space::S * scale))
                    .text_size(px(size))
                    .text_color(tokens.dim)
                    .child(placeholder)
                    .when(show_caret, |row| {
                        row.child(div().w(px(2.0 * scale)).h(px(size)).bg(tokens.accent))
                    })
                    .into_any_element()
            } else {
                div()
                    .relative()
                    .size_full()
                    .child(
                        transcript_canvas(Rc::clone(&self.content), Rc::clone(&self.layout), style)
                            .size_full(),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .right_0()
                            .h(px(14.0 * scale))
                            .bg(linear_gradient(
                                180.0,
                                linear_color_stop(ground, 0.0),
                                linear_color_stop(ground.alpha(0.0), 1.0),
                            )),
                    )
                    .when(show_caret, |box_| {
                        box_.child(
                            div()
                                .absolute()
                                .right_0()
                                .bottom(px(2.0 * scale))
                                .w(px(2.5 * scale))
                                .h(px(size * 0.9))
                                .bg(tokens.accent),
                        )
                    })
                    .into_any_element()
            });
        let merged_block = (!self.slots.is_empty())
            .then(|| {
                self.merged_text
                    .clone()
                    .or_else(|| has_text.then(|| SharedString::from(self.content.text.clone())))
            })
            .flatten()
            .map(|text| self.merged_result_block(text));
        self.surface("overlay-live", tokens.hairline)
            .relative()
            .flex()
            .flex_col()
            .gap(px(space::M * scale))
            .children(self.background())
            .child(header)
            .child(transcript)
            .when(!self.slots.is_empty(), |card| card.child(self.slot_grid()))
            .children(merged_block)
            .into_any_element()
    }

    fn merged_result_block(&self, text: SharedString) -> Div {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        div()
            .debug_selector(|| "overlay-merged".to_owned())
            .flex()
            .flex_col()
            .flex_none()
            .w_full()
            .gap(px(2.0 * scale))
            .px(px(space::M * scale))
            .py(px(space::S * scale))
            .bg(tokens.panel)
            .border_l_2()
            .border_color(tokens.accent)
            .rounded(px(tokens.radius))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(space::S * scale))
                    .text_size(px(text_size::MICRO * scale))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(tokens.accent)
                    .child("MERGED"),
            )
            .child(
                div()
                    .w_full()
                    .whitespace_normal()
                    .text_size(px(text_size::LABEL * scale))
                    .text_color(tokens.text)
                    .child(text),
            )
    }

    fn slot_grid(&self) -> Div {
        div()
            .flex()
            .flex_row()
            .flex_wrap()
            .flex_none()
            .w_full()
            .gap(px(space::S * self.text_scale))
            .children(
                self.slots
                    .iter()
                    .enumerate()
                    .map(|(index, slot)| self.slot_cell(index, slot)),
            )
    }

    fn slot_cell(&self, index: usize, slot: &SttSlot) -> Div {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let tone = slot.status.color(&tokens);
        let status = match slot.latency_ms {
            Some(ms) => format!("{} · {ms} ms", slot.status.label()),
            None => slot.status.label().to_owned(),
        };
        let header = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(space::S * scale))
            .text_size(px(text_size::MICRO * scale))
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
                    .gap(px(3.0 * scale))
                    .px(px(3.0 * scale))
                    .rounded(px(tokens.radius))
                    .bg(tone.alpha(0.14))
                    .font_family(self.options.faces.mono.clone())
                    .text_color(tone)
                    .child(status_dot(tone, 4.0, scale, true))
                    .child(status),
            );
        div()
            .debug_selector(move || format!("overlay-slot-{index}"))
            // Three readable columns to a row, with room for wrapped live text.
            .flex()
            .flex_col()
            .gap(px(2.0 * scale))
            .w(relative(0.32))
            .min_h(px(SLOT_HEIGHT * scale))
            .overflow_hidden()
            .px(px(space::S * scale))
            .py(px(space::XS * scale))
            .bg(tokens.raised)
            .border_1()
            .border_color(if slot.status == SlotStatus::Failed {
                tokens.danger
            } else if slot.status == SlotStatus::Streaming {
                tokens.accent.alpha(0.6)
            } else {
                tokens.hairline
            })
            .rounded(px(tokens.radius))
            .child(header)
            .child(
                div()
                    .w_full()
                    .whitespace_normal()
                    .text_size(px(text_size::LABEL * scale))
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
    }

    fn notice_card(&self, card: &NoticeCard) -> AnyElement {
        let tokens = self.options.tokens;
        let scale = self.text_scale;
        let notice = &card.notice;
        let (tone, word) = match notice.severity {
            NoticeSeverity::Info => (tokens.accent, "Info"),
            NoticeSeverity::Warning => (tokens.warning, "Warning"),
            NoticeSeverity::Error => (tokens.danger, "Error"),
        };
        let heading = div()
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .gap(px(space::M * scale))
            .children(self.grip())
            .child(
                div()
                    .flex_none()
                    .text_size(px(text_size::TITLE * scale))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(tone)
                    .child(word),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(text_size::MICRO * scale))
                    .text_color(tokens.dim)
                    .child(notice.code.as_str().to_owned()),
            )
            .children(card.action.clone().and_then(|label| {
                self.button(
                    "overlay-notice-action",
                    label,
                    tokens.accent,
                    &self.actions.on_notice_action,
                )
            }))
            .children(self.button("overlay-dismiss", "Dismiss", tone, &self.actions.on_dismiss));
        self.surface("overlay-notice", tone)
            .flex()
            .flex_col()
            .gap(px(space::S * scale))
            .child(heading)
            .child(
                div()
                    .id("overlay-notice-text")
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .child(div().child(notice.message.clone()))
                    .children(
                        notice
                            .remedy
                            .clone()
                            .map(|remedy| div().text_color(tokens.dim).child(remedy)),
                    ),
            )
            .into_any_element()
    }
}

impl Render for RecordingOverlayView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        match &self.card {
            OverlayCard::Minimal => self.minimal_card(),
            OverlayCard::Live => self.live_card(),
            OverlayCard::Notice(card) => self.notice_card(card),
        }
    }
}

/// Ground colour and corner radius of a card. Without DirectComposition the swapchain has no
/// alpha, so the ground is opaque and reaches the corners the compositor rounds.
fn card_surface(uses_direct_composition: bool, tokens: &ThemeTokens) -> (Rgba, f32) {
    if uses_direct_composition {
        (tokens.ground.alpha(COMPOSITED_ALPHA), tokens.radius)
    } else {
        (tokens.ground, 0.0)
    }
}

/// `m:ss`, or `h:mm:ss` from an hour on.
#[must_use]
pub fn format_elapsed(seconds: u64) -> String {
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

/// Computes live speaking pace in words per minute when both time and words are positive.
fn compute_wpm(elapsed_seconds: u64, word_count: usize) -> Option<u32> {
    if elapsed_seconds == 0 || word_count == 0 {
        return None;
    }
    let wpm = (word_count as f64 * 60.0 / elapsed_seconds as f64).round();
    if wpm.is_finite() && wpm > 0.0 {
        Some(wpm.min(f64::from(u32::MAX)) as u32)
    } else {
        None
    }
}

/// Formats compact live speech stats (`00:12 · 142 wpm`, or `00:12` before the first word).
#[must_use]
pub fn format_speech_stats(elapsed_seconds: u64, word_count: usize) -> String {
    let (hours, minutes, seconds) = (
        elapsed_seconds / 3600,
        elapsed_seconds / 60 % 60,
        elapsed_seconds % 60,
    );
    let clock = if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes:02}:{seconds:02}")
    };
    match compute_wpm(elapsed_seconds, word_count) {
        Some(wpm) => format!("{clock} · {wpm} wpm"),
        None => clock,
    }
}

#[cfg(test)]
mod tests {
    use fs_audio::{ScopeFrame, TripleBuffer};

    use super::*;
    use crate::overlay_scope::share_scope_reader;

    fn view() -> RecordingOverlayView {
        let (_, reader) = TripleBuffer::<ScopeFrame>::with_default();
        RecordingOverlayView::new(
            share_scope_reader(reader),
            OverlayOptions::default(),
            OverlayActions::default(),
        )
    }

    #[test]
    fn the_clock_reads_like_a_clock() {
        assert_eq!(format_elapsed(7), "0:07");
        assert_eq!(format_elapsed(754), "12:34");
        assert_eq!(format_elapsed(3723), "1:02:03");
    }

    #[test]
    fn a_window_without_alpha_gets_an_opaque_square_card() {
        let tokens = ThemeTokens::default();
        let (ground, radius) = card_surface(false, &tokens);
        assert_eq!((ground.a, radius), (1.0, 0.0));
        let (ground, radius) = card_surface(true, &tokens);
        assert!(ground.a < 1.0);
        assert_eq!(radius, tokens.radius);
    }

    #[test]
    fn the_reveal_ticks_at_its_own_speed() {
        let mut view = view();
        view.card = OverlayCard::Live;
        view.target = "hello world".to_owned();
        let start = Instant::now();
        assert!(!view.tick_reveal(start), "the first tick is due later");
        assert!(!view.tick_reveal(start + Duration::from_millis(20)));
        assert!(view.tick_reveal(start + Duration::from_millis(40)));
        assert_eq!(view.shown_text(), "h");
        // The seven milliseconds left over count towards the next one.
        assert!(view.tick_reveal(start + Duration::from_millis(67)));
        assert_eq!(view.shown_text(), "he");
    }

    #[test]
    fn a_stall_is_made_up_for_a_few_ticks_at_a_time() {
        let mut view = view();
        view.target = "x".repeat(500);
        let start = Instant::now();
        view.tick_reveal(start);
        view.tick_reveal(start + Duration::from_secs(60));
        assert!(view.shown_text().len() <= 3 * MAX_TICKS_PER_FRAME);
    }

    #[test]
    fn the_clock_asks_for_one_repaint_a_second() {
        let mut view = view();
        let start = Instant::now();
        assert!(!view.tick_clock(start));
        view.started_at = Some(start);
        assert!(!view.tick_clock(start + Duration::from_millis(900)));
        assert!(view.tick_clock(start + Duration::from_millis(1100)));
        assert!(!view.tick_clock(start + Duration::from_millis(1900)));
    }

    #[test]
    fn the_live_card_grows_with_its_grid() {
        let mut view = view();
        view.card = OverlayCard::Live;
        let [_, alone] = view.preferred_size();
        view.slots = vec![SttSlot::default(); MAX_SLOTS];
        let [_, full] = view.preferred_size();
        assert_eq!(full - alone, 3.0 * (SLOT_HEIGHT + space::S));
    }

    #[test]
    fn the_live_card_grows_with_a_tall_scope() {
        let mut view = view();
        view.card = OverlayCard::Live;
        assert_eq!(view.preferred_size(), [CARD_WIDTH, LIVE_HEIGHT]);
        view.options.scope.show_circular = true;
        view.options.scope.circular_size = 400.0;
        let grown = LIVE_HEIGHT + 400.0 - LIVE_SCOPE_HEIGHT;
        assert_eq!(view.preferred_size(), [CARD_WIDTH, grown]);
        // Behind the card the ring takes no room in it.
        view.options.scope.circular_background = true;
        assert_eq!(view.preferred_size(), [CARD_WIDTH, LIVE_HEIGHT]);
    }

    #[test]
    fn the_background_ring_leaves_the_block() {
        let mut view = view();
        assert!(view.background().is_none());
        view.options.scope.show_circular = true;
        assert!(view.background().is_none());
        assert!(view.scope_config().show_circular);
        view.options.scope.circular_background = true;
        assert!(view.background().is_some());
        assert!(!view.scope_config().show_circular);
    }
}
