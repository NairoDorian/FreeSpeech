//! The `F12` drawer over the flight recorder's text.
//!
//! The level chips and the search box only hide lines from this view. Capture is never changed.

use gpui_kit::component::IconName;
use gpui_kit::component::input::Input;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    ClipboardItem, Context, Div, InteractiveElement as _, ParentElement as _, Rgba, ScrollHandle,
    StatefulInteractiveElement as _, Styled as _, div, px,
};
use log::Level;

use super::UltimateShellView;
use super::parts;
use crate::theme::ThemeTokens;

const DRAWER_HEIGHT: f32 = 230.0;
/// Most lines the drawer lays out; the newest win.
const MOST_LINES: usize = 500;
/// How far into a line its level word is looked for, in words.
const LEVEL_WORDS: usize = 8;

const LEVELS: [(Level, &str, &str); 5] = [
    (Level::Trace, "TRACE", "log-trace"),
    (Level::Debug, "DEBUG", "log-debug"),
    (Level::Info, "INFO", "log-info"),
    (Level::Warn, "WARN", "log-warn"),
    (Level::Error, "ERROR", "log-error"),
];

/// One line of the recorder, with its level when the line names one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogLine {
    pub level: Option<Level>,
    pub text: String,
}

fn level_of(line: &str) -> Option<Level> {
    line.split(|c: char| !c.is_ascii_alphabetic())
        .filter(|word| !word.is_empty())
        .take(LEVEL_WORDS)
        .find_map(|word| match word {
            "TRACE" => Some(Level::Trace),
            "DEBUG" => Some(Level::Debug),
            "INFO" => Some(Level::Info),
            "WARN" | "WARNING" => Some(Level::Warn),
            "ERROR" => Some(Level::Error),
            _ => None,
        })
}

/// The recorder's snapshot, line by line.
#[must_use]
pub fn parse_flight_log(text: &str) -> Vec<LogLine> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| LogLine {
            level: level_of(line),
            text: line.to_owned(),
        })
        .collect()
}

/// What the drawer remembers.
#[derive(Default)]
pub(super) struct ConsoleState {
    pub is_open: bool,
    pub is_paused: bool,
    hidden: Vec<Level>,
    pub scroll: ScrollHandle,
}

impl ConsoleState {
    pub(super) fn shows(&self, level: Level) -> bool {
        !self.hidden.contains(&level)
    }

    pub(super) fn toggle(&mut self, level: Level) {
        match self.hidden.iter().position(|hidden| *hidden == level) {
            Some(at) => {
                self.hidden.remove(at);
            }
            None => self.hidden.push(level),
        }
    }

    /// The lines the chips and the search leave visible. A line without a level always passes
    /// the chips. Secrets are redacted before display or clipboard copy.
    pub(super) fn visible(&self, log: &str, query: &str) -> Vec<LogLine> {
        let needle = query.trim().to_lowercase();
        parse_flight_log(log)
            .into_iter()
            .map(|mut line| {
                line.text = fs_core::redact_secrets(&line.text).into_owned();
                line
            })
            .filter(|line| line.level.is_none_or(|level| self.shows(level)))
            .filter(|line| needle.is_empty() || line.text.to_lowercase().contains(&needle))
            .collect()
    }
}

fn tone(level: Option<Level>, tokens: &ThemeTokens) -> Rgba {
    match level {
        Some(Level::Error) => tokens.danger,
        Some(Level::Warn) => tokens.warning,
        Some(Level::Info) => tokens.text,
        _ => tokens.dim,
    }
}

impl UltimateShellView {
    /// The lines on screen in the drawer.
    pub(super) fn console_lines(&self, cx: &gpui_kit::App) -> Vec<LogLine> {
        let query = self.fields.log_search.read(cx).value();
        self.console.visible(&self.snapshot.flight_log, &query)
    }

    /// Puts the visible lines on the clipboard.
    pub(super) fn copy_console(&mut self, cx: &mut Context<Self>) {
        let text = self
            .console_lines(cx)
            .into_iter()
            .map(|line| line.text)
            .collect::<Vec<_>>()
            .join("\n");
        cx.write_to_clipboard(ClipboardItem::new_string(text));
    }

    pub(super) fn render_console(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let lines = self.console_lines(cx);
        let total = lines.len();
        let skipped = total.saturating_sub(MOST_LINES);
        if !self.console.is_paused {
            self.console.scroll.scroll_to_bottom();
        }
        let chips = LEVELS.into_iter().map(|(level, label, selector)| {
            parts::chip(selector, label, self.console.shows(level), &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.console.toggle(level);
                    cx.notify();
                },
            ))
        });
        let rows = lines.into_iter().skip(skipped).map(|line| {
            div()
                .flex_none()
                .whitespace_nowrap()
                .text_color(tone(line.level, &tokens))
                .child(line.text)
        });
        let is_paused = self.console.is_paused;
        div()
            .debug_selector(|| "console".to_owned())
            .flex_none()
            .h(parts::sz(DRAWER_HEIGHT))
            .flex()
            .flex_col()
            .border_t_1()
            .border_color(tokens.accent)
            .bg(tokens.panel)
            .child(
                parts::row()
                    .p(parts::sz(6.0))
                    .children(chips)
                    .child(
                        div()
                            .w(parts::sz(200.0))
                            .child(Input::new(&self.fields.log_search)),
                    )
                    .child(
                        parts::toggle("log-pause", "Pause scroll", is_paused, &tokens).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.console.is_paused = !this.console.is_paused;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(
                        parts::button_with(
                            "log-copy",
                            "Copy lines",
                            Some(IconName::Copy),
                            parts::ButtonVariant::Default,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.copy_console(cx))),
                    )
                    .child(
                        parts::button(
                            "log-diagnostics",
                            "Copy diagnostics",
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.copy_diagnostics(cx))),
                    )
                    .child(parts::mono_text(
                        format!("{total} lines"),
                        &self.faces.mono,
                        parts::type_px::MICRO,
                        tokens.dim,
                    ))
                    .child(
                        parts::icon_button(
                            "log-close",
                            IconName::Close,
                            tokens.accent,
                            "Close console (F12)",
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.toggle_console(window, cx);
                        })),
                    ),
            )
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h(px(0.0))
                    .child(
                        div()
                            .id("console-lines")
                            .size_full()
                            .overflow_y_scroll()
                            .track_scroll(&self.console.scroll)
                            .px(parts::sz(8.0))
                            .py(parts::sz(4.0))
                            .flex()
                            .flex_col()
                            .font_family(self.faces.mono.clone())
                            .text_size(parts::sz(parts::type_px::MICRO))
                            .when(total == 0, |list| {
                                list.child(parts::note("Nothing to show", &tokens))
                            })
                            .children(rows),
                    )
                    .vertical_scrollbar(&self.console.scroll),
            )
    }
}
