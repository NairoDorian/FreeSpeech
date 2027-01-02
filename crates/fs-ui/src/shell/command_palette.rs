//! The `Ctrl+K` command palette: every page, tab and frequent action, narrowed by typing,
//! with match highlighting, shortcut hints, scrollbar and outside-click dismissal.

use std::ops::Range;

use fs_settings::{DenoiseMode, Theme};
use gpui_kit::component::input::{Enter, Input, MoveDown, MoveUp};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, FontWeight, HighlightStyle, InteractiveElement as _, ParentElement as _, Rgba,
    StatefulInteractiveElement as _, Styled as _, StyledText, Window, div, px,
};

use super::UltimateShellView;
use super::parts;
use super::state::{
    ModelsTab, SettingChange, ShellCommand, ShellSnapshot, StatusPopover, TranscribeTab,
    VisualsTab, WorkspaceId,
};

const PALETTE_WIDTH: f32 = 540.0;
const LIST_MAX_HEIGHT: f32 = 380.0;

/// What choosing a palette row does.
#[derive(Clone, Debug, PartialEq)]
pub enum PaletteAction {
    Workspace(WorkspaceId),
    Transcribe(TranscribeTab),
    Models(ModelsTab),
    Visuals(VisualsTab),
    Popover(StatusPopover),
    ToggleDictation,
    FixLastTake,
    CopyDiagnostics,
    ToggleConsole,
    ToggleMicTest,
    SelectModel(String),
    UnloadModel,
    ToggleMultiStt,
    ToggleVad,
    ToggleDenoise,
    TogglePreRoll,
    ToggleClickThrough,
    SetTheme(Theme),
    NewNote,
    LockRecall,
    ExportRecall,
    StartLiveMode,
    PickFiles,
    RefreshCliModels,
    TestVoice,
    CheckForUpdates,
}

/// One row of the palette.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteEntry {
    pub title: String,
    pub group: &'static str,
    pub shortcut: Option<&'static str>,
    pub action: PaletteAction,
}

fn entry(group: &'static str, title: impl Into<String>, action: PaletteAction) -> PaletteEntry {
    PaletteEntry {
        title: title.into(),
        group,
        shortcut: None,
        action,
    }
}

fn entry_key(
    group: &'static str,
    title: impl Into<String>,
    shortcut: &'static str,
    action: PaletteAction,
) -> PaletteEntry {
    PaletteEntry {
        title: title.into(),
        group,
        shortcut: Some(shortcut),
        action,
    }
}

/// Every row the palette offers for `snapshot`, in the order it shows them unfiltered.
pub(super) fn palette_entries(snapshot: &ShellSnapshot) -> Vec<PaletteEntry> {
    use PaletteAction as A;
    let mut entries: Vec<PaletteEntry> = WorkspaceId::ALL
        .into_iter()
        .map(|workspace| {
            entry_key(
                "Go to",
                workspace.title(),
                workspace.shortcut_hint(),
                A::Workspace(workspace),
            )
        })
        .collect();
    entries.extend(
        TranscribeTab::ALL
            .iter()
            .map(|tab| entry("Transcribe", tab.label(), A::Transcribe(*tab))),
    );
    entries.extend(
        ModelsTab::ALL
            .iter()
            .map(|tab| entry("Models & AI", tab.label(), A::Models(*tab))),
    );
    entries.extend(
        VisualsTab::ALL
            .iter()
            .map(|tab| entry("Visuals", tab.label(), A::Visuals(*tab))),
    );
    entries.extend([
        entry("Action", "Start or stop dictation", A::ToggleDictation),
        entry("Action", "Fix last take", A::FixLastTake),
        entry("Action", "Toggle microphone level test", A::ToggleMicTest),
        entry("Action", "Copy diagnostics", A::CopyDiagnostics),
        entry_key("Action", "Toggle log console", "F12", A::ToggleConsole),
        entry("Action", "Unload the model", A::UnloadModel),
        entry("Action", "Refresh CLI agent models", A::RefreshCliModels),
        entry("Action", "Test TTS voice", A::TestVoice),
        entry("Action", "Check for updates", A::CheckForUpdates),
        entry(
            "Status",
            "Engine and VRAM",
            A::Popover(StatusPopover::Engine),
        ),
        entry(
            "Status",
            "Microphone and VAD",
            A::Popover(StatusPopover::Audio),
        ),
        entry(
            "Status",
            "Latency receipt",
            A::Popover(StatusPopover::Latency),
        ),
        entry(
            "Status",
            "Notices and MCP",
            A::Popover(StatusPopover::Notices),
        ),
        entry("Setting", "Toggle Multi-STT", A::ToggleMultiStt),
        entry("Setting", "Toggle voice activity detection", A::ToggleVad),
        entry("Setting", "Toggle noise suppression", A::ToggleDenoise),
        entry("Setting", "Toggle 2 s pre-roll", A::TogglePreRoll),
        entry(
            "Setting",
            "Toggle overlay click-through",
            A::ToggleClickThrough,
        ),
        entry("Theme", "AMOLED dark theme", A::SetTheme(Theme::Dark)),
        entry("Theme", "Light theme", A::SetTheme(Theme::Light)),
        entry("Theme", "System theme", A::SetTheme(Theme::System)),
        entry("Recall", "New note", A::NewNote),
        entry("Recall", "Lock the vault", A::LockRecall),
        entry("Recall", "Export the vault", A::ExportRecall),
        entry("Live Mode", "Start a live session", A::StartLiveMode),
        entry("Files", "Pick audio files to transcribe", A::PickFiles),
    ]);
    entries.extend(
        snapshot
            .models
            .iter()
            .filter(|model| model.is_downloaded)
            .map(|model| {
                entry(
                    "Model",
                    format!("Use {}", model.name),
                    A::SelectModel(model.id.clone()),
                )
            }),
    );
    entries
}

fn word_score(word: &str, text: &[char]) -> Option<u32> {
    let wanted: Vec<char> = word.chars().collect();
    if let Some(start) = text
        .windows(wanted.len())
        .position(|window| window == wanted.as_slice())
    {
        let is_word_start = start == 0 || !text[start - 1].is_alphanumeric();
        return Some(if is_word_start { 150 } else { 100 });
    }
    let mut score = 0;
    let mut next = 0;
    let mut previous: Option<usize> = None;
    for letter in wanted {
        let found = next + text[next..].iter().position(|have| *have == letter)?;
        score += if previous.is_some_and(|previous| previous + 1 == found) {
            3
        } else if found == 0 || !text[found - 1].is_alphanumeric() {
            2
        } else {
            1
        };
        previous = Some(found);
        next = found + 1;
    }
    Some(score)
}

/// Byte ranges inside `title` where `query` words match, for accent highlighting.
fn match_ranges(query: &str, title: &str) -> Vec<Range<usize>> {
    let lower = title.to_lowercase();
    let mut ranges = Vec::new();
    for word in query.to_lowercase().split_whitespace() {
        if word.is_empty() {
            continue;
        }
        if let Some(byte_start) = lower.find(word) {
            let end = byte_start + word.len();
            if end <= title.len()
                && title.is_char_boundary(byte_start)
                && title.is_char_boundary(end)
            {
                ranges.push(byte_start..end);
            }
        }
    }
    ranges.sort_by_key(|r| r.start);
    ranges.dedup();
    // Merge overlapping ranges so StyledText never panics on overlaps.
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
            continue;
        }
        merged.push(range);
    }
    merged
}

/// How well `text` answers `query`: every word of the query must appear in order, as a run or
/// scattered. Higher is better; `None` is no match.
#[must_use]
pub fn fuzzy_score(query: &str, text: &str) -> Option<u32> {
    let text: Vec<char> = text.to_lowercase().chars().collect();
    query
        .to_lowercase()
        .split_whitespace()
        .try_fold(0, |total, word| Some(total + word_score(word, &text)?))
}

/// The entries that answer `query`, best first; ties keep their order.
#[must_use]
pub fn filter_entries(entries: Vec<PaletteEntry>, query: &str) -> Vec<PaletteEntry> {
    let mut scored: Vec<(u32, PaletteEntry)> = entries
        .into_iter()
        .filter_map(|entry| {
            let text = format!("{} {}", entry.title, entry.group);
            fuzzy_score(query, &text).map(|score| (score, entry))
        })
        .collect();
    scored.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    scored.into_iter().map(|(_, entry)| entry).collect()
}

impl UltimateShellView {
    /// The rows that answer what is typed now.
    pub(super) fn palette_matches(&self, cx: &gpui_kit::App) -> Vec<PaletteEntry> {
        let query = self.fields.palette.read(cx).value();
        filter_entries(palette_entries(&self.snapshot), &query)
    }

    pub fn open_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.is_palette_open = true;
        self.popover = None;
        self.palette_selected = 0;
        self.palette_scroll.scroll_to_item(0);
        self.fields.palette.update(cx, |state, cx| {
            state.set_value("", window, cx);
            state.focus(window, cx);
        });
        cx.notify();
    }

    pub fn close_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.is_palette_open = false;
        window.focus(&self.focus, cx);
        cx.notify();
    }

    pub(super) fn palette_typed(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        self.palette_selected = 0;
        self.palette_scroll.scroll_to_item(0);
        cx.notify();
    }

    /// Moves the selection, wrapping at both ends.
    fn palette_step(&mut self, step: isize, cx: &mut Context<Self>) {
        let count = self.palette_matches(cx).len();
        if count > 0 {
            let count = count as isize;
            let at = self.palette_selected as isize;
            self.palette_selected = (at + step).rem_euclid(count) as usize;
            self.palette_scroll.scroll_to_item(self.palette_selected);
            cx.notify();
        }
    }

    fn palette_confirm(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let matches = self.palette_matches(cx);
        if matches.is_empty() {
            return;
        }
        let idx = self.palette_selected.min(matches.len() - 1);
        if let Some(chosen) = matches.into_iter().nth(idx) {
            self.run_palette_action(chosen.action, window, cx);
        }
    }

    pub fn run_palette_action(
        &mut self,
        action: PaletteAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use PaletteAction as A;
        self.close_palette(window, cx);
        match action {
            A::Workspace(workspace) => self.show_workspace(workspace, window, cx),
            A::Transcribe(tab) => self.show_transcribe(tab, window, cx),
            A::Models(tab) => self.show_models(tab, window, cx),
            A::Visuals(tab) => self.show_visuals(tab, window, cx),
            A::Popover(popover) => {
                self.popover = Some(popover);
                cx.notify();
            }
            A::ToggleDictation => self.emit(ShellCommand::ToggleDictation),
            A::FixLastTake => self.request_fix_last_take(window, cx),
            A::CopyDiagnostics => self.copy_diagnostics(cx),
            A::ToggleConsole => self.toggle_console(window, cx),
            A::ToggleMicTest => {
                self.snapshot.mic_test_active = !self.snapshot.mic_test_active;
                self.emit(ShellCommand::ToggleMicTest);
                cx.notify();
            }
            A::SelectModel(id) => self.commit(SettingChange::Model(id), cx),
            A::UnloadModel => self.emit(ShellCommand::UnloadModel),
            A::ToggleMultiStt => {
                let mut multi = self.snapshot.settings.multi_stt.clone();
                multi.enabled = !multi.enabled;
                self.commit(SettingChange::MultiStt(multi), cx);
            }
            A::ToggleVad => {
                let on = !self.snapshot.settings.input.vad_enabled;
                self.commit(SettingChange::VadEnabled(on), cx);
            }
            A::ToggleDenoise => {
                let mode = match self.snapshot.settings.input.denoise {
                    DenoiseMode::Off => DenoiseMode::Standard,
                    _ => DenoiseMode::Off,
                };
                self.commit(SettingChange::Denoise(mode), cx);
            }
            A::TogglePreRoll => {
                let on = !self.snapshot.settings.input.pre_roll_enabled;
                self.commit(SettingChange::PreRoll(on), cx);
            }
            A::ToggleClickThrough => {
                let on = !self.snapshot.settings.app.overlay_click_through;
                self.commit(SettingChange::ClickThrough(on), cx);
            }
            A::SetTheme(theme) => self.commit_style(SettingChange::Theme(theme), window, cx),
            A::NewNote => {
                self.show_transcribe(TranscribeTab::Recall, window, cx);
                self.emit(ShellCommand::NewNote);
            }
            A::LockRecall => self.emit(ShellCommand::LockRecall),
            A::ExportRecall => self.emit(ShellCommand::ExportRecall),
            A::StartLiveMode => {
                self.show_transcribe(TranscribeTab::Live, window, cx);
                self.emit(ShellCommand::StartLiveMode);
            }
            A::PickFiles => {
                self.show_transcribe(TranscribeTab::Files, window, cx);
                self.emit(ShellCommand::PickFiles);
            }
            A::RefreshCliModels => {
                self.show_models(ModelsTab::PostProcess, window, cx);
                self.emit(ShellCommand::RefreshCliModels);
            }
            A::TestVoice => {
                self.show_models(ModelsTab::Voice, window, cx);
                self.emit(ShellCommand::TestVoice);
            }
            A::CheckForUpdates => {
                self.show_workspace(WorkspaceId::System, window, cx);
                self.emit(ShellCommand::CheckForUpdates);
            }
        }
    }

    pub(super) fn render_palette(&self, cx: &Context<Self>) -> gpui_kit::Stateful<Div> {
        let tokens = self.tokens;
        let query = self.fields.palette.read(cx).value().to_string();
        let matches = self.palette_matches(cx);
        let selected = self.palette_selected.min(matches.len().saturating_sub(1));
        let hover = parts::hover_bg(&tokens);
        let sel_bg = parts::selection_bg(&tokens);
        let accent_style = HighlightStyle {
            color: Some(tokens.accent.into()),
            font_weight: Some(FontWeight::BOLD),
            ..HighlightStyle::default()
        };
        let total = matches.len();
        let rows = matches.into_iter().enumerate().map(|(index, entry)| {
            let is_on = index == selected;
            let action = entry.action.clone();
            let ranges = match_ranges(&query, &entry.title);
            let title_el = StyledText::new(entry.title)
                .with_highlights(ranges.into_iter().map(move |range| (range, accent_style)));
            div()
                .id(("palette-row", index))
                .debug_selector(move || format!("palette-row-{index}"))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .flex_none()
                .gap(parts::sz(8.0))
                .px(parts::sz(12.0))
                .py(parts::sz(7.0))
                .border_l_2()
                .border_color(if is_on { tokens.accent } else { tokens.panel })
                .when(is_on, |row| row.bg(sel_bg))
                .cursor_pointer()
                .hover(move |style| style.bg(hover))
                .child(
                    div()
                        .text_size(parts::sz(parts::type_px::BODY))
                        .text_color(tokens.text)
                        .child(title_el),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(parts::sz(6.0))
                        .when_some(entry.shortcut, |right, key| right.child(parts::keycap(key)))
                        .child(parts::note(entry.group, &tokens)),
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.run_palette_action(action.clone(), window, cx);
                }))
        });
        let scrim = Rgba {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.62,
        };
        div()
            .id("palette-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .pt(parts::sz(64.0))
            .bg(scrim)
            .occlude()
            // Clicking outside the palette card dismisses it.
            .on_click(cx.listener(|this, _, window, cx| this.close_palette(window, cx)))
            .child(
                div()
                    .id("palette-card")
                    .debug_selector(|| "palette".to_owned())
                    .w(parts::sz(PALETTE_WIDTH))
                    .flex()
                    .flex_col()
                    .bg(tokens.panel)
                    .border_1()
                    .border_color(tokens.accent)
                    .rounded(px(tokens.radius))
                    .text_size(parts::sz(parts::type_px::BODY))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .capture_action(cx.listener(|this, _: &MoveUp, _, cx| {
                        this.palette_step(-1, cx);
                        cx.stop_propagation();
                    }))
                    .capture_action(cx.listener(|this, _: &MoveDown, _, cx| {
                        this.palette_step(1, cx);
                        cx.stop_propagation();
                    }))
                    .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                        this.palette_confirm(window, cx);
                        cx.stop_propagation();
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(parts::sz(8.0))
                            .p(parts::sz(8.0))
                            .child(Icon::new(IconName::Search).small().text_color(tokens.dim))
                            .child(div().flex_1().child(Input::new(&self.fields.palette))),
                    )
                    .child(parts::hairline(&tokens))
                    .child(
                        div()
                            .relative()
                            .max_h(parts::sz(LIST_MAX_HEIGHT))
                            .child(
                                div()
                                    .id("palette-list")
                                    .max_h(parts::sz(LIST_MAX_HEIGHT))
                                    .overflow_y_scroll()
                                    .track_scroll(&self.palette_scroll)
                                    .flex()
                                    .flex_col()
                                    .when(total == 0, |list| {
                                        list.child(parts::empty_state(
                                            IconName::Search,
                                            "No matching commands or pages",
                                            None,
                                            &tokens,
                                        ))
                                    })
                                    .children(rows),
                            )
                            .vertical_scrollbar(&self.palette_scroll),
                    )
                    .child(parts::hairline(&tokens))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .px(parts::sz(10.0))
                            .py(parts::sz(5.0))
                            .bg(tokens.raised)
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(parts::sz(6.0))
                                    .child(parts::keycap("↑↓"))
                                    .child(parts::note("move", &tokens))
                                    .child(parts::keycap("Enter"))
                                    .child(parts::note("run", &tokens))
                                    .child(parts::keycap("Esc"))
                                    .child(parts::note("close", &tokens)),
                            )
                            .child(parts::mono_text(
                                format!("{total} items"),
                                &self.faces.mono,
                                parts::type_px::MICRO,
                                tokens.dim,
                            )),
                    ),
            )
    }
}
