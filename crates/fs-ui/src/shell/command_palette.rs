//! The `Ctrl+K` command palette: every page, tab and frequent action, narrowed by typing.

use fs_settings::{DenoiseMode, Theme};
use gpui_kit::component::input::{Enter, Input, MoveDown, MoveUp};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, FontWeight, InteractiveElement as _, ParentElement as _, Rgba,
    StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::parts;
use super::state::{
    ModelsTab, SettingChange, ShellCommand, ShellSnapshot, StatusPopover, TranscribeTab,
    VisualsTab, WorkspaceId,
};
use crate::theme::{space, text_size};

const PALETTE_WIDTH: f32 = 520.0;
const VISIBLE_ROWS: usize = 12;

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
    CheckForUpdates,
}

/// One row of the palette.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteEntry {
    pub title: String,
    pub group: &'static str,
    pub action: PaletteAction,
}

fn entry(group: &'static str, title: impl Into<String>, action: PaletteAction) -> PaletteEntry {
    PaletteEntry {
        title: title.into(),
        group,
        action,
    }
}

/// Every row the palette offers for `snapshot`, in the order it shows them unfiltered.
pub(super) fn palette_entries(snapshot: &ShellSnapshot) -> Vec<PaletteEntry> {
    use PaletteAction as A;
    let mut entries: Vec<PaletteEntry> = WorkspaceId::ALL
        .into_iter()
        .map(|workspace| entry("Go to", workspace.title(), A::Workspace(workspace)))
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
        entry("Action", "Copy diagnostics", A::CopyDiagnostics),
        entry("Action", "Toggle log console", A::ToggleConsole),
        entry("Action", "Unload the model", A::UnloadModel),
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
    // A whole substring beats any scattered match.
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
        cx.notify();
    }

    /// Moves the selection, wrapping at both ends.
    fn palette_step(&mut self, step: isize, cx: &mut Context<Self>) {
        let count = self.palette_matches(cx).len();
        if count > 0 {
            let count = count as isize;
            let at = self.palette_selected as isize;
            self.palette_selected = (at + step).rem_euclid(count) as usize;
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
            A::CheckForUpdates => {
                self.show_workspace(WorkspaceId::System, window, cx);
                self.emit(ShellCommand::CheckForUpdates);
            }
        }
    }

    pub(super) fn render_palette(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let matches = self.palette_matches(cx);
        let selected = self.palette_selected.min(matches.len().saturating_sub(1));
        let first = selected.saturating_sub(VISIBLE_ROWS - 1);
        let rows = matches
            .into_iter()
            .enumerate()
            .skip(first)
            .take(VISIBLE_ROWS)
            .map(|(index, entry)| {
                let is_on = index == selected;
                let action = entry.action.clone();
                div()
                    .id(("palette-row", index))
                    .debug_selector(move || format!("palette-row-{index}"))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .px(px(space::L))
                    .py(px(space::S))
                    .border_l_2()
                    .border_color(if is_on { tokens.accent } else { tokens.panel })
                    .when(is_on, |row| row.bg(tokens.raised))
                    .cursor_pointer()
                    .hover(move |style| style.bg(tokens.raised))
                    .child(parts::text(entry.title, &tokens))
                    .child(parts::note(entry.group, &tokens))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.run_palette_action(action.clone(), window, cx);
                    }))
            });
        let scrim = Rgba {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.6,
        };
        div()
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .pt(px(64.0))
            .bg(scrim)
            .occlude()
            .child(
                div()
                    .debug_selector(|| "palette".to_owned())
                    .w(px(PALETTE_WIDTH))
                    .flex()
                    .flex_col()
                    .bg(tokens.panel)
                    .border_1()
                    .border_color(tokens.accent)
                    .rounded(px(tokens.radius))
                    .text_size(px(text_size::BODY))
                    // The query field binds these itself, so the list takes them first.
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
                            .p(px(space::M))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(Input::new(&self.fields.palette)),
                    )
                    .child(parts::hairline(&tokens))
                    .child(div().flex().flex_col().children(rows)),
            )
    }
}
