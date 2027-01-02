//! The main studio/settings window hosting Phase 4's 8-workspace [`UltimateShellView`].
//!
//! Opened with `gpui_kit::open_window` so `gpui-component`'s `Root` wrapper is present for all
//! text inputs and popovers inside [`UltimateShellView`]. Every user interaction leaves through
//! [`CommandSink`] into the app's async event queue (never updating the shell synchronously inside
//! its own update closure).

use std::rc::Rc;

use fs_ui::shell::{
    CommandSink, ShellReaders, ShellSnapshot, UltimateShellView, VisualsTab, WorkspaceId,
};
use fs_ui::{FftReader, ScopeReader};
use gpui_kit::{
    AnyWindowHandle, App, AppContext as _, AsyncApp, Context, Entity, InteractiveElement as _,
    IntoElement, ParentElement as _, Render, Styled as _, TitlebarOptions, Window, WindowBounds,
    WindowOptions, div, px, size,
};

const DEFAULT_SIZE: (f32, f32) = (1280.0, 800.0);
const MIN_SIZE: (f32, f32) = (900.0, 600.0);

/// Stable workspace identifier string for the `FREESPEECH_GUI_LAYOUT` probe.
#[must_use]
pub fn workspace_probe_id(workspace: WorkspaceId) -> &'static str {
    match workspace {
        WorkspaceId::Dictate => "dictate",
        WorkspaceId::Transcribe => "transcribe",
        WorkspaceId::ModelsAi => "models_ai",
        WorkspaceId::AudioPipeline => "audio_pipeline",
        WorkspaceId::VisualsOverlay => "visuals_overlay",
        WorkspaceId::Appearance => "appearance",
        WorkspaceId::Statistics => "statistics",
        WorkspaceId::System => "system",
    }
}

/// Everything needed to open the main window.
#[derive(Clone)]
pub struct MainParts {
    pub snapshot: ShellSnapshot,
    pub scope: ScopeReader,
    pub fft: FftReader,
    pub commands: CommandSink,
    pub on_closed: Rc<dyn Fn()>,
}

/// Root view of the main window wrapping [`UltimateShellView`].
pub struct MainWindowRoot {
    shell: Entity<UltimateShellView>,
}

impl MainWindowRoot {
    pub fn new(parts: MainParts, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let readers = ShellReaders {
            scope: parts.scope,
            fft: parts.fft,
        };
        let snapshot = parts.snapshot;
        let commands = parts.commands;
        let shell = cx.new(|cx| UltimateShellView::new(snapshot, readers, commands, window, cx));
        Self { shell }
    }

    #[cfg(test)]
    #[must_use]
    pub fn shell(&self) -> &Entity<UltimateShellView> {
        &self.shell
    }

    /// Replaces the shell's view model without disturbing a focused text field.
    pub fn set_snapshot(
        &mut self,
        snapshot: ShellSnapshot,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.shell
            .update(cx, |shell, cx| shell.set_snapshot(snapshot, window, cx));
    }

    /// Returns the currently selected workspace id for `FREESPEECH_GUI_LAYOUT`.
    #[must_use]
    pub fn active_workspace_id(&self, cx: &App) -> &'static str {
        workspace_probe_id(self.shell.read(cx).workspace())
    }

    /// Returns whether the embedded Visuals workspace currently needs scope or FFT frames.
    #[must_use]
    pub fn visuals_demand(&self, cx: &App) -> (bool, bool) {
        let shell = self.shell.read(cx);
        if shell.workspace() != WorkspaceId::VisualsOverlay {
            return (false, false);
        }
        match shell.visuals_tab() {
            VisualsTab::Overlay | VisualsTab::Canvas => (true, false),
            VisualsTab::LiveFft => (false, true),
        }
    }
}

impl Render for MainWindowRoot {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .debug_selector(|| "main-window".to_owned())
            .size_full()
            .child(self.shell.clone())
    }
}

/// An open main window.
pub struct MainWindow {
    pub window: AnyWindowHandle,
    pub view: Entity<MainWindowRoot>,
}

impl MainWindow {
    /// Opens the window and gives it focus. Hold a hotkey suspension around
    /// this: taking focus on Windows can inject a synthetic Alt press.
    pub async fn open(cx: &mut AsyncApp, parts: MainParts) -> anyhow::Result<Self> {
        let opening = cx.update(|cx| {
            let (width, height) = DEFAULT_SIZE;
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::centered(
                    None,
                    size(px(width), px(height)),
                    cx,
                )),
                window_min_size: Some(size(px(MIN_SIZE.0), px(MIN_SIZE.1))),
                titlebar: Some(TitlebarOptions {
                    title: Some(fs_core::identity::NAME.into()),
                    ..TitlebarOptions::default()
                }),
                app_id: Some(fs_core::identity::IDENTIFIER.to_owned()),
                ..WindowOptions::default()
            };
            gpui_kit::open_window(options, cx, move |window, cx| {
                let closed = Rc::clone(&parts.on_closed);
                window.on_window_should_close(cx, move |_, _| {
                    closed();
                    true
                });
                cx.new(|cx| MainWindowRoot::new(parts, window, cx))
            })
        });
        let (window, view) = opening
            .await
            .map_err(|e| anyhow::anyhow!("the main window did not open: {e:#}"))?;
        Ok(Self { window, view })
    }

    /// Updates the root view; no-ops if the window is already closing.
    pub fn update(
        &self,
        cx: &mut AsyncApp,
        change: impl FnOnce(&mut MainWindowRoot, &mut Window, &mut Context<MainWindowRoot>),
    ) {
        let view = self.view.clone();
        let _ = self.window.update(cx, |_, window, cx| {
            view.update(cx, |view, cx| change(view, window, cx));
        });
    }

    /// Reads a value from the root view; returns `None` if the window closed.
    pub fn read<R>(
        &self,
        cx: &mut AsyncApp,
        read: impl FnOnce(&MainWindowRoot, &App) -> R,
    ) -> Option<R> {
        let view = self.view.clone();
        self.window
            .update(cx, |_, _, cx| read(view.read(cx), cx))
            .ok()
    }
}
