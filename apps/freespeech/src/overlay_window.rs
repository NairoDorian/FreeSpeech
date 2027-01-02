//! The recording overlay's native window: a transparent popup that never takes
//! the focus.
//!
//! Every native call that moves, shows or hides it runs between GPUI updates,
//! never inside one: Windows answers them with messages GPUI handles at once,
//! while its state is still borrowed.

use fs_platform::overlay::{
    OverlayAnchor, OverlayHandle, OverlayInputMode, compute_overlay_rect, cursor_monitor,
};
use fs_ui::recording_overlay::{PILL_HEIGHT, PILL_WIDTH};
use fs_ui::{OverlayActions, OverlayCard, OverlayOptions, RecordingOverlayView, ScopeReader};
use gpui_kit::{
    AnyWindowHandle, AppContext as _, AsyncApp, Bounds, Context, Entity, Window,
    WindowBackgroundAppearance, WindowBounds, WindowKind, WindowOptions, point, px, size,
};

/// The anchor of the settings, in the platform's terms.
pub fn anchor(setting: &fs_settings::OverlayAnchor) -> OverlayAnchor {
    match *setting {
        fs_settings::OverlayAnchor::Top => OverlayAnchor::Top,
        fs_settings::OverlayAnchor::Bottom => OverlayAnchor::Bottom,
        fs_settings::OverlayAnchor::Custom { x, y } => OverlayAnchor::Custom { x, y },
    }
}

fn window_options() -> WindowOptions {
    WindowOptions {
        kind: WindowKind::PopUp,
        window_background: WindowBackgroundAppearance::Transparent,
        titlebar: None,
        focus: false,
        show: false,
        is_movable: false,
        is_resizable: false,
        is_minimizable: false,
        inactive_frame_interval: None,
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(0.0), px(0.0)),
            size(px(PILL_WIDTH), px(PILL_HEIGHT)),
        ))),
        ..WindowOptions::default()
    }
}

/// An open overlay window, hidden until [`Self::show`].
pub struct OverlayWindow {
    window: AnyWindowHandle,
    view: Entity<RecordingOverlayView>,
    handle: OverlayHandle,
}

impl OverlayWindow {
    pub async fn open(
        cx: &mut AsyncApp,
        scope: ScopeReader,
        options: OverlayOptions,
        actions: OverlayActions,
        click_through: bool,
    ) -> anyhow::Result<Self> {
        let opening = cx.update(|cx| {
            gpui_kit::open_window(window_options(), cx, move |_, cx| {
                cx.new(|_| RecordingOverlayView::new(scope, options, actions))
            })
        });
        let (window, view) = opening
            .await
            .map_err(|e| anyhow::anyhow!("the overlay window did not open: {e:#}"))?;
        let extracted = window
            .update(cx, |_, window, _| OverlayHandle::extract(window))
            .map_err(|e| anyhow::anyhow!("the overlay window closed at once: {e:#}"));
        let handle = match extracted {
            Ok(Ok(handle)) => handle,
            Ok(Err(e)) => {
                let _ = window.update(cx, |_, window, _| window.remove_window());
                return Err(e);
            }
            Err(e) => {
                let _ = window.update(cx, |_, window, _| window.remove_window());
                return Err(e);
            }
        };
        if let Err(e) = handle.harden(if click_through {
            OverlayInputMode::FullClickThrough
        } else {
            OverlayInputMode::SelectiveControls
        }) {
            handle.cleanup();
            let _ = window.update(cx, |_, window, _| window.remove_window());
            return Err(e);
        }
        let composed = handle.uses_direct_composition();
        view.update(cx, |view, cx| {
            view.set_uses_direct_composition(composed, cx)
        });
        Ok(Self {
            window,
            view,
            handle,
        })
    }

    pub fn uses_direct_composition(&self) -> bool {
        self.handle.uses_direct_composition()
    }

    pub fn window(&self) -> AnyWindowHandle {
        self.window
    }

    /// Moves the overlay with the pointer and returns once the button is
    /// released. Call it between GPUI updates.
    pub fn begin_drag(&self) -> anyhow::Result<()> {
        self.handle.begin_drag()
    }

    /// Where the overlay is, as [`OverlayAnchor::Custom`] expects it.
    pub fn current_origin(&self) -> Option<(i32, i32)> {
        self.handle.current_origin()
    }

    /// The size the view wants for what it shows now.
    pub fn preferred_size(&self, cx: &mut AsyncApp) -> [f32; 2] {
        self.view.update(cx, |view, _| view.preferred_size())
    }

    /// Changes the view; nothing happens when the window is closing.
    pub fn update(
        &self,
        cx: &mut AsyncApp,
        change: impl FnOnce(&mut RecordingOverlayView, &mut Window, &mut Context<RecordingOverlayView>),
    ) {
        let view = self.view.clone();
        let _ = self.window.update(cx, |_, window, cx| {
            view.update(cx, |view, cx| change(view, window, cx));
        });
    }

    /// Reads something from the native window.
    pub fn inspect<R>(&self, cx: &mut AsyncApp, read: impl FnOnce(&Window) -> R) -> Option<R> {
        self.window.update(cx, |_, window, _| read(window)).ok()
    }

    /// Puts `card` on the monitor with the pointer and shows it, or moves it
    /// there when it is already shown.
    pub fn show(
        &self,
        cx: &mut AsyncApp,
        card: OverlayCard,
        anchor: OverlayAnchor,
    ) -> anyhow::Result<()> {
        self.update(cx, |view, window, cx| {
            if *view.card() != card {
                view.set_card(card, window, cx);
            }
        });
        let [width, height] = self.view.update(cx, |view, _| view.preferred_size());
        let monitor = cursor_monitor();
        self.handle
            .place_and_show(compute_overlay_rect(&monitor, width, height, anchor))?;
        self.update(cx, |view, window, cx| {
            view.set_text_scale(monitor.text_scale_factor, cx);
            view.set_active(true, window, cx);
        });
        Ok(())
    }

    /// Hides the window and stops its view from asking for frames.
    pub fn hide(&self, cx: &mut AsyncApp) -> anyhow::Result<()> {
        let hidden = self.handle.hide();
        self.update(cx, |view, window, cx| view.set_active(false, window, cx));
        hidden
    }

    pub fn close(self, cx: &mut AsyncApp) {
        self.handle.cleanup();
        let _ = self
            .window
            .update(cx, |_, window, _| window.remove_window());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_starts_hidden_and_never_takes_the_focus() {
        let options = window_options();
        assert!(!options.show && !options.focus);
        assert!(options.titlebar.is_none());
        assert_eq!(options.kind, WindowKind::PopUp);
    }

    #[test]
    fn every_anchor_keeps_its_meaning() {
        assert_eq!(anchor(&fs_settings::OverlayAnchor::Top), OverlayAnchor::Top);
        assert_eq!(
            anchor(&fs_settings::OverlayAnchor::Custom { x: -5, y: 7 }),
            OverlayAnchor::Custom { x: -5, y: 7 }
        );
    }
}
