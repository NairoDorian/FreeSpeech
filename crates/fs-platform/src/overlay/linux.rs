//! Linux (Wayland layer-shell / X11) overlay stub for Phase 0.
//!
//! On Wayland, GPUI `WindowKind::LayerShell` configures anchor/layer/keyboard-interactivity at
//! window creation time; Phase 2 will add X11 EWMH hints and GNOME Mutter fallback placement.

use raw_window_handle::{HasWindowHandle, RawWindowHandle};

use super::{MonitorInfo, OverlayInputMode, PhysicalRect};

/// Copyable, `Send + Sync` representation of a Linux native window handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlatformHandle {
    Wayland { surface: usize },
    Xlib { window: core::ffi::c_ulong },
    Xcb { window: u32 },
}

impl PlatformHandle {
    pub(super) fn harden(&self, mode: OverlayInputMode) -> anyhow::Result<()> {
        log::debug!("linux overlay harden stub ({self:?}, mode={mode:?})");
        Ok(())
    }

    pub(super) fn place_and_show(&self, rect: PhysicalRect) -> anyhow::Result<()> {
        log::debug!("linux overlay place_and_show stub ({self:?}): {rect:?}");
        Ok(())
    }

    pub(super) fn hide(&self) -> anyhow::Result<()> {
        log::debug!("linux overlay hide stub ({self:?})");
        Ok(())
    }

    pub(super) fn set_click_through(&self, on: bool) -> anyhow::Result<()> {
        log::debug!("linux overlay set_click_through({on}) stub ({self:?})");
        Ok(())
    }

    pub(super) fn uses_direct_composition(&self) -> bool {
        true
    }

    pub(super) fn cleanup(&self) {}

    pub(super) fn begin_drag(&self) -> anyhow::Result<()> {
        Ok(())
    }

    pub(super) fn current_origin(&self) -> Option<(i32, i32)> {
        None
    }
}

pub(super) fn extract(window: &impl HasWindowHandle) -> anyhow::Result<PlatformHandle> {
    let raw = window
        .window_handle()
        .map_err(|err| anyhow::anyhow!("failed to borrow window handle: {err}"))?
        .as_raw();

    let handle = match raw {
        RawWindowHandle::Wayland(h) => PlatformHandle::Wayland {
            surface: h.surface.as_ptr() as usize,
        },
        RawWindowHandle::Xlib(h) => PlatformHandle::Xlib { window: h.window },
        RawWindowHandle::Xcb(h) => PlatformHandle::Xcb {
            window: h.window.get(),
        },
        other => anyhow::bail!("expected Wayland, Xlib, or Xcb window handle, got {other:?}"),
    };

    Ok(handle)
}

pub(super) fn cursor_monitor() -> MonitorInfo {
    MonitorInfo::default()
}
