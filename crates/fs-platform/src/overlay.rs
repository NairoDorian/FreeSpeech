//! Platform overlay window hardening (non-activating, topmost, click-through / selective controls,
//! mixed-DPI placement, and DirectComposition fallback).
//!
//! # Re-entrancy invariant
//!
//! On Windows, `ShowWindow` and `SetWindowPos` dispatch Win32 messages synchronously to the
//! window's WndProc. Calling them from inside a GPUI update closure re-enters GPUI's `RefCell`
//! borrow and panics. [`OverlayHandle`] is therefore a small `Copy + Clone + Send + Sync` token
//! that callers copy out of the window once and pass into `cx.spawn` tasks so every placement,
//! show, and hide runs between awaits when no GPUI borrow is held.

use raw_window_handle::HasWindowHandle;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
use self::linux as imp;
#[cfg(target_os = "macos")]
use self::macos as imp;
#[cfg(windows)]
use self::windows as imp;

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
mod imp {
    use raw_window_handle::HasWindowHandle;

    use super::{MonitorInfo, OverlayInputMode, PhysicalRect};

    #[derive(Clone, Debug)]
    pub(super) struct PlatformHandle;

    pub(super) fn cursor_monitor() -> MonitorInfo {
        MonitorInfo::default()
    }

    pub(super) fn extract(_window: &impl HasWindowHandle) -> anyhow::Result<PlatformHandle> {
        anyhow::bail!(
            "overlay hardening is not implemented on {}",
            std::env::consts::OS
        )
    }

    impl PlatformHandle {
        pub(super) fn harden(&self, _mode: OverlayInputMode) -> anyhow::Result<()> {
            Ok(())
        }

        pub(super) fn place_and_show(&self, _rect: PhysicalRect) -> anyhow::Result<()> {
            Ok(())
        }

        pub(super) fn hide(&self) -> anyhow::Result<()> {
            Ok(())
        }

        pub(super) fn set_click_through(&self, _on: bool) -> anyhow::Result<()> {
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
}

/// Minimum supported accessibility text scale multiplier (100%).
pub const TEXT_SCALE_MIN: f32 = 1.0;

/// Maximum supported accessibility text scale multiplier (225%, Windows maximum).
pub const TEXT_SCALE_MAX: f32 = 2.25;

/// Logical margin (in DIPs, scaled by display DPI only) between the overlay and the top or bottom
/// edge of the monitor's usable work area.
pub const OVERLAY_EDGE_MARGIN_LOGICAL: f32 = 12.0;

/// Axis-aligned rectangle in physical display pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhysicalRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Geometry and scaling metadata for a target display.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonitorInfo {
    /// Usable desktop area (excluding taskbar/dock) in physical pixels.
    pub work_area: PhysicalRect,
    /// Display DPI scale factor (`effective_dpi / 96.0`).
    pub scale_factor: f32,
    /// OS accessibility text scale factor (Windows `TextScaleFactor`, clamped to `1.0..=2.25`).
    pub text_scale_factor: f32,
}

impl Default for MonitorInfo {
    fn default() -> Self {
        Self {
            work_area: PhysicalRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            scale_factor: 1.0,
            text_scale_factor: TEXT_SCALE_MIN,
        }
    }
}

/// Where the overlay anchors relative to the active monitor's work area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlayAnchor {
    /// Horizontally centered near the top edge of the monitor's work area.
    Top,
    /// Horizontally centered near the bottom edge of the monitor's work area.
    #[default]
    Bottom,
    /// User-pinned physical top-left origin, clamped inside the monitor's work area.
    Custom { x: i32, y: i32 },
}

/// Pointer-event routing mode for the overlay window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlayInputMode {
    /// Window ignores all pointer hit-testing (`WS_EX_TRANSPARENT` on Windows).
    FullClickThrough,
    /// Window accepts pointer clicks on interactive controls (Cancel, drag grip) without ever
    /// stealing keyboard focus from the foreground application.
    #[default]
    SelectiveControls,
}

/// Cloneable, thread-safe handle to a hardened native overlay window.
///
/// Safe to clone into `cx.spawn` tasks so [`Self::harden`], [`Self::place_and_show`], and
/// [`Self::hide`] are invoked between awaits rather than synchronously inside a GPUI update
/// closure.
#[derive(Clone, Debug)]
pub struct OverlayHandle {
    inner: imp::PlatformHandle,
}

impl OverlayHandle {
    /// Extracts the underlying native window handle without performing any OS window mutations.
    ///
    /// Safe to invoke inside a GPUI update closure; follow up with [`Self::harden`] outside the
    /// update closure (for example between awaits in `cx.spawn`) so native `SetWindowPos` /
    /// AppKit calls never re-enter GPUI's `RefCell` borrow.
    pub fn extract(window: &impl HasWindowHandle) -> anyhow::Result<Self> {
        Ok(Self {
            inner: imp::extract(window)?,
        })
    }

    /// Applies platform non-activating, always-on-top, and input-routing hardening to an
    /// extracted handle.
    ///
    /// Must be invoked **outside** any GPUI update closure on Windows so `SetWindowPos` cannot
    /// re-enter GPUI's WndProc mid-borrow.
    pub fn harden(&self, mode: OverlayInputMode) -> anyhow::Result<()> {
        self.inner.harden(mode)
    }

    /// Convenience helper combining [`Self::extract`] and [`Self::harden`] for non-GPUI callers.
    ///
    /// GPUI callers should use [`Self::extract`] inside `window.update` and call [`Self::harden`]
    /// outside the closure to uphold the re-entrancy invariant.
    pub fn adopt(window: &impl HasWindowHandle, mode: OverlayInputMode) -> anyhow::Result<Self> {
        let handle = Self::extract(window)?;
        handle.harden(mode)?;
        Ok(handle)
    }

    /// Atomically moves, resizes, asserts topmost Z-order, and shows the overlay without
    /// activating it or stealing keyboard focus.
    ///
    /// When DirectComposition is disabled on Windows, also applies DWM rounded corners so the
    /// opaque fallback card stays visually crisp.
    pub fn place_and_show(&self, rect: PhysicalRect) -> anyhow::Result<()> {
        self.inner.place_and_show(rect)
    }

    /// Hides the overlay without destroying its native window.
    pub fn hide(&self) -> anyhow::Result<()> {
        self.inner.hide()
    }

    /// Toggles full click-through (`WS_EX_TRANSPARENT` on Windows, `ignoresMouseEvents` on macOS).
    pub fn set_click_through(&self, on: bool) -> anyhow::Result<()> {
        self.inner.set_click_through(on)
    }

    /// Returns `true` when the native window uses DirectComposition (or native alpha compositing
    /// on non-Windows platforms). On Windows this checks `WS_EX_NOREDIRECTIONBITMAP`; when `false`
    /// (`GPUI_DISABLE_DIRECT_COMPOSITION=1`), the UI should render its opaque fallback card.
    #[must_use]
    pub fn uses_direct_composition(&self) -> bool {
        self.inner.uses_direct_composition()
    }

    /// Lets the user drag the overlay with the mouse button they are holding, without activating
    /// it. Call it from the drag grip's mouse-down.
    ///
    /// On Windows this runs the system's move loop and **returns when the button is released**, so
    /// [`Self::current_origin`] can be read and saved right after. Like
    /// [`Self::place_and_show`], it must run on the UI thread and outside any GPUI update closure.
    /// The move loop consumes the button release. Does nothing on other platforms.
    pub fn begin_drag(&self) -> anyhow::Result<()> {
        self.inner.begin_drag()
    }

    /// The overlay's top-left corner in physical screen pixels, as
    /// [`OverlayAnchor::Custom`] expects it. `None` if the window is gone, and on platforms other
    /// than Windows.
    #[must_use]
    pub fn current_origin(&self) -> Option<(i32, i32)> {
        self.inner.current_origin()
    }

    /// Explicitly removes any installed native hook (such as the Windows ComCtl32 subclass).
    ///
    /// Safe to call multiple times; the Windows subclass also removes itself automatically on
    /// `WM_NCDESTROY`.
    pub fn cleanup(&self) {
        self.inner.cleanup();
    }
}

/// Converts a Windows `TextScaleFactor` registry percentage (e.g. `100`, `150`, `225`) into a
/// clamped multiplier in [`TEXT_SCALE_MIN`]..=[`TEXT_SCALE_MAX`] (`1.0..=2.25`).
#[must_use]
pub fn clamp_text_scale_percent(percent: u32) -> f32 {
    (percent as f32 / 100.0).clamp(TEXT_SCALE_MIN, TEXT_SCALE_MAX)
}

/// Returns geometry and DPI/text scaling information for the monitor currently containing the
/// mouse cursor.
///
/// On Windows this queries `GetCursorPos` -> `MonitorFromPoint` -> `GetMonitorInfoW`,
/// `GetDpiForMonitor`, and `HKCU\Software\Microsoft\Accessibility\TextScaleFactor` (clamped to
/// `1.0..=2.25`). Other platforms currently return a safe fallback [`MonitorInfo`].
#[must_use]
pub fn cursor_monitor() -> MonitorInfo {
    imp::cursor_monitor()
}

/// Computes the target physical-pixel overlay rectangle for `logical_w` x `logical_h` on
/// `monitor`, handling mixed-DPI monitors, Windows accessibility text scaling, and negative
/// virtual-desktop origins.
#[must_use]
pub fn compute_overlay_rect(
    monitor: &MonitorInfo,
    logical_w: f32,
    logical_h: f32,
    anchor: OverlayAnchor,
) -> PhysicalRect {
    let scale = if monitor.scale_factor.is_finite() && monitor.scale_factor > 0.0 {
        monitor.scale_factor
    } else {
        1.0
    };
    let text_scale = if monitor.text_scale_factor.is_finite() {
        monitor
            .text_scale_factor
            .clamp(TEXT_SCALE_MIN, TEXT_SCALE_MAX)
    } else {
        TEXT_SCALE_MIN
    };

    // Content grows with both display DPI and accessibility text scale; the edge margin stays
    // DPI-only so the card hugs the work-area edge consistently.
    let content_scale = scale * text_scale;
    let width = (logical_w.max(1.0) * content_scale).round().max(1.0) as i32;
    let height = (logical_h.max(1.0) * content_scale).round().max(1.0) as i32;
    let margin = (OVERLAY_EDGE_MARGIN_LOGICAL * scale).round() as i32;

    let wa = monitor.work_area;
    let max_x = wa.x.saturating_add((wa.width - width).max(0));
    let max_y = wa.y.saturating_add((wa.height - height).max(0));

    let centered_x = (wa.x as f32 + (wa.width as f32 - width as f32) * 0.5).round() as i32;

    let (raw_x, raw_y) = match anchor {
        OverlayAnchor::Top => (centered_x, wa.y.saturating_add(margin)),
        OverlayAnchor::Bottom => (
            centered_x,
            wa.y.saturating_add(wa.height)
                .saturating_sub(height)
                .saturating_sub(margin),
        ),
        OverlayAnchor::Custom { x, y } => (x, y),
    };

    PhysicalRect {
        x: raw_x.clamp(wa.x, max_x),
        y: raw_y.clamp(wa.y, max_y),
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_handle_is_clone_send_sync() {
        fn assert_traits<T: Clone + Send + Sync>() {}
        assert_traits::<OverlayHandle>();
    }

    #[test]
    fn compute_rect_100_percent_top_and_bottom() {
        let monitor = MonitorInfo {
            work_area: PhysicalRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1040,
            },
            scale_factor: 1.0,
            text_scale_factor: 1.0,
        };

        let top = compute_overlay_rect(&monitor, 280.0, 48.0, OverlayAnchor::Top);
        assert_eq!(
            top,
            PhysicalRect {
                x: 820,
                y: 12,
                width: 280,
                height: 48,
            }
        );

        let bottom = compute_overlay_rect(&monitor, 280.0, 48.0, OverlayAnchor::Bottom);
        assert_eq!(
            bottom,
            PhysicalRect {
                x: 820,
                y: 980,
                width: 280,
                height: 48,
            }
        );
    }

    #[test]
    fn compute_rect_150_percent_dpi_and_text_scale() {
        let monitor = MonitorInfo {
            work_area: PhysicalRect {
                x: 0,
                y: 0,
                width: 2880,
                height: 1560,
            },
            scale_factor: 1.5,
            text_scale_factor: 1.0,
        };

        let bottom = compute_overlay_rect(&monitor, 280.0, 48.0, OverlayAnchor::Bottom);
        // width = 280 * 1.5 = 420, height = 48 * 1.5 = 72, margin = 12 * 1.5 = 18
        assert_eq!(
            bottom,
            PhysicalRect {
                x: 1230,
                y: 1470,
                width: 420,
                height: 72,
            }
        );

        let scaled_text = MonitorInfo {
            text_scale_factor: 1.25,
            ..monitor
        };
        let top = compute_overlay_rect(&scaled_text, 280.0, 48.0, OverlayAnchor::Top);
        // content_scale = 1.5 * 1.25 = 1.875 -> 525 x 90; margin stays DPI-only (18)
        assert_eq!(
            top,
            PhysicalRect {
                x: 1178,
                y: 18,
                width: 525,
                height: 90,
            }
        );
    }

    #[test]
    fn compute_rect_negative_origin_monitor_and_custom_clamping() {
        // Secondary 125%-DPI monitor positioned to the left and slightly above the primary monitor.
        let monitor = MonitorInfo {
            work_area: PhysicalRect {
                x: -2560,
                y: -200,
                width: 2560,
                height: 1400,
            },
            scale_factor: 1.25,
            text_scale_factor: 1.0,
        };

        // width = 350, height = 60, margin = 15
        let top = compute_overlay_rect(&monitor, 280.0, 48.0, OverlayAnchor::Top);
        assert_eq!(
            top,
            PhysicalRect {
                x: -1455,
                y: -185,
                width: 350,
                height: 60,
            }
        );

        let bottom = compute_overlay_rect(&monitor, 280.0, 48.0, OverlayAnchor::Bottom);
        assert_eq!(
            bottom,
            PhysicalRect {
                x: -1455,
                y: 1125,
                width: 350,
                height: 60,
            }
        );

        // Custom positions outside the negative-origin monitor clamp cleanly inside work_area.
        let too_left = compute_overlay_rect(
            &monitor,
            280.0,
            48.0,
            OverlayAnchor::Custom { x: -5000, y: -900 },
        );
        assert_eq!(too_left.x, -2560);
        assert_eq!(too_left.y, -200);

        let too_right = compute_overlay_rect(
            &monitor,
            280.0,
            48.0,
            OverlayAnchor::Custom { x: 400, y: 5000 },
        );
        assert_eq!(too_right.x, -350);
        assert_eq!(too_right.y, 1140);
    }

    #[test]
    fn text_scale_factor_clamping() {
        assert_eq!(clamp_text_scale_percent(0), 1.0);
        assert_eq!(clamp_text_scale_percent(75), 1.0);
        assert_eq!(clamp_text_scale_percent(100), 1.0);
        assert_eq!(clamp_text_scale_percent(150), 1.5);
        assert_eq!(clamp_text_scale_percent(225), 2.25);
        assert_eq!(clamp_text_scale_percent(400), 2.25);

        // compute_overlay_rect also clamps out-of-range and non-finite text_scale_factor values.
        let extreme = MonitorInfo {
            work_area: PhysicalRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            scale_factor: 1.0,
            text_scale_factor: 5.0,
        };
        let rect = compute_overlay_rect(&extreme, 200.0, 40.0, OverlayAnchor::Top);
        assert_eq!(rect.width, 450); // 200 * 2.25
        assert_eq!(rect.height, 90); // 40 * 2.25

        let nan_scale = MonitorInfo {
            text_scale_factor: f32::NAN,
            scale_factor: f32::NAN,
            ..extreme
        };
        let rect_nan = compute_overlay_rect(&nan_scale, 200.0, 40.0, OverlayAnchor::Top);
        assert_eq!(rect_nan.width, 200);
        assert_eq!(rect_nan.height, 40);
    }
}
