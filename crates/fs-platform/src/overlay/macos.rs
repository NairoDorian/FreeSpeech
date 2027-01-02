//! macOS AppKit (`NSPanel` / `NSWindow`) overlay hardening via `objc2`.

use objc2::rc::{Retained, Weak};
use objc2::runtime::AnyObject;
use objc2::{MainThreadMarker, class, msg_send, sel};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

use super::{MonitorInfo, OverlayInputMode, PhysicalRect, TEXT_SCALE_MIN};

/// `NSStatusWindowLevel` (`kCGStatusWindowLevel`): floats above normal windows and full-screen apps.
const STATUS_WINDOW_LEVEL: isize = 25;

/// `NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary`.
const ALL_SPACES_AND_FULL_SCREEN: usize = (1 << 0) | (1 << 8);

/// `NSWindowStyleMaskNonactivatingPanel`: clicks do not activate the owning application.
const NON_ACTIVATING_PANEL_MASK: usize = 1 << 7;

/// Bitmask covering titled / closable / miniaturizable / resizable chrome flags.
const CHROME_STYLE_MASK: usize = 0x0F;

/// Cloneable handle holding a weak Objective-C reference to the `NSWindow` so closing the window
/// never causes a use-after-free, and every AppKit mutation asserts main-thread execution via
/// [`MainThreadMarker`].
#[derive(Clone, Debug)]
pub(super) struct PlatformHandle {
    window: Weak<AnyObject>,
}

// SAFETY: `Weak<AnyObject>` is safe to transfer across threads as a handle token because every
// dereference (`load` + `msg_send!`) verifies `MainThreadMarker::new()` first and refuses off-main
// access instead of touching AppKit from a background thread.
unsafe impl Send for PlatformHandle {}
// SAFETY: Same invariant as `Send`: `Weak::load` and AppKit messages are gated behind
// `MainThreadMarker::new()`.
unsafe impl Sync for PlatformHandle {}

impl PlatformHandle {
    fn resolve_on_main(&self) -> anyhow::Result<(MainThreadMarker, Retained<AnyObject>)> {
        let mtm = MainThreadMarker::new().ok_or_else(|| {
            anyhow::anyhow!("macOS overlay operation must run on the main thread")
        })?;
        let window = self
            .window
            .load()
            .ok_or_else(|| anyhow::anyhow!("overlay NSWindow has already been deallocated"))?;
        Ok((mtm, window))
    }

    pub(super) fn harden(&self, mode: OverlayInputMode) -> anyhow::Result<()> {
        let (_mtm, ns_window) = self.resolve_on_main()?;

        // SAFETY: Verified main-thread execution and retained live `NSWindow` above. Every
        // selector is a documented `NSWindow` or guarded `NSPanel` method.
        unsafe {
            let current_mask: usize = msg_send![&*ns_window, styleMask];
            let next_mask = (current_mask & !CHROME_STYLE_MASK) | NON_ACTIVATING_PANEL_MASK;
            let _: () = msg_send![&*ns_window, setStyleMask: next_mask];
            let _: () = msg_send![&*ns_window, setLevel: STATUS_WINDOW_LEVEL];
            let _: () = msg_send![&*ns_window, setCollectionBehavior: ALL_SPACES_AND_FULL_SCREEN];
            let _: () = msg_send![&*ns_window, setHidesOnDeactivate: false];
            let _: () = msg_send![&*ns_window, setHasShadow: false];
            let _: () = msg_send![
                &*ns_window,
                setIgnoresMouseEvents: matches!(mode, OverlayInputMode::FullClickThrough)
            ];

            let is_panel: bool =
                msg_send![&*ns_window, respondsToSelector: sel!(setFloatingPanel:)];
            if is_panel {
                let _: () = msg_send![&*ns_window, setFloatingPanel: true];
                let _: () = msg_send![&*ns_window, setBecomesKeyOnlyIfNeeded: true];
            }
        }
        Ok(())
    }

    pub(super) fn place_and_show(&self, rect: PhysicalRect) -> anyhow::Result<()> {
        let (_mtm, ns_window) = self.resolve_on_main()?;

        let (scale, primary_height_pts) = primary_screen_metrics();
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 1.0 };

        let w_pts = f64::from(rect.width.max(1)) * inv_scale;
        let h_pts = f64::from(rect.height.max(1)) * inv_scale;
        let x_pts = f64::from(rect.x) * inv_scale;
        // Convert top-left-origin physical pixels to AppKit bottom-left-origin points.
        let top_pts = f64::from(rect.y) * inv_scale;
        let y_pts = primary_height_pts - top_pts - h_pts;

        let frame = NSRect::new(NSPoint::new(x_pts, y_pts), NSSize::new(w_pts, h_pts));

        // SAFETY: Verified main-thread execution and live retained `NSWindow`. `setFrame:display:`
        // and `orderFrontRegardless` position and reveal the window without taking key focus.
        unsafe {
            let _: () = msg_send![&*ns_window, setFrame: frame, display: true];
            let _: () = msg_send![&*ns_window, orderFrontRegardless];
        }
        Ok(())
    }

    pub(super) fn hide(&self) -> anyhow::Result<()> {
        let (_mtm, ns_window) = self.resolve_on_main()?;
        // SAFETY: Verified main-thread execution and live retained `NSWindow`; `orderOut:nil`
        // hides the window without destroying it.
        unsafe {
            let _: () = msg_send![&*ns_window, orderOut: core::ptr::null::<AnyObject>()];
        }
        Ok(())
    }

    pub(super) fn set_click_through(&self, on: bool) -> anyhow::Result<()> {
        let (_mtm, ns_window) = self.resolve_on_main()?;
        // SAFETY: Verified main-thread execution and live retained `NSWindow`.
        unsafe {
            let _: () = msg_send![&*ns_window, setIgnoresMouseEvents: on];
        }
        Ok(())
    }

    pub(super) fn uses_direct_composition(&self) -> bool {
        // Metal transparent layers on macOS never require a non-DirectComposition opaque fallback.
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
    let _mtm = MainThreadMarker::new()
        .ok_or_else(|| anyhow::anyhow!("macOS overlay extract must run on the main thread"))?;
    let ns_view = match window
        .window_handle()
        .map_err(|err| anyhow::anyhow!("failed to borrow window handle: {err}"))?
        .as_raw()
    {
        RawWindowHandle::AppKit(handle) => handle.ns_view.as_ptr().cast::<AnyObject>(),
        other => anyhow::bail!("expected AppKit window handle, got {other:?}"),
    };

    // SAFETY: `ns_view` came from a live `HasWindowHandle` on the main thread; querying its
    // owning `NSWindow` and forming a `Weak` reference prevents any use-after-free.
    let ns_window: Option<Retained<AnyObject>> = unsafe { msg_send![ns_view, window] };
    let ns_window =
        ns_window.ok_or_else(|| anyhow::anyhow!("AppKit NSView has no attached NSWindow"))?;
    let weak = Weak::from_retained(&ns_window);

    Ok(PlatformHandle { window: weak })
}

/// Returns `(backing_scale_factor, primary_screen_height_points)` for top-left <-> bottom-left
/// coordinate conversion.
fn primary_screen_metrics() -> (f64, f64) {
    // SAFETY: `NSScreen` class methods are invoked on the main thread (caller already asserted
    // `MainThreadMarker`).
    unsafe {
        let screens: Option<Retained<AnyObject>> = msg_send![class!(NSScreen), screens];
        if let Some(screens) = screens {
            let count: usize = msg_send![&*screens, count];
            if count > 0 {
                let first: Option<Retained<AnyObject>> =
                    msg_send![&*screens, objectAtIndex: 0usize];
                if let Some(screen) = first {
                    let frame: NSRect = msg_send![&*screen, frame];
                    let scale: f64 = msg_send![&*screen, backingScaleFactor];
                    return (scale.max(1.0), frame.size.height);
                }
            }
        }
    }
    (1.0, 1080.0)
}

pub(super) fn cursor_monitor() -> MonitorInfo {
    if MainThreadMarker::new().is_none() {
        return MonitorInfo::default();
    }

    // SAFETY: Verified main-thread execution; `NSEvent::mouseLocation` and `NSScreen::screens`
    // are standard AppKit read-only queries.
    unsafe {
        let mouse: NSPoint = msg_send![class!(NSEvent), mouseLocation];
        let screens: Option<Retained<AnyObject>> = msg_send![class!(NSScreen), screens];
        let Some(screens) = screens else {
            return MonitorInfo::default();
        };
        let count: usize = msg_send![&*screens, count];
        if count == 0 {
            return MonitorInfo::default();
        }
        let primary: Option<Retained<AnyObject>> = msg_send![&*screens, objectAtIndex: 0usize];
        let primary_height = primary
            .as_ref()
            .map(|s| {
                let f: NSRect = msg_send![&**s, frame];
                f.size.height
            })
            .unwrap_or(1080.0);

        let mut target: Option<Retained<AnyObject>> = None;
        for idx in 0..count {
            let screen: Option<Retained<AnyObject>> = msg_send![&*screens, objectAtIndex: idx];
            if let Some(s) = screen {
                let frame: NSRect = msg_send![&*s, frame];
                let in_x = mouse.x >= frame.origin.x && mouse.x < frame.origin.x + frame.size.width;
                let in_y =
                    mouse.y >= frame.origin.y && mouse.y < frame.origin.y + frame.size.height;
                if in_x && in_y {
                    target = Some(s);
                    break;
                }
            }
        }
        let Some(screen) = target.or(primary) else {
            return MonitorInfo::default();
        };

        let visible: NSRect = msg_send![&*screen, visibleFrame];
        let scale: f64 = msg_send![&*screen, backingScaleFactor];
        let scale = scale.max(1.0);
        // Flip AppKit bottom-left visibleFrame into top-left physical pixels matching `PhysicalRect`.
        let top_pts = primary_height - (visible.origin.y + visible.size.height);

        MonitorInfo {
            work_area: PhysicalRect {
                x: (visible.origin.x * scale).round() as i32,
                y: (top_pts * scale).round() as i32,
                width: (visible.size.width * scale).round().max(1.0) as i32,
                height: (visible.size.height * scale).round().max(1.0) as i32,
            },
            scale_factor: scale as f32,
            text_scale_factor: TEXT_SCALE_MIN,
        }
    }
}
