//! Windows Win32 overlay hardening (`windows 0.62.2`).

use std::ffi::c_void;

use anyhow::Context as _;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows::Win32::Foundation::{
    ERROR_SUCCESS, GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, SetLastError, WPARAM,
};
use windows::Win32::Graphics::Dwm::{
    DWM_WINDOW_CORNER_PREFERENCE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
    DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::ReleaseCapture;
use windows::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
use windows::Win32::UI::WindowsAndMessaging::{
    GWL_EXSTYLE, GetClientRect, GetCursorPos, GetWindowLongW, GetWindowRect, HTCAPTION,
    HWND_TOPMOST, IsWindow, MA_NOACTIVATE, SW_HIDE, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SendMessageW, SetWindowLongW, SetWindowPos,
    ShowWindow, WM_MOUSEACTIVATE, WM_MOVING, WM_NCDESTROY, WM_NCLBUTTONDOWN, WS_EX_NOACTIVATE,
    WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
};

use super::{
    MonitorInfo, OverlayInputMode, PhysicalRect, TEXT_SCALE_MIN, clamp_text_scale_percent,
};

/// Unique ComCtl32 subclass identifier for our non-activating overlay hook.
const OVERLAY_SUBCLASS_ID: usize = 0xF5_0B_01;

/// Copyable, `Send + Sync` wrapper around a raw Win32 `HWND`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlatformHandle(isize);

impl PlatformHandle {
    #[inline]
    fn hwnd(self) -> HWND {
        HWND(self.0 as *mut c_void)
    }

    pub(super) fn harden(&self, mode: OverlayInputMode) -> anyhow::Result<()> {
        let hwnd = self.hwnd();

        // SAFETY: `hwnd` was extracted from a live window on this thread; `GetWindowLongW` reads
        // extended style bits only.
        let current = unsafe { GetWindowLongW(hwnd, GWL_EXSTYLE) } as u32;
        let mut next = current | WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0 | WS_EX_TOPMOST.0;
        match mode {
            OverlayInputMode::FullClickThrough => next |= WS_EX_TRANSPARENT.0,
            OverlayInputMode::SelectiveControls => next &= !WS_EX_TRANSPARENT.0,
        }
        write_ex_style(hwnd, next)?;

        // SAFETY: `hwnd` is live and callers invoke `harden` outside any GPUI update closure;
        // commits extended-style and topmost Z-order changes without moving, sizing, showing, or
        // activating the window.
        unsafe {
            SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
            .context("SetWindowPos(SWP_FRAMECHANGED) failed during overlay harden")?;
        }

        // SAFETY: `hwnd` is live on the UI thread; `overlay_subclass_proc` uses the exact ComCtl32
        // `SUBCLASSPROC` signature and removes itself on `WM_NCDESTROY` (or via `cleanup`).
        let installed =
            unsafe { SetWindowSubclass(hwnd, Some(overlay_subclass_proc), OVERLAY_SUBCLASS_ID, 0) };
        if !installed.as_bool() {
            anyhow::bail!("SetWindowSubclass failed for overlay HWND 0x{:x}", self.0);
        }

        if !self.uses_direct_composition() {
            apply_dwm_rounded_corners(hwnd);
        }

        Ok(())
    }

    pub(super) fn place_and_show(&self, rect: PhysicalRect) -> anyhow::Result<()> {
        let hwnd = self.hwnd();

        if !self.uses_direct_composition() {
            apply_dwm_rounded_corners(hwnd);
        }

        let (offset_x, offset_y, extra_w, extra_h) = non_client_frame_delta(hwnd);
        let x = rect.x.saturating_sub(offset_x);
        let y = rect.y.saturating_sub(offset_y);
        let width = rect.width.max(1).saturating_add(extra_w);
        let height = rect.height.max(1).saturating_add(extra_h);

        // SAFETY: `hwnd` was captured from a live GPUI window; `SetWindowPos` atomically places,
        // sizes, enforces `HWND_TOPMOST`, and reveals the overlay without activating it. Callers
        // invoke this between awaits in `cx.spawn` so GPUI's WndProc is never re-entered mid-borrow.
        // We call `SetWindowPos` a second time with the exact same target rect because crossing
        // between monitors with different DPI triggers `WM_DPICHANGED` inside the first call, and
        // GPUI's handler applies Windows' rescaled suggested rect on top of our already-scaled rect.
        unsafe {
            SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            .context("SetWindowPos(place_and_show #1) failed")?;
            SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            .context("SetWindowPos(place_and_show #2) failed")?;
        }
        Ok(())
    }

    pub(super) fn hide(&self) -> anyhow::Result<()> {
        let hwnd = self.hwnd();
        // SAFETY: `hwnd` is our overlay handle; `ShowWindow(SW_HIDE)` hides the window without
        // destroying it. Its BOOL return reports previous visibility rather than an error.
        unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
        Ok(())
    }

    pub(super) fn set_click_through(&self, on: bool) -> anyhow::Result<()> {
        let hwnd = self.hwnd();
        // SAFETY: `hwnd` is our overlay handle; `GetWindowLongW` reads extended style flags only.
        let current = unsafe { GetWindowLongW(hwnd, GWL_EXSTYLE) } as u32;
        let next = if on {
            current | WS_EX_TRANSPARENT.0
        } else {
            current & !WS_EX_TRANSPARENT.0
        };

        write_ex_style(hwnd, next)?;

        // SAFETY: `hwnd` is our overlay handle; `SWP_FRAMECHANGED` commits the updated
        // `WS_EX_TRANSPARENT` hit-test state without moving, sizing, reordering, or activating.
        unsafe {
            SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
            .context("SetWindowPos(SWP_FRAMECHANGED) failed while toggling click-through")?;
        }
        Ok(())
    }

    pub(super) fn uses_direct_composition(&self) -> bool {
        let hwnd = self.hwnd();
        // SAFETY: `hwnd` is our overlay handle; `GetWindowLongW` only inspects extended styles.
        let ex_style = unsafe { GetWindowLongW(hwnd, GWL_EXSTYLE) } as u32;
        (ex_style & WS_EX_NOREDIRECTIONBITMAP.0) != 0
    }

    pub(super) fn begin_drag(&self) -> anyhow::Result<()> {
        let hwnd = self.hwnd();
        // SAFETY: `IsWindow` accepts any handle value.
        if !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
            anyhow::bail!("the overlay window no longer exists");
        }
        // SAFETY: releases the calling (UI) thread's mouse capture, which GPUI took on mouse-down,
        // so that the system's move loop can take it.
        unsafe { ReleaseCapture() }.context("ReleaseCapture failed before dragging the overlay")?;
        // SAFETY: `hwnd` is live and the caller is outside any GPUI update closure, which matters
        // because the move loop dispatches messages to GPUI's WndProc until the button is released.
        // The message carries no pointers.
        unsafe {
            SendMessageW(
                hwnd,
                WM_NCLBUTTONDOWN,
                Some(WPARAM(HTCAPTION as usize)),
                Some(LPARAM(0)),
            );
        }
        Ok(())
    }

    pub(super) fn current_origin(&self) -> Option<(i32, i32)> {
        let hwnd = self.hwnd();
        let mut rect = RECT::default();
        // SAFETY: `rect` is a valid stack output; a dead HWND makes the call fail.
        unsafe { GetWindowRect(hwnd, &raw mut rect) }.ok()?;
        // `place_and_show` positions the client area, so report the same corner.
        let (offset_x, offset_y, _, _) = non_client_frame_delta(hwnd);
        Some((
            rect.left.saturating_add(offset_x),
            rect.top.saturating_add(offset_y),
        ))
    }

    pub(super) fn cleanup(&self) {
        let hwnd = self.hwnd();
        // SAFETY: `IsWindow` verifies the HWND is still live before calling `RemoveWindowSubclass`;
        // removing an already-removed subclass is a safe no-op in ComCtl32.
        unsafe {
            if IsWindow(Some(hwnd)).as_bool() {
                let _ =
                    RemoveWindowSubclass(hwnd, Some(overlay_subclass_proc), OVERLAY_SUBCLASS_ID);
            }
        }
    }
}

pub(super) fn extract(window: &impl HasWindowHandle) -> anyhow::Result<PlatformHandle> {
    let raw = match window
        .window_handle()
        .map_err(|err| anyhow::anyhow!("failed to borrow window handle: {err}"))?
        .as_raw()
    {
        RawWindowHandle::Win32(handle) => handle.hwnd.get(),
        other => anyhow::bail!("expected Win32 window handle, got {other:?}"),
    };
    Ok(PlatformHandle(raw))
}

/// Returns `(client_offset_x, client_offset_y, extra_width, extra_height)` between the outer
/// window frame and its drawable client area so the drawable area matches the requested rect.
fn non_client_frame_delta(hwnd: HWND) -> (i32, i32, i32, i32) {
    let mut win_rect = RECT::default();
    let mut cli_rect = RECT::default();
    // SAFETY: `win_rect` and `cli_rect` are valid stack-allocated output structs for a live HWND.
    let ok = unsafe {
        GetWindowRect(hwnd, &raw mut win_rect).is_ok()
            && GetClientRect(hwnd, &raw mut cli_rect).is_ok()
    };
    if !ok {
        return (0, 0, 0, 0);
    }
    let win_w = win_rect.right - win_rect.left;
    let win_h = win_rect.bottom - win_rect.top;
    let cli_w = cli_rect.right - cli_rect.left;
    let cli_h = cli_rect.bottom - cli_rect.top;
    if win_w <= 0 || win_h <= 0 || cli_w <= 0 || cli_h <= 0 {
        return (0, 0, 0, 0);
    }
    let extra_w = (win_w - cli_w).max(0);
    let extra_h = (win_h - cli_h).max(0);

    let mut client_origin = POINT { x: 0, y: 0 };
    // SAFETY: `client_origin` is a valid stack-allocated `POINT` for `ClientToScreen`.
    let (offset_x, offset_y) = if unsafe { ClientToScreen(hwnd, &raw mut client_origin) }.as_bool()
    {
        (
            (client_origin.x - win_rect.left).clamp(0, extra_w),
            (client_origin.y - win_rect.top).clamp(0, extra_h),
        )
    } else {
        (extra_w / 2, extra_h / 2)
    };
    (offset_x, offset_y, extra_w, extra_h)
}

pub(super) fn cursor_monitor() -> MonitorInfo {
    let mut pt = POINT::default();
    // SAFETY: `pt` is a valid stack-allocated `POINT` outliving the `GetCursorPos` call.
    if let Err(err) = unsafe { GetCursorPos(&raw mut pt) } {
        log::debug!("GetCursorPos failed ({err}); falling back to origin (0, 0)");
        pt = POINT { x: 0, y: 0 };
    }

    // SAFETY: `MonitorFromPoint` accepts any screen coordinate and returns the nearest valid
    // `HMONITOR` when `MONITOR_DEFAULTTONEAREST` is passed.
    let hmonitor = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };

    let mut info = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is stack-allocated with `cbSize` initialized to `size_of::<MONITORINFO>()`.
    if !unsafe { GetMonitorInfoW(hmonitor, &raw mut info) }.as_bool() {
        log::warn!("GetMonitorInfoW failed; falling back to default MonitorInfo");
        return MonitorInfo::default();
    }

    let mut dpi_x: u32 = 96;
    let mut dpi_y: u32 = 96;
    // SAFETY: `hmonitor` is a valid monitor handle and `dpi_x`/`dpi_y` are valid local outputs.
    let scale_factor = match unsafe {
        GetDpiForMonitor(hmonitor, MDT_EFFECTIVE_DPI, &raw mut dpi_x, &raw mut dpi_y)
    } {
        Ok(()) if dpi_x > 0 => dpi_x as f32 / 96.0,
        Ok(()) => 1.0,
        Err(err) => {
            log::debug!("GetDpiForMonitor failed ({err}); assuming 1.0 scale");
            1.0
        }
    };

    let work = info.rcWork;
    MonitorInfo {
        work_area: PhysicalRect {
            x: work.left,
            y: work.top,
            width: (work.right - work.left).max(1),
            height: (work.bottom - work.top).max(1),
        },
        scale_factor,
        text_scale_factor: read_text_scale_factor(),
    }
}

fn read_text_scale_factor() -> f32 {
    winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey(r"Software\Microsoft\Accessibility")
        .and_then(|key| key.get_value::<u32, _>("TextScaleFactor"))
        .map(clamp_text_scale_percent)
        .unwrap_or(TEXT_SCALE_MIN)
}

fn write_ex_style(hwnd: HWND, style: u32) -> anyhow::Result<()> {
    // SAFETY: `hwnd` is a live overlay window; clearing last-error before `SetWindowLongW` is the
    // documented Win32 way to distinguish a real error from a previous style value of 0.
    unsafe {
        SetLastError(ERROR_SUCCESS);
        let prev = SetWindowLongW(hwnd, GWL_EXSTYLE, style as i32);
        if prev == 0 {
            let err = GetLastError();
            if err != ERROR_SUCCESS {
                anyhow::bail!(
                    "SetWindowLongW(GWL_EXSTYLE) failed with Win32 error {}",
                    err.0
                );
            }
        }
    }
    Ok(())
}

fn apply_dwm_rounded_corners(hwnd: HWND) {
    let pref = DWMWCP_ROUND;
    // SAFETY: `hwnd` is our overlay window handle and `pref` is a stack-local
    // `DWM_WINDOW_CORNER_PREFERENCE` whose exact byte size is passed to `DwmSetWindowAttribute`.
    if let Err(err) = unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const pref).cast(),
            size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        )
    } {
        // Expected on Windows 10 (where DWMWA_WINDOW_CORNER_PREFERENCE is unsupported).
        log::debug!("DwmSetWindowAttribute(DWMWCP_ROUND) skipped: {err}");
    }
}

/// ComCtl32 subclass procedure that intercepts `WM_MOUSEACTIVATE` before GPUI's WndProc can return
/// `MA_ACTIVATE`, preventing clicks on Cancel or the drag grip from stealing foreground focus.
unsafe extern "system" fn overlay_subclass_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    uid_subclass: usize,
    _ref_data: usize,
) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        // The move loop does not reliably move a `WS_EX_NOACTIVATE` window while the button is
        // held, so follow the proposed rectangle ourselves.
        WM_MOVING => {
            // SAFETY: for `WM_MOVING`, `lparam` points at the proposed window `RECT` for the
            // duration of the message; it is copied out before anything else runs.
            let proposed = unsafe { (lparam.0 as *const RECT).as_ref() }.copied();
            if let Some(rect) = proposed {
                // SAFETY: `hwnd` is the window receiving this message, on its own thread.
                let moved = unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        rect.left,
                        rect.top,
                        0,
                        0,
                        SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                };
                if let Err(err) = moved {
                    log::debug!("SetWindowPos failed while dragging the overlay: {err}");
                }
            }
            // SAFETY: Forward unchanged to the underlying GPUI WndProc.
            unsafe { DefSubclassProc(hwnd, msg, wparam, lparam) }
        }
        WM_NCDESTROY => {
            // SAFETY: `hwnd` is being torn down on its owning thread; ComCtl32 requires subclasses
            // to remove themselves before `WM_NCDESTROY` finishes.
            let _ =
                unsafe { RemoveWindowSubclass(hwnd, Some(overlay_subclass_proc), uid_subclass) };
            // SAFETY: Forward `WM_NCDESTROY` to the next handler in the subclass chain.
            unsafe { DefSubclassProc(hwnd, msg, wparam, lparam) }
        }
        _ => {
            // SAFETY: Forward all other messages unchanged to the underlying GPUI WndProc.
            unsafe { DefSubclassProc(hwnd, msg, wparam, lparam) }
        }
    }
}
