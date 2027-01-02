//! Native cross-platform system tray bridge (`tray-icon 0.29.0` + `muda`; Linux `ksni` with zero
//! GTK3).
//!
//! Clicks and menu selections are forwarded non-blockingly over an [`async_channel::Receiver`] so
//! GPUI tasks (`cx.spawn`) can react without polling or blocking the OS message thread.

use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Context as _;
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

const ID_OPEN_SETTINGS: &str = "open-settings";
const ID_TOGGLE_OVERLAY: &str = "toggle-overlay";
const ID_TOGGLE_RECORDING: &str = "toggle-recording";
const ID_QUIT: &str = "quit";
const ID_COPY_LAST_TAKE: &str = "copy-last-take";
const ID_CANCEL_DICTATION: &str = "cancel-dictation";
const ID_UNLOAD_MODEL: &str = "unload-model";
const ID_CHECK_UPDATES: &str = "check-updates";

const ICON_IDLE: &[u8] = include_bytes!("../assets/tray/tray_color_idle.png");
const ICON_RECORDING: &[u8] = include_bytes!("../assets/tray/tray_color_recording.png");
const ICON_TRANSCRIBING: &[u8] = include_bytes!("../assets/tray/tray_color_transcribing.png");
const ICON_NOTICE: &[u8] = include_bytes!("../assets/tray/tray_dark_idle_warning.png");

/// Dimension (width and height in pixels) of the procedural RGBA fallback tray icon.
pub const PROCEDURAL_ICON_SIZE: u32 = 32;

/// User actions emitted by the native system tray icon and context menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayAction {
    /// Open or focus the Settings window (also emitted on tray icon left-click).
    OpenSettings,
    /// Toggle overlay visibility for preview or manual inspection.
    ToggleOverlay,
    /// Start or stop dictation recording.
    ToggleRecording,
    /// Quit the application cleanly.
    Quit,
    /// Put the most recent transcription on the clipboard.
    CopyLastTake,
    /// Abandon the recording or transcription in progress.
    CancelDictation,
    /// Release the loaded speech model's memory.
    UnloadModel,
    /// Look for a newer release.
    CheckUpdates,
}

/// Visual status reflected by the tray icon and recording menu item label.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrayStatus {
    /// Ready and waiting for dictation (`#1fe0ff` cyan dot).
    #[default]
    Idle,
    /// Actively capturing microphone audio (`#ff4d5e` red dot).
    Recording,
    /// Finalizing speech-to-text inference (`#7becff` electric cyan dot).
    Transcribing,
    /// A user-visible notice requires attention (`#e6b450` amber dot).
    Notice,
}

/// Shared click-forwarding channel so recreating [`TrayBridge`] still delivers `TrayIconEvent`s
/// even though `tray-icon 0.29`'s click handler sits behind a process-wide `OnceLock`.
static ACTIVE_TRAY_TX: Mutex<Option<async_channel::Sender<TrayAction>>> = Mutex::new(None);
static CLICK_HANDLER_INSTALLED: OnceLock<()> = OnceLock::new();

/// Owns the native system tray icon and its context menu items. Dropping it removes the icon and
/// disconnects event forwarding.
pub struct TrayBridge {
    icon: TrayIcon,
    toggle_recording_item: MenuItem,
    cancel_dictation_item: MenuItem,
    tx: async_channel::Sender<TrayAction>,
    status: TrayStatus,
    tooltip: String,
}

impl TrayBridge {
    /// Creates the native system tray icon and returns `(bridge, receiver)`.
    ///
    /// On Windows, this enables dark-mode system menus on the tray's hidden HWND using `uxtheme.dll`
    /// ordinals `133`, `135`, and `136`.
    pub fn new(
        status_tooltip: &str,
    ) -> anyhow::Result<(Self, async_channel::Receiver<TrayAction>)> {
        let toggle_recording_item =
            MenuItem::with_id(ID_TOGGLE_RECORDING, "Start Recording", true, None);
        // Enabled by `set_status` while there is something to cancel.
        let cancel_dictation_item =
            MenuItem::with_id(ID_CANCEL_DICTATION, "Cancel Dictation", false, None);
        let copy_last_take_item =
            MenuItem::with_id(ID_COPY_LAST_TAKE, "Copy Last Take", true, None);
        let toggle_overlay_item =
            MenuItem::with_id(ID_TOGGLE_OVERLAY, "Toggle Overlay", true, None);
        let unload_model_item = MenuItem::with_id(ID_UNLOAD_MODEL, "Unload Model", true, None);
        let open_settings_item = MenuItem::with_id(ID_OPEN_SETTINGS, "Open Settings", true, None);
        let check_updates_item =
            MenuItem::with_id(ID_CHECK_UPDATES, "Check for Updates", true, None);
        let quit_item = MenuItem::with_id(ID_QUIT, "Quit", true, None);

        let menu = Menu::with_items(&[
            &toggle_recording_item,
            &cancel_dictation_item,
            &copy_last_take_item,
            &PredefinedMenuItem::separator(),
            &toggle_overlay_item,
            &unload_model_item,
            &PredefinedMenuItem::separator(),
            &open_settings_item,
            &check_updates_item,
            &PredefinedMenuItem::separator(),
            &quit_item,
        ])
        .context("failed to construct tray context menu")?;

        let icon = status_icon(TrayStatus::Idle)?;

        let (tx, rx) = async_channel::unbounded::<TrayAction>();

        {
            let mut guard = ACTIVE_TRAY_TX
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some(tx.clone());
        }

        CLICK_HANDLER_INSTALLED.get_or_init(|| {
            TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
                if let TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } = event
                {
                    let guard = ACTIVE_TRAY_TX
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Some(sender) = guard.as_ref() {
                        let _ = sender.try_send(TrayAction::OpenSettings);
                    }
                }
            }));
        });

        let menu_tx = tx.clone();
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            if let Some(action) = menu_action(event.id.as_ref()) {
                let _ = menu_tx.try_send(action);
            }
        })));

        let tray_icon = match TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(false)
            .with_tooltip(status_tooltip)
            .with_icon(icon)
            .build()
        {
            Ok(tray_icon) => tray_icon,
            Err(err) => {
                clear_handlers_if_active(&tx);
                return Err(err).context("failed to build native tray icon");
            }
        };

        #[cfg(windows)]
        allow_dark_menu(tray_icon.window_handle() as isize);

        Ok((
            Self {
                icon: tray_icon,
                toggle_recording_item,
                cancel_dictation_item,
                tx,
                status: TrayStatus::Idle,
                tooltip: status_tooltip.to_owned(),
            },
            rx,
        ))
    }

    /// Returns the currently displayed [`TrayStatus`].
    #[must_use]
    pub fn status(&self) -> TrayStatus {
        self.status
    }

    /// Updates the tray icon status and tooltip, touching native APIs only when values change.
    pub fn set_status(&mut self, status: TrayStatus, tooltip: &str) {
        if self.status != status {
            let icon_updated = match status_icon(status) {
                Ok(icon) => match self.icon.set_icon(Some(icon)) {
                    Ok(()) => true,
                    Err(err) => {
                        log::warn!("failed to update tray icon: {err}");
                        false
                    }
                },
                Err(err) => {
                    log::warn!("{err:#}");
                    false
                }
            };

            if icon_updated {
                let label = match status {
                    TrayStatus::Recording => "Stop Recording",
                    TrayStatus::Idle | TrayStatus::Transcribing | TrayStatus::Notice => {
                        "Start Recording"
                    }
                };
                self.toggle_recording_item.set_text(label);
                self.cancel_dictation_item.set_enabled(matches!(
                    status,
                    TrayStatus::Recording | TrayStatus::Transcribing
                ));
                self.status = status;
            }
        }

        self.set_tooltip(tooltip);
    }

    /// Updates the hover tooltip when it differs from the last applied value.
    pub fn set_tooltip(&mut self, tooltip: &str) {
        if self.tooltip != tooltip {
            match self.icon.set_tooltip(Some(tooltip)) {
                Ok(()) => {
                    self.tooltip.clear();
                    self.tooltip.push_str(tooltip);
                }
                Err(err) => {
                    log::warn!("failed to update tray tooltip: {err}");
                }
            }
        }
    }

    /// Returns the tray icon's physical screen rectangle `(x, y, width, height)` when reported by
    /// the OS.
    #[must_use]
    pub fn screen_rect(&self) -> Option<(i32, i32, u32, u32)> {
        let rect = self.icon.rect()?;
        Some((
            rect.position.x as i32,
            rect.position.y as i32,
            rect.size.width,
            rect.size.height,
        ))
    }
}

impl Drop for TrayBridge {
    fn drop(&mut self) {
        clear_handlers_if_active(&self.tx);
    }
}

fn clear_handlers_if_active(owner: &async_channel::Sender<TrayAction>) {
    let mut guard = ACTIVE_TRAY_TX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard
        .as_ref()
        .is_some_and(|active| active.same_channel(owner))
    {
        *guard = None;
        MenuEvent::set_event_handler(None);
    }
}

fn menu_action(id: &str) -> Option<TrayAction> {
    Some(match id {
        ID_OPEN_SETTINGS => TrayAction::OpenSettings,
        ID_TOGGLE_OVERLAY => TrayAction::ToggleOverlay,
        ID_TOGGLE_RECORDING => TrayAction::ToggleRecording,
        ID_QUIT => TrayAction::Quit,
        ID_COPY_LAST_TAKE => TrayAction::CopyLastTake,
        ID_CANCEL_DICTATION => TrayAction::CancelDictation,
        ID_UNLOAD_MODEL => TrayAction::UnloadModel,
        ID_CHECK_UPDATES => TrayAction::CheckUpdates,
        _ => return None,
    })
}

/// Decodes a PNG into `(rgba, width, height)`.
fn decode_png(bytes: &[u8]) -> image::ImageResult<(Vec<u8>, u32, u32)> {
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)?.into_rgba8();
    let (width, height) = image.dimensions();
    Ok((image.into_raw(), width, height))
}

/// The branded icon for `status` as `(rgba, width, height)`, or the procedural dot if the embedded
/// image cannot be decoded.
#[must_use]
pub fn tray_icon_rgba(status: TrayStatus) -> (Vec<u8>, u32, u32) {
    let png = match status {
        TrayStatus::Idle => ICON_IDLE,
        TrayStatus::Recording => ICON_RECORDING,
        TrayStatus::Transcribing => ICON_TRANSCRIBING,
        TrayStatus::Notice => ICON_NOTICE,
    };
    decode_png(png).unwrap_or_else(|err| {
        log::warn!("failed to decode the {status:?} tray icon: {err}");
        (
            procedural_icon_rgba(status),
            PROCEDURAL_ICON_SIZE,
            PROCEDURAL_ICON_SIZE,
        )
    })
}

fn status_icon(status: TrayStatus) -> anyhow::Result<Icon> {
    let (rgba, width, height) = tray_icon_rgba(status);
    Icon::from_rgba(rgba, width, height).context("failed to create the tray icon")
}

/// Generates a crisp anti-aliased 32x32 RGBA fallback tray icon for `status` (cyan dot for
/// [`TrayStatus::Idle`], with a subtle dark hairline border so it stays legible on both dark and
/// light taskbars).
#[must_use]
pub fn procedural_icon_rgba(status: TrayStatus) -> Vec<u8> {
    let core_rgb: [u8; 3] = match status {
        TrayStatus::Idle => [0x1F, 0xE0, 0xFF],
        TrayStatus::Recording => [0xFF, 0x4D, 0x5E],
        TrayStatus::Transcribing => [0x7B, 0xEC, 0xFF],
        TrayStatus::Notice => [0xE6, 0xB4, 0x50],
    };
    const RING_RGB: [u8; 3] = [0x0B, 0x0B, 0x0C];

    let size = PROCEDURAL_ICON_SIZE as usize;
    let mut pixels = vec![0u8; size * size * 4];
    let center = (PROCEDURAL_ICON_SIZE as f32 - 1.0) * 0.5;
    let inner_radius = 10.5_f32;
    let outer_radius = 13.0_f32;

    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();

            let offset = (y * size + x) * 4;
            if dist <= inner_radius {
                pixels[offset] = core_rgb[0];
                pixels[offset + 1] = core_rgb[1];
                pixels[offset + 2] = core_rgb[2];
                pixels[offset + 3] = 255;
            } else if dist <= outer_radius {
                // Smooth 1 px transition from vivid core into the dark outer contrast ring.
                let ring_t = ((dist - inner_radius) / 1.0).clamp(0.0, 1.0);
                let alpha_t = ((outer_radius - dist) / 1.0).clamp(0.0, 1.0);
                let mix = |a: u8, b: u8| -> u8 {
                    (f32::from(a) * (1.0 - ring_t) + f32::from(b) * ring_t).round() as u8
                };
                pixels[offset] = mix(core_rgb[0], RING_RGB[0]);
                pixels[offset + 1] = mix(core_rgb[1], RING_RGB[1]);
                pixels[offset + 2] = mix(core_rgb[2], RING_RGB[2]);
                pixels[offset + 3] = (alpha_t * 255.0).round() as u8;
            }
        }
    }

    pixels
}

/// Enables Windows dark-mode context menus for the tray's hidden HWND when the system theme is
/// dark.
///
/// Mirrors Noodle's `uxtheme.dll` ordinal invocation (`135` `SetPreferredAppMode(AllowDark)`,
/// `133` `AllowDarkModeForWindow`, `136` `FlushMenuThemes`). On Windows versions lacking any
/// ordinal, missing exports are silently skipped and the menu remains light.
#[cfg(windows)]
fn allow_dark_menu(hwnd: isize) {
    use windows::Win32::Foundation::{FreeLibrary, HWND};
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    use windows::core::{BOOL, PCSTR, w};

    type Proc = unsafe extern "system" fn() -> isize;

    // SAFETY: `uxtheme.dll` is loaded exclusively from `System32` (`LOAD_LIBRARY_SEARCH_SYSTEM32`)
    // and freed before returning. Ordinals 133, 135, and 136 have carried these exact ABI
    // signatures since Windows 10 1903 (the same undocumented ordinal family `muda` itself uses
    // for 132 and 137). `hwnd` is the tray icon's live hidden window.
    unsafe {
        let Ok(uxtheme) = LoadLibraryExW(w!("uxtheme.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
        else {
            return;
        };
        let ordinal = |n: usize| GetProcAddress(uxtheme, PCSTR(n as *const u8));
        if let Some(f) = ordinal(135) {
            let set_preferred_app_mode =
                std::mem::transmute::<Proc, unsafe extern "system" fn(i32) -> i32>(f);
            set_preferred_app_mode(1); // AllowDark
        }
        if let Some(f) = ordinal(133) {
            let allow_dark_mode_for_window =
                std::mem::transmute::<Proc, unsafe extern "system" fn(HWND, BOOL) -> BOOL>(f);
            let _ = allow_dark_mode_for_window(HWND(hwnd as *mut core::ffi::c_void), BOOL(1));
        }
        if let Some(f) = ordinal(136) {
            let flush_menu_themes = std::mem::transmute::<Proc, unsafe extern "system" fn()>(f);
            flush_menu_themes();
        }
        let _ = FreeLibrary(uxtheme);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_icons_decode_and_differ() {
        let statuses = [
            TrayStatus::Idle,
            TrayStatus::Recording,
            TrayStatus::Transcribing,
            TrayStatus::Notice,
        ];
        let embedded = [ICON_IDLE, ICON_RECORDING, ICON_TRANSCRIBING, ICON_NOTICE];
        let mut seen: Vec<Vec<u8>> = Vec::new();
        for (status, png) in statuses.into_iter().zip(embedded) {
            // Decoded directly, so that the fallback cannot hide a broken asset.
            let (rgba, width, height) = decode_png(png).expect("valid PNG");
            assert_eq!(rgba.len(), (width * height * 4) as usize, "{status:?}");
            assert!(Icon::from_rgba(rgba.clone(), width, height).is_ok());
            assert!(!seen.contains(&rgba), "{status:?} repeats another icon");
            seen.push(rgba);
        }
    }

    #[test]
    fn every_menu_id_maps_to_its_action() {
        for (id, action) in [
            (ID_OPEN_SETTINGS, TrayAction::OpenSettings),
            (ID_TOGGLE_RECORDING, TrayAction::ToggleRecording),
            (ID_TOGGLE_OVERLAY, TrayAction::ToggleOverlay),
            (ID_COPY_LAST_TAKE, TrayAction::CopyLastTake),
            (ID_CANCEL_DICTATION, TrayAction::CancelDictation),
            (ID_UNLOAD_MODEL, TrayAction::UnloadModel),
            (ID_CHECK_UPDATES, TrayAction::CheckUpdates),
            (ID_QUIT, TrayAction::Quit),
        ] {
            assert_eq!(menu_action(id), Some(action), "{id}");
        }
        assert_eq!(menu_action("unknown"), None);
    }

    #[test]
    fn procedural_icon_has_expected_dimensions_and_colors() {
        let idle = procedural_icon_rgba(TrayStatus::Idle);
        let expected_len = (PROCEDURAL_ICON_SIZE * PROCEDURAL_ICON_SIZE * 4) as usize;
        assert_eq!(idle.len(), expected_len);

        // Top-left corner is fully transparent.
        assert_eq!(&idle[0..4], &[0, 0, 0, 0]);

        // Center pixel (16, 16) carries FreeSpeech cyan `#1fe0ff` at full opacity.
        let center_offset = (16 * PROCEDURAL_ICON_SIZE as usize + 16) * 4;
        assert_eq!(
            &idle[center_offset..center_offset + 4],
            &[0x1F, 0xE0, 0xFF, 255]
        );

        // Distinct statuses produce distinct center colors.
        let recording = procedural_icon_rgba(TrayStatus::Recording);
        assert_eq!(
            &recording[center_offset..center_offset + 4],
            &[0xFF, 0x4D, 0x5E, 255]
        );
        let notice = procedural_icon_rgba(TrayStatus::Notice);
        assert_eq!(
            &notice[center_offset..center_offset + 4],
            &[0xE6, 0xB4, 0x50, 255]
        );
    }
}
