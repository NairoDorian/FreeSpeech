//! Tauri IPC commands for the multi-channel auto-updater.

use crate::settings::UpdateChannel;
use crate::updater::{UpdateStatus, UpdaterManager};
use tauri::{AppHandle, State};

/// Current updater state snapshot (for newly opened settings views or footer mount).
#[tauri::command]
#[specta::specta]
pub fn get_update_status(state: State<'_, UpdaterManager>) -> UpdateStatus {
    state.current_status()
}

/// Check the configured (or overridden) release channel for an update.
#[tauri::command]
#[specta::specta]
pub async fn check_for_update(
    app: AppHandle,
    state: State<'_, UpdaterManager>,
    channel: Option<UpdateChannel>,
) -> Result<UpdateStatus, String> {
    state.check(&app, channel).await
}

/// Download, verify, and install the pending update, then restart the app.
#[tauri::command]
#[specta::specta]
pub async fn install_update(
    app: AppHandle,
    state: State<'_, UpdaterManager>,
) -> Result<(), String> {
    state.install(&app).await
}
