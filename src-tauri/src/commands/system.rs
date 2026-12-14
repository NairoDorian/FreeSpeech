//! System meter and build provenance commands.

use crate::build_info::{self, BuildInfo};
use crate::system_monitor::{self, SystemStatsEvent};

/// The most recent sample, so a footer that mounts between ticks does not
/// show empty meters for up to a second.
#[tauri::command]
#[specta::specta]
pub fn get_system_stats() -> Option<SystemStatsEvent> {
    system_monitor::latest()
}

/// Compile-time and runtime build provenance for About and diagnostics.
#[tauri::command]
#[specta::specta]
pub fn get_build_info() -> BuildInfo {
    build_info::current()
}
