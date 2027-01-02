//! Layout probe: a JSON snapshot of the open windows for tests and bug reports.
//!
//! Written only when `GUI_LAYOUT` under the app's variable prefix names a file,
//! each time a window opens, moves between states or changes workspace.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use fs_platform::cpu_qos::CpuQosReport;
use fs_platform::overlay::{MonitorInfo, cursor_monitor};
use gpui_kit::{AsyncApp, Window};
use serde::Serialize;

use crate::lifecycle::WindowingState;
use crate::main_window::MainWindow;
use crate::overlay_window::OverlayWindow;

/// Set by the user, or by the relaunch after DirectComposition failed.
pub const DISABLE_DIRECT_COMPOSITION_VARIABLE: &str = "GPUI_DISABLE_DIRECT_COMPOSITION";

/// One open window, in logical pixels.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WindowProbe {
    pub role: &'static str,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub scale_factor: f32,
}

impl WindowProbe {
    pub fn of(role: &'static str, window: &Window) -> Self {
        let bounds = window.bounds();
        Self {
            role,
            x: f32::from(bounds.origin.x),
            y: f32::from(bounds.origin.y),
            width: f32::from(bounds.size.width),
            height: f32::from(bounds.size.height),
            scale_factor: window.scale_factor(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct MonitorProbe {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    scale_factor: f32,
    text_scale_factor: f32,
}

impl From<MonitorInfo> for MonitorProbe {
    fn from(monitor: MonitorInfo) -> Self {
        Self {
            x: monitor.work_area.x,
            y: monitor.work_area.y,
            width: monitor.work_area.width,
            height: monitor.work_area.height,
            scale_factor: monitor.scale_factor,
            text_scale_factor: monitor.text_scale_factor,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CpuProbe {
    pub eco_qos_disabled: bool,
    pub p_core_lps: usize,
    pub e_core_lps: usize,
    pub soft_p_core_sets_applied: bool,
}

impl From<CpuQosReport> for CpuProbe {
    fn from(report: CpuQosReport) -> Self {
        Self {
            eco_qos_disabled: report.eco_qos_disabled,
            p_core_lps: report.p_core_lps,
            e_core_lps: report.e_core_lps,
            soft_p_core_sets_applied: report.soft_p_core_sets_applied,
        }
    }
}

/// How windows reach the screen.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CompositionProbe {
    /// The fallback variable is set for this process.
    pub disabled_by_environment: bool,
    /// What the overlay window really uses; `None` while there is none.
    pub overlay_uses_direct_composition: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LayoutProbe {
    pub pid: u32,
    pub version: &'static str,
    pub commit: &'static str,
    pub state: WindowingState,
    pub overlay_visible: bool,
    /// `None` while the main window is closed.
    pub workspace: Option<&'static str>,
    pub windows: Vec<WindowProbe>,
    pub monitor: MonitorProbe,
    pub direct_composition: CompositionProbe,
    pub cpu_qos: CpuProbe,
}

impl LayoutProbe {
    /// Looks at the windows that are open right now.
    pub fn take(
        cx: &mut AsyncApp,
        state: WindowingState,
        overlay_visible: bool,
        overlay: Option<&OverlayWindow>,
        main: Option<(&MainWindow, &'static str)>,
        cpu_qos: CpuProbe,
    ) -> Self {
        let mut windows = Vec::new();
        if let Some(overlay) = overlay {
            windows.extend(overlay.inspect(cx, |window| WindowProbe::of("overlay", window)));
        }
        if let Some((main, _)) = main {
            let probed = main
                .window
                .update(cx, |_, window, _| WindowProbe::of("main", window));
            windows.extend(probed.ok());
        }
        let build = crate::cli::build_info();
        Self {
            pid: std::process::id(),
            version: build.version,
            commit: build.commit,
            state,
            overlay_visible,
            workspace: main.map(|(_, workspace)| workspace),
            windows,
            monitor: cursor_monitor().into(),
            direct_composition: CompositionProbe {
                disabled_by_environment: std::env::var_os(DISABLE_DIRECT_COMPOSITION_VARIABLE)
                    .is_some(),
                overlay_uses_direct_composition: overlay
                    .map(OverlayWindow::uses_direct_composition),
            },
            cpu_qos,
        }
    }
}

/// The file the probe goes to, when one was asked for.
pub fn path_from_env() -> Option<PathBuf> {
    std::env::var_os(fs_core::identity::env_var("GUI_LAYOUT"))
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// Replaces `path` in one step, so a reader never sees half a file.
pub fn write(path: &Path, probe: &LayoutProbe) -> anyhow::Result<()> {
    let json = serde_json::to_vec_pretty(probe).context("could not encode the layout probe")?;
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    std::fs::write(&partial, json)
        .and_then(|()| std::fs::rename(&partial, path))
        .with_context(|| format!("could not write the layout probe to {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> LayoutProbe {
        LayoutProbe {
            pid: 42,
            version: "1.2.3",
            commit: "abc",
            state: WindowingState::Active,
            overlay_visible: true,
            workspace: Some("live_fft"),
            windows: vec![WindowProbe {
                role: "main",
                x: 10.0,
                y: 20.0,
                width: 960.0,
                height: 640.0,
                scale_factor: 1.5,
            }],
            monitor: MonitorInfo {
                text_scale_factor: 1.25,
                ..MonitorInfo::default()
            }
            .into(),
            direct_composition: CompositionProbe {
                disabled_by_environment: false,
                overlay_uses_direct_composition: Some(true),
            },
            cpu_qos: CpuQosReport {
                eco_qos_disabled: true,
                p_core_lps: 16,
                e_core_lps: 8,
                soft_p_core_sets_applied: true,
            }
            .into(),
        }
    }

    #[test]
    fn the_json_names_every_field_a_test_reads() {
        let json = serde_json::to_value(sample()).expect("serializes");
        assert_eq!(json["state"], "active");
        assert_eq!(json["workspace"], "live_fft");
        assert_eq!(json["windows"][0]["role"], "main");
        assert_eq!(json["windows"][0]["width"], 960.0);
        assert_eq!(json["windows"][0]["scale_factor"], 1.5);
        assert_eq!(json["monitor"]["text_scale_factor"], 1.25);
        assert_eq!(
            json["direct_composition"]["overlay_uses_direct_composition"],
            true
        );
        assert_eq!(json["cpu_qos"]["p_core_lps"], 16);
        assert_eq!(json["cpu_qos"]["soft_p_core_sets_applied"], true);
    }

    #[test]
    fn writing_replaces_the_file_and_leaves_no_partial() {
        let dir = std::env::temp_dir().join(format!(
            "{}-probe-{}",
            fs_core::identity::SLUG,
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("layout.json");
        std::fs::write(&path, "old").expect("old file");

        write(&path, &sample()).expect("written");

        let text = std::fs::read_to_string(&path).expect("read back");
        let json: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        assert_eq!(json["pid"], 42);
        assert_eq!(
            std::fs::read_dir(&dir).expect("listing").count(),
            1,
            "only the probe itself is left"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
