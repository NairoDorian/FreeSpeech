//! `--smoke-test`: Kill-Gate 3 without a person. Opens the real overlay and
//! Phase 4 `UltimateShellView` main window, times them, prints one line of JSON
//! and exits with an error when something failed.
//!
//! It uses default settings and touches nothing of the user's: no settings
//! file, history, hotkey, tray icon or microphone.

use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use fs_settings::Settings;
use fs_ui::shell::{BuildDiagnosticsSnapshot, ShellCommand, ShellSnapshot};
use fs_ui::{
    OverlayActions, OverlayCard, OverlayOptions, ThemeTokens, share_fft_reader, share_scope_reader,
};
use gpui_kit::AsyncApp;
use serde::Serialize;

use crate::lifecycle::WindowingState;
use crate::main_window::{MainParts, MainWindow, is_dark};
use crate::overlay_window::{OverlayWindow, anchor};
use crate::probe::{self, CpuProbe, LayoutProbe};
use crate::runtime_wiring::audio::{ScopeDemand, ScopeTap, ScopeWorker};

const WARM_CYCLES: usize = 20;

/// From the first line of `main` to an overlay that is ready to be shown.
const COLD_BOOT_BUDGET_MS: f64 = 250.0;

#[derive(Serialize)]
struct Report {
    mode: &'static str,
    passed: bool,
    failures: Vec<String>,
    cold_boot_ms: f64,
    cold_reveal_ms: f64,
    cycles: usize,
    warm_min_ms: f64,
    warm_median_ms: f64,
    warm_max_ms: f64,
    warm_reveal_ms: Vec<f64>,
    main_window_ms: f64,
    /// The bundled typeface reached the text system.
    libron_loaded: bool,
    layout: LayoutProbe,
}

fn millis(since: Instant) -> f64 {
    (since.elapsed().as_secs_f64() * 1e6).round() / 1e3
}

/// Smallest, middle and largest value; zeros for an empty list.
fn spread(values: &[f64]) -> (f64, f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |index: usize| sorted.get(index).copied().unwrap_or(0.0);
    (
        at(0),
        at(sorted.len() / 2),
        at(sorted.len().saturating_sub(1)),
    )
}

async fn pause(cx: &AsyncApp, ms: u64) {
    cx.background_executor()
        .timer(Duration::from_millis(ms))
        .await;
}

/// Returns whether everything passed.
///
/// # Errors
/// When a window cannot be opened at all.
pub async fn run(
    cx: &mut AsyncApp,
    tokens: ThemeTokens,
    cpu: CpuProbe,
    started: Instant,
) -> anyhow::Result<bool> {
    let settings = Settings::default();
    let tap = Arc::new(ScopeTap::new(&settings));
    let (mut worker, readers) =
        ScopeWorker::start(tap, &settings).context("the scope thread did not start")?;
    let scope = share_scope_reader(readers.scope);
    let fft = share_fft_reader(readers.fft);
    let mut failures = Vec::new();

    let overlay = OverlayWindow::open(
        cx,
        Rc::clone(&scope),
        OverlayOptions::from_settings(&settings, tokens),
        OverlayActions::default(),
        false,
    )
    .await?;
    crate::mark_first_window_opened();
    let cold_boot_ms = millis(started);
    if !cfg!(debug_assertions) && cold_boot_ms > COLD_BOOT_BUDGET_MS {
        failures.push(format!(
            "cold boot took {cold_boot_ms} ms, the budget is {COLD_BOOT_BUDGET_MS} ms"
        ));
    }

    worker.set_demand(ScopeDemand {
        scope: true,
        fft: false,
    });
    let anchor = anchor(&settings.app.overlay_anchor);
    let mut reveals = Vec::with_capacity(WARM_CYCLES + 1);
    for cycle in 0..=WARM_CYCLES {
        let before = Instant::now();
        if let Err(e) = overlay.show(cx, OverlayCard::Minimal, anchor) {
            failures.push(format!("reveal {cycle} failed: {e:#}"));
        }
        reveals.push(millis(before));
        pause(cx, if cycle == 0 { 24 } else { 16 }).await;
        if overlay.inspect(cx, |window| window.is_window_active()) != Some(false) {
            failures.push(format!("reveal {cycle} took the focus"));
        }
        if let Err(e) = overlay.hide(cx) {
            failures.push(format!("hide {cycle} failed: {e:#}"));
        }
        pause(cx, if cycle == 0 { 12 } else { 8 }).await;
    }
    let cold_reveal_ms = reveals.remove(0);

    let before = Instant::now();
    let received: Arc<Mutex<Vec<ShellCommand>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_log = Arc::clone(&received);
    let info = crate::cli::build_info();
    let snapshot = ShellSnapshot {
        settings,
        system_is_dark: cx.update(|cx| is_dark(cx.window_appearance())),
        diagnostics: BuildDiagnosticsSnapshot {
            version: info.version.to_owned(),
            commit: info.commit.to_owned(),
            build_date: info.build_timestamp.to_owned(),
            target: info.target.to_owned(),
            performance_cores: cpu.p_core_lps as u32,
            efficiency_cores: cpu.e_core_lps as u32,
            qos: if cpu.soft_p_core_sets_applied {
                "Soft P-core CPU Sets active".to_owned()
            } else {
                "Standard".to_owned()
            },
            ..BuildDiagnosticsSnapshot::default()
        },
        ..ShellSnapshot::default()
    };
    let main = MainWindow::open(
        cx,
        MainParts {
            snapshot,
            scope,
            fft,
            commands: Arc::new(move |cmd| {
                if let Ok(mut guard) = sink_log.lock() {
                    guard.push(cmd);
                }
            }),
            on_closed: Rc::new(|| {}),
        },
    )
    .await?;
    let main_window_ms = millis(before);
    let hold_ms = std::env::var(fs_core::identity::env_var("SMOKE_HOLD_MS"))
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(80)
        .min(10_000);
    pause(cx, hold_ms).await;

    let active_ws = main
        .read(cx, |root, cx| root.active_workspace_id(cx))
        .unwrap_or("dictate");
    let layout = LayoutProbe::take(
        cx,
        WindowingState::Active,
        false,
        Some(&overlay),
        Some((&main, active_ws)),
        cpu,
    );
    let libron_loaded = cx.update(|cx| {
        cx.text_system()
            .all_font_names()
            .iter()
            .any(|name| name == fs_ui::LIBRON_FAMILY)
    });
    if !libron_loaded {
        failures.push(format!("the {} font is not loaded", fs_ui::LIBRON_FAMILY));
    }
    if layout.windows.len() != 2 {
        failures.push(format!("{} of 2 windows are open", layout.windows.len()));
    }
    if let Ok(guard) = received.lock()
        && let Some(unexpected) = guard.first()
    {
        failures.push(format!("nobody did {unexpected:?}"));
    }
    if let Some(path) = probe::path_from_env()
        && let Err(e) = probe::write(&path, &layout)
    {
        failures.push(format!("{e:#}"));
    }
    let _ = main
        .window
        .update(cx, |_, window, _| window.remove_window());
    overlay.close(cx);
    pause(cx, 50).await;
    let left = cx.update(|cx| cx.windows().len());
    if left > 0 {
        failures.push(format!("{left} windows did not close"));
    }

    let (warm_min_ms, warm_median_ms, warm_max_ms) = spread(&reveals);
    let passed = failures.is_empty();
    let report = Report {
        mode: "smoke-test",
        passed,
        failures,
        cold_boot_ms,
        cold_reveal_ms,
        cycles: WARM_CYCLES,
        warm_min_ms,
        warm_median_ms,
        warm_max_ms,
        warm_reveal_ms: reveals,
        main_window_ms,
        libron_loaded,
        layout,
    };
    println!(
        "{}",
        serde_json::to_string(&report).context("could not encode the report")?
    );
    Ok(passed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spread_names_the_ends_and_the_middle() {
        assert_eq!(spread(&[3.0, 1.0, 2.0]), (1.0, 2.0, 3.0));
        assert_eq!(spread(&[]), (0.0, 0.0, 0.0));
    }
}
