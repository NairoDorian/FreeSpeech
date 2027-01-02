//! The desktop app.
//!
//! - [`cli`]: the command line, and what it forwards to a running instance
//! - [`runtime_wiring`]: microphone, models, hotkeys, history, door
//! - [`models`]: the speech models on disk
//! - [`app`]: the shell that owns the windows and the tray icon
//! - [`lifecycle`]: which windows exist (headless, warm, active)
//! - [`overlay_window`], [`main_window`]: the two windows
//! - [`probe`], [`smoke`]: the layout snapshot and the timed self-test

#![forbid(unsafe_code)]
// A release build is a tray app and opens no console.
#![cfg_attr(all(not(debug_assertions), windows), windows_subsystem = "windows")]

mod app;
mod cli;
mod lifecycle;
mod logging;
mod main_window;
mod models;
mod overlay_window;
mod probe;
mod runtime_wiring;
mod smoke;
#[cfg(all(test, feature = "ui-test"))]
mod ui_tests;

use std::ffi::OsString;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::Parser as _;
use fs_core::FailureLedger;
use fs_platform::paths::AppPaths;
use fs_platform::single_instance::{Launch, PrimaryInstance, acquire_or_forward};
use fs_ui::apply_theme_with_appearance;
use gpui_kit::{App, QuitMode};

use crate::app::{Failure, FailureSlot, Start};
use crate::cli::Cli;
use crate::probe::{CpuProbe, DISABLE_DIRECT_COMPOSITION_VARIABLE};

/// Once any GPUI window has opened successfully, a later panic is an app bug
/// rather than a DirectComposition init failure and must not relaunch the app.
static FIRST_WINDOW_OPENED: AtomicBool = AtomicBool::new(false);

pub fn mark_first_window_opened() {
    FIRST_WINDOW_OPENED.store(true, Ordering::Release);
}

fn main() -> ExitCode {
    let cpu = fs_platform::cpu_qos::prefer_p_cores_for_current_process();
    let started = Instant::now();
    let cli = Cli::parse();
    if cli.version {
        println!("{}", cli::version_text());
        return ExitCode::SUCCESS;
    }
    logging::init(cli.debug);
    log::info!("{}", cli::build_info());

    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (ended, instance) = if cli.smoke_test {
        (run_smoke_test(cpu.into(), started), None)
    } else {
        match run_app(&cli, cpu.into()) {
            Ok(Some((ended, instance))) => (ended, Some(instance)),
            Ok(None) => return ExitCode::SUCCESS,
            Err(e) => {
                log::error!("{e:#}");
                return ExitCode::FAILURE;
            }
        }
    };
    match ended {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Startup(why)) => {
            log::error!("{why}");
            ExitCode::FAILURE
        }
        Err(Failure::Graphics(why)) => {
            // The next process would otherwise hand its arguments to this one.
            drop(instance);
            restart_without_direct_composition(&why, &args, cli.smoke_test)
        }
        Err(Failure::Update(update)) => {
            // The new version must not find this one still holding its place.
            drop(instance);
            match update.install() {
                Ok(()) => ExitCode::SUCCESS,
                Err(why) => {
                    log::error!("The update was not installed: {why}");
                    start_again();
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// The user asked for a new version, not for no app at all.
fn start_again() {
    let started =
        std::env::current_exe().and_then(|exe| std::process::Command::new(exe).spawn().map(drop));
    if let Err(e) = started {
        log::error!("Could not start again: {e}");
    }
}

/// Becomes the running instance, or hands the arguments to the one there is.
/// `None` means they were handed over.
fn run_app(
    cli: &Cli,
    cpu: CpuProbe,
) -> anyhow::Result<Option<(Result<(), Failure>, PrimaryInstance)>> {
    let commands = cli.launch_commands(&std::env::current_dir().unwrap_or_default());
    let instance = match acquire_or_forward(&commands)? {
        Launch::Primary(instance) => instance,
        Launch::Forwarded => return Ok(None),
    };
    let paths = AppPaths::resolve()?;
    logging::set_log_file(paths.logs.join(format!("{}.log", fs_core::identity::SLUG)));
    logging::set_crash_log(
        paths
            .logs
            .join(format!("{}-crash.log", fs_core::identity::SLUG)),
    );
    if fs_update::disabled_by_environment() {
        log::info!("Updates are switched off by the environment");
    }
    let ledger = Arc::new(FailureLedger::new());
    let loaded = runtime_wiring::load_settings(&paths, &ledger);
    let start = Start {
        open_main: cli.opens_main_window(loaded.settings.app.start_hidden),
        headless: cli.headless,
        tray: !cli.no_tray,
        loaded,
        paths,
        ledger,
        cpu,
        commands,
        launches: instance.commands(),
    };
    let ended = run_gpui(move |cx, failure| app::launch(cx, start, failure));
    Ok(Some((ended, instance)))
}

fn run_smoke_test(cpu: CpuProbe, started: Instant) -> Result<(), Failure> {
    run_gpui(move |cx, failure| {
        let dark = main_window::is_dark(cx.window_appearance());
        let tokens = apply_theme_with_appearance(&fs_settings::Settings::default(), dark, cx);
        cx.spawn(async move |cx| {
            let ended = match smoke::run(cx, tokens, cpu, started).await {
                Ok(true) => None,
                Ok(false) => Some(Failure::Startup("the smoke test failed".to_owned())),
                Err(e) => {
                    if FIRST_WINDOW_OPENED.load(Ordering::Acquire) {
                        Some(Failure::Startup(format!("{e:#}")))
                    } else {
                        Some(Failure::Graphics(format!("{e:#}")))
                    }
                }
            };
            *failure.borrow_mut() = ended;
            cx.update(|cx| cx.quit());
        })
        .detach();
    })
}

/// Runs the event loop until it quits. GPUI panics, rather than returning an
/// error, when Direct3D or DirectComposition cannot start.
fn run_gpui(launch: impl FnOnce(&mut App, FailureSlot) + 'static) -> Result<(), Failure> {
    let failure = FailureSlot::default();
    let slot = Rc::clone(&failure);
    let ran = catch_unwind(AssertUnwindSafe(move || {
        gpui_kit::application()
            // The kit's SVG icons; without them every icon draws as nothing.
            .with_assets(gpui_kit::assets::Assets)
            .with_quit_mode(QuitMode::Explicit)
            .run(move |cx| {
                gpui_kit::init(cx);
                fs_ui::register_fonts(cx);
                launch(cx, slot);
            });
    }));
    if ran.is_err() {
        let msg = "the window or graphics backend panicked".to_owned();
        return Err(if FIRST_WINDOW_OPENED.load(Ordering::Acquire) {
            Failure::Startup(msg)
        } else {
            Failure::Graphics(msg)
        });
    }
    failure.take().map_or(Ok(()), Err)
}

/// Starts this program once more with GPUI's fallback; a second failure is final.
/// For `--smoke-test`, waits for the child so the caller sees its exit code.
fn restart_without_direct_composition(why: &str, args: &[OsString], wait_child: bool) -> ExitCode {
    log::error!("The windows could not start: {why}");
    if std::env::var_os(DISABLE_DIRECT_COMPOSITION_VARIABLE).is_some() {
        log::error!("They do not start without DirectComposition either; giving up");
        return ExitCode::FAILURE;
    }
    let restarted = std::env::current_exe().and_then(|exe| {
        std::process::Command::new(exe)
            .args(args)
            .env(DISABLE_DIRECT_COMPOSITION_VARIABLE, "1")
            .spawn()
    });
    match restarted {
        Ok(mut child) => {
            log::warn!("Starting once more without DirectComposition");
            if wait_child {
                match child.wait() {
                    Ok(status) if status.success() => ExitCode::SUCCESS,
                    _ => ExitCode::FAILURE,
                }
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            log::error!("Could not start again: {e}");
            ExitCode::FAILURE
        }
    }
}
