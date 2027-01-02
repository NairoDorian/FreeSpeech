//! `cargo xtask edit-loop` — measures real edit -> rebuild/test turnaround times.
//!
//! Ported from Noodle's `xtask edit-loop`: appends a harmless comment line to a real source file,
//! times the rebuild or test loop `RUNS` times, prints a Markdown table of medians, and restores
//! every file's original bytes on drop (even on panic).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::build::{Posture, apply_posture};

const APP_LEAF: &str = "crates/fs-app/src/util.rs";
const UI_LEAF: &str = "crates/fs-ui/src/value_ladder.rs";
const DESKTOP_LEAF: &str = "apps/freespeech/src/probe.rs";
const CORE_ROOT: &str = "crates/fs-core/src/identity.rs";
const RUNS: usize = 3;

struct Scenario {
    name: &'static str,
    edit: Option<&'static str>,
    args: &'static [&'static str],
}

const SCENARIOS: [Scenario; 6] = [
    Scenario {
        name: "no-op build of freespeech",
        edit: None,
        args: &["build", "-p", "freespeech", "--features", "ui-test"],
    },
    Scenario {
        name: "edit fs-app -> test -p fs-app (--lib)",
        edit: Some(APP_LEAF),
        args: &["test", "-p", "fs-app", "--lib", "--locked"],
    },
    Scenario {
        name: "edit fs-ui -> test -p fs-ui (--lib)",
        edit: Some(UI_LEAF),
        args: &[
            "test",
            "-p",
            "fs-ui",
            "--features",
            "ui-test",
            "--lib",
            "--locked",
        ],
    },
    Scenario {
        name: "edit freespeech -> build -p freespeech",
        edit: Some(DESKTOP_LEAF),
        args: &["build", "-p", "freespeech", "--features", "ui-test"],
    },
    Scenario {
        name: "edit fs-core -> build all tests (--no-run)",
        edit: Some(CORE_ROOT),
        args: &[
            "test",
            "--workspace",
            "--lib",
            "--bins",
            "--tests",
            "--features",
            "freespeech/ui-test,freespeech-spike/ui-test",
            "--locked",
            "--no-run",
        ],
    },
    Scenario {
        name: "edit freespeech -> clippy --workspace --all-targets",
        edit: Some(DESKTOP_LEAF),
        args: &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--features",
            "freespeech/ui-test,freespeech-spike/ui-test",
            "--locked",
        ],
    },
];

/// Restores a file's exact original bytes when dropped.
struct Restore {
    path: PathBuf,
    original: Vec<u8>,
}

impl Drop for Restore {
    fn drop(&mut self) {
        if let Err(error) = std::fs::write(&self.path, &self.original) {
            eprintln!(
                "xtask: RESTORE FAILED for {} ({error}) — run `git checkout -- {}`",
                self.path.display(),
                self.path.display()
            );
        }
    }
}

pub fn run(runs_override: Option<usize>) -> Result<()> {
    let runs = runs_override.unwrap_or(RUNS).max(1);
    let _restore: Vec<Restore> = [APP_LEAF, UI_LEAF, DESKTOP_LEAF, CORE_ROOT]
        .iter()
        .map(|p| {
            std::fs::read(p)
                .map(|original| Restore {
                    path: PathBuf::from(p),
                    original,
                })
                .with_context(|| format!("cannot read {p}"))
        })
        .collect::<Result<_>>()?;

    eprintln!("warming up (cargo build -p freespeech --features ui-test)...");
    run_cargo(&["build", "-p", "freespeech", "--features", "ui-test"])?;

    println!("{}\n", machine_line());
    println!("| loop | median | runs |");
    println!("|---|---|---|");
    for scenario in &SCENARIOS {
        let mut samples = Vec::with_capacity(runs);
        for i in 0..runs {
            if let Some(file) = scenario.edit {
                append_comment(Path::new(file), i)?;
            }
            samples.push(run_cargo(scenario.args)?);
        }
        let mut sorted = samples.clone();
        sorted.sort();
        let all: Vec<String> = samples
            .iter()
            .map(|d| format!("{:.2}s", d.as_secs_f64()))
            .collect();
        println!(
            "| {} | **{:.2} s** | {} |",
            scenario.name,
            sorted[runs / 2].as_secs_f64(),
            all.join(" · ")
        );
    }
    Ok(())
}

fn append_comment(path: &Path, idx: usize) -> Result<()> {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .with_context(|| format!("cannot edit {}", path.display()))?;
    writeln!(file, "// xtask edit-loop {idx}")
        .with_context(|| format!("cannot edit {}", path.display()))
}

fn run_cargo(args: &[&str]) -> Result<Duration> {
    let mut cmd = Command::new("cargo");
    cmd.args(args)
        .arg("--quiet")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    apply_posture(&mut cmd, Posture::Cpu, false);
    let started = Instant::now();
    let output = cmd.output().context("cannot start cargo")?;
    let took = started.elapsed();
    if output.status.success() {
        Ok(took)
    } else {
        bail!(
            "`cargo {}` failed:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn machine_line() -> String {
    let rustc = Command::new("rustc")
        .arg("-V")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    let threads = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    format!(
        "Measured by `cargo xtask edit-loop` — {rustc}, {} {}, {threads} logical CPUs.",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}
