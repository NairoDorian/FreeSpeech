//! `cargo xtask gate [--quick] [--check-fresh]` — the commit gate.

use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::layers;

/// Returns whether a cargo target name belongs to the GPUI rendering stack.
fn is_gpui_unit(name: &str) -> bool {
    name == "gpui"
        || name == "gpui-kit"
        || name == "gpui-fast"
        || name == "gpui-component"
        || name.starts_with("gpui_renderer")
        || name.starts_with("gpui_platform")
        || name.starts_with("gpui-")
        || name.starts_with("gpui_")
}

fn run_step(label: &str, args: &[&str], check_fresh: bool) -> Result<()> {
    let started = Instant::now();
    eprintln!("==> {label}: cargo {}", args.join(" "));
    let mut cmd = Command::new("cargo");
    cmd.args(args);
    if check_fresh {
        cmd.arg("--message-format=json");
        let output = cmd
            .output()
            .with_context(|| format!("cannot start cargo for `{label}`"))?;
        let mut rebuilt = Vec::new();
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            let Ok(msg) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if msg["reason"] == "compiler-artifact" && msg["fresh"].as_bool() == Some(false) {
                if let Some(name) = msg["target"]["name"].as_str()
                    && is_gpui_unit(name)
                {
                    rebuilt.push(name.to_owned());
                }
            } else if msg["reason"] == "compiler-message"
                && let Some(rendered) = msg["message"]["rendered"].as_str()
            {
                eprint!("{rendered}");
            }
        }
        if !output.status.success() {
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            bail!("{label} failed");
        }
        if !rebuilt.is_empty() {
            rebuilt.sort();
            rebuilt.dedup();
            bail!(
                "{label} rebuilt {} GPUI unit(s): {}",
                rebuilt.len(),
                rebuilt.join(", ")
            );
        }
    } else {
        let status = cmd
            .status()
            .with_context(|| format!("cannot start cargo for `{label}`"))?;
        if !status.success() {
            bail!("{label} failed");
        }
    }
    eprintln!("    ok ({:.1}s)", started.elapsed().as_secs_f32());
    Ok(())
}

pub fn run(quick: bool, check_fresh: bool) -> Result<()> {
    run_step("fmt", &["fmt", "--all", "--check"], false)?;

    let started = Instant::now();
    eprintln!("==> layers");
    let report = layers::check_workspace()?;
    eprintln!(
        "    ok ({} crates, {} files, {} warnings, {:.1}s)",
        report.crates,
        report.files,
        report.warnings.len(),
        started.elapsed().as_secs_f32()
    );
    for w in &report.warnings {
        eprintln!("    warning: {w}");
    }

    if quick {
        return Ok(());
    }

    run_step(
        "clippy",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
        check_fresh,
    )?;
    run_step("test", &["test", "--workspace", "--locked"], check_fresh)?;
    Ok(())
}
