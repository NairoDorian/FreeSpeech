//! `cargo xtask gate [--quick] [--check-fresh]` — the commit gate.

use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::build::{Posture, apply_posture};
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

fn run_step(label: &str, args: &[&str], apply_cpu: bool, check_fresh: bool) -> Result<()> {
    let started = Instant::now();
    let mut full_args: Vec<&str> = Vec::with_capacity(args.len() + 1);
    if check_fresh {
        if let Some(dash_dash) = args.iter().position(|&a| a == "--") {
            full_args.extend_from_slice(&args[..dash_dash]);
            full_args.push("--message-format=json");
            full_args.extend_from_slice(&args[dash_dash..]);
        } else {
            full_args.extend_from_slice(args);
            full_args.push("--message-format=json");
        }
    } else {
        full_args.extend_from_slice(args);
    }

    eprintln!("==> {label}: cargo {}", full_args.join(" "));
    let mut cmd = Command::new("cargo");
    cmd.args(&full_args);
    if apply_cpu {
        apply_posture(&mut cmd, Posture::Cpu);
    }
    if check_fresh {
        let output = cmd
            .output()
            .with_context(|| format!("cannot start cargo for `{label}`"))?;
        let mut rebuilt = Vec::new();
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            match serde_json::from_str::<Value>(line) {
                Ok(msg) if msg.is_object() && msg.get("reason").is_some() => {
                    if msg["reason"] == "compiler-artifact" && msg["fresh"].as_bool() == Some(false)
                    {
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
                _ => {
                    println!("{line}");
                }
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
    run_step("fmt", &["fmt", "--all", "--check"], false, false)?;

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
            "--features",
            "freespeech/ui-test,freespeech-spike/ui-test",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
        true,
        false,
    )?;
    run_step(
        "test",
        &[
            "test",
            "--workspace",
            "--features",
            "freespeech/ui-test,freespeech-spike/ui-test",
            "--locked",
        ],
        true,
        check_fresh,
    )?;
    Ok(())
}
