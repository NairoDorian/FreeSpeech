//! `cargo xtask gate [--quick] [--changed] [--group <...>] [--headless] [--doc] [--check-fresh]`
//! — the commit & release gate.

use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::build::{Posture, append_selection_args, apply_posture, nextest_available};
use crate::select::{CrateGroup, Selection, resolve};
use crate::{identity, layers};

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

pub(crate) fn run_step_with_posture(
    label: &str,
    args: &[&str],
    posture: Option<Posture>,
    check_fresh: bool,
) -> Result<()> {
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
    if let Some(p) = posture {
        apply_posture(&mut cmd, p, false);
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

pub(crate) fn run_clippy_selection(selection: &Selection, posture: Posture) -> Result<()> {
    let mut args: Vec<String> = vec!["clippy".to_owned()];
    append_selection_args(&mut args, selection);
    args.push("--all-targets".to_owned());
    if let Some(feats) = selection.ui_test_features() {
        args.push("--features".to_owned());
        args.push(feats);
    }
    args.extend(
        ["--locked", "--", "-D", "warnings"]
            .into_iter()
            .map(str::to_owned),
    );
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_step_with_posture("clippy", &refs, Some(posture), false)
}

pub struct GateOptions<'a> {
    pub quick: bool,
    pub check_fresh: bool,
    pub pkgs: &'a [String],
    pub group: Option<CrateGroup>,
    pub changed: bool,
    pub base_ref: Option<&'a str>,
    pub doc: bool,
    pub no_nextest: bool,
}

pub fn run(opts: &GateOptions<'_>) -> Result<()> {
    run_step_with_posture("fmt", &["fmt", "--all", "--check"], None, false)?;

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

    let started = Instant::now();
    eprintln!("==> identity");
    let report = identity::check_workspace()?;
    eprintln!(
        "    ok (v{}, {} files, {:.1}s)",
        report.version,
        report.files,
        started.elapsed().as_secs_f32()
    );

    if opts.quick {
        return Ok(());
    }

    let selection = resolve(opts.pkgs, opts.group, opts.changed, opts.base_ref)?;
    if selection.is_empty() {
        eprintln!("==> gate: no workspace crates affected by changes");
        return Ok(());
    }

    run_clippy_selection(&selection, Posture::Cpu)?;

    let use_nextest = !opts.no_nextest && !opts.doc && !opts.check_fresh && nextest_available();
    if use_nextest {
        let mut args: Vec<String> = vec!["nextest".to_owned(), "run".to_owned()];
        append_selection_args(&mut args, &selection);
        if let Some(feats) = selection.ui_test_features() {
            args.push("--features".to_owned());
            args.push(feats);
        }
        args.push("--locked".to_owned());
        args.push("--no-fail-fast".to_owned());
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        return run_step_with_posture("nextest", &refs, Some(Posture::Cpu), false);
    }

    let mut args: Vec<String> = vec!["test".to_owned()];
    append_selection_args(&mut args, &selection);
    if !opts.doc {
        args.extend(
            ["--lib", "--bins", "--tests"]
                .into_iter()
                .map(str::to_owned),
        );
    }
    if let Some(feats) = selection.ui_test_features() {
        args.push("--features".to_owned());
        args.push(feats);
    }
    args.push("--locked".to_owned());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_step_with_posture("test", &refs, Some(Posture::Cpu), opts.check_fresh)
}
