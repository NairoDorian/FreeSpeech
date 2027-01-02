//! `cargo pipeline [--wait]` — inspect GitHub Actions CI status without locking `xtask.exe`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(name = "xtask-pipeline", about = "Check GitHub Actions CI runs")]
struct Cli {
    /// Wait for the latest active run on the current branch to finish.
    #[arg(long)]
    wait: bool,
    /// Maximum number of runs to display.
    #[arg(long, default_value_t = 10)]
    limit: usize,
}

/// On Windows a running executable cannot be overwritten, only renamed. Move aside before waiting
/// so concurrent cargo builds can replace `xtask-pipeline.exe`.
#[cfg(windows)]
fn step_aside() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(dir) = exe.parent() else {
        return;
    };
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("xtask-pipeline.") && name.ends_with(".waiting.exe") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    let aside = dir.join(format!("xtask-pipeline.{}.waiting.exe", std::process::id()));
    let _ = std::fs::rename(&exe, aside);
}

#[cfg(not(windows))]
fn step_aside() {}

fn run(cli: Cli) -> Result<()> {
    let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR") else {
        bail!("run via `cargo pipeline` so CARGO_MANIFEST_DIR is set");
    };
    std::env::set_current_dir(Path::new(&manifest_dir).join(".."))
        .context("cannot enter workspace root")?;

    if cli.wait {
        step_aside();
    }

    let head_out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .context("cannot run `git rev-parse HEAD`")?;
    if !head_out.status.success() {
        bail!("git rev-parse HEAD failed");
    }
    let head_sha = String::from_utf8_lossy(&head_out.stdout).trim().to_owned();

    let limit = cli.limit.to_string();
    let output = Command::new("gh")
        .args([
            "run",
            "list",
            "--commit",
            &head_sha,
            "--limit",
            &limit,
            "--json",
            "databaseId,workflowName,status,conclusion,headBranch,headSha",
        ])
        .output()
        .context("cannot run `gh run list` (is GitHub CLI installed?)")?;
    if !output.status.success() {
        bail!(
            "gh run list failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let runs: serde_json::Value =
        serde_json::from_slice(&output.stdout).context("gh run list returned invalid JSON")?;
    let list = runs.as_array().context("expected JSON array from gh")?;
    if list.is_empty() {
        let short = &head_sha[..head_sha.len().min(8)];
        if cli.wait {
            bail!("pipeline: no workflow runs registered yet for commit {short}");
        }
        println!("pipeline: no workflow runs found for commit {short}");
        return Ok(());
    }

    let mut active_ids = Vec::new();
    let mut failed_ids = Vec::new();
    for r in list {
        let id = r["databaseId"].as_u64().unwrap_or_default();
        let name = r["workflowName"].as_str().unwrap_or("?");
        let status = r["status"].as_str().unwrap_or("?");
        let conclusion = r["conclusion"].as_str().unwrap_or("-");
        let branch = r["headBranch"].as_str().unwrap_or("?");
        let sha = r["headSha"].as_str().unwrap_or("?");
        let short_sha = &sha[..sha.len().min(8)];
        println!("  #{id} {name} [{branch} {short_sha}] {status} / {conclusion}");
        if status != "completed" {
            active_ids.push(id);
        } else if !matches!(conclusion, "success" | "skipped" | "neutral") {
            failed_ids.push((id, conclusion.to_owned()));
        }
    }

    if cli.wait {
        for id in active_ids {
            eprintln!("pipeline: waiting for run #{id}...");
            let status = Command::new("gh")
                .args(["run", "watch", &id.to_string(), "--exit-status"])
                .status()
                .context("cannot run `gh run watch`")?;
            if !status.success() {
                failed_ids.push((id, "failed".to_owned()));
            }
        }
    }

    if !failed_ids.is_empty() {
        let summary: Vec<String> = failed_ids
            .iter()
            .map(|(id, c)| format!("#{id} ({c})"))
            .collect();
        bail!("workflow run(s) failed: {}", summary.join(", "));
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(err) = run(Cli::parse()) {
        eprintln!("pipeline: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
