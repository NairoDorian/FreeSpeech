//! `cargo xtask brief [--quick]` — compact session brief.

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

const HANDOFF_PATH: &str = "docs/HANDOFF.md";
const ENGINE_DIR: &str = "../transcribe-fork";

fn git_in(dir: &Path, args: &[&str]) -> String {
    Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default()
}

fn handoff_top_section(text: &str) -> String {
    let mut lines = Vec::new();
    for line in text.lines() {
        if line.starts_with("### Previous state") {
            break;
        }
        lines.push(line);
        if lines.len() >= 35 {
            break;
        }
    }
    lines.join("\n")
}

pub fn run(quick: bool) -> Result<()> {
    let cwd = Path::new(".");
    let branch = git_in(cwd, &["rev-parse", "--abbrev-ref", "HEAD"]);
    let head = git_in(cwd, &["log", "-1", "--format=%h %s"]);
    let dirty = git_in(cwd, &["status", "--porcelain"]);
    let dirty_count = dirty.lines().filter(|l| !l.is_empty()).count();

    println!("FreeSpeech brief");
    println!("  branch: {branch}");
    println!("  head:   {head}");
    println!("  dirty:  {dirty_count} file(s)");
    if !quick {
        let ahead_behind = git_in(cwd, &["rev-list", "--left-right", "--count", "@{u}...HEAD"]);
        if !ahead_behind.is_empty() {
            println!("  sync:   {ahead_behind} (behind\\tahead vs upstream)");
        }
        let log = git_in(cwd, &["log", "-5", "--oneline"]);
        if !log.is_empty() {
            println!("\nRecent commits:");
            for line in log.lines() {
                println!("  {line}");
            }
        }
    }

    let engine = Path::new(ENGINE_DIR);
    if engine.exists() {
        let e_branch = git_in(engine, &["rev-parse", "--abbrev-ref", "HEAD"]);
        let e_head = git_in(engine, &["log", "-1", "--format=%h %s"]);
        let e_dirty = git_in(engine, &["status", "--porcelain"])
            .lines()
            .filter(|l| !l.is_empty())
            .count();
        println!("\nEngine ({ENGINE_DIR}):");
        println!("  branch: {e_branch} ({e_dirty} dirty)");
        println!("  head:   {e_head}");
    } else {
        println!("\nEngine ({ENGINE_DIR}): not present beside this checkout");
    }

    if let Ok(handoff) = fs::read_to_string(HANDOFF_PATH) {
        println!("\n{HANDOFF_PATH}:");
        for line in handoff_top_section(&handoff).lines() {
            println!("  {line}");
        }
    }
    Ok(())
}
