//! `cargo xtask dev` and `cargo xtask build` with FreeSpeech transcribe.cpp postures.

use std::process::Command;

use anyhow::{Context, Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Posture {
    Cpu,
    Fast,
    Full,
}

fn is_ui_package(pkg: &str) -> bool {
    matches!(pkg, "freespeech" | "freespeech-spike" | "fs-ui")
}

fn apply_posture(cmd: &mut Command, posture: Posture) {
    cmd.env("TRANSCRIBE_MODEL_SET", "full");
    match posture {
        Posture::Cpu => {
            cmd.env("TRANSCRIBE_CMAKE_ARGS", "-DTRANSCRIBE_CUDA=OFF");
            cmd.env("TRANSCRIBE_CACHE_DIR", "target/transcribe-cpu-cache");
        }
        Posture::Fast => {
            cmd.env("TRANSCRIBE_CUDA_ARCHITECTURES", "auto");
        }
        Posture::Full => {
            cmd.env("TRANSCRIBE_CUDA_ARCHITECTURES", "default");
        }
    }
}

pub fn dev(posture: Posture, pkg: &str) -> Result<()> {
    let mut cmd = Command::new("cargo");
    cmd.args(["run", "-p", pkg]);
    if is_ui_package(pkg) {
        cmd.args(["--features", "ui-test"]);
    }
    apply_posture(&mut cmd, posture);
    eprintln!("==> dev ({posture:?}): {pkg}");
    let status = cmd
        .status()
        .with_context(|| format!("cannot start cargo run -p {pkg}"))?;
    if !status.success() {
        bail!("dev run failed for `{pkg}`");
    }
    Ok(())
}

pub fn build(posture: Posture, release: bool, pkg: Option<&str>) -> Result<()> {
    let mut cmd = Command::new("cargo");
    cmd.arg("build");
    if let Some(name) = pkg {
        cmd.args(["-p", name]);
        if !release && is_ui_package(name) {
            cmd.args(["--features", "ui-test"]);
        }
    } else {
        cmd.arg("--workspace");
    }
    if release {
        cmd.arg("--release");
    }
    apply_posture(&mut cmd, posture);
    eprintln!(
        "==> build ({posture:?}, release={release}): {}",
        pkg.unwrap_or("workspace")
    );
    let status = cmd.status().context("cannot start cargo build")?;
    if !status.success() {
        bail!("cargo build failed");
    }
    Ok(())
}
