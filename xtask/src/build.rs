//! `cargo xtask dev` and `cargo xtask build` with FreeSpeech transcribe.cpp postures.

use std::path::PathBuf;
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

fn with_cmake_arg(existing: Option<String>, arg: &str) -> String {
    let trimmed = existing.as_deref().unwrap_or("").trim();
    if trimmed.is_empty() {
        return arg.to_owned();
    }
    if trimmed.split_whitespace().any(|tok| tok == arg) {
        trimmed.to_owned()
    } else {
        format!("{trimmed} {arg}")
    }
}

fn cpu_cache_root() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(
        base.join("handy")
            .join("transcribe_cpp_cache")
            .join("cpu-only"),
    )
}

pub(crate) fn apply_posture(cmd: &mut Command, posture: Posture) {
    cmd.env("TRANSCRIBE_MODEL_SET", "full");
    match posture {
        Posture::Cpu => {
            let cmake_args = with_cmake_arg(
                std::env::var("TRANSCRIBE_CMAKE_ARGS").ok(),
                "-DTRANSCRIBE_CUDA=OFF",
            );
            cmd.env("TRANSCRIBE_CMAKE_ARGS", cmake_args);
            cmd.env_remove("TRANSCRIBE_CUDA_ARCHITECTURES");
            if std::env::var_os("TRANSCRIBE_PREBUILT_DIR").is_none()
                && std::env::var_os("TRANSCRIBE_CACHE_DIR").is_none()
                && let Some(dir) = cpu_cache_root()
            {
                cmd.env("TRANSCRIBE_CACHE_DIR", dir);
            }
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
        // Avoid relinking the running `xtask.exe` on Windows.
        cmd.args(["--workspace", "--exclude", "xtask"]);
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
