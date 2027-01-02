//! `cargo xtask dev`, `build`, and `test` with FreeSpeech transcribe.cpp postures and
//! selective package targeting.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::gate;
use crate::select::{CrateGroup, Selection, resolve};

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

pub(crate) fn has_tool(program: &str, arg: &str) -> bool {
    Command::new(program)
        .arg(arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn sccache_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| has_tool("sccache", "--version"))
}

pub(crate) fn nextest_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| has_tool("cargo-nextest", "--version"))
}

/// Applies the transcribe.cpp build posture and fast local caching policy.
///
/// - Uses `sccache` strictly for C/C++ compiler launches (`CMAKE_*_COMPILER_LAUNCHER`) where it
///   delivers ~90% hit rates on `transcribe-cpp-sys`.
/// - Removes `RUSTC_WRAPPER` for non-release dev/test/clippy runs (unless
///   `FREESPEECH_KEEP_RUSTC_WRAPPER=1` is set) because wrapping `rustc` disables Rust incremental
///   compilation and flips Cargo unit fingerprints between shells.
pub(crate) fn apply_posture(cmd: &mut Command, posture: Posture, release: bool) {
    cmd.env("TRANSCRIBE_MODEL_SET", "full");
    if sccache_available() {
        cmd.env("CMAKE_C_COMPILER_LAUNCHER", "sccache");
        cmd.env("CMAKE_CXX_COMPILER_LAUNCHER", "sccache");
    }
    if !release && std::env::var_os("FREESPEECH_KEEP_RUSTC_WRAPPER").is_none() {
        cmd.env_remove("RUSTC_WRAPPER");
    }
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
    apply_posture(&mut cmd, posture, false);
    eprintln!("==> dev ({posture:?}): {pkg}");
    let status = cmd
        .status()
        .with_context(|| format!("cannot start cargo run -p {pkg}"))?;
    if !status.success() {
        bail!("dev run failed for `{pkg}`");
    }
    Ok(())
}

pub struct BuildRequest<'a> {
    pub posture: Posture,
    pub release: bool,
    pub check_only: bool,
    pub pkgs: &'a [String],
    pub group: Option<CrateGroup>,
    pub changed: bool,
    pub base_ref: Option<&'a str>,
}

pub fn build(req: &BuildRequest<'_>) -> Result<()> {
    let selection = resolve(req.pkgs, req.group, req.changed, req.base_ref)?;
    if selection.is_empty() {
        eprintln!("==> build: no workspace crates affected by changes");
        return Ok(());
    }

    let started = Instant::now();
    let subcmd = if req.check_only { "check" } else { "build" };
    let mut cmd = Command::new("cargo");
    cmd.arg(subcmd);
    match &selection {
        Selection::Workspace => {
            // Avoid relinking the running `xtask.exe` on Windows.
            cmd.args(["--workspace", "--exclude", "xtask"]);
        }
        Selection::Packages(pkgs) => {
            for p in pkgs {
                if !req.check_only && p == "xtask" {
                    continue;
                }
                cmd.args(["-p", p]);
            }
        }
    }
    if !req.release
        && let Some(feats) = selection.ui_test_features()
    {
        cmd.args(["--features", &feats]);
    }
    if req.release {
        cmd.arg("--release");
    }
    cmd.arg("--locked");
    apply_posture(&mut cmd, req.posture, req.release);
    eprintln!(
        "==> {subcmd} ({:?}, release={}): {}",
        req.posture,
        req.release,
        selection.describe()
    );
    let status = cmd
        .status()
        .with_context(|| format!("cannot start cargo {subcmd}"))?;
    if !status.success() {
        bail!("cargo {subcmd} failed");
    }
    eprintln!("    ok ({:.1}s)", started.elapsed().as_secs_f32());
    Ok(())
}

pub struct TestRequest<'a> {
    pub posture: Posture,
    pub pkgs: &'a [String],
    pub group: Option<CrateGroup>,
    pub changed: bool,
    pub base_ref: Option<&'a str>,
    pub clippy: bool,
    pub doc: bool,
    pub no_nextest: bool,
    pub check_fresh: bool,
    pub extra_args: &'a [String],
}

pub fn test(req: &TestRequest<'_>) -> Result<()> {
    let selection = resolve(req.pkgs, req.group, req.changed, req.base_ref)?;
    if selection.is_empty() {
        eprintln!("==> test: no workspace crates affected by changes");
        return Ok(());
    }

    if req.clippy {
        gate::run_clippy_selection(&selection, req.posture)?;
    }

    let use_nextest = !req.no_nextest && !req.doc && !req.check_fresh && nextest_available();

    if use_nextest {
        let started = Instant::now();
        let mut args: Vec<String> = vec!["nextest".to_owned(), "run".to_owned()];
        append_selection_args(&mut args, &selection);
        if let Some(feats) = selection.ui_test_features() {
            args.push("--features".to_owned());
            args.push(feats);
        }
        args.push("--locked".to_owned());
        args.push("--no-fail-fast".to_owned());
        if !req.extra_args.is_empty() {
            args.push("--".to_owned());
            args.extend(req.extra_args.iter().cloned());
        }
        eprintln!(
            "==> nextest ({}): cargo {}",
            selection.describe(),
            args.join(" ")
        );
        let mut cmd = Command::new("cargo");
        cmd.args(&args);
        apply_posture(&mut cmd, req.posture, false);
        let status = cmd.status().context("cannot start cargo nextest")?;
        if !status.success() {
            bail!("nextest failed");
        }
        eprintln!("    ok ({:.1}s)", started.elapsed().as_secs_f32());
        return Ok(());
    }

    let mut args: Vec<String> = vec!["test".to_owned()];
    append_selection_args(&mut args, &selection);
    if !req.doc {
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
    if !req.extra_args.is_empty() {
        args.push("--".to_owned());
        args.extend(req.extra_args.iter().cloned());
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    gate::run_step_with_posture("test", &refs, Some(req.posture), req.check_fresh)
}

pub(crate) fn append_selection_args(args: &mut Vec<String>, selection: &Selection) {
    match selection {
        Selection::Workspace => args.push("--workspace".to_owned()),
        Selection::Packages(pkgs) => {
            for p in pkgs {
                args.push("-p".to_owned());
                args.push(p.clone());
            }
        }
    }
}
