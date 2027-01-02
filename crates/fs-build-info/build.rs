//! Captures build provenance into `cargo:rustc-env` values read by `src/lib.rs`.
//!
//! Every input can be pinned from the environment for reproducible builds:
//! `SOURCE_DATE_EPOCH`, and `<PREFIX>` + `RELEASE_CHANNEL`, `BUILD_COMMIT`,
//! `BUILD_COMMIT_TIME`, `BUILD_PROFILE`, `GPU_BACKEND`.

use std::path::{Path, PathBuf};
use std::process::Command;

// The identity module is dependency-free constants, so it is compiled straight
// into the build script instead of building all of fs-core for the host.
#[allow(dead_code)]
#[path = "../fs-core/src/identity.rs"]
mod identity;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../fs-core/src/identity.rs");
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");

    let manifest_dir = PathBuf::from(env("CARGO_MANIFEST_DIR").unwrap_or_default());
    watch_git(&manifest_dir);

    let commit = flag("BUILD_COMMIT")
        .or_else(|| git(&manifest_dir, &["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".to_owned());
    let commit_time = flag("BUILD_COMMIT_TIME")
        .or_else(|| git(&manifest_dir, &["show", "-s", "--format=%ct", "HEAD"]))
        .unwrap_or_else(|| "0".to_owned());
    // `status --porcelain` prints nothing for a clean tree, which `git` reports
    // as `None`; ask for the exit status separately so "no git" is not "clean".
    let dirty = git_raw(
        &manifest_dir,
        &["status", "--porcelain", "--untracked-files=no"],
    )
    .map(|out| !out.trim().is_empty());

    let channel = match flag("RELEASE_CHANNEL")
        .map(|v| v.to_ascii_lowercase())
        .as_deref()
    {
        Some("stable") => "stable",
        Some("dev") => "dev",
        Some("nightly") => "nightly",
        Some("weekly") => "weekly",
        _ => "local",
    };

    let build_unix = env("SOURCE_DATE_EPOCH")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        });

    let profile = flag("BUILD_PROFILE")
        .or_else(profile_from_out_dir)
        .or_else(|| env("PROFILE"))
        .unwrap_or_else(|| "unknown".to_owned());

    let rustc = env("RUSTC").unwrap_or_else(|| "rustc".to_owned());
    let rustc_version = Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned());

    emit("FS_BUILD_COMMIT", &commit);
    emit("FS_BUILD_COMMIT_TIME", &commit_time);
    emit(
        "FS_BUILD_DIRTY",
        match dirty {
            Some(true) => "true",
            Some(false) => "false",
            None => "unknown",
        },
    );
    emit("FS_BUILD_CHANNEL", channel);
    emit("FS_BUILD_UNIX", &build_unix.to_string());
    emit("FS_BUILD_TIMESTAMP", &format_utc(build_unix));
    emit("FS_BUILD_PROFILE", &profile);
    emit(
        "FS_BUILD_TARGET",
        &env("TARGET").unwrap_or_else(|| "unknown".to_owned()),
    );
    emit("FS_BUILD_GPU", &gpu_backend());
    emit("FS_BUILD_RUSTC", &rustc_version);
}

fn emit(key: &str, value: &str) {
    println!("cargo:rustc-env={key}={value}");
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// An application build flag, by suffix.
fn flag(suffix: &str) -> Option<String> {
    let name = identity::env_var(suffix);
    println!("cargo:rerun-if-env-changed={name}");
    env(&name).map(|v| v.trim().to_owned())
}

fn gpu_backend() -> String {
    if let Some(explicit) = flag("GPU_BACKEND") {
        return explicit.to_ascii_lowercase();
    }
    for (feature, name) in [
        ("CARGO_FEATURE_CUDA", "cuda"),
        ("CARGO_FEATURE_METAL", "metal"),
        ("CARGO_FEATURE_VULKAN", "vulkan"),
    ] {
        if std::env::var_os(feature).is_some() {
            return name.to_owned();
        }
    }
    "cpu".to_owned()
}

fn git_raw(dir: &Path, args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    git_raw(dir, args)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Rerun when HEAD moves or the index changes. Works in a linked worktree,
/// where `.git` is a file and refs live in the common directory.
///
/// An unstaged edit changes neither, so the dirty flag can lag until the next
/// commit, stage or clean build. Release builds start clean.
fn watch_git(dir: &Path) {
    let resolve = |arg: &str| git(dir, &["rev-parse", arg]).map(|p| dir.join(p));
    let (Some(git_dir), Some(common_dir)) = (resolve("--git-dir"), resolve("--git-common-dir"))
    else {
        return;
    };

    let mut watched = vec![git_dir.join("HEAD"), common_dir.join("packed-refs")];
    // Watching `.git/index` in debug builds forces `fs-build-info -> fs-ui -> freespeech`
    // to recompile & relink on every `git add`. Keep index tracking for release builds only.
    if env("PROFILE").as_deref() != Some("debug") {
        watched.push(git_dir.join("index"));
    }
    if let Some(reference) = git(dir, &["symbolic-ref", "-q", "HEAD"]) {
        watched.push(common_dir.join(reference));
    }
    // A missing path would rerun the script on every build.
    for path in watched.iter().filter(|p| p.is_file()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

/// `PROFILE` only says `debug` or `release`; the directory above `build/` in
/// `OUT_DIR` names a custom profile such as `dev-release`.
fn profile_from_out_dir() -> Option<String> {
    let out = PathBuf::from(env("OUT_DIR")?);
    let parts: Vec<&str> = out.iter().filter_map(|p| p.to_str()).collect();
    let build = parts.iter().rposition(|p| *p == "build")?;
    parts
        .get(build.checked_sub(1)?)
        .map(|name| (*name).to_owned())
}

/// `YYYY-MM-DDTHH:MM:SSZ` from Unix seconds (Howard Hinnant's civil-from-days).
fn format_utc(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}
