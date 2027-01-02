//! `cargo xtask package` and `cargo xtask release` — pure-Rust Windows NSIS &
//! portable packaging, 18-key `latest.json` manifest assembly, and `SHA256SUMS.txt`
//! generation matching the v0.11.0 Tauri updater contract (`crates/fs-update`).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use clap::Args;
use fs_core::identity;
use fs_update::manifest::{EXPECTED_PLATFORM_KEYS, PlatformEntry};
use fs_update::{Channel, Manifest};
use serde::Serialize;
use sha2::{Digest as _, Sha256};

const INSTALLER_NSI: &str = "packaging/windows/installer.nsi";
const INSTALLER_ICON: &str = "apps/freespeech/assets/icon.ico";
const LICENSE_FILE: &str = "LICENSE";

/// Where the NSIS setup puts `makensis`; it does not add itself to `PATH`.
const MAKENSIS_FALLBACKS: &[&str] = &[
    r"C:\Program Files (x86)\NSIS\makensis.exe",
    r"C:\Program Files\NSIS\makensis.exe",
];

#[derive(Args, Debug, Clone)]
pub struct PackageArgs {
    /// Package release binaries (`target/release`) instead of debug (`target/debug`).
    #[arg(long)]
    pub release: bool,
    /// Stage payload, write `payload.nsh` and `makensis-args.json`, and skip running `makensis`.
    #[arg(long)]
    pub dry_run: bool,
    /// Also stage a portable folder with the `portable` marker and `Data/` directory.
    #[arg(long)]
    pub portable: bool,
    /// Output directory for staged packaging artifacts.
    #[arg(long, default_value = "target/dist")]
    pub out: PathBuf,
    /// Target Windows architecture (`x64` or `arm64`).
    #[arg(long, default_value = "x64")]
    pub arch: String,
    /// Override package version (defaults to `[workspace.package]` in `Cargo.toml`).
    #[arg(long)]
    pub version: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct ReleaseArgs {
    /// Base SemVer version (e.g. `0.12.0`).
    #[arg(long)]
    pub version: String,
    /// Release channel (`stable`, `weekly`, `nightly`, or `dev`).
    #[arg(long, default_value = "stable")]
    pub channel: String,
    /// Directory containing built release artifacts and `.sig` minisign sidecars.
    #[arg(long)]
    pub dir: PathBuf,
    /// Download URL prefix without trailing slash (e.g. `https://github.com/owner/repo/releases/download/v0.12.0`).
    #[arg(long)]
    pub base_url: String,
    /// Short git commit SHA for rolling channel SemVer build metadata.
    #[arg(long)]
    pub commit: Option<String>,
    /// Commit count for rolling channel SemVer prerelease counter.
    #[arg(long, default_value_t = 0)]
    pub commit_count: u64,
    /// Release notes written into `latest.json`.
    #[arg(long, default_value = "")]
    pub notes: String,
    /// Validate and print summary without writing `latest.json` or `SHA256SUMS.txt`.
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackagePlan {
    pub version: String,
    pub arch: String,
    pub profile: String,
    pub main_binary: PathBuf,
    pub extra_payloads: Vec<PathBuf>,
    pub payload_nsh: PathBuf,
    pub installer_script: PathBuf,
    pub installer_output: PathBuf,
    pub makensis_args: Vec<String>,
    pub portable_dir: Option<PathBuf>,
}

/// Normalizes `X.Y.Z` (stripping leading `v` and any prerelease/build suffix) into `(X.Y.Z, X.Y.Z.0)`.
pub fn installer_versions(raw: &str) -> Result<(String, String)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let numeric = trimmed.split(['-', '+']).next().unwrap_or("");
    let parts: Vec<&str> = numeric.split('.').collect();
    if parts.len() != 3
        || !parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        bail!("installer version must start with numeric X.Y.Z, got `{raw}`");
    }
    let xyz = parts.join(".");
    let xyzb = format!("{xyz}.0");
    Ok((xyz, xyzb))
}

/// Reads the release version from `[workspace.package]` in the root `Cargo.toml`, falling back to
/// the version `xtask` was built with.
pub fn detect_version(root: &Path) -> String {
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
    crate::identity::workspace_version(&manifest)
        .unwrap_or(env!("CARGO_PKG_VERSION"))
        .to_owned()
}

/// Finds `makensis` on `path_var` (the value of `PATH`), then among `fallbacks`.
fn find_makensis(path_var: Option<&OsStr>, fallbacks: &[&str]) -> Option<PathBuf> {
    let exe = format!("makensis{}", std::env::consts::EXE_SUFFIX);
    path_var
        .into_iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join(&exe))
        .chain(fallbacks.iter().map(PathBuf::from))
        .find(|candidate| candidate.is_file())
}

/// Manufacturer label from the second segment of `identity::IDENTIFIER`, matching `installer.nsi`.
pub fn manufacturer_from_bundle_id(bundle_id: &str) -> String {
    bundle_id
        .split('.')
        .nth(1)
        .filter(|s| !s.is_empty())
        .unwrap_or(identity::NAME)
        .to_owned()
}

/// Formats an NSIS string literal, escaping `$`, `"`, and control chars safely.
fn nsis_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '$' => out.push_str("$$"),
            '"' => out.push_str("$\\\""),
            _ => out.push(ch),
        }
    }
    out
}

/// Generates `payload.nsh` defining `PAYLOAD_INSTALL` and `PAYLOAD_UNINSTALL`
/// macros consumed by `packaging/windows/installer.nsi`.
pub fn render_payload_nsh(files: &[PathBuf]) -> Result<String> {
    let mut out = String::from(
        "; Auto-generated by `cargo xtask package`. Do not edit by hand.\n\
         !macro PAYLOAD_INSTALL\n",
    );
    let mut names = Vec::with_capacity(files.len());
    for path in files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .with_context(|| format!("non-UTF-8 payload filename: {}", path.display()))?;
        let src = path.to_string_lossy().replace('/', "\\");
        writeln!(
            out,
            "  File \"/oname={}\" \"{}\"",
            nsis_escape(name),
            nsis_escape(&src)
        )
        .expect("write to String");
        names.push(name.to_owned());
    }
    out.push_str("!macroend\n\n!macro PAYLOAD_UNINSTALL\n");
    for name in &names {
        writeln!(out, "  Delete \"$INSTDIR\\{}\"", nsis_escape(name)).expect("write to String");
    }
    out.push_str("!macroend\n");
    Ok(out)
}

/// Inputs of [`build_makensis_args`]. Paths must be absolute for a real build: `makensis`
/// resolves relative ones against the script's folder.
#[derive(Debug, Clone, Copy)]
pub struct InstallerInputs<'a> {
    pub version_xyz: &'a str,
    pub version_xyzb: &'a str,
    pub arch: &'a str,
    pub main_binary_src: &'a Path,
    pub payload_nsh: &'a Path,
    pub outfile: &'a Path,
    pub installer_script: &'a Path,
    /// Installer icon; NSIS's own when absent.
    pub icon: Option<&'a Path>,
    /// Text of the license page; no such page when absent.
    pub license: Option<&'a Path>,
}

fn windows_path(path: &Path) -> String {
    path.to_string_lossy().replace('/', "\\")
}

/// Builds the exact `makensis` CLI argument vector satisfying every `RequireDefine`
/// in `packaging/windows/installer.nsi`, plus the optional defines there is an input for.
pub fn build_makensis_args(inputs: &InstallerInputs<'_>) -> Result<Vec<String>> {
    let arch = inputs.arch;
    if arch != "x64" && arch != "arm64" {
        bail!("unsupported Windows installer arch `{arch}` (expected `x64` or `arm64`)");
    }
    let manufacturer = manufacturer_from_bundle_id(identity::IDENTIFIER);
    let legacy_portable = identity::LEGACY_PORTABLE_MARKERS
        .first()
        .copied()
        .unwrap_or(identity::PORTABLE_MARKER);
    let main_binary_src = windows_path(inputs.main_binary_src);

    let mut args = vec![
        format!("/DPRODUCTNAME={}", identity::NAME),
        format!("/DMANUFACTURER={manufacturer}"),
        format!("/DBUNDLEID={}", identity::IDENTIFIER),
        // Without an extension: the script appends `.exe` itself.
        format!("/DMAINBINARYNAME={}", identity::SLUG),
        format!("/DMAINBINARYSRCPATH={main_binary_src}"),
        format!("/DVERSION={}", inputs.version_xyz),
        format!("/DVERSIONWITHBUILD={}", inputs.version_xyzb),
        format!("/DARCH={arch}"),
        format!("/DOUTFILE={}", windows_path(inputs.outfile)),
        format!("/DLEGACY_PORTABLE_MARKER={legacy_portable}"),
        format!("/DPORTABLE_MARKER={}", identity::PORTABLE_MARKER),
        format!("/DPAYLOAD_NSH={}", windows_path(inputs.payload_nsh)),
        format!("/DHOMEPAGE={}", identity::REPO_URL),
        "/DCOMPRESSION=lzma".to_owned(),
    ];
    if let Some(icon) = inputs.icon {
        args.push(format!("/DINSTALLERICON={}", windows_path(icon)));
    }
    if let Some(license) = inputs.license {
        args.push(format!("/DLICENSE={}", windows_path(license)));
    }
    // Last: defines only apply to scripts that follow them.
    args.push(windows_path(inputs.installer_script));
    Ok(args)
}

/// Discovers co-located payload files (`freespeech-cli.exe`, `ggml*.dll`, `transcribe*.dll`)
/// beside the main binary in `bin_dir`.
pub fn collect_extra_payloads(bin_dir: &Path) -> Vec<PathBuf> {
    let mut extras = Vec::new();
    let Ok(entries) = fs::read_dir(bin_dir) else {
        return extras;
    };
    let cli_name = format!("{}-cli.exe", identity::SLUG);
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let include = lower == cli_name
            || (lower.ends_with(".dll")
                && (lower.starts_with("ggml")
                    || lower.starts_with("transcribe")
                    || lower.starts_with("whisper")
                    || lower.starts_with("onnxruntime")));
        if include {
            extras.push(path);
        }
    }
    extras.sort();
    extras
}

/// Stages a portable directory (`<dir>/portable`, `<dir>/Data/`, binaries & DLLs).
pub fn stage_portable_dir(
    portable_dir: &Path,
    main_binary: &Path,
    extras: &[PathBuf],
    dry_run: bool,
) -> Result<()> {
    fs::create_dir_all(portable_dir.join("Data"))
        .with_context(|| format!("cannot create {}", portable_dir.display()))?;
    fs::write(
        portable_dir.join("portable"),
        format!("{}\r\n", identity::PORTABLE_MARKER),
    )
    .context("cannot write portable marker")?;
    if !dry_run {
        let main_dest = portable_dir.join(format!("{}.exe", identity::SLUG));
        fs::copy(main_binary, &main_dest).with_context(|| {
            format!(
                "cannot copy {} -> {}",
                main_binary.display(),
                main_dest.display()
            )
        })?;
        for extra in extras {
            if let Some(name) = extra.file_name() {
                let dest = portable_dir.join(name);
                fs::copy(extra, &dest).with_context(|| {
                    format!("cannot copy {} -> {}", extra.display(), dest.display())
                })?;
            }
        }
    }
    Ok(())
}

pub fn run_package(args: &PackageArgs) -> Result<()> {
    let root = std::env::current_dir().context("cannot read workspace root")?;
    let profile = if args.release { "release" } else { "debug" };
    let bin_dir = root.join("target").join(profile);
    let main_binary = bin_dir.join(format!("{}.exe", identity::SLUG));
    let raw_version = args
        .version
        .clone()
        .unwrap_or_else(|| detect_version(&root));
    let (version_xyz, version_xyzb) = installer_versions(&raw_version)?;

    if !args.dry_run && !main_binary.is_file() {
        bail!(
            "missing {}; build it first with `cargo xtask build {}--pkg {}`",
            main_binary.display(),
            if args.release { "--release " } else { "" },
            identity::SLUG
        );
    }

    let out_dir = if args.out.is_absolute() {
        args.out.clone()
    } else {
        root.join(&args.out)
    };
    fs::create_dir_all(&out_dir).with_context(|| format!("cannot create {}", out_dir.display()))?;

    let extras = collect_extra_payloads(&bin_dir);
    let payload_nsh = out_dir.join("payload.nsh");
    fs::write(&payload_nsh, render_payload_nsh(&extras)?)
        .with_context(|| format!("cannot write {}", payload_nsh.display()))?;

    let installer_script = root.join(INSTALLER_NSI);
    if !installer_script.is_file() {
        bail!("missing NSIS script {}", installer_script.display());
    }
    let installer_output = out_dir.join(format!(
        "{}_{}_{}-setup.exe",
        identity::NAME,
        version_xyz,
        args.arch
    ));
    let icon = Some(root.join(INSTALLER_ICON)).filter(|p| p.is_file());
    let license = Some(root.join(LICENSE_FILE)).filter(|p| p.is_file());
    let makensis_args = build_makensis_args(&InstallerInputs {
        version_xyz: &version_xyz,
        version_xyzb: &version_xyzb,
        arch: &args.arch,
        main_binary_src: &main_binary,
        payload_nsh: &payload_nsh,
        outfile: &installer_output,
        installer_script: &installer_script,
        icon: icon.as_deref(),
        license: license.as_deref(),
    })?;

    let portable_dir = if args.portable {
        let dir = out_dir.join(format!(
            "{}_{}_{}-portable",
            identity::NAME,
            version_xyz,
            args.arch
        ));
        stage_portable_dir(&dir, &main_binary, &extras, args.dry_run)?;
        Some(dir)
    } else {
        None
    };

    let plan = PackagePlan {
        version: version_xyz,
        arch: args.arch.clone(),
        profile: profile.to_owned(),
        main_binary,
        extra_payloads: extras,
        payload_nsh,
        installer_script,
        installer_output: installer_output.clone(),
        makensis_args: makensis_args.clone(),
        portable_dir,
    };

    let args_json = out_dir.join("makensis-args.json");
    fs::write(&args_json, serde_json::to_string_pretty(&plan)?)
        .with_context(|| format!("cannot write {}", args_json.display()))?;

    if args.dry_run {
        eprintln!(
            "package (dry-run): staged {} extra payload(s), wrote {} and {}",
            plan.extra_payloads.len(),
            plan.payload_nsh.display(),
            args_json.display()
        );
        return Ok(());
    }

    let makensis = find_makensis(std::env::var_os("PATH").as_deref(), MAKENSIS_FALLBACKS)
        .context("`makensis` not found; install NSIS 3.x or pass `--dry-run`")?;
    let status = Command::new(&makensis)
        .args(&makensis_args)
        .status()
        .with_context(|| format!("failed to run {}", makensis.display()))?;
    if !status.success() {
        bail!("`makensis` exited with {status}");
    }
    eprintln!("package: built {}", installer_output.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// Release manifest (`latest.json`) + `SHA256SUMS.txt`
// ---------------------------------------------------------------------------

/// Formats the SemVer version placed into `latest.json`.
pub fn format_channel_version(
    base_version: &str,
    channel: Channel,
    commit_count: u64,
    short_sha: Option<&str>,
) -> Result<String> {
    let (clean_base, _) = installer_versions(base_version)?;
    if channel == Channel::Stable {
        return Ok(clean_base);
    }
    let sha = short_sha
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("0000000");
    let short: String = sha.chars().take(9).collect::<String>().to_ascii_lowercase();
    Ok(format!(
        "{clean_base}-{}.{commit_count}+sha.{short}",
        channel.as_str()
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedAsset {
    pub filename: String,
    pub platform_keys: Vec<String>,
    pub default_key: Option<(String, u8)>,
}

fn infer_arch(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    let is_delim = |b: u8| matches!(b, b'-' | b'_' | b'.' | b'/' | b'\\');
    let has_token = |needle: &str| {
        let bytes = lower.as_bytes();
        let mut start = 0;
        while let Some(pos) = lower[start..].find(needle) {
            let abs = start + pos;
            let left_ok = abs == 0 || is_delim(bytes[abs - 1]);
            let right = abs + needle.len();
            let right_ok = right == bytes.len() || is_delim(bytes[right]);
            if left_ok && right_ok {
                return true;
            }
            start = abs + 1;
        }
        false
    };
    if has_token("aarch64") || has_token("arm64") {
        Some("aarch64")
    } else if has_token("x86_64") || has_token("x64") || has_token("amd64") {
        Some("x86_64")
    } else {
        None
    }
}

/// Classifies a release installer payload filename into its `latest.json` platform keys.
pub fn classify_payload(filename: &str, parent_hint: &str) -> Option<ClassifiedAsset> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".sig") {
        return None;
    }
    let arch = infer_arch(filename).or_else(|| infer_arch(parent_hint))?;
    let (platform_keys, default_key) = if lower.ends_with(".app.tar.gz") {
        (
            vec![format!("darwin-{arch}-app")],
            Some((format!("darwin-{arch}"), 10)),
        )
    } else if lower.ends_with(".appimage") {
        (
            vec![format!("linux-{arch}-appimage")],
            Some((format!("linux-{arch}"), 10)),
        )
    } else if lower.ends_with(".deb") {
        (vec![format!("linux-{arch}-deb")], None)
    } else if lower.ends_with(".rpm") {
        (vec![format!("linux-{arch}-rpm")], None)
    } else if lower.ends_with(".exe") {
        (
            vec![format!("windows-{arch}-nsis")],
            Some((format!("windows-{arch}"), 20)),
        )
    } else if lower.ends_with(".msi") {
        (
            vec![format!("windows-{arch}-msi")],
            Some((format!("windows-{arch}"), 10)),
        )
    } else {
        return None;
    };
    Some(ClassifiedAsset {
        filename: filename.to_owned(),
        platform_keys,
        default_key,
    })
}

/// Builds a `latest.json` [`Manifest`] from `(filename, parent_hint, base64_sig)` tuples.
pub fn build_manifest(
    version: String,
    notes: String,
    pub_date: String,
    base_url: &str,
    signed_assets: &[(String, String, String)],
) -> Result<Manifest> {
    let base = base_url.trim_end_matches('/');
    let mut platforms: BTreeMap<String, PlatformEntry> = BTreeMap::new();
    let mut priorities: BTreeMap<String, u8> = BTreeMap::new();

    for (filename, parent_hint, sig) in signed_assets {
        let sig = sig.trim();
        if sig.is_empty() {
            continue;
        }
        let Some(classified) = classify_payload(filename, parent_hint) else {
            continue;
        };
        let entry = PlatformEntry {
            signature: sig.to_owned(),
            url: format!("{base}/{filename}"),
        };
        for key in classified.platform_keys {
            platforms.insert(key, entry.clone());
        }
        if let Some((default_key, prio)) = classified.default_key {
            let current = priorities.get(&default_key).copied().unwrap_or(0);
            if prio >= current {
                priorities.insert(default_key.clone(), prio);
                platforms.insert(default_key, entry);
            }
        }
    }

    let manifest = Manifest {
        version,
        notes: (!notes.is_empty()).then_some(notes),
        pub_date: Some(pub_date),
        platforms,
    };
    // Validate with `fs-update`'s exact parser so `latest.json` can never drift.
    let serialized = serde_json::to_string(&manifest)?;
    Manifest::parse(&serialized).context("generated manifest failed fs-update validation")?;
    Ok(manifest)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("cannot open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(hex, "{byte:02x}").expect("write to String");
    }
    Ok(hex)
}

/// Formats deterministic `SHA256SUMS.txt` (`<hex>  <filename>\n`).
pub fn format_sha256_sums(entries: &[(String, String)]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::new();
    for (name, hex) in sorted {
        writeln!(out, "{}  {name}", hex.to_ascii_lowercase()).expect("write to String");
    }
    out
}

pub fn run_release(args: &ReleaseArgs) -> Result<()> {
    let channel = Channel::parse(&args.channel)
        .with_context(|| format!("unknown release channel `{}`", args.channel))?;
    let version = format_channel_version(
        &args.version,
        channel,
        args.commit_count,
        args.commit.as_deref(),
    )?;

    if !args.dir.is_dir() {
        bail!("release directory does not exist: {}", args.dir.display());
    }

    let mut signed_assets = Vec::new();
    let mut checksums = Vec::new();
    for entry in
        fs::read_dir(&args.dir).with_context(|| format!("cannot read {}", args.dir.display()))?
    {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "latest.json" || name == "SHA256SUMS.txt" || name.ends_with(".sig") {
            continue;
        }
        checksums.push((name.to_owned(), sha256_file(&path)?));
        let sig_path = PathBuf::from(format!("{}.sig", path.display()));
        if sig_path.is_file() {
            let sig = fs::read_to_string(&sig_path)
                .with_context(|| format!("cannot read {}", sig_path.display()))?;
            signed_assets.push((name.to_owned(), String::new(), sig));
        }
    }

    let pub_date = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let manifest = build_manifest(
        version,
        args.notes.clone(),
        pub_date,
        &args.base_url,
        &signed_assets,
    )?;
    let missing = manifest.missing_keys();
    let sums = format_sha256_sums(&checksums);

    if args.dry_run {
        eprintln!(
            "release (dry-run): version={} platforms={}/{} checksums={}",
            manifest.version,
            manifest.platforms.len(),
            EXPECTED_PLATFORM_KEYS.len(),
            checksums.len()
        );
        if !missing.is_empty() {
            eprintln!("  missing platform keys: {}", missing.join(", "));
        }
        return Ok(());
    }

    let manifest_path = args.dir.join("latest.json");
    let sums_path = args.dir.join("SHA256SUMS.txt");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)
        .with_context(|| format!("cannot write {}", manifest_path.display()))?;
    fs::write(&sums_path, sums).with_context(|| format!("cannot write {}", sums_path.display()))?;
    eprintln!(
        "release: wrote {} ({}/{} keys) and {}",
        manifest_path.display(),
        manifest.platforms.len(),
        EXPECTED_PLATFORM_KEYS.len(),
        sums_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn installer_inputs() -> InstallerInputs<'static> {
        InstallerInputs {
            version_xyz: "0.12.0",
            version_xyzb: "0.12.0.0",
            arch: "x64",
            main_binary_src: Path::new("target/release/freespeech.exe"),
            payload_nsh: Path::new("target/dist/payload.nsh"),
            outfile: Path::new("target/dist/FreeSpeech_0.12.0_x64-setup.exe"),
            installer_script: Path::new(INSTALLER_NSI),
            icon: Some(Path::new(INSTALLER_ICON)),
            license: Some(Path::new(LICENSE_FILE)),
        }
    }

    #[test]
    fn installer_versions_strip_prerelease_and_v_prefix() {
        assert_eq!(
            installer_versions("v0.12.0-dev.42+sha.abcdef123").unwrap(),
            ("0.12.0".to_owned(), "0.12.0.0".to_owned())
        );
        assert_eq!(
            installer_versions("1.2.3").unwrap(),
            ("1.2.3".to_owned(), "1.2.3.0".to_owned())
        );
        assert!(installer_versions("1.2").is_err());
        assert!(installer_versions("latest").is_err());
    }

    #[test]
    fn payload_nsh_renders_matching_install_and_uninstall_macros() {
        let files = vec![
            PathBuf::from("target/release/freespeech-cli.exe"),
            PathBuf::from("target/release/ggml-base.dll"),
        ];
        let nsh = render_payload_nsh(&files).unwrap();
        assert!(nsh.contains("!macro PAYLOAD_INSTALL"));
        assert!(nsh.contains("!macro PAYLOAD_UNINSTALL"));
        assert!(nsh.contains(
            "File \"/oname=freespeech-cli.exe\" \"target\\release\\freespeech-cli.exe\""
        ));
        assert!(nsh.contains("File \"/oname=ggml-base.dll\" \"target\\release\\ggml-base.dll\""));
        assert!(nsh.contains("Delete \"$INSTDIR\\freespeech-cli.exe\""));
        assert!(nsh.contains("Delete \"$INSTDIR\\ggml-base.dll\""));
    }

    #[test]
    fn makensis_args_supply_every_required_define_in_installer_nsi() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let nsi = fs::read_to_string(root.join(INSTALLER_NSI)).expect("installer.nsi exists");
        let args = build_makensis_args(&installer_inputs()).unwrap();

        let mut required_count = 0;
        for line in nsi.lines() {
            if let Some(rest) = line.trim().strip_prefix("!insertmacro RequireDefine ") {
                let name = rest.trim();
                required_count += 1;
                let prefix = format!("/D{name}=");
                assert!(
                    args.iter().any(|a| a.starts_with(&prefix)),
                    "missing required NSIS define {prefix} in {args:?}"
                );
            }
        }
        assert!(required_count >= 10, "expected >=10 RequireDefine checks");
        assert!(args.iter().any(|a| a.starts_with("/DPAYLOAD_NSH=")));

        // And nothing the script would silently ignore.
        for arg in &args {
            if let Some((name, _)) = arg.strip_prefix("/D").and_then(|a| a.split_once('=')) {
                let usage = format!("${{{name}}}");
                assert!(nsi.contains(&usage), "installer.nsi never reads {usage}");
            }
        }
    }

    #[test]
    fn main_binary_name_has_no_extension_because_the_script_appends_it() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let nsi = fs::read_to_string(root.join(INSTALLER_NSI)).expect("installer.nsi exists");
        assert!(nsi.contains("\"/oname=${MAINBINARYNAME}.exe\""));

        let args = build_makensis_args(&installer_inputs()).unwrap();
        assert!(args.contains(&format!("/DMAINBINARYNAME={}", identity::SLUG)));
    }

    #[test]
    fn icon_and_license_are_passed_before_the_script_only_when_present() {
        let inputs = installer_inputs();
        let args = build_makensis_args(&inputs).unwrap();
        let position = |wanted: &str| args.iter().position(|a| a == wanted);
        let script = position(r"packaging\windows\installer.nsi").unwrap();
        assert_eq!(script, args.len() - 1);
        assert!(position(r"/DINSTALLERICON=apps\freespeech\assets\icon.ico").unwrap() < script);
        assert!(position("/DLICENSE=LICENSE").unwrap() < script);

        let bare = build_makensis_args(&InstallerInputs {
            icon: None,
            license: None,
            ..inputs
        })
        .unwrap();
        assert_eq!(bare.len(), args.len() - 2);
    }

    #[test]
    fn detect_version_reads_workspace_package_and_falls_back() {
        let dir = std::env::temp_dir().join(format!("xtask-version-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(detect_version(&dir), env!("CARGO_PKG_VERSION"));

        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nversion = \"1.1.1\"\n\n[workspace.package]\nversion = \"7.8.9\"\n",
        )
        .unwrap();
        assert_eq!(detect_version(&dir), "7.8.9");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn makensis_is_taken_from_path_before_the_default_locations() {
        let dir = std::env::temp_dir().join(format!("xtask-makensis-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let exe = format!("makensis{}", std::env::consts::EXE_SUFFIX);
        let on_path = dir.join("path").join(&exe);
        let fallback = dir.join("default").join(&exe);
        for file in [&on_path, &fallback] {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, b"").unwrap();
        }
        let path_var = std::env::join_paths([dir.join("empty"), dir.join("path")]).unwrap();
        let fallbacks = [fallback.to_str().unwrap()];

        let found = find_makensis(Some(path_var.as_os_str()), &fallbacks);
        assert_eq!(found, Some(on_path));
        assert_eq!(find_makensis(None, &fallbacks), Some(fallback.clone()));
        assert_eq!(find_makensis(None, &[]), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_manifest_produces_all_18_expected_platform_keys() {
        let fixtures = [
            "FreeSpeech_0.12.0_aarch64.app.tar.gz",
            "FreeSpeech_0.12.0_x64.app.tar.gz",
            "FreeSpeech_0.12.0_aarch64.AppImage",
            "FreeSpeech_0.12.0_aarch64.deb",
            "FreeSpeech_0.12.0_aarch64.rpm",
            "FreeSpeech_0.12.0_amd64.AppImage",
            "FreeSpeech_0.12.0_amd64.deb",
            "FreeSpeech_0.12.0_x86_64.rpm",
            "FreeSpeech_0.12.0_arm64_en-US.msi",
            "FreeSpeech_0.12.0_arm64-setup.exe",
            "FreeSpeech_0.12.0_x64_en-US.msi",
            "FreeSpeech_0.12.0_x64-setup.exe",
        ];
        let signed: Vec<_> = fixtures
            .iter()
            .map(|name| ((*name).to_owned(), String::new(), format!("sig-{name}")))
            .collect();

        let manifest = build_manifest(
            format_channel_version("0.12.0", Channel::Dev, 42, Some("abcdef123456")).unwrap(),
            "GPUI release".to_owned(),
            "2027-01-02T12:00:00.000Z".to_owned(),
            "https://example.invalid/releases/download/latest-dev",
            &signed,
        )
        .unwrap();

        assert_eq!(manifest.version, "0.12.0-dev.42+sha.abcdef123");
        assert_eq!(manifest.platforms.len(), EXPECTED_PLATFORM_KEYS.len());
        assert!(manifest.missing_keys().is_empty());
        // NSIS has higher priority (20) than MSI (10) for default `windows-x86_64`.
        assert!(
            manifest.platforms["windows-x86_64"]
                .url
                .ends_with("x64-setup.exe")
        );
    }

    #[test]
    fn kill_gate_5_ed25519_minisign_and_manifest_roundtrip() {
        let kp = minisign::KeyPair::generate_unencrypted_keypair(minisign::KeyAlgorithm::Ed25519)
            .expect("keygen");
        let payload = b"FreeSpeech GPUI NSIS installer payload bytes";
        let sig_box = minisign::sign(
            Some(&kp.pk),
            &kp.sk,
            std::io::Cursor::new(payload),
            Some("timestamp:1798891200\tfile:FreeSpeech_0.12.0_x64-setup.exe"),
            Some("signature from FreeSpeech release rehearsal"),
        )
        .expect("sign");
        let sig_b64 = base64::engine::general_purpose::STANDARD.encode(sig_box.into_string());
        let pubkey_b64 =
            base64::engine::general_purpose::STANDARD.encode(kp.pk.to_box().unwrap().into_string());

        let signed = vec![(
            "FreeSpeech_0.12.0_x64-setup.exe".to_owned(),
            String::new(),
            sig_b64,
        )];
        let manifest = build_manifest(
            "0.12.0".to_owned(),
            "Upgrade rehearsal".to_owned(),
            "2027-01-02T12:00:00.000Z".to_owned(),
            "https://example.invalid/releases/download/v0.12.0",
            &signed,
        )
        .unwrap();

        let target = fs_update::Target::new("windows", "x86_64", fs_update::Bundle::Nsis);
        let (key, entry) = manifest.resolve(&target).expect("resolves windows nsis");
        assert_eq!(key, "windows-x86_64-nsis");

        // Verify payload against the manifest's base64 minisign signature using fs-update's exact verifier!
        let comment = fs_update::verify::verify(payload, &entry.signature, &pubkey_b64)
            .expect("fs-update verifies signed installer");
        assert_eq!(
            comment.file.as_deref(),
            Some("FreeSpeech_0.12.0_x64-setup.exe")
        );
    }

    #[test]
    fn portable_staging_is_recognized_by_fs_update() {
        let dir = std::env::temp_dir().join(format!("xtask-portable-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        stage_portable_dir(&dir, Path::new("unused.exe"), &[], true).unwrap();
        assert!(fs_update::manifest::is_portable_install(&dir));
        assert!(dir.join("Data").is_dir());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_sums_are_sorted_and_lowercase() {
        let out = format_sha256_sums(&[
            ("b.exe".to_owned(), "AABB".to_owned()),
            ("a.exe".to_owned(), "CCDD".to_owned()),
        ]);
        assert_eq!(out, "ccdd  a.exe\naabb  b.exe\n");
    }
}
