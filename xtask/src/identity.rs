//! `cargo xtask identity` — fails when the former product name is still in the tree.
//!
//! The compiler cannot see a stale name in a label, log line, comment or installer string, so this
//! scans the workspace sources for it. An exemption covers only the phrase it names, never the
//! rest of the line, so a real leak next to an exempt identifier is still reported.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use fs_core::identity::NAME;

/// The product name `fs_core::identity::NAME` must export.
const EXPECTED_NAME: &str = "FreeSpeech";

/// The upstream project's name, which this app shipped under before it was renamed (lowercase).
const FORMER_NAME: &str = "handy";

const SCANNED_DIRS: &[&str] = &["crates", "apps", "xtask", "packaging"];

const TEXT_EXTENSIONS: &[&str] = &["rs", "toml", "nsi", "json"];

/// Files whose subject is the former name itself.
const EXEMPT_FILES: &[&str] = &[
    // This check: the needle, its exemptions and their tests.
    "xtask/src/identity.rs",
    // Tracks the upstream repository, whose key in `docs/upstream-watch.json` is its name.
    "xtask/src/upstream.rs",
];

const ANYWHERE: &[&str] = &[""];

/// Where data written under the former name is still read, plus the tests covering that.
const MIGRATION: &[&str] = &[
    "crates/fs-core/src/identity.rs",
    "crates/fs-platform/src/paths.rs",
    "crates/fs-settings/",
];

/// `(lowercase phrase, path prefixes it is allowed under)`. Keep each phrase as long as the
/// identifier it describes: a shorter one hides leaks.
const EXEMPTIONS: &[(&str, &[&str])] = &[
    // The third-party keyboard crate, and the frozen settings value named after it.
    ("handy-keys", ANYWHERE),
    ("handy_keys", ANYWHERE),
    // A method of that crate.
    ("to_handy_string", &["crates/fs-platform/src/hotkey.rs"]),
    // The Hugging Face organisation and download mirror that serve the models.
    ("handy-computer/", ANYWHERE),
    (
        "https://blob.handy.computer",
        &["crates/fs-store/src/catalog.json"],
    ),
    // The engine's own build script hardcodes this cache root; renaming it here would only
    // separate the CPU lane's cache from its siblings.
    ("join(\"handy\")", &["xtask/src/build.rs"]),
    // Identifiers and markers that existing installs carry on disk.
    ("com.pais.handy", MIGRATION),
    ("handy portable mode", MIGRATION),
    ("legacy_handy", MIGRATION),
    // Attribution to the upstream project, and the name of the working copy's folder.
    ("cjpais/handy", ANYWHERE),
    ("upstream handy", ANYWHERE),
    ("fork of handy", ANYWHERE),
    ("handy_v2", ANYWHERE),
];

/// Longest excerpt of an offending line shown in the report.
const MAX_SHOWN_CHARS: usize = 160;

/// Summary returned by [`check_workspace`].
#[derive(Debug)]
pub struct IdentityReport {
    pub version: String,
    pub files: usize,
}

#[derive(Default)]
struct Scan {
    files: usize,
    leaks: Vec<String>,
}

/// Whether the match at `start..end` is a word of its own. `_`, digits and punctuation separate
/// words, and so does a camel-case hump, so identifiers built from the name count too.
fn is_word(line: &str, start: usize, end: usize) -> bool {
    let bytes = line.as_bytes();
    let before = start.checked_sub(1).map(|i| bytes[i]);
    let after = bytes.get(end).copied();
    let starts_hump = bytes[start].is_ascii_uppercase();
    let ends_lowercase = bytes[end - 1].is_ascii_lowercase();
    before.is_none_or(|b| !b.is_ascii_alphabetic() || (starts_hump && b.is_ascii_lowercase()))
        && after
            .is_none_or(|b| !b.is_ascii_alphabetic() || (ends_lowercase && b.is_ascii_uppercase()))
}

/// Whether an exemption valid for `path` covers the match at `start..end` of `lower`.
fn is_exempt(path: &str, lower: &str, start: usize, end: usize) -> bool {
    EXEMPTIONS.iter().any(|(phrase, under)| {
        under.iter().any(|prefix| path.starts_with(prefix))
            && lower
                .match_indices(phrase)
                .any(|(at, _)| at <= start && end <= at + phrase.len())
    })
}

fn has_leak(path: &str, line: &str) -> bool {
    // ASCII lowercasing keeps byte offsets valid for `line`.
    let lower = line.to_ascii_lowercase();
    lower.match_indices(FORMER_NAME).any(|(start, _)| {
        let end = start + FORMER_NAME.len();
        is_word(line, start, end) && !is_exempt(path, &lower, start, end)
    })
}

/// Reports every line of `text` that names the former product. `path` is workspace-relative with
/// forward slashes.
fn scan_text(path: &str, text: &str) -> Vec<String> {
    if EXEMPT_FILES.contains(&path) {
        return Vec::new();
    }
    text.lines()
        .enumerate()
        .filter(|(_, line)| has_leak(path, line))
        .map(|(idx, line)| {
            let shown: String = line.trim().chars().take(MAX_SHOWN_CHARS).collect();
            format!("{path}:{}: former product name: {shown}", idx + 1)
        })
        .collect()
}

fn scan_dir(root: &Path, dir: &Path, scan: &mut Scan) -> Result<()> {
    let entries = fs::read_dir(dir).with_context(|| format!("cannot read {}", dir.display()))?;
    for entry in entries {
        let path = entry?.path();
        if path.is_dir() {
            if path.file_name().is_none_or(|name| name != "target") {
                scan_dir(root, &path, scan)?;
            }
            continue;
        }
        let extension = path.extension().and_then(|e| e.to_str());
        if extension.is_none_or(|e| !TEXT_EXTENSIONS.contains(&e)) {
            continue;
        }
        let bytes = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
        if bytes.contains(&0) {
            continue; // Binary despite its extension.
        }
        scan.files += 1;
        let relative = path.strip_prefix(root).unwrap_or(&path);
        let shown = relative.to_string_lossy().replace('\\', "/");
        let text = String::from_utf8_lossy(&bytes);
        scan.leaks.extend(scan_text(&shown, &text));
    }
    Ok(())
}

/// The `version` under `[workspace.package]` in a root `Cargo.toml`.
pub fn workspace_version(manifest: &str) -> Option<&str> {
    manifest
        .lines()
        .map(str::trim)
        .skip_while(|line| *line != "[workspace.package]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .find_map(|line| {
            let (key, value) = line.split_once('=')?;
            if key.trim() != "version" {
                return None;
            }
            let (version, _) = value.trim().strip_prefix('"')?.split_once('"')?;
            Some(version)
        })
}

fn is_numeric_identifier(id: &str) -> bool {
    !id.is_empty()
        && id.bytes().all(|b| b.is_ascii_digit())
        && (id.len() == 1 || !id.starts_with('0'))
}

fn is_build_identifier(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn is_prerelease_identifier(id: &str) -> bool {
    is_build_identifier(id)
        && (is_numeric_identifier(id) || id.bytes().any(|b| !b.is_ascii_digit()))
}

/// Whether `version` is a full SemVer 2.0 version.
fn is_semver(version: &str) -> bool {
    let (rest, build) = match version.split_once('+') {
        Some((rest, build)) => (rest, Some(build)),
        None => (version, None),
    };
    let (core, prerelease) = match rest.split_once('-') {
        Some((core, prerelease)) => (core, Some(prerelease)),
        None => (rest, None),
    };
    core.split('.').count() == 3
        && core.split('.').all(is_numeric_identifier)
        && prerelease.is_none_or(|p| p.split('.').all(is_prerelease_identifier))
        && build.is_none_or(|b| b.split('.').all(is_build_identifier))
}

fn check_root(root: &Path) -> Result<IdentityReport> {
    let manifest = fs::read_to_string(root.join("Cargo.toml")).context("cannot read Cargo.toml")?;
    let version = workspace_version(&manifest).context("no `[workspace.package]` version")?;

    let mut scan = Scan::default();
    for dir in SCANNED_DIRS {
        scan_dir(root, &root.join(dir), &mut scan)?;
    }

    let mut problems = scan.leaks;
    if !is_semver(version) {
        problems.push(format!("Cargo.toml: version `{version}` is not SemVer"));
    }
    if NAME != EXPECTED_NAME {
        problems.push(format!(
            "crates/fs-core/src/identity.rs: NAME is `{NAME}`, expected `{EXPECTED_NAME}`"
        ));
    }
    if !problems.is_empty() {
        bail!(
            "{} identity problem(s):\n  {}\n\
             Use the constants in fs_core::identity. If the name is someone else's identifier, \
             add a narrow exemption in xtask/src/identity.rs.",
            problems.len(),
            problems.join("\n  ")
        );
    }
    Ok(IdentityReport {
        version: version.to_owned(),
        files: scan.files,
    })
}

/// Checks the workspace in the current directory.
pub fn check_workspace() -> Result<IdentityReport> {
    check_root(Path::new("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    const UI: &str = "crates/fs-ui/src/about.rs";

    #[test]
    fn clean_text_passes() {
        let text = "let title = identity::NAME;\n// A handyman, a shandy.\n";
        assert!(scan_text(UI, text).is_empty());
    }

    #[test]
    fn a_stale_product_name_is_rejected_with_its_location() {
        let leaks = scan_text(UI, "let ok = 1;\r\n    label(\"Welcome to Handy\");\r\n");
        assert_eq!(leaks.len(), 1, "{leaks:?}");
        assert!(leaks[0].contains("about.rs:2:"), "{leaks:?}");
    }

    #[test]
    fn identifiers_built_from_the_name_are_rejected() {
        for line in [
            "env(\"HANDY_LOG\")",
            "struct HandyWindow;",
            "fn openHandy() {}",
            "let handy_dir = home.join(\".handy\");",
        ] {
            assert!(has_leak(UI, line), "{line}");
        }
    }

    #[test]
    fn documented_exemptions_pass() {
        for (path, line) in [
            ("apps/cli/Cargo.toml", "handy-keys.workspace = true"),
            (UI, "use handy_keys::HotkeyManager;"),
            (UI, "//! Forked from cjpais/Handy."),
            ("xtask/src/main.rs", "/// Check upstream Handy commits."),
            (
                "crates/fs-platform/src/hotkey.rs",
                "hotkey.to_handy_string()",
            ),
            (
                "crates/fs-core/src/identity.rs",
                "&[\"com.pais.handy\", \"Handy Portable Mode\"];",
            ),
            (
                "crates/fs-settings/src/migrate_v11.rs",
                "let legacy_handy = dir.join(\"com.pais.handy\");",
            ),
            (
                "crates/fs-platform/src/paths.rs",
                "fs::write(marker, \"Handy Portable Mode\")",
            ),
            ("xtask/src/upstream.rs", "println!(\"## Handy\");"),
        ] {
            assert!(scan_text(path, line).is_empty(), "{path}: {line}");
        }
    }

    #[test]
    fn exemptions_cover_neither_the_rest_of_the_line_nor_other_paths() {
        assert!(has_leak(UI, "handy_keys::init(\"Handy\")"));
        assert!(has_leak(UI, "label(\"Handy Portable Mode\")"));
        assert!(has_leak(UI, "id(\"com.pais.handy\")"));
        assert!(has_leak(
            "crates/fs-settings/src/migrate_v11.rs",
            "error(\"Handy could not migrate\")"
        ));
    }

    #[test]
    fn workspace_version_reads_only_the_package_table() {
        let manifest = "[workspace]\r\nversion = \"9.9.9\"\r\n\r\n[workspace.package]\r\n\
                        edition = \"2024\"\r\nversion = \"1.2.3\" # release\r\n";
        assert_eq!(workspace_version(manifest), Some("1.2.3"));
        assert_eq!(
            workspace_version("[workspace.package]\n[package]\nversion = \"1.0.0\""),
            None
        );
    }

    #[test]
    fn semver_validation() {
        for valid in ["0.12.0", "1.0.0-rc.1", "0.12.0-dev.4+sha.0a", "1.0.0+01"] {
            assert!(is_semver(valid), "{valid}");
        }
        for invalid in ["1.2", "01.2.3", "1.2.x", "1.2.3-", "1.2.3-01", "v1.2.3"] {
            assert!(!is_semver(invalid), "{invalid}");
        }
    }

    #[test]
    fn this_workspace_is_clean() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let report = check_root(&root).expect("workspace identity is clean");
        assert!(report.files > 0);
    }
}
