//! Selective package targeting for `cargo xtask test`, `build`, and `gate`.
//!
//! Resolves explicit `-p` flags, curated [`CrateGroup`] presets (`core`, `headless`, `ui`,
//! `apps`, `all`), or `--changed` (modified git paths mapped to owning workspace crates plus
//! their transitive reverse-dependency closure via `cargo metadata`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::Deserialize;

/// Named workspace slices so developers and agents can iterate without linking GPUI or C++.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CrateGroup {
    /// Pure-Rust core crates (zero C++ `transcribe-cpp`, zero GPUI).
    Core,
    /// All non-GPUI crates (`core` + `fs-engine`, `fs-build-info`, `fs-update`, `freespeech-cli`, `xtask`).
    Headless,
    /// Desktop UI and OS-integration crates (`fs-platform`, `fs-ui`, `freespeech`, `freespeech-spike`).
    Ui,
    /// Application binaries only (`freespeech`, `freespeech-cli`, `freespeech-spike`).
    Apps,
    /// Entire workspace.
    All,
}

impl CrateGroup {
    /// Workspace crate names belonging to this group. `None` means the entire workspace.
    pub fn packages(self) -> Option<&'static [&'static str]> {
        match self {
            Self::Core => Some(&["fs-core", "fs-settings", "fs-store", "fs-audio", "fs-app"]),
            Self::Headless => Some(&[
                "fs-core",
                "fs-settings",
                "fs-store",
                "fs-audio",
                "fs-engine",
                "fs-app",
                "fs-build-info",
                "fs-update",
                "freespeech-cli",
                "xtask",
            ]),
            Self::Ui => Some(&["fs-platform", "fs-ui", "freespeech", "freespeech-spike"]),
            Self::Apps => Some(&["freespeech", "freespeech-cli", "freespeech-spike"]),
            Self::All => None,
        }
    }
}

/// Resolved package selection: either the whole workspace or an explicit sorted package list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    Workspace,
    Packages(Vec<String>),
}

impl Selection {
    /// Whether no packages were affected (e.g. `--changed` on a clean or docs-only working tree).
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Packages(pkgs) if pkgs.is_empty())
    }

    /// Whether any UI application carrying the `ui-test` feature is in this selection.
    pub fn ui_test_features(&self) -> Option<String> {
        match self {
            Self::Workspace => Some("freespeech/ui-test,freespeech-spike/ui-test".to_owned()),
            Self::Packages(pkgs) => {
                let mut feats = Vec::new();
                if pkgs.iter().any(|p| p == "freespeech") {
                    feats.push("freespeech/ui-test");
                }
                if pkgs.iter().any(|p| p == "freespeech-spike") {
                    feats.push("freespeech-spike/ui-test");
                }
                if pkgs.iter().any(|p| p == "fs-ui") && !feats.contains(&"freespeech/ui-test") {
                    feats.push("fs-ui/ui-test");
                }
                if feats.is_empty() {
                    None
                } else {
                    Some(feats.join(","))
                }
            }
        }
    }

    /// Human-readable label for step logs.
    pub fn describe(&self) -> String {
        match self {
            Self::Workspace => "workspace".to_owned(),
            Self::Packages(pkgs) if pkgs.is_empty() => "none".to_owned(),
            Self::Packages(pkgs) => pkgs.join(", "),
        }
    }
}

#[derive(Deserialize)]
struct CargoMetadata {
    workspace_root: PathBuf,
    packages: Vec<MetadataPackage>,
}

#[derive(Deserialize)]
struct MetadataPackage {
    name: String,
    manifest_path: PathBuf,
    dependencies: Vec<MetadataDep>,
}

#[derive(Deserialize)]
struct MetadataDep {
    name: String,
}

/// Resolves CLI selection flags (`-p`, `--group`, `--changed`) into a concrete [`Selection`].
pub fn resolve(
    pkgs: &[String],
    group: Option<CrateGroup>,
    changed: bool,
    base_ref: Option<&str>,
) -> Result<Selection> {
    if !pkgs.is_empty() || group.is_some() || changed {
        let mut selected = BTreeSet::new();
        for p in pkgs {
            selected.insert(p.clone());
        }
        if let Some(g) = group {
            match g.packages() {
                None => return Ok(Selection::Workspace),
                Some(list) => {
                    for p in list {
                        selected.insert((*p).to_owned());
                    }
                }
            }
        }
        if changed {
            match affected_packages(base_ref)? {
                Selection::Workspace => return Ok(Selection::Workspace),
                Selection::Packages(list) => {
                    for p in list {
                        selected.insert(p);
                    }
                }
            }
        }
        return Ok(Selection::Packages(selected.into_iter().collect()));
    }
    Ok(Selection::Workspace)
}

/// Computes workspace packages affected by uncommitted changes (and optionally changes since
/// `base_ref`), expanded to their transitive reverse-dependency closure.
pub fn affected_packages(base_ref: Option<&str>) -> Result<Selection> {
    let changed_paths = git_changed_paths(base_ref)?;
    if changed_paths.is_empty() {
        return Ok(Selection::Packages(Vec::new()));
    }

    let meta = load_workspace_metadata()?;
    Ok(compute_affected(&meta, &changed_paths))
}

fn load_workspace_metadata() -> Result<CargoMetadata> {
    let output = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()
        .context("cannot run `cargo metadata`")?;
    if !output.status.success() {
        bail!(
            "`cargo metadata` failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    serde_json::from_slice(&output.stdout).context("invalid `cargo metadata` JSON")
}

fn git_changed_paths(base_ref: Option<&str>) -> Result<Vec<String>> {
    let mut paths = BTreeSet::new();

    // Working tree (staged, unstaged, untracked).
    let status = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=all"])
        .output()
        .context("cannot run `git status`")?;
    if !status.status.success() {
        bail!(
            "`git status` failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );
    }
    for line in String::from_utf8_lossy(&status.stdout).lines() {
        if line.len() < 4 {
            continue;
        }
        let raw = line[3..].trim();
        // Handle renames (`old -> new`) by including both sides.
        if let Some((old, new)) = raw.split_once(" -> ") {
            paths.insert(normalize_rel(old));
            paths.insert(normalize_rel(new));
        } else {
            paths.insert(normalize_rel(raw));
        }
    }

    if let Some(base) = base_ref {
        let diff = Command::new("git")
            .args(["diff", "--name-only", base])
            .output()
            .with_context(|| format!("cannot run `git diff --name-only {base}`"))?;
        if !diff.status.success() {
            bail!(
                "`git diff --name-only {base}` failed: {}",
                String::from_utf8_lossy(&diff.stderr)
            );
        }
        for line in String::from_utf8_lossy(&diff.stdout).lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                paths.insert(normalize_rel(trimmed));
            }
        }
    }

    Ok(paths.into_iter().collect())
}

fn normalize_rel(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_owned()
}

fn is_workspace_wide_trigger(rel: &str) -> bool {
    matches!(rel, "Cargo.toml" | "Cargo.lock" | ".cargo/config.toml")
}

fn compute_affected(meta: &CargoMetadata, changed_paths: &[String]) -> Selection {
    if changed_paths.iter().any(|p| is_workspace_wide_trigger(p)) {
        return Selection::Workspace;
    }

    let root = normalize_path(&meta.workspace_root);
    let mut pkg_dirs: Vec<(String, String)> = Vec::new();
    let mut workspace_names: BTreeSet<String> = BTreeSet::new();
    let mut reverse_deps: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for pkg in &meta.packages {
        workspace_names.insert(pkg.name.clone());
        if let Some(dir) = pkg.manifest_path.parent() {
            let norm = normalize_path(dir);
            let rel = norm
                .strip_prefix(&root)
                .unwrap_or(&norm)
                .trim_start_matches('/')
                .to_owned();
            pkg_dirs.push((pkg.name.clone(), rel));
        }
    }

    for pkg in &meta.packages {
        for dep in &pkg.dependencies {
            if workspace_names.contains(&dep.name) {
                reverse_deps
                    .entry(dep.name.clone())
                    .or_default()
                    .push(pkg.name.clone());
            }
        }
    }

    // Longest directory prefix wins when nested.
    pkg_dirs.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

    let mut direct = BTreeSet::new();
    for path in changed_paths {
        for (name, dir) in &pkg_dirs {
            if dir.is_empty()
                || path == dir
                || path
                    .strip_prefix(dir.as_str())
                    .is_some_and(|rest| rest.starts_with('/'))
            {
                direct.insert(name.clone());
                break;
            }
        }
    }

    let closure = reverse_closure(&direct, &reverse_deps);
    Selection::Packages(closure.into_iter().collect())
}

fn normalize_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned()
}

fn reverse_closure(
    seeds: &BTreeSet<String>,
    reverse_deps: &BTreeMap<String, Vec<String>>,
) -> BTreeSet<String> {
    let mut visited = seeds.clone();
    let mut queue: VecDeque<String> = seeds.iter().cloned().collect();
    while let Some(pkg) = queue.pop_front() {
        if let Some(dependents) = reverse_deps.get(&pkg) {
            for dep in dependents {
                if visited.insert(dep.clone()) {
                    queue.push_back(dep.clone());
                }
            }
        }
    }
    visited
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> CargoMetadata {
        CargoMetadata {
            workspace_root: PathBuf::from("C:/repo"),
            packages: vec![
                MetadataPackage {
                    name: "fs-core".to_owned(),
                    manifest_path: PathBuf::from("C:/repo/crates/fs-core/Cargo.toml"),
                    dependencies: vec![],
                },
                MetadataPackage {
                    name: "fs-audio".to_owned(),
                    manifest_path: PathBuf::from("C:/repo/crates/fs-audio/Cargo.toml"),
                    dependencies: vec![MetadataDep {
                        name: "fs-core".to_owned(),
                    }],
                },
                MetadataPackage {
                    name: "fs-app".to_owned(),
                    manifest_path: PathBuf::from("C:/repo/crates/fs-app/Cargo.toml"),
                    dependencies: vec![
                        MetadataDep {
                            name: "fs-core".to_owned(),
                        },
                        MetadataDep {
                            name: "fs-audio".to_owned(),
                        },
                    ],
                },
                MetadataPackage {
                    name: "fs-ui".to_owned(),
                    manifest_path: PathBuf::from("C:/repo/crates/fs-ui/Cargo.toml"),
                    dependencies: vec![MetadataDep {
                        name: "fs-core".to_owned(),
                    }],
                },
                MetadataPackage {
                    name: "freespeech".to_owned(),
                    manifest_path: PathBuf::from("C:/repo/apps/freespeech/Cargo.toml"),
                    dependencies: vec![
                        MetadataDep {
                            name: "fs-app".to_owned(),
                        },
                        MetadataDep {
                            name: "fs-ui".to_owned(),
                        },
                    ],
                },
            ],
        }
    }

    #[test]
    fn leaf_edit_selects_only_that_crate_and_its_dependents() {
        let meta = sample_meta();
        let affected = compute_affected(&meta, &["crates/fs-audio/src/playback.rs".to_owned()]);
        assert_eq!(
            affected,
            Selection::Packages(vec![
                "freespeech".to_owned(),
                "fs-app".to_owned(),
                "fs-audio".to_owned(),
            ])
        );
    }

    #[test]
    fn root_manifest_change_triggers_full_workspace() {
        let meta = sample_meta();
        assert_eq!(
            compute_affected(&meta, &["Cargo.toml".to_owned()]),
            Selection::Workspace
        );
        assert_eq!(
            compute_affected(&meta, &[".cargo/config.toml".to_owned()]),
            Selection::Workspace
        );
    }

    #[test]
    fn unrelated_docs_edit_selects_no_crates() {
        let meta = sample_meta();
        let affected = compute_affected(&meta, &["docs/HANDOFF.md".to_owned()]);
        assert!(affected.is_empty());
    }

    #[test]
    fn groups_keep_gpui_out_of_core_and_headless() {
        for group in [CrateGroup::Core, CrateGroup::Headless] {
            let pkgs = group.packages().expect("concrete package list");
            assert!(!pkgs.contains(&"fs-ui"));
            assert!(!pkgs.contains(&"freespeech"));
            assert!(!pkgs.contains(&"freespeech-spike"));
        }
    }
}
