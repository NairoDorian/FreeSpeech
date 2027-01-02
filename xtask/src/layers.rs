//! Machine-enforced 7-layer workspace DAG and boundary checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// The 7 layers (L0..=L6), strictly bottom-up.
pub const LAYERS: &[&[&str]] = &[
    // L0: base types, errors, traits, logging, redaction
    &["fs-core"],
    // L1: sole OS cfg home
    &["fs-platform"],
    // L2: config, build info, updater
    &["fs-settings", "fs-build-info", "fs-update"],
    // L3: pure-Rust audio DSP & SQLite/FTS5 store
    &["fs-audio", "fs-store"],
    // L4: engine wrapper & headless application coordinator
    &["fs-engine", "fs-app"],
    // L5: sole GPUI crate
    &["fs-ui"],
    // L6: applications
    &["freespeech", "freespeech-cli", "freespeech-spike"],
];

/// Crates only L6 apps may depend on.
pub const APP_ONLY: &[&str] = &["fs-build-info", "fs-update"];

/// Crates forbidden in headless workspace crates (L0..=L4 and `freespeech-cli`).
pub const HEADLESS_FORBIDDEN: &[&str] = &["gpui-kit", "fs-ui"];

/// Workspace crates that must remain headless.
pub const HEADLESS_CRATES: &[&str] = &[
    "fs-core",
    "fs-platform",
    "fs-settings",
    "fs-build-info",
    "fs-update",
    "fs-audio",
    "fs-store",
    "fs-engine",
    "fs-app",
    "freespeech-cli",
];

/// Sole crates permitted to depend directly on `transcribe-cpp`.
pub const ENGINE_ISOLATED: &[&str] = &["fs-engine", "freespeech-spike"];

/// Path prefixes allowed to contain OS-specific `cfg(...)` predicates.
pub const OS_HOMES: &[&str] = &["crates/fs-platform/", "apps/"];

/// Directories scanned for OS-specific `cfg(...)` predicates.
const SCANNED_DIRS: &[&str] = &["crates", "apps"];

/// One workspace crate and its normal/build dependencies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub name: String,
    /// Normal and build dependencies (workspace and external).
    pub deps: Vec<String>,
}

/// Summary returned by [`check_workspace`].
#[derive(Debug, Default)]
pub struct LayerReport {
    pub crates: usize,
    pub files: usize,
    pub warnings: Vec<String>,
}

fn layer_of(name: &str) -> Option<usize> {
    LAYERS.iter().position(|layer| layer.contains(&name))
}

/// Extract workspace packages (excluding `xtask`) and their non-dev dependencies.
pub fn workspace_packages(metadata: &Value) -> Result<Vec<Package>> {
    let packages = metadata["packages"]
        .as_array()
        .context("cargo metadata has no `packages` array")?;
    let mut out = Vec::new();
    for pkg in packages {
        let name = pkg["name"]
            .as_str()
            .context("cargo metadata package missing `name`")?;
        if name == "xtask" {
            continue;
        }
        let mut deps: Vec<String> = pkg["dependencies"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|d| d["kind"].as_str() != Some("dev"))
            .filter_map(|d| d["name"].as_str().map(str::to_owned))
            .collect();
        deps.sort();
        deps.dedup();
        out.push(Package {
            name: name.to_owned(),
            deps,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn is_headless_forbidden_dep(dep: &str) -> bool {
    HEADLESS_FORBIDDEN.contains(&dep)
        || dep == "gpui"
        || dep.starts_with("gpui-")
        || dep.starts_with("gpui_")
}

fn is_engine_isolated_dep(dep: &str) -> bool {
    dep == "transcribe-cpp" || dep.starts_with("transcribe-cpp-")
}

/// Check downward-only layer edges, unplaced crates, `APP_ONLY`, `HEADLESS_FORBIDDEN`,
/// `ENGINE_ISOLATED`, and dependency cycles.
pub fn check_packages(packages: &[Package]) -> Vec<String> {
    let top = LAYERS.len() - 1;
    let workspace_names: BTreeSet<&str> = packages.iter().map(|p| p.name.as_str()).collect();
    let mut problems = Vec::new();

    for pkg in packages {
        let Some(own) = layer_of(&pkg.name) else {
            problems.push(format!(
                "`{}` is on no layer: place it in LAYERS (xtask/src/layers.rs)",
                pkg.name
            ));
            continue;
        };

        for dep in &pkg.deps {
            if HEADLESS_CRATES.contains(&pkg.name.as_str()) && is_headless_forbidden_dep(dep) {
                problems.push(format!(
                    "`{}` is headless and must not depend on `{dep}`",
                    pkg.name
                ));
            }
            if is_engine_isolated_dep(dep) && !ENGINE_ISOLATED.contains(&pkg.name.as_str()) {
                problems.push(format!(
                    "`{}` depends on `{dep}`, which is isolated to: {}",
                    pkg.name,
                    ENGINE_ISOLATED.join(", ")
                ));
            }
            if !workspace_names.contains(dep.as_str()) {
                continue;
            }
            if let Some(theirs) = layer_of(dep) {
                if theirs >= own {
                    problems.push(format!(
                        "`{}` (L{own}) depends on `{dep}` (L{theirs}): dependencies must point strictly down",
                        pkg.name
                    ));
                } else if APP_ONLY.contains(&dep.as_str()) && own != top {
                    problems.push(format!(
                        "`{}` (L{own}) depends on `{dep}`, which is APP_ONLY (L{top})",
                        pkg.name
                    ));
                }
            }
        }
    }

    problems.extend(check_cycles(packages, &workspace_names));
    problems
}

/// Detect any cycle in the workspace dependency graph via 3-color DFS.
pub fn check_cycles(packages: &[Package], workspace_names: &BTreeSet<&str>) -> Vec<String> {
    let graph: BTreeMap<&str, Vec<&str>> = packages
        .iter()
        .map(|p| {
            let edges = p
                .deps
                .iter()
                .map(String::as_str)
                .filter(|d| workspace_names.contains(d))
                .collect();
            (p.name.as_str(), edges)
        })
        .collect();

    let mut state: BTreeMap<&str, u8> = BTreeMap::new(); // 0=unvisited, 1=visiting, 2=done
    let mut stack = Vec::new();
    let mut cycles = Vec::new();

    for pkg in packages {
        if state.get(pkg.name.as_str()).copied().unwrap_or(0) == 0 {
            dfs_cycle(&pkg.name, &graph, &mut state, &mut stack, &mut cycles);
        }
    }
    cycles
}

fn dfs_cycle<'a>(
    node: &'a str,
    graph: &BTreeMap<&'a str, Vec<&'a str>>,
    state: &mut BTreeMap<&'a str, u8>,
    stack: &mut Vec<&'a str>,
    cycles: &mut Vec<String>,
) {
    state.insert(node, 1);
    stack.push(node);
    if let Some(edges) = graph.get(node) {
        for &next in edges {
            match state.get(next).copied().unwrap_or(0) {
                0 => dfs_cycle(next, graph, state, stack, cycles),
                1 => {
                    if let Some(pos) = stack.iter().position(|&n| n == next) {
                        let mut ring = stack[pos..].join(" -> ");
                        let _ = write!(ring, " -> {next}");
                        cycles.push(format!("dependency cycle detected: {ring}"));
                    }
                }
                _ => {}
            }
        }
    }
    stack.pop();
    state.insert(node, 2);
}

/// Return the OS predicate a code line's `cfg` names, if any.
pub fn os_cfg(line: &str) -> Option<&'static str> {
    let code = line.trim_start();
    if code.starts_with("//") {
        return None;
    }
    for key in ["target_os", "target_family", "target_vendor"] {
        if code.contains(key) {
            return Some(key);
        }
    }
    if code.contains("cfg") {
        for key in ["windows", "unix"] {
            let bare = code.match_indices(key).any(|(i, _)| {
                let before = code[..i].chars().next_back();
                let after = code[i + key.len()..].chars().next();
                !before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '"')
                    && !after.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == ':')
            });
            if bare {
                return Some(key);
            }
        }
    }
    None
}

fn is_in_os_home(path: &str) -> bool {
    OS_HOMES.iter().any(|home| path.starts_with(home))
}

fn scan_os_code(dir: &Path, files: &mut usize, warnings: &mut Vec<String>) -> Result<()> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries {
        let path = entry
            .with_context(|| format!("cannot read dir {}", dir.display()))?
            .path();
        let shown = path.to_string_lossy().replace('\\', "/");
        if path.is_dir() {
            if !shown.ends_with("/target") {
                scan_os_code(&path, files, warnings)?;
            }
            continue;
        }
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        *files += 1;
        if is_in_os_home(&shown) {
            continue;
        }
        let text =
            fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
        for (idx, line) in text.lines().enumerate() {
            if let Some(key) = os_cfg(line) {
                warnings.push(format!(
                    "{shown}:{}: `{key}` outside OS_HOMES ({})",
                    idx + 1,
                    OS_HOMES.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Run all layer checks against the current workspace via `cargo metadata`.
pub fn check_workspace() -> Result<LayerReport> {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps", "--locked"])
        .output()
        .context("cannot run `cargo metadata`")?;
    if !output.status.success() {
        bail!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let metadata: Value =
        serde_json::from_slice(&output.stdout).context("cargo metadata output is not JSON")?;
    let packages = workspace_packages(&metadata)?;
    let problems = check_packages(&packages);

    let mut report = LayerReport {
        crates: packages.len(),
        ..LayerReport::default()
    };
    for dir in SCANNED_DIRS {
        scan_os_code(Path::new(dir), &mut report.files, &mut report.warnings)?;
    }

    if !problems.is_empty() {
        let mut msg = format!("{} layering violation(s):", problems.len());
        for p in &problems {
            let _ = write!(msg, "\n  {p}");
        }
        bail!("{msg}");
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{Package, check_cycles, check_packages, os_cfg};

    fn pkg(name: &str, deps: &[&str]) -> Package {
        Package {
            name: name.to_owned(),
            deps: deps.iter().map(|d| (*d).to_owned()).collect(),
        }
    }

    #[test]
    fn valid_downward_dag_passes() {
        let graph = [
            pkg("fs-core", &[]),
            pkg("fs-platform", &["fs-core"]),
            pkg("fs-settings", &["fs-core", "fs-platform"]),
            pkg("fs-build-info", &["fs-core"]),
            pkg("fs-update", &["fs-core"]),
            pkg("fs-audio", &["fs-core", "fs-platform"]),
            pkg("fs-store", &["fs-core", "fs-settings"]),
            pkg("fs-engine", &["fs-core", "fs-audio", "transcribe-cpp"]),
            pkg(
                "fs-app",
                &["fs-core", "fs-settings", "fs-audio", "fs-store"],
            ),
            pkg("fs-ui", &["fs-core", "fs-app", "gpui-kit"]),
            pkg(
                "freespeech",
                &["fs-ui", "fs-build-info", "fs-update", "gpui-kit"],
            ),
            pkg("freespeech-cli", &["fs-app", "fs-build-info"]),
            pkg(
                "freespeech-spike",
                &["fs-platform", "transcribe-cpp", "gpui-kit"],
            ),
        ];
        assert!(check_packages(&graph).is_empty());
    }

    #[test]
    fn upward_and_sideways_edges_fail() {
        let upward = check_packages(&[pkg("fs-core", &["fs-app"]), pkg("fs-app", &[])]);
        assert!(
            upward.iter().any(|p| p.contains("strictly down")),
            "{upward:?}"
        );

        let sideways = check_packages(&[pkg("fs-audio", &["fs-store"]), pkg("fs-store", &[])]);
        assert!(
            sideways.iter().any(|p| p.contains("strictly down")),
            "{sideways:?}"
        );
    }

    #[test]
    fn cycle_is_detected() {
        let graph = [
            pkg("fs-audio", &["fs-store"]),
            pkg("fs-store", &["fs-audio"]),
        ];
        let names: BTreeSet<&str> = graph.iter().map(|p| p.name.as_str()).collect();
        let cycles = check_cycles(&graph, &names);
        assert_eq!(cycles.len(), 1, "{cycles:?}");
        assert!(cycles[0].contains("cycle"), "{cycles:?}");
    }

    #[test]
    fn headless_forbidden_rejects_gpui_and_fs_ui() {
        let problems = check_packages(&[
            pkg("fs-app", &["gpui-kit", "fs-ui"]),
            pkg("fs-ui", &[]),
            pkg("freespeech-cli", &["fs-ui"]),
        ]);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("fs-app") && p.contains("gpui-kit")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("fs-app") && p.contains("fs-ui")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("freespeech-cli") && p.contains("fs-ui")),
            "{problems:?}"
        );
    }

    #[test]
    fn app_only_and_engine_isolated_are_enforced() {
        let problems = check_packages(&[
            pkg("fs-app", &["fs-build-info", "transcribe-cpp"]),
            pkg("fs-build-info", &[]),
        ]);
        assert!(
            problems.iter().any(|p| p.contains("APP_ONLY")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("transcribe-cpp")),
            "{problems:?}"
        );
    }

    #[test]
    fn unplaced_crate_fails() {
        let problems = check_packages(&[pkg("fs-mystery", &[])]);
        assert!(
            problems.iter().any(|p| p.contains("on no layer")),
            "{problems:?}"
        );
    }

    #[test]
    fn os_cfg_detects_predicates_and_ignores_comments_or_quoted_values() {
        assert_eq!(os_cfg("#[cfg(windows)]"), Some("windows"));
        assert_eq!(os_cfg("#[cfg(target_os = \"macos\")]"), Some("target_os"));
        assert_eq!(os_cfg("// #[cfg(windows)]"), None);
        assert_eq!(os_cfg("#![windows_subsystem = \"windows\"]"), None);
    }
}
