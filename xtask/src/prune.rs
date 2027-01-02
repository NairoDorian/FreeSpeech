//! `cargo xtask prune [--dry-run]` — remove stale artifacts from `target/`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Result;

const INCREMENTAL_KEEP: usize = 3;

fn size_of(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    fs::read_dir(path).map_or(0, |entries| {
        entries.flatten().map(|e| size_of(&e.path())).sum()
    })
}

fn human(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut val = bytes as f64;
    let mut unit = 0;
    while val >= 1024.0 && unit + 1 < UNITS.len() {
        val /= 1024.0;
        unit += 1;
    }
    format!("{val:.1} {}", UNITS[unit])
}

fn remove_path(path: &Path, dry_run: bool, freed: &mut u64, count: &mut usize) {
    let bytes = size_of(path);
    if dry_run {
        println!("  would remove {} ({})", path.display(), human(bytes));
        *freed += bytes;
        *count += 1;
        return;
    }
    let result = if path.is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    if result.is_ok() {
        *freed += bytes;
        *count += 1;
    }
}

fn prune_incremental(dir: &Path, dry_run: bool, freed: &mut u64, count: &mut usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut by_crate: BTreeMap<String, Vec<(SystemTime, PathBuf)>> = BTreeMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((krate, _)) = name.split_once('-') else {
            continue;
        };
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        by_crate
            .entry(krate.to_owned())
            .or_default()
            .push((modified, path));
    }
    for mut caches in by_crate.into_values() {
        caches.sort_by_key(|(m, _)| std::cmp::Reverse(*m));
        for (_, path) in caches.into_iter().skip(INCREMENTAL_KEEP) {
            remove_path(&path, dry_run, freed, count);
        }
    }
}

pub fn run(dry_run: bool) -> Result<()> {
    let target = Path::new("target");
    if !target.is_dir() {
        println!("prune: target/ does not exist; nothing to do");
        return Ok(());
    }

    let mut freed = 0_u64;
    let mut count = 0_usize;

    if let Ok(profiles) = fs::read_dir(target) {
        for entry in profiles.flatten() {
            let profile = entry.path();
            if !profile.is_dir() {
                continue;
            }
            prune_incremental(
                &profile.join("incremental"),
                dry_run,
                &mut freed,
                &mut count,
            );

            // Clean old waiting watcher executables left behind by `xtask-pipeline`.
            if let Ok(files) = fs::read_dir(&profile) {
                for file in files.flatten() {
                    let name = file.file_name().to_string_lossy().into_owned();
                    if name.starts_with("xtask-pipeline.") && name.ends_with(".waiting.exe") {
                        remove_path(&file.path(), dry_run, &mut freed, &mut count);
                    }
                }
            }
        }
    }

    let verb = if dry_run { "would free" } else { "freed" };
    println!("prune: {verb} {} across {count} item(s)", human(freed));
    Ok(())
}
