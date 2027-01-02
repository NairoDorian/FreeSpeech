//! Replacing the running install with a verified artifact.
//!
//! Every path returns once the replacement is under way; the caller then exits.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::UpdateError;

/// Windows `ERROR_ELEVATION_REQUIRED`.
const ELEVATION_REQUIRED: i32 = 740;

/// How much of the installer the user sees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InstallerUi {
    /// `/S`: nothing.
    #[default]
    Silent,
    /// `/P`: progress only, no questions. The v0.11.0 default.
    Passive,
}

/// The arguments for the NSIS installer, without `/D=`.
///
/// `/UPDATE` keeps shortcuts and settings, `/R` relaunches, and `/ARGS` (last)
/// passes the rest to the relaunched app. A portable install adds `/PORTABLE`
/// and must also get `/D=<dir>`: see [`run_windows_installer`].
#[must_use]
pub fn installer_args(ui: InstallerUi, portable: bool, relaunch: &[OsString]) -> Vec<OsString> {
    let mode = match ui {
        InstallerUi::Silent => "/S",
        InstallerUi::Passive => "/P",
    };
    let mut args: Vec<OsString> = vec![mode.into(), "/UPDATE".into()];
    if portable {
        args.push("/PORTABLE".into());
    }
    args.push("/R".into());
    if !relaunch.is_empty() {
        args.push("/ARGS".into());
        args.extend(relaunch.iter().cloned());
    }
    args
}

/// Adds NSIS's `/D=<dir>`. It must be the last argument and must not be quoted,
/// even with spaces in it, which only the raw Windows command line can express.
#[cfg(windows)]
fn append_install_dir(command: &mut Command, dir: &Path) {
    use std::os::windows::process::CommandExt as _;
    let mut raw = OsString::from("/D=");
    raw.push(dir);
    command.raw_arg(raw);
}

#[cfg(not(windows))]
fn append_install_dir(command: &mut Command, dir: &Path) {
    let mut arg = OsString::from("/D=");
    arg.push(dir);
    command.arg(arg);
}

/// Starts the NSIS installer. `portable_dir` is the directory of a portable
/// install; without `/D=` the installer would update the registered install
/// instead.
pub fn run_windows_installer(
    installer: &Path,
    ui: InstallerUi,
    portable_dir: Option<&Path>,
    relaunch: &[OsString],
) -> Result<(), UpdateError> {
    let mut command = Command::new(installer);
    command.args(installer_args(ui, portable_dir.is_some(), relaunch));
    if let Some(dir) = portable_dir {
        append_install_dir(&mut command, dir);
    }
    match command.spawn() {
        Ok(_) => Ok(()),
        // A per-machine installer needs UAC, which `CreateProcess` cannot raise.
        Err(e) if e.raw_os_error() == Some(ELEVATION_REQUIRED) => {
            Err(UpdateError::ElevationRequired(installer.to_owned()))
        }
        Err(e) => Err(e.into()),
    }
}

/// The `Name.app` directory containing `exe`, if it is inside one.
#[must_use]
pub fn app_bundle_root(exe: &Path) -> Option<PathBuf> {
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let bundle = contents.parent()?;
    (macos.file_name()? == "MacOS"
        && contents.file_name()? == "Contents"
        && bundle.extension()? == "app")
        .then(|| bundle.to_owned())
}

fn sibling(path: &Path, tag: &str) -> Result<PathBuf, UpdateError> {
    let mut name = path
        .file_name()
        .ok_or_else(|| UpdateError::Install(format!("no file name: {}", path.display())))?
        .to_owned();
    name.push(format!(".{tag}-{}", std::process::id()));
    Ok(path.with_file_name(name))
}

/// Moves `new` into the place of `current`, keeping a backup until it is in.
/// On failure `current` is restored.
pub fn swap_directory(new: &Path, current: &Path) -> Result<(), UpdateError> {
    let backup = sibling(current, "old")?;
    fs::rename(current, &backup)?;
    if let Err(error) = fs::rename(new, current) {
        if let Err(restore) = fs::rename(&backup, current) {
            return Err(UpdateError::Install(format!(
                "swap failed ({error}) and restore failed ({restore}); the previous version is at {}",
                backup.display()
            )));
        }
        return Err(error.into());
    }
    if let Err(error) = fs::remove_dir_all(&backup) {
        log::warn!("could not remove {}: {error}", backup.display());
    }
    Ok(())
}

/// Atomically replaces the file `target` with a copy of `source`, keeping the
/// target's permissions (the execute bit).
pub fn replace_file(source: &Path, target: &Path) -> Result<(), UpdateError> {
    let permissions = fs::metadata(target)?.permissions();
    // Staged beside the target: a rename is atomic only within one volume.
    let staged = sibling(target, "new")?;
    let outcome = fs::copy(source, &staged)
        .and_then(|_| fs::set_permissions(&staged, permissions))
        .and_then(|()| fs::rename(&staged, target));
    if outcome.is_err() {
        let _ = fs::remove_file(&staged);
    }
    outcome.map_err(Into::into)
}

/// Replaces the running AppImage and starts the new one.
///
/// The new process starts while this one is still running: the caller must
/// already have released its single-instance guard, or the new process hands
/// off to this one and quits.
pub fn install_appimage(
    artifact: &Path,
    appimage: &Path,
    relaunch: &[OsString],
) -> Result<(), UpdateError> {
    replace_file(artifact, appimage)?;
    Command::new(appimage).args(relaunch).spawn()?;
    Ok(())
}

/// The single `.app` directory directly inside `dir`.
fn extracted_bundle(dir: &Path) -> Result<PathBuf, UpdateError> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() && path.extension().is_some_and(|e| e == "app") {
            found.push(path);
        }
    }
    match found.as_slice() {
        [one] => Ok(one.clone()),
        _ => Err(UpdateError::Install(format!(
            "expected one .app in the archive, found {}",
            found.len()
        ))),
    }
}

/// Unpacks a verified `.app.tar.gz` with the system `tar`, swaps it in for the
/// running bundle and opens it. Fails without changing anything when the
/// bundle's folder is not writable.
///
/// As with [`install_appimage`], release the single-instance guard first.
pub fn install_app_bundle(
    archive: &Path,
    current_exe: &Path,
    relaunch: &[OsString],
) -> Result<(), UpdateError> {
    let bundle = app_bundle_root(current_exe)
        .ok_or_else(|| UpdateError::Install("not running from an .app bundle".into()))?;
    let staging = sibling(&bundle, "staging")?;
    fs::create_dir(&staging)?;

    let outcome = Command::new("/usr/bin/tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(&staging)
        .status()
        .map_err(UpdateError::from)
        .and_then(|status| {
            if status.success() {
                swap_directory(&extracted_bundle(&staging)?, &bundle)
            } else {
                Err(UpdateError::Install(format!("tar failed: {status}")))
            }
        });
    let _ = fs::remove_dir_all(&staging);
    outcome?;

    let mut open = Command::new("/usr/bin/open");
    open.arg("-n").arg(&bundle);
    if !relaunch.is_empty() {
        open.arg("--args").args(relaunch);
    }
    open.spawn()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;

    fn args(ui: InstallerUi, portable: bool, relaunch: &[&str]) -> Vec<String> {
        let relaunch: Vec<OsString> = relaunch.iter().map(OsString::from).collect();
        installer_args(ui, portable, &relaunch)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect()
    }

    #[test]
    fn installer_arguments() {
        assert_eq!(
            args(InstallerUi::Silent, false, &[]),
            ["/S", "/UPDATE", "/R"]
        );
        assert_eq!(
            args(InstallerUi::Passive, false, &[]),
            ["/P", "/UPDATE", "/R"]
        );
        assert_eq!(
            args(InstallerUi::Silent, true, &[]),
            ["/S", "/UPDATE", "/PORTABLE", "/R"]
        );
        assert_eq!(
            args(InstallerUi::Silent, false, &["--start-hidden"]),
            ["/S", "/UPDATE", "/R", "/ARGS", "--start-hidden"]
        );
    }

    #[test]
    fn bundle_root_is_found_only_inside_an_app() {
        let exe = Path::new("/Applications/Some.app/Contents/MacOS/some");
        assert_eq!(
            app_bundle_root(exe),
            Some(PathBuf::from("/Applications/Some.app"))
        );
        assert_eq!(app_bundle_root(Path::new("/usr/bin/some")), None);
        assert_eq!(app_bundle_root(Path::new("/x/Contents/MacOS/some")), None);
    }

    #[test]
    fn a_directory_is_swapped_and_restored_on_failure() {
        let dir = TempDir::new("swap");
        let current = dir.path().join("App.app");
        let new = dir.path().join("New.app");
        fs::create_dir(&current).unwrap();
        fs::write(current.join("v"), "old").unwrap();

        // `new` does not exist yet: the swap fails and `current` survives.
        assert!(swap_directory(&new, &current).is_err());
        assert_eq!(fs::read_to_string(current.join("v")).unwrap(), "old");

        fs::create_dir(&new).unwrap();
        fs::write(new.join("v"), "new").unwrap();
        swap_directory(&new, &current).unwrap();
        assert_eq!(fs::read_to_string(current.join("v")).unwrap(), "new");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_file_is_replaced_without_leftovers() {
        let dir = TempDir::new("replace");
        let source = dir.path().join("download");
        let target = dir.path().join("App.AppImage");
        fs::write(&source, "new").unwrap();
        fs::write(&target, "old").unwrap();
        replace_file(&source, &target).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "new");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn an_archive_must_hold_exactly_one_app() {
        let dir = TempDir::new("extract");
        assert!(extracted_bundle(dir.path()).is_err());
        fs::create_dir(dir.path().join("A.app")).unwrap();
        assert_eq!(
            extracted_bundle(dir.path()).unwrap(),
            dir.path().join("A.app")
        );
        fs::create_dir(dir.path().join("B.app")).unwrap();
        assert!(extracted_bundle(dir.path()).is_err());
    }
}
