//! Self-updater, wire-compatible with the releases v0.11.0 installs from.
//!
//! [`UpdateChecker::check_for_update`] → [`UpdateChecker::download_and_verify`]
//! → [`UpdateChecker::install_and_restart`], then the app exits.
//!
//! All calls block; run them off the UI thread. The app owns two guards this
//! crate cannot: one update operation at a time, and no install while a
//! recording is running (check before downloading and again before installing).
//! It must also release its single-instance guard before installing: see
//! [`UpdateChecker::install_and_restart`].

#![forbid(unsafe_code)]

pub mod download;
pub mod handoff;
pub mod manifest;
pub mod verify;

#[cfg(test)]
mod test_support;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use fs_core::identity;

pub use download::{Progress, VerifiedArtifact};
pub use handoff::InstallerUi;
pub use manifest::{Bundle, Channel, Decision, Manifest, RunningBuild, Target};
pub use semver::Version;
pub use verify::{PUBLIC_KEY, TrustedComment};

/// Suffix of the environment flag that turns the updater off, for packagers
/// whose install is immutable.
const DISABLE_FLAG: &str = "DISABLE_UPDATER";

/// Why an update operation failed.
#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    /// Turned off by the environment.
    #[error("updates are disabled by system configuration ({0})")]
    Disabled(String),
    /// A local build never replaces itself.
    #[error("development builds do not self-update")]
    DevBuild,
    /// This packaging cannot be replaced by the updater.
    #[error("this installation cannot update itself; download the new version")]
    Unsupported,
    /// The release has nothing for this platform.
    #[error("the release has no download for {0}")]
    NoArtifact(String),
    /// The manifest is unusable.
    #[error("bad update manifest: {0}")]
    Manifest(String),
    /// Neither HTTPS nor loopback.
    #[error("refusing an insecure update URL: {0}")]
    InsecureUrl(String),
    /// HTTP error status.
    #[error("the update server answered {0}")]
    Status(u16),
    /// Transport failure.
    #[error("update download failed: {0}")]
    Network(String),
    /// No bytes for too long.
    #[error("the update server stopped responding")]
    Stalled,
    /// Cancelled by the caller.
    #[error("update cancelled")]
    Cancelled,
    /// The file is not what the release key signed.
    #[error("update signature rejected: {0}")]
    Signature(String),
    /// The installer needs administrator rights.
    #[error("the installer needs administrator rights; run it yourself: {}", .0.display())]
    ElevationRequired(PathBuf),
    /// Replacing the install failed.
    #[error("could not install the update: {0}")]
    Install(String),
    /// File system failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Whether `<PREFIX>DISABLE_UPDATER` is set. Former-name spellings are not read.
#[must_use]
pub fn disabled_by_environment() -> bool {
    std::env::var(identity::env_var(DISABLE_FLAG)).is_ok_and(|v| is_truthy(&v))
}

fn is_truthy(value: &str) -> bool {
    !matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "no" | "off"
    )
}

/// The install being updated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installation {
    /// The running executable.
    pub exe: PathBuf,
    /// Its packaging.
    pub bundle: Bundle,
    /// `exe`'s directory when the install is portable.
    pub portable_dir: Option<PathBuf>,
    /// The AppImage file, under AppImage.
    pub appimage: Option<PathBuf>,
}

impl Installation {
    /// Describes the running process.
    pub fn detect() -> Result<Self, UpdateError> {
        let exe = std::env::current_exe()?;
        let appimage = std::env::var_os("APPIMAGE")
            .map(PathBuf::from)
            .filter(|p| p.is_file());
        let bundle = Bundle::detect(std::env::consts::OS, &exe, appimage.is_some());
        let portable_dir = exe
            .parent()
            .filter(|dir| manifest::is_portable_install(dir))
            .map(Path::to_owned);
        Ok(Self {
            exe,
            bundle,
            portable_dir,
            appimage,
        })
    }

    /// The manifest target for this install. `gpu_flavor` is the build's.
    #[must_use]
    pub fn target(&self, gpu_flavor: &str) -> Target {
        Target::new(std::env::consts::OS, std::env::consts::ARCH, self.bundle)
            .with_flavor(gpu_flavor)
    }
}

/// Everything a check needs.
#[derive(Clone, Debug)]
pub struct UpdaterConfig {
    /// The running build.
    pub running: RunningBuild,
    /// The channel to follow.
    pub channel: Channel,
    /// The install to replace.
    pub installation: Installation,
    /// Platform to look up.
    pub target: Target,
    /// Base64-wrapped minisign key; [`PUBLIC_KEY`] outside tests.
    pub public_key: String,
    /// Replaces the channel's manifest URL, for the upgrade rehearsal.
    pub manifest_url: Option<String>,
}

/// An offered release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    /// Offered version.
    pub version: Version,
    /// Release notes, if any.
    pub notes: Option<String>,
    /// Publish time as written in the manifest.
    pub pub_date: Option<String>,
    /// Commit of a rolling build.
    pub commit: Option<String>,
    /// Channel it came from.
    pub channel: Channel,
    /// Page to send the user to when it cannot be installed.
    pub release_url: String,
    /// Matched platform key and its artifact; `None` if the release has none.
    pub artifact: Option<(String, manifest::PlatformEntry)>,
}

/// Answer to a check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckOutcome {
    /// Nothing newer.
    UpToDate,
    /// The running build is newer than the channel.
    Ahead(Version),
    /// A release to offer.
    Available(Box<Update>),
    /// A local build looking at a channel; do not offer to install.
    DevBuild(Box<Update>),
}

/// Turns a manifest into an outcome. Pure.
pub fn evaluate(config: &UpdaterConfig, manifest: &Manifest) -> Result<CheckOutcome, UpdateError> {
    let version = manifest.semver()?;
    let decision = manifest::decide(
        &config.running,
        config.channel,
        &version,
        manifest.pub_unix(),
    );
    if !config.running.dev_build {
        match decision {
            Decision::UpToDate => return Ok(CheckOutcome::UpToDate),
            Decision::Ahead => return Ok(CheckOutcome::Ahead(version)),
            Decision::Available => {}
        }
    }
    let update = Box::new(Update {
        commit: manifest::commit_from_build(version.build.as_str()).map(str::to_owned),
        version,
        notes: manifest
            .notes
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        pub_date: manifest.pub_date.clone(),
        channel: config.channel,
        release_url: config.channel.release_url(),
        artifact: manifest
            .resolve(&config.target)
            .map(|(key, entry)| (key, entry.clone())),
    });
    Ok(if config.running.dev_build {
        CheckOutcome::DevBuild(update)
    } else {
        CheckOutcome::Available(update)
    })
}

/// What every download directory's name starts with; `<pid>-<nanos>` follows.
fn download_dir_prefix() -> String {
    format!("{}-update-", identity::SLUG)
}

/// Removes the download directories earlier updates left in `root`. Best
/// effort: one still in use stays for a later update.
fn remove_old_download_dirs(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let prefix = download_dir_prefix();
    let is_number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    for entry in entries.flatten() {
        let ours = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix(&prefix))
            .and_then(|rest| rest.split_once('-'))
            .is_some_and(|(pid, nanos)| is_number(pid) && is_number(nanos));
        // `file_type` does not follow links, so a planted link is left alone.
        if !ours || !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        if let Err(error) = fs::remove_dir_all(entry.path()) {
            log::debug!("could not remove {}: {error}", entry.path().display());
        }
    }
}

/// A directory only this download uses.
fn fresh_download_dir() -> Result<PathBuf, UpdateError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "{}{}-{nanos}",
        download_dir_prefix(),
        std::process::id()
    ));
    // `create_dir` fails if it already exists, so nothing is adopted.
    fs::create_dir(&dir)?;
    Ok(dir)
}

/// Refuses an artifact signed as another version than the one offered, so a
/// tampered manifest cannot present an older, validly signed installer as an
/// upgrade. A rolling manifest adds `-<channel>.<n>+sha.<commit>` to the
/// version its bundle is signed with, so only `X.Y.Z` is compared there. A
/// signature without `version:` is accepted.
fn check_signed_version(
    comment: &TrustedComment,
    offered: &Version,
    channel: Channel,
) -> Result<(), UpdateError> {
    let Some(text) = comment.version.as_deref() else {
        return Ok(());
    };
    let matches = Version::parse(text.strip_prefix('v').unwrap_or(text)).is_ok_and(|signed| {
        if channel.is_rolling() {
            (signed.major, signed.minor, signed.patch)
                == (offered.major, offered.minor, offered.patch)
        } else {
            signed == *offered
        }
    });
    if matches {
        Ok(())
    } else {
        Err(UpdateError::Signature(format!(
            "signed as version `{text}`, offered as {offered}"
        )))
    }
}

/// Checks, downloads and installs releases.
#[derive(Clone, Debug)]
pub struct UpdateChecker {
    config: UpdaterConfig,
    disabled: bool,
}

impl UpdateChecker {
    /// Reads the disable flag once.
    #[must_use]
    pub fn new(config: UpdaterConfig) -> Self {
        Self {
            config,
            disabled: disabled_by_environment(),
        }
    }

    /// The configuration in use.
    #[must_use]
    pub fn config(&self) -> &UpdaterConfig {
        &self.config
    }

    fn ensure_enabled(&self) -> Result<(), UpdateError> {
        if self.disabled {
            Err(UpdateError::Disabled(identity::env_var(DISABLE_FLAG)))
        } else {
            Ok(())
        }
    }

    fn ensure_installable(&self) -> Result<(), UpdateError> {
        self.ensure_enabled()?;
        if self.config.running.dev_build {
            Err(UpdateError::DevBuild)
        } else if !self.config.installation.bundle.self_installable() {
            Err(UpdateError::Unsupported)
        } else {
            Ok(())
        }
    }

    /// Fetches the channel's manifest and compares it with the running build.
    pub fn check_for_update(&self, cancel: &AtomicBool) -> Result<CheckOutcome, UpdateError> {
        self.ensure_enabled()?;
        let url = self
            .config
            .manifest_url
            .clone()
            .unwrap_or_else(|| self.config.channel.manifest_url());
        let manifest =
            download::fetch_manifest(&url, &self.config.running.version.to_string(), cancel)?;
        evaluate(&self.config, &manifest)
    }

    /// Downloads the update's artifact into a new temporary directory and
    /// verifies its signature and signed version. Directories left by earlier
    /// downloads are removed first, so an artifact from an earlier call is no
    /// longer usable.
    pub fn download_and_verify(
        &self,
        update: &Update,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<VerifiedArtifact, UpdateError> {
        self.ensure_installable()?;
        let (_, entry) = update.artifact.as_ref().ok_or_else(|| {
            UpdateError::NoArtifact(self.config.target.candidate_keys().join(", "))
        })?;
        remove_old_download_dirs(&std::env::temp_dir());
        let dir = fresh_download_dir()?;
        let result = download::download_artifact(
            entry,
            &dir,
            &self.config.public_key,
            &self.config.running.version.to_string(),
            cancel,
            progress,
        )
        .and_then(|artifact| {
            match check_signed_version(&artifact.comment, &update.version, update.channel) {
                Ok(()) => Ok(artifact),
                Err(error) => {
                    let _ = fs::remove_file(&artifact.path);
                    Err(error)
                }
            }
        });
        if result.is_err() {
            let _ = fs::remove_dir(&dir);
        }
        result
    }

    /// Verifies the file once more and hands it to the platform installer,
    /// which relaunches the app with `relaunch`. **Exit right after `Ok`.**
    ///
    /// **Release the single-instance guard before calling this.** On macOS and
    /// Linux the new process starts before this one exits; if it finds the
    /// guard held it hands off to this process and quits, leaving nothing
    /// running. Take the guard again if this returns an error.
    pub fn install_and_restart(
        &self,
        artifact: &VerifiedArtifact,
        ui: InstallerUi,
        relaunch: &[OsString],
    ) -> Result<(), UpdateError> {
        self.ensure_installable()?;
        artifact.reverify(&self.config.public_key)?;
        let installation = &self.config.installation;
        match installation.bundle {
            Bundle::Nsis => handoff::run_windows_installer(
                &artifact.path,
                ui,
                installation.portable_dir.as_deref(),
                relaunch,
            ),
            Bundle::App => handoff::install_app_bundle(&artifact.path, &installation.exe, relaunch),
            Bundle::AppImage => {
                let appimage = installation
                    .appimage
                    .as_deref()
                    .ok_or(UpdateError::Unsupported)?;
                handoff::install_appimage(&artifact.path, appimage, relaunch)
            }
            Bundle::Deb | Bundle::Rpm | Bundle::Unknown => Err(UpdateError::Unsupported),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::PlatformEntry;
    use crate::test_support::{Signer, TempDir};

    /// The authenticated comment of a signature that names `version`.
    fn signed_as(version: &str) -> TrustedComment {
        let signer = Signer::new();
        let comment = format!("timestamp:1\tfile:setup.exe\tversion:{version}");
        let signature = signer.sign(b"installer", &comment);
        verify::verify(b"installer", &signature, &signer.public_key).unwrap()
    }

    #[test]
    fn a_stable_artifact_must_be_signed_as_the_offered_version() {
        let offered = Version::new(0, 12, 0);
        let check =
            |comment: &TrustedComment| check_signed_version(comment, &offered, Channel::Stable);
        assert!(check(&signed_as("0.12.0")).is_ok());
        for other in ["0.10.1", "0.13.0", "0.12.0-rc.1", "junk"] {
            assert!(
                matches!(check(&signed_as(other)), Err(UpdateError::Signature(_))),
                "{other}"
            );
        }
        // Signatures from older signers carry no version.
        assert!(check(&TrustedComment::parse("timestamp:1\tfile:setup.exe")).is_ok());
    }

    #[test]
    fn a_rolling_artifact_is_compared_on_major_minor_patch() {
        let offered = Version::parse("0.12.0-dev.43+sha.999999999").unwrap();
        let check = |version| check_signed_version(&signed_as(version), &offered, Channel::Dev);
        assert!(check("0.12.0").is_ok());
        assert!(check("0.12.0-dev.43+sha.999999999").is_ok());
        for other in ["0.11.0", "0.12.1", "1.12.0"] {
            assert!(
                matches!(check(other), Err(UpdateError::Signature(_))),
                "{other}"
            );
        }
    }

    #[test]
    fn only_old_download_directories_are_removed() {
        let root = TempDir::new("cleanup");
        let prefix = download_dir_prefix();
        let old = root.path().join(format!("{prefix}12-34"));
        fs::create_dir(&old).unwrap();
        fs::write(old.join("setup.exe"), "x").unwrap();
        let kept = [format!("{prefix}notes"), "other-update-1-2".to_owned()];
        for name in &kept {
            fs::create_dir(root.path().join(name)).unwrap();
        }

        remove_old_download_dirs(root.path());

        assert!(!old.exists());
        for name in &kept {
            assert!(root.path().join(name).is_dir(), "{name}");
        }
    }

    fn config(channel: &str, dev_build: bool, bundle: Bundle) -> UpdaterConfig {
        UpdaterConfig {
            running: RunningBuild {
                version: Version::new(0, 11, 0),
                commit: "unknown".into(),
                commit_time: 0,
                channel: channel.into(),
                dev_build,
            },
            channel: Channel::Stable,
            installation: Installation {
                exe: PathBuf::from("app"),
                bundle,
                portable_dir: None,
                appimage: None,
            },
            target: Target::new("windows", "x86_64", bundle),
            public_key: PUBLIC_KEY.into(),
            manifest_url: None,
        }
    }

    fn manifest(version: &str) -> Manifest {
        Manifest {
            version: version.into(),
            notes: Some("  ".into()),
            pub_date: None,
            platforms: [(
                "windows-x86_64-nsis".to_owned(),
                PlatformEntry {
                    signature: "s".into(),
                    url: "https://example.invalid/setup.exe".into(),
                },
            )]
            .into(),
        }
    }

    #[test]
    fn a_newer_release_is_offered_with_its_artifact() {
        let config = config("stable", false, Bundle::Nsis);
        let CheckOutcome::Available(update) = evaluate(&config, &manifest("0.12.0")).unwrap()
        else {
            panic!("expected an update");
        };
        assert_eq!(update.artifact.unwrap().0, "windows-x86_64-nsis");
        assert_eq!(update.notes, None);
        assert_eq!(
            evaluate(&config, &manifest("0.11.0")).unwrap(),
            CheckOutcome::UpToDate
        );
        assert_eq!(
            evaluate(&config, &manifest("0.10.0")).unwrap(),
            CheckOutcome::Ahead(Version::new(0, 10, 0))
        );
    }

    #[test]
    fn a_dev_build_looks_but_never_installs() {
        let config = config("local", true, Bundle::Nsis);
        assert!(matches!(
            evaluate(&config, &manifest("0.10.0")).unwrap(),
            CheckOutcome::DevBuild(_)
        ));
        let checker = UpdateChecker {
            config,
            disabled: false,
        };
        assert!(matches!(
            checker.ensure_installable(),
            Err(UpdateError::DevBuild)
        ));
    }

    #[test]
    fn the_disable_flag_and_unsupported_bundles_block() {
        let checker = UpdateChecker {
            config: config("stable", false, Bundle::Nsis),
            disabled: true,
        };
        let cancel = AtomicBool::new(false);
        assert!(matches!(
            checker.check_for_update(&cancel),
            Err(UpdateError::Disabled(name)) if name == identity::env_var("DISABLE_UPDATER")
        ));

        let deb = UpdateChecker {
            config: config("stable", false, Bundle::Deb),
            disabled: false,
        };
        assert!(matches!(
            deb.ensure_installable(),
            Err(UpdateError::Unsupported)
        ));
    }

    #[test]
    fn flag_truthiness_matches_the_app() {
        for on in ["1", "true", "YES", "on", "anything"] {
            assert!(is_truthy(on), "{on}");
        }
        for off in ["", "  ", "0", "False", "no", "OFF"] {
            assert!(!is_truthy(off), "{off:?}");
        }
    }
}
