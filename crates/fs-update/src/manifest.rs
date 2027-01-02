//! `latest.json`: parsing, platform-key resolution, release channels, version
//! comparison and portable-install detection.
//!
//! The schema and key set are those of `scripts/release/manifest-lib.ts`.

use std::collections::BTreeMap;
use std::path::Path;

use fs_core::identity;
use semver::Version;
use serde::{Deserialize, Serialize};

use crate::UpdateError;

/// The 18 keys a complete published manifest carries.
pub const EXPECTED_PLATFORM_KEYS: [&str; 18] = [
    "darwin-aarch64",
    "darwin-aarch64-app",
    "darwin-x86_64",
    "darwin-x86_64-app",
    "linux-aarch64",
    "linux-aarch64-appimage",
    "linux-aarch64-deb",
    "linux-aarch64-rpm",
    "linux-x86_64",
    "linux-x86_64-appimage",
    "linux-x86_64-deb",
    "linux-x86_64-rpm",
    "windows-aarch64",
    "windows-aarch64-msi",
    "windows-aarch64-nsis",
    "windows-x86_64",
    "windows-x86_64-msi",
    "windows-x86_64-nsis",
];

/// Slack, in seconds, when deciding that a rolling post is older than the
/// running commit.
const ROLLING_CLOCK_SKEW_SECS: i64 = 60;

/// One downloadable artifact.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlatformEntry {
    /// Base64-wrapped minisign signature of the file at `url`.
    pub signature: String,
    /// Download URL.
    pub url: String,
}

/// A parsed `latest.json`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Manifest {
    /// SemVer string; rolling channels add `-<channel>.<n>+sha.<commit>`.
    pub version: String,
    /// Release notes.
    #[serde(default)]
    pub notes: Option<String>,
    /// RFC 3339 publish time.
    #[serde(default)]
    pub pub_date: Option<String>,
    /// Artifacts by platform key.
    pub platforms: BTreeMap<String, PlatformEntry>,
}

impl Manifest {
    /// Parses manifest JSON and checks that the version is SemVer.
    pub fn parse(json: &str) -> Result<Self, UpdateError> {
        let manifest: Self =
            serde_json::from_str(json).map_err(|e| UpdateError::Manifest(e.to_string()))?;
        manifest.semver()?;
        Ok(manifest)
    }

    /// The manifest version. A leading `v` is accepted, as Tauri does.
    pub fn semver(&self) -> Result<Version, UpdateError> {
        let text = self.version.trim();
        Version::parse(text.strip_prefix('v').unwrap_or(text))
            .map_err(|e| UpdateError::Manifest(format!("bad version `{}`: {e}", self.version)))
    }

    /// `pub_date` in Unix seconds, if present and well formed.
    #[must_use]
    pub fn pub_unix(&self) -> Option<i64> {
        let text = self.pub_date.as_deref()?;
        chrono::DateTime::parse_from_rfc3339(text)
            .ok()
            .map(|d| d.timestamp())
    }

    /// The entry for `target`, with the key that matched.
    ///
    /// `variants` of the key are tried in [`Target::candidate_keys`] order.
    #[must_use]
    pub fn resolve(&self, target: &Target) -> Option<(String, &PlatformEntry)> {
        target.candidate_keys().into_iter().find_map(|key| {
            let entry = self.platforms.get(&key)?;
            Some((key, entry))
        })
    }

    /// Expected keys this manifest lacks.
    #[must_use]
    pub fn missing_keys(&self) -> Vec<&'static str> {
        EXPECTED_PLATFORM_KEYS
            .into_iter()
            .filter(|key| !self.platforms.contains_key(*key))
            .collect()
    }
}

/// How this install was packaged, which decides what can replace it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bundle {
    /// Windows NSIS installer, including portable installs.
    Nsis,
    /// macOS application bundle.
    App,
    /// Linux AppImage.
    AppImage,
    /// Linux Debian package; checked but never self-installed.
    Deb,
    /// Linux RPM package; checked but never self-installed.
    Rpm,
    /// A bare binary or a Windows MSI install; checked but never
    /// self-installed.
    Unknown,
}

impl Bundle {
    /// The suffix this bundle has in platform keys.
    #[must_use]
    pub fn key_suffix(self) -> Option<&'static str> {
        match self {
            Self::Nsis => Some("nsis"),
            Self::App => Some("app"),
            Self::AppImage => Some("appimage"),
            Self::Deb => Some("deb"),
            Self::Rpm => Some("rpm"),
            Self::Unknown => None,
        }
    }

    /// Whether the updater can replace an install of this kind.
    #[must_use]
    pub fn self_installable(self) -> bool {
        matches!(self, Self::Nsis | Self::App | Self::AppImage)
    }

    /// Detects the bundle from the running process.
    #[must_use]
    pub fn detect(os: &str, current_exe: &Path, appimage_env: bool) -> Self {
        match os {
            // Running the NSIS installer over an MSI install would leave both.
            "windows" if current_exe.parent().is_some_and(is_nsis_install) => Self::Nsis,
            "macos" if crate::handoff::app_bundle_root(current_exe).is_some() => Self::App,
            "linux" if appimage_env => Self::AppImage,
            _ => Self::Unknown,
        }
    }
}

/// An NSIS install has `uninstall.exe` beside the app, or is portable. An MSI
/// install is neither.
fn is_nsis_install(exe_dir: &Path) -> bool {
    exe_dir.join("uninstall.exe").is_file() || is_portable_install(exe_dir)
}

/// The platform an update is looked up for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// `windows`, `darwin` or `linux`.
    pub os: String,
    /// `x86_64` or `aarch64`.
    pub arch: String,
    /// Packaging of this install.
    pub bundle: Bundle,
    /// GPU flavor of this build (`cpu`, `cuda`, ...), if known.
    pub flavor: Option<String>,
}

impl Target {
    /// Builds a target from `std::env::consts` spellings (`macos` maps to
    /// `darwin`).
    #[must_use]
    pub fn new(os: &str, arch: &str, bundle: Bundle) -> Self {
        let os = if os == "macos" { "darwin" } else { os };
        Self {
            os: os.to_owned(),
            arch: arch.to_owned(),
            bundle,
            flavor: None,
        }
    }

    /// Records the GPU flavor.
    #[must_use]
    pub fn with_flavor(mut self, flavor: &str) -> Self {
        self.flavor = Some(flavor.to_owned());
        self
    }

    /// Keys to try, most specific first:
    /// `os-arch-cuda` (CUDA builds only), `os-arch-<bundle>`, `os-arch`.
    ///
    /// The release script publishes no `-cuda` key today (CUDA ships as an
    /// add-on), so a CUDA build falls through to the ordinary installer.
    ///
    /// A `deb`, `rpm` or bare install never falls back to `os-arch`, which
    /// names the AppImage.
    #[must_use]
    pub fn candidate_keys(&self) -> Vec<String> {
        let base = format!("{}-{}", self.os, self.arch);
        let mut keys = Vec::new();
        if self.flavor.as_deref() == Some("cuda") {
            keys.push(format!("{base}-cuda"));
        }
        if let Some(suffix) = self.bundle.key_suffix() {
            keys.push(format!("{base}-{suffix}"));
        }
        if self.bundle.self_installable() {
            keys.push(base);
        }
        keys
    }
}

/// A release channel. Wire values match the stored `update_channel` setting.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    /// Tagged releases.
    #[default]
    Stable,
    /// Rolling weekly build.
    Weekly,
    /// Rolling nightly build.
    Nightly,
    /// Rolling build of the development branch.
    Dev,
}

impl Channel {
    /// The wire spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Weekly => "weekly",
            Self::Nightly => "nightly",
            Self::Dev => "dev",
        }
    }

    /// Parses a wire spelling.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "stable" => Some(Self::Stable),
            "weekly" => Some(Self::Weekly),
            "nightly" => Some(Self::Nightly),
            "dev" => Some(Self::Dev),
            _ => None,
        }
    }

    /// Whether the channel is one moving release tag.
    #[must_use]
    pub fn is_rolling(self) -> bool {
        self != Self::Stable
    }

    /// Where this channel's `latest.json` is published.
    #[must_use]
    pub fn manifest_url(self) -> String {
        let repo = identity::REPO_URL.trim_end_matches('/');
        match self {
            Self::Stable => format!("{repo}/releases/latest/download/latest.json"),
            _ => format!(
                "{repo}/releases/download/latest-{}/latest.json",
                self.as_str()
            ),
        }
    }

    /// The channel's human-readable release page.
    #[must_use]
    pub fn release_url(self) -> String {
        let repo = identity::REPO_URL.trim_end_matches('/');
        match self {
            Self::Stable => format!("{repo}/releases/latest"),
            _ => format!("{repo}/releases/tag/latest-{}", self.as_str()),
        }
    }
}

/// The running build, as the comparison sees it. The app fills this from its
/// build info (this crate may not depend on that one: same layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningBuild {
    /// Running version.
    pub version: Version,
    /// Full commit SHA, or `"unknown"`.
    pub commit: String,
    /// Commit time in Unix seconds, or `0`.
    pub commit_time: u64,
    /// `stable`, `dev`, `nightly`, `weekly` or `local`.
    pub channel: String,
    /// A local or debug build: inspects channels, never installs.
    pub dev_build: bool,
}

/// Result of comparing the running build with a manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Nothing to do.
    UpToDate,
    /// The running build is newer than the channel.
    Ahead,
    /// The manifest should be offered.
    Available,
}

/// The commit in SemVer build metadata (`sha.63b9c366b` or bare hex).
#[must_use]
pub fn commit_from_build(build: &str) -> Option<&str> {
    build.split('.').find_map(|part| {
        let candidate = part.strip_prefix("sha-").unwrap_or(part);
        ((7..=40).contains(&candidate.len()) && candidate.bytes().all(|b| b.is_ascii_hexdigit()))
            .then_some(candidate)
    })
}

fn commits_match(a: &str, b: &str) -> bool {
    let len = a.len().min(b.len());
    len >= 7
        && a.get(..len)
            .zip(b.get(..len))
            .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
}

/// Compares the running build with a remote version. Same rules as v0.11.0:
///
/// - the same commit is always up to date;
/// - switching channels offers the target channel's build in either direction;
/// - `stable` follows SemVer order;
/// - a rolling channel refuses a post older than the running commit.
#[must_use]
pub fn decide(
    running: &RunningBuild,
    channel: Channel,
    remote: &Version,
    remote_pub_unix: Option<i64>,
) -> Decision {
    let remote_commit = commit_from_build(remote.build.as_str());
    if remote_commit.is_some_and(|c| commits_match(c, &running.commit)) {
        return Decision::UpToDate;
    }
    if running.channel != channel.as_str() {
        return Decision::Available;
    }

    let by_version = match remote.cmp(&running.version) {
        std::cmp::Ordering::Greater => Decision::Available,
        std::cmp::Ordering::Less => Decision::Ahead,
        std::cmp::Ordering::Equal => Decision::UpToDate,
    };
    if !channel.is_rolling() {
        return by_version;
    }

    let stale = remote_pub_unix.is_some_and(|published| {
        running.commit_time > 0
            && published.saturating_add(ROLLING_CLOCK_SKEW_SECS)
                < i64::try_from(running.commit_time).unwrap_or(i64::MAX)
    });
    if stale {
        Decision::Ahead
    } else if remote_commit.is_none() && by_version != Decision::Available {
        by_version
    } else {
        Decision::Available
    }
}

/// Whether the install in `exe_dir` is portable, by the application's own rule:
/// a `portable` file holding a current or former marker, or any `portable` file
/// beside a `Data/` directory. `installer.nsi` writes the marker.
#[must_use]
pub fn is_portable_install(exe_dir: &Path) -> bool {
    let marker = exe_dir.join("portable");
    if !marker.is_file() {
        return false;
    }
    let recognised = std::fs::read_to_string(&marker).is_ok_and(|text| {
        let text = text.trim();
        std::iter::once(identity::PORTABLE_MARKER)
            .chain(identity::LEGACY_PORTABLE_MARKERS.iter().copied())
            .any(|m| text.starts_with(m))
    });
    recognised || exe_dir.join("Data").is_dir()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;

    fn full_manifest() -> Manifest {
        let platforms = EXPECTED_PLATFORM_KEYS
            .iter()
            .map(|key| {
                (
                    (*key).to_owned(),
                    PlatformEntry {
                        signature: format!("sig-{key}"),
                        url: format!("https://example.invalid/{key}"),
                    },
                )
            })
            .collect();
        Manifest {
            version: "0.12.0".into(),
            notes: Some("notes".into()),
            pub_date: Some("2027-01-02T03:04:05.000Z".into()),
            platforms,
        }
    }

    fn resolved(manifest: &Manifest, target: &Target) -> Option<String> {
        manifest.resolve(target).map(|(key, _)| key)
    }

    #[test]
    fn parses_the_eighteen_key_manifest() {
        let json = serde_json::to_string(&full_manifest()).unwrap();
        let parsed = Manifest::parse(&json).unwrap();
        assert_eq!(parsed.platforms.len(), 18);
        assert!(parsed.missing_keys().is_empty());
        assert_eq!(parsed.semver().unwrap(), Version::new(0, 12, 0));
        assert_eq!(parsed.pub_unix(), Some(1_798_859_045));
    }

    #[test]
    fn rejects_a_manifest_without_a_semver_version() {
        assert!(Manifest::parse(r#"{"version":"latest","platforms":{}}"#).is_err());
        assert!(Manifest::parse(r#"{"platforms":{}}"#).is_err());
        assert!(Manifest::parse("<html>").is_err());
        assert!(Manifest::parse(r#"{"version":"v1.2.3","platforms":{}}"#).is_ok());
    }

    #[test]
    fn resolves_the_bundle_key_then_the_plain_key() {
        let mut manifest = full_manifest();
        let windows = Target::new("windows", "x86_64", Bundle::Nsis);
        assert_eq!(
            resolved(&manifest, &windows).as_deref(),
            Some("windows-x86_64-nsis")
        );

        manifest.platforms.remove("windows-x86_64-nsis");
        assert_eq!(
            resolved(&manifest, &windows).as_deref(),
            Some("windows-x86_64")
        );

        let mac = Target::new("macos", "aarch64", Bundle::App);
        assert_eq!(
            resolved(&manifest, &mac).as_deref(),
            Some("darwin-aarch64-app")
        );

        let linux = Target::new("linux", "x86_64", Bundle::AppImage);
        assert_eq!(
            resolved(&manifest, &linux).as_deref(),
            Some("linux-x86_64-appimage")
        );
    }

    #[test]
    fn a_cuda_build_prefers_a_cuda_key_and_falls_back() {
        let mut manifest = full_manifest();
        let target = Target::new("windows", "x86_64", Bundle::Nsis).with_flavor("cuda");
        assert_eq!(
            resolved(&manifest, &target).as_deref(),
            Some("windows-x86_64-nsis")
        );

        let entry = manifest.platforms["windows-x86_64"].clone();
        manifest
            .platforms
            .insert("windows-x86_64-cuda".into(), entry);
        assert_eq!(
            resolved(&manifest, &target).as_deref(),
            Some("windows-x86_64-cuda")
        );

        let cpu = Target::new("windows", "x86_64", Bundle::Nsis).with_flavor("cpu");
        assert_eq!(
            resolved(&manifest, &cpu).as_deref(),
            Some("windows-x86_64-nsis")
        );
    }

    #[test]
    fn a_package_install_is_never_handed_the_appimage() {
        let mut manifest = full_manifest();
        manifest.platforms.remove("linux-x86_64-deb");
        let deb = Target::new("linux", "x86_64", Bundle::Deb);
        assert_eq!(resolved(&manifest, &deb), None);
        let bare = Target::new("linux", "x86_64", Bundle::Unknown);
        assert_eq!(resolved(&manifest, &bare), None);
    }

    #[test]
    fn channels_round_trip_and_name_their_endpoints() {
        let repo = identity::REPO_URL;
        assert_eq!(
            Channel::Stable.manifest_url(),
            format!("{repo}/releases/latest/download/latest.json")
        );
        for channel in [Channel::Weekly, Channel::Nightly, Channel::Dev] {
            assert!(channel.is_rolling());
            assert_eq!(Channel::parse(channel.as_str()), Some(channel));
            assert_eq!(
                channel.manifest_url(),
                format!(
                    "{repo}/releases/download/latest-{}/latest.json",
                    channel.as_str()
                )
            );
        }
        assert_eq!(Channel::parse("beta"), None);
    }

    fn running(channel: &str) -> RunningBuild {
        RunningBuild {
            version: Version::new(0, 11, 0),
            commit: "63b9c366b3ad1a1e95c507c0a4871d967ef398e6".into(),
            commit_time: 2000,
            channel: channel.into(),
            dev_build: false,
        }
    }

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    #[test]
    fn stable_follows_semver() {
        let me = running("stable");
        let stable = Channel::Stable;
        assert_eq!(decide(&me, stable, &v("0.12.0"), None), Decision::Available);
        assert_eq!(decide(&me, stable, &v("0.11.0"), None), Decision::UpToDate);
        assert_eq!(decide(&me, stable, &v("0.10.1"), None), Decision::Ahead);
        assert_eq!(
            decide(&me, stable, &v("0.12.0-rc.1"), None),
            Decision::Available
        );
        assert_eq!(
            decide(&me, stable, &v("0.11.0-rc.1"), None),
            Decision::Ahead
        );
    }

    #[test]
    fn rolling_channels_guard_commit_and_age() {
        let me = running("dev");
        let dev = Channel::Dev;
        let same = v("0.11.0-dev.42+sha.63b9c366b");
        assert_eq!(decide(&me, dev, &same, Some(2000)), Decision::UpToDate);
        let newer = v("0.11.0-dev.43+sha.999999999");
        assert_eq!(decide(&me, dev, &newer, Some(2500)), Decision::Available);
        assert_eq!(decide(&me, dev, &newer, Some(1500)), Decision::Ahead);
        // Inside the clock-skew allowance.
        assert_eq!(decide(&me, dev, &newer, Some(1940)), Decision::Available);
        // Switching channel works in either direction.
        assert_eq!(
            decide(&me, Channel::Stable, &v("0.11.0"), Some(1500)),
            Decision::Available
        );
    }

    #[test]
    fn commit_is_read_from_build_metadata() {
        assert_eq!(commit_from_build("sha.63b9c366b"), Some("63b9c366b"));
        assert_eq!(commit_from_build("sha-48f4fd70"), Some("48f4fd70"));
        assert_eq!(commit_from_build("63b9c366b"), Some("63b9c366b"));
        assert_eq!(commit_from_build("build.123"), None);
        assert_eq!(commit_from_build(""), None);
    }

    #[test]
    fn windows_is_nsis_only_with_an_uninstaller_or_a_portable_marker() {
        let dir = TempDir::new("bundle");
        let exe = dir.path().join("app.exe");
        let detect = || Bundle::detect("windows", &exe, false);
        assert_eq!(detect(), Bundle::Unknown);

        let uninstaller = dir.path().join("uninstall.exe");
        std::fs::write(&uninstaller, "").unwrap();
        assert_eq!(detect(), Bundle::Nsis);

        std::fs::remove_file(&uninstaller).unwrap();
        std::fs::write(dir.path().join("portable"), identity::PORTABLE_MARKER).unwrap();
        assert_eq!(detect(), Bundle::Nsis);
    }

    #[test]
    fn portable_detection_matches_the_app() {
        let dir = TempDir::new("portable");
        let marker = dir.path().join("portable");
        assert!(!is_portable_install(dir.path()));

        std::fs::write(&marker, identity::PORTABLE_MARKER).unwrap();
        assert!(is_portable_install(dir.path()));
        for former in identity::LEGACY_PORTABLE_MARKERS {
            std::fs::write(&marker, format!("{former}\r\n")).unwrap();
            assert!(is_portable_install(dir.path()), "{former}");
        }

        std::fs::write(&marker, "").unwrap();
        assert!(!is_portable_install(dir.path()));
        std::fs::create_dir(dir.path().join("Data")).unwrap();
        assert!(is_portable_install(dir.path()));
    }
}
