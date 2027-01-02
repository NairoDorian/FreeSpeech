//! Compile-time build provenance, for About, diagnostics and the updater.
//!
//! Values are captured by `build.rs`. Only `fs_core::identity` supplies the
//! product name.

#![forbid(unsafe_code)]

use std::fmt;

use fs_core::identity;

/// Provenance of the running binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildInfo {
    /// Semantic version of this build.
    pub version: &'static str,
    /// Full git commit SHA, or `"unknown"` outside a checkout.
    pub commit: &'static str,
    /// Committer time of [`Self::commit`] in Unix seconds, or `0`.
    pub commit_time: u64,
    /// Whether tracked files differed from the commit; `None` without git.
    pub dirty: Option<bool>,
    /// `stable`, `dev`, `nightly`, `weekly` or `local`.
    pub channel: &'static str,
    /// Build time in Unix seconds.
    pub build_unix: u64,
    /// Build time as `YYYY-MM-DDTHH:MM:SSZ`.
    pub build_timestamp: &'static str,
    /// Cargo profile name.
    pub profile: &'static str,
    /// Rust target triple.
    pub target: &'static str,
    /// `cpu`, `cuda`, `vulkan` or `metal`.
    pub gpu_backend: &'static str,
    /// `rustc --version` of the compiler used.
    pub rustc: &'static str,
    /// Whether debug assertions are on.
    pub debug_assertions: bool,
}

impl BuildInfo {
    /// The running binary's provenance.
    ///
    /// `version` is the workspace version. An app that carries its own release
    /// version sets it with [`Self::with_version`].
    #[must_use]
    pub fn current() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION"),
            commit: env!("FS_BUILD_COMMIT"),
            commit_time: env!("FS_BUILD_COMMIT_TIME").parse().unwrap_or(0),
            dirty: match env!("FS_BUILD_DIRTY") {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            },
            channel: env!("FS_BUILD_CHANNEL"),
            build_unix: env!("FS_BUILD_UNIX").parse().unwrap_or(0),
            build_timestamp: env!("FS_BUILD_TIMESTAMP"),
            profile: env!("FS_BUILD_PROFILE"),
            target: env!("FS_BUILD_TARGET"),
            gpu_backend: env!("FS_BUILD_GPU"),
            rustc: env!("FS_BUILD_RUSTC"),
            debug_assertions: cfg!(debug_assertions),
        }
    }

    /// Replaces the version, e.g. with the app crate's `CARGO_PKG_VERSION`.
    #[must_use]
    pub fn with_version(mut self, version: &'static str) -> Self {
        self.version = version;
        self
    }

    /// The first nine characters of the commit.
    #[must_use]
    pub fn short_commit(&self) -> &'static str {
        self.commit.get(..9).unwrap_or(self.commit)
    }

    /// A local build inspects release channels but never overwrites itself.
    #[must_use]
    pub fn is_dev_build(&self) -> bool {
        self.debug_assertions || self.channel == "local"
    }

    /// Multi-line report for the "copy diagnostics" button and logs.
    #[must_use]
    pub fn diagnostics(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for BuildInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dirty = match self.dirty {
            Some(true) => " (modified)",
            Some(false) => "",
            None => " (tree state unknown)",
        };
        writeln!(f, "{} {}", identity::NAME, self.version)?;
        writeln!(f, "commit:  {}{dirty}", self.short_commit())?;
        writeln!(f, "channel: {}", self.channel)?;
        writeln!(f, "built:   {}", self.build_timestamp)?;
        writeln!(f, "profile: {}", self.profile)?;
        writeln!(f, "target:  {}", self.target)?;
        writeln!(f, "gpu:     {}", self.gpu_backend)?;
        write!(f, "rustc:   {}", self.rustc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captured_values_are_well_formed() {
        let info = BuildInfo::current();
        assert!(!info.commit.is_empty());
        assert!(info.short_commit().len() <= 9);
        assert!(matches!(
            info.channel,
            "stable" | "dev" | "nightly" | "weekly" | "local"
        ));
        assert!(matches!(
            info.gpu_backend,
            "cpu" | "cuda" | "vulkan" | "metal"
        ));
        assert_eq!(info.build_timestamp.len(), "2027-01-02T03:04:05Z".len());
        assert!(info.build_timestamp.ends_with('Z'));
        assert!(!info.target.is_empty());
        assert!(info.rustc == "unknown" || info.rustc.starts_with("rustc "));
    }

    #[test]
    fn diagnostics_name_the_product_and_commit() {
        let info = BuildInfo::current().with_version("9.8.7");
        let text = info.diagnostics();
        assert!(text.starts_with(&format!("{} 9.8.7", identity::NAME)));
        assert!(text.contains(info.short_commit()));
        assert!(text.contains(info.target));
    }

    #[test]
    fn local_channel_counts_as_a_dev_build() {
        let mut info = BuildInfo::current();
        info.debug_assertions = false;
        info.channel = "local";
        assert!(info.is_dev_build());
        info.channel = "stable";
        assert!(!info.is_dev_build());
    }
}
