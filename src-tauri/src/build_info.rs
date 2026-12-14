//! Compile-time build provenance (commit SHA, commit time, release channel,
//! target triple, and runtime portable/engine identity).
//!
//! Populated by `src-tauri/build.rs` so the About screen, diagnostics copy
//! button, and multi-channel updater always know the exact build running.

use serde::{Deserialize, Serialize};
use specta::Type;

/// Full Git commit SHA of this build (or `"unknown"` outside a checkout).
pub const COMMIT: &str = env!("APP_BUILD_COMMIT");

/// Unix timestamp (seconds) of `COMMIT` as a string (or `"0"`).
pub const COMMIT_TIME_STR: &str = env!("APP_BUILD_COMMIT_TIME");

/// Release channel baked into this binary: `"stable"`, `"dev"`, `"nightly"`,
/// `"weekly"`, or `"local"`.
pub const CHANNEL: &str = env!("APP_BUILD_CHANNEL");

/// Rust target triple this binary was compiled for.
pub const TARGET: &str = env!("APP_BUILD_TARGET");

/// Short (9-char) prefix of [`COMMIT`] for display.
pub fn short_commit() -> &'static str {
    COMMIT.get(..9).unwrap_or(COMMIT)
}

/// Unix epoch timestamp (seconds) of [`COMMIT`], or `0` if unavailable.
pub fn commit_time() -> u64 {
    COMMIT_TIME_STR.parse::<u64>().unwrap_or(0)
}

/// Whether this binary is a local development build (debug assertions or
/// `CHANNEL == "local"`). Local builds inspect release channels without
/// overwriting themselves.
pub fn is_dev_build() -> bool {
    cfg!(debug_assertions) || CHANNEL == "local"
}

/// Build provenance snapshot returned to the frontend.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct BuildInfo {
    pub version: String,
    pub commit: String,
    pub short_commit: String,
    #[specta(type = f64)]
    pub commit_time: u64,
    pub channel: String,
    pub target: String,
    pub is_dev_build: bool,
    pub is_portable: bool,
    pub native_engine_id: String,
}

/// Snapshot of the running binary's provenance.
pub fn current() -> BuildInfo {
    BuildInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        commit: COMMIT.to_string(),
        short_commit: short_commit().to_string(),
        commit_time: commit_time(),
        channel: CHANNEL.to_string(),
        target: TARGET.to_string(),
        is_dev_build: is_dev_build(),
        is_portable: crate::portable::is_portable(),
        native_engine_id: crate::managers::transcription::native_build_identity(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_info_constants_are_well_formed() {
        assert!(!COMMIT.is_empty());
        assert!(short_commit().len() <= 9);
        assert!(matches!(
            CHANNEL,
            "stable" | "dev" | "nightly" | "weekly" | "local"
        ));
        assert!(!TARGET.is_empty());
        let info = current();
        assert_eq!(info.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(info.channel, CHANNEL);
        assert_eq!(info.short_commit, short_commit());
        assert_eq!(info.commit_time, commit_time());
    }
}
