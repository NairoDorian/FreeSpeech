//! Single source of truth for application identity constants.
//!
//! Never hardcode the product name or legacy identifiers outside this module.
//! Import from `fs_core::identity` so a rename stays a single-file change.

/// Product name shown to users: window titles, tray tooltip, diagnostics.
pub const NAME: &str = "FreeSpeech";

/// Machine slug: binary name, log filename prefix, IPC namespace.
pub const SLUG: &str = "freespeech";

/// OS-level bundle / application data directory identifier.
pub const IDENTIFIER: &str = "com.nairodorian.freespeech";

/// Canonical source repository URL.
pub const REPO_URL: &str = "https://github.com/NairoDorian/FreeSpeech";

/// Releases page URL.
pub const RELEASES_URL: &str = "https://github.com/NairoDorian/FreeSpeech/releases/latest";

/// Prefix for all runtime environment variables read by the application.
pub const ENV_PREFIX: &str = "FREESPEECH_";

/// Marker content written into the `portable` file beside the executable.
pub const PORTABLE_MARKER: &str = "FreeSpeech Portable Mode";

/// Legacy portable markers accepted on read during migration (newest first).
pub const LEGACY_PORTABLE_MARKERS: &[&str] = &["Handy Portable Mode"];

/// Legacy bundle identifiers checked on read during one-shot data migration (newest first).
pub const LEGACY_IDENTIFIERS: &[&str] = &["com.pais.handy"];

/// Filename prefix for saved audio recordings.
pub const RECORDING_PREFIX: &str = "freespeech";

/// Builds the canonical recording WAV filename for a Unix timestamp.
#[must_use]
pub fn recording_file_name(timestamp: i64) -> String {
    format!("{RECORDING_PREFIX}-{timestamp}.wav")
}

/// Builds the outbound HTTP `User-Agent` header value for the given app version.
#[must_use]
pub fn user_agent(version: &str) -> String {
    format!("{NAME}/{version}")
}

/// Builds a full environment variable name under [`ENV_PREFIX`].
#[must_use]
pub fn env_var(suffix: &str) -> String {
    format!("{ENV_PREFIX}{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_constants_are_consistent() {
        assert!(!NAME.is_empty());
        assert!(!SLUG.is_empty());
        assert!(IDENTIFIER.ends_with(SLUG));
        assert!(ENV_PREFIX.ends_with('_'));
        assert!(PORTABLE_MARKER.starts_with(NAME));
        assert_eq!(
            recording_file_name(1_700_000_000),
            "freespeech-1700000000.wav"
        );
        assert_eq!(user_agent("0.11.0"), format!("{NAME}/0.11.0"));
        assert_eq!(env_var("GUI_LAYOUT"), "FREESPEECH_GUI_LAYOUT");
        assert!(!LEGACY_PORTABLE_MARKERS.is_empty());
        assert!(!LEGACY_IDENTIFIERS.is_empty());
    }
}
