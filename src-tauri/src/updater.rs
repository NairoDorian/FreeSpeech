//! Multi-channel, Rust-managed auto-updater built on `tauri-plugin-updater`.
//!
//! Keeps Tauri's minisign cryptographic verification and native OS installers
//! while adding:
//! - Release channels (`Stable`, `Weekly`, `Nightly`, `Dev`) derived from
//!   `app_identity::REPO_URL` with zero hardcoded product names.
//! - Commit- and timestamp-aware comparison so rolling channels never loop on
//!   the same commit or downgrade a newer local/channel build, while explicit
//!   channel switches work in either direction.
//! - Transient HTTP 404/5xx retry with short backoff so a 1-second rolling
//!   release tag swap never surfaces a spurious error.
//! - Local development build protection: local builds inspect channels without
//!   ever overwriting themselves.
//! - Active-recording safety guard: refuses to restart while dictation is in
//!   progress, both before download and right before installer hand-off.

use crate::app_identity;
use crate::build_info;
use crate::managers::audio::AudioRecordingManager;
use crate::settings::{self, UpdateChannel};
use log::{debug, info, warn};
use semver::Version;
use serde::{Deserialize, Serialize};
use specta::Type;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Manager, Url};
use tauri_plugin_updater::{RemoteRelease, Update, UpdaterExt};
use tauri_specta::Event;

/// Skew buffer (seconds) when deciding whether a rolling-channel build is older
/// than the currently running commit.
const ROLLING_CLOCK_SKEW_SECS: i64 = 60;

/// Metadata about an available (or inspected) remote release.
#[derive(Clone, Debug, Serialize, Deserialize, Type, PartialEq, Eq)]
pub struct UpdateInfo {
    pub version: String,
    pub current_version: String,
    pub channel: UpdateChannel,
    pub notes: Option<String>,
    pub pub_date: Option<String>,
    pub commit: Option<String>,
    pub portable_installer_url: String,
    pub release_url: String,
}

/// Live updater state machine shared by the footer chip and About settings.
#[derive(Clone, Debug, Default, Serialize, Deserialize, Type, PartialEq, Eq)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum UpdateStatus {
    #[default]
    Idle,
    Checking {
        channel: UpdateChannel,
    },
    UpToDate {
        channel: UpdateChannel,
        current_version: String,
    },
    Ahead {
        channel: UpdateChannel,
        current_version: String,
        remote_version: String,
    },
    Available {
        info: UpdateInfo,
    },
    DevBuild {
        info: UpdateInfo,
    },
    Downloading {
        version: String,
        #[specta(type = f64)]
        downloaded: u64,
        #[specta(type = Option<f64>)]
        total: Option<u64>,
        percentage: u8,
    },
    Installing {
        version: String,
    },
    Failed {
        message: String,
        channel: UpdateChannel,
    },
}

/// Emitted whenever the updater transitions state or download progress advances.
#[derive(Clone, Debug, Serialize, Deserialize, Type, Event)]
pub struct UpdateStatusEvent {
    pub status: UpdateStatus,
}

/// Pure decision produced by [`decide_update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateDecision {
    UpToDate,
    Ahead,
    Available,
}

struct PendingUpdate {
    update: Update,
    info: UpdateInfo,
}

/// Managed Tauri state owning the updater status and any fetched update handle.
pub struct UpdaterManager {
    status: Mutex<UpdateStatus>,
    pending: tokio::sync::Mutex<Option<PendingUpdate>>,
    busy: AtomicBool,
}

impl Default for UpdaterManager {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdaterManager {
    pub fn new() -> Self {
        Self {
            status: Mutex::new(UpdateStatus::Idle),
            pending: tokio::sync::Mutex::new(None),
            busy: AtomicBool::new(false),
        }
    }

    pub fn current_status(&self) -> UpdateStatus {
        self.status
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or(UpdateStatus::Idle)
    }

    /// Clear any cached pending update and reset status to `Idle` (called when
    /// switching channels or disabling update checks).
    pub fn clear_pending(&self, app: &AppHandle) {
        if let Ok(mut guard) = self.pending.try_lock() {
            *guard = None;
        }
        self.set_status(app, UpdateStatus::Idle);
    }

    fn set_status(&self, app: &AppHandle, next: UpdateStatus) {
        if let Ok(mut guard) = self.status.lock() {
            *guard = next.clone();
        }
        let _ = UpdateStatusEvent { status: next }.emit(app);
    }

    /// Check the active (or overridden) release channel for updates.
    pub async fn check(
        &self,
        app: &AppHandle,
        channel_override: Option<UpdateChannel>,
    ) -> Result<UpdateStatus, String> {
        if settings::update_checks_forced_disabled() {
            let msg = format!(
                "Update checks are disabled by system configuration ({}DISABLE_UPDATER)",
                app_identity::ENV_PREFIX
            );
            return Err(msg);
        }

        if self
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Ok(self.current_status());
        }
        let _busy_guard = BusyReset(&self.busy);

        let channel =
            channel_override.unwrap_or_else(|| settings::get_settings(app).update_channel);
        self.set_status(app, UpdateStatus::Checking { channel });

        let endpoint_str = channel_manifest_url(channel);
        let endpoint = Url::parse(&endpoint_str)
            .map_err(|e| format!("Invalid updater endpoint URL {endpoint_str}: {e}"))?;

        let running_commit = build_info::COMMIT.to_string();
        let running_commit_time = build_info::commit_time();
        let running_channel = build_info::CHANNEL.to_string();
        let is_dev_build = build_info::is_dev_build();
        let observed = Arc::new(Mutex::new(None::<(String, UpdateDecision)>));

        let observed_cb = Arc::clone(&observed);
        let commit_cb = running_commit.clone();
        let channel_cb = running_channel.clone();

        let builder = app
            .updater_builder()
            .endpoints(vec![endpoint])
            .map_err(|e| format!("Failed to configure updater endpoint: {e}"))?
            .version_comparator(move |current: Version, remote: RemoteRelease| {
                let remote_pub_unix = remote.pub_date.map(|d| d.unix_timestamp());
                let decision = decide_update(
                    &current,
                    &commit_cb,
                    running_commit_time,
                    &channel_cb,
                    channel,
                    &remote.version,
                    remote_pub_unix,
                );
                if let Ok(mut slot) = observed_cb.lock() {
                    *slot = Some((remote.version.to_string(), decision));
                }
                // For local dev builds, return true so we still receive `Update`
                // metadata (notes, version, date) and report `DevBuild` without
                // ever installing it.
                if is_dev_build {
                    true
                } else {
                    decision == UpdateDecision::Available
                }
            });

        let updater = builder
            .build()
            .map_err(|e| format!("Failed to build updater: {e}"))?;

        // Retry transient network/404 errors (e.g. during a rolling release swap).
        let backoffs = [Duration::from_secs(1), Duration::from_secs(2)];
        let mut last_err: Option<String> = None;
        let mut result: Option<Option<Update>> = None;

        for attempt in 0..=backoffs.len() {
            if let Ok(mut slot) = observed.lock() {
                *slot = None;
            }
            match updater.check().await {
                Ok(maybe_update) => {
                    result = Some(maybe_update);
                    break;
                }
                Err(err) => {
                    let msg = err.to_string();
                    let retryable = is_retryable_check_error(&msg);
                    if retryable && attempt < backoffs.len() {
                        debug!(
                            "Updater check on {} failed transiently (attempt {}): {}; retrying",
                            channel.as_str(),
                            attempt + 1,
                            msg
                        );
                        tokio::time::sleep(backoffs[attempt]).await;
                        continue;
                    }
                    last_err = Some(msg);
                    break;
                }
            }
        }

        let maybe_update = match result {
            Some(u) => u,
            None => {
                let message = last_err.unwrap_or_else(|| "Update check failed".to_string());
                warn!("Update check on {} failed: {message}", channel.as_str());
                let failed = UpdateStatus::Failed {
                    message: message.clone(),
                    channel,
                };
                self.set_status(app, failed.clone());
                return Ok(failed);
            }
        };

        let current_version = env!("CARGO_PKG_VERSION").to_string();

        let next_status = match maybe_update {
            Some(update) => {
                let info = build_update_info(&update, channel);
                if is_dev_build {
                    *self.pending.lock().await = None;
                    info!(
                        "Dev build inspected {} channel: latest is {}",
                        channel.as_str(),
                        info.version
                    );
                    UpdateStatus::DevBuild { info }
                } else {
                    info!(
                        "Update available on {} channel: {} -> {}",
                        channel.as_str(),
                        info.current_version,
                        info.version
                    );
                    let status = UpdateStatus::Available { info: info.clone() };
                    *self.pending.lock().await = Some(PendingUpdate { update, info });
                    status
                }
            }
            None => {
                *self.pending.lock().await = None;
                let obs = observed.lock().ok().and_then(|g| g.clone());
                match obs {
                    Some((remote_version, UpdateDecision::Ahead)) => {
                        info!(
                            "Running build ({}) is ahead of {} channel ({})",
                            current_version,
                            channel.as_str(),
                            remote_version
                        );
                        UpdateStatus::Ahead {
                            channel,
                            current_version,
                            remote_version,
                        }
                    }
                    _ => {
                        info!(
                            "Up to date on {} channel ({})",
                            channel.as_str(),
                            current_version
                        );
                        UpdateStatus::UpToDate {
                            channel,
                            current_version,
                        }
                    }
                }
            }
        };

        self.set_status(app, next_status.clone());
        Ok(next_status)
    }

    /// Download, verify, and install the pending update, then restart the app.
    pub async fn install(&self, app: &AppHandle) -> Result<(), String> {
        if settings::update_checks_forced_disabled() {
            return Err(format!(
                "Updates are disabled by system configuration ({}DISABLE_UPDATER)",
                app_identity::ENV_PREFIX
            ));
        }

        if build_info::is_dev_build() {
            return Err(
                "Development builds do not self-update. Install a published release to enable automatic updates."
                    .to_string(),
            );
        }

        if crate::portable::is_portable() {
            return Err(
                "Portable installs cannot self-update automatically. Download the installer from the release page."
                    .to_string(),
            );
        }

        if is_recording_active(app) {
            return Err(
                "A recording is currently in progress. Stop recording before installing the update."
                    .to_string(),
            );
        }

        if self
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err("An update operation is already in progress.".to_string());
        }
        let _busy_guard = BusyReset(&self.busy);

        let pending = self.pending.lock().await.take().ok_or_else(|| {
            "No pending update is available. Check for updates first.".to_string()
        })?;

        let version = pending.info.version.clone();
        let channel = pending.info.channel;

        self.set_status(
            app,
            UpdateStatus::Downloading {
                version: version.clone(),
                downloaded: 0,
                total: None,
                percentage: 0,
            },
        );

        let mut downloaded: u64 = 0;
        let mut last_pct: Option<u8> = None;
        let mut last_unknown_emit: u64 = 0;
        let app_dl = app.clone();
        let version_dl = version.clone();

        let bytes = match pending
            .update
            .download(
                |chunk_len, content_len| {
                    downloaded = downloaded.saturating_add(chunk_len as u64);
                    let pct = content_len
                        .filter(|&t| t > 0)
                        .map(|t| ((downloaded.saturating_mul(100)) / t).min(100) as u8)
                        .unwrap_or(0);
                    let should_emit = if content_len.is_some() {
                        last_pct != Some(pct)
                    } else {
                        downloaded.saturating_sub(last_unknown_emit) >= 256 * 1024
                    };
                    if should_emit {
                        last_pct = Some(pct);
                        last_unknown_emit = downloaded;
                        self.set_status(
                            &app_dl,
                            UpdateStatus::Downloading {
                                version: version_dl.clone(),
                                downloaded,
                                total: content_len,
                                percentage: pct,
                            },
                        );
                    }
                },
                || {
                    self.set_status(
                        app,
                        UpdateStatus::Installing {
                            version: version.clone(),
                        },
                    );
                },
            )
            .await
        {
            Ok(bytes) => bytes,
            Err(err) => {
                let message = format!("Failed to download update: {err}");
                warn!("{message}");
                // Keep the pending update available for retry.
                *self.pending.lock().await = Some(pending);
                self.set_status(
                    app,
                    UpdateStatus::Failed {
                        message: message.clone(),
                        channel,
                    },
                );
                return Err(message);
            }
        };

        // Re-check recording state right before installer handoff so an update
        // download that finished during a dictation never kills the recording.
        if is_recording_active(app) {
            let message =
                "Recording started while downloading. Stop recording, then click Install again."
                    .to_string();
            let info = pending.info.clone();
            *self.pending.lock().await = Some(pending);
            self.set_status(app, UpdateStatus::Available { info });
            return Err(message);
        }

        if let Err(err) = pending.update.install(bytes) {
            let message = format!("Failed to install update: {err}");
            warn!("{message}");
            self.set_status(
                app,
                UpdateStatus::Failed {
                    message: message.clone(),
                    channel,
                },
            );
            return Err(message);
        }

        info!("Update {} installed; restarting application", version);
        app.restart();
    }
}

struct BusyReset<'a>(&'a AtomicBool);

impl Drop for BusyReset<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn is_recording_active(app: &AppHandle) -> bool {
    app.try_state::<Arc<AudioRecordingManager>>()
        .is_some_and(|am| am.is_recording())
}

fn is_retryable_check_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("404")
        || lower.contains("not found")
        || lower.contains("502")
        || lower.contains("503")
        || lower.contains("504")
        || lower.contains("timed out")
        || lower.contains("timeout")
}

/// Updater manifest endpoint URL for a release channel, derived from
/// [`app_identity::REPO_URL`].
pub fn channel_manifest_url(channel: UpdateChannel) -> String {
    let repo = app_identity::REPO_URL.trim_end_matches('/');
    match channel {
        UpdateChannel::Stable => format!("{repo}/releases/latest/download/latest.json"),
        UpdateChannel::Dev => format!("{repo}/releases/download/latest-dev/latest.json"),
        UpdateChannel::Nightly => format!("{repo}/releases/download/latest-nightly/latest.json"),
        UpdateChannel::Weekly => format!("{repo}/releases/download/latest-weekly/latest.json"),
    }
}

/// Human-readable GitHub release URL for a release channel.
pub fn channel_release_url(channel: UpdateChannel) -> String {
    let repo = app_identity::REPO_URL.trim_end_matches('/');
    match channel {
        UpdateChannel::Stable => format!("{repo}/releases/latest"),
        UpdateChannel::Dev => format!("{repo}/releases/tag/latest-dev"),
        UpdateChannel::Nightly => format!("{repo}/releases/tag/latest-nightly"),
        UpdateChannel::Weekly => format!("{repo}/releases/tag/latest-weekly"),
    }
}

/// Extract a commit SHA from SemVer build metadata (e.g. `sha.63b9c366b` or
/// bare `63b9c366b`).
pub fn extract_commit_from_build(build: &str) -> Option<&str> {
    for part in build.split('.') {
        let candidate = part.strip_prefix("sha-").unwrap_or(part);
        if candidate.len() >= 7
            && candidate.len() <= 40
            && candidate.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(candidate);
        }
    }
    None
}

fn commits_match(a: &str, b: &str) -> bool {
    if a.len() < 7 || b.len() < 7 {
        return false;
    }
    let min_len = a.len().min(b.len());
    a[..min_len].eq_ignore_ascii_case(&b[..min_len])
}

/// Compare the running build against a remote manifest version and publish date.
pub fn decide_update(
    running_version: &Version,
    running_commit: &str,
    running_commit_time: u64,
    running_channel: &str,
    target_channel: UpdateChannel,
    remote_version: &Version,
    remote_pub_unix: Option<i64>,
) -> UpdateDecision {
    let remote_commit = extract_commit_from_build(remote_version.build.as_str());
    if let Some(rc) = remote_commit {
        if commits_match(rc, running_commit) {
            return UpdateDecision::UpToDate;
        }
    }

    if running_channel == target_channel.as_str() {
        if target_channel == UpdateChannel::Stable {
            if remote_version > running_version {
                UpdateDecision::Available
            } else if remote_version < running_version {
                UpdateDecision::Ahead
            } else {
                UpdateDecision::UpToDate
            }
        } else {
            // Rolling channel (dev / nightly / weekly): guard against downgrading
            // to an older build if the channel post fell behind.
            if let Some(pub_unix) = remote_pub_unix {
                if running_commit_time > 0
                    && pub_unix + ROLLING_CLOCK_SKEW_SECS < running_commit_time as i64
                {
                    return UpdateDecision::Ahead;
                }
            }
            if remote_commit.is_none() && remote_version <= running_version {
                if remote_version < running_version {
                    UpdateDecision::Ahead
                } else {
                    UpdateDecision::UpToDate
                }
            } else {
                UpdateDecision::Available
            }
        }
    } else {
        // Explicit channel switch (or local dev build inspecting a channel).
        UpdateDecision::Available
    }
}

/// Resolve the direct Windows NSIS installer URL from `latest.json` for portable
/// installs, falling back to the channel's release page.
pub fn resolve_portable_installer_url_from_json(
    raw_json: &serde_json::Value,
    os: &str,
    arch: &str,
    fallback: &str,
) -> String {
    if os != "windows" {
        return fallback.to_string();
    }
    let key = format!("windows-{arch}-nsis");
    raw_json
        .get("platforms")
        .and_then(|p| p.get(&key))
        .and_then(|entry| entry.get("url"))
        .and_then(|u| u.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

fn build_update_info(update: &Update, channel: UpdateChannel) -> UpdateInfo {
    let release_url = channel_release_url(channel);
    let portable_installer_url = resolve_portable_installer_url_from_json(
        &update.raw_json,
        std::env::consts::OS,
        std::env::consts::ARCH,
        &release_url,
    );
    let commit = Version::parse(&update.version)
        .ok()
        .and_then(|v| extract_commit_from_build(v.build.as_str()).map(str::to_string));
    let notes = update
        .body
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let pub_date = update.date.map(|d| d.to_string());

    UpdateInfo {
        version: update.version.clone(),
        current_version: update.current_version.clone(),
        channel,
        notes,
        pub_date,
        commit,
        portable_installer_url,
        release_url,
    }
}

/// Spawn a lightweight periodic background update check (every 6 hours).
/// Uses a single async sleep — zero CPU overhead while idle.
pub fn spawn_periodic_check(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        const SIX_HOURS: Duration = Duration::from_secs(6 * 60 * 60);
        loop {
            tokio::time::sleep(SIX_HOURS).await;
            let current = settings::get_settings(&app);
            if !settings::update_checks_effectively_enabled(&current) {
                continue;
            }
            if let Some(mgr) = app.try_state::<UpdaterManager>() {
                let _ = mgr.check(&app, None).await;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_manifest_urls_derive_from_app_identity() {
        let base = app_identity::REPO_URL.trim_end_matches('/');
        assert_eq!(
            channel_manifest_url(UpdateChannel::Stable),
            format!("{base}/releases/latest/download/latest.json")
        );
        assert_eq!(
            channel_manifest_url(UpdateChannel::Dev),
            format!("{base}/releases/download/latest-dev/latest.json")
        );
        assert_eq!(
            channel_manifest_url(UpdateChannel::Nightly),
            format!("{base}/releases/download/latest-nightly/latest.json")
        );
        assert_eq!(
            channel_manifest_url(UpdateChannel::Weekly),
            format!("{base}/releases/download/latest-weekly/latest.json")
        );
    }

    #[test]
    fn extract_commit_parses_sha_prefix_and_bare_hex() {
        assert_eq!(
            extract_commit_from_build("sha.63b9c366b"),
            Some("63b9c366b")
        );
        assert_eq!(extract_commit_from_build("63b9c366b"), Some("63b9c366b"));
        assert_eq!(extract_commit_from_build("sha-48f4fd70"), Some("48f4fd70"));
        assert_eq!(extract_commit_from_build("build.123"), None);
        assert_eq!(extract_commit_from_build(""), None);
    }

    #[test]
    fn decide_update_stable_semver_and_ahead() {
        let v010 = Version::parse("0.10.0").unwrap();
        let v011 = Version::parse("0.11.0").unwrap();
        let v09 = Version::parse("0.9.6").unwrap();

        assert_eq!(
            decide_update(
                &v010,
                "aaaaaaaaa",
                1000,
                "stable",
                UpdateChannel::Stable,
                &v011,
                None
            ),
            UpdateDecision::Available
        );
        assert_eq!(
            decide_update(
                &v010,
                "aaaaaaaaa",
                1000,
                "stable",
                UpdateChannel::Stable,
                &v010,
                None
            ),
            UpdateDecision::UpToDate
        );
        assert_eq!(
            decide_update(
                &v010,
                "aaaaaaaaa",
                1000,
                "stable",
                UpdateChannel::Stable,
                &v09,
                None
            ),
            UpdateDecision::Ahead
        );
    }

    #[test]
    fn decide_update_rolling_commit_match_and_ahead_guard() {
        let v_cur = Version::parse("0.10.0").unwrap();
        let v_same = Version::parse("0.10.0-dev.42+sha.63b9c366b").unwrap();
        let v_newer = Version::parse("0.10.0-dev.43+sha.999999999").unwrap();
        let v_older = Version::parse("0.10.0-dev.41+sha.111111111").unwrap();

        // Exact same commit -> UpToDate
        assert_eq!(
            decide_update(
                &v_cur,
                "63b9c366b3ad1a1e95c507c0a4871d967ef398e6",
                2000,
                "dev",
                UpdateChannel::Dev,
                &v_same,
                Some(2000),
            ),
            UpdateDecision::UpToDate
        );

        // Newer commit on same rolling channel -> Available
        assert_eq!(
            decide_update(
                &v_cur,
                "63b9c366b3ad1a1e95c507c0a4871d967ef398e6",
                2000,
                "dev",
                UpdateChannel::Dev,
                &v_newer,
                Some(2500),
            ),
            UpdateDecision::Available
        );

        // Older rolling post -> Ahead (refuse downgrade)
        assert_eq!(
            decide_update(
                &v_cur,
                "63b9c366b3ad1a1e95c507c0a4871d967ef398e6",
                2000,
                "dev",
                UpdateChannel::Dev,
                &v_older,
                Some(1500),
            ),
            UpdateDecision::Ahead
        );

        // Explicit channel switch (dev -> stable) -> Available even if version <=
        assert_eq!(
            decide_update(
                &v_cur,
                "63b9c366b3ad1a1e95c507c0a4871d967ef398e6",
                2000,
                "dev",
                UpdateChannel::Stable,
                &v_cur,
                Some(1500),
            ),
            UpdateDecision::Available
        );
    }

    #[test]
    fn portable_installer_url_picks_windows_nsis_entry() {
        let json = serde_json::json!({
            "platforms": {
                "windows-x86_64-nsis": { "url": "https://example.invalid/app-x64-setup.exe" },
                "windows-aarch64-nsis": { "url": "https://example.invalid/app-arm64-setup.exe" }
            }
        });
        assert_eq!(
            resolve_portable_installer_url_from_json(
                &json,
                "windows",
                "x86_64",
                "https://fallback"
            ),
            "https://example.invalid/app-x64-setup.exe"
        );
        assert_eq!(
            resolve_portable_installer_url_from_json(
                &json,
                "windows",
                "aarch64",
                "https://fallback"
            ),
            "https://example.invalid/app-arm64-setup.exe"
        );
        assert_eq!(
            resolve_portable_installer_url_from_json(&json, "linux", "x86_64", "https://fallback"),
            "https://fallback"
        );
    }
}
