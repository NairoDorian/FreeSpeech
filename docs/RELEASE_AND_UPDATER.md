# Release Pipeline & Multi-Channel Auto-Updater

FreeSpeech ships across four release channels backed by signed Tauri v3 updater
manifests (`latest.json`), SHA-256 checksums (`SHA256SUMS.txt`), and GitHub
Build Provenance Attestations (`actions/attest-build-provenance`).

## Release Channels

| Channel   | GitHub Release Tag | Cadence                         | Manifest Endpoint                               |
| --------- | ------------------ | ------------------------------- | ----------------------------------------------- |
| `stable`  | `vX.Y.Z`           | Manual dispatch (`Release`)     | `/releases/latest/download/latest.json`         |
| `weekly`  | `latest-weekly`    | Monday 03:30 UTC (or dispatch)  | `/releases/download/latest-weekly/latest.json`  |
| `nightly` | `latest-nightly`   | Daily 03:00 UTC (or dispatch)   | `/releases/download/latest-nightly/latest.json` |
| `dev`     | `latest-dev`       | Every green `main` branch build | `/releases/download/latest-dev/latest.json`     |

- **OS installer versions stay strictly numeric (`X.Y.Z`)** in `src-tauri/tauri.conf.json`
  so Windows MSI (WiX), NSIS, macOS DMG, DEB, and RPM always bundle cleanly.
- **Rolling channel manifests** use SemVer prerelease + commit metadata
  (`<base>-<channel>.<commitCount>+sha.<shortSha>`) in `latest.json`, which
  `semver::Version` parses cleanly while giving the updater exact commit identity.
- **Channel promotion (`nightly`, `weekly`)** promotes the signed artifacts from
  `latest-dev` via `.github/workflows/publish-channel.yml` rather than rebuilding
  identical commits across 7 runners, and skips cleanly if already at the same commit.

## Compile-Time Build Provenance

`src-tauri/build.rs` embeds four compile-time variables into every binary
(`src-tauri/src/build_info.rs`), surfaced via `commands::system::get_build_info`:

- `APP_BUILD_COMMIT` — full Git commit SHA (`short_commit` is the 9-char prefix)
- `APP_BUILD_COMMIT_TIME` — Unix epoch timestamp of `HEAD`
- `APP_BUILD_CHANNEL` — `stable`, `dev`, `nightly`, `weekly`, or `local` (read from
  `<ENV_PREFIX>RELEASE_CHANNEL`)
- `APP_BUILD_TARGET` — Rust target triple

The **About** page renders `v<version> · <short_commit> · <channel>` alongside a
one-click **Copy** button that copies full build and native-engine diagnostics.

## Rust-Managed Auto-Updater (`src-tauri/src/updater.rs`)

All update checks, downloads, cryptographic minisign verification, and restarts
are owned by `UpdaterManager` in Rust and exposed via typed Tauri Specta commands
(`get_update_status`, `check_for_update`, `install_update`) and `UpdateStatusEvent`:

- **Multi-channel routing:** selects the endpoint dynamically from `app_identity::REPO_URL`
  and `settings.update_channel` (`stable` by default).
- **Commit- and timestamp-aware comparisons (`decide_update`):** matches commit
  SHAs across channels so rolling builds never loop on the same commit, guards
  against downgrading a newer local/rolling build (`UpdateStatus::Ahead`), and
  allows explicit channel switches in either direction.
- **Transient 404/5xx retry:** retries transient HTTP failures (`1s`, `2s` backoff)
  so a rolling tag swap never surfaces a spurious error.
- **Local development build protection:** debug builds and `CHANNEL == "local"`
  builds can inspect any channel (`UpdateStatus::DevBuild`) and open the release
  page, but refuse to self-overwrite.
- **Active-recording safety guard:** refuses to begin downloading or hand off to
  the OS installer while `AudioRecordingManager::is_recording()` is true, keeping
  the pending update ready until dictation finishes.
- **Portable install support:** detects portable installs and offers the direct
  platform NSIS installer link from `latest.json` instead of in-place self-update.
- **Periodic background check:** a single async task checks every 6 hours while
  update checks are enabled (zero polling overhead when idle).

## Atomic Rolling Publishing & Verification

Rolling channels are published through three Bun scripts under `scripts/release/`:

1. [`scripts/release/build-updater-manifest.ts`](../scripts/release/build-updater-manifest.ts) —
   stages cross-platform installers and signed updater payloads (qualifying macOS
   `.app.tar.gz` filenames by architecture so arm64 and x64 never collide), validates
   every minisign `.sig` sidecar, generates the 18-key Tauri v3 `latest.json`, and
   writes `SHA256SUMS.txt`.
2. [`scripts/release/publish-rolling-release.ts`](../scripts/release/publish-rolling-release.ts) —
   uploads all assets to a staging draft `<tag>-next-<rand8>`, builds a compare-API
   changelog, deletes the previous live tag/release, promotes the draft to `<tag>`
   (`prerelease: true`, `make_latest: "false"`), watches 30 seconds for GitHub's
   occasional draft-reversion quirk, and cleans up stale staging drafts.
3. [`scripts/release/verify-published.ts`](../scripts/release/verify-published.ts) —
   verifies the live release with transient 404 retry: `latest.json` schema, base64
   minisign signatures, HTTP 200 `HEAD` on every platform URL, `SHA256SUMS.txt`,
   expected commit SHA, and `gh attestation verify` build provenance.

## Cutting a Stable Release

```bash
bun run release:check             # verify versions, identity, notes, tag, and main CI
bun run release:prepare 0.11.0    # bump app-meta + mirrors and scaffold release notes
```

Then edit `src/content/release-notes/0.11.0.md`, run `bun run precommit:full` and
`bun run test:playwright`, commit and push to `main`, and dispatch the **Release**
workflow (creates a verified draft with `SHA256SUMS.txt`, enriched `latest.json`,
CUDA add-ons, and build provenance attestations; set `publish: true` to publish
and smoke-verify automatically).
