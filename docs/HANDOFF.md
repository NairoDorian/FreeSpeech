# Handoff

Rewritten at the end of every session (AGENTS.md, "Working as an agent
here"); `bun run brief` prints it. The history is in git.

## State on 2027-01-02

**FreeSpeech `main`** (`0.11.0`, pinned to `transcribe.cpp` `3cac337f` / `0.6.0-fork.3`, ggml `1.4.0`, TinyASR) is kicking off the **pure-Rust + GPUI (`gpui-kit = "=1.2.0"`) rewrite** documented in [`docs/2027-01-freespeech-gpui-master-plan.md`](2027-01-freespeech-gpui-master-plan.md). `src-tauri/` remains intact and shippable during Phases 0–5 while the new parallel workspace (`Cargo.toml`, `crates/fs-*`, `apps/*`, `xtask/`) comes up behind Kill-Gates 0–5. Upstream Handy and AIVORelay tracking stays active (`docs/upstream-watch.json`, `upstream-watch.yml`, and future `cargo xtask upstream`).

### In flight (2027-01-02)

- **Kill-Gate 0 PASSED:** `freespeech-spike` + `fs-platform` overlay/tray + `fs-core` + `xtask` all pass 40/40 tests (including `#[gpui_kit::test]` headless GPUI), `clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo xtask gate --check-fresh` (0 rebuilt GPUI units), `--list-devices` (RTX 4070 Vulkan + Iris Xe + CPU + WASAPI), `--self-test` (`uses_direct_composition: true`, `cold_reveal_ms: 2.84–3.19 ms`, `warm_median_ms: 1.18–1.38 ms`), and continuous 5 ms focus-steal monitoring (0 focus steals across 80 samples / 21 show-hide cycles over Notepad). All 33 Claude Sonnet/Opus 5.6 audit fixes applied.
- **Wave 1B / Phase 2 / Phase 5 Integration Queue:** `fs-settings`, `fs-store`, `fs-audio` (Noodle AVX2+FMA Multi-FFT + circular/linear/wave `ScopeEngine` + 11 Opus audit fixes + 6-primitive RT `no_allocation.rs`), and `fs-engine` (Multi-STT, TinyASR, live vocab, `audiocpp` seam) are audited and ready for sequential integration; `fs-app`, Phase 2 `fs-platform` OS modules, and Phase 5 `fs-update`/`fs-build-info`/NSIS are authoring in parallel Claude 5.6 worktrees.
- **Next:** Sequentially integrate, compile, test, clippy, commit & push each Wave 1B crate (`fs-settings` → `fs-store` → `fs-audio` → `fs-engine` → `fs-app`), Phase 2 `fs-platform` + `apps/cli`, Phase 3 `fs-ui` Ultimate Overlay + `apps/freespeech`, Phase 4 8-Workspace Shell, and Phase 5 updater/CI.

### Previous state (2027-01-01)

**FreeSpeech `main`** (`0.11.0`) moves to `transcribe.cpp` `3cac337f`
(release `0.6.0-fork.3`, ggml 1.4.0) and offers TinyASR.

### Done this session (2027-01-01)

- **Engine bump (`bb2e1d34` → `3cac337f`)** through
  `bun scripts/check-transcribe-deps.ts`.
- **TinyASR**: three packs in the catalog, downloaded from the engine's GitHub
  release, always on the CPU, live and in Multi-STT, custom words in streams.
  What was decided and why: `docs/TRANSCRIBE_CPP_INTEGRATION.md`, the
  2026-12-31 section.
- **Custom words in live Parakeet and Nemotron streams**: the engine takes them
  since `0ca4c37` (`stream_decodes_with_vocabulary`).
- **Dependencies** raised in `package.json` and `src-tauri/Cargo.toml`. Held:
  the Tauri / specta set and gtk (`docs/FORKS.md`), `windows*` and
  `webview2-com` (`update-deps.ts`), rusqlite 0.43 (`rusqlite_migration` 2.9.0).
- **Version 0.11.0**: changelog and release notes. The changelog had no section
  for 0.10.1; what that release shipped now stands under its own heading.

### Traps & notes (2027-01-01)

- **Never install a published installer over a local `build:fast` one without
  deleting `ggml-cuda.dll` first.** The published installer carries no CUDA
  module and leaves the old one in place, built for another ggml, and the app
  registers every module beside it at startup.
- The Release workflow stops on the red `nix-build` check (bun2nix cannot read
  `bun.lock`): dispatch it with `skip_ci_check=true`.
- GitHub's macOS runners were not available for the builds of 12-24 and 12-26:
  `gh run rerun <id> --failed` repeats only the failed jobs.

- The packs download from `NairoDorian/transcribe.cpp` release `0.6.0-fork.1`:
  deleting that release or its files breaks them for every installed version.
- Their speed and accuracy scores are provisional (`scripts/gen_catalog.py`).
- `scripts/mirror_models.py` fetches from Hugging Face only: run without
  `--only`, it fails on these packs.

### Previous state (2026-12-26)

**FreeSpeech `main`** (`0.10.1`) is pinned to `transcribe.cpp` 0.6.0
(`bb2e1d34`, code fixes in `957e07ee`: CUDA graph eviction locking, conformer
GLU strided sigmoid cleanup, `align.cpp` `run_on_threads`, deadlock-free
Earshot v1/v2 barrier abort, SIMD bounds and zero-bin magnitude fixes, Parakeet
`token_confidence` NaN/Inf guards, `KaldiFbankFrontend` `n_threads`
propagation, non-pow2 `pad_mode == "none"`, `RealFftPow2::ready()` guards, and
C ABI `catch (...)`).

### Done this session (2026-12-26)

- **Engine bump (`60a7c1af` → `bb2e1d34`):**
  - Updated `src-tauri/Cargo.lock` via `bun scripts/check-transcribe-deps.ts`
    (only the 3 `transcribe-cpp*` `source` lines moved; `check:no-downgrade`
    green).
  - Documented the update in `docs/TRANSCRIBE_CPP_INTEGRATION.md`.
  - Verified `bun run precommit:full`, built CUDA+Vulkan+CPU via
    `bun run build:fast` with offline `GGML_VULKAN_SHADERC_SOURCE_DIR`, and
    installed `FreeSpeech_0.10.1_x64-setup.exe /S` locally into
    `C:\Users\Z\AppData\Local\FreeSpeech\`.

### Previous state (2026-12-24)

**FreeSpeech `main`** (`0.10.1`) is pinned to `transcribe.cpp` 0.6.0
(`60a7c1af`, `ggml` 1.3.0 `1b7fc2e9` with runtime `shaderc` v2026.4, refreshed
patches `0101`/`0102`/`0103`, dependency refreshes across Rust/npm/Python/CI/
`clang-format 23.1.8`, and relocked `scripts/envs/*`).

### Done this session (2026-12-24)

- **Engine bump (`d89b743a` → `60a7c1af`):**
  - Updated `src-tauri/Cargo.lock` via `bun scripts/check-transcribe-deps.ts`
    with zero downgrades (`bun run check:no-downgrade` green).
  - Updated `sccache` `0.22.0` → `0.23.0` and `bun` canary
    `1.5.0-canary.1+83f125802` → `1.5.1-canary.1+f4d77acea`.
  - Documented the `ggml v1.3.0` `GGML_VULKAN_SHADERC_SOURCE_DIR` offline
    workaround in `docs/TRANSCRIBE_CPP_INTEGRATION.md`.
  - Verified `bun run precommit:full`, `bun run build:fast`, and installed
    `FreeSpeech_0.10.1_x64-setup.exe /S` locally into
    `C:\Users\Z\AppData\Local\FreeSpeech\`.

### Previous state (2026-12-14)

**FreeSpeech `main`** is updated to `transcribe.cpp` 0.6.0 (`48f4fd70`, ggml
1.2.0, Earshot 2.0.0 default VAD, mel/Parakeet CPU performance passes, and CUDA
pool-trim capture lock) and now ships a full Rust-managed multi-channel
auto-updater, compile-time build provenance, upgraded About/Footer update UI,
and a Noodle-inspired multi-channel build/release/publishing pipeline with
build provenance attestations and post-publish verification.

### Done this session

- **Updated `transcribe-cpp` engine pin to `48f4fd70` (`1b63016fa`):**
  - Moved `transcribe-cpp`, `transcribe-cpp-sys`, and `transcribe-cpp-types` in
    `src-tauri/Cargo.lock` from `c5d6ebe0` to `48f4fd70` with zero downgrades.
  - Built and verified on the CPU lane (`audio_toolkit::vad` 8/8 pass,
    `vad_speech_clock_probe` 2/2 pass) and updated
    `docs/TRANSCRIBE_CPP_INTEGRATION.md`.
- **Rust multi-channel auto-updater, build provenance & UI (`b68c96d53`):**
  - Embedded compile-time provenance (`APP_BUILD_COMMIT`,
    `APP_BUILD_COMMIT_TIME`, `APP_BUILD_CHANNEL`, `APP_BUILD_TARGET`) in
    `src-tauri/build.rs` and `src-tauri/src/build_info.rs`, exposed via
    `get_build_info`.
  - Built `src-tauri/src/updater.rs` (`UpdaterManager`, `UpdateStatus`,
    `UpdateStatusEvent`) and `src-tauri/src/commands/updater.rs` supporting
    `Stable`, `Weekly`, `Nightly`, and `Dev` channels, commit/timestamp-aware
    `decide_update`, 3-try transient 404/5xx backoff, local dev-build
    protection, active-recording safety guard (before download and before
    installer handoff), portable installer deep-linking, and a 6-hour periodic
    background check.
  - Added `UpdateChannel` (`update_channel`) to `src-tauri/src/settings.rs`,
    `change_update_channel_setting` to `src-tauri/src/shortcut/mod.rs`, and
    regenerated `src/bindings.ts` and `tests/harness/fixtures.generated.ts`.
  - Upgraded `AboutSettings.tsx` (version + short commit + channel + Copy
    diagnostics button, dedicated Updates group with `UpdateChecksToggle`,
    `UpdateChannelSelector`, `ShowWhatsNewOnUpdate`, inline status and actions)
    and `UpdateChecker.tsx` (footer status + Update Details dialog with version
    diff, channel badge, scrollable release notes, portable/dev-build actions,
    and inline install error banner).
  - Synced all new i18n keys across all 29 locales (`1633` keys, 28/28 pass)
    and added Playwright coverage (`35/35` pass).
- **Release pipeline, atomic rolling channels & CLI (`scripts/release/*`, `.github/workflows/*`):**
  - Created `scripts/release/manifest-lib.ts`, `src/lib/releaseManifest.test.ts`,
    `scripts/release/build-updater-manifest.ts` (18-key Tauri v3 `latest.json`
    - arch-qualified macOS tarballs + `SHA256SUMS.txt`),
      `scripts/release/publish-rolling-release.ts` (atomic staging draft,
      compare-API changelog, 30s draft-reversion watch loop, stale draft cleanup),
      `scripts/release/verify-published.ts` (retry, schema/minisign/HEAD 200
      checks, `SHA256SUMS.txt`, `gh attestation verify`), and `scripts/release.ts`
      (`bun run release:check` / `bun run release:prepare`).
  - Upgraded `.github/workflows/build.yml` (`timeout-minutes: 90`, `channel`
    input -> `FREESPEECH_RELEASE_CHANNEL`, `.sig` and macOS `.app.tar.gz{,.sig}`
    artifact uploads), `.github/workflows/main-build.yml` (`dev` lane +
    `publish-dev` job with `actions/attest-build-provenance` v4, skipping
    cleanly if `TAURI_SIGNING_PRIVATE_KEY` is unset), and
    `.github/workflows/release.yml` (concurrency guard, `publish` &
    `skip_ci_check` inputs, tag-exists & CI check, `src/content/release-notes`
    body & `latest.json` injection, `finalize-release` with `SHA256SUMS.txt` +
    attestations + optional publish & smoke check).
  - Added `.github/workflows/publish-channel.yml`, `channel-nightly.yml` (daily
    03:00 UTC), and `channel-weekly.yml` (Monday 03:30 UTC).
  - Documented the release and updater architecture in
    `docs/RELEASE_AND_UPDATER.md`.

### Waiting on the owner

- **Official stable release:** `APP.version` remains `0.10.0` (no public tag or
  release was published). When ready for the next stable release, run
  `bun run release:prepare <next-version>` and dispatch the `Release` workflow.
- **Pre-existing stash:** `stash@{0}` in `Handy_V2` was left untouched.

### Traps & notes

- **Known pre-existing CI issue (`nix build check`):** `bun2nix 2.1.2` fails to
  parse Bun 1.5's `bun.lock` (`docs/KNOWN_ISSUES.md:76`). Do not downgrade Bun.
- **Solid 2 `onSettled` cleanup:** return a cleanup function from `onSettled`
  rather than calling `onCleanup` inside `onSettled` (Solid 2 throws
  `CLEANUP_IN_FORBIDDEN_SCOPE`).
- **Playwright tagged-union fixtures:** `tests/harness/generate-fixtures.ts`
  reduces tagged-object unions to the first literal string, so commands
  returning tagged unions (`get_update_status`, `check_for_update`,
  `get_language_status`) live in `tests/harness/tauri-mock.js`.
