# Handoff

Rewritten at the end of every session (AGENTS.md, "Working as an agent
here"); `bun run brief` prints it. The history is in git.

## State on 2026-12-14

**FreeSpeech `main`** is updated to `transcribe.cpp` 0.6.0 (`dcf35d6a`, ggml
1.2.0), the newest toolchain / `rtk` / npm / Cargo / Playwright dependencies,
an 80-model catalog, and fixes for the R2T2 live-streaming dropped-sentences
bug (in both the engine fork and FreeSpeech).

### Done this session

- **Fixed live-streaming sentence/block drops (R2T2 + app finalization):**
  - **Engine (`NairoDorian/transcribe.cpp` `main` `dcf35d6a`):** fixed
    `src/arch/qwen3_asr/r2t2-stream.cpp` and `qwen3_asr.h`:
    - gated `fixed_text` emission on `chunk_id >= k_unfixed_chunk_num` (no
      premature warm-up commits on ticks 0–1 before prefix conditioning starts);
    - added monotonic `R2T2StreamState::locked_prefix_raw`, trimmed trailing
      ASCII whitespace before committing, and enabled `decode_rollback_prefix`'s
      `U+FFFD` UTF-8 boundary guard on `final_flush`;
    - passed `max_new_tokens = 0` (full dynamic decode budget) on `final_flush`
      and scaled non-final ticks covering `> 800 ms` of coalesced audio up to
      256 tokens instead of truncating at 32 tokens.
  - **FreeSpeech (`src-tauri/src/managers/transcription.rs`):**
    - `StreamCmd::Finalize` now reads `final_stream_text(&text)` (`&text.full`)
      instead of `text.display()`, and passes `(&finalized_text, "")` to
      `notify_stream_text_sink` and `DirectStreamWriter` so frozen append-only
      `committed` prefixes never drop trailing sentences at stop.
    - `StreamCmd::Feed` now also triggers on `update.result_changed` and
      reconciles `(committed, tentative)` against `text.full` via
      `reconcile_stream_display` on UTF-8 char boundaries.
    - Added 3 unit tests covering normal prefix pass-through, diverged ASCII /
      French UTF-8 / CJK feed reconciliation, and `final_stream_text` recovery
      when `committed` froze and `tentative` cleared.
- **Adapted FreeSpeech to `transcribe.cpp` 0.6.0 (`dcf35d6a`):**
  - Added `transcribe-cpp-types` to `[patch.crates-io]` (`src-tauri/Cargo.toml`)
    and `scripts/check-transcribe-deps.ts`; locked all three `transcribe-cpp*`
    crates to `0.6.0` (`dcf35d6a`) with zero `[[patch.unused]]`.
  - Added the 7 new 0.6.0 architectures (`cohere_v2`, `granite_speech5_ctc`,
    `nemotron3_diar`, `ecapa_tdnn`, `sava`, `silero_vad`, `smart_turn`) to
    `KNOWN_ARCHES` (`src-tauri/src/managers/model_capabilities.rs`).
  - Mapped `nemotron-labs-unified-asr` to
    `NativeStreamingLatencyKind::ParakeetBuffered` (`src-tauri/src/managers/model.rs`)
    with a unit test.
  - Refreshed `src-tauri/src/catalog/catalog.json` to 80 models (adding Cohere
    Transcribe 2.0 / 2.0 nano, GigaAM v4 / Multilingual v2, Granite Speech 5.0
    TurboCTC / NC, Nemotron Labs Unified ASR 0.6B, and Orukeet; hiding non-ASR
    auxiliary models and duplicate `handy-computer/parakeet-ultra-gguf`),
    hardened `pure_diarization_models_are_not_downloadable` in `catalog/mod.rs`,
    and added Kyrgyz (`ky`) to `src/lib/constants/languages.ts`.
- **Bumped all dependencies to latest (prerelease included):**
  - Toolchain & tooling: Bun `1.4.6-canary.1` → `1.5.0-canary.1+83f125802`,
    `rtk` `dev-1.3.0-rc.678` → `dev-1.4.0-rc.723`, Playwright Chromium `r1259`.
  - Frontend: `solid-js` / `@solidjs/web` `2.0.5`, `vite` `8.4.3`, `typescript`
    `7.2.0-dev.20261214.1`, `oxlint` `1.98.0`, `i18next` `27.2.12`,
    `@playwright/test` `1.67.0-alpha-2026-12-14`, `@tauri-apps/api`
    `3.0.0-alpha.4`, etc.
  - Backend: bumped 80+ crates (`serde` `1.0.230`, `serde_json` `1.0.157`,
    `tokio` `1.54.2`, `chrono` `0.4.46`, `zip` `9.9.0`, `rand` `0.10.5`,
    `rubato` `5.1.1`, `sha2` `0.11.3`, `sysinfo` `0.40.5`, `handy-keys` `0.3.6`,
    `opusic-sys` `0.7.9`, etc.).
  - Added `"windows"` to `CARGO_MAJOR_LOCKED` (keeping `^0.62` aligned with
    `webview2-com` / `windows-core` rather than jumping to `0.101.0`), added
    `specta` / `specta-typescript` / `tauri-specta` to `CARGO_VERSION_LOCKED`
    while Tauri stays on `alpha.6`, and fixed `bunLockDowngrades` in
    `scripts/lib/lock-downgrades.ts` to compare per install-tree key (matching
    `Cargo.lock`'s per-edge behavior so dropping `@rolldown/binding-wasm32-wasi`
    on the `vite 8.4.3` upgrade is not falsely flagged as an `@emnapi/*`
    downgrade).

### Waiting on the owner / upstream

1. **`tauri-apps/plugins-workspace#3863`** (_update tauri crates to
   3.0.0-alpha.7 and rfd to 0.18_): once merged, bump the Tauri 3 family to
   `alpha.7`/`alpha.6`/`alpha.5`, replace the deprecated `gtk-layer-shell 0.8.2`
   crate with direct C FFI to `libgtk-layer-shell.so.0` + `gtk ^0.19.0`, and
   retire `NairoDorian/tauri-specta-v3` onto published `tauri-specta 2.0.0-rc.30`
   (removing the 257 `#[specta::specta]` attributes and handling `Result` from
   `specta_builder.mount_events(app)?`).
2. **CUDA add-on rebuild:** rebuild the CUDA add-on for engine `dcf35d6a`
   (0.6.0 / ggml 1.2.0) before the next release.
3. **A Mac** to try the overlay ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
4. **The Nix check** stays red until `bun2nix` reads Bun's current lockfile.

### Verified, and how

- **`transcribe-fork` (`dcf35d6a`):**
  - `scripts/ci/clang-format.sh --check`: clean across all 455 C/C++ files.
  - Release CMake build + CTest: 83/83 passed (82 passed, 1 skipped),
    `tests/lint_teardown.cmake` passed.
  - Real R2T2 (`r2t2-q4_k_m.gguf`) CLI smoke tests: `samples/fleurs-fr.wav`
    (offline vs 320 ms stream vs 320 ms / 4000 ms coalesced feed) and
    `samples/dots.wav` (offline vs 320 ms / 5000 ms coalesced feed) produced
    byte-for-byte identical transcripts with zero dropped sentences.
  - `cargo test --workspace` (CPU): 100% passed across all unit, integration,
    and doc tests.
- **FreeSpeech (`Handy_V2`):**
  - `bun run check:model-languages`: all catalog codes map to 102 frontend
    intents.
  - `bun run check:no-downgrade` and `bun install --frozen-lockfile --dry-run`:
    green.
  - `bun run precommit:full`: green (identity, lockfiles, no-downgrade,
    translations, oxlint, `tsc -b`, frontend unit tests, prettier + rustfmt,
    repomix, `cargo clippy --all-targets`, and `cargo test --all-targets`).

### Traps found

- **Running `cargo test --workspace` in `transcribe-fork` without
  `-- --test-threads=1`** when local models are present runs 3 CPU
  `moonshine_streaming` tests (`tests/streaming.rs`, 24 min) and 5 CPU `sava`
  tests (`tests/turn.rs`, 2 min) concurrently, causing severe ggml threadpool
  oversubscription. Pass `-- --test-threads=1` for local Rust integration runs
  in `transcribe-fork`.
- **`cargo update -p transcribe-cpp`** does not cross a `0.x` minor boundary
  (`0.5.2` → `0.6.0`) even with `version = "*"`; use
  `cargo update -p transcribe-cpp --precise 0.6.0` (or a full `cargo update`)
  when crossing a minor version on a git patch.
- **`tauri 3.0.0-alpha.7`** moved Linux to `gtk ^0.19` (`gtk-sys 0.19`), which
  conflicts with both `tauri-plugin-dialog` (`rfd ^0.17` → `gtk-sys 0.18`,
  waiting on `plugins-workspace#3863`) and the deprecated `gtk-layer-shell
0.8.2` crate (`gtk ^0.18`).
- **`tauri-specta 2.0.0-rc.30`** requires `tauri::ipc::CommandMetadata` (added
  in `tauri 3.0.0-alpha.7`), so `specta` / `specta-typescript` / `tauri-specta`
  must stay pinned with `=` in `CARGO_VERSION_LOCKED` until Tauri moves to
  `alpha.7`.
- **Pre-existing `stash@{0}`** (`WIP on Handy_Multi_STT...`) was preserved
  untouched.
