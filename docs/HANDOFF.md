# Handoff

Rewritten at the end of every session (AGENTS.md, "Working as an agent
here"); `bun run brief` prints it. The history is in git.

## State on 2026-12-14

**FreeSpeech `main`** is updated to `transcribe.cpp` 0.6.0 (`c5d6ebe0`, ggml
1.2.0), the newest toolchain / `rtk` / npm / Cargo / Playwright dependencies,
an 80-model catalog, the R2T2 live-streaming dropped-sentences fix, full
upstream `cjpais/Handy` intake through `da0efb5e` (v0.10.3+), local-only
`AIVORelay` audio capture hardening, and `audio.cpp` engine ports.

### Done this session

- **Fixed live-streaming sentence/block drops (R2T2 + app finalization):**
  - **Engine (`NairoDorian/transcribe.cpp` `main` `dcf35d6a`):** fixed
    `src/arch/qwen3_asr/r2t2-stream.cpp` and `qwen3_asr.h` (gated warm-up
    `fixed_text` emission on `chunk_id >= k_unfixed_chunk_num`, added monotonic
    `locked_prefix_raw`, trimmed trailing ASCII space before commit, enabled
    `decode_rollback_prefix` UTF-8 `U+FFFD` guard on `final_flush`, dynamic
    full decode budget `max_new_tokens = 0` on `final_flush`, and scaled
    non-final coalesced backlog ticks up to 256 tokens).
  - **FreeSpeech (`src-tauri/src/managers/transcription.rs`):**
    `StreamCmd::Finalize` reads `final_stream_text(&text)` (`&text.full`)
    instead of `text.display()` and delivers `(&finalized_text, "")` to
    `notify_stream_text_sink` and `DirectStreamWriter`; `StreamCmd::Feed` also
    wakes on `update.result_changed` and reconciles `(committed, tentative)`
    against `text.full` on UTF-8 char boundaries (`reconcile_stream_display`),
    covered by 3 new unit tests.
- **Engine `audio.cpp` ports + dependency refresh (`NairoDorian/transcribe.cpp` `309734eb`, `c5d6ebe0`):**
  - Ported `audio.cpp #1616` (`patches/ggml/0105-vulkan-uma-prefer-host-cached.patch`):
    prefer `eDeviceLocal | eHostVisible | eHostCoherent | eHostCached` on UMA
    Vulkan devices so ggml 1.2.0's `ggml_vk_buffer_host_read_direct` uses
    zero-copy cached reads.
  - Ported `audio.cpp #1654` (`src/arch/cohere_v2/{align.h,align.cpp,model.cpp}`):
    parallelized host CTC `log_softmax_stats` normalization across `s->n_threads`.
  - Verified `src/arch/parakeet/model.cpp` already splits words cleanly after
    lone SentencePiece `▁` tokens (`audio.cpp #1555` not needed).
  - Bumped `transcribe-fork` Rust (`serde* 1.0.230`, `cc 1.14.0`,
    `find-msvc-tools 1.18`) and TypeScript (`koffi 3.5.0`, `@types/node 26.6.12`,
    `typescript 7.2.0-dev.20261214.1`) dependencies.
  - Fetched `C:/Users/Z/Downloads/PROJECTS/audiocpp-fork` (`upstream/main` at
    `9f1da8d3`, local branches preserved).
- **Verified RNNoise & VAD backend ownership in FreeSpeech:**
  - Confirmed RNNoise runs via `transcribe_cpp::Denoiser`
    (`src-tauri/src/audio_toolkit/audio/denoise.rs`; no `nnnoiseless` crate)
    and VAD runs via `transcribe_cpp::VadGate` / `score_frames`
    (`src-tauri/src/audio_toolkit/vad/{gate,mod}.rs`; no Rust `earshot` crate),
    with `enable_vad: false` in `transcription.rs` so capture owns VAD once.
- **Adapted FreeSpeech to `transcribe.cpp` 0.6.0 (`c5d6ebe0`) and bumped all deps:**
  - Added `transcribe-cpp-types` to `[patch.crates-io]` and
    `scripts/check-transcribe-deps.ts`, added 7 new 0.6.0 architectures to
    `KNOWN_ARCHES`, mapped `nemotron-labs-unified-asr` to `ParakeetBuffered`,
    refreshed `catalog.json` to 80 models (hiding non-ASR auxiliary models and
    duplicate `handy-computer/parakeet-ultra-gguf`), and added Kyrgyz (`ky`) to
    `src/lib/constants/languages.ts`.
  - Bumped Bun (`1.5.0-canary.1`), `rtk` (`dev-1.4.0-rc.723`), Playwright
    Chromium (`r1259`), frontend deps (`solid-js` 2.0.5, `vite` 8.4.3, `oxlint`
    1.98.0, `i18next` 27.2.12, `typescript` 7.2.0-dev.20261214.1,
    `@tauri-apps/api` 3.0.0-alpha.4), and 80+ Cargo crates.
  - Added `"windows"` to `CARGO_MAJOR_LOCKED`, held `specta` /
    `specta-typescript` / `tauri-specta` in `CARGO_VERSION_LOCKED` alongside
    Tauri `alpha.6`, and fixed `bunLockDowngrades` (`scripts/lib/lock-downgrades.ts`)
    to compare per install-tree key.
- **Manual upstream `cjpais/Handy` intake through `da0efb5e` (`git merge -s ours`):**
  - Ported `e95d4888` (loopback `no_proxy` direct HTTP client in `llm_client.rs`
    - unit test), `ac669351` (fast macOS CoreAudio mute/unmute with `osascript`
      fallback in `managers/audio.rs` + macOS test), `7f9626b3` (overlay
      `@supports not (color: color-mix(...))` fallbacks in
      `RecordingOverlay.css`), and `c271a64a` (tray-off / start-hidden behavior,
      `is_no_tray_flag_set` command + regenerated `src/bindings.ts`, SolidJS
      `StartHidden.tsx` & `ShowTrayIcon.tsx`, `tray::startup_tests`, and all 29
      locales with `{{app}}` interpolation).
  - Already covered: `05efc5fc` (`pulseaudio 0.3.2`), `48b327ab` (localized
    cancel `aria-label`), `792625e9` / `81acb85c` / `fd913672` (`transcribe-cpp`
    0.6.0 + catalog), `f33718be` / `9052b74c` (`granite_speech5_ctc` /
    `cohere_v2`). `da0efb5e` (Handy's private RPM GPG key) is N/A.
- **CI fixes (Playwright + Rust tests):**
  - Mocked `is_no_tray_flag_set: false` in `tests/harness/tauri-mock.js` and
    added `settingsOverrides: { show_tray_icon: true }` for the `Start Hidden`
    toggle reachability test in `tests/settings-window.spec.ts` (matching Handy
    `c271a64a`'s tray-off gating).
  - Stripped `.cargo/config.toml` / `src-tauri/.cargo/config.toml`
    (`target-cpu=native`) before `swatinem/rust-cache@v2` in
    `.github/workflows/test.yml` (mirroring `build.yml` and `gpu-backends.yml`)
    with `key: baseline-cpu-v1` to eliminate cross-runner `SIGILL` crashes on
    restored build-script caches, and added `.github/workflows/test.yml` to the
    workflow's path triggers.
- **Local-only `MaxITService/AIVORelay` review (`3ec9e481`) & audio capture hardening:**
  - Pulled `C:/Users/Z/Downloads/PROJECTS/STT_BRAIN_TTS/AIVORelay` to `1.0.60`
    (`3ec9e481`), refreshed `docs/COUSIN_AIVORELAY_TRACKER.md`, and advanced
    `docs/upstream-watch.json`.
  - Ported strictly local capture fixes (`3619105c` + Handy `8de12e54`,
    `83440662`, `fec8cbbb`) into `src-tauri/src/audio_toolkit/audio/recorder.rs`:
    500 ms WASAPI RDP capture buffer with fallback to `BufferSize::Default`,
    10-second `OPEN_TIMEOUT` for slow Bluetooth headsets, actionable WASAPI
    HRESULT / exclusive-mode error messages + uncontended `try_lock()` error
    detail capture, and 3 new unit tests in `recorder/tests.rs`. (Skipped all
    cloud/online STT providers; local Whisper pause-splitting `178b7caa` is
    already handled natively by `transcribe.cpp` 0.6.0.)

### Waiting on the owner / upstream

1. **`tauri-apps/plugins-workspace#3863`** (_update tauri crates to
   3.0.0-alpha.7 and rfd to 0.18_): do **not** delete
   `NairoDorian/tauri-specta-v3` until `#3863` merges. Once merged, move Tauri
   to `alpha.7`/`alpha.6`/`alpha.5`, replace deprecated `gtk-layer-shell 0.8.2`
   with direct `libgtk-layer-shell.so.0` C FFI + `gtk ^0.19.0`, and switch to
   published `tauri-specta 2.0.0-rc.30` (removing the 257 `#[specta::specta]`
   attributes and adding `?` to `specta_builder.mount_events(app)?`).
2. **Earshot 2.0.0 VAD (`audio.cpp #1519`):** dedicated future engine follow-up
   (~2,300 lines of new C++ + SIMD kernels + `earshot2_vad` weights) if we want
   to upgrade `transcribe-fork`'s embedded Earshot 1.2.2.
3. **CUDA add-on rebuild:** rebuild the CUDA add-on for engine `c5d6ebe0`
   (0.6.0 / ggml 1.2.0) before the next release.
4. **A Mac** to try the overlay ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
5. **The Nix check** stays red until `bun2nix` reads Bun's current lockfile.

### Verified, and how

- **`transcribe-fork` (`dcf35d6a` → `c5d6ebe0`):**
  - `scripts/ci/clang-format.sh --check`: clean across all 455 C/C++ files.
  - `bindings/typescript`: `npm install && npm run build` clean.
  - Release CMake build + CTest: 83/83 passed (82 passed, 1 skipped),
    `tests/lint_teardown.cmake` passed.
  - Real R2T2 (`r2t2-q4_k_m.gguf`) CLI smoke tests: `samples/fleurs-fr.wav`
    and `samples/dots.wav` (offline vs 320 ms stream vs 4–5 s coalesced feeds)
    produced byte-for-byte identical transcripts with zero dropped sentences.
  - Rust workspace unit, doc, and integration tests (`-- --test-threads=1`):
    100% passed.
- **FreeSpeech (`Handy_V2`):**
  - `bun scripts/cargo-cpu.ts run -- --list-models`: exited 0 and regenerated
    `src/bindings.ts`.
  - `bun run check:model-languages`: 102 frontend intents, all catalog codes
    covered.
  - `bun run precommit:full` (CPU lane): all 13 steps passed (identity,
    lockfiles, no-downgrade, 29-locale translations, oxlint, `tsc -b`, 75
    frontend unit tests, prettier + rustfmt, `cargo clippy --all-targets`,
    full Rust unit + integration test suite, repomix).
  - `bun run test:playwright`: 34/34 passed.
  - `bun run upstream:status`: 0 Handy commits and 0 AIVORelay commits
    unreviewed.

### Traps found

- **Always pass `-- --test-threads=1` for local `cargo test` in
  `transcribe-fork`**: parallel `moonshine_streaming` / `sava` CPU tests
  oversubscribe ggml's threadpool and stall for 24+ minutes.
- **Use `scripts/lib/cpu-lane.ts` env vars** (`TRANSCRIBE_MODEL_SET=full`,
  `TRANSCRIBE_CMAKE_ARGS=-DTRANSCRIBE_CUDA=OFF`,
  `TRANSCRIBE_CACHE_DIR=.../cpu-only`) when running `bun run precommit:full`
  locally to hit the CPU cache and avoid 189 CUDA `.cu` compiles.
- **`cargo update -p transcribe-cpp`** does not cross a `0.x` minor boundary
  (`0.5.2` → `0.6.0`); use `--precise 0.6.0` when crossing a minor on a git
  patch.
- **Pre-existing `stash@{0}`** (`WIP on Handy_Multi_STT...`) was preserved
  untouched.
