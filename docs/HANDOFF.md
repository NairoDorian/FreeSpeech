# Session Handoff — FreeSpeech GPUI Ultimate

_Updated: 2027-01-02 (`7ecd717f4` on `origin/main`)_

## Where the Repo Stands

- **Branch:** `main` synced with `origin/main` through `7ecd717f4`.
- **Companion repos:**
  - `C:/Users/Z/Downloads/PROJECTS/audiocpp-rs`: updated & pushed to `origin/main` at `35bb15d4850da8df1ee9445900526c1d7e11527d` (`audio.cpp` `e1f9ed3a`, C ABI `0.8.0` with `audiocpp_cancel_session` + thread-safe `Session::cancel_handle()`).
  - `C:/Users/Z/Downloads/PROJECTS/transcribe-fork`: pinned at `3cac337ff0b8920628d44733d11ad71cd08e7384` (`transcribe-cpp` `0.6.0-fork.3`, `ggml 1.4.0`, TinyASR).
- **Legacy Tauri app (`src-tauri/`, `src/`, `package.json`, `bun.lock`):** preserved untouched pending explicit Phase 6 cutover approval.

## Completed & Verified (Waves A–E + Build Speed Overhaul)

1. **Wave B1 (`8408ca344`, `audiocpp-rs` `35bb15d`):** Pinned `fs-engine` to live `audiocpp` dynamic loader (`default = ["tts"]`, zero ggml symbol collision), wired `AudioCppTtsEngine::cancel()` and runtime discovery (`tts-runtime/audiocpp.dll`), bundled official unmodified Libron v0.31 TTFs in `crates/fs-ui/assets/fonts/libron/`, and added `apps/freespeech/assets/icon.ico`.
2. **Wave A (`f14d43c81`):**
   - `fs-platform`: press-to-bind `HotkeyService::start_recording()`, embedded branded tray icons + 4 new `TrayAction`s (`CopyLastTake`, `CancelDictation`, `UnloadModel`, `CheckUpdates`), RAII Windows WASAPI `SystemAudioMuteGuard`, `OverlayHandle::begin_drag()` / `current_origin()`.
   - `fs-audio`: pure-Rust `cpal`+`hound` `AudioPlayer` (embedded `marimba`/`pop` chimes, single-active History WAV player with pause/resume/seek/progress, raw f32 PCM TTS playback with guaranteed `on_done`), lock-free zero-alloc `LiveMeterAtomics` + half-duplex `with_vad_pause_check`, multi-format `decode_audio_file` (WAV native + `ffmpeg` fallback).
   - `fs-settings` + `fs-store`: fixed P0-1 `migrate_v11.rs` (stopped turning on `cleanup_enabled` for plain dictations), added 8 default LLM presets (including `local_litert`, `cli_agy`, `cli_claude`), `LiteRtSettings`, `CliAgentSettings`, `TtsSettings`, `SoundTheme`, `UpdateChannel::Weekly`, `HistoryStore::daily_statistics()`, `p99_ms`, and FTS5-synced `update_entry_text()`.
3. **Build & Test Speed Overhaul (10–33× faster dev/test loop):**
   - `.cargo/config.toml`: enabled Noodle's `-C lto=off` (`[profile.dev]`), `[resolver] feature-unification = "workspace"`, and `checksum-freshness = true` on `rust-lld.exe`.
   - `Cargo.toml` + `crates/fs-build-info/build.rs`: `opt-level = 0` for workspace crates (`fs-audio` `opt-level = 2`, external deps kept at `opt-level = 3`), `debug = false` on `fs-ui`, skipped `.git/index` watch in debug builds.
   - `xtask`: installed `cargo-nextest 0.9.155`, kept `sccache` strictly for C/C++ (`CMAKE_*_COMPILER_LAUNCHER`) while restoring native Rust incremental compilation, and added selective `cargo xtask test` / `build` / `gate` (`--changed`, `--base`, `-p`, `--group core|headless|ui|apps`, `--check`, `--clippy`, `--headless`) plus `cargo xtask edit-loop`.
   - **Measured (`cargo xtask edit-loop`):** no-op `freespeech` **1.19 s**, edit `fs-app` → test **4.62 s**, edit `freespeech` → rebuild & relink **5.24 s**, edit `fs-ui` → test **5.94 s**, edit `fs-core` → build all 14 crates' tests **14.6–18.3 s**, full 14-crate gate **~36–51 s** (down from 4m 15s) with **0 rebuilt GPUI units**.
4. **Wave B2 + C1 (`67b4d6d14`, `crates/fs-app`):**
   - Modularized `llm/` (`mod`, `http`, `llama`, `litert`, `cli_agents`): `LiteRtSupervisor` (Gemma 4 `.litertlm` presets `E2B`/`E4B`/`12B`/`26B`, TensorRT-RTX/Vulkan/DirectML/OpenVINO NPU/CoreML/CPU, MTP speculative decoding, `LiteRtLease` active-request protection, `run_one_shot` fallback, `import_gemma_model` symlink guard), monthly-sub `AgyCompletion` (`agy -p` + `discover_agy_models`) and `ClaudeCodeCompletion` (`claude -p --bare --no-session-persistence --tools ""`, transcripts strictly over stdin), `UnifiedBrainCompletion`.
   - Session parity (`session/`): `apply_custom_words` (P0-5), `language_id` auto-detect policy (P0-4), multi-format `decode_audio_file` (P0-13), rich history/statistics metadata (P1-18/19), deferred recording while loading (P0-3), error notices (P0-8), idle model unload (P0-10), `DirectStreamWriter`, `LiveStreamEmitter` (strict `<= 30 Hz`), and continuous chunked `LiveModeSession`.
   - Cross-audited by `audit-b2-c1` (`gemini-helium-high`); all 6 actionable findings fixed.
5. **Wave D (`a4ff84738` + `9ffb132c9`, `crates/fs-ui`):**
   - Embedded Libron v0.31 `register_fonts(cx)`, real `ui_scale` (`rem_size` + `rems`), Noodle craft tokens (`highlight`, `hover_glow`, `selection_row`, `UNAVAILABLE_OPACITY`), smooth Bézier `PathBuilder` Scope/Circular FFT, complete Live FFT (Area/Line/Bars, all 7 scales, hover Hz/note/dB, peak marker, Pause/Reset, draggable VAD pill, VAD/RNNoise toggles), Recording Overlay phases/Multi-STT columns/WPM/drag grip, Live Canvas polish.
   - 8-workspace `UltimateShellView`: per-page `ScrollHandle` + `.vertical_scrollbar` + `flex_none()`, verified `gpui-kit 1.2.0` SVG icons, 7 lightweight 30 Hz host setters, Press-to-Bind `Kbd` hotkey recorder, Live VU/VAD meter, History `AudioPlayer`, Recall passphrase confirm/decrypt/metadata, full model quant picker, Gemma 4 LiteRT + `agy`/`claude` CLI + `audiocpp` TTS workspaces.
   - Cross-audited by Claude Sonnet 5.6 (`high`); all 6 `fs-ui` findings fixed (`9ffb132c9`); **196/196 `fs-ui` tests passing**.
6. **Wave C2 (`7ecd717f4`, `apps/freespeech`):**
   - Embedded `assets/icon.ico` + `VERSIONINFO` via `build.rs` (`embed-resource 3.0.12`), `.with_assets(gpui_kit::assets::Assets)`, `fs_ui::register_fonts(cx)`, live `window.appearance()` System Light/Dark tracking, and `libron_loaded: true` verification in `--smoke-test`.
   - Deleted `_ =>` catch-all in `on_shell_command` (`#[deny(clippy::wildcard_enum_match_arm)]`) — every `ShellCommand` explicitly wired across `app/{commands,library,services,vault}.rs`, `models.rs`, and `runtime_wiring/{audio,brain,door,engines,live,voice}.rs`.
   - Cross-audited by Claude Sonnet 5.6 (`high`); all 4 top findings fixed (`multi_stt.enabled` hotkey rebind, Live Mode `tap.set_dictating`, explicit `llama`/`litert` stop in `Runtime::drop`, clear locked Recall plaintext); **89/89 `freespeech` tests passing**.

## Verification Evidence

- `cargo xtask gate --check-fresh`: **PASSED** (all 14 crates, 0 clippy warnings `-D warnings`, **0 rebuilt GPUI units**).
- `bun run check:identity` + `bun scripts/pre-commit.ts`: **PASSED** (all 11 pre-commit steps green).
- Live `./target/debug/freespeech.exe --smoke-test`: **`passed: true`**, **`libron_loaded: true`** (0 Libron warnings), 0 focus steals across 20 cycles, `overlay_uses_direct_composition: true`, `soft_p_core_sets_applied: true` (12 P-core LPs / 8 E-core LPs).
- Live `PrintWindow` screenshots visually inspected via `read_file`:
  - `Dictate`: embedded titlebar icon, kit SVG rail icons, Libron typography, Press-to-Bind keycaps, live VAD meter, language chips.
  - `Models & AI (Catalog + Brain & Post-Process)`: 84 models with full quant pickers & speed/accuracy bars, live GPU VRAM telemetry (`0.8/15.8 GB`), Gemma 4 LiteRT-LM presets & accelerator chips, prompt editor.
  - `Visuals & Overlay`: live Overlay & Circular FFT preview card, rail hover tooltip, scope/overlay controls.
  - `Statistics`: real SQLite dictation history (`135 dictations`, `7,686 words`, `1:02:13 audio`, `124 WPM`) and daily charts.

## Waiting on Owner

- **Phase 6 Cutover Decision:** Ready for your go-ahead before removing legacy `src-tauri/`, `src/`, `package.json`, and `bun.lock` (strictly held back per plan until explicit approval).
- **Optional follow-ups noted by Wave C2:** wire live-typing `DirectStreamWriter` into active takes, add `fs-door` `ModelSelect`, and make Live FFT open the microphone only on explicit user click (instead of on tab entry).

## Traps Found

- Wrapping `rustc` with `RUSTC_WRAPPER=sccache` during local incremental builds broke Rust incremental compilation (0% Rust hits vs 89% C/C++ hits) and caused fingerprint flips; keep `sccache` on `CMAKE_*_COMPILER_LAUNCHER` only.
- Watching `.git/index` in `fs-build-info/build.rs` during debug builds triggered cascade relinks on every `git add`; restricted `.git/index` tracking to non-debug profiles.
- Passing `--features freespeech/ui-test` inconsistently between `-p fs-ui` and `--workspace` forked GPUI into a second build hash; `xtask/src/select.rs` now includes `fs-ui/ui-test` whenever `fs-ui` is selected.
- `teamclaude` manages both Claude Max accounts (`nairod785@gmail.com` and `dorianpicard1@gmail.com`); use `teamclaude status` / `teamclaude switch <account>` when rotating around 5-hour/weekly limits.
