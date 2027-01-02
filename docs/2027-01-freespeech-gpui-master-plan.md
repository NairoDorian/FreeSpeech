# FreeSpeech -> GPUI "Speech-to-Text Ultimate" Rewrite Master Plan

**Date:** 2027-01-02
**Baseline:** FreeSpeech `0.11.0` (`NairoDorian/FreeSpeech` `main`, `edition = "2024"`, `com.nairodorian.freespeech`, `transcribe-cpp` `#3cac337ff0b8920628d44733d11ad71cd08e7384` / `0.6.0-fork.3` / ggml `1.4.0` + TinyASR + live-stream custom words, `tauri = "=3.0.0-alpha.6"`)
**Reference Architecture:** `NodeVibeCode-NdVbCd/Noodle` (pure-Rust GPUI `gpui-kit = "=1.2.0"` craft, crate layering, `xtask` automation, `FailureLedger`, TOML unknown-key settings, `every_setting_acts`, `ValueLadder`, `noodle-ai` hardening, and `VisualTestContext` / `FREESPEECH_GUI_LAYOUT` testing)
**Product Mandate:** **Enhance & mature FreeSpeech into the Ultimate native Speech-to-Text app — do NOT trim away its rich features.** Keep, reuse, and supercharge the improved Live FFT (`live_fft/dsp.rs`), improved Overlay & `OverlayScope` (linear spectrum, waveform, **circular FFT**, full-card background, inline/live audio viewer), **Live Canvas**, **Multi-STT** (primary + 1–8 extra models + LLM merge + matured streaming), **Recall** encrypted Markdown vault, **File Transcription**, **Live Mode** (matured to gapless disk streaming), **Statistics** (native GPUI canvas charts), **Local `llama-server`** (with Noodle hardening), and **Handy/AIVORelay upstream tracking** (`cargo xtask upstream` + `upstream-watch.yml`).

---

## 1. Thesis & Ground-Truth Invariants

FreeSpeech carries a strong real-time speech core (~17k LOC pure-Rust audio/DSP/catalog/LLM + `NairoDorian/transcribe.cpp` fork + OS paste/overlay armor) buried beneath ~65k+ LOC of Tauri 3 alpha, Solid 2, WebView2/WebKitGTK, Playwright mock harnesses, 40 Bun/TS scripts, and 264 IPC commands. Rewriting FreeSpeech into a single-language **pure-Rust + GPUI (`gpui-kit = "=1.2.0"`)** workspace eliminates 27 Rust crates + 27 npm packages + 2 custom Tauri forks + all WebView processes, drops idle RAM by ~8–10x, eliminates 62–125 Hz binary IPC polling on the Live FFT / circular FFT / OverlayScope audio viewer, and delivers a native 60–120 Hz voice powerhouse.

### Verified Codebase Ground Truths

1. **Windows GPUI renders with Direct3D 11 + DirectComposition + DirectWrite (not DX12).** `gpui-kit = "=1.2.0"` pulls `gpui 0.3.0` + `gpui-fast 0.1.25` + `gpui-component 1.2.0` (`gpui_renderer_d3d11` on Windows, Metal on macOS, `wgpu` on Linux).
2. **`gpui-kit 1.2.0` builds on stable Rust 2024** (zero `#![feature]` gates), while remaining fully compatible with the local `nightly-2026-12-30` toolchain.
3. **Verified GPUI 0.3.0 overlay & idle traps (proved in Phase 0 Spike):**
   - Windows `WindowKind::PopUp` lacks `WS_EX_NOACTIVATE` and `WS_EX_TRANSPARENT`, and `gpui_platform_windows-0.3.0/src/events.rs:97` returns `MA_ACTIVATE` on `WM_MOUSEACTIVATE` (clicking Cancel/drag steals focus unless subclassed with `SetWindowSubclass` returning `MA_NOACTIVATE`).
   - `PlatformWindow::resize` omits `SWP_NOACTIVATE` and `SWP_NOZORDER` — always size/place the Windows overlay atomically via Win32 `SetWindowPos`.
   - `inactive_frame_interval` defaults to `33.3 ms` (~30 fps) — must be set to `None` on the overlay.
   - `VSyncProvider` keeps ticking on Windows even with 0 windows until `request_windowing(Headless)` is called (which requires 0 open windows, including hidden overlays).
   - `window.activate()` injects a synthetic `Alt` key that can trigger an Alt-only `handy-keys` hotkey unless bindings are suspended or Settings is revealed natively.
   - `GPUI_DISABLE_DIRECT_COMPOSITION=1` drops swapchain alpha (`DXGI_ALPHA_MODE_IGNORE`) — fall back to a 0-slack opaque DWM-rounded card.
   - ClearType is disabled on transparent GPUI windows — check overlay font weight/legibility explicitly.
   - Never call `ShowWindow` / `SetForegroundWindow` synchronously inside a GPUI update closure (WndProc `RefCell already borrowed` panic) — execute via copyable `NativeWindow(isize)` inside `cx.spawn` between awaits.
   - Linux `WindowKind::LayerShell` defaults `keyboard_interactivity` to `OnDemand` — explicitly set `KeyboardInteractivity::None` and catch `LayerShellNotSupportedError` for GNOME Mutter fallback.
   - macOS `WindowKind::PopUp` creates a non-activating `NSPanel` (`GPUIPanel`), restoring the behavior lost in Tauri 3, and needs `setHidesOnDeactivate(false)`, `Borderless | NonactivatingPanel` style mask, `setHasShadow(false)`, `orderFrontRegardless`, and `canBecomeKeyWindow => NO` override.
4. **Windows `app_data_dir()` is Roaming (`%APPDATA%\com.nairodorian.freespeech`), not `%LOCALAPPDATA%`** (`%LOCALAPPDATA%\com.nairodorian.freespeech\logs` holds logs). Pin exact path parity with unit tests so upgrading users never lose settings, history, or models.
5. **Existing Tauri v0.11.0 updater compatibility:** Keep a trimmed, WebView2-free `packaging/windows/installer.nsi` rendered by `xtask` (handling `/S /UPDATE /R` and `/P`, preserving `UNINSTKEY`, `MANUPRODUCTKEY`, and `freespeech.exe`), the exact existing Ed25519 minisign key (handling Tauri's base64/empty-password secret format + tab-separated trusted comments without `version:`), and the 18-key `latest.json` manifest.
6. **Audited FreeSpeech hot-path defects fixed during Phase 1 extraction:**
   - `StreamRouter::feed` (`managers/transcription.rs:429-440`): mutex + per-slot `frame.to_vec()` + unbounded `mpsc` on consumer thread -> bounded per-slot `rtrb` / `Arc<[f32]>`.
   - `FrameResampler::process_chunk` (`audio_toolkit/audio/resampler.rs:133-157`): allocates on every 1,024-sample chunk (twice with RNNoise) -> reusable scratch buffer + `process_into_buffer`.
   - `ChunkTap::push` (`audio_toolkit/audio/chunk_tap.rs:76-135`): blocking `Mutex<Vec<f32>>` + realloc on consumer thread -> lock-free `try_lock()` / ring buffer.
   - `cfg.detector.lock()` (`audio_toolkit/audio/recorder.rs:1190`): mutex lock every 16 ms -> consumer-owned `VadGate` with atomic threshold/reset.
   - `handy-keys` + `native_keys.rs`: ~210 idle wakeups/sec from 10 ms/100 ms polling loops -> callback/waitable-channel delivery (< 10 idle wakeups/sec).
   - Multi-STT default merge prompt (`settings.rs:2440`): fix hardcoded `"WORST SCORE, TRUST LAST"` primary-slot bias -> neutral model-labeled merge prompt + Noodle's `merged_hearing.rs` prompt-injection firewall & deterministic digit/reply anti-hallucination gate.

---

## 2. Ultimate Edition Scope: Keep & Supercharge vs. Drop Only Dead/WebView Bloat

### Kept, Reused & Enhanced in Native GPUI

| Capability                                                   | Ultimate GPUI Upgrade                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| :----------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Live FFT & Audio Viewer (`live_fft/dsp.rs` + `scope.rs`)** | Reuse the full pure-Rust `realfft` DSP kernel (RBJ EQ, Kaiser/Hann windows, frequency warping, A/C/K weighting, ballistics, spectral features) + **Circular FFT**, Linear Spectrum (`bars`/`line`/`area`, mirror, peak hold), Waveform, waterfall spectrogram (`RenderImage` + `cx.drop_image`), and **directly draggable VAD threshold line** painted directly on GPU at 60–120 Hz with **0 B/s IPC**. Basic presets up front + expandable Pro DSP Inspector with Noodle's `ValueLadder`. |
| **Improved `RecordingOverlay` & `OverlayScope`**             | All 3 card forms (`Minimal Pill`, `Live Streaming Card` w/ dynamic 1/2/3+ column Multi-STT grid + merged block + speech stats, `Notice Alert Card`), full `OverlayScope` (spectrum, wave, **circular FFT**, inline or full-card background), interactive non-activating Cancel & Drag-Grip + opt-in Click-Through HUD, and zero-mic live GPUI preview inside Visuals & Overlay.                                                                                                            |
| **Live Canvas (`Ctrl+Shift+L`)**                             | Native GPU `canvas()` shaping lines via GPUI `TextSystem` + animated particles/back-corrections composited over `OverlayScope` with zero DOM `getBoundingClientRect` thrash.                                                                                                                                                                                                                                                                                                               |
| **Multi-STT & Streaming**                                    | Full primary + 1–8 extra models + fixed neutral LLM merge prompt + `merged_hearing.rs` anti-hallucination gate + matured streaming with fixed bounded `rtrb`/`Arc<[f32]>` rings + optional crash-isolated child-worker seam + TinyASR & live-stream custom words.                                                                                                                                                                                                                          |
| **Recall Encrypted Markdown Vault**                          | Preserved and matured natively inside GPUI (`Transcribe -> Recall` tab): Argon2id + XChaCha20-Poly1305 vault, dictation-to-note, append-to-Markdown, plus `freespeech-cli recall-export --decrypt`.                                                                                                                                                                                                                                                                                        |
| **History, File Transcription & Live Mode**                  | `history.db` + additive **SQLite FTS5** full-text search (< 2 ms across all history) + background DB writer off paste path + 90-day default retention + batch File Transcription queue + gapless disk-streaming Live Mode.                                                                                                                                                                                                                                                                 |
| **Statistics**                                               | Native GPUI `canvas()` charts reading `history.db`'s `transcription_statistics` table directly (words, streaks, WPM, latency & RTF distributions, post-processing ms).                                                                                                                                                                                                                                                                                                                     |
| **Local `llama-server` & Post-Processing**                   | Supervised `llama-server` with Noodle hardening (per-launch `LLAMA_API_KEY` env var, stripped `LLAMA_*`, `LLAMA_ARG_CACHE_RAM=1024`, Job Object, idle VRAM unload, optional release download) + OpenAI/Anthropic-compatible client + prompt CRUD.                                                                                                                                                                                                                                          |
| **Ultimate UX Additions**                                    | Latency Receipts (`MIC OK · FIRST 018 ms · PASTE 142 ms · 164 WPM`), Visible Doubt low-confidence token underlines, Fix-Last-Take hotkey, per-app overrides (`[apps."Code.exe"]`), opt-in 2 s Pre-Roll ring, Noodle `FailureLedger`, `fs-door` + `fs-mcp` (`rmcp 3.17`, off by default, per-request grants), and Day-1 dynamic `audiocpp-rs` TTS seam.                                                                                                                                     |
| **Upstream Tracking**                                        | Keep `docs/upstream-watch.json`, `.github/workflows/upstream-watch.yml`, and pure-Rust `cargo xtask upstream` tracking Handy (`upstream`) & AIVORelay (`aivorelay`).                                                                                                                                                                                                                                                                                                                       |

### Dropped (Only WebView/Tauri Tax, Dead/Broken Code & UI Duplicates)

- Entire Tauri 3 / SolidJS 2 / TS / Tailwind / Vite / Bun / Playwright / WebView2 / WebKitGTK / GTK3 stack (27 Rust crates, 27 npm pkgs, 2 Tauri forks `tauri-specta-v3` & `tauri-plugin-macos-permissions`, `bindings.ts`, `commands/*.rs`, 99 setter commands in `shortcut/mod.rs`, `tauri_impl.rs`, `webview_hardening.rs`, WebView2 NSIS bootstrapper).
- Dead/broken code: `managers/arch_plugins.rs` (hard-disabled), `audio_toolkit/bin/cli.rs` (uncompiled), `scripts/ci/stage-transcribe-libs.sh`, `custom_filler_words` (unwired), `log_level` (compat-only), `overlay_preview.rs` live-mic hack, Multi-STT Performance Mode hotkey-spoofing (restore `Ctrl+Space` default), `What's New` bespoke 416-L Markdown parser, `clamshell_microphone`, `apple_intelligence.rs`, legacy `HANDY_` env vars, broken `bun2nix` glue, duplicate UI controls (consolidated via Basic/Pro disclosure), and 11 old migrations (replaced by one lossless schema-v11 JSON importer keeping `.v10.bak`).
- i18n strategy: English-first during the GPUI build while workspaces stabilize, then compile-time `rust-i18n` (patched via `NairoDorian/rust-i18n` rev `216555372cad838f57484fd01291cacf1e4d71e0`) porting existing locale strings cleanly with English fallback.

---

## 3. Target 10-Crate, 7-Layer Workspace DAG

During Phases 0–5, root `Cargo.toml` excludes `src-tauri` (`exclude = ["src-tauri"]`) so Tauri 3 alpha never conflicts with `gpui-kit = "=1.2.0"` while v0.11.x stays shippable until Phase 6 cutover.

```text
Layer 6 (Apps):     apps/freespeech (GPUI binary) · apps/cli (headless CLI + mcp + bench + engine-worker, 0 GPUI) · xtask (<=3k LOC + xtask-pipeline)
                         │                                       │
Layer 5 (UI):       fs-ui [SOLE crate importing gpui-kit = "=1.2.0" — ZERO transcribe-cpp!]
                         │
Layer 4 (Domain):   fs-engine [SOLE crate importing transcribe-cpp + optional audiocpp dynamic] · fs-app [coordinator, actions, llama/llm, notices, fs-door, fs-mcp — ZERO gpui, ZERO C++!]
                         │                                                                              │
Layer 3 (Data/DSP): fs-audio [100% pure Rust: cpal, rtrb, zero-alloc rubato, SpeechClock, full realfft Live FFT + circular/linear/wave OverlayScope TripleBuffer] · fs-store [history.db + FTS5 + stats + catalog + Recall vault]
                         │
Layer 2 (Infra):    fs-settings [unknown-key TOML preserving all rich settings + [apps] + v11 JSON migrator + every_setting_acts] · fs-build-info* (APP_ONLY) · fs-update* (APP_ONLY: ureq+rustls+minisign-verify)
                         │
Layer 1 (OS):       fs-platform [SOLE OS cfg home: paths, overlay hooks, tray-icon/ksni, callback handy-keys/global-hotkey, paste_tx/enigo/arboard, single-instance, job_object, objc2 perms, rfd]
                         │
Layer 0 (Base):     fs-core [identity, Error, FailureLedger, Trace logger + panic ring, secret redactor, text/CJK, SttEngine/TtsEngine/FrameVad/FrameDenoiser/AppDoor traits & protocol DTOs]
```

### Build-Cache & Feature Alignment Rules

- Single GPUI pin: `gpui-kit = "=1.2.0"` in `[workspace.dependencies]` only.
- Align `getrandom = { version = "0.4.4", features = ["std", "sys_rng"] }` in `fs-ui` & `apps/freespeech` normal `[dependencies]`.
- Replace `reqwest` with `ureq` 3.x (`rustls` + `webpki-roots`), unifying `tokio` features across normal & test builds.
- Gate `gpui-kit/test-support` behind an app-level `ui-test` feature passed in both `xtask dev` and `xtask gate` (omitted in release) -> **0 rebuilt GPUI units** between dev and test runs.
- Patch `rust-i18n-support` to `NairoDorian/rust-i18n` rev `216555372cad838f57484fd01291cacf1e4d71e0`.
- Pin `transcribe-cpp` by explicit `rev = "3cac337ff0b8920628d44733d11ad71cd08e7384"` (never drifting `branch = "main"`).
- Profiles: `[profile.dev]` `opt-level = 1, debug = "line-tables-only"`; `[profile.dev.package."*"]` `opt-level = 3, debug = false`; `[profile.dev-release]` (no LTO, 16 CGU); `[profile.release]` (`lto = "fat"`, `codegen-units = 1`). Linker: `rust-lld.exe` on Windows.

---

## 4. Noodle-Grade 8-Workspace Ultimate GPUI Shell & Performance Targets

- **Tokens:** `#000000` ground, `#0b0b0c` raised, `#1c1c1f` field, `#2c2c30` 1 px hairlines, `#ffffff`/`#9a9aa2` text, FreeSpeech cyan **`#1fe0ff`** accent, `#e6b450` notice, `#ff4d5e` danger; `1 px` (`square`) or `0 px` (`sharp`) corner radius; `shadow = false`; Libron typography + tabular mono telemetry.
- **8 Workspaces (`Ctrl+1..8`) + `Ctrl+K` Command Palette + `F12` Log Console + 22 px Status Bar:**
  1. **Dictate (`Ctrl+1`)** — hotkeys, mic/VAD/denoise/feedback, spoken languages + Chinese script, last take w/ Visible Doubt & Fix-Last-Take, interactive meter w/ draggable VAD threshold.
  2. **Transcribe (`Ctrl+2`)** — tabs: History (FTS5 search, audio replay, Multi-STT diff, retry/post-process), File Transcription (batch queue), Live Mode (gapless long dictation), Recall (encrypted Markdown vault).
  3. **Models & AI (`Ctrl+3`)** — tabs: STT Catalog (19+ families + TinyASR + CUDA add-ons), Multi-STT (primary + 1–8 extra slots + fixed merge prompt + matured streaming), Post-Processing & Local LLM (`llama-server` w/ Noodle hardening), Voice / TTS (`audiocpp-rs` seam).
  4. **Audio & Pipeline (`Ctrl+4`)** — single canonical home for Earshot VAD + RNNoise, PasteMethod (`paste_tx` default, opt-in DirectStreaming, auto-submit, clipboard), custom words (live + batch), filler removal, transcription hook, 90-day retention, `[apps."Code.exe"]` per-app rules, opt-in 2 s Pre-Roll.
  5. **Visuals & Overlay (`Ctrl+5`)** — tabs: Overlay & Scope (Off/Pill/Live, Linear/Wave/**Circular FFT**, inline/background, zero-mic live GPUI preview), **Live FFT Audio Viewer** (full `realfft` DSP + waterfall + Basic presets & Pro `ValueLadder` Inspector + draggable VAD line), **Live Canvas** (`Ctrl+Shift+L` native GPU kinetic canvas).
  6. **Appearance (`Ctrl+6`)** — AMOLED Dark / Light / System, `[interface.colors]` hex overrides, corner style, `ui_scale`, density, typography, language.
  7. **Statistics (`Ctrl+7`)** — native GPUI `canvas()` charts over `history.db` (`transcription_statistics`: words, streaks, WPM, latency/RTF histograms).
  8. **System (`Ctrl+8`)** — updater (`stable`/`nightly`/`weekly`/`dev`), keyboard diagnostic + Secure Input, `FailureLedger`, `fs-mcp` Agent Door grants, Build Diagnostics, folders, Help/Shortcuts.

### Quantitative Targets

| Metric                                    | Tauri v0.11.0 Baseline            | GPUI vNext Target                                       |
| :---------------------------------------- | :-------------------------------- | :------------------------------------------------------ |
| Cold start -> hotkey ready                | ~350–900 ms                       | **< 120 ms** warm / **< 250 ms** cold (**< 25 ms** CLI) |
| Idle RAM (tray-only, no model)            | ~240–380 MB                       | **< 38 MB** (`Headless`, 0 windows, 0 D3D11 device)     |
| Idle wakeups / GPU                        | ~210/s wakeups + hidden WebView2s | **< 10/s** wakeups, **0.0%** GPU                        |
| Hotkey -> overlay visible                 | ~25–65 ms                         | **< 5 ms** warm / **< 20 ms** cold                      |
| OverlayScope / Live FFT paint @ 60–120 Hz | ~0.8–2.5 ms + ~600 KB/s IPC       | **< 0.5 ms**, **0 B/s** IPC                             |
| Hotkey -> first sample                    | < 30 ms warm / < 150 ms cold      | **< 20 ms** warm / **< 120 ms** cold                    |
| Stop -> paste (non-model)                 | < 20 ms                           | **< 12 ms**                                             |

---

## 5. Zero-Data-Loss User Migration Contract

- **Exact OS paths preserved:** Windows `%APPDATA%\com.nairodorian.freespeech` (data) and `%LOCALAPPDATA%\com.nairodorian.freespeech\logs` (logs); macOS `~/Library/Application Support/com.nairodorian.freespeech`; Linux `$XDG_DATA_HOME/com.nairodorian.freespeech`; Portable `<exe_dir>/Data` (including legacy `Handy Portable Mode` / `com.pais.handy` migration).
- **Settings migration:** One-time non-destructive schema-v11 `settings_store.json` -> `config.toml` importer preserving `.v10.bak` and **all rich feature settings** (`live_fft`, `overlay_scope`, `multi_stt`, `live_mode`, `file_transcription`, `recall`, `llama`, `typography`); unknown keys preserved in TOML; corrupt files backed up to `.corrupt.<ts>`.
- **Database & assets untouched:** `history.db` (additive FTS5 migration only), `recordings/`, `models/`, `gpu-backends/`, `llama_cpp/`, `hooks/`, `recall/`.
- **One-hop auto-upgrade:** Existing Ed25519 minisign key + 18-key `latest.json` + trimmed `installer.nsi` (`/S /UPDATE /R`, `/PORTABLE`, identical `UNINSTKEY`/`MANUPRODUCTKEY`/`freespeech.exe`).

---

## 6. Phased Roadmap & Hard Kill-Gates

| Phase                                             | Deliverable                                                                                                                                                                                                                                                                                                                                                                  | Hard Kill-Gate                                                                                                                                                                                                                                                                                                                              |
| :------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Phase 0: Spikes**                               | `apps/freespeech-spike` + initial `fs-platform` overlay/tray hooks + `xtask` foundation                                                                                                                                                                                                                                                                                      | **Kill-Gate 0:** Stable-compatible link (`gpui-kit` + `transcribe-cpp` + `tray-icon` + `handy-keys` + `cpal`); 0 rebuilt GPUI units on `test -> build`; 200 show/hide + Cancel/drag cycles with **0 focus steals**; mixed-DPI & non-DComp fallback clean; `Headless <-> Windowed` latency measured; concurrent D3D11 + compute with 0 TDRs. |
| **Phase 1: Ultimate Core Extraction**             | `fs-core`, `fs-settings` (all rich structs + v11 migrator), `fs-audio` (+ 4 hot-path fixes, `no_allocation.rs`, full `live_fft/dsp.rs` & circular/linear/wave `scope.rs`), `fs-store` (+ FTS5, stats, TinyASR catalog, Recall vault), `fs-engine` (Multi-STT + TinyASR + live vocab + `audiocpp` seam), `fs-app` (coordinator, llama + `merged_hearing`, `fs-door`/`fs-mcp`) | **Kill-Gate 1:** `cargo test -p fs-app` compiles 0 GPUI & 0 C++; `cargo xtask layers` green; schema-v11 migrator, FTS5, DSP parity, and `no_allocation.rs` green; Tauri app still builds cleanly.                                                                                                                                           |
| **Phase 2: OS Layer & Headless CLI**              | Complete `fs-platform` (Win/macOS/Linux `ksni`, callback `handy-keys`, `paste_tx`, single-instance pipe/UDS, autostart, `objc2` perms, `job_object`) + `apps/cli` (`--transcribe-file`, `--list-devices`, `--daemon`, `--engine-worker`, `mcp`, `recall-export`)                                                                                                             | **Kill-Gate 2:** Headless CLI runs on Win/macOS/Linux CI without `xvfb-run`; `bench:stt` within <= 2% of v0.11.0; E2E `--daemon` dictation pastes and logs to `history.db`.                                                                                                                                                                 |
| **Phase 3: Daily-Driver Ultimate Overlay + Tray** | `fs-ui` improved `RecordingOverlay` (`Minimal`/`Live` w/ Multi-STT grid/`Notice` + full linear/wave/**circular FFT** `OverlayScope`) + tray + 3-state `Headless/Warm/Active` + `apps/freespeech` v1                                                                                                                                                                          | **Kill-Gate 3:** Cold boot < 250 ms, cold idle RSS < 38 MB, idle GPU 0.0%, idle wakeups < 10/s, 100 dictation cycles with 0 focus/handle/atlas leaks.                                                                                                                                                                                       |
| **Phase 4: 8-Workspace Ultimate GPUI Shell**      | All 8 workspaces (incl. full Live FFT Audio Viewer w/ waterfall & draggable VAD line, Live Canvas, Recall, Multi-STT, Statistics charts) + `Ctrl+K` palette + `F12` console + 22 px Status Bar w/ Latency Receipts + `FREESPEECH_GUI_LAYOUT` probe + `fs-mcp`                                                                                                                | **Kill-Gate 4:** >= 100 headless `#[gpui_kit::test]` (`VisualTestContext`) + `rows_fit`/`texts_fit` tests + `PrintWindow` GUI smoke checks + keyboard-only & Narrator a11y pass + MCP grant-refusal tests.                                                                                                                                  |
| **Phase 5: Updater, Packaging & CI**              | `fs-update` (`ureq`+`rustls`+`minisign-verify`), trimmed `packaging/windows/installer.nsi`, `xtask package`/`release`, lean CI keeping `upstream-watch.yml` & `gpu-backends.yml` (`-p fs-engine`)                                                                                                                                                                            | **Kill-Gate 5:** Live local-server upgrade rehearsal from signed Tauri v0.11.0 (NSIS + portable) -> GPUI -> GPUI with 100% data intact (settings, history, models, Recall vault).                                                                                                                                                           |
| **Phase 6: Staged Cutover & Cleanup**             | Promote `dev` -> `nightly` -> `v0.12.0` / `v1.0.0` `stable`; after soak delete `src-tauri/`, `src/`, JS/Bun/Playwright; archive Tauri forks                                                                                                                                                                                                                                  | **Kill-Gate 6:** Explicit owner & planner sign-off before deleting Tauri; 0 Tauri/Node/WebView files; ready for Phase 7 (`audiocpp-rs` TTS).                                                                                                                                                                                                |

---

## 7. Execution Ledger

| Phase                            | Status      | Commits                      | Measured Gate Results / Notes                                                                                                                                                                                             |
| :------------------------------- | :---------- | :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Plan & Architecture**          | Done        | `dff6d8fab`, _(updated)_     | 21-agent cross-family study reconciled; updated to "Speech-to-Text Ultimate" scope preserving & enhancing Live FFT, circular FFT, OverlayScope, Live Canvas, Multi-STT, Recall, Statistics, and Handy/AIVORelay tracking. |
| **Phase 0: Spikes & `xtask`**    | In Progress | `2fefd6aa4`, _(xtask/spike)_ | Root workspace + `Cargo.lock` green; `xtask` 9/9 tests + 0 clippy warnings + `layers` green; `spike-app` done (`ae8f03c17`); `spike-overlay` finishing.                                                                   |
| **Phase 1: Core Extraction**     | In Progress | —                            | `worker-core` & `worker-settings` (expanded to Ultimate schema) running in `/swarm`.                                                                                                                                      |
| **Phase 2: OS & CLI**            | Pending     | —                            | —                                                                                                                                                                                                                         |
| **Phase 3: Ultimate Overlay**    | Pending     | —                            | —                                                                                                                                                                                                                         |
| **Phase 4: 8-Workspace Shell**   | Pending     | —                            | —                                                                                                                                                                                                                         |
| **Phase 5: Updater & Packaging** | Pending     | —                            | —                                                                                                                                                                                                                         |
| **Phase 6: Cutover & Cleanup**   | Pending     | —                            | —                                                                                                                                                                                                                         |
