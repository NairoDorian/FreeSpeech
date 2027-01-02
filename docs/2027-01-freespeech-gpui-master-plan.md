# FreeSpeech -> GPUI Ultimate Rewrite Master Plan

**Date:** 2027-01-02
**Baseline:** FreeSpeech `0.11.0` (`NairoDorian/FreeSpeech` `main`, `edition = "2024"`, `com.nairodorian.freespeech`, `transcribe-cpp` `#3cac337ff0b8920628d44733d11ad71cd08e7384` / `0.6.0-fork.3` / ggml `1.4.0` + TinyASR + live-stream custom words, `tauri = "=3.0.0-alpha.6"`)
**Reference Architecture:** `NodeVibeCode-NdVbCd/Noodle` (pure-Rust GPUI `gpui-kit = "=1.2.0"` craft, crate layering, `xtask` automation, `FailureLedger`, TOML unknown-key settings, `every_setting_acts`, `noodle-ai` hardening, and `VisualTestContext` / `FREESPEECH_GUI_LAYOUT` testing)
**Upstream Watch Continuity:** FreeSpeech evolves decisively away from Tauri/SolidJS into its own pure-Rust GPUI architecture while **continuing to track and learn from upstream Handy (`upstream`) and AIVORelay (`aivorelay`)** via `docs/upstream-watch.json`, `.github/workflows/upstream-watch.yml`, and `cargo xtask upstream`.

---

## 1. Thesis & Ground-Truth Invariants

FreeSpeech carries a strong real-time speech core (~17k LOC pure-Rust audio/DSP/catalog/LLM + `NairoDorian/transcribe.cpp` fork + OS paste/overlay armor) buried beneath ~90k+ LOC of Tauri 3 alpha, Solid 2, WebView2/WebKitGTK, Playwright mock harnesses, 40 Bun/TS scripts, 17 sidebar pages, 223 settings leaf knobs, and 264 IPC commands. Rewriting FreeSpeech into a single-language **pure-Rust + GPUI (`gpui-kit = "=1.2.0"`)** workspace removes ~63–70% of the codebase, drops 27 Rust crates + 27 npm packages + 2 custom Tauri forks + all WebView processes, and delivers a sub-38 MB idle-RAM, sub-150 ms startup, zero-IPC 60–120 Hz native voice instrument.

### Verified Codebase Ground Truths

1. **Windows GPUI renders with Direct3D 11 + DirectComposition + DirectWrite (not DX12).** `gpui-kit = "=1.2.0"` pulls `gpui 0.3.0` + `gpui-fast 0.1.25` + `gpui-component 1.2.0` (`gpui_renderer_d3d11` on Windows, Metal on macOS, `wgpu` on Linux).
2. **`gpui-kit 1.2.0` builds on stable Rust 2024** (zero `#![feature]` gates), while remaining fully compatible with the local `nightly-2026-12-30` toolchain.
3. **Verified GPUI 0.3.0 overlay & idle traps (proved in Phase 0 Spike):**
   - Windows `WindowKind::PopUp` lacks `WS_EX_NOACTIVATE` and `WS_EX_TRANSPARENT`, and `gpui_platform_windows-0.3.0/src/events.rs:97` returns `MA_ACTIVATE` on `WM_MOUSEACTIVATE` (clicking Cancel steals focus unless subclassed with `SetWindowSubclass` returning `MA_NOACTIVATE`).
   - `PlatformWindow::resize` omits `SWP_NOACTIVATE` and `SWP_NOZORDER` — always size/place the Windows overlay atomically via Win32 `SetWindowPos`.
   - `inactive_frame_interval` defaults to `33.3 ms` (~30 fps) — must be set to `None` on the overlay.
   - `VSyncProvider` keeps ticking on Windows even with 0 windows until `request_windowing(Headless)` is called (which requires 0 open windows, including hidden overlays).
   - `window.activate()` injects a synthetic `Alt` key that can trigger an Alt-only `handy-keys` hotkey unless bindings are suspended or Settings is revealed natively.
   - `GPUI_DISABLE_DIRECT_COMPOSITION=1` drops swapchain alpha (`DXGI_ALPHA_MODE_IGNORE`) — fall back to a 0-slack opaque DWM-rounded card.
   - ClearType is disabled on transparent GPUI windows — check overlay font weight/legibility explicitly.
   - Never call `ShowWindow` / `SetForegroundWindow` synchronously inside a GPUI update closure (WndProc `RefCell already borrowed` panic) — execute via copyable `NativeWindow(isize)` inside `cx.spawn` between awaits.
   - Linux `WindowKind::LayerShell` defaults `keyboard_interactivity` to `OnDemand` — explicitly set `KeyboardInteractivity::None` and catch `LayerShellNotSupportedError` for GNOME Mutter fallback.
   - macOS `WindowKind::PopUp` creates a non-activating `NSPanel` (`GPUIPanel`), restoring the behavior lost in Tauri 3, but needs `setHidesOnDeactivate(false)`, `Borderless | NonactivatingPanel` style mask, `setHasShadow(false)`, `orderFrontRegardless`, and `canBecomeKeyWindow => NO` override.
4. **Windows `app_data_dir()` is Roaming (`%APPDATA%\com.nairodorian.freespeech`), not `%LOCALAPPDATA%`** (`%LOCALAPPDATA%\com.nairodorian.freespeech\logs` holds logs). Pin exact path parity with unit tests so upgrading users never lose settings, history, or models.
5. **Existing Tauri v0.10.1 updater compatibility:** Keep a trimmed, WebView2-free `packaging/windows/installer.nsi` rendered by `xtask` (handling `/S /UPDATE /R` and `/P`, preserving `UNINSTKEY`, `MANUPRODUCTKEY`, and `freespeech.exe`), the exact existing Ed25519 minisign key (handling Tauri's base64/empty-password secret format + tab-separated trusted comments without `version:`), and the 18-key `latest.json` manifest. Do **not** use Noodle's `apps/setup` (which exits code 2 on `/UPDATE`).
6. **Audited FreeSpeech hot-path defects fixed during Phase 1 extraction:**
   - `StreamRouter::feed` (`managers/transcription.rs:429-440`): mutex + per-slot `frame.to_vec()` + unbounded `mpsc` on consumer thread -> bounded per-slot `rtrb` / `Arc<[f32]>`.
   - `FrameResampler::process_chunk` (`audio_toolkit/audio/resampler.rs:133-157`): allocates on every 1,024-sample chunk (twice with RNNoise) -> reusable scratch buffer + `process_into_buffer`.
   - `ChunkTap::push` (`audio_toolkit/audio/chunk_tap.rs:76-135`): blocking `Mutex<Vec<f32>>` + realloc on consumer thread -> deleted with Multi-STT streaming.
   - `cfg.detector.lock()` (`audio_toolkit/audio/recorder.rs:1190`): mutex lock every 16 ms -> consumer-owned `VadGate` with atomic threshold/reset.
   - `handy-keys` + `native_keys.rs`: ~210 idle wakeups/sec from 10 ms/100 ms polling loops -> callback/waitable-channel delivery (< 10 idle wakeups/sec).
   - Multi-STT default merge prompt (`settings.rs:2440`): hard-coded primary slot 1 as `"WORST SCORE, TRUST LAST"` regardless of loaded model.

---

## 2. Locked Owner Decisions (All Approved)

|   #   | Area                                         | Locked Decision                                                                                                                                                                                                                                                                                                                                                                |
| :---: | :------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1** | **Multi-STT & Crash Isolation**              | Replace the 8-slot Multi-STT + LLM-merge committee (and drop the 3,752-LOC `multi_stt_stream` / `multi_streaming` / `chunk_tap` modes) with **1 fast primary + optional async verifier** (no LLM in the critical path). Unlock **crash-isolated child-process inference** so a CUDA `GGML_ABORT` restarts cleanly on CPU without losing audio.                                 |
| **2** | **Recall Encrypted Note Vault**              | Drop Recall UI & crypto from the main app. Leave `<app_data>/recall/` untouched on disk, ship read-only `freespeech-cli recall-export --decrypt --out <dir>` for >= 2 minor releases, and offer a clean "Append to Markdown file" output action.                                                                                                                               |
| **3** | **Live FFT & Live Canvas**                   | Drop the 66-knob Live FFT workbench (9,609 LOC), 24-knob `OverlayScope` configurator (2,038 LOC), and Live Canvas (1,064 LOC). Build one **~250-LOC fixed 48-band native GPUI meter** painted via batched `paint_quad` from a lock-free `TripleBuffer<ScopeFrame>`, with a **directly draggable VAD threshold line**.                                                          |
| **4** | **Local `llama-server` Manager**             | Cut 4,150 LOC -> ~400 LOC ("URL or local GGUF" + supervised child process with Noodle hardening: per-launch `LLAMA_API_KEY` env var, stripped inherited `LLAMA_*`, Windows `JobObject`, `LLAMA_ARG_CACHE_RAM=1024`, idle VRAM unload, and Noodle's `merged_hearing.rs` prompt-injection + digit/reply anti-hallucination validator). Drop the GitHub/CUDA zip release scraper. |
| **5** | **i18n**                                     | English-first during the GPUI rewrite; then compile-time `rust-i18n` (patched via `NairoDorian/rust-i18n` rev `216555372cad838f57484fd01291cacf1e4d71e0` to avoid double `toml`/`itertools`) with ~250–350 clean keys and English fallback.                                                                                                                                    |
| **6** | **Update Channels & Migration**              | Keep `stable` + `nightly` + `dev` channels, exact existing Ed25519 minisign key, 18-key `latest.json`, and trimmed WebView2-free `packaging/windows/installer.nsi` so v0.10.1 Tauri users auto-upgrade in one hop with zero data loss.                                                                                                                                         |
| **7** | **Three Faces (`fs-door` + CLI + `fs-mcp`)** | Build `fs-door` authenticated loopback seam in Phase 2 and ship `fs-mcp` (`rmcp 3.17` single-threaded tokio with `.enable_time()`) in Phase 4 — off by default, per-request capability grants, protected Windows DACL from byte 0, constant-time token check, forced visible mic overlay, no paste verb in v1, UNC path block.                                                 |
| **8** | **TTS (`audiocpp-rs`) Seam**                 | Design clean Day-1 optional `tts` feature seam in `fs-engine` using `audiocpp` dynamic mode (`rev = "93b97a094283a1645f899fbfe78fd1ed93bd4f75"`, `features = ["dynamic"]`) in its own directory (zero C++ compile, `AbiMismatch` checked, restart-on-update noted, half-duplex VAD pause, CPU thread-budget split); ship full TTS UI in Phase 7 right after GPUI STT parity.   |
| **9** | **Upstream Tracking (Explicit Mandate)**     | Keep tracking and learning from upstream Handy (`upstream`) and AIVORelay (`aivorelay`) via `docs/upstream-watch.json`, `.github/workflows/upstream-watch.yml`, and `cargo xtask upstream` (porting `upstream-status.ts` + `track-aivorelay.ts`).                                                                                                                              |

### Additional Unconditional Drops

- All Web/Tauri code & deps: `src/` (45.6k LOC), `bindings.ts` (4.7k LOC), Playwright + `tauri-mock.js` (3.7k LOC), 27 npm packages, 27 Rust crates (`tauri*`, `specta*`, `webview2-com`, `gtk`, `gtk-layer-shell`), both Tauri forks (`tauri-specta-v3`, `tauri-plugin-macos-permissions`), `commands/*.rs` (2.9k LOC), 99 setter commands in `shortcut/mod.rs` + `tauri_impl.rs`.
- Dead/redundant features: `arch_plugins.rs`, `audio_toolkit/bin/cli.rs`, `direct_stream_writer.rs`, `overlay_preview.rs`, Performance Mode hotkey-spoofing (restore `Ctrl+Space` default), separate `Statistics` page/UI (keep `transcription_statistics` in `history.db` + lightweight SQL summary), `What's New` modal + custom Markdown parser, 4-step blocking onboarding (-> 1 compact non-blocking setup card), 4 footer popovers (-> 1 active model/device pill), `Help`/`QuickHelp`, `HotkeySidebar`, CPU/RAM/GPU footer meters, 5 font roles (1 UI + 1 mono), typewriter reveal sliders, `clamshell_microphone`, `apple_intelligence.rs`, legacy `HANDY_` env vars, `custom_filler_words`, `log_level`, 11 old migrations (-> 1 schema-v11 JSON importer keeping `.v10.bak`), and the unimplemented 865 MB EmbeddingGemma search spec (-> ~120 LOC SQLite FTS5).

---

## 3. Target 10-Crate, 7-Layer Workspace DAG

During Phases 0–5, root `Cargo.toml` excludes `src-tauri` (`exclude = ["src-tauri"]`) so Tauri 3 alpha never conflicts with `gpui-kit = "=1.2.0"` while v0.10.x stays shippable until Phase 6 cutover.

```text
Layer 6 (Apps):     apps/freespeech (GPUI binary) · apps/cli (headless CLI + mcp + bench + engine-worker, 0 GPUI) · xtask (<=3k LOC + xtask-pipeline)
                         │                                       │
Layer 5 (UI):       fs-ui [SOLE crate importing gpui-kit = "=1.2.0" — ZERO transcribe-cpp!]
                         │
Layer 4 (Domain):   fs-engine [SOLE crate importing transcribe-cpp + optional audiocpp dynamic] · fs-app [coordinator, llm/llama, notices, fs-door, fs-mcp — ZERO gpui, ZERO C++!]
                         │                                                                              │
Layer 3 (Data/DSP): fs-audio [100% pure Rust: cpal, rtrb, zero-alloc rubato, SpeechClock, 48-band ScopeFrame] · fs-store [history.db + FTS5 + catalog + legacy recall-export]
                         │
Layer 2 (Infra):    fs-settings [TOML + v11 JSON migrator + every_setting_acts] · fs-build-info* (APP_ONLY) · fs-update* (APP_ONLY: ureq+rustls+minisign-verify)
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

## 4. Noodle Design Language, UI Shell & Performance Targets

### UI Surface (4 Views + Palette + Console + 1 Overlay)

- **Tokens:** `#000000` ground, `#0b0b0c` raised, `#1c1c1f` field, `#2c2c30` 1 px hairlines, `#ffffff`/`#9a9aa2` text, FreeSpeech cyan **`#1fe0ff`** accent, `#e6b450` notice, `#ff4d5e` danger; `1 px` (`square`) or `0 px` (`sharp`) corner radius; `shadow = false`; 1 UI font + 1 tabular mono font.
- **4 Views:** `Dictate` (`Ctrl+1`: last take w/ Visible Doubt + Fix-Last-Take + interactive 48-band meter w/ draggable VAD threshold line), `Library` (`Ctrl+2`: FTS5 search, replay, re-transcribe, drag-drop file transcribe, gapless long dictation, append-to-Markdown), `Models` (`Ctrl+3`: STT catalog, fast primary + optional async verifier, invisible automatic CUDA add-on), `Settings` (`Ctrl+,`: single searchable page with 25–28 core settings in 4 groups + `[apps."Code.exe"]` per-app rules in `settings.toml`).
- **Chrome:** `Ctrl+K` Command Palette, `F12` collapsible Log Console (reading durable log only while open), 22 px Diagnostic Strip with Latency Receipts (`MIC OK · FIRST 018 ms · PASTE 142 ms · 164 WPM`), non-blocking first-run setup card.
- **Overlay (`Off` / `Pill` / `Live`):** Interactive by default (`SelectiveControls` with non-activating Cancel & Drag-Grip) + opt-in `FullClickThrough` passive HUD; 3-state UI lifecycle (`Cold Headless` -> `Warm 60 s` -> `Active`).

### Quantitative Targets

| Metric                         | Tauri v0.10.1 Baseline            | GPUI vNext Target                                       |
| :----------------------------- | :-------------------------------- | :------------------------------------------------------ |
| Cold start -> hotkey ready     | ~350–900 ms                       | **< 120 ms** warm / **< 250 ms** cold (**< 25 ms** CLI) |
| Idle RAM (tray-only, no model) | ~240–380 MB                       | **< 38 MB** (`Headless`, 0 windows, 0 D3D11 device)     |
| Idle wakeups / GPU             | ~210/s wakeups + hidden WebView2s | **< 10/s** wakeups, **0.0%** GPU                        |
| Hotkey -> overlay visible      | ~25–65 ms                         | **< 5 ms** warm / **< 20 ms** cold                      |
| Meter paint @ 60–120 Hz        | ~0.8–2.5 ms + ~600 KB/s IPC       | **< 0.5 ms**, **0 B/s** IPC                             |
| Hotkey -> first sample         | < 30 ms warm / < 150 ms cold      | **< 20 ms** warm / **< 120 ms** cold                    |
| Stop -> paste (non-model)      | < 20 ms                           | **< 12 ms**                                             |

---

## 5. Zero-Data-Loss User Migration Contract

- **Exact OS paths preserved:** Windows `%APPDATA%\com.nairodorian.freespeech` (data) and `%LOCALAPPDATA%\com.nairodorian.freespeech\logs` (logs); macOS `~/Library/Application Support/com.nairodorian.freespeech`; Linux `$XDG_DATA_HOME/com.nairodorian.freespeech`; Portable `<exe_dir>/Data` (including legacy `Handy Portable Mode` / `com.pais.handy` migration).
- **Settings migration:** One-time non-destructive schema-v11 `settings_store.json` -> `config.toml` importer preserving `.v10.bak` for safe rollback; unknown keys preserved in TOML; corrupt files backed up to `.corrupt.<ts>`.
- **Database & assets untouched:** `history.db` (additive FTS5 migration only), `recordings/`, `models/`, `gpu-backends/`, `llama_cpp/`, `hooks/`, `recall/` (with read-only `freespeech-cli recall-export --decrypt`).
- **One-hop auto-upgrade:** Existing Ed25519 minisign key + 18-key `latest.json` + trimmed `installer.nsi` (`/S /UPDATE /R`, `/PORTABLE`, identical `UNINSTKEY`/`MANUPRODUCTKEY`/`freespeech.exe`).

---

## 6. Phased Roadmap & Hard Kill-Gates

| Phase                                       | Deliverable                                                                                                                                                                                                                                                      | Hard Kill-Gate                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| :------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 0: Spikes**                         | `apps/freespeech-spike` + initial `fs-platform` overlay/tray hooks                                                                                                                                                                                               | **Kill-Gate 0:** Stable-compatible link (`gpui-kit` + `transcribe-cpp` + `tray-icon` + `handy-keys` + `cpal`); 0 rebuilt GPUI units on `test -> build`; 200 show/hide + Cancel/drag cycles with **0 focus steals**; mixed-DPI & non-DComp fallback clean; `Headless <-> Windowed` latency measured; 120 s concurrent D3D11 + compute with 0 TDRs. _(Pivot escape hatch: ~400-LOC Win32 Direct2D pill if GPUI transparent popup proves unfixably flaky.)_ |
| **Phase 1: Core Extraction**                | `fs-core`, `fs-settings`, `fs-audio` (+ 4 hot-path fixes & `no_allocation.rs`), `fs-store` (+ FTS5), `fs-engine`, `fs-app`, lean `xtask` (`gate`, `layers`, `upstream`, `brief`, `icons`, `prune`, `dev`/`build`)                                                | **Kill-Gate 1:** `cargo test -p fs-app` compiles 0 GPUI & 0 C++; `cargo xtask layers` green; schema-v11 migrator, FTS5, and `no_allocation.rs` green; Tauri app still builds cleanly.                                                                                                                                                                                                                                                                    |
| **Phase 2: OS Layer & Headless CLI**        | Complete `fs-platform` (Win/macOS/Linux `ksni`, callback `handy-keys`, `paste_tx`, single-instance pipe/UDS, autostart, `objc2` perms, `job_object`) + `apps/cli` (`--transcribe-file`, `--list-devices`, `--daemon`, `--engine-worker`, `mcp`, `recall-export`) | **Kill-Gate 2:** Headless CLI runs on Win/macOS/Linux CI without `xvfb-run`; `bench:stt` within <= 2% of v0.10.1; E2E `--daemon` dictation pastes and logs to `history.db`.                                                                                                                                                                                                                                                                              |
| **Phase 3: Daily-Driver Overlay + Tray**    | `fs-ui` overlay (`Off`/`Pill`/`Live`, 48-band meter, Notice takeover, Visible Doubt) + tray + 3-state `Headless/Warm/Active` + `apps/freespeech` v1                                                                                                              | **Kill-Gate 3:** Cold boot < 250 ms, cold idle RSS < 38 MB, idle GPU 0.0%, idle wakeups < 10/s, 100 dictation cycles with 0 focus/handle/atlas leaks.                                                                                                                                                                                                                                                                                                    |
| **Phase 4: Consolidated 4-View GPUI Shell** | `Dictate`, `Library`, `Models`, `Settings`, `Ctrl+K` palette, `F12` console, 22 px Diagnostic Strip, Fix-Last-Take, 2 s Pre-Roll, `FREESPEECH_GUI_LAYOUT` probe, `fs-mcp`                                                                                        | **Kill-Gate 4:** >= 100 headless `#[gpui_kit::test]` (`VisualTestContext`) + `rows_fit`/`texts_fit` tests + `PrintWindow` GUI smoke checks + keyboard-only & Narrator a11y pass + MCP grant-refusal tests.                                                                                                                                                                                                                                               |
| **Phase 5: Updater, Packaging & CI**        | `fs-update` (`ureq`+`rustls`+`minisign-verify`), trimmed `packaging/windows/installer.nsi`, `xtask package`/`release`, lean 5-workflow CI (keeping `upstream-watch.yml`, `gpu-backends.yml` building `-p fs-engine`)                                             | **Kill-Gate 5:** Live local-server upgrade rehearsal from signed Tauri v0.10.1 (NSIS + portable) -> GPUI -> GPUI with 100% data intact and `recall-export` verified.                                                                                                                                                                                                                                                                                     |
| **Phase 6: Staged Cutover & Cleanup**       | Promote `dev` -> `nightly` -> `v0.12.0` / `v1.0.0` `stable`; after soak delete `src-tauri/`, `src/`, JS/Bun/Playwright; archive Tauri forks                                                                                                                      | **Kill-Gate 6:** Explicit owner & planner sign-off before deleting Tauri; 0 Tauri/Node/WebView files; ready for Phase 7 (`audiocpp-rs` TTS).                                                                                                                                                                                                                                                                                                             |

---

## 7. Execution Ledger

| Phase                             | Status  | Commits         | Measured Gate Results / Notes                                                                                                                          |
| :-------------------------------- | :------ | :-------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Plan & Architecture**           | Done    | _(this commit)_ | 21-agent cross-family study (Gemini Neon + Helium + Claude Opus 5.6 + Sonnet 5.6) reconciled; all 8 owner decisions + Handy/AIVORelay tracking locked. |
| **Phase 0: Spikes**               | Pending | —               | —                                                                                                                                                      |
| **Phase 1: Core Extraction**      | Pending | —               | —                                                                                                                                                      |
| **Phase 2: OS & CLI**             | Pending | —               | —                                                                                                                                                      |
| **Phase 3: Daily-Driver Overlay** | Pending | —               | —                                                                                                                                                      |
| **Phase 4: 4-View GPUI Shell**    | Pending | —               | —                                                                                                                                                      |
| **Phase 5: Updater & Packaging**  | Pending | —               | —                                                                                                                                                      |
| **Phase 6: Cutover & Cleanup**    | Pending | —               | —                                                                                                                                                      |
