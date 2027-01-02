# Session Handoff — FreeSpeech GPUI Ultimate

_Updated: 2027-01-02 (`df19f4347` on `origin/main`)_

## Where the Repo Stands

- **Branch:** `main` synced with `origin/main` through `df19f4347`.
- **Companion repos:**
  - `C:/Users/Z/Downloads/PROJECTS/audiocpp-rs`: updated & pushed to `origin/main` at `35bb15d4850da8df1ee9445900526c1d7e11527d` (`audio.cpp` `e1f9ed3a`, C ABI `0.8.0` with `audiocpp_cancel_session` + thread-safe `Session::cancel_handle()`).
  - `C:/Users/Z/Downloads/PROJECTS/transcribe-fork`: pinned at **`2de1efbe89f2cf05bd93e0ba66f5d480c64c854e`** (uncommitted local files `tools/transcribe-turn-eval/main.cpp`, `scripts/quant/recipes/*`, and 5 `swarm-wave3-*` worktrees preserved untouched).
- **Local LiteRT-LM runtime (installed on this machine):** `%LOCALAPPDATA%\FreeSpeech\litert-venv\Scripts\litert-lm.exe` (`litert-lm 0.21.0` + `ai-edge-litert-sdk-nvidia 2.5.1` / TensorRT-RTX `1.7.1.116` + `gemma4-e2b` imported at `~/.litert-lm/models/gemma4-e2b/model.litertlm` with warm TensorRT AOT cache).
- **Legacy Tauri app (`src-tauri/`, `src/`, `package.json`, `bun.lock`):** preserved untouched pending explicit Phase 6 cutover approval.

## Completed & Verified (Tracks 1–4 + Waves A–E)

1. **Track 1 (`d2eed9942` — `transcribe.cpp 2de1efbe` + Full Deps Bump):**
   - Pinned `transcribe-cpp` / `transcribe-cpp-sys` / `transcribe-cpp-types` to `2de1efbe89f2cf05bd93e0ba66f5d480c64c854e` in both root `Cargo.toml`/`Cargo.lock` and `src-tauri/Cargo.lock` (+12 major perf commits: CPU_REPACK across 9 families, Parakeet pos_emb cache & buffered streaming, LoopGuard, P-core placement + Anti-EcoQoS, bulk BinaryFile GGUF, Qwen3-ASR O(1) scratch).
   - Updated `anyhow` (`1.0.107`) and npm dev prereleases (`@playwright/test`, `bun-types`, `vite`) strictly forward (zero downgrades; `gpui-kit = "=1.2.0"` and `windows = "0.62.2"` preserved).
2. **Track 2 (`5daa485e6` — Real `litert-lm 0.21.0` Alignment & RTX 4070 Gemma 4 Benchmark):**
   - Aligned `crates/fs-app/src/llm/litert.rs` to exact `litert-lm 0.21.0` schema: `%LOCALAPPDATA%\FreeSpeech\litert-venv` auto-discovery, `TensorRtRtx => Some("npu")` (ML Drift WebGPU is `"gpu"`), `Auto => None` (omitted because `litert-lm` rejects `"auto"`), per-supervisor `--config <file>` (`cache: "disk"`, `thinking: false`, `speculative_decoding: "adaptive"|"off"`, `max_num_tokens`), and `import_preset_via_cli` (with full pipe draining so verbose progress bars never deadlock).
   - Completed clean head-to-head RTX 4070 Laptop GPU benchmark vs `llama-server.exe` CUDA (`docs/2027-01-gemma4-litert-vs-llama-benchmark.md`):
     - **Raw kernels (`litert-lm benchmark`, 256/256):** TensorRT-RTX (`npu`) hits **3,352–4,127 tok/s prefill, 71.8–121.7 tok/s decode, 70–90 ms TTFT, 2.22 s warm init (down from 199.8 s cold AOT), 2,629 MiB VRAM** — 1.7× faster decode and 214 MiB less VRAM than ML Drift WebGPU (`gpu`), and ~15–25× faster than XNNPACK CPU.
     - **End-to-end HTTP `/v1/chat/completions` (3 FreeSpeech prompts, `thinking=false`, `temp=0`):** `llama-server.exe` CUDA (`gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`) wins real-time short-utterance latency today (**40.3–74.1 ms TTFT, 86.4–91.3 tok/s, 325–426 ms total**, 3,027 MiB VRAM) vs `litert-lm serve` TensorRT-RTX (**2,083–3,011 ms TTFT, 24.0–54.5 tok/s, 3,172–4,787 ms total**, **2,639 MiB VRAM** — 388 MiB lower VRAM) due to per-request conversation teardown in `litert-lm 0.21.0`'s Python HTTP server.
     - Local `llama-server.exe` with `-md mtp-gemma-4-E2B-it-Q4_0.gguf` hit `GGML_ASSERT(ubatch->embd_state)` on load; documented honestly.
3. **Track 3 (`df19f4347` — New Icon, Precision Acoustic Visual Identity & 100% Parity):**
   - **Resonant Acoustic Frame Emblem:** Created `crates/fs-ui/src/brand.rs` (`brand_mark` / `brand_lockup` with 5-bar >= 24px / 3-bar < 24px optical switching, high-contrast dark-plate hues across Dark and Light themes, and Idle/Recording/Transcribing/Warning tints) + pure-Rust 8×8 supersampled `xtask/src/icons.rs` (`cargo xtask icons`) generating `apps/freespeech/assets/icon.ico` (7 sizes), 4 tray PNGs, 15 Tauri PNGs + `icon.ico`, and synced `src/lib/brandMark.ts`.
   - **Precision Acoustic Terminal v2 (`crates/fs-ui/` + `crates/fs-settings/` + `DESIGN.md`):** Eliminated all purple/violet drift (Obsidian Dark `#0b0e11` + Technical Paper Light `#f2f4f5` + Épuré `#000000` Live Canvas + Electric Cyan `#1fe0ff` / Deep Precision Teal `#006b80`, `CornerStyle::Sharp` `0px` default, skip legacy v11 `#6366f1` default override). Built collapsible 220/56px sidebar (`shell/sidebar.rs` with `BrandLockup`, electric-cyan `LIVE CANVAS` CTA, `2px` cyan active bar, bottom VRAM telemetry strip), unclipped top search bar, full-bleed `#000000` Épuré Live Canvas with collapsible `TELEMETRY` drawer, explicit Live FFT `"Start listening"` mic-privacy guard, and 1-click `Download preset` on the LiteRT-LM card.
   - **Final 100% Parity Wiring (`apps/freespeech/src/`):** Wired `DirectStreamWriter` live incremental typing (`runtime_wiring/typing.rs` with empty-final trailer guard and `ModifiersHeld` partial-edit retry), `DoorVerb::ModelSelect` (`runtime_wiring/door.rs`), non-blocking 15s delayed startup `update_checks`, `ShellCommand::DownloadLiteRtPreset`, curated `audiocpp` voices, and `claude-sonnet-5-6`/`claude-opus-5-6` model options.
   - **Opposite-Family Cross-Audit:** Authored in parallel by Claude Sonnet 5.6 (`high`) + Claude Opus 5.6 (`high`), audited by Gemini Helium High (`audit-track3-helium`, 0 CRITICAL findings; all actionable IMPORTANT findings fixed before commit).

## Verification Evidence

- `cargo xtask gate --check-fresh`: **PASSED** (all 14 crates, **835+ tests**, 0 clippy warnings `-D warnings`, **0 rebuilt GPUI units**).
- `bun run precommit`: **PASSED** (all 11 steps green, including `check:identity`, `check:no-downgrade`, `oxlint`, `tsc`, 80/80 unit tests, `prettier`, `repomix`).
- Live `./target/debug/freespeech.exe --smoke-test`: **`passed: true`**, **`libron_loaded: true`**, warm overlay reveal median **`3.085 ms`** (20 cycles, 0 focus steals), main window `435 ms`, `soft_p_core_sets_applied: true` (12 P-core LPs / 8 E-core LPs).
- Visual verification via `read_file` across generated icons (`128x128@2x.png`, 4 tray PNGs) and 5 live `PrintWindow` screenshots (`remake_dictate.png`, `remake_brain.png`, `remake_visuals.png`, `remake_live_canvas.png`, `remake_light.png`): zero visual defects, zero purple/violet drift, unclipped top search, explicit Live FFT mic privacy, full-bleed `#000000` Live Canvas, crisp Light mode.

## Waiting on Owner

- **Phase 6 Cutover Decision:** Ready for your explicit approval before removing legacy `src-tauri/`, `src/`, `package.json`, and `bun.lock` (held back per plan until you confirm).
- **Optional follow-up:** `DoorGrants::from_settings` in `crates/fs-app/src/door.rs` still defaults `model_select: false` (no stored user permission toggle yet); if you want local MCP agents to switch STT models, we can add a `model_select` grant checkbox in System -> Local MCP.

## Traps Found

- `litert-lm 0.21.0` uses `--backend=npu` (NOT `gpu`) for NVIDIA TensorRT-RTX, rejects `"auto"` in `config.json`, and `litert-lm serve` reads backend/cache/thinking only via `--config <file>`.
- On Windows, `directories::ProjectDirs` reads `FOLDERID_RoamingAppData` via Win32 Shell API rather than `$env:APPDATA`; isolated GUI runs need either a portable marker or backing up/restoring `settings.toml`.
- Keep `RUSTC_WRAPPER` unset (use `sccache` only for C/C++ via `CMAKE_*_COMPILER_LAUNCHER`) and keep `gpui-kit = "=1.2.0"` + `windows = "0.62.2"` pinned so `cargo xtask gate --check-fresh` stays at **0 rebuilt GPUI units**.
