# Handoff

Rewritten at the end of every session (AGENTS.md, "Working as an agent
here"); `bun run brief` prints it. The history is in git.

## State on 2027-01-02

**All Phases 0–5 of the FreeSpeech -> GPUI "Speech-to-Text Ultimate" rewrite are LANDED, CROSS-AUDITED, VERIFIED, AND PUSHED TO `origin/main` (`d9a594c4e`)!**

The pure-Rust + GPUI (`gpui-kit = "=1.2.0"`) workspace spans **14 crates across 7 machine-enforced layers** (`cargo xtask layers`), passing **661 / 661 unit, RT zero-allocation, and headless GPUI tests**, **0 clippy warnings** (`--workspace --all-targets -- -D warnings`), **0 rebuilt GPUI units** (`cargo xtask gate --check-fresh` in 14.1 s), and **11 / 11 `bun run precommit` checks**.

**Paused cleanly BEFORE Phase 6 cutover:** `src-tauri/`, `src/`, `package.json`, and `bun.lock` remain 100% intact and untouched pending explicit maintainer sign-off to soak and delete the legacy Tauri/SolidJS stack.

### Verified Kill-Gates (0–5 ALL GREEN)

- **Kill-Gate 0 (`2fefd6aa4`, `7a3870ca1`, `3466e1e51`):** `xtask` + `apps/freespeech-spike` + `fs-platform` overlay/tray hooks; `uses_direct_composition: true`, `0` focus steals over Notepad, `0` rebuilt GPUI units.
- **Kill-Gate 1 (`c5243f3b9`, `b2bd88180`, `8af158ffd`, `7335ac1aa`, `b63cae3dc`, `310bafc1e`):** Layers 0–4 complete (`fs-core` 17/17, `fs-settings` 13/13 + v11 JSON migrator, `fs-store` 27/27 FTS5/TinyASR/Argon2id+XChaCha20-Poly1305 Recall vault, `fs-audio` 123/123 incl. 10/10 zero-alloc Noodle AVX2 Multi-FFT + circular/linear/wave `ScopeEngine`, `fs-engine` 26/26 Multi-STT/TinyASR/worker IPC/dynamic `audiocpp` TTS seam, `fs-app` 77/77 with **0 GPUI & 0 C++**, Noodle `merged_hearing` validator, hardened `LlamaSupervisor`, `fs-door` + `rmcp 3.17` MCP).
- **Kill-Gate 2 (`c65d26512`, `7be941f4d`, `8d418d87c`):** Complete `fs-platform` (75/75 tests, incl. native Windows soft P-core CPU Sets `cpu_qos.rs`) + headless `apps/cli` (`freespeech-cli`, 24/24 tests, **0 GPUI / 0 `fs-ui`** in `cargo tree`, live `--version`, `--list-devices` RTX 4070/Iris Xe/CPU/WASAPI, `--list-models` detecting installed GGUF models).
- **Kill-Gate 3 (`7be941f4d`, `d9a594c4e`):** `apps/freespeech` GPUI desktop app wired directly to Phase 4 `UltimateShellView` (56/56 tests, P-core self-boost `12P+8E`, DirectComposition crash guard, 3-state `Headless`/`Warm`/`Active`, durable log sink). Live `./target/debug/freespeech.exe --smoke-test` **`passed: true`**: `cold_reveal_ms: 2.044 ms`, `warm_median_ms: 0.806 ms` across 20 cycles (`0` focus steals), `main_window_ms: 66.9 ms`, `PrintWindow` screenshot visually verified.
- **Kill-Gate 4 (`9adcb218d`):** Phase 4 8-Workspace `UltimateShellView` (`crates/fs-ui/src/shell/`, 16 files, 8,532 LOC) with `Ctrl+1..8`, `Ctrl+K` Command Palette, `F12` Log Console (redacted view-only filtering), 22 px Status Bar (4 popovers + Latency Receipts + Fix-Last-Take), native GPU `paint_quad` Statistics charts, embedded Overlay/Live FFT/Live Canvas, Recall vault, Multi-STT, and MCP grant toggles — **158/158 `fs-ui` tests** (beating `>= 100` by +58), 0 rebuilt GPUI units.
- **Kill-Gate 5 (`3fce2b14e`, `7fd779df1`):** `fs-build-info` (3/3), `fs-update` (38/38: Ed25519 minisign + 18-key `latest.json` + signed-version replay guard + MSI detection), WebView2-free `packaging/windows/installer.nsi`, pure-Rust `cargo xtask package` / `release` (16/16 `xtask` tests incl. live Ed25519 sign->verify roundtrip; dry-run stages all 14 real payloads `freespeech.exe` + `freespeech-cli.exe` + `ggml*.dll` + portable marker), and lean `.github/workflows/gpui-ci.yml` (preserving `upstream-watch.yml` & `gpu-backends.yml`).

### Waiting on the Owner

1. **Optional one-time elevated Windows P-Core boost (`scripts/windows/boost-pcores-admin.ps1`):** Run in an elevated PowerShell (`powershell -ExecutionPolicy Bypass -File scripts/windows/boost-pcores-admin.ps1`) to persist Windows `HETEROPOLICY=4` / `HETEROCONTAINMENTPOLICY=0` + Process Lasso soft P-core `CPUSets=(0-11)` on `config\prolasso.ini` and `config\Blank\prolasso.ini` (with timestamped backups; `-Revert` restores). FreeSpeech itself already applies soft P-core CPU Sets at startup via `crates/fs-platform/src/cpu_qos.rs`.
2. **Try the live GPUI desktop app & CLI:**
   - Desktop app: `cargo xtask dev --cpu` (or `.\target\debug\freespeech.exe`)
   - Headless CLI: `.\target\debug\freespeech-cli.exe --list-devices` / `--list-models` / `--daemon`
3. **Phase 6 Cutover Sign-Off:** Once satisfied after real-world soak on the GPUI app, give the go-ahead to delete legacy `src-tauri/`, `src/`, `package.json`, `bun.lock`, and switch `Cargo.toml` / release workflows exclusively to the GPUI workspace.

### Traps & Operational Notes

- **CPU-lane build env:** Always set `RUSTC_WRAPPER=sccache`, `TRANSCRIBE_MODEL_SET=full`, `TRANSCRIBE_CMAKE_ARGS=-DTRANSCRIBE_CUDA=OFF`, and `TRANSCRIBE_CACHE_DIR=%LOCALAPPDATA%\handy\transcribe_cpp_cache\cpu-only` when running `cargo test`/`cargo build` locally (or simply run `cargo xtask gate --check-fresh`, which sets this posture automatically).
- **Zero-rebuild GPUI invariant:** Never add new `windows 0.62.2` crate features to `fs-ui` or `apps/freespeech`, and keep `--features freespeech/ui-test,freespeech-spike/ui-test` aligned across dev and test runs (`0` rebuilt GPUI units).
- **Git staging hygiene:** 15 untouched legacy files can show LF/CRLF stat noise in `git status --short`; always stage explicit paths instead of `git add -A`. Never touch `+ Handy_benchmarks` or `stash@{0}`.
- **Product identity:** Never spell the former upstream name outside explicit MIT attribution or `scripts/check-identity.ts` exemptions (`bun run precommit` enforces `check:identity` on every commit).
