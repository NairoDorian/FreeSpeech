# AGENTS.md

This file provides guidance to AI coding assistants working with code in this repository.

**The product is FreeSpeech**, a pure-Rust GPUI desktop speech-to-text app. It began as a fork of the MIT-licensed [Handy](https://github.com/cjpais/Handy) project by CJ Pais — credited in `LICENSE`, `README.md` and the About page — and is now its own project with its own name, identity and release line. It lives on `main` of [NairoDorian/FreeSpeech](https://github.com/NairoDorian/FreeSpeech), which carries its full history. Upstream Handy and the AIVORelay fork are followed with `cargo xtask upstream`, not through GitHub's fork banner.

- **Never spell the product name by hand.** Read the constants in `fs_core::identity` (`crates/fs-core/src/identity.rs`). `cargo xtask identity` fails on a stale former name.
- **Attribution stays.** The upstream notice in `LICENSE` is a legal requirement and is never edited; the fork's origin is named in prose.
- **The version** is `[workspace.package]` in the root `Cargo.toml`.

## Commands

```bash
cargo xtask brief                   # session start: branch, dirty state, transcribe-fork, handoff
cargo xtask dev --cpu               # run the app; the usual loop
cargo xtask dev --fast              # the same with CUDA for the local GPU
cargo xtask test --changed          # packages you touched and their dependents
cargo xtask gate --quick            # fmt, layers, identity — what the commit hook runs
cargo xtask gate                    # plus clippy -D warnings and tests
cargo xtask gate --check-fresh      # also fails if GPUI units were rebuilt
cargo xtask icons                   # regenerate the icons
cargo xtask package --release --portable   # Windows installer (build first)
cargo xtask upstream                # what Handy and AIVORelay landed, and watched items
cargo xtask identity                # stale product name and version check
cargo pipeline --wait               # CI runs of HEAD, followed to the end
```

Also: `layers`, `build`, `release`, `prune`, `edit-loop` (`cargo xtask --help`). Platform prerequisites and packaging are in [BUILD.md](BUILD.md).

**`rtk` is used for every shell command** on the maintainer's machine (`rtk git …`, `rtk cargo …`, `rtk gh …`).

## The gate

```bash
git config core.hooksPath .githooks   # once per clone
cargo xtask gate                      # before pushing
```

The commit hook runs `cargo xtask gate --quick`, which compiles none of the app. Run the full gate before you push, and `--check-fresh` before a release or a PR.

- **Dependencies only move forward.** No version, lockfile edge or toolchain is reverted or downgraded. No tool enforces this now, so read the `Cargo.lock` diff.
- `gpui-kit = "=1.2.0"` and `windows = "0.62.2"` are pinned on purpose: they keep `gate --check-fresh` at zero rebuilt GPUI units.
- Leave `RUSTC_WRAPPER` unset; xtask uses `sccache` for C and C++ only.
- Tests, benchmarks and live checks use the CPU lane, never a CUDA or release build.

## Working as an agent here

- **Start with `cargo xtask brief`** and read the state rather than re-deriving it.
- **Finish the piece in hand.** The owner's messages queue while you work: a new one is the next piece, not an interruption, unless it says to stop. When a step has run long, say in one line what you are doing.
- **Decide what is small and reversible, and say what you decided.** Stop for what is not: secrets, publishing (a release, an issue or PR upstream), deleting anything you did not create, and another session's uncommitted work, which is never discarded.
- **Push when the gate is green, then read CI in the background** with `cargo pipeline --wait`. A red run is fixed forward in a new commit.
- **Before posting upstream** (Handy, transcribe.cpp's upstream, GPUI), read that project's contribution rules, AI policy and templates, and follow them.
- **End by rewriting [`docs/HANDOFF.md`](docs/HANDOFF.md):** what is in flight, what waits on the owner, what was verified and how, and the traps found. It replaces the previous one; the history is in git.

## Paired development with transcribe.cpp

**You may change the engine yourself.** The maintainer has given every agent working on FreeSpeech full authority (2026-11-26) to edit, build, test, commit and push the transcribe.cpp fork — the working copy at `C:/Users/Z/Downloads/PROJECTS/transcribe-fork`, remote `NairoDorian/transcribe.cpp` `main` — whenever FreeSpeech needs an engine fix, improvement or adjustment. Do not work around an engine problem in the app when the right fix is in the engine: fix it there and push it.

- Before editing, check `git status` and `git worktree list` there (another session may have uncommitted work — never discard it), read its `AGENTS.md`, keep each commit focused, run its own tests, push, then verify in FreeSpeech.
- The engine is pinned by explicit `rev` in the three `transcribe-cpp*` lines under `[patch.crates-io]` in the root `Cargo.toml`. To pick up a push, move those and their `Cargo.lock` entries together, and check that nothing else moved backwards. The pin is always the GitHub URL, never a local path.
- Before changing capture preprocessing, VAD or RNNoise, stream defaults, model capabilities or the engine integration, read [`docs/TRANSCRIBE_CPP_INTEGRATION.md`](docs/TRANSCRIBE_CPP_INTEGRATION.md) and the engine's `docs/freespeech-engine-integration.md`. Check the C++ behaviour against this app's real Rust call sites, including defaulted `StreamOptions`.
- The engine's `docs/fork/README.md` says what the fork changes against upstream; its `docs/environment-variables.md` lists every runtime switch.

How the other forked dependencies are edited is in [docs/FORKS.md](docs/FORKS.md): always in their own working copies, never under `target/` or `~/.cargo/git/checkouts`.

## Text-to-speech and audiocpp-rs

audio.cpp provides the voice; transcribe.cpp keeps speech-to-text. The binding lives in `C:/Users/Z/Downloads/PROJECTS/audiocpp-rs`: read its `AGENTS.md` and `docs/coexistence.md` before changing how it is linked or loaded, since it brings a second ggml into the process. The app loads the runtime dynamically from `<app data>/tts-runtime/`.

## Workspace layout

Seven layers, strictly bottom-up, enforced by `cargo xtask layers`:

| Layer | Crates                                          | Holds                                                          |
| ----- | ----------------------------------------------- | -------------------------------------------------------------- |
| L0    | `fs-core`                                       | Base types, errors, traits, identity, logging, redaction       |
| L1    | `fs-platform`                                   | OS integration: paths, hotkeys, paste, tray, overlay windows   |
| L2    | `fs-settings`, `fs-build-info`, `fs-update`     | Settings and migration, build facts, updater                   |
| L3    | `fs-audio`, `fs-store`                          | Audio DSP, SQLite history, model catalog, Recall               |
| L4    | `fs-engine`, `fs-app`                           | transcribe.cpp wrapper; headless coordinator, LLM, MCP         |
| L5    | `fs-ui`                                         | The GPUI interface                                             |
| L6    | `apps/freespeech`, `apps/cli` (`freespeech-cli`) | The applications (and `freespeech-spike`)                     |

- Only `fs-engine` (and the spike) depend on `transcribe-cpp`.
- L0–L4 and `freespeech-cli` are headless: no `gpui-kit`, no `fs-ui`.
- OS-specific `cfg(...)` lives in `fs-platform` and `apps/` only.
- `fs-build-info` and `fs-update` are for applications only.

Invariants to keep:

- **One VAD owner.** Capture is gated once; streams are opened with `enable_vad: false`.
- **Recordings with under 200 ms of measured speech are never decoded** (`MIN_SPEECH_MS_TO_TRANSCRIBE`): speech models invent text on silence.
- Linux and macOS code is not compiled on the maintainer's machine; only CI proves it.

The design notes for the 0.11 app (Tauri) — behaviour and reasoning for VAD, Live Mode, Live FFT, direct streaming, Multi-STT streaming and Recall — are in git: `git show 5694036de:AGENTS.md`. Read the relevant one before changing that behaviour; its file paths no longer exist. Multi-STT streaming is also covered in [docs/MULTI_STT_STREAMING.md](docs/MULTI_STT_STREAMING.md), and the visual design in [DESIGN.md](DESIGN.md).

## Performance first

This is a real-time tool. Read [docs/PERFORMANCE.md](docs/PERFORMANCE.md) before adding a feature, setting, poll, event, dependency or thread: it holds the latency budget per path and the rules (the audio thread is allocation-free, hot toggles are atomics, nothing blocks the UI thread, events are throttled and gated, resources stay warm, child processes run detached on a supervisor thread, meters sample on one thread). State the cost of any new thread, poll or dependency in the commit message.

## Logging

The app logs to stderr, a durable file in the logs directory and an in-memory ring that feeds the F12 log console and crash dumps (`apps/freespeech/src/logging.rs`). It captures Info, or Debug with `--debug`; other crates are heard from Warn up. Every line goes through `redact_secrets`. [docs/LOGGING.md](docs/LOGGING.md) still describes the 0.11 policy.

## GitHub workflow for AI coding assistants

**MANDATORY. Before opening any PR, issue, or discussion in this repo: you MUST read the relevant template file and follow it strictly**, including sections that look ceremonial (checklists, AI Assistance disclosures, "Human Written Description").

- **Opening a PR:** read [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md). Every section is mandatory. If a section requires a human-written paragraph, leave a clear TODO and ask the human contributor to fill it in — do not invent their voice.
- **Opening an issue:** read [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/). Blank issues are disabled; use `bug_report.md` for bugs. Feature requests go to [Discussions](https://github.com/NairoDorian/FreeSpeech/discussions).
- **Proposing a feature:** new features need community support in Discussions before a PR is opened.
- **Full contributor workflow:** [CONTRIBUTING.md](CONTRIBUTING.md).

**Commits:** use conventional commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`) and focus the message on _why_. End the message with `Co-Authored-By: Claude Code <noreply@anthropic.com>` when an assistant wrote it.
