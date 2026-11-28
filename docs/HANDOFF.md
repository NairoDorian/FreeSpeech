# Handoff

Rewritten at the end of every session (AGENTS.md, "Working as an agent
here"); `bun run brief` prints it. The history is in git.

## State on 2026-11-28

**FreeSpeech v0.10.0 is released**
(<https://github.com/NairoDorian/FreeSpeech/releases/tag/v0.10.0>), with its
CUDA add-on (built for engine `17a02066`). `main` has moved on since: these
are unreleased (CHANGELOG `[Unreleased]`).

### Done this session

- **Models live in FreeSpeech's own folder:**
  `<app data>/models/<publisher>/<repo>/<file>.gguf`. They are downloaded
  straight from the pinned `resolve/<revision>` URL, never into the shared
  Hugging Face cache. The `hf-hub` crate is gone.
  - The first start moves the speech models an earlier version left in the
    cache, and any catalog file at the top of the folder, into that layout.
  - Other tools' files in the cache are not touched.
- **The app's 0.9.7–0.10.0 working name is retired.** It is out of the code,
  the docs, the release notes and the engine (transcribe.cpp `48bb8a18`,
  pinned).
  - No profile migration, no environment fallback and no portable marker for
    it are left.
  - Recall vaults get a new magic and verifier; old vaults still open (test
    `a_vault_from_before_the_format_change_still_opens`).
  - `check:identity` fails on it anywhere in the tree (`RETIRED_RE`, no
    exemptions).
- **The startup log no longer dumps the settings** (API keys included). The
  debug-only history migration check says what it is.
- **`check-transcribe-deps`:**
  - points an edge cargo moved back at its old version when cargo accepts it;
  - remembers a refused commit in `src-tauri/target/check-transcribe-deps-refused.json`
    until the remote moves;
  - keeps cargo's output unless it fails.

  The no-downgrade check compares dependency edges only. The Tauri plugins
  are at `1069850e`, with `iana-time-zone` → `windows-core 0.62.2` kept.

- **The maintainer's machine:**
  - The old local build's data folders are cleaned up. `%APPDATA%\com.pais.handy`
    holds Handy's profile again: the old build had moved it away.
  - The signing key files in `~/.tauri` are renamed to `freespeech.key*`.
    The runner no longer looks for the old file name, so this rename was
    required.

### Waiting on the owner

1. **A Mac** to try the overlay ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
2. **The v0.10.0 release notes on GitHub** are the generated ones and may name
   the retired name. Edit them on the release page if wanted.
3. **A GitHub branch named after the archived repository**,
   `archive/<archived repo>-main`, holds that repository's own line. Rename it
   (Settings → Branches) or delete it if wanted. Your local copy of it was
   deleted, since nothing in it was missing from that branch.
4. The five `settings_store.json.*` backups in the profile folder are old
   snapshots that hold the retired name once each. Delete them if they are no
   longer wanted.

### Next

- The next release: dispatch `release.yml`, check the draft, publish. The CUDA
  add-on must be rebuilt for the pinned engine (`95be7850`).
- CUDA add-on for Linux, a signature on the add-on index, ROCm
  ([GPU_BACKENDS.md](GPU_BACKENDS.md)).
- tauri-specta PRs #293 and #294: when both merge, retire the fork.
- The Nix check stays red until bun2nix reads Bun's current lockfile.

### Verified, and how

- **The old 0.9.7 build is gone** (2026-11-28, uninstalled by the owner): no
  install folder, profile folder, shortcut, uninstall, autostart or software
  registry key, notification registration or process is left. Its temp logs and
  a 719 MB Playwright download in `%TEMP%`, the engine probe's build output and
  the archived fork's git remote were removed. The engine's probe harness was
  renamed to match its script (transcribe.cpp `95be7850`, pinned).
- **Old builds deleted** at the owner's request (2026-11-28). In the engine
  checkout: `build/integration` (862 MB of September–October integration
  scratch, the source snapshot with it), six standalone CMake builds under
  `build/` and four `build-*` trees untouched since October (about 3 GB). In
  FreeSpeech: `prune:target` removed 1.4 GB of stale incremental caches. Kept:
  the active `build/` tree, the `build-*` trees used this month, and
  `build/diagnostics` (its `r2t2-reference` is the R2T2 checkpoint the engine's
  docs point to).

- **On the real profile and cache** (headless `--list-models` of a CPU-lane
  debug build): 17 model files moved into `models/<publisher>/<repo>/`, 16
  from the cache, one of them through a dedup-store link chain, and one from
  the top of the folder. Five cache repos were removed, every model lists as
  installed, and no GGUF is left in the cache. TTS, OCR and embedding repos
  and a few README/LICENSE files fetched by other tools stay.
- `managers::model` tests, 44, including adoption from a fake HF cache, a
  spare cache copy, a link chain into a dedup store (shared data stays), the
  top-level tidy (wrong size and taken place are left
  alone) and delete leaving no empty folder.
- Recall tests (15) with an old-format vault.
- `bun run precommit` green; CPU-lane clippy `--all-targets` clean; the full
  Rust suite 585 passed, 0 failed (two identity tests now allow a single
  former name).
- The pin step was run against the real lock: engine `02f030c8` → `db8c3c47` →
  `48bb8a18`, each with "nothing else in the lock moved". The no-downgrade
  check is clean.
- The engine rename: 30 files, clang-format leaves them unchanged, pushed as
  `48bb8a18`.

### Traps found

- **A previous version looks for models in the HF cache only.** After this
  build moves them, the installed v0.10.0 downloads them again until it
  updates.
- **Dropping a former identity drops its migration.** An identity removed
  from `FORMER_IDENTITIES` stops being migrated and its env prefix stops being
  read. That was deliberate here, because the name was only ever installed on
  this machine.
- `String.replace(str, str)` expands `$&`, `` $` `` and `$1` in the
  replacement. Use a replacer function in patch scripts: one such script
  pasted a file into itself.
- `check:identity` scans tracked files only: stage new files before trusting a
  green gate.
- The longer name changes markdown table widths, so run prettier after a
  mechanical rename.
