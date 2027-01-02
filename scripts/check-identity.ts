/**
 * Fail the build when a stale product name is still in the tree.
 *
 *   bun run check:identity
 *
 * The project has been renamed once and will be renamed again. `app-meta.ts`
 * makes the *values* single-sourced, but it cannot stop a comment, a log line,
 * a doc, a workflow or a new component from spelling the name out by hand —
 * and those are exactly the places a rename misses, because nothing compiles
 * against a comment.
 *
 * So this walks every tracked file and reports two kinds of leak:
 *
 * 1. **A former name.** Any occurrence of a name in `APP.legacy` (as a word,
 *    any case), or of a former bundle identifier, outside an exemption below.
 *    Renaming again means putting the current name at the front of
 *    `APP.legacy` and updating this list — the code itself needs no edit,
 *    which is the point.
 * 2. **A retired name.** A name in `RETIRED_RE`: one nothing reads any more
 *    (no data migration, no environment fallback), so no exemption
 *    applies and a line naming it anywhere in the tree is a leak.
 * 3. **A hardcoded current name in code.** `src/**` and `src-tauri/src/**`
 *    must read the name from `appIdentity.ts` / `app_identity.rs`, never
 *    spell it. Prose — docs, comments in scripts, release notes, locales —
 *    is allowed to name the product; it is the *code* that has to survive a
 *    rename untouched.
 *
 * Exemptions are per file and carry their reason, so the next person can tell
 * "this is somebody else's identifier" from "this is our own stale string".
 * Nothing is exempted repository-wide: a broad ignore is how a leak survives.
 */

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { extname } from "node:path";

import { APP, GENERATED_PATHS } from "./app-meta";

/** Every former identity, newest first. */
const FORMER = APP.legacy;

/** A regex alternation of literal strings. */
const anyOf = (values: readonly string[]): string =>
  values.map((value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");

/** Any former name, as written. */
const FORMER_NAMES = anyOf(FORMER.map((former) => former.name));

/** Binary formats and generated output are not read as text. */
const SKIP_EXT = new Set([
  ".png",
  ".ico",
  ".icns",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
  ".wav",
  ".mp3",
  ".ogg",
  ".gguf",
  ".bin",
  ".pdf",
  ".zip",
  ".dll",
  ".exe",
  ".so",
  ".dylib",
  ".pdb",
  ".lockb",
]);

/**
 * Files whose only job is to hold the legacy spellings, plus the surfaces that
 * legitimately name the product.
 *
 * Each entry needs an `allow` regexp: a *line* in that file passes only when it
 * matches. A file-level exemption with no reason to be narrow is the first step
 * to an exemption that hides a real leak.
 */
interface Exemption {
  /**
   * Repo-relative path, or a prefix: one ending in `/` (a folder) or in `*`
   * (a file-name prefix, like the dated `docs/2026-*` plans).
   */
  file: string;
  /** A line matching this is a genuine, unreplaceable occurrence. */
  allow: RegExp;
  reason: string;
}

const EXEMPTIONS: Exemption[] = [
  // --- the machinery itself -------------------------------------------------
  {
    file: "scripts/app-meta.ts",
    allow: new RegExp(FORMER_NAMES, "i"),
    reason:
      "Defines the former identities. This is the one file a rename edits by hand.",
  },
  {
    file: "scripts/check-identity.ts",
    allow: new RegExp(FORMER_NAMES, "i"),
    reason: "This file: the patterns and reasons it matches against.",
  },
  {
    file: "src-tauri/nsis/installer.nsi",
    allow: new RegExp(
      anyOf(FORMER.map((former) => former.portableMarker)),
      "i",
    ),
    reason:
      "The portable-upgrade check accepts every marker a release has written, so a portable install made under a former name stays portable when updated.",
  },
  {
    file: "docs/2026-*",
    allow: new RegExp(FORMER_NAMES, "i"),
    reason:
      "Dated plans, handoffs and ledgers: records of what was done under the name of the time. Rewritten, they would describe work that never happened that way.",
  },
  {
    file: "docs/archive/",
    allow: new RegExp(FORMER_NAMES, "i"),
    reason: "Archived plans, kept as written.",
  },
  {
    file: "src/content/release-notes/0.10.0.md",
    allow: /Coming from Handy/,
    reason:
      "Tells someone moving from the upstream app that their data comes along.",
  },
  {
    file: "src-tauri/src/settings.rs",
    allow: /handy_keys|keyboard_implementation|wire value/,
    reason:
      'The `"handy_keys"` serde value is a frozen wire value: it is already in every user\'s settings_store.json, and a new spelling would drop the setting.',
  },
  {
    file: "src-tauri/src/settings.rs",
    allow: /handy-keys/,
    reason:
      "Names the upstream keyboard crate on the enum variant built from it.",
  },
  {
    file: "src-tauri/src/settings.rs",
    allow: /handy-computer\//,
    reason:
      "Model ids in the catalog and in the migration table, carrying the external HF org. Renaming them would break every download.",
  },
  {
    file: "src/bindings.ts",
    allow: /handy[_-]keys/,
    reason:
      'Generated from the Rust enum, so it carries both spellings the settings.rs exemptions above already carry: the frozen `"handy_keys"` wire value, and the sentence naming the upstream `handy-keys` crate.',
  },

  // --- someone else's identifiers -------------------------------------------
  {
    file: "src-tauri/src/secure_input.rs",
    allow: /handy[_-]keys/,
    reason:
      "`handy-keys` is the upstream macOS keyboard crate this file binds to.",
  },
  {
    file: "src-tauri/src/shortcut/native_keys.rs",
    allow: /handy-keys/,
    reason: "The same upstream crate, in this backend's module doc.",
  },
  {
    file: "src-tauri/src/shortcut/tauri_impl.rs",
    allow: /handy-keys/,
    reason: "Names the same upstream crate in a log prefix.",
  },
  {
    file: "src-tauri/src/shortcut/handler.rs",
    allow: /handy-keys/,
    reason: "Names the same upstream crate in a doc comment.",
  },
  {
    file: "src-tauri/Cargo.toml",
    allow: /handy-keys/,
    reason: "The dependency line for the crate above.",
  },
  {
    file: "src-tauri/Cargo.lock",
    allow: /handy-keys/,
    reason: "Generated lockfile entry for the crate above.",
  },
  {
    file: "Cargo.toml",
    allow: /handy-keys/,
    reason: "Workspace dependency line for the upstream handy-keys crate.",
  },
  {
    file: "Cargo.lock",
    allow: /handy-keys/,
    reason:
      "Generated workspace lockfile entry for the upstream handy-keys crate.",
  },
  {
    file: "apps/",
    allow: /handy[_-]keys/,
    reason: "References the upstream handy-keys keyboard crate.",
  },
  {
    file: "crates/",
    allow:
      /handy[_-]keys|handy-computer|blob\.handy\.computer|com\.pais\.handy|Handy Portable Mode/,
    reason:
      "External crate name, upstream HF/CDN model hosts, and legacy data/portable migration markers.",
  },
  {
    file: "xtask/src/upstream.rs",
    allow: /[Hh]andy/,
    reason:
      "Rust port of scripts/upstream-status.ts: tracks the upstream cjpais/Handy repository whose key in docs/upstream-watch.json is `handy`.",
  },
  {
    file: "xtask/",
    allow:
      /handy[_-]keys|cjpais\/Handy|upstream Handy|transcribe_cpp_cache|docs\/upstream-watch\.json|"handy"/,
    reason:
      "Upstream crate, upstream Handy repository tracking, and transcribe.cpp's cache root.",
  },
  {
    file: "src-tauri/src/catalog/",
    allow: /handy-computer|blob\.handy\.computer/,
    reason:
      "Hugging Face org and download host that actually serve the models. Renaming these breaks every download; they are an external address, not our name.",
  },
  {
    file: "src-tauri/src/managers/transcription.rs",
    allow: /"handy-computer\/nemotron-/,
    reason:
      "A test uses the real catalog id of Nemotron 3.5 (external HF org), so it covers the quant-sibling latency case with the model it is about.",
  },
  {
    file: "src-tauri/src/managers/model.rs",
    allow: /handy-computer|blob\.handy\.computer/,
    reason:
      "Same external model host, in the download fallback URLs and their test.",
  },
  {
    file: "src-tauri/src/language_detection/mod.rs",
    allow: /"handy-computer\/lang-id-voxlingua107-ecapa-gguf"/,
    reason:
      "The Hugging Face repo that serves the language detector's pinned file (external HF org); renaming it breaks the download.",
  },
  {
    file: "scripts/gen_catalog.py",
    allow: /handy-computer|blob\.handy\.computer/,
    reason: "Generates the catalog; the org and host above are its inputs.",
  },
  {
    file: "src/lib/modelId.ts",
    allow: /handy-computer/,
    reason:
      "The one place the external HF org is stripped off a model id for display. The org is not ours — and the pattern stops at the org name, because the source spells the separator as an escaped slash (`/^handy-computer\\//`) that a pattern including it would miss.",
  },
  {
    file: "src/lib/modelId.test.ts",
    allow: /handy-computer/,
    reason:
      "Unit test verifying displayModelId strips the external HF org prefix.",
  },
  {
    file: "scripts/tauri-runner.ts",
    allow: /"handy", "transcribe_cpp_cache"/,
    reason:
      "The CPU lane's private cache root. `get_cache_root()` in transcribe.cpp's own build script (`bindings/rust/sys/build.rs`, a separate repo) puts every persistent build artifact under `<LOCALAPPDATA>/handy/transcribe_cpp_cache/`, and that directory already exists on every developer's machine, holding the GPU caches. The CPU cache has to be a *sibling* of those, not a tree of its own, which is the whole reason it is named here: this path is not ours to rename.",
  },
  {
    file: "scripts/lib/cpu-lane.ts",
    allow: /"handy", "transcribe_cpp_cache"/,
    reason:
      "The CPU lane's private cache root, mirroring transcribe.cpp's `get_cache_root()` upstream path.",
  },
  {
    file: "scripts/upstream-status.ts",
    allow: /[Hh]andy/,
    reason:
      "Reports on the upstream cjpais/Handy repository, whose key in docs/upstream-watch.json is `handy`. It names the upstream, not this product.",
  },
  {
    file: ".github/workflows/upstream-watch.yml",
    allow: /Handy/,
    reason: "Describes the weekly report on the upstream Handy repository.",
  },
  {
    file: "scripts/track-aivorelay.ts",
    allow: /cjpais\/Handy|Handy main|fork of Handy/,
    reason:
      "References the upstream cjpais/Handy repository and commit comparisons for the AIVORelay tracker.",
  },

  // --- attribution, which must survive the rename ---------------------------
  {
    file: "LICENSE",
    allow: /[Hh]andy/,
    reason:
      "The upstream MIT notice is a legal requirement and is never edited.",
  },
  {
    file: "README.md",
    allow: /[Hh]andy|NairoDorian/,
    reason:
      "Attribution only: the fork's origin sentence under `Why FreeSpeech?`, the upstream project named in `License` and `Acknowledgments`, and the handful of upstream issue references kept as labelled history. Every path, flag, binary name and app-data directory in this file is FreeSpeech's own.",
  },
  {
    file: "AGENTS.md",
    allow: /[Hh]andy/,
    reason: "Records what this fork came from, for the next contributor.",
  },
  {
    file: "src/i18n/locales/",
    allow: /began as a fork of|"handy"/,
    reason:
      "The about page's upstream acknowledgement — a credit under the same MIT licence the code is distributed with, not a self-reference. Its own name is in the `handy` key, and the sentence names it. Kept in English in every locale, like the sibling credits above it.",
  },
  {
    file: "src/components/settings/about/AboutSettings.tsx",
    allow: /acknowledgments\.handy/,
    reason: "Renders the upstream acknowledgement above.",
  },
  {
    file: "src/content/release-notes/README.md",
    allow: /[Hh]andy|cjpais/,
    reason:
      "States what this project is a fork of and how the notes are written. Attribution, like the historical notes below it — and listed per file so a *new* note still cannot name the old product as itself.",
  },
  {
    file: "src/content/release-notes/0.9.0.md",
    allow: /[Hh]andy|cjpais/,
    reason: "A historical upstream release note; it describes that release.",
  },
  {
    file: "src/content/release-notes/0.9.6.md",
    allow: /[Hh]andy/,
    reason: "Records which upstream release this fork's 0.9.6 tracked.",
  },
  {
    file: "src/components/whats-new/markdown.test.ts",
    allow: /handy-computer\/transcribe\.cpp/,
    reason:
      "Asserts the parser against the real 0.9.0 release note, whose transcribe.cpp link is already exempted above — the test pins the exemption's content, it does not name the product.",
  },
  {
    file: "CHANGELOG.md",
    allow: /[Hh]andy/,
    reason: "Historical entries; rewritten, not erased.",
  },
  {
    file: "docs/",
    allow: /[Hh]andy|cjpais/,
    reason:
      "Design docs and plans that record the fork's history against upstream.",
  },
  {
    file: "CONTRIBUTING.md",
    allow: /[Hh]andy/,
    reason: "Contributor guide; names upstream where the lineage matters.",
  },
  {
    file: "BUILD.md",
    allow: /[Hh]andy/,
    reason:
      "The fork note names upstream as the source, and the `Handy_Multi_STT` branch is named. Every build path, bundle name and binary in this file is FreeSpeech's own.",
  },
  {
    file: ".github/PULL_REQUEST_TEMPLATE.md",
    allow: /[Hh]andy|cjpais/,
    reason: "Same, for the PR template's upstream-links checklist.",
  },
  {
    file: ".github/workflows/nix-check.yml",
    allow: /handy-computer/,
    reason:
      "The Cachix *cache* name — an external address, not our name. It is declared on cachix.io and renamed there, so it cannot be derived from app-meta.ts; the workflows are otherwise checked, which is why this is one narrow entry and not a folder-wide ignore.",
  },
  {
    file: ".nix/",
    allow: /[Hh]andy/,
    reason: "Nix helper generated against the upstream package set.",
  },
];

/** Paths whose *text* is prose and may legitimately spell the current name. */
const PROSE_EXT = new Set([".md", ".json", ".yml", ".yaml", ".nsi", ".nix"]);

const CODE_ROOTS = ["src/", "src-tauri/src/"];

/**
 * Exemption patterns are matched case-insensitively and without the `g` flag.
 *
 * Case matters here in a way it does not elsewhere: the same name appears as
 * `Handy`, `handy` and `HANDY` in the files this has to exempt, and a pattern
 * that catches one spelling but not the others turns a documented exemption
 * into a false leak. Matching case-insensitively is what makes an exemption
 * mean "this file, this identifier" rather than "this exact capitalisation".
 */
function isExempt(path: string, line: string): string | null {
  for (const entry of EXEMPTIONS) {
    const matches = entry.file.endsWith("/")
      ? path.startsWith(entry.file)
      : entry.file.endsWith("*")
        ? path.startsWith(entry.file.slice(0, -1))
        : path === entry.file;
    if (!matches) continue;
    const re = new RegExp(entry.allow.source, "i");
    if (re.test(line)) return entry.reason;
  }
  return null;
}

/** Every tracked file, so `.gitignore` decides what is part of the project. */
function trackedFiles(): string[] {
  const out = execFileSync("git", ["ls-files", "-z"], {
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  return out.split("\0").filter(Boolean);
}

interface Leak {
  path: string;
  line: number;
  text: string;
  why: string;
}

/**
 * Names retired outright: the app's working name from 0.9.7 to 0.10.0 and the
 * archived repository it was developed in. Character classes keep this file
 * from spelling them; the look-behind keeps a base64 hash from matching.
 */
const RETIRED_RE = /(?<![a-z0-9])(?:z[e]r[0]|s[2]b[2]s)/i;

const LEGACY_RE = new RegExp(`\\b(?:${FORMER_NAMES})\\b`, "i");
const LEGACY_ID_RE = new RegExp(
  `(?:${anyOf(FORMER.map((former) => former.identifier))})(?![\\w.])`,
  "i",
);

function scan(): Leak[] {
  const leaks: Leak[] = [];
  const currentRe = new RegExp(`\\b${APP.name}\\b`);

  for (const path of trackedFiles()) {
    if (SKIP_EXT.has(extname(path))) continue;
    // The generated mirrors and the file they are generated from are the
    // definition of these values, not a leak. `meta:check` is their gate: it
    // fails when one drifts from the generator, which is the failure that
    // actually matters — a hand-edit that reintroduces the old name inside a
    // generated file is caught there, because the next `meta:sync` reverts it.
    if (GENERATED_PATHS.has(path)) continue;

    let text: string;
    try {
      text = readFileSync(path, "utf8");
    } catch {
      continue;
    }
    // A NUL byte in the first block means binary; git tracks a few.
    if (text.includes("\0")) continue;

    const checkCurrent =
      CODE_ROOTS.some((root) => path.startsWith(root)) &&
      !PROSE_EXT.has(extname(path));

    const lines = text.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line === undefined) continue;
      const retired = line.match(RETIRED_RE);
      if (retired) {
        leaks.push({
          path,
          line: i + 1,
          text: line.trim(),
          why: `retired name "${retired[0]}" — nothing may name it`,
        });
        continue;
      }
      let why: string | null = null;
      const former = line.match(LEGACY_RE) ?? line.match(LEGACY_ID_RE);
      if (former) {
        why = `former name "${former[0]}"`;
      } else if (checkCurrent && currentRe.test(line)) {
        why = `hardcoded "${APP.name}" — read it from appIdentity.ts / app_identity.rs`;
      }
      if (!why) continue;
      // A line that is itself an exemption's `allow` pattern lives in this file.
      if (isExempt(path, line)) continue;
      leaks.push({ path, line: i + 1, text: line.trim(), why });
    }
  }
  return leaks;
}

const leaks = scan();

if (leaks.length === 0) {
  console.log(
    `[identity] clean — no former name (${FORMER.map((former) => former.name).join(", ")}) outside ${EXEMPTIONS.length} documented exemptions`,
  );
  process.exit(0);
}

console.error(
  `[identity] ${leaks.length} stale reference${leaks.length === 1 ? "" : "s"}:`,
);
let last = "";
for (const leak of leaks) {
  if (leak.path !== last) {
    console.error(`\n  ${leak.path}`);
    last = leak.path;
  }
  console.error(`    ${leak.line}: ${leak.why}`);
  console.error(`      ${leak.text.slice(0, 160)}`);
}
console.error(
  "\nRead the name from appIdentity.ts / app_identity.rs — or, if this is " +
    "somebody else's identifier, add a narrow exemption in " +
    "scripts/check-identity.ts with the reason.",
);
process.exit(1);
