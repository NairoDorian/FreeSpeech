/**
 * Local release-readiness and preparation CLI.
 *
 *   bun run release:check              # verify version alignment, gates, notes, tag & CI
 *   bun run release:prepare <x.y.z>    # bump version via app-meta, scaffold release notes
 */

import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { APP } from "./app-meta";

const ROOT = resolve(import.meta.dir, "..");

function runOutput(cmd: string, args: string[]): { ok: boolean; out: string } {
  const res = spawnSync(cmd, args, {
    cwd: ROOT,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  return {
    ok: res.status === 0,
    out: `${res.stdout ?? ""}${res.stderr ?? ""}`.trim(),
  };
}

function checkVersionConsistency(): { ok: boolean; detail: string } {
  const pkg = JSON.parse(
    readFileSync(resolve(ROOT, "package.json"), "utf8"),
  ) as { version: string };
  const tauriConf = JSON.parse(
    readFileSync(resolve(ROOT, "src-tauri/tauri.conf.json"), "utf8"),
  ) as { version: string };
  const cargoToml = readFileSync(resolve(ROOT, "src-tauri/Cargo.toml"), "utf8");
  const cargoVersionMatch = cargoToml.match(/^version\s*=\s*"([^"]+)"/m);
  const cargoVersion = cargoVersionMatch?.[1] ?? "<missing>";

  const mismatches: string[] = [];
  if (pkg.version !== APP.version) {
    mismatches.push(`package.json=${pkg.version}`);
  }
  if (tauriConf.version !== APP.version) {
    mismatches.push(`tauri.conf.json=${tauriConf.version}`);
  }
  if (cargoVersion !== APP.version) {
    mismatches.push(`Cargo.toml=${cargoVersion}`);
  }

  if (mismatches.length > 0) {
    return {
      ok: false,
      detail: `APP.version=${APP.version} disagrees with ${mismatches.join(", ")} (run bun run meta:sync)`,
    };
  }
  return { ok: true, detail: `all manifests aligned at v${APP.version}` };
}

function cmdCheck(): void {
  console.log(`\n${APP.name} Release Readiness Check (v${APP.version})\n`);
  let failures = 0;

  const report = (
    status: "PASS" | "WARN" | "FAIL",
    label: string,
    detail: string,
  ) => {
    const icon = status === "PASS" ? "✓" : status === "WARN" ? "!" : "✗";
    console.log(`  [${icon}] ${label}: ${detail}`);
    if (status === "FAIL") failures++;
  };

  // 1. Version alignment
  const ver = checkVersionConsistency();
  report(ver.ok ? "PASS" : "FAIL", "Version alignment", ver.detail);

  // 2. Identity & metadata sync
  const metaCheck = runOutput("bun", ["scripts/app-meta.ts", "--check"]);
  report(
    metaCheck.ok ? "PASS" : "FAIL",
    "meta:check",
    metaCheck.ok ? "identity mirrors in sync" : metaCheck.out.split("\n")[0],
  );

  const idCheck = runOutput("bun", ["scripts/check-identity.ts"]);
  report(
    idCheck.ok ? "PASS" : "FAIL",
    "check:identity",
    idCheck.ok ? "clean" : idCheck.out.split("\n")[0],
  );

  const noDowngrade = runOutput("bun", ["scripts/check-no-downgrade.ts"]);
  report(
    noDowngrade.ok ? "PASS" : "FAIL",
    "check:no-downgrade",
    noDowngrade.ok ? "no downgrades" : noDowngrade.out.split("\n")[0],
  );

  // 3. Working tree status
  const gitStatus = runOutput("git", ["status", "--porcelain"]);
  if (gitStatus.ok && gitStatus.out.length === 0) {
    report("PASS", "Working tree", "clean");
  } else {
    const count = gitStatus.out ? gitStatus.out.split("\n").length : 0;
    report(
      "WARN",
      "Working tree",
      `${count} uncommitted path(s) — commit or clean before tagging`,
    );
  }

  // 4. Release notes
  const notesPath = resolve(
    ROOT,
    "src/content/release-notes",
    `${APP.version}.md`,
  );
  if (existsSync(notesPath)) {
    report(
      "PASS",
      "Release notes",
      `src/content/release-notes/${APP.version}.md present`,
    );
  } else {
    report(
      "WARN",
      "Release notes",
      `src/content/release-notes/${APP.version}.md missing (run bun run release:prepare ${APP.version} to scaffold)`,
    );
  }

  // 5. Remote tag existence
  const tagName = `v${APP.version}`;
  const lsRemote = runOutput("git", [
    "ls-remote",
    "--tags",
    "origin",
    `refs/tags/${tagName}`,
  ]);
  if (!lsRemote.ok) {
    report("WARN", "Remote tag check", "unable to reach origin");
  } else if (lsRemote.out.includes(`refs/tags/${tagName}`)) {
    report(
      "WARN",
      "Remote tag",
      `${tagName} already exists on origin — bump version with bun run release:prepare <next-version> before cutting a new stable release`,
    );
  } else {
    report("PASS", "Remote tag", `${tagName} is available on origin`);
  }

  // 6. Latest CI status on origin/main (optional if gh authenticated)
  const ghRuns = runOutput("gh", [
    "run",
    "list",
    "--branch",
    "main",
    "--limit",
    "5",
    "--json",
    "name,conclusion,status,headSha",
  ]);
  if (ghRuns.ok && ghRuns.out.startsWith("[")) {
    try {
      const runs = JSON.parse(ghRuns.out) as Array<{
        name: string;
        conclusion: string | null;
        status: string;
        headSha: string;
      }>;
      const summary = runs
        .slice(0, 4)
        .map((r) => `${r.name}=${r.conclusion ?? r.status}`)
        .join(", ");
      report("PASS", "Recent main CI", summary || "no runs yet");
    } catch {
      report("WARN", "Recent main CI", "could not parse gh output");
    }
  } else {
    report("WARN", "Recent main CI", "gh CLI unavailable or unauthenticated");
  }

  console.log("");
  if (failures > 0) {
    console.error(`Release check failed with ${failures} error(s).`);
    process.exit(1);
  }
  console.log("Release check finished with no blocking errors.");
}

function cmdPrepare(nextVersion: string | undefined): void {
  if (!nextVersion || !/^\d+\.\d+\.\d+$/.test(nextVersion)) {
    console.error(
      "Usage: bun run release:prepare <x.y.z>   (strict numeric SemVer for OS installers)",
    );
    process.exit(1);
  }

  console.log(`Preparing ${APP.name} v${nextVersion}...`);
  execFileSync("bun", ["scripts/app-meta.ts", "--set", nextVersion], {
    cwd: ROOT,
    stdio: "inherit",
  });

  const notesRel = `src/content/release-notes/${nextVersion}.md`;
  const notesPath = resolve(ROOT, notesRel);
  if (!existsSync(notesPath)) {
    const template = `# ${APP.name} v${nextVersion}\n\n## Highlights\n\n- Describe the headline improvements in this release.\n\n## Fixes\n\n- List notable bug fixes.\n`;
    writeFileSync(notesPath, template, "utf8");
    console.log(`Created release notes scaffold: ${notesRel}`);
  } else {
    console.log(`Keeping existing release notes: ${notesRel}`);
  }

  execFileSync("bun", ["scripts/app-meta.ts", "--check"], {
    cwd: ROOT,
    stdio: "inherit",
  });

  console.log(`
Next steps to cut v${nextVersion}:
  1. Edit ${notesRel} with user-facing release notes.
  2. Run \`bun run precommit:full\` and \`bun run test:playwright\`.
  3. Commit and push to \`main\`.
  4. Dispatch the GitHub Actions "Release" workflow (draft by default, or set publish=true).
`);
}

const [subcmd, arg] = process.argv.slice(2);
if (subcmd === "check" || !subcmd) {
  cmdCheck();
} else if (subcmd === "prepare") {
  cmdPrepare(arg);
} else {
  console.error(
    `Unknown subcommand "${subcmd}". Expected "check" or "prepare".`,
  );
  process.exit(1);
}
