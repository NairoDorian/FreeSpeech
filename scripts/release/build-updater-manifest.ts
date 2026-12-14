/**
 * Stage cross-platform release artifacts, build Tauri v3 `latest.json`, and
 * emit `SHA256SUMS.txt`.
 *
 * Usage:
 *   bun scripts/release/build-updater-manifest.ts \
 *     --input-dir ./artifacts \
 *     --out-dir ./release-assets \
 *     --repo owner/repo \
 *     --tag latest-dev \
 *     --channel dev \
 *     --sha <full-sha> \
 *     --commit-count <n>
 */

import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { basename, join, relative, resolve } from "node:path";
import { parseArgs } from "node:util";
import { APP } from "../app-meta";
import {
  buildUpdaterManifest,
  classifyAsset,
  EXPECTED_PLATFORM_KEYS,
  formatChannelVersion,
  formatSha256Sums,
  validateMinisignBase64,
  type ClassifiedAsset,
  type ReleaseChannel,
  type SignedReleaseAsset,
} from "./manifest-lib";

function walkFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      // Skip raw macOS .app bundle directories; release uploads use .dmg + .app.tar.gz.
      if (entry.name.endsWith(".app")) continue;
      results.push(...walkFiles(full));
    } else if (entry.isFile()) {
      results.push(full);
    }
  }
  return results;
}

function sha256File(path: string): string {
  const hash = createHash("sha256");
  hash.update(readFileSync(path));
  return hash.digest("hex");
}

function main() {
  const { values } = parseArgs({
    options: {
      "input-dir": { type: "string" },
      "out-dir": { type: "string" },
      repo: { type: "string", default: `${APP.repoOwner}/${APP.repoName}` },
      tag: { type: "string" },
      channel: { type: "string", default: "dev" },
      version: { type: "string", default: APP.version },
      sha: { type: "string", default: "" },
      "commit-count": { type: "string", default: "0" },
      "notes-file": { type: "string" },
      notes: { type: "string" },
      "pub-date": { type: "string" },
      "require-all-platforms": { type: "boolean", default: false },
    },
    strict: true,
  });

  const inputDir = values["input-dir"]
    ? resolve(values["input-dir"])
    : undefined;
  const outDir = values["out-dir"] ? resolve(values["out-dir"]) : undefined;
  const tag = values.tag;
  const channel = values.channel as ReleaseChannel;

  if (!inputDir || !outDir || !tag) {
    console.error(
      "Usage: build-updater-manifest.ts --input-dir <dir> --out-dir <dir> --tag <tag> [--channel dev|nightly|weekly|stable] [--sha <sha>] [--commit-count <n>]",
    );
    process.exit(1);
  }
  if (!existsSync(inputDir)) {
    console.error(`Input directory does not exist: ${inputDir}`);
    process.exit(1);
  }

  mkdirSync(outDir, { recursive: true });

  const files = walkFiles(inputDir);
  const payloads = new Map<
    string,
    { path: string; classified: ClassifiedAsset }
  >();
  const signatures = new Map<string, string>();
  const stagedNames = new Set<string>();

  for (const filePath of files) {
    const name = basename(filePath);
    if (name === "latest.json" || name === "SHA256SUMS.txt") continue;

    const relParent = relative(inputDir, filePath)
      .split(/[\\/]/)
      .slice(0, -1)
      .join("/");
    const classified = classifyAsset(name, relParent);
    if (!classified) {
      console.log(`[manifest] skipping unclassified file: ${name}`);
      continue;
    }

    const destPath = join(outDir, classified.stagedName);
    if (stagedNames.has(classified.stagedName)) {
      console.warn(
        `[manifest] duplicate staged filename ${classified.stagedName} (keeping first)`,
      );
      continue;
    }
    copyFileSync(filePath, destPath);
    stagedNames.add(classified.stagedName);

    if (classified.isSignature) {
      const sigContent = readFileSync(filePath, "utf8").trim();
      if (!validateMinisignBase64(sigContent)) {
        console.error(
          `[manifest] invalid minisign signature in ${filePath} (${classified.stagedName})`,
        );
        process.exit(1);
      }
      signatures.set(classified.payloadStagedName, sigContent);
    } else if (classified.isUpdaterPayload) {
      payloads.set(classified.stagedName, { path: destPath, classified });
    }
  }

  const signedAssets: SignedReleaseAsset[] = [];
  for (const [stagedName, entry] of payloads.entries()) {
    const signature = signatures.get(stagedName);
    if (!signature) {
      console.warn(
        `[manifest] updater payload missing .sig sidecar: ${stagedName}`,
      );
      continue;
    }
    signedAssets.push({
      stagedName,
      signature,
      classified: entry.classified,
    });
  }

  if (signedAssets.length === 0) {
    console.error(
      "[manifest] no signed updater payloads found; refusing to emit empty latest.json",
    );
    process.exit(1);
  }

  let notes = values.notes ?? "";
  if (values["notes-file"] && existsSync(values["notes-file"])) {
    notes = readFileSync(values["notes-file"], "utf8").trim();
  }

  const commitCount = Number.parseInt(values["commit-count"] ?? "0", 10) || 0;
  const manifestVersion = formatChannelVersion(
    values.version ?? APP.version,
    channel,
    commitCount,
    values.sha ?? "",
  );
  const pubDate = values["pub-date"] ?? new Date().toISOString();

  const manifest = buildUpdaterManifest({
    version: manifestVersion,
    notes,
    pubDate,
    repo: values.repo ?? `${APP.repoOwner}/${APP.repoName}`,
    tag,
    signedAssets,
  });

  const missingKeys = EXPECTED_PLATFORM_KEYS.filter(
    (k) => !(k in manifest.platforms),
  );
  if (missingKeys.length > 0) {
    const msg = `[manifest] missing ${missingKeys.length} expected platform key(s): ${missingKeys.join(", ")}`;
    if (values["require-all-platforms"]) {
      console.error(msg);
      process.exit(1);
    } else {
      console.warn(msg);
    }
  }

  const manifestPath = join(outDir, "latest.json");
  writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  stagedNames.add("latest.json");

  const checksumEntries: Array<{ filename: string; sha256: string }> = [];
  for (const staged of [...stagedNames].sort()) {
    if (staged === "SHA256SUMS.txt") continue;
    const full = join(outDir, staged);
    if (statSync(full).isFile()) {
      checksumEntries.push({ filename: staged, sha256: sha256File(full) });
    }
  }

  const sumsPath = join(outDir, "SHA256SUMS.txt");
  writeFileSync(sumsPath, formatSha256Sums(checksumEntries), "utf8");

  console.log(
    `[manifest] wrote ${manifestPath} (version=${manifest.version}, platforms=${Object.keys(manifest.platforms).length}/${EXPECTED_PLATFORM_KEYS.length})`,
  );
  console.log(
    `[manifest] wrote ${sumsPath} (${checksumEntries.length} files checksummed)`,
  );
}

main();
