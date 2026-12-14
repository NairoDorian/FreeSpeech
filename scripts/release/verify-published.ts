/**
 * Post-publish release smoke verification inspired by Noodle's Test-Published.ps1.
 *
 * Verifies:
 *   1. The release tag exists and exposes `latest.json` (with transient 404 retry).
 *   2. `latest.json` has valid schema (`version`, `pub_date`, non-empty `platforms`).
 *   3. Every platform entry carries a valid base64 minisign signature and a live
 *      HTTP 200 download URL.
 *   4. `SHA256SUMS.txt` is attached and syntactically valid.
 *   5. Optional `--expected-sha` matches `latest.json`'s build metadata.
 *   6. Optional `--verify-attestations` runs `gh attestation verify` against a
 *      published artifact.
 */

import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { APP } from "../app-meta";
import {
  extractShaFromVersion,
  validateMinisignBase64,
  type UpdaterManifest,
} from "./manifest-lib";

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

async function fetchWithRetry(
  url: string,
  init: RequestInit = {},
  backoffsMs = [2000, 4000, 6000],
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("User-Agent", `${APP.name}/${APP.version}`);
  const token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN;
  if (token && url.startsWith("https://api.github.com/")) {
    headers.set("Authorization", `Bearer ${token}`);
    headers.set("Accept", "application/vnd.github+json");
  }

  let lastStatus = 0;
  for (let i = 0; i <= backoffsMs.length; i++) {
    const res = await fetch(url, { ...init, headers, redirect: "follow" });
    if (res.ok) return res;
    lastStatus = res.status;
    const retryable =
      res.status === 404 ||
      res.status === 429 ||
      (res.status >= 500 && res.status < 600);
    if (retryable && i < backoffsMs.length) {
      console.warn(
        `[verify] transient HTTP ${res.status} on ${url}; retrying in ${backoffsMs[i]}ms`,
      );
      await sleep(backoffsMs[i]);
      continue;
    }
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  throw new Error(`HTTP ${lastStatus} fetching ${url}`);
}

async function main() {
  const { values } = parseArgs({
    options: {
      repo: { type: "string", default: `${APP.repoOwner}/${APP.repoName}` },
      tag: { type: "string" },
      "expected-sha": { type: "string" },
      "verify-attestations": { type: "boolean", default: false },
    },
    strict: true,
  });

  const repo = values.repo ?? `${APP.repoOwner}/${APP.repoName}`;
  const tag = values.tag;
  if (!tag) {
    console.error(
      "Usage: verify-published.ts --tag <tag> [--repo owner/repo] [--expected-sha <sha>] [--verify-attestations]",
    );
    process.exit(1);
  }

  console.log(`[verify] checking published release ${repo}@${tag}`);

  const releaseRes = await fetchWithRetry(
    `https://api.github.com/repos/${repo}/releases/tags/${encodeURIComponent(tag)}`,
  );
  const release = (await releaseRes.json()) as {
    draft: boolean;
    tag_name: string;
    assets: Array<{ name: string; browser_download_url: string; size: number }>;
  };

  if (release.draft) {
    throw new Error(`Release ${tag} is still marked as draft.`);
  }

  const manifestUrl = `https://github.com/${repo}/releases/download/${encodeURIComponent(tag)}/latest.json`;
  const manifestRes = await fetchWithRetry(manifestUrl);
  const manifest = (await manifestRes.json()) as UpdaterManifest;

  if (!manifest.version || !manifest.pub_date || !manifest.platforms) {
    throw new Error(
      `latest.json at ${manifestUrl} is missing required fields (version/pub_date/platforms).`,
    );
  }

  if (values["expected-sha"]) {
    const want = values["expected-sha"].toLowerCase().slice(0, 9);
    const got = extractShaFromVersion(manifest.version);
    if (!got || (!got.startsWith(want) && !want.startsWith(got))) {
      throw new Error(
        `Expected commit ${want} in latest.json version "${manifest.version}", got "${got ?? "none"}".`,
      );
    }
    console.log(`[verify] commit match ok (${manifest.version})`);
  }

  const platformEntries = Object.entries(manifest.platforms);
  if (platformEntries.length === 0) {
    throw new Error("latest.json contains zero platform entries.");
  }

  const checkedUrls = new Set<string>();
  for (const [platformKey, entry] of platformEntries) {
    if (!validateMinisignBase64(entry.signature)) {
      throw new Error(
        `Invalid minisign signature for platform "${platformKey}" in latest.json.`,
      );
    }
    if (!checkedUrls.has(entry.url)) {
      await fetchWithRetry(entry.url, { method: "HEAD" });
      checkedUrls.add(entry.url);
    }
  }
  console.log(
    `[verify] latest.json ok: ${platformEntries.length} platform keys, ${checkedUrls.size} unique signed URL(s) returned HTTP 200`,
  );

  const sumsAsset = release.assets.find((a) => a.name === "SHA256SUMS.txt");
  if (!sumsAsset) {
    throw new Error(`Release ${tag} is missing SHA256SUMS.txt.`);
  }
  const sumsText = await (
    await fetchWithRetry(sumsAsset.browser_download_url)
  ).text();
  const sumLines = sumsText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (sumLines.length === 0) {
    throw new Error("SHA256SUMS.txt is empty.");
  }
  for (const line of sumLines) {
    if (!/^[0-9a-f]{64}\s+.+$/.test(line)) {
      throw new Error(`Malformed SHA256SUMS.txt line: ${line}`);
    }
  }
  console.log(`[verify] SHA256SUMS.txt ok (${sumLines.length} entries)`);

  if (values["verify-attestations"]) {
    const sampleAsset =
      release.assets.find((a) => a.name === "latest.json") ?? release.assets[0];
    if (!sampleAsset) {
      throw new Error("No asset available to verify build provenance.");
    }
    const dir = mkdtempSync(join(tmpdir(), "fs-attest-"));
    try {
      const targetFile = join(dir, sampleAsset.name);
      const data = Buffer.from(
        await (
          await fetchWithRetry(sampleAsset.browser_download_url)
        ).arrayBuffer(),
      );
      writeFileSync(targetFile, data);
      execFileSync(
        "gh",
        ["attestation", "verify", targetFile, "--repo", repo],
        { stdio: "inherit" },
      );
      console.log(
        `[verify] build provenance attestation verified for ${sampleAsset.name}`,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }

  console.log(`[verify] all checks passed for ${repo}@${tag}`);
}

main().catch((err) => {
  console.error(`[verify] failed: ${err instanceof Error ? err.message : err}`);
  process.exit(1);
});
