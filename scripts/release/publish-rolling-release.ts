/**
 * Atomic GitHub rolling-release publisher inspired by Noodle's Publish-Post.ps1.
 *
 * Publishes rolling channel tags (`latest-dev`, `latest-nightly`, `latest-weekly`)
 * without a broken half-uploaded window:
 *   1. Stage all assets on a draft release `<tag>-next-<rand8>` beside the live post.
 *   2. Wait until the draft appears in `GET /repos/{owner}/{repo}/releases`.
 *   3. Delete the existing live release and git tag ref `<tag>`.
 *   4. Promote the draft to `<tag>` (`draft: false`, `prerelease: true`, `make_latest: "false"`).
 *   5. Watch for 30s (`2, 3, 4, 5, 7, 9s`) and re-publish if GitHub silently reverts to draft.
 *   6. Clean up any stale `<tag>-next-*` draft releases left by interrupted runs.
 */

import { randomBytes } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { APP } from "../app-meta";
import { extractShaFromVersion } from "./manifest-lib";

interface GitHubRelease {
  id: number;
  tag_name: string;
  name: string;
  draft: boolean;
  prerelease: boolean;
  upload_url: string;
  target_commitish: string;
  assets: Array<{
    id: number;
    name: string;
    browser_download_url: string;
  }>;
}

const API_BASE = "https://api.github.com";

function getToken(): string {
  const token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN;
  if (!token) {
    console.error("GITHUB_TOKEN or GH_TOKEN environment variable is required.");
    process.exit(1);
  }
  return token;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

async function ghRequest<T = unknown>(
  token: string,
  path: string,
  init: RequestInit = {},
): Promise<{ status: number; data: T | null; text: string }> {
  const url = path.startsWith("http") ? path : `${API_BASE}${path}`;
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  headers.set("Accept", "application/vnd.github+json");
  headers.set("X-GitHub-Api-Version", "2022-11-28");
  headers.set("User-Agent", `${APP.name}/${APP.version}`);

  const res = await fetch(url, { ...init, headers });
  const text = await res.text();
  let data: T | null = null;
  if (text) {
    try {
      data = JSON.parse(text) as T;
    } catch {
      data = null;
    }
  }
  return { status: res.status, data, text };
}

async function listReleases(
  token: string,
  repo: string,
): Promise<GitHubRelease[]> {
  const res = await ghRequest<GitHubRelease[]>(
    token,
    `/repos/${repo}/releases?per_page=50`,
  );
  if (res.status < 200 || res.status >= 300 || !res.data) {
    throw new Error(`Failed to list releases (${res.status}): ${res.text}`);
  }
  return res.data;
}

async function getReleaseByTag(
  token: string,
  repo: string,
  tag: string,
): Promise<GitHubRelease | null> {
  const res = await ghRequest<GitHubRelease>(
    token,
    `/repos/${repo}/releases/tags/${encodeURIComponent(tag)}`,
  );
  if (res.status === 404) return null;
  if (res.status < 200 || res.status >= 300) {
    throw new Error(
      `Failed to fetch release for ${tag} (${res.status}): ${res.text}`,
    );
  }
  return res.data;
}

async function detectPreviousSha(
  existing: GitHubRelease | null,
): Promise<string | null> {
  if (!existing) return null;
  const manifestAsset = existing.assets.find((a) => a.name === "latest.json");
  if (!manifestAsset) return null;
  try {
    const res = await fetch(manifestAsset.browser_download_url);
    if (!res.ok) return null;
    const json = (await res.json()) as { version?: string };
    return json.version ? extractShaFromVersion(json.version) : null;
  } catch {
    return null;
  }
}

async function buildCompareNotes(
  token: string,
  repo: string,
  prevSha: string | null,
  currentSha: string,
): Promise<string> {
  if (!prevSha || !currentSha || currentSha.startsWith(prevSha)) {
    return "";
  }
  const res = await ghRequest<{
    commits?: Array<{
      sha: string;
      commit: { message: string };
      author?: { login?: string } | null;
    }>;
  }>(
    token,
    `/repos/${repo}/compare/${encodeURIComponent(prevSha)}...${encodeURIComponent(currentSha)}`,
  );
  if (res.status !== 200 || !res.data?.commits?.length) {
    return "";
  }
  const lines = res.data.commits.slice(-30).map((c) => {
    const subject = c.commit.message.split(/\r?\n/)[0]?.trim() ?? "";
    const short = c.sha.slice(0, 9);
    const author = c.author?.login ? ` (@${c.author.login})` : "";
    return `- \`${short}\` ${subject}${author}`;
  });
  return `### Changes since \`${prevSha.slice(0, 9)}\`\n\n${lines.join("\n")}`;
}

async function uploadAsset(
  token: string,
  uploadUrlTemplate: string,
  filePath: string,
  filename: string,
): Promise<void> {
  const baseUrl = uploadUrlTemplate.replace(/\{.*$/, "");
  const url = `${baseUrl}?name=${encodeURIComponent(filename)}`;
  const body = readFileSync(filePath);
  const contentType = filename.endsWith(".json")
    ? "application/json"
    : filename.endsWith(".txt") || filename.endsWith(".sig")
      ? "text/plain; charset=utf-8"
      : "application/octet-stream";

  for (let attempt = 1; attempt <= 3; attempt++) {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "Content-Type": contentType,
        "User-Agent": `${APP.name}/${APP.version}`,
      },
      body,
    });
    if (res.ok) return;
    const text = await res.text();
    if (attempt < 3 && (res.status >= 500 || res.status === 429)) {
      console.warn(
        `[publish] upload retry ${attempt} for ${filename} (HTTP ${res.status})`,
      );
      await sleep(attempt * 2000);
      continue;
    }
    throw new Error(
      `Failed to upload asset ${filename} (${res.status}): ${text}`,
    );
  }
}

async function main() {
  const { values } = parseArgs({
    options: {
      repo: { type: "string", default: `${APP.repoOwner}/${APP.repoName}` },
      tag: { type: "string" },
      title: { type: "string" },
      sha: { type: "string" },
      "assets-dir": { type: "string" },
      "notes-file": { type: "string" },
      "previous-sha": { type: "string" },
      "default-branch": { type: "string", default: "main" },
    },
    strict: true,
  });

  const repo = values.repo ?? `${APP.repoOwner}/${APP.repoName}`;
  const tag = values.tag;
  const sha = values.sha ?? "";
  const assetsDir = values["assets-dir"]
    ? resolve(values["assets-dir"])
    : undefined;

  if (!tag || !assetsDir || !existsSync(assetsDir)) {
    console.error(
      "Usage: publish-rolling-release.ts --tag <tag> --assets-dir <dir> [--repo owner/repo] [--title <title>] [--sha <sha>]",
    );
    process.exit(1);
  }

  const token = getToken();
  const assetFiles = readdirSync(assetsDir)
    .filter((name) => statSync(join(assetsDir, name)).isFile())
    .sort();

  if (assetFiles.length === 0) {
    console.error(`[publish] no files in ${assetsDir}`);
    process.exit(1);
  }

  const existing = await getReleaseByTag(token, repo, tag);
  const prevSha = values["previous-sha"] || (await detectPreviousSha(existing));
  const compareSection = await buildCompareNotes(token, repo, prevSha, sha);

  let baseNotes = "";
  if (values["notes-file"] && existsSync(values["notes-file"])) {
    baseNotes = readFileSync(values["notes-file"], "utf8").trim();
  }
  const shortSha = sha ? sha.slice(0, 9) : "unknown";
  const header =
    baseNotes ||
    `Rolling \`${tag}\` build from commit \`${shortSha}\`. Built and attested automatically in CI.`;
  const body = [header, compareSection].filter(Boolean).join("\n\n");
  const title = values.title || `${APP.name} ${tag} (${shortSha})`;

  const stagingTag = `${tag}-next-${randomBytes(4).toString("hex")}`;
  const defaultBranch = values["default-branch"] ?? "main";

  console.log(
    `[publish] Phase 1: creating staging draft ${stagingTag} with ${assetFiles.length} asset(s)`,
  );

  let createRes = await ghRequest<GitHubRelease>(
    token,
    `/repos/${repo}/releases`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tag_name: stagingTag,
        target_commitish: sha || defaultBranch,
        name: title,
        body,
        draft: true,
        prerelease: true,
        make_latest: "false",
      }),
    },
  );

  // GitHub returns 403 when GITHUB_TOKEN targets a commit whose diff touches
  // .github/workflows; fall back to default branch as target_commitish.
  if (createRes.status === 403 && sha && sha !== defaultBranch) {
    console.warn(
      `[publish] 403 targeting commit ${shortSha}; retrying with ${defaultBranch}`,
    );
    createRes = await ghRequest<GitHubRelease>(
      token,
      `/repos/${repo}/releases`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tag_name: stagingTag,
          target_commitish: defaultBranch,
          name: title,
          body,
          draft: true,
          prerelease: true,
          make_latest: "false",
        }),
      },
    );
  }

  if (createRes.status < 200 || createRes.status >= 300 || !createRes.data) {
    throw new Error(
      `Failed to create staging draft (${createRes.status}): ${createRes.text}`,
    );
  }
  const draft = createRes.data;

  for (const filename of assetFiles) {
    console.log(`[publish]   uploading ${filename}`);
    await uploadAsset(
      token,
      draft.upload_url,
      join(assetsDir, filename),
      filename,
    );
  }

  console.log("[publish] Phase 2: verifying draft visibility");
  for (let i = 0; i < 6; i++) {
    const releases = await listReleases(token, repo);
    if (releases.some((r) => r.id === draft.id)) break;
    await sleep(1500);
  }

  console.log(`[publish] Phase 3: replacing live tag ${tag}`);
  if (existing) {
    const delRel = await ghRequest(
      token,
      `/repos/${repo}/releases/${existing.id}`,
      { method: "DELETE" },
    );
    if (delRel.status !== 204 && delRel.status !== 404) {
      throw new Error(
        `Failed to delete old release ${existing.id} (${delRel.status}): ${delRel.text}`,
      );
    }
  }
  const delRef = await ghRequest(
    token,
    `/repos/${repo}/git/refs/tags/${encodeURIComponent(tag)}`,
    { method: "DELETE" },
  );
  if (delRef.status !== 204 && delRef.status !== 404 && delRef.status !== 422) {
    console.warn(
      `[publish] warning deleting tag ref ${tag}: HTTP ${delRef.status}`,
    );
  }

  console.log(`[publish] Phase 4: promoting draft ${draft.id} to ${tag}`);
  const promote = async (targetCommitish: string) =>
    ghRequest<GitHubRelease>(token, `/repos/${repo}/releases/${draft.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tag_name: tag,
        target_commitish: targetCommitish,
        name: title,
        body,
        draft: false,
        prerelease: true,
        make_latest: "false",
      }),
    });

  let promoteRes = await promote(sha || defaultBranch);
  if (promoteRes.status === 403 && sha && sha !== defaultBranch) {
    console.warn(
      `[publish] 403 promoting with commit ${shortSha}; retrying with ${defaultBranch}`,
    );
    promoteRes = await promote(defaultBranch);
  }
  if (promoteRes.status < 200 || promoteRes.status >= 300) {
    throw new Error(
      `Failed to promote draft release ${draft.id} (${promoteRes.status}): ${promoteRes.text}`,
    );
  }

  // Phase 5: 30-second draft-reversion watch (GitHub occasionally reverts a
  // newly promoted rolling release back to draft seconds after promotion).
  console.log("[publish] Phase 5: watching for draft reversion (30s)");
  for (const delaySec of [2, 3, 4, 5, 7, 9]) {
    await sleep(delaySec * 1000);
    const check = await ghRequest<GitHubRelease>(
      token,
      `/repos/${repo}/releases/${draft.id}`,
    );
    if (check.status === 200 && check.data?.draft) {
      console.warn(
        `[publish] GitHub reverted release ${draft.id} to draft; re-publishing`,
      );
      await promote(defaultBranch);
    }
  }

  console.log("[publish] Phase 6: cleaning up stale staging drafts");
  const allReleases = await listReleases(token, repo);
  for (const rel of allReleases) {
    if (
      rel.id !== draft.id &&
      rel.draft &&
      rel.tag_name.startsWith(`${tag}-next-`)
    ) {
      console.log(
        `[publish]   deleting stale draft ${rel.id} (${rel.tag_name})`,
      );
      await ghRequest(token, `/repos/${repo}/releases/${rel.id}`, {
        method: "DELETE",
      });
    }
  }

  console.log(`[publish] published ${repo}@${tag} (release id=${draft.id})`);
}

main().catch((err) => {
  console.error(`[publish] error: ${err instanceof Error ? err.message : err}`);
  process.exit(1);
});
