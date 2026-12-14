/**
 * Pure release-manifest, asset-classification, and checksum helpers shared by
 * CI release workflows and unit tests.
 *
 * Asset classification is deliberately product-name agnostic so renaming the
 * application in `scripts/app-meta.ts` never breaks release publishing.
 */

export type ReleaseChannel = "stable" | "dev" | "nightly" | "weekly";
export type TargetArch = "aarch64" | "x86_64";

export interface ClassifiedAsset {
  /** Original filename on disk. */
  originalName: string;
  /** Collision-free filename used in the published GitHub Release. */
  stagedName: string;
  /** True when this file is a `.sig` minisign sidecar. */
  isSignature: boolean;
  /** Associated payload stagedName (equals `stagedName` for payloads, or without `.sig` for signatures). */
  payloadStagedName: string;
  /** True when this payload belongs in `latest.json` (when paired with `.sig`). */
  isUpdaterPayload: boolean;
  /** Target platform keys in Tauri v3 `latest.json` (e.g. `windows-x86_64-nsis`). */
  platformKeys: string[];
  /** Primary default key (`darwin-*`, `linux-*`, `windows-*`) with priority (higher wins). */
  defaultPlatformKey?: { key: string; priority: number };
}

export interface SignedReleaseAsset {
  stagedName: string;
  signature: string;
  classified: ClassifiedAsset;
}

export interface UpdaterManifestPlatform {
  signature: string;
  url: string;
}

export interface UpdaterManifest {
  version: string;
  notes: string;
  pub_date: string;
  platforms: Record<string, UpdaterManifestPlatform>;
}

/** Exact 18 platform keys Tauri v3 updater manifests expose across all targets. */
export const EXPECTED_PLATFORM_KEYS = [
  "darwin-aarch64",
  "darwin-aarch64-app",
  "darwin-x86_64",
  "darwin-x86_64-app",
  "linux-aarch64",
  "linux-aarch64-appimage",
  "linux-aarch64-deb",
  "linux-aarch64-rpm",
  "linux-x86_64",
  "linux-x86_64-appimage",
  "linux-x86_64-deb",
  "linux-x86_64-rpm",
  "windows-aarch64",
  "windows-aarch64-msi",
  "windows-aarch64-nsis",
  "windows-x86_64",
  "windows-x86_64-msi",
  "windows-x86_64-nsis",
] as const;

/**
 * Format the SemVer string written into `latest.json`.
 *
 * Stable builds keep the strict numeric `X.Y.Z` version from `app-meta.ts`.
 * Rolling channels attach prerelease + commit build metadata so the Rust
 * updater can compare commits cleanly while OS installers stay strictly numeric.
 */
export function formatChannelVersion(
  baseVersion: string,
  channel: ReleaseChannel,
  commitCount: number,
  shortSha: string,
): string {
  const cleanBase = baseVersion.trim().replace(/^v/i, "");
  if (channel === "stable") {
    return cleanBase;
  }
  const cleanSha = shortSha.trim().toLowerCase().slice(0, 9);
  const safeCount = Math.max(0, Math.floor(commitCount));
  return `${cleanBase}-${channel}.${safeCount}+sha.${cleanSha}`;
}

/**
 * Extract a commit SHA from a `latest.json` version string
 * (e.g. `0.10.0-dev.42+sha.abcdef123` -> `abcdef123`).
 */
export function extractShaFromVersion(version: string): string | null {
  const plusIdx = version.indexOf("+");
  if (plusIdx === -1) return null;
  const build = version.slice(plusIdx + 1);
  for (const part of build.split(".")) {
    const candidate = part.startsWith("sha-") ? part.slice(4) : part;
    if (/^[0-9a-f]{7,40}$/i.test(candidate)) {
      return candidate.toLowerCase();
    }
  }
  return null;
}

/**
 * Infer target architecture from a filename and/or its enclosing CI artifact
 * directory name (e.g. `freespeech-aarch64-apple-darwin`).
 */
export function inferArch(
  filename: string,
  parentDirHint = "",
): TargetArch | null {
  const check = (text: string): TargetArch | null => {
    const lower = text.toLowerCase();
    if (/(?:^|[-_./])(aarch64|arm64)(?:$|[-_./])/.test(lower)) {
      return "aarch64";
    }
    if (/(?:^|[-_./])(x86_64|x64|amd64)(?:$|[-_./])/.test(lower)) {
      return "x86_64";
    }
    return null;
  };
  return check(filename) ?? check(parentDirHint);
}

function hasExplicitArchToken(filename: string): boolean {
  return /(?:^|[-_.])(aarch64|arm64|x86_64|x64|amd64)(?:$|[-_.])/i.test(
    filename,
  );
}

function qualifyMacFilename(
  payloadName: string,
  arch: TargetArch,
  suffix: ".app.tar.gz" | ".dmg",
): string {
  if (hasExplicitArchToken(payloadName)) {
    return payloadName;
  }
  const stem = payloadName.slice(0, -suffix.length);
  const archTag = arch === "aarch64" ? "aarch64" : "x64";
  return `${stem}_${archTag}${suffix}`;
}

/**
 * Classify a release bundle or `.sig` sidecar from either a flat release
 * directory or a GitHub Actions `download-artifact` subdirectory tree.
 *
 * Returns `null` for unrecognized or non-release files.
 */
export function classifyAsset(
  filename: string,
  parentDirHint = "",
): ClassifiedAsset | null {
  const isSignature = filename.endsWith(".sig");
  const payloadName = isSignature ? filename.slice(0, -4) : filename;
  const lower = payloadName.toLowerCase();

  // macOS updater tarball (.app.tar.gz)
  if (lower.endsWith(".app.tar.gz")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    const payloadStagedName = qualifyMacFilename(
      payloadName,
      arch,
      ".app.tar.gz",
    );
    return {
      originalName: filename,
      stagedName: isSignature ? `${payloadStagedName}.sig` : payloadStagedName,
      isSignature,
      payloadStagedName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`darwin-${arch}-app`],
      defaultPlatformKey: { key: `darwin-${arch}`, priority: 10 },
    };
  }

  // macOS DMG installer (not an updater archive, still published to releases)
  if (lower.endsWith(".dmg")) {
    const arch = inferArch(payloadName, parentDirHint);
    const payloadStagedName = arch
      ? qualifyMacFilename(payloadName, arch, ".dmg")
      : payloadName;
    return {
      originalName: filename,
      stagedName: isSignature ? `${payloadStagedName}.sig` : payloadStagedName,
      isSignature,
      payloadStagedName,
      isUpdaterPayload: false,
      platformKeys: [],
    };
  }

  // Linux AppImage
  if (lower.endsWith(".appimage")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    return {
      originalName: filename,
      stagedName: filename,
      isSignature,
      payloadStagedName: payloadName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`linux-${arch}-appimage`],
      defaultPlatformKey: { key: `linux-${arch}`, priority: 10 },
    };
  }

  // Linux DEB
  if (lower.endsWith(".deb")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    return {
      originalName: filename,
      stagedName: filename,
      isSignature,
      payloadStagedName: payloadName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`linux-${arch}-deb`],
    };
  }

  // Linux RPM
  if (lower.endsWith(".rpm")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    return {
      originalName: filename,
      stagedName: filename,
      isSignature,
      payloadStagedName: payloadName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`linux-${arch}-rpm`],
    };
  }

  // Windows NSIS (.exe)
  if (lower.endsWith(".exe")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    return {
      originalName: filename,
      stagedName: filename,
      isSignature,
      payloadStagedName: payloadName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`windows-${arch}-nsis`],
      defaultPlatformKey: { key: `windows-${arch}`, priority: 20 },
    };
  }

  // Windows MSI (.msi)
  if (lower.endsWith(".msi")) {
    const arch = inferArch(payloadName, parentDirHint);
    if (!arch) return null;
    return {
      originalName: filename,
      stagedName: filename,
      isSignature,
      payloadStagedName: payloadName,
      isUpdaterPayload: !isSignature,
      platformKeys: [`windows-${arch}-msi`],
      defaultPlatformKey: { key: `windows-${arch}`, priority: 10 },
    };
  }

  return null;
}

/**
 * Verify that a Tauri updater signature string is valid base64 wrapping a
 * minisign signature (`untrusted comment: ...`).
 */
export function validateMinisignBase64(signature: string): boolean {
  const trimmed = signature.trim();
  if (!trimmed) return false;
  try {
    const decoded = Buffer.from(trimmed, "base64").toString("utf8");
    return decoded.startsWith("untrusted comment:") && decoded.includes("\n");
  } catch {
    return false;
  }
}

/**
 * Construct a Tauri v3 `latest.json` updater manifest from signed release
 * assets, sorting platform keys deterministically.
 */
export function buildUpdaterManifest(params: {
  version: string;
  notes: string;
  pubDate: string;
  repo: string;
  tag: string;
  signedAssets: SignedReleaseAsset[];
}): UpdaterManifest {
  const { version, notes, pubDate, repo, tag, signedAssets } = params;
  const cleanRepo = repo.replace(/^\/+|\/+$/g, "");
  const encodedTag = encodeURIComponent(tag);

  const rawPlatforms = new Map<string, UpdaterManifestPlatform>();
  const defaultPriorities = new Map<string, number>();

  for (const item of signedAssets) {
    const sig = item.signature.trim();
    if (!sig) continue;
    const url = `https://github.com/${cleanRepo}/releases/download/${encodedTag}/${encodeURIComponent(item.stagedName)}`;
    const entry: UpdaterManifestPlatform = { signature: sig, url };

    for (const key of item.classified.platformKeys) {
      rawPlatforms.set(key, entry);
    }
    if (item.classified.defaultPlatformKey) {
      const { key, priority } = item.classified.defaultPlatformKey;
      const existingPriority = defaultPriorities.get(key) ?? -1;
      if (priority >= existingPriority) {
        defaultPriorities.set(key, priority);
        rawPlatforms.set(key, entry);
      }
    }
  }

  const platforms: Record<string, UpdaterManifestPlatform> = {};
  for (const key of [...rawPlatforms.keys()].sort()) {
    platforms[key] = rawPlatforms.get(key)!;
  }

  return {
    version,
    notes,
    pub_date: pubDate,
    platforms,
  };
}

/**
 * Format deterministic `SHA256SUMS.txt` content (`<hex>  <filename>\n`).
 */
export function formatSha256Sums(
  entries: readonly { filename: string; sha256: string }[],
): string {
  return [...entries]
    .sort((a, b) => a.filename.localeCompare(b.filename))
    .map((e) => `${e.sha256.toLowerCase()}  ${e.filename}`)
    .join("\n")
    .concat(entries.length > 0 ? "\n" : "");
}
