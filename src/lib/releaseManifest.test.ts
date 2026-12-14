import { describe, expect, test } from "bun:test";
import { APP_NAME, APP_SLUG } from "@/lib/appIdentity";
import {
  buildUpdaterManifest,
  classifyAsset,
  EXPECTED_PLATFORM_KEYS,
  extractShaFromVersion,
  formatChannelVersion,
  formatSha256Sums,
  validateMinisignBase64,
  type SignedReleaseAsset,
} from "../../scripts/release/manifest-lib";

const FAKE_SIG = Buffer.from(
  "untrusted comment: signature from tauri secret key\nRWQfakeSignatureLine1234567890==\n",
  "utf8",
).toString("base64");

describe("release manifest helpers", () => {
  test("formatChannelVersion keeps stable strict and appends metadata for rolling channels", () => {
    expect(formatChannelVersion("0.10.0", "stable", 42, "abcdef123456")).toBe(
      "0.10.0",
    );
    expect(formatChannelVersion("v0.10.0", "dev", 42, "ABCDEF123456")).toBe(
      "0.10.0-dev.42+sha.abcdef123",
    );
    expect(formatChannelVersion("0.10.0", "nightly", 7, "123456789")).toBe(
      "0.10.0-nightly.7+sha.123456789",
    );
    expect(extractShaFromVersion("0.10.0-dev.42+sha.abcdef123")).toBe(
      "abcdef123",
    );
    expect(extractShaFromVersion("0.10.0")).toBeNull();
  });

  test("classifyAsset qualifies macOS tarballs by artifact directory to prevent arm64/x64 collision", () => {
    const arm = classifyAsset(
      `${APP_NAME}.app.tar.gz`,
      `${APP_SLUG}-aarch64-apple-darwin`,
    );
    const x64 = classifyAsset(
      `${APP_NAME}.app.tar.gz`,
      `${APP_SLUG}-x86_64-apple-darwin`,
    );
    const armSig = classifyAsset(
      `${APP_NAME}.app.tar.gz.sig`,
      `${APP_SLUG}-aarch64-apple-darwin`,
    );

    expect(arm?.stagedName).toBe(`${APP_NAME}_aarch64.app.tar.gz`);
    expect(x64?.stagedName).toBe(`${APP_NAME}_x64.app.tar.gz`);
    expect(armSig?.stagedName).toBe(`${APP_NAME}_aarch64.app.tar.gz.sig`);
    expect(armSig?.payloadStagedName).toBe(arm?.stagedName);
    expect(arm?.stagedName).not.toBe(x64?.stagedName);
  });

  test("buildUpdaterManifest emits all 18 Tauri v3 platform keys with encoded URLs", () => {
    const inputs: Array<[string, string]> = [
      [`${APP_NAME}.app.tar.gz`, `${APP_SLUG}-aarch64-apple-darwin`],
      [`${APP_NAME}.app.tar.gz`, `${APP_SLUG}-x86_64-apple-darwin`],
      [
        `${APP_NAME}_0.10.0_aarch64.AppImage`,
        `${APP_SLUG}-ubuntu-24.04-arm-aarch64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}_0.10.0_arm64.deb`,
        `${APP_SLUG}-ubuntu-24.04-arm-aarch64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}-0.10.0-1.aarch64.rpm`,
        `${APP_SLUG}-ubuntu-24.04-arm-aarch64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}_0.10.0_amd64.AppImage`,
        `${APP_SLUG}-ubuntu-24.04-x86_64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}_0.10.0_amd64.deb`,
        `${APP_SLUG}-ubuntu-22.04-x86_64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}-0.10.0-1.x86_64.rpm`,
        `${APP_SLUG}-ubuntu-24.04-x86_64-unknown-linux-gnu`,
      ],
      [
        `${APP_NAME}_0.10.0_arm64_en-US.msi`,
        `${APP_SLUG}-aarch64-pc-windows-msvc`,
      ],
      [
        `${APP_NAME}_0.10.0_arm64-setup.exe`,
        `${APP_SLUG}-aarch64-pc-windows-msvc`,
      ],
      [
        `${APP_NAME}_0.10.0_x64_en-US.msi`,
        `${APP_SLUG}-x86_64-pc-windows-msvc`,
      ],
      [
        `${APP_NAME}_0.10.0_x64-setup.exe`,
        `${APP_SLUG}-x86_64-pc-windows-msvc`,
      ],
    ];

    const signedAssets: SignedReleaseAsset[] = inputs.map(([name, dir]) => {
      const classified = classifyAsset(name, dir);
      expect(classified).not.toBeNull();
      return {
        stagedName: classified!.stagedName,
        signature: FAKE_SIG,
        classified: classified!,
      };
    });

    const manifest = buildUpdaterManifest({
      version: "0.10.0-dev.42+sha.abcdef123",
      notes: "Rolling dev build",
      pubDate: "2026-12-14T21:00:00Z",
      repo: "example/app",
      tag: "latest-dev",
      signedAssets,
    });

    expect(Object.keys(manifest.platforms)).toEqual([
      ...EXPECTED_PLATFORM_KEYS,
    ]);
    expect(manifest.platforms["windows-x86_64"].url).toContain(
      `releases/download/latest-dev/${encodeURIComponent(`${APP_NAME}_0.10.0_x64-setup.exe`)}`,
    );
    expect(manifest.platforms["darwin-aarch64"].url).toContain(
      encodeURIComponent(`${APP_NAME}_aarch64.app.tar.gz`),
    );
  });

  test("validateMinisignBase64 and formatSha256Sums behave predictably", () => {
    expect(validateMinisignBase64(FAKE_SIG)).toBe(true);
    expect(validateMinisignBase64("not-a-minisign")).toBe(false);
    expect(validateMinisignBase64("")).toBe(false);

    expect(
      formatSha256Sums([
        { filename: "b.exe", sha256: "ABCDEF" },
        { filename: "a.dmg", sha256: "123456" },
      ]),
    ).toBe("123456  a.dmg\nabcdef  b.exe\n");
  });
});
