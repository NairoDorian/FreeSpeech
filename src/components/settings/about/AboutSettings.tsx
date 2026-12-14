import { createSignal, onSettled, Show } from "solid-js";
import { useTranslation } from "@/i18n/useTranslation";
import { getVersion } from "@tauri-apps/api/app";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  Check,
  Copy,
  Download,
  ExternalLink,
  RefreshCw,
} from "@/components/icons/lucide";
import {
  commands,
  events,
  type BuildInfo,
  type UpdateStatus_Serialize as UpdateStatus,
} from "@/bindings";
import { SettingsGroup } from "../../ui/SettingsGroup";
import { SettingContainer } from "../../ui/SettingContainer";
import { Button } from "../../ui/Button";
import Badge from "../../ui/Badge";
import { AppDataDirectory } from "../AppDataDirectory";
import { AppLanguageSelector } from "../AppLanguageSelector";
import { ShowWhatsNewOnUpdate } from "../ShowWhatsNewOnUpdate";
import { ThemeSelector } from "../ThemeSelector";
import { AccentColorSelector } from "../AccentColorSelector";
import { FontSettings } from "../FontSettings";
import { LogDirectory } from "../debug";
import { UpdateChecksToggle } from "../UpdateChecksToggle";
import { UpdateChannelSelector } from "../UpdateChannelSelector";
import { useSettings } from "@/hooks/useSettings";
import { APP_NAME, REPO_URL } from "@/lib/appIdentity";

export const AboutSettings = () => {
  const { t } = useTranslation();
  const { updateChecksLocked } = useSettings();
  const [version, setVersion] = createSignal("");
  const [buildInfo, setBuildInfo] = createSignal<BuildInfo | null>(null);
  const [updateStatus, setUpdateStatus] = createSignal<UpdateStatus>({
    phase: "idle",
  });
  const [actionError, setActionError] = createSignal<string | null>(null);
  const [copiedBuildInfo, setCopiedBuildInfo] = createSignal(false);

  let copyTimeout: ReturnType<typeof setTimeout> | undefined;

  onSettled(() => {
    getVersion()
      .then(setVersion)
      .catch((error) => {
        console.error("Failed to get app version:", error);
        setVersion("");
      });

    commands
      .getBuildInfo()
      .then((info) => {
        setBuildInfo(info);
        if (info?.version) setVersion(info.version);
      })
      .catch((error) => {
        console.error("Failed to load build info:", error);
      });

    commands
      .getUpdateStatus()
      .then(setUpdateStatus)
      .catch((error) => {
        console.error("Failed to load update status:", error);
      });

    const unlistenPromise = events.updateStatusEvent.listen((event) => {
      setUpdateStatus(event.payload.status);
      if (event.payload.status.phase !== "failed") {
        setActionError(null);
      }
    });

    return () => {
      if (copyTimeout) clearTimeout(copyTimeout);
      unlistenPromise.then((fn) => fn());
    };
  });

  const formattedVersion = () => {
    const info = buildInfo();
    const ver = info?.version || version();
    if (!ver) return "";
    const parts = [`v${ver}`];
    if (info?.short_commit && info.short_commit !== "unknown") {
      parts.push(info.short_commit);
    }
    if (info?.channel) {
      parts.push(info.channel);
    }
    return parts.join(" · ");
  };

  const handleCopyBuildInfo = async () => {
    const info = buildInfo();
    const lines = [
      `${APP_NAME} v${info?.version || version() || "unknown"}`,
      info?.commit ? `commit: ${info.commit}` : null,
      info?.channel ? `channel: ${info.channel}` : null,
      info?.target ? `target: ${info.target}` : null,
      info ? `install: ${info.is_portable ? "portable" : "installed"}` : null,
      info?.native_engine_id ? `engine: ${info.native_engine_id}` : null,
    ].filter((line): line is string => line !== null);

    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      setCopiedBuildInfo(true);
      if (copyTimeout) clearTimeout(copyTimeout);
      copyTimeout = setTimeout(() => setCopiedBuildInfo(false), 2000);
    } catch (error) {
      console.error("Failed to copy build info:", error);
    }
  };

  const handleCheckForUpdate = async () => {
    setActionError(null);
    const result = await commands.checkForUpdate(null);
    if (result.status === "error") {
      setActionError(result.error);
    } else {
      setUpdateStatus(result.data);
    }
  };

  const handleInstallUpdate = async () => {
    setActionError(null);
    const status = updateStatus();
    if (status.phase === "available" && buildInfo()?.is_portable) {
      await openUrl(status.info.portable_installer_url);
      return;
    }
    if (status.phase === "dev_build") {
      await openUrl(status.info.release_url);
      return;
    }
    const result = await commands.installUpdate();
    if (result.status === "error") {
      setActionError(result.error);
    }
  };

  const statusSummary = () => {
    const status = updateStatus();
    switch (status.phase) {
      case "idle":
        return t("settings.about.updates.status.idle");
      case "checking":
        return t("settings.about.updates.status.checking", {
          channel: t(`settings.about.updates.channels.${status.channel}.label`),
        });
      case "up_to_date":
        return t("settings.about.updates.status.upToDate", {
          version: status.current_version,
        });
      case "ahead":
        return t("settings.about.updates.status.ahead", {
          current: status.current_version,
          remote: status.remote_version,
        });
      case "available":
        return t("settings.about.updates.status.available", {
          version: status.info.version,
        });
      case "dev_build":
        return t("settings.about.updates.status.devBuild", {
          version: status.info.version,
        });
      case "downloading":
        return t("footer.downloading", {
          progress: String(status.percentage),
        });
      case "installing":
        return t("footer.installing");
      case "failed":
        return t("settings.about.updates.status.failed");
    }
  };

  const isBusy = () => {
    const phase = updateStatus().phase;
    return (
      phase === "checking" || phase === "downloading" || phase === "installing"
    );
  };

  const statusErrorMessage = () => {
    if (actionError()) return actionError();
    const status = updateStatus();
    return status.phase === "failed" ? status.message : null;
  };

  return (
    <div class="max-w-3xl w-full mx-auto space-y-6">
      <SettingsGroup title={t("settings.about.title")}>
        <AppLanguageSelector descriptionMode="tooltip" grouped={true} />
        <ThemeSelector descriptionMode="tooltip" grouped={true} />
        <AccentColorSelector descriptionMode="tooltip" grouped={true} />
        <SettingContainer
          title={t("settings.about.version.title")}
          description={t("settings.about.version.description")}
          grouped={true}
        >
          <div class="flex items-center gap-2">
            <span
              class="text-sm font-mono text-text/90"
              data-testid="about-build-version"
            >
              {formattedVersion()}
            </span>
            <Show when={buildInfo()?.is_portable}>
              <Badge variant="secondary">
                {t("settings.about.version.portableBadge")}
              </Badge>
            </Show>
            <Button
              variant="secondary"
              size="sm"
              onClick={handleCopyBuildInfo}
              title={t("settings.about.version.copyTooltip")}
            >
              <span class="inline-flex items-center gap-1.5">
                <Show
                  when={copiedBuildInfo()}
                  fallback={<Copy class="w-3.5 h-3.5" />}
                >
                  <Check class="w-3.5 h-3.5 text-green-500" />
                </Show>
                {copiedBuildInfo()
                  ? t("settings.about.version.copied")
                  : t("common.copy")}
              </span>
            </Button>
          </div>
        </SettingContainer>

        <SettingContainer
          title={t("settings.about.sourceCode.title")}
          description={t("settings.about.sourceCode.description")}
          grouped={true}
        >
          <Button
            variant="secondary"
            size="md"
            onClick={() => openUrl(REPO_URL)}
          >
            {t("settings.about.sourceCode.button")}
          </Button>
        </SettingContainer>

        <AppDataDirectory descriptionMode="tooltip" grouped={true} />
        <LogDirectory grouped={true} />
      </SettingsGroup>

      <SettingsGroup title={t("settings.about.updates.title")}>
        <UpdateChecksToggle descriptionMode="tooltip" grouped={true} />
        <UpdateChannelSelector descriptionMode="tooltip" grouped={true} />
        <ShowWhatsNewOnUpdate descriptionMode="tooltip" grouped={true} />
        <SettingContainer
          title={t("settings.about.updates.statusTitle")}
          description={statusSummary()}
          descriptionMode="inline"
          grouped={true}
        >
          <div class="flex items-center gap-2">
            <Show
              when={updateStatus().phase === "available"}
              fallback={
                <Show
                  when={updateStatus().phase === "dev_build"}
                  fallback={
                    <Button
                      variant="secondary"
                      size="md"
                      onClick={handleCheckForUpdate}
                      disabled={isBusy() || updateChecksLocked() !== false}
                    >
                      <span class="inline-flex items-center gap-1.5">
                        <RefreshCw
                          class={`w-3.5 h-3.5 ${updateStatus().phase === "checking" ? "animate-spin" : ""}`}
                        />
                        {updateStatus().phase === "failed"
                          ? t("settings.about.updates.retry")
                          : t("settings.about.updates.checkNow")}
                      </span>
                    </Button>
                  }
                >
                  <Button
                    variant="secondary"
                    size="md"
                    onClick={handleInstallUpdate}
                  >
                    <span class="inline-flex items-center gap-1.5">
                      <ExternalLink class="w-3.5 h-3.5" />
                      {t("settings.about.updates.openRelease")}
                    </span>
                  </Button>
                </Show>
              }
            >
              <Button
                variant="primary"
                size="md"
                onClick={handleInstallUpdate}
                disabled={isBusy()}
              >
                <span class="inline-flex items-center gap-1.5">
                  <Download class="w-3.5 h-3.5" />
                  {buildInfo()?.is_portable
                    ? t("footer.portableUpdateButton")
                    : t("settings.about.updates.installAndRestart")}
                </span>
              </Button>
            </Show>
          </div>
        </SettingContainer>
        <Show when={statusErrorMessage()}>
          {(err) => (
            <div class="px-4 py-2 text-xs text-red-400 break-words">
              {err()}
            </div>
          )}
        </Show>
      </SettingsGroup>

      <FontSettings />

      <SettingsGroup title={t("settings.about.acknowledgments.title")}>
        <SettingContainer
          title={t("settings.about.acknowledgments.handy.title")}
          description={t("settings.about.acknowledgments.handy.description")}
          grouped={true}
          layout="stacked"
        >
          <div class="text-sm text-mid-gray">
            {t("settings.about.acknowledgments.handy.details")}
          </div>
        </SettingContainer>
        <SettingContainer
          title={t("settings.about.acknowledgments.ggml.title")}
          description={t("settings.about.acknowledgments.ggml.description")}
          grouped={true}
          layout="stacked"
        >
          <div class="text-sm text-mid-gray">
            {t("settings.about.acknowledgments.ggml.details")}
          </div>
        </SettingContainer>
        <SettingContainer
          title={t("settings.about.acknowledgments.rnnoise.title")}
          description={t("settings.about.acknowledgments.rnnoise.description")}
          grouped={true}
          layout="stacked"
        >
          <div class="text-sm text-mid-gray">
            {t("settings.about.acknowledgments.rnnoise.details")}
          </div>
        </SettingContainer>
      </SettingsGroup>
    </div>
  );
};
