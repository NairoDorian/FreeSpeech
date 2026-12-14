import { createEffect, createSignal, onSettled, Show } from "solid-js";
import { useTranslation } from "@/i18n/useTranslation";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  commands,
  events,
  type UpdateInfo_Serialize as UpdateInfo,
  type UpdateStatus_Serialize as UpdateStatus,
} from "@/bindings";
import { ProgressBar } from "../shared";
import { Dialog } from "../ui/Dialog";
import { Button } from "../ui/Button";
import Badge from "../ui/Badge";
import { useSettings } from "../../hooks/useSettings";
import { RELEASES_URL } from "../../lib/appIdentity";

interface UpdateCheckerProps {
  class?: string;
}

const UpdateChecker = (props: UpdateCheckerProps) => {
  const { t } = useTranslation();
  const [status, setStatus] = createSignal<UpdateStatus>({ phase: "idle" });
  const [showTransientResult, setShowTransientResult] = createSignal(false);
  const [showDetailsDialog, setShowDetailsDialog] = createSignal(false);
  const [isPortable, setIsPortable] = createSignal(false);
  const [installError, setInstallError] = createSignal<string | null>(null);

  const { settings, isLoading, updateChecksLocked } = useSettings();
  const settingsLoaded = () =>
    !isLoading() && settings() !== null && updateChecksLocked() !== null;
  const updateChecksEnabled = () =>
    (settings()?.update_checks_enabled ?? false) &&
    updateChecksLocked() === false;

  let transientTimeout: ReturnType<typeof setTimeout> | undefined;
  let startupChecked = false;
  let manualCheckPending = false;

  const scheduleTransientReset = () => {
    setShowTransientResult(true);
    if (transientTimeout) clearTimeout(transientTimeout);
    transientTimeout = setTimeout(() => {
      setShowTransientResult(false);
    }, 3500);
  };

  onSettled(() => {
    commands
      .isPortable()
      .then(setIsPortable)
      .catch(() => setIsPortable(false));

    commands
      .getUpdateStatus()
      .then(setStatus)
      .catch((error) => {
        console.error("Failed to fetch initial update status:", error);
      });

    const statusUnlisten = events.updateStatusEvent.listen((event) => {
      const next = event.payload.status;
      setStatus(next);
      if (next.phase === "up_to_date" || next.phase === "ahead") {
        if (manualCheckPending) {
          scheduleTransientReset();
          manualCheckPending = false;
        }
      } else if (next.phase === "available" || next.phase === "dev_build") {
        manualCheckPending = false;
        setInstallError(null);
      } else if (next.phase === "failed") {
        manualCheckPending = false;
      }
    });

    return () => {
      if (transientTimeout) clearTimeout(transientTimeout);
      statusUnlisten.then((fn) => fn());
    };
  });

  const runCheck = async (manual: boolean) => {
    if (!updateChecksEnabled()) return;
    const phase = status().phase;
    if (
      phase === "checking" ||
      phase === "downloading" ||
      phase === "installing"
    ) {
      return;
    }

    manualCheckPending = manual;
    setInstallError(null);
    const result = await commands.checkForUpdate(null);
    if (result.status === "error") {
      manualCheckPending = false;
      console.error("Failed to check for updates:", result.error);
    } else {
      setStatus(result.data);
      if (
        manual &&
        (result.data.phase === "up_to_date" || result.data.phase === "ahead")
      ) {
        scheduleTransientReset();
        manualCheckPending = false;
      }
    }
  };

  // Track settings readiness + update toggle; own startup check and tray
  // manual-check event listener with clean teardown.
  createEffect(
    () => [settingsLoaded(), updateChecksEnabled()] as const,
    ([loaded, enabled]) => {
      if (!loaded) return;

      if (!enabled) {
        if (transientTimeout) clearTimeout(transientTimeout);
        setShowTransientResult(false);
        return;
      }

      if (!startupChecked) {
        startupChecked = true;
        if (status().phase === "idle") {
          void runCheck(false);
        }
      }

      const trayCheckUnlisten = events.checkForUpdates.listen(() => {
        void runCheck(true);
      });

      return () => {
        trayCheckUnlisten.then((fn) => fn());
      };
    },
  );

  const activeUpdateInfo = (): UpdateInfo | null => {
    const s = status();
    if (s.phase === "available" || s.phase === "dev_build") {
      return s.info;
    }
    return null;
  };

  const handleInstallAction = async () => {
    const s = status();
    if (s.phase === "dev_build") {
      await openUrl(s.info.release_url);
      setShowDetailsDialog(false);
      return;
    }
    if (s.phase === "available" && isPortable()) {
      await openUrl(s.info.portable_installer_url);
      setShowDetailsDialog(false);
      return;
    }

    setInstallError(null);
    const result = await commands.installUpdate();
    if (result.status === "error") {
      setInstallError(result.error);
    }
  };

  const getUpdateStatusText = () => {
    if (!updateChecksEnabled()) {
      return t("footer.updateCheckingDisabled");
    }
    const s = status();
    switch (s.phase) {
      case "checking":
        return t("footer.checkingUpdates");
      case "downloading":
        return s.percentage > 0 && s.percentage < 100
          ? t("footer.downloading", {
              progress: String(s.percentage).padStart(3),
            })
          : s.percentage === 100
            ? t("footer.installing")
            : t("footer.preparing");
      case "installing":
        return t("footer.installing");
      case "available":
        return t("footer.updateAvailableShort");
      case "dev_build":
        return t("footer.devBuildLatest", { version: s.info.version });
      case "failed":
        return t("footer.updateFailed");
      case "up_to_date":
        return showTransientResult()
          ? t("footer.upToDate")
          : t("footer.checkForUpdates");
      case "ahead":
        return showTransientResult()
          ? t("footer.aheadOfChannel")
          : t("footer.checkForUpdates");
      case "idle":
        return t("footer.checkForUpdates");
    }
  };

  const getUpdateStatusTooltip = () => {
    const s = status();
    if (s.phase === "failed") return s.message;
    if (s.phase === "available") {
      return `${s.info.current_version} -> ${s.info.version}`;
    }
    return undefined;
  };

  const handleFooterClick = () => {
    if (!updateChecksEnabled()) return;
    const s = status();
    if (s.phase === "available" || s.phase === "dev_build") {
      setInstallError(null);
      setShowDetailsDialog(true);
      return;
    }
    if (
      s.phase === "checking" ||
      s.phase === "downloading" ||
      s.phase === "installing"
    ) {
      return;
    }
    void runCheck(true);
  };

  const isBusy = () => {
    const phase = status().phase;
    return (
      phase === "checking" || phase === "downloading" || phase === "installing"
    );
  };

  const isClickable = () => {
    if (!updateChecksEnabled() || isBusy()) return false;
    const phase = status().phase;
    if (
      (phase === "up_to_date" || phase === "ahead") &&
      showTransientResult()
    ) {
      return false;
    }
    return true;
  };

  const downloadPercentage = () => {
    const s = status();
    return s.phase === "downloading" ? s.percentage : 0;
  };

  const hasDirectInstaller = (info: UpdateInfo) =>
    info.portable_installer_url !== RELEASES_URL &&
    info.portable_installer_url !== info.release_url;

  return (
    <>
      <Dialog
        open={showDetailsDialog() && activeUpdateInfo() !== null}
        onOpenChange={(open) => setShowDetailsDialog(open)}
        title={
          status().phase === "dev_build"
            ? t("footer.devBuildDialogTitle")
            : isPortable()
              ? t("footer.portableUpdateTitle")
              : t("footer.updateDialogTitle")
        }
        closeLabel={t("common.close")}
        footer={
          <Show when={activeUpdateInfo()}>
            {(info) => (
              <div class="flex items-center justify-end gap-2">
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setShowDetailsDialog(false)}
                >
                  {t("common.close")}
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleInstallAction}
                  disabled={isBusy()}
                >
                  {status().phase === "dev_build"
                    ? t("settings.about.updates.openRelease")
                    : isPortable()
                      ? hasDirectInstaller(info())
                        ? t("footer.portableUpdateButton")
                        : t("footer.portableUpdateBrowseButton")
                      : t("settings.about.updates.installAndRestart")}
                </Button>
              </div>
            )}
          </Show>
        }
      >
        <Show when={activeUpdateInfo()}>
          {(info) => (
            <div class="space-y-3 text-sm">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-mono text-text">
                  {`v${info().current_version} → ${info().version}`}
                </span>
                <Badge variant="secondary">
                  {t(`settings.about.updates.channels.${info().channel}.label`)}
                </Badge>
                <Show when={info().pub_date}>
                  {(pubDate) => (
                    <span class="text-xs text-text/60">{pubDate()}</span>
                  )}
                </Show>
              </div>

              <Show when={status().phase === "dev_build"}>
                <p class="text-text/75">{t("footer.devBuildDialogMessage")}</p>
              </Show>

              <Show when={status().phase === "available" && isPortable()}>
                <p class="text-text/75">
                  {hasDirectInstaller(info())
                    ? t("footer.portableUpdateMessage")
                    : t("footer.portableUpdateBrowseMessage")}
                </p>
              </Show>

              <Show when={info().notes}>
                {(notes) => (
                  <div class="max-h-56 overflow-y-auto rounded border border-mid-gray/20 bg-mid-gray/5 p-3 whitespace-pre-wrap font-mono text-xs text-text/80">
                    {notes()}
                  </div>
                )}
              </Show>

              <Show when={installError()}>
                {(err) => (
                  <div class="rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-400">
                    {err()}
                  </div>
                )}
              </Show>
            </div>
          )}
        </Show>
      </Dialog>

      <div class={`flex items-center gap-3 ${props.class ?? ""}`}>
        {isClickable() ? (
          <button
            type="button"
            onClick={handleFooterClick}
            disabled={isBusy()}
            title={getUpdateStatusTooltip()}
            class={`transition-colors disabled:opacity-50 tabular-nums ${
              status().phase === "available"
                ? "text-accent hover:text-accent/80 font-medium"
                : status().phase === "failed"
                  ? "text-red-400 hover:text-red-300"
                  : "text-text/60 hover:text-text/80"
            }`}
          >
            {getUpdateStatusText()}
          </button>
        ) : (
          <span
            class="text-text/60 tabular-nums"
            title={getUpdateStatusTooltip()}
          >
            {getUpdateStatusText()}
          </span>
        )}
        <Show
          when={
            status().phase === "downloading" &&
            downloadPercentage() > 0 &&
            downloadPercentage() < 100
          }
        >
          <ProgressBar
            progress={[
              {
                id: "update",
                percentage: downloadPercentage(),
              },
            ]}
            size="large"
          />
        </Show>
      </div>
    </>
  );
};

export default UpdateChecker;
