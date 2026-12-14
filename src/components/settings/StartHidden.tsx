import { createEffect, createSignal } from "solid-js";
import { useTranslation } from "@/i18n/useTranslation";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";
import { useOsType } from "../../hooks/useOsType";
import { commands } from "@/bindings";

interface StartHiddenProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const StartHidden = (props: StartHiddenProps) => {
  const { t } = useTranslation();
  const osType = useOsType();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const [noTrayFlag, setNoTrayFlag] = createSignal(false);

  createEffect(
    () => undefined,
    () => {
      let cancelled = false;
      void commands
        .isNoTrayFlagSet()
        .then((v) => {
          if (!cancelled) setNoTrayFlag(v);
        })
        .catch(() => {});
      return () => {
        cancelled = true;
      };
    },
  );

  // Windows/Linux without a tray: closing quits, so there's nothing to start
  // hidden into. Shown off; the saved value is kept for when the tray returns.
  const unavailable = () => {
    const trayEnabled = (getSetting("show_tray_icon") ?? true) && !noTrayFlag();
    return osType !== "macos" && !trayEnabled;
  };

  return (
    <ToggleSwitch
      checked={!unavailable() && (getSetting("start_hidden") ?? false)}
      onChange={(enabled) => updateSetting("start_hidden", enabled)}
      disabled={unavailable()}
      isUpdating={isUpdating("start_hidden")}
      label={t("settings.advanced.startHidden.label")}
      description={
        unavailable()
          ? t("settings.advanced.startHidden.needsTray")
          : t("settings.advanced.startHidden.description")
      }
      descriptionMode={props.descriptionMode}
      grouped={props.grouped}
      tooltipPosition="bottom"
    />
  );
};
