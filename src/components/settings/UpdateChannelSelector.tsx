import { useTranslation } from "@/i18n/useTranslation";
import { Dropdown, type DropdownOption } from "../ui/Dropdown";
import { SettingContainer } from "../ui/SettingContainer";
import { useSettings } from "../../hooks/useSettings";
import type { UpdateChannel } from "@/bindings";

interface UpdateChannelSelectorProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

const CHANNEL_ORDER: readonly UpdateChannel[] = [
  "stable",
  "weekly",
  "nightly",
  "dev",
];

export const UpdateChannelSelector = (props: UpdateChannelSelectorProps) => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating, updateChecksLocked } =
    useSettings();

  const selectedChannel = (): UpdateChannel =>
    (getSetting("update_channel") as UpdateChannel | undefined) ?? "stable";

  const options = (): DropdownOption[] =>
    CHANNEL_ORDER.map((channel) => ({
      value: channel,
      label: t(`settings.about.updates.channels.${channel}.label`),
      description: t(`settings.about.updates.channels.${channel}.description`),
    }));

  return (
    <SettingContainer
      title={t("settings.about.updates.channel.title")}
      description={t("settings.about.updates.channel.description")}
      descriptionMode={props.descriptionMode}
      grouped={props.grouped}
    >
      <Dropdown
        options={options()}
        selectedValue={selectedChannel()}
        onSelect={(value) =>
          updateSetting("update_channel", value as UpdateChannel)
        }
        disabled={
          updateChecksLocked() !== false || isUpdating("update_channel")
        }
        class="min-w-[160px]"
        menuClassName="min-w-[260px] right-0 left-auto"
      />
    </SettingContainer>
  );
};
