//! Workspace 8, System: updates, diagnostics, the local door's grants, startup and help.

use fs_core::{identity, redact_secrets};
use gpui_kit::component::IconName;
use gpui_kit::component::notification::Notification;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    ClipboardItem, Context, Div, ParentElement as _, StatefulInteractiveElement as _, Styled as _,
    Window, div,
};

use super::UltimateShellView;
use super::parts;
use super::state::{
    McpVerb, ReleaseChannel, SettingChange, ShellCommand, ShellSnapshot, UpdateState,
};
use super::status_bar::accelerator_label;

const SHORTCUTS: [(&str, &str); 4] = [
    ("Ctrl+1 … Ctrl+8", "Open a workspace"),
    ("Ctrl+K", "Command palette"),
    ("F12", "Log console"),
    ("Esc", "Cancel recording or close overlay"),
];

const CHANNEL_SELECTORS: [&str; 4] = [
    "channel-stable",
    "channel-weekly",
    "channel-nightly",
    "channel-dev",
];

pub(super) fn upstream_name() -> &'static str {
    identity::LEGACY_PORTABLE_MARKERS
        .last()
        .and_then(|marker| marker.split(' ').next())
        .unwrap_or("upstream")
}

pub(super) fn upstream_watch_url() -> String {
    format!("{}/issues?q=label%3Aupstream-watch", identity::REPO_URL)
}

/// Redacted diagnostics text placed on the clipboard. Never contains secrets or API keys.
pub(super) fn diagnostics_report(snapshot: &ShellSnapshot) -> String {
    let build = &snapshot.diagnostics;
    let settings = &snapshot.settings;
    let grants: Vec<&str> = McpVerb::ALL
        .into_iter()
        .filter(|verb| verb.is_granted(settings))
        .map(McpVerb::label)
        .collect();
    let mut lines = vec![
        format!("{} {} ({})", identity::NAME, build.version, build.commit),
        format!("Built {} for {}", build.build_date, build.target),
        format!(
            "CPU {} ({}P + {}E), {}",
            build.cpu_name, build.performance_cores, build.efficiency_cores, build.qos
        ),
        format!(
            "Backend {}, model {}",
            accelerator_label(snapshot.backend),
            snapshot.active_model_name()
        ),
        format!(
            "Portable {}, autostart registered {}",
            build.is_portable, build.is_autostart_registered
        ),
        format!("Update channel {}", snapshot.update.channel.label()),
        format!(
            "MCP enabled {}, grants [{}]",
            settings.app.mcp_enabled,
            grants.join(", ")
        ),
    ];
    if let (Some(used), Some(total)) = (snapshot.vram_used_mb, snapshot.vram_total_mb) {
        lines.push(format!("VRAM {used}/{total} MB"));
    }
    for notice in &snapshot.notices {
        lines.push(format!(
            "Notice {}: {}",
            notice.code.as_str(),
            notice.message
        ));
    }
    for failure in &snapshot.failures {
        lines.push(format!("Fallback {}: {}", failure.rung, failure.reason));
    }
    redact_secrets(&lines.join("\n")).into_owned()
}

fn update_text(state: &UpdateState) -> String {
    match state {
        UpdateState::Unknown => "Not checked yet".to_owned(),
        UpdateState::Checking => "Checking for updates…".to_owned(),
        UpdateState::UpToDate => "Up to date".to_owned(),
        UpdateState::Available { version } => format!("{version} is available"),
        UpdateState::Downloading { fraction } => {
            format!("Downloading {:.0}%", fraction * 100.0)
        }
        UpdateState::ReadyToInstall { version } => format!("{version} is ready to install"),
        UpdateState::Failed { reason } => format!("Update failed: {reason}"),
    }
}

impl UltimateShellView {
    pub(super) fn copy_diagnostics(&mut self, cx: &mut Context<Self>) {
        let report = diagnostics_report(&self.snapshot);
        cx.write_to_clipboard(ClipboardItem::new_string(report));
        self.emit(ShellCommand::CopyDiagnostics);
    }

    pub(super) fn copy_diagnostics_with_toast(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.copy_diagnostics(cx);
        self.push_toast(
            Notification::success("Diagnostics copied (secrets redacted)"),
            window,
            cx,
        );
    }

    pub(super) fn render_system(&self, cx: &Context<Self>) -> Div {
        parts::column()
            .child(self.updater_card(cx))
            .child(self.diagnostics_card(cx))
            .child(self.grants_card(cx))
            .child(self.startup_card(cx))
            .child(self.help_card(cx))
    }

    fn updater_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let update = &self.snapshot.update;
        let build = &self.snapshot.diagnostics;
        let checks = self.snapshot.settings.app.update_checks;
        let channels =
            ReleaseChannel::ALL
                .into_iter()
                .zip(CHANNEL_SELECTORS)
                .map(|(channel, selector)| {
                    parts::chip(
                        selector,
                        channel.label(),
                        channel == update.channel,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.snapshot.update.channel = channel;
                        if let Some(setting) = channel.setting() {
                            this.commit(SettingChange::UpdateChannel(setting), cx);
                        }
                        this.emit(ShellCommand::SetReleaseChannel(channel));
                        cx.notify();
                    }))
                });
        let can_install = matches!(
            update.state,
            UpdateState::Available { .. } | UpdateState::ReadyToInstall { .. }
        );
        let status_tone = match &update.state {
            UpdateState::UpToDate => tokens.ok,
            UpdateState::Available { .. } | UpdateState::ReadyToInstall { .. } => tokens.accent,
            UpdateState::Checking | UpdateState::Downloading { .. } => tokens.warning,
            UpdateState::Failed { .. } => tokens.danger,
            UpdateState::Unknown => tokens.dim,
        };
        parts::card_header(
            "card-updater",
            "Updates",
            "Select Stable, Weekly, Nightly or Dev release channel.",
            Some(div().child(parts::status_badge(
                update_text(&update.state),
                status_tone,
                &tokens,
            ))),
            &tokens,
        )
        .child(parts::field("Channel", &tokens).children(channels))
        .child(parts::mono_text(
            format!("Version {} · commit {}", build.version, build.commit),
            &self.faces.mono,
            parts::type_px::LABEL,
            tokens.dim,
        ))
        .child(
            parts::row()
                .child(
                    parts::button_with(
                        "update-check",
                        "Check now",
                        Some(IconName::RefreshCw),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::CheckForUpdates);
                    })),
                )
                .when(can_install, |row| {
                    row.child(
                        parts::button_with(
                            "update-install",
                            "Install",
                            Some(IconName::ArrowDown),
                            parts::ButtonVariant::Primary,
                            tokens.ok,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.emit(ShellCommand::InstallUpdate);
                        })),
                    )
                })
                .child(
                    parts::toggle("update-auto", "Check automatically", checks, &tokens).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.commit(SettingChange::UpdateChecks(!checks), cx);
                        }),
                    ),
                ),
        )
    }

    fn diagnostics_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let build = &self.snapshot.diagnostics;
        parts::card_header(
            "card-diagnostics",
            "Diagnostics and hardware",
            "Copy a clean, secret-redacted report for troubleshooting.",
            Some(
                div().child(
                    parts::button_with(
                        "system-copy-diagnostics",
                        "Copy diagnostics",
                        Some(IconName::Copy),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.copy_diagnostics_with_toast(window, cx);
                    })),
                ),
            ),
            &tokens,
        )
        .child(parts::mono_text(
            format!(
                "{} · {} · {}",
                build.version, build.target, build.build_date
            ),
            &self.faces.mono,
            parts::type_px::BODY,
            tokens.text,
        ))
        .child(parts::mono_text(
            format!(
                "{} · {}P + {}E cores",
                build.cpu_name, build.performance_cores, build.efficiency_cores
            ),
            &self.faces.mono,
            parts::type_px::LABEL,
            tokens.text,
        ))
        .child(parts::note(build.qos.clone(), &tokens))
        .child(parts::mono_text(
            build.data_dir.clone(),
            &self.faces.mono,
            parts::type_px::LABEL,
            tokens.dim,
        ))
    }

    fn grants_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let settings = &self.snapshot.settings;
        let enabled = settings.app.mcp_enabled;
        let door = &self.snapshot.door;
        let grants = McpVerb::ALL.into_iter().map(|verb| {
            let granted = verb.is_granted(settings);
            parts::row()
                .child(div().w(parts::sz(188.0)).flex_none().child(
                    parts::toggle(verb.selector(), verb.label(), granted, &tokens).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.commit(SettingChange::McpGrant(verb, !granted), cx);
                        }),
                    ),
                ))
                .child(parts::note(verb.consent_text(), &tokens))
        });
        parts::card_header(
            "card-grants",
            "Local automation grants",
            "Per-capability permissions for the local door and MCP server. Every grant defaults to off.",
            Some(
                div().child(parts::status_badge(
                    format!("{} clients", door.clients),
                    if door.is_mcp_running {
                        tokens.ok
                    } else {
                        tokens.dim
                    },
                    &tokens,
                )),
            ),
            &tokens,
        )
        .child(
            parts::toggle("mcp-enabled", "Enable local MCP server", enabled, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::McpEnabled(!enabled), cx);
                }),
            ),
        )
        .child(parts::note(
            format!(
                "Door {} · MCP {}",
                if door.is_door_running {
                    "running"
                } else {
                    "stopped"
                },
                if door.is_mcp_running {
                    "running"
                } else {
                    "stopped"
                },
            ),
            &tokens,
        ))
        .children(grants)
    }

    fn startup_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let build = &self.snapshot.diagnostics;
        let autostart = self.snapshot.settings.app.start_at_login;
        let hidden = self.snapshot.settings.app.start_hidden;
        parts::card_header(
            "card-startup",
            "Startup and portable mode",
            "Control login launch behavior and verify installation mode.",
            None,
            &tokens,
        )
        .child(
            parts::row()
                .child(
                    parts::toggle("system-autostart", "Start at login", autostart, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.commit(SettingChange::Autostart(!autostart), cx);
                        })),
                )
                .child(
                    parts::toggle("system-hidden", "Start hidden", hidden, &tokens).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.commit(SettingChange::StartHidden(!hidden), cx);
                        }),
                    ),
                ),
        )
        .child(parts::note(
            format!(
                "{} · autostart {}",
                if build.is_portable {
                    "Portable mode"
                } else {
                    "Installed mode"
                },
                if build.is_autostart_registered {
                    "registered"
                } else {
                    "not registered"
                }
            ),
            &tokens,
        ))
    }

    fn help_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let shortcuts = SHORTCUTS.into_iter().map(|(keys, what)| {
            parts::field(keys, &tokens)
                .child(parts::keycap(keys))
                .child(parts::text(what, &tokens))
        });
        parts::card_header(
            "card-help",
            "Shortcuts and attribution",
            "Keyboard navigation and upstream project credits.",
            None,
            &tokens,
        )
        .children(shortcuts)
        .child(parts::hairline(&tokens))
        .child(parts::note(
            format!(
                "{} began as a fork of {} by CJ Pais, MIT licensed.",
                identity::NAME,
                upstream_name()
            ),
            &tokens,
        ))
        .child(
            parts::row()
                .child(
                    parts::button_with(
                        "help-upstream",
                        "upstream-watch",
                        Some(IconName::ExternalLink),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::OpenLink(upstream_watch_url()));
                    })),
                )
                .child(
                    parts::button_with(
                        "help-repository",
                        "Repository",
                        Some(IconName::ExternalLink),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::OpenLink(identity::REPO_URL.to_owned()));
                    })),
                ),
        )
    }
}
