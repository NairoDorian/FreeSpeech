//! Workspace 8, System: updates, diagnostics, the local door's grants, startup and help.

use fs_core::{identity, redact_secrets};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    ClipboardItem, Context, Div, ParentElement as _, StatefulInteractiveElement as _, Styled as _,
    div, px,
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
    ("Esc", "Close the palette, popover or console"),
];

const CHANNEL_SELECTORS: [&str; 4] = [
    "channel-stable",
    "channel-weekly",
    "channel-nightly",
    "channel-dev",
];

/// The name of the project this one began as, from the identity module's oldest marker.
pub(super) fn upstream_name() -> &'static str {
    identity::LEGACY_PORTABLE_MARKERS
        .last()
        .and_then(|marker| marker.split(' ').next())
        .unwrap_or("upstream")
}

/// Where the project lists what upstream landed.
pub(super) fn upstream_watch_url() -> String {
    format!("{}/issues?q=label%3Aupstream-watch", identity::REPO_URL)
}

/// The text `Copy diagnostics` puts on the clipboard. It holds no API key, and the free text in
/// it goes through secret redaction.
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
        UpdateState::Checking => "Checking…".to_owned(),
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
                            this.snapshot.settings.app.update_channel = setting;
                        }
                        this.emit(ShellCommand::SetReleaseChannel(channel));
                        cx.notify();
                    }))
                });
        let can_install = matches!(
            update.state,
            UpdateState::Available { .. } | UpdateState::ReadyToInstall { .. }
        );
        parts::named_card("card-updater", "Updates", &tokens)
            .child(parts::field("Channel", &tokens).children(channels))
            .child(parts::note(
                format!("Version {} · commit {}", build.version, build.commit),
                &tokens,
            ))
            .child(parts::text(update_text(&update.state), &tokens))
            .child(
                parts::row()
                    .child(
                        parts::button("update-check", "Check now", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::CheckForUpdates);
                            })),
                    )
                    .when(can_install, |row| {
                        row.child(
                            parts::button("update-install", "Install", tokens.ok, &tokens)
                                .on_click(cx.listener(|this, _, _, _| {
                                    this.emit(ShellCommand::InstallUpdate);
                                })),
                        )
                    })
                    .child(
                        parts::toggle("update-auto", "Check automatically", checks, &tokens)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.commit(SettingChange::UpdateChecks(!checks), cx);
                            })),
                    ),
            )
    }

    fn diagnostics_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let build = &self.snapshot.diagnostics;
        parts::named_card("card-diagnostics", "Diagnostics and CPU QoS", &tokens)
            .child(parts::text(
                format!(
                    "{} · {} · {}",
                    build.version, build.target, build.build_date
                ),
                &tokens,
            ))
            .child(parts::text(
                format!(
                    "{} · {} performance + {} efficiency cores",
                    build.cpu_name, build.performance_cores, build.efficiency_cores
                ),
                &tokens,
            ))
            .child(parts::note(build.qos.clone(), &tokens))
            .child(parts::note(build.data_dir.clone(), &tokens))
            .child(
                parts::row().child(
                    parts::button(
                        "system-copy-diagnostics",
                        "Copy diagnostics",
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.copy_diagnostics(cx))),
                ),
            )
    }

    fn grants_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let settings = &self.snapshot.settings;
        let enabled = settings.app.mcp_enabled;
        let door = &self.snapshot.door;
        let grants = McpVerb::ALL.into_iter().map(|verb| {
            let granted = verb.is_granted(settings);
            parts::row()
                .child(div().w(px(180.0)).flex_none().child(
                    parts::toggle(verb.selector(), verb.label(), granted, &tokens).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.commit(SettingChange::McpGrant(verb, !granted), cx);
                        }),
                    ),
                ))
                .child(parts::note(verb.consent_text(), &tokens))
        });
        parts::named_card(
            "card-grants",
            "Local door: fs-door / fs-mcp grants",
            &tokens,
        )
        .child(
            parts::toggle("mcp-enabled", "Serve MCP", enabled, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.commit(SettingChange::McpEnabled(!enabled), cx);
                },
            )),
        )
        .child(parts::note(
            format!(
                "Door {} · MCP {} · {} clients. Every grant is off until you turn it on.",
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
                door.clients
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
        parts::named_card("card-startup", "Startup and portable mode", &tokens)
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
        let shortcuts = SHORTCUTS
            .into_iter()
            .map(|(keys, what)| parts::field(keys, &tokens).child(parts::text(what, &tokens)));
        parts::named_card("card-help", "Help and attribution", &tokens)
            .children(shortcuts)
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
                        parts::button("help-upstream", "upstream-watch", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::OpenLink(upstream_watch_url()));
                            })),
                    )
                    .child(
                        parts::button("help-repository", "Repository", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::OpenLink(identity::REPO_URL.to_owned()));
                            })),
                    ),
            )
    }
}
