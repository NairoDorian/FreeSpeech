//! The 24 px status bar and its four popovers: engine, audio, latency and health.

use fs_core::{LatencyReceipt, NoticeSeverity};
use fs_settings::{Accelerator, DenoiseMode};
use gpui_kit::component::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, Rgba, SharedString, Stateful,
    StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::parts;
use super::state::{DictationPhase, SettingChange, ShellCommand, StatusPopover, WorkspaceId};
use super::{STATUS_BAR_HEIGHT, UltimateShellView};

const POPOVER_WIDTH: f32 = 356.0;

pub(super) fn accelerator_label(accelerator: Accelerator) -> &'static str {
    match accelerator {
        Accelerator::Auto => "Auto",
        Accelerator::Cuda => "CUDA",
        Accelerator::Vulkan => "Vulkan",
        Accelerator::Metal => "Metal",
        Accelerator::Cpu => "CPU",
    }
}

pub(super) fn denoise_label(mode: DenoiseMode) -> &'static str {
    match mode {
        DenoiseMode::Off => "Off",
        DenoiseMode::Standard => "Standard",
        DenoiseMode::Aggressive => "Aggressive",
    }
}

/// Decode time over speech time; below one is faster than real time.
pub(super) fn real_time_factor(receipt: &LatencyReceipt) -> Option<f64> {
    (receipt.speech_ms > 0).then_some(receipt.transcribe_ms as f64 / receipt.speech_ms as f64)
}

/// The one-line latency receipt of a take.
pub(super) fn receipt_strip(receipt: Option<&LatencyReceipt>, llm_ms: Option<u64>) -> String {
    let Some(receipt) = receipt else {
        return "No take yet".to_owned();
    };
    let llm = llm_ms.unwrap_or(0);
    let total = receipt.total_end_to_end_ms() + llm;
    let rtf = real_time_factor(receipt).map_or_else(|| "—".to_owned(), |rtf| format!("{rtf:.2}"));
    format!(
        "audio {} ms · STT {} ms · LLM {llm} ms · total {total} ms · {:.0} WPM · RTF {rtf}",
        receipt.speech_ms, receipt.transcribe_ms, receipt.wpm
    )
}

fn vram_text(used: Option<u32>, total: Option<u32>) -> String {
    let gb = |mb: u32| f64::from(mb) / 1024.0;
    match (used, total) {
        (Some(used), Some(total)) => format!("VRAM {:.1}/{:.1} GB", gb(used), gb(total)),
        (Some(used), None) => format!("VRAM {:.1} GB", gb(used)),
        _ => "VRAM —".to_owned(),
    }
}

impl UltimateShellView {
    fn segment(
        &self,
        popover: StatusPopover,
        dot: Rgba,
        label: impl Into<SharedString>,
        mono: bool,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let tokens = self.tokens;
        let selector = popover.segment_selector();
        let is_open = self.popover == Some(popover);
        let hover = parts::hover_bg(&tokens);
        div()
            .id(selector)
            .debug_selector(move || selector.to_owned())
            .flex()
            .flex_row()
            .items_center()
            .h_full()
            .min_w(px(0.0))
            .overflow_hidden()
            .gap(parts::sz(5.0))
            .px(parts::sz(8.0))
            .border_r_1()
            .border_color(tokens.hairline)
            .when(is_open, |segment| segment.bg(tokens.raised))
            .when(mono, |segment| segment.font_family(self.faces.mono.clone()))
            .cursor_pointer()
            .hover(move |style| style.bg(hover))
            .child(
                div()
                    .flex_none()
                    .w(parts::sz(6.0))
                    .h(parts::sz(6.0))
                    .rounded(px(99.0))
                    .bg(dot),
            )
            .child(div().whitespace_nowrap().child(label.into()))
            .on_click(cx.listener(move |this, _, _, cx| this.toggle_popover(popover, cx)))
    }

    pub(super) fn render_status_bar(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let snapshot = &self.snapshot;

        let multi = snapshot.multi_stt_active_count();
        let mut engine = format!(
            "{} · {}",
            snapshot.active_model_name(),
            accelerator_label(snapshot.backend)
        );
        if multi > 0 {
            engine.push_str(&format!(" · +{multi} STT"));
        }
        engine.push_str(" · ");
        engine.push_str(&vram_text(snapshot.vram_used_mb, snapshot.vram_total_mb));
        let engine_dot = if snapshot.is_model_loaded {
            tokens.ok
        } else {
            tokens.dim
        };

        let audio = format!(
            "{} · RNNoise {}",
            snapshot.microphone_name(),
            denoise_label(snapshot.settings.input.denoise)
        );
        let audio_dot = match snapshot.phase {
            DictationPhase::Recording => tokens.voice(snapshot.is_speaking),
            _ => tokens.dim,
        };

        let latency = receipt_strip(snapshot.last_receipt.as_ref(), snapshot.last_llm_ms);

        let health = format!(
            "{} notices · {} fallbacks · MCP {}",
            snapshot.notices.len(),
            snapshot.failures.len(),
            if snapshot.door.is_mcp_running {
                "on"
            } else {
                "off"
            }
        );
        let health_dot = if snapshot
            .notices
            .iter()
            .any(|notice| notice.severity == NoticeSeverity::Error)
        {
            tokens.danger
        } else if snapshot.notices.is_empty() {
            tokens.ok
        } else {
            tokens.warning
        };

        let hover = parts::hover_bg(&tokens);
        div()
            .debug_selector(|| "status-bar".to_owned())
            .flex_none()
            .h(parts::sz(STATUS_BAR_HEIGHT))
            .flex()
            .flex_row()
            .items_center()
            .border_t_1()
            .border_color(tokens.hairline)
            .bg(tokens.panel)
            .text_size(parts::sz(parts::type_px::MICRO))
            .text_color(tokens.dim)
            .child(self.segment(StatusPopover::Engine, engine_dot, engine, false, cx))
            .child(self.segment(StatusPopover::Audio, audio_dot, audio, false, cx))
            .child(
                self.segment(StatusPopover::Latency, tokens.accent, latency, true, cx)
                    .flex_1(),
            )
            .child(self.segment(StatusPopover::Notices, health_dot, health, false, cx))
            .child(
                div()
                    .id("status-console")
                    .debug_selector(|| "status-console".to_owned())
                    .flex()
                    .flex_row()
                    .flex_none()
                    .items_center()
                    .h_full()
                    .px(parts::sz(8.0))
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover).text_color(tokens.text))
                    .child("F12 Log")
                    .on_click(cx.listener(|this, _, window, cx| this.toggle_console(window, cx))),
            )
    }

    /// Renders a transparent click-catcher plus the open popover so clicking outside closes it.
    pub(super) fn render_popover(
        &self,
        popover: StatusPopover,
        cx: &Context<Self>,
    ) -> gpui_kit::Stateful<Div> {
        let tokens = self.tokens;
        let (title, body) = match popover {
            StatusPopover::Engine => ("Engine and model", self.engine_popover(cx)),
            StatusPopover::Audio => ("Microphone and voice detection", self.audio_popover(cx)),
            StatusPopover::Latency => ("Last take", self.latency_popover(cx)),
            StatusPopover::Notices => ("Notices, local door, fallbacks", self.notices_popover(cx)),
        };
        let selector = popover.panel_selector();
        let panel = div()
            .id(selector)
            .debug_selector(move || selector.to_owned())
            .absolute()
            .bottom(parts::sz(STATUS_BAR_HEIGHT))
            .w(parts::sz(POPOVER_WIDTH))
            .max_h(parts::sz(380.0))
            .overflow_y_scroll()
            .occlude()
            .flex()
            .flex_col()
            .gap(parts::sz(8.0))
            .p(parts::sz(12.0))
            .bg(tokens.panel)
            .border_1()
            .border_color(tokens.accent)
            .rounded(px(tokens.radius))
            .on_click(|_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(parts::sz(parts::type_px::CARD_TITLE))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(tokens.text)
                            .child(title),
                    )
                    .child(
                        parts::icon_button(
                            "popover-close",
                            IconName::Close,
                            tokens.accent,
                            "Close (Esc)",
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.popover = None;
                            cx.notify();
                        })),
                    ),
            )
            .child(body);
        let positioned = match popover {
            StatusPopover::Engine => panel.left(parts::sz(2.0)),
            StatusPopover::Audio => panel.left(parts::sz(super::RAIL_WIDTH)),
            StatusPopover::Latency => panel.right(parts::sz(180.0)),
            StatusPopover::Notices => panel.right(parts::sz(2.0)),
        };
        div()
            .id("popover-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .occlude()
            .on_click(cx.listener(|this, _, _, cx| {
                this.popover = None;
                cx.notify();
            }))
            .child(positioned)
    }

    fn engine_popover(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let snapshot = &self.snapshot;
        let current = snapshot.settings.recognition.model.clone();
        let quick = snapshot
            .models
            .iter()
            .filter(|model| model.is_downloaded)
            .take(6)
            .enumerate()
            .map(|(index, model)| {
                let id = model.id.clone();
                parts::chip(
                    format!("quick-model-{index}"),
                    model.name.clone(),
                    model.id == current,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::Model(id.clone()), cx);
                }))
            });
        parts::column()
            .child(parts::text(snapshot.active_model_name(), &tokens))
            .child(parts::mono_text(
                format!(
                    "Runs on {} · {} · {} extra Multi-STT models",
                    accelerator_label(snapshot.backend),
                    vram_text(snapshot.vram_used_mb, snapshot.vram_total_mb),
                    snapshot.multi_stt_active_count()
                ),
                &self.faces.mono,
                parts::type_px::LABEL,
                tokens.dim,
            ))
            .child(parts::row().children(quick))
            .child(
                parts::row()
                    .child(
                        parts::button("popover-unload", "Unload model", tokens.warning, &tokens)
                            .on_click(
                                cx.listener(|this, _, _, _| this.emit(ShellCommand::UnloadModel)),
                            ),
                    )
                    .child(
                        parts::button("popover-models", "All models", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.show_workspace(WorkspaceId::ModelsAi, window, cx);
                            })),
                    ),
            )
    }

    fn audio_popover(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let snapshot = &self.snapshot;
        let input = &snapshot.settings.input;
        let vad_on = input.vad_enabled;
        let pre_roll = input.pre_roll_enabled;
        let denoise = input.denoise;
        let modes = [
            (DenoiseMode::Off, "popover-denoise-off"),
            (DenoiseMode::Standard, "popover-denoise-standard"),
            (DenoiseMode::Aggressive, "popover-denoise-aggressive"),
        ]
        .into_iter()
        .map(|(mode, selector)| {
            parts::chip(selector, denoise_label(mode), mode == denoise, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::Denoise(mode), cx);
                }),
            )
        });
        let (meter_strip, test_btn) = parts::level_vad_meter(
            "popover",
            snapshot.input_level,
            snapshot.peak_level,
            input.vad_threshold,
            snapshot.is_speaking,
            snapshot.mic_test_active,
            &self.faces.mono,
            &tokens,
        );
        parts::column()
            .child(parts::text(snapshot.microphone_name(), &tokens))
            .child(meter_strip)
            .child(test_btn.on_click(cx.listener(|this, _, _, cx| {
                this.snapshot.mic_test_active = !this.snapshot.mic_test_active;
                this.emit(ShellCommand::ToggleMicTest);
                cx.notify();
            })))
            .child(
                parts::row()
                    .child(parts::note("RNNoise", &tokens))
                    .children(modes),
            )
            .child(
                parts::toggle("popover-vad", "Voice activity detection", vad_on, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::VadEnabled(!vad_on), cx);
                    }),
                ),
            )
            .child(
                parts::toggle("popover-pre-roll", "2 s pre-roll", pre_roll, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::PreRoll(!pre_roll), cx);
                    }),
                ),
            )
    }

    fn latency_popover(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let snapshot = &self.snapshot;
        let mono = &self.faces.mono;
        let metric = |label: &'static str, ms: u64| {
            div()
                .flex()
                .flex_row()
                .justify_between()
                .child(parts::note(label, &tokens))
                .child(parts::mono_text(
                    format!("{ms} ms"),
                    mono,
                    parts::type_px::LABEL,
                    tokens.text,
                ))
        };
        let detail = match &snapshot.last_receipt {
            Some(receipt) => parts::column()
                .gap(parts::sz(4.0))
                .child(metric(
                    "Hotkey to first sample",
                    receipt.hotkey_to_first_sample_ms,
                ))
                .child(metric("Speech", receipt.speech_ms))
                .child(metric("Transcribe", receipt.transcribe_ms))
                .child(metric("LLM", snapshot.last_llm_ms.unwrap_or(0)))
                .child(metric("Paste", receipt.paste_ms)),
            None => parts::column().child(parts::note("No take yet", &tokens)),
        };
        parts::column()
            .child(detail)
            .when(!snapshot.last_take_text.is_empty(), |col| {
                col.child(parts::note(snapshot.last_take_text.clone(), &tokens))
            })
            .child(
                parts::button(
                    "popover-fix-last-take",
                    "Fix-Last-Take",
                    tokens.accent,
                    &tokens,
                )
                .on_click(cx.listener(|this, _, window, cx| {
                    this.request_fix_last_take(window, cx);
                })),
            )
    }

    fn notices_popover(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let snapshot = &self.snapshot;
        let notices = snapshot.notices.iter().enumerate().map(|(index, notice)| {
            let tone = match notice.severity {
                NoticeSeverity::Info => tokens.accent,
                NoticeSeverity::Warning => tokens.warning,
                NoticeSeverity::Error => tokens.danger,
            };
            let source = notice.source;
            let code = notice.code.as_str().to_owned();
            parts::column()
                .gap(parts::sz(4.0))
                .child(
                    parts::row()
                        .justify_between()
                        .child(parts::status_badge(
                            notice.code.as_str().to_owned(),
                            tone,
                            &tokens,
                        ))
                        .child(
                            parts::button(
                                format!("notice-dismiss-{index}"),
                                "Dismiss",
                                tone,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    this.snapshot.notices.retain(|notice| {
                                        notice.source != source || notice.code.as_str() != code
                                    });
                                    this.emit(ShellCommand::DismissNotice {
                                        source,
                                        code: code.clone(),
                                    });
                                    cx.notify();
                                },
                            )),
                        ),
                )
                .child(parts::text(notice.message.clone(), &tokens))
                .children(
                    notice
                        .remedy
                        .clone()
                        .map(|remedy| parts::note(remedy, &tokens)),
                )
        });
        let door = format!(
            "fs-door {} · fs-mcp {} · {} clients",
            if snapshot.door.is_door_running {
                "running"
            } else {
                "stopped"
            },
            if snapshot.door.is_mcp_running {
                "running"
            } else {
                "stopped"
            },
            snapshot.door.clients
        );
        let failures =
            snapshot.failures.iter().rev().take(5).map(|failure| {
                parts::note(format!("{}: {}", failure.rung, failure.reason), &tokens)
            });
        parts::column()
            .children(notices)
            .when(snapshot.notices.is_empty(), |column| {
                column.child(parts::note("No active notices", &tokens))
            })
            .child(parts::hairline(&tokens))
            .child(parts::note(door, &tokens))
            .child(parts::hairline(&tokens))
            .child(parts::note("Recent fallbacks", &tokens))
            .children(failures)
            .when(snapshot.failures.is_empty(), |column| {
                column.child(parts::note("None", &tokens))
            })
    }

    /// Asks for a correction of the last take and puts the keyboard in its field.
    pub(super) fn request_fix_last_take(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.emit(ShellCommand::RequestFixLastTake);
        self.show_workspace(WorkspaceId::Dictate, window, cx);
        self.fields
            .fix_take
            .update(cx, |state, cx| state.focus(window, cx));
    }
}
