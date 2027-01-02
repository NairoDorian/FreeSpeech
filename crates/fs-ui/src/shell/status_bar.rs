//! The 22 px status bar and its four popovers: engine, audio, latency and health.

use fs_core::{LatencyReceipt, NoticeSeverity};
use fs_settings::{Accelerator, DenoiseMode};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Div, InteractiveElement as _, ParentElement as _, Rgba, SharedString, Stateful,
    StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::parts;
use super::state::{DictationPhase, SettingChange, ShellCommand, StatusPopover, WorkspaceId};
use super::{STATUS_BAR_HEIGHT, UltimateShellView};
use crate::theme::{space, text_size};

const POPOVER_WIDTH: f32 = 340.0;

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
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let tokens = self.tokens;
        let selector = popover.segment_selector();
        let is_open = self.popover == Some(popover);
        div()
            .id(selector)
            .debug_selector(move || selector.to_owned())
            .flex()
            .flex_row()
            .items_center()
            .h_full()
            .min_w(px(0.0))
            .overflow_hidden()
            .gap(px(space::S))
            .px(px(space::M))
            .border_r_1()
            .border_color(tokens.hairline)
            .when(is_open, |segment| segment.bg(tokens.raised))
            .cursor_pointer()
            .hover(move |style| style.bg(tokens.raised))
            .child(div().flex_none().w(px(6.0)).h(px(6.0)).bg(dot))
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

        div()
            .debug_selector(|| "status-bar".to_owned())
            .flex_none()
            .h(px(STATUS_BAR_HEIGHT))
            .flex()
            .flex_row()
            .items_center()
            .border_t_1()
            .border_color(tokens.hairline)
            .bg(tokens.panel)
            .text_size(px(text_size::MICRO))
            .text_color(tokens.dim)
            .child(self.segment(StatusPopover::Engine, engine_dot, engine, cx))
            .child(self.segment(StatusPopover::Audio, audio_dot, audio, cx))
            .child(
                self.segment(StatusPopover::Latency, tokens.accent, latency, cx)
                    .flex_1(),
            )
            .child(self.segment(StatusPopover::Notices, health_dot, health, cx))
            .child(
                div()
                    .id("status-console")
                    .debug_selector(|| "status-console".to_owned())
                    .flex_none()
                    .px(px(space::M))
                    .cursor_pointer()
                    .child("F12 Log")
                    .on_click(cx.listener(|this, _, window, cx| this.toggle_console(window, cx))),
            )
    }

    pub(super) fn render_popover(
        &self,
        popover: StatusPopover,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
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
            .bottom(px(STATUS_BAR_HEIGHT))
            .w(px(POPOVER_WIDTH))
            .max_h(px(360.0))
            .overflow_y_scroll()
            .occlude()
            .flex()
            .flex_col()
            .gap(px(space::M))
            .p(px(space::L))
            .bg(tokens.panel)
            .border_1()
            .border_color(tokens.accent)
            .rounded(px(tokens.radius))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .child(parts::note(title, &tokens))
                    .child(
                        parts::button("popover-close", "×", tokens.accent, &tokens).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.popover = None;
                                cx.notify();
                            }),
                        ),
                    ),
            )
            .child(body);
        match popover {
            StatusPopover::Engine => panel.left(px(space::XS)),
            StatusPopover::Audio => panel.left(px(super::RAIL_WIDTH)),
            StatusPopover::Latency => panel.right(px(180.0)),
            StatusPopover::Notices => panel.right(px(space::XS)),
        }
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
            .child(parts::note(
                format!(
                    "Runs on {} · {} · {} extra Multi-STT models",
                    accelerator_label(snapshot.backend),
                    vram_text(snapshot.vram_used_mb, snapshot.vram_total_mb),
                    snapshot.multi_stt_active_count()
                ),
                &tokens,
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
        parts::column()
            .child(parts::text(snapshot.microphone_name(), &tokens))
            .child(
                parts::row()
                    .child(parts::note("Level", &tokens))
                    .child(parts::meter(
                        snapshot.input_level,
                        tokens.voice(snapshot.is_speaking),
                        180.0,
                        &tokens,
                    ))
                    .child(parts::note(
                        if snapshot.is_speaking {
                            "speech"
                        } else {
                            "quiet"
                        },
                        &tokens,
                    )),
            )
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
        let detail = match &snapshot.last_receipt {
            Some(receipt) => parts::column()
                .child(parts::text(
                    format!(
                        "Hotkey to first sample {} ms",
                        receipt.hotkey_to_first_sample_ms
                    ),
                    &tokens,
                ))
                .child(parts::text(
                    format!("Speech {} ms", receipt.speech_ms),
                    &tokens,
                ))
                .child(parts::text(
                    format!("Transcribe {} ms", receipt.transcribe_ms),
                    &tokens,
                ))
                .child(parts::text(
                    format!("LLM {} ms", snapshot.last_llm_ms.unwrap_or(0)),
                    &tokens,
                ))
                .child(parts::text(
                    format!("Paste {} ms", receipt.paste_ms),
                    &tokens,
                )),
            None => parts::column().child(parts::note("No take yet", &tokens)),
        };
        parts::column()
            .child(detail)
            .child(parts::note(snapshot.last_take_text.clone(), &tokens))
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
                .gap(px(space::XS))
                .child(
                    parts::row()
                        .child(parts::badge(notice.code.as_str().to_owned(), tone, &tokens))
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
