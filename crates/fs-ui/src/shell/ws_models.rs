//! Workspace 3, Models & AI: Speech-to-Text catalog with quant picker & delete confirm,
//! Multi-STT matrix, Brain & Post-Processing hub (Cloud/Ollama/llama-server/Gemma 4 LiteRT-LM/
//! Monthly-Sub `agy` & `claude` CLI agents), and Voice / TTS (`audiocpp`).

use fs_core::SecretText;
use fs_settings::{
    Accelerator, LiteRtBackend, LlmPrompt, MULTI_STT_MAX_EXTRA_MODELS, MultiSttExtraModel,
    default_multi_stt_merge_prompt,
};
use fs_store::{ModelInfo, runs_on_cpu_only};
use gpui_kit::component::IconName;
use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, FontWeight, InteractiveElement as _, IntoElement as _,
    ParentElement as _, StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::controls::Dial;
use super::state::{
    GEMMA4_PRESETS, LlamaRunState, ModelsTab, SettingChange, ShellCommand, TtsReadiness,
    format_bytes, format_mb,
};
use super::status_bar::accelerator_label;
use super::{ModelSort, UltimateShellView, parts};

const ACCELERATORS: [(Accelerator, &str); 5] = [
    (Accelerator::Auto, "accel-auto"),
    (Accelerator::Cuda, "accel-cuda"),
    (Accelerator::Vulkan, "accel-vulkan"),
    (Accelerator::Metal, "accel-metal"),
    (Accelerator::Cpu, "accel-cpu"),
];

const UNLOADS: [(Option<u32>, &str, &str); 5] = [
    (None, "Never", "unload-never"),
    (Some(0), "Immediately", "unload-now"),
    (Some(120), "2 min", "unload-2m"),
    (Some(600), "10 min", "unload-10m"),
    (Some(3600), "1 h", "unload-1h"),
];

const MODEL_SORTS: [(ModelSort, &str, &str); 5] = [
    (ModelSort::Recommended, "Recommended", "sort-recommended"),
    (ModelSort::Name, "Name", "sort-name"),
    (ModelSort::Size, "Size", "sort-size"),
    (ModelSort::Speed, "Speed", "sort-speed"),
    (ModelSort::Accuracy, "Accuracy", "sort-accuracy"),
];

const LITERT_BACKENDS: [(LiteRtBackend, &str, &str); 7] = [
    (LiteRtBackend::Auto, "Auto", "litert-be-auto"),
    (
        LiteRtBackend::TensorRtRtx,
        "TensorRT-RTX (NPU path)",
        "litert-be-trt",
    ),
    (LiteRtBackend::Vulkan, "Vulkan", "litert-be-vulkan"),
    (LiteRtBackend::DirectX12, "DirectML", "litert-be-dx12"),
    (
        LiteRtBackend::OpenVinoNpu,
        "OpenVINO NPU",
        "litert-be-openvino",
    ),
    (LiteRtBackend::CoreMl, "Core ML", "litert-be-coreml"),
    (LiteRtBackend::Cpu, "CPU", "litert-be-cpu"),
];

const CLAUDE_DEFAULT_MODELS: [&str; 2] = ["claude-sonnet-5-6", "claude-opus-5-6"];

/// Log lines of the local servers the tab shows.
const SERVER_LOG_TAIL: usize = 12;

fn model_family_badge(model: &ModelInfo) -> &'static str {
    let id = model.id.to_ascii_lowercase();
    if id.contains("whisper") {
        "Whisper"
    } else if id.contains("parakeet") {
        "Parakeet"
    } else if id.contains("nemotron") {
        "Nemotron"
    } else if id.contains("moonshine") {
        "Moonshine"
    } else if id.contains("tinyasr") {
        "TinyASR"
    } else if id.contains("r2t2") || id.contains("confucius") {
        "R2T2"
    } else {
        "STT"
    }
}

/// The next model of `ids` after `current`, ending with no model.
fn next_model(current: Option<&str>, ids: &[String]) -> Option<String> {
    match current {
        None => ids.first().cloned(),
        Some(current) => ids
            .iter()
            .position(|id| id == current)
            .and_then(|at| ids.get(at + 1))
            .cloned(),
    }
}

/// Whether the model answers `query`, by name, id, description or language.
pub(super) fn model_matches(model: &ModelInfo, query: &str) -> bool {
    let needle = query.trim().to_lowercase();
    needle.is_empty()
        || [&model.name, &model.id, &model.description]
            .iter()
            .any(|field| field.to_lowercase().contains(&needle))
        || model
            .supported_languages
            .iter()
            .any(|lang| lang.to_lowercase().contains(&needle))
}

impl UltimateShellView {
    pub(super) fn render_models(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let tabs = ModelsTab::ALL.iter().map(|tab| {
            let tab = *tab;
            parts::chip(tab.selector(), tab.label(), tab == self.models_tab, &tokens)
                .on_click(cx.listener(move |this, _, window, cx| this.show_models(tab, window, cx)))
        });
        let body: AnyElement = match self.models_tab {
            ModelsTab::Catalog => self.catalog_tab(cx).into_any_element(),
            ModelsTab::MultiStt => self.multi_stt_tab(cx).into_any_element(),
            ModelsTab::PostProcess => self.post_process_tab(cx).into_any_element(),
            ModelsTab::Voice => self.voice_tab(cx).into_any_element(),
        };
        parts::column()
            .child(parts::row().children(tabs))
            .child(body)
    }

    /* ───────────────────────── Catalog ───────────────────────── */

    fn catalog_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let recognition = &self.snapshot.settings.recognition;
        let accelerator = recognition.accelerator;
        let unload = recognition.unload_timeout_secs;
        let query = self.fields.model_search.read(cx).value();
        let backends = ACCELERATORS.into_iter().map(|(choice, selector)| {
            parts::chip(
                selector,
                accelerator_label(choice),
                choice == accelerator,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::Accelerator(choice), cx);
            }))
        });
        let unloads = UNLOADS.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == unload, &tokens).on_click(cx.listener(
                move |this, _, _, cx| this.commit(SettingChange::UnloadTimeout(choice), cx),
            ))
        });
        let sorts = MODEL_SORTS.into_iter().map(|(sort, label, selector)| {
            parts::chip(selector, label, sort == self.model_sort, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.model_sort = sort;
                    cx.notify();
                },
            ))
        });

        let mut filtered: Vec<&ModelInfo> = self
            .snapshot
            .models
            .iter()
            .filter(|model| model_matches(model, &query))
            .collect();
        match self.model_sort {
            ModelSort::Recommended => {
                filtered.sort_by_key(|m| (!m.is_downloaded, !m.is_recommended));
            }
            ModelSort::Name => filtered.sort_by(|a, b| a.name.cmp(&b.name)),
            ModelSort::Size => filtered.sort_by_key(|m| m.size_mb),
            ModelSort::Speed => {
                filtered.sort_by(|a, b| b.speed_score.total_cmp(&a.speed_score));
            }
            ModelSort::Accuracy => {
                filtered.sort_by(|a, b| b.accuracy_score.total_cmp(&a.accuracy_score));
            }
        }
        let cards: Vec<Div> = filtered
            .into_iter()
            .enumerate()
            .map(|(index, model)| self.model_card(index, model, cx))
            .collect();
        let count = cards.len();

        let cuda_card = parts::card_header(
            "card-cuda-addon",
            "CUDA runtime add-on",
            "Install or update GPU acceleration libraries for faster NVIDIA transcription.",
            Some(
                div().child(
                    parts::button_with(
                        "model-cuda-addon",
                        "Install CUDA add-on",
                        Some(IconName::ArrowDown),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::InstallCudaAddon);
                    })),
                ),
            ),
            &tokens,
        );

        parts::column()
            .child(
                parts::row()
                    .child(
                        div()
                            .debug_selector(|| "model-search".to_owned())
                            .flex_1()
                            .min_w(parts::sz(240.0))
                            .child(Input::new(&self.fields.model_search)),
                    )
                    .child(parts::mono_text(
                        format!("{count} models"),
                        &self.faces.mono,
                        parts::type_px::LABEL,
                        tokens.dim,
                    )),
            )
            .child(parts::field("Sort", &tokens).children(sorts))
            .child(parts::field("Default backend", &tokens).children(backends))
            .child(parts::field("Unload when idle", &tokens).children(unloads))
            .children(cards)
            .when(count == 0, |column| {
                column.child(parts::empty_state(
                    IconName::Search,
                    "No speech models match your search.",
                    None,
                    &tokens,
                ))
            })
            .child(cuda_card)
    }

    fn model_card(&self, index: usize, model: &ModelInfo, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let id = model.id.clone();
        let is_selected = self.snapshot.settings.recognition.model == model.id;
        let progress = self.snapshot.downloads.get(&model.id).copied();
        let detail = self.snapshot.download_details.get(&model.id);
        let is_downloading = model.is_downloading || progress.is_some();
        let is_confirming_delete = self.confirm_delete_model.as_deref() == Some(model.id.as_str());
        let checksum = if self.snapshot.verified_models.contains(&model.id) {
            "SHA-256 verified"
        } else if model.is_downloaded {
            "Installed"
        } else {
            "SHA-256 checked on download"
        };
        let size = format_mb(model.size_mb);
        let score = |label: &'static str, value: f32| {
            parts::row()
                .gap(parts::sz(6.0))
                .child(parts::note(label, &tokens))
                .child(parts::meter(value, tokens.accent, 84.0, &tokens))
                .child(parts::mono_text(
                    format!("{:.0}%", value.clamp(0.0, 1.0) * 100.0),
                    &self.faces.mono,
                    parts::type_px::MICRO,
                    tokens.dim,
                ))
        };

        let quant_row = self.snapshot.model_quants.get(&model.id).map(|quants| {
            let chips = quants.iter().enumerate().map(|(q_idx, q)| {
                let qid = q.model_id.clone();
                let is_downloaded = q.is_downloaded;
                let is_active = self.snapshot.settings.recognition.model == q.model_id;
                let state = if is_downloaded {
                    "✓"
                } else if q.is_downloading {
                    "…"
                } else {
                    ""
                };
                let label = format!("{} · {} {state}", q.quant, format_mb(q.size_mb));
                parts::chip(
                    format!("model-{index}-quant-{q_idx}"),
                    label,
                    is_active,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    if is_downloaded {
                        this.commit(SettingChange::Model(qid.clone()), cx);
                    } else {
                        this.snapshot.downloads.insert(qid.clone(), 0.0);
                        this.emit(ShellCommand::DownloadModel(qid.clone()));
                        cx.notify();
                    }
                }))
            });
            parts::field("Quantization", &tokens).children(chips)
        });

        let per_model_backend = self
            .snapshot
            .settings
            .recognition
            .per_model_backends
            .get(&model.id)
            .copied();
        let backend_row = (!runs_on_cpu_only(&model.id)).then(|| {
            let chips = ACCELERATORS.into_iter().map(|(accel, _)| {
                let mid = model.id.clone();
                let is_on = per_model_backend == Some(accel)
                    || (per_model_backend.is_none() && accel == Accelerator::Auto);
                parts::chip(
                    format!(
                        "model-{index}-be-{}",
                        accelerator_label(accel).to_lowercase()
                    ),
                    accelerator_label(accel),
                    is_on,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let target = (accel != Accelerator::Auto).then_some(accel);
                    this.commit(
                        SettingChange::ModelBackend {
                            model_id: mid.clone(),
                            backend: target,
                        },
                        cx,
                    );
                }))
            });
            parts::field("Model backend", &tokens).children(chips)
        });

        let buttons = if is_downloading {
            let id = id.clone();
            let pct = progress.unwrap_or(0.0).clamp(0.0, 1.0);
            let bytes_label = match detail {
                Some(d) => match d.bytes_total {
                    Some(total) => format!(
                        "{:.0}% ({} / {})",
                        pct * 100.0,
                        format_bytes(d.bytes_done),
                        format_bytes(total)
                    ),
                    None => format!("{:.0}% ({})", pct * 100.0, format_bytes(d.bytes_done)),
                },
                None => format!("{:.0}%", pct * 100.0),
            };
            parts::row()
                .child(parts::meter(pct, tokens.accent, 200.0, &tokens))
                .child(parts::mono_text(
                    bytes_label,
                    &self.faces.mono,
                    parts::type_px::MICRO,
                    tokens.dim,
                ))
                .child(
                    parts::button_with(
                        format!("model-cancel-{index}"),
                        "Cancel",
                        Some(IconName::Close),
                        parts::ButtonVariant::Danger,
                        tokens.warning,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.snapshot.downloads.remove(&id);
                        this.snapshot.download_details.remove(&id);
                        this.emit(ShellCommand::CancelDownload(id.clone()));
                        cx.notify();
                    })),
                )
        } else if model.is_downloaded {
            let chosen = id.clone();
            let delete_target = id.clone();
            let confirm_target = id.clone();
            parts::row()
                .child(
                    parts::button_with(
                        format!("model-use-{index}"),
                        if is_selected { "In use" } else { "Use" },
                        if is_selected {
                            Some(IconName::Check)
                        } else {
                            None
                        },
                        if is_selected {
                            parts::ButtonVariant::Primary
                        } else {
                            parts::ButtonVariant::Default
                        },
                        tokens.ok,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::Model(chosen.clone()), cx);
                    })),
                )
                .when(!is_confirming_delete, |row| {
                    row.child(
                        parts::button_with(
                            format!("model-delete-{index}"),
                            "Delete",
                            Some(IconName::Delete),
                            parts::ButtonVariant::Danger,
                            tokens.danger,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.confirm_delete_model = Some(delete_target.clone());
                            cx.notify();
                        })),
                    )
                })
                .when(is_confirming_delete, |row| {
                    row.child(parts::status_badge(
                        format!("Delete {size}?"),
                        tokens.danger,
                        &tokens,
                    ))
                    .child(
                        parts::button_with(
                            format!("model-delete-confirm-{index}"),
                            "Confirm delete",
                            Some(IconName::Delete),
                            parts::ButtonVariant::Danger,
                            tokens.danger,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.confirm_delete_model = None;
                            this.emit(ShellCommand::DeleteModel(confirm_target.clone()));
                            cx.notify();
                        })),
                    )
                    .child(
                        parts::button(
                            format!("model-delete-cancel-{index}"),
                            "Cancel",
                            tokens.dim,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.confirm_delete_model = None;
                            cx.notify();
                        })),
                    )
                })
        } else {
            let id = id.clone();
            parts::row().child(
                parts::button_with(
                    format!("model-download-{index}"),
                    "Download",
                    Some(IconName::ArrowDown),
                    parts::ButtonVariant::Primary,
                    tokens.accent,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.snapshot.downloads.insert(id.clone(), 0.0);
                    this.emit(ShellCommand::DownloadModel(id.clone()));
                    cx.notify();
                })),
            )
        };

        div()
            .debug_selector(move || format!("model-card-{index}"))
            .flex()
            .flex_col()
            .flex_none()
            .gap(parts::sz(8.0))
            .p(parts::sz(14.0))
            .bg(tokens.panel)
            .border_1()
            .border_color(if is_selected {
                tokens.accent
            } else {
                tokens.hairline
            })
            .rounded(px(tokens.radius))
            .child(
                parts::row()
                    .child(
                        div()
                            .text_size(parts::sz(parts::type_px::CARD_TITLE))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(tokens.text)
                            .child(model.name.clone()),
                    )
                    .child(parts::badge(
                        model_family_badge(model),
                        tokens.accent,
                        &tokens,
                    ))
                    .child(parts::badge(size, tokens.dim, &tokens))
                    .when(model.is_recommended, |row| {
                        row.child(parts::status_badge("recommended", tokens.ok, &tokens))
                    })
                    .when(model.supports_streaming, |row| {
                        row.child(parts::badge("streaming", tokens.accent, &tokens))
                    })
                    .when(runs_on_cpu_only(&model.id), |row| {
                        row.child(parts::badge("CPU only", tokens.warning, &tokens))
                    })
                    .child(parts::note(
                        format!("{} languages", model.supported_languages.len()),
                        &tokens,
                    )),
            )
            .child(parts::note(model.description.clone(), &tokens))
            .child(
                parts::row()
                    .child(score("Speed", model.speed_score))
                    .child(score("Accuracy", model.accuracy_score))
                    .child(parts::note(checksum, &tokens)),
            )
            .children(quant_row)
            .children(backend_row)
            .child(buttons)
    }

    /* ───────────────────────── Multi-STT ───────────────────────── */

    fn edit_multi_stt(
        &mut self,
        cx: &mut Context<Self>,
        edit: impl FnOnce(&mut fs_settings::MultiSttSettings),
    ) {
        let mut multi = self.snapshot.settings.multi_stt.clone();
        edit(&mut multi);
        self.commit(SettingChange::MultiStt(multi), cx);
    }

    pub fn add_multi_stt_slot(&mut self, cx: &mut Context<Self>) {
        if self.snapshot.settings.multi_stt.extra_models.len() < MULTI_STT_MAX_EXTRA_MODELS {
            self.edit_multi_stt(cx, |multi| {
                multi.extra_models.push(MultiSttExtraModel::default());
            });
        }
    }

    pub fn remove_multi_stt_slot(&mut self, index: usize, cx: &mut Context<Self>) {
        let count = self.snapshot.settings.multi_stt.extra_models.len();
        if count > 1 && index < count {
            self.edit_multi_stt(cx, |multi| {
                multi.extra_models.remove(index);
            });
        }
    }

    fn save_merge_prompt(&mut self, cx: &mut Context<Self>) {
        let text = self.fields.merge_prompt.read(cx).value().to_string();
        self.edit_multi_stt(cx, |multi| {
            multi.merge_prompt = (!text.trim().is_empty()).then(|| {
                let mut prompt = multi
                    .merge_prompt
                    .clone()
                    .unwrap_or_else(default_multi_stt_merge_prompt);
                prompt.prompt = text;
                prompt
            });
        });
    }

    fn multi_stt_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let multi = &self.snapshot.settings.multi_stt;
        let enabled = multi.enabled;
        let streaming = multi.streaming_first_enabled;
        let keep = multi.keep_extra_models_loaded;
        let live_extras = multi.streaming_multi_enabled;
        let primary = self.snapshot.active_model_name();
        let downloaded: Vec<String> = self
            .snapshot
            .models
            .iter()
            .filter(|model| model.is_downloaded)
            .map(|model| model.id.clone())
            .collect();
        let slots = multi.extra_models.iter().enumerate().map(|(index, slot)| {
            let ids = downloaded.clone();
            let name = slot.model_id.as_deref().map_or_else(
                || "Empty".to_owned(),
                |id| {
                    self.snapshot
                        .models
                        .iter()
                        .find(|model| model.id == id)
                        .map_or_else(|| id.to_owned(), |model| model.name.clone())
                },
            );
            let translate = slot.translate;
            parts::row()
                .debug_selector(move || format!("slot-{index}"))
                .child(
                    div()
                        .w(parts::sz(96.0))
                        .flex_none()
                        .child(parts::note(format!("Model {}", index + 2), &tokens)),
                )
                .child(
                    parts::button(format!("slot-model-{index}"), name, tokens.accent, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.edit_multi_stt(cx, |multi| {
                                if let Some(slot) = multi.extra_models.get_mut(index) {
                                    slot.model_id = next_model(slot.model_id.as_deref(), &ids);
                                }
                            });
                        })),
                )
                .child(
                    parts::toggle(
                        format!("slot-translate-{index}"),
                        "To English",
                        translate,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.edit_multi_stt(cx, |multi| {
                            if let Some(slot) = multi.extra_models.get_mut(index) {
                                slot.translate = !translate;
                            }
                        });
                    })),
                )
                .child(
                    parts::button_with(
                        format!("slot-remove-{index}"),
                        "Remove",
                        Some(IconName::Delete),
                        parts::ButtonVariant::Danger,
                        tokens.danger,
                        &tokens,
                    )
                    .on_click(
                        cx.listener(move |this, _, _, cx| this.remove_multi_stt_slot(index, cx)),
                    ),
                )
        });
        parts::column()
            .child(
                parts::toggle("multi-enabled", "Enable Multi-STT", enabled, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.edit_multi_stt(cx, |multi| multi.enabled = !enabled);
                    }),
                ),
            )
            .child(
                parts::card_header(
                    "card-slots",
                    "Model matrix",
                    "Run up to 8 extra models alongside the primary model and merge outputs.",
                    Some(
                        div().child(
                            parts::button_with(
                                "slot-add",
                                "Add model",
                                Some(IconName::Plus),
                                parts::ButtonVariant::Default,
                                tokens.accent,
                                &tokens,
                            )
                            .on_click(cx.listener(|this, _, _, cx| this.add_multi_stt_slot(cx))),
                        ),
                    ),
                    &tokens,
                )
                .child(parts::note(
                    format!("Model 1 (primary): {primary}   ${{output}}"),
                    &tokens,
                ))
                .children(slots)
                .child(
                    parts::toggle("multi-keep", "Keep extra models loaded", keep, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.edit_multi_stt(cx, |multi| {
                                multi.keep_extra_models_loaded = !keep;
                            });
                        })),
                ),
            )
            .child(
                parts::card_header(
                    "card-streaming",
                    "Streaming first (experimental)",
                    "Draft text continuously and rewrite cleanly at each natural pause.",
                    None,
                    &tokens,
                )
                .child(
                    parts::toggle(
                        "multi-streaming",
                        "Rewrite at every pause",
                        streaming,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.edit_multi_stt(cx, |multi| {
                            multi.streaming_first_enabled = !streaming;
                        });
                    })),
                )
                .child(self.dials.ladder(Dial::StreamingPause))
                .child(self.dials.ladder(Dial::ContextChunks))
                .child(
                    parts::toggle(
                        "multi-live-extras",
                        "Run every streaming model live",
                        live_extras,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.edit_multi_stt(cx, |multi| {
                            multi.streaming_multi_enabled = !live_extras;
                        });
                    })),
                ),
            )
            .child(
                parts::named_card("card-merge", "Merge prompt", &tokens)
                    .child(Textarea::new(&self.fields.merge_prompt).h(parts::sz(140.0)))
                    .child(
                        parts::button_with(
                            "merge-save",
                            "Save prompt",
                            Some(IconName::Check),
                            parts::ButtonVariant::Primary,
                            tokens.ok,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.save_merge_prompt(cx))),
                    ),
            )
    }

    /* ───────────────────────── Brain & Post-Process Hub ───────────────────────── */

    pub(super) fn apply_provider_fields(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let Some(pid) = self.snapshot.settings.text.post_process_provider_id.clone() else {
            return;
        };
        let url = self.fields.provider_url.read(cx).value().trim().to_owned();
        let model = self
            .fields
            .provider_model
            .read(cx)
            .value()
            .trim()
            .to_owned();
        if !url.is_empty() {
            self.commit(
                SettingChange::PostProcessProviderUrl {
                    provider_id: pid.clone(),
                    base_url: url,
                },
                cx,
            );
        }
        self.commit(
            SettingChange::PostProcessModel {
                provider_id: pid,
                model,
            },
            cx,
        );
    }

    pub(super) fn apply_provider_key(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(pid) = self.snapshot.settings.text.post_process_provider_id.clone() else {
            return;
        };
        let raw = self.fields.provider_key.read(cx).value().trim().to_owned();
        if raw.is_empty() {
            return;
        }
        self.fields
            .provider_key
            .update(cx, |state, cx| state.set_value("", window, cx));
        self.commit(
            SettingChange::PostProcessApiKey {
                provider_id: pid,
                key: SecretText::new(raw),
            },
            cx,
        );
    }

    pub(super) fn apply_llama_fields(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let path = self.fields.llama_model.read(cx).value().trim().to_owned();
        let port = self
            .fields
            .llama_port
            .read(cx)
            .value()
            .trim()
            .parse::<u16>();
        let mut llama = self.snapshot.settings.llama.clone();
        llama.model_path = (!path.is_empty()).then_some(path);
        if let Ok(port) = port
            && port >= 1024
        {
            llama.port = port;
        }
        if llama != self.snapshot.settings.llama {
            self.commit(SettingChange::Llama(llama), cx);
        }
    }

    pub(super) fn apply_litert_fields(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let path = self.fields.litert_model.read(cx).value().trim().to_owned();
        let port = self
            .fields
            .litert_port
            .read(cx)
            .value()
            .trim()
            .parse::<u16>();
        let mut litert = self.snapshot.settings.litert.clone();
        litert.model_path = (!path.is_empty()).then_some(path);
        if let Ok(port) = port
            && port >= 1024
        {
            litert.port = port;
        }
        if litert != self.snapshot.settings.litert {
            self.commit(SettingChange::LiteRt(litert), cx);
        }
    }

    fn post_process_tab(&self, cx: &Context<Self>) -> Div {
        parts::column()
            .child(self.provider_card(cx))
            .child(self.prompts_card(cx))
            .child(self.litert_card(cx))
            .child(self.cli_agents_card(cx))
            .child(self.llama_card(cx))
            .child(
                parts::named_card(
                    "card-validator",
                    "Anti-hallucination validator",
                    &self.tokens,
                )
                .child(parts::note(
                    format!(
                        "Active · {} replies refused this session",
                        self.snapshot.llama.validator_rejections
                    ),
                    &self.tokens,
                )),
            )
    }

    fn provider_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let text = &self.snapshot.settings.text;
        let provider_id = text.post_process_provider_id.clone();
        let providers = text
            .post_process_providers
            .iter()
            .enumerate()
            .map(|(index, provider)| {
                let id = provider.id.clone();
                let is_on = provider_id.as_ref() == Some(&provider.id);
                parts::chip(
                    format!("provider-{index}"),
                    provider.label.clone(),
                    is_on,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.commit(SettingChange::PostProcessProvider(id.clone()), cx);
                    this.fields.sync(&this.snapshot, window, cx);
                }))
            });
        let has_key = provider_id
            .as_ref()
            .and_then(|id| text.post_process_api_keys.get(id))
            .is_some_and(|key| !key.is_empty());
        let is_cli = provider_id
            .as_deref()
            .is_some_and(|id| id == "cli_agy" || id == "cli_claude");
        let is_local = provider_id
            .as_deref()
            .is_some_and(|id| id == "ollama" || id == "local_llama" || id == "local_litert");
        let key_badge = if is_cli {
            parts::status_badge("Uses subscription (no API key)", tokens.ok, &tokens)
        } else if is_local {
            parts::status_badge("Localhost (no API key needed)", tokens.ok, &tokens)
        } else if has_key {
            parts::status_badge("API key saved", tokens.ok, &tokens)
        } else {
            parts::status_badge("No API key saved", tokens.warning, &tokens)
        };
        parts::card_header(
            "card-provider",
            "Active brain / provider",
            "Pick OpenAI, Anthropic, OpenRouter, Ollama, local llama-server, Gemma 4 LiteRT-LM, or subscription CLI agents.",
            Some(div().child(key_badge)),
            &tokens,
        )
        .child(parts::row().children(providers))
        .when(!is_cli, |card| {
            card.child(
                parts::field("Base URL", &tokens).child(
                    div()
                        .flex_1()
                        .min_w(parts::sz(220.0))
                        .child(Input::new(&self.fields.provider_url)),
                ),
            )
            .child(
                parts::field("Model", &tokens).child(
                    div()
                        .flex_1()
                        .min_w(parts::sz(220.0))
                        .child(Input::new(&self.fields.provider_model)),
                ),
            )
            .child(
                parts::field("API key", &tokens)
                    .child(
                        div()
                            .flex_1()
                            .min_w(parts::sz(220.0))
                            .child(Input::new(&self.fields.provider_key).mask_toggle()),
                    )
                    .child(
                        parts::button("provider-save", "Save", tokens.ok, &tokens).on_click(
                            cx.listener(|this, _, window, cx| {
                                this.apply_provider_fields(window, cx);
                                this.apply_provider_key(window, cx);
                            }),
                        ),
                    ),
            )
        })
        .when_some(self.snapshot.provider_test_status.clone(), |card, (_, ok, msg)| {
            card.child(parts::status_badge(
                msg,
                if ok { tokens.ok } else { tokens.danger },
                &tokens,
            ))
        })
    }

    fn prompts_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let text = &self.snapshot.settings.text;
        let selected = text.post_process_selected_prompt_id.clone();
        let prompts = text
            .post_process_prompts
            .iter()
            .enumerate()
            .map(|(index, prompt)| {
                let id = prompt.id.clone();
                let is_on = selected.as_deref() == Some(prompt.id.as_str());
                parts::chip(
                    format!("prompt-{index}"),
                    prompt.name.clone(),
                    is_on,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::SelectedPrompt(Some(id.clone())), cx);
                }))
            });
        let can_delete = selected
            .as_deref()
            .is_some_and(|id| !id.starts_with("default_"));
        let delete_id = selected.clone();
        parts::card_header(
            "card-prompts",
            "Post-processing prompts",
            "Switch active cleanup/rewrite prompt or create custom templates with ${output}.",
            Some(
                div().child(
                    parts::row()
                        .child(
                            parts::button_with(
                                "prompt-add",
                                "New prompt",
                                Some(IconName::Plus),
                                parts::ButtonVariant::Default,
                                tokens.accent,
                                &tokens,
                            )
                            .on_click(cx.listener(|this, _, _, cx| this.add_prompt(cx))),
                        )
                        .when(can_delete, |r| {
                            r.child(
                                parts::button_with(
                                    "prompt-delete",
                                    "Delete selected",
                                    Some(IconName::Delete),
                                    parts::ButtonVariant::Danger,
                                    tokens.danger,
                                    &tokens,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        if let Some(target) = &delete_id {
                                            let mut prompts = this
                                                .snapshot
                                                .settings
                                                .text
                                                .post_process_prompts
                                                .clone();
                                            prompts.retain(|p| p.id != *target);
                                            this.commit(SettingChange::Prompts(prompts), cx);
                                            this.commit(SettingChange::SelectedPrompt(None), cx);
                                        }
                                    },
                                )),
                            )
                        }),
                ),
            ),
            &tokens,
        )
        .child(parts::row().children(prompts))
        .child(
            parts::field("Name", &tokens).child(
                div()
                    .w(parts::sz(240.0))
                    .child(Input::new(&self.fields.prompt_name)),
            ),
        )
        .child(Textarea::new(&self.fields.prompt_body).h(parts::sz(96.0)))
    }

    fn litert_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let litert = &self.snapshot.settings.litert;
        let status = &self.snapshot.litert;
        let (state_label, state_tone) = match &status.state {
            LlamaRunState::Stopped => ("stopped".to_owned(), tokens.dim),
            LlamaRunState::Starting => ("starting".to_owned(), tokens.warning),
            LlamaRunState::Ready => ("ready".to_owned(), tokens.ok),
            LlamaRunState::Failed(reason) => (format!("failed: {reason}"), tokens.danger),
        };
        let is_up = matches!(status.state, LlamaRunState::Starting | LlamaRunState::Ready);
        let speculative = litert.speculative_decoding;
        // The button fetches the preset the chips show as chosen, else the recommended one.
        let active_preset = GEMMA4_PRESETS
            .iter()
            .find(|preset| litert.model_file == preset.filename)
            .or_else(|| GEMMA4_PRESETS.iter().find(|preset| preset.recommended))
            .map_or("gemma-4-E4B-it", |preset| preset.id)
            .to_owned();
        let preset_chips = GEMMA4_PRESETS.iter().enumerate().map(|(index, preset)| {
            let is_on = litert.model_file == preset.filename;
            let pid = preset.id.to_owned();
            let repo = preset.repo.to_owned();
            let file = preset.filename.to_owned();
            let label = if preset.recommended {
                format!("{} · {} ★", preset.label, preset.approx_gb)
            } else {
                format!("{} · {}", preset.label, preset.approx_gb)
            };
            parts::chip(format!("litert-preset-{index}"), label, is_on, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    let mut next = this.snapshot.settings.litert.clone();
                    next.model_repo.clone_from(&repo);
                    next.model_file.clone_from(&file);
                    this.commit(SettingChange::LiteRt(next), cx);
                    this.emit(ShellCommand::SelectLiteRtPreset(pid.clone()));
                }),
            )
        });
        let backend_chips = LITERT_BACKENDS
            .into_iter()
            .map(|(backend, label, selector)| {
                parts::chip(selector, label, litert.backend == backend, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::LiteRtBackend(backend), cx);
                        this.emit(ShellCommand::SetLiteRtBackend(backend));
                    }),
                )
            });
        let tail = status
            .log_tail
            .iter()
            .skip(status.log_tail.len().saturating_sub(SERVER_LOG_TAIL))
            .map(|line| parts::note(fs_core::redact_secrets(line), &tokens));

        parts::card_header(
            "card-litert",
            "Local LiteRT-LM (Gemma 4)",
            "Fast on-device Gemma 4 `.litertlm` inference with multi-GPU/NPU backends and MTP speculative decoding.",
            Some(
                div().child(
                    parts::row()
                        .child(parts::status_badge(state_label, state_tone, &tokens))
                        .child(parts::status_badge(
                            if status.binary_found {
                                "runtime found"
                            } else {
                                "binary missing"
                            },
                            if status.binary_found {
                                tokens.ok
                            } else {
                                tokens.warning
                            },
                            &tokens,
                        )),
                ),
            ),
            &tokens,
        )
        .child(parts::field("Gemma 4 preset", &tokens).children(preset_chips))
        .child(parts::field("Accelerator", &tokens).children(backend_chips))
        .child(
            parts::toggle(
                "litert-speculative",
                "MTP speculative decoding",
                speculative,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.commit(SettingChange::LiteRtSpeculative(!speculative), cx);
                this.emit(ShellCommand::SetLiteRtSpeculative(!speculative));
            })),
        )
        .child(
            parts::field("Model file", &tokens)
                .child(
                    div()
                        .flex_1()
                        .min_w(parts::sz(220.0))
                        .child(Input::new(&self.fields.litert_model)),
                )
                .child(
                    parts::button_with(
                        "litert-download-preset",
                        "Download preset",
                        Some(IconName::ArrowDown),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .when(!status.binary_found, |b| {
                        b.opacity(parts::UNAVAILABLE_OPACITY)
                    })
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::DownloadLiteRtPreset(active_preset.clone()));
                    })),
                )
                .child(
                    parts::button_with(
                        "litert-import",
                        "Import .litertlm",
                        Some(IconName::FolderOpen),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::ImportLiteRtModel);
                    })),
                ),
        )
        .child(
            parts::field("Port", &tokens)
                .child(
                    div()
                        .w(parts::sz(100.0))
                        .child(Input::new(&self.fields.litert_port)),
                )
                .child(
                    parts::button_with(
                        "litert-run",
                        if is_up { "Stop LiteRT" } else { "Start LiteRT" },
                        Some(if is_up {
                            IconName::Square
                        } else {
                            IconName::Play
                        }),
                        if is_up {
                            parts::ButtonVariant::Danger
                        } else {
                            parts::ButtonVariant::Primary
                        },
                        if is_up { tokens.danger } else { tokens.ok },
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(if is_up {
                            ShellCommand::StopLiteRt
                        } else {
                            ShellCommand::StartLiteRt
                        });
                    })),
                ),
        )
        .child(
            parts::collapsible_header(
                "litert-log-toggle",
                "LiteRT-LM log tail",
                self.show_litert_log,
                &tokens,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_litert_log = !this.show_litert_log;
                cx.notify();
            })),
        )
        .when(self.show_litert_log, |card| {
            card.child(
                div()
                    .debug_selector(|| "litert-log".to_owned())
                    .flex()
                    .flex_col()
                    .p(parts::sz(8.0))
                    .bg(tokens.raised)
                    .border_1()
                    .border_color(tokens.hairline)
                    .rounded(px(tokens.radius))
                    .font_family(self.faces.mono.clone())
                    .children(tail),
            )
        })
    }

    fn cli_agents_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let cli = &self.snapshot.settings.cli_agent;

        let agy_models = if self.snapshot.agy_models.is_empty() {
            vec![
                parts::chip("agy-model-default", cli.agy_model.clone(), true, &tokens)
                    .on_click(cx.listener(|_, _, _, _| {})),
            ]
        } else {
            self.snapshot
                .agy_models
                .iter()
                .enumerate()
                .map(|(idx, m)| {
                    let mid = m.id.clone();
                    let is_on = cli.agy_model == m.id;
                    parts::chip(format!("agy-model-{idx}"), m.label.clone(), is_on, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut next = this.snapshot.settings.cli_agent.clone();
                            next.agy_model.clone_from(&mid);
                            this.commit(SettingChange::CliAgent(next), cx);
                        }))
                })
                .collect()
        };

        let agy_efforts = ["low", "medium", "high"].into_iter().map(|eff| {
            parts::chip(
                format!("agy-effort-{eff}"),
                eff,
                cli.agy_effort.eq_ignore_ascii_case(eff),
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                let mut next = this.snapshot.settings.cli_agent.clone();
                next.agy_effort = eff.to_owned();
                this.commit(SettingChange::CliAgent(next), cx);
            }))
        });

        let claude_model_ids: Vec<String> = if self.snapshot.claude_models.is_empty() {
            CLAUDE_DEFAULT_MODELS
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        } else {
            self.snapshot
                .claude_models
                .iter()
                .map(|m| m.id.clone())
                .collect()
        };
        let claude_chips = claude_model_ids.into_iter().enumerate().map(|(idx, mid)| {
            let is_on = cli.claude_model == mid;
            let chosen = mid.clone();
            parts::chip(format!("claude-model-{idx}"), mid, is_on, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut next = this.snapshot.settings.cli_agent.clone();
                    next.claude_model.clone_from(&chosen);
                    this.commit(SettingChange::CliAgent(next), cx);
                },
            ))
        });

        let claude_efforts = ["medium", "high"].into_iter().map(|eff| {
            parts::chip(
                format!("claude-effort-{eff}"),
                eff,
                cli.claude_effort.eq_ignore_ascii_case(eff),
                &tokens,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                let mut next = this.snapshot.settings.cli_agent.clone();
                next.claude_effort = eff.to_owned();
                this.commit(SettingChange::CliAgent(next), cx);
            }))
        });

        parts::card_header(
            "card-cli-agents",
            "Monthly-subscription CLI agents",
            "Zero API keys required — uses your existing Antigravity or Claude Code subscription via stdin pipes.",
            Some(
                div().child(
                    parts::button_with(
                        "cli-refresh-models",
                        "Refresh models",
                        Some(IconName::RefreshCw),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(|this, _, _, _| {
                        this.emit(ShellCommand::RefreshCliModels);
                    })),
                ),
            ),
            &tokens,
        )
        .child(
            parts::row()
                .child(parts::text("Antigravity (`agy`)", &tokens))
                .child(parts::status_badge(
                    if self.snapshot.agy_available {
                        "detected"
                    } else {
                        "not found"
                    },
                    if self.snapshot.agy_available {
                        tokens.ok
                    } else {
                        tokens.dim
                    },
                    &tokens,
                ))
                .child(parts::badge("Uses your Antigravity subscription via `agy -p`", tokens.accent, &tokens))
                .child(
                    parts::button("cli-agy-test", "Test agy", tokens.accent, &tokens)
                        .when(!self.snapshot.agy_available, |b| {
                            b.opacity(parts::UNAVAILABLE_OPACITY)
                        })
                        .on_click(cx.listener(|this, _, _, _| {
                            this.emit(ShellCommand::TestCliAgent("cli_agy".to_owned()));
                        })),
                ),
        )
        .child(parts::field("agy model", &tokens).children(agy_models))
        .child(parts::field("agy effort", &tokens).children(agy_efforts))
        .child(self.dials.ladder(Dial::AgyTimeout))
        .child(parts::hairline(&tokens))
        .child(
            parts::row()
                .child(parts::text("Claude Code (`claude`)", &tokens))
                .child(parts::status_badge(
                    if self.snapshot.claude_available {
                        "detected"
                    } else {
                        "not found"
                    },
                    if self.snapshot.claude_available {
                        tokens.ok
                    } else {
                        tokens.dim
                    },
                    &tokens,
                ))
                .child(parts::badge("Uses your Claude subscription via `claude -p`", tokens.accent, &tokens))
                .child(
                    parts::button("cli-claude-test", "Test claude", tokens.accent, &tokens)
                        .when(!self.snapshot.claude_available, |b| {
                            b.opacity(parts::UNAVAILABLE_OPACITY)
                        })
                        .on_click(cx.listener(|this, _, _, _| {
                            this.emit(ShellCommand::TestCliAgent("cli_claude".to_owned()));
                        })),
                ),
        )
        .child(parts::field("claude model", &tokens).children(claude_chips))
        .child(parts::field("claude effort", &tokens).children(claude_efforts))
    }

    fn llama_card(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let llama = &self.snapshot.settings.llama;
        let status = &self.snapshot.llama;
        let (state, tone) = match &status.state {
            LlamaRunState::Stopped => ("stopped".to_owned(), tokens.dim),
            LlamaRunState::Starting => ("starting".to_owned(), tokens.warning),
            LlamaRunState::Ready => ("ready".to_owned(), tokens.ok),
            LlamaRunState::Failed(reason) => (format!("failed: {reason}"), tokens.danger),
        };
        let is_up = matches!(status.state, LlamaRunState::Starting | LlamaRunState::Ready);
        let tail = status
            .log_tail
            .iter()
            .skip(status.log_tail.len().saturating_sub(SERVER_LOG_TAIL))
            .map(|line| parts::note(fs_core::redact_secrets(line), &tokens));
        let on_demand = llama.start_on_demand;
        let stop_on_exit = llama.stop_on_exit;

        parts::card_header(
            "card-llama",
            "Local llama-server",
            "Supervise a local GGUF server on loopback for offline post-processing.",
            Some(
                div().child(
                    parts::row()
                        .child(parts::status_badge(state, tone, &tokens))
                        .child(
                            parts::button_with(
                                "llama-run",
                                if is_up { "Stop" } else { "Start" },
                                Some(if is_up {
                                    IconName::Square
                                } else {
                                    IconName::Play
                                }),
                                if is_up {
                                    parts::ButtonVariant::Danger
                                } else {
                                    parts::ButtonVariant::Primary
                                },
                                if is_up { tokens.danger } else { tokens.ok },
                                &tokens,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, _| {
                                    this.emit(if is_up {
                                        ShellCommand::StopLlama
                                    } else {
                                        ShellCommand::StartLlama
                                    });
                                },
                            )),
                        ),
                ),
            ),
            &tokens,
        )
        .child(
            parts::field("Model", &tokens).child(
                div()
                    .w(parts::sz(360.0))
                    .child(Input::new(&self.fields.llama_model)),
            ),
        )
        .child(
            parts::field("Port", &tokens).child(
                div()
                    .w(parts::sz(100.0))
                    .child(Input::new(&self.fields.llama_port)),
            ),
        )
        .child(self.dials.ladder(Dial::LlamaTemperature))
        .child(
            parts::row()
                .child(
                    parts::toggle("llama-on-demand", "Start on demand", on_demand, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut llama = this.snapshot.settings.llama.clone();
                            llama.start_on_demand = !on_demand;
                            this.commit(SettingChange::Llama(llama), cx);
                        })),
                )
                .child(
                    parts::toggle("llama-stop-on-exit", "Stop on exit", stop_on_exit, &tokens)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let mut llama = this.snapshot.settings.llama.clone();
                            llama.stop_on_exit = !stop_on_exit;
                            this.commit(SettingChange::Llama(llama), cx);
                        })),
                ),
        )
        .child(
            parts::collapsible_header(
                "llama-log-toggle",
                "llama-server log tail",
                self.show_llama_log,
                &tokens,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_llama_log = !this.show_llama_log;
                cx.notify();
            })),
        )
        .when(self.show_llama_log, |card| {
            card.child(
                div()
                    .debug_selector(|| "llama-log".to_owned())
                    .flex()
                    .flex_col()
                    .p(parts::sz(8.0))
                    .bg(tokens.raised)
                    .border_1()
                    .border_color(tokens.hairline)
                    .rounded(px(tokens.radius))
                    .font_family(self.faces.mono.clone())
                    .children(tail),
            )
        })
    }

    fn add_prompt(&mut self, cx: &mut Context<Self>) {
        let mut prompts = self.snapshot.settings.text.post_process_prompts.clone();
        let number = (1..)
            .find(|number| {
                let id = format!("prompt_{number}");
                prompts.iter().all(|prompt| prompt.id != id)
            })
            .unwrap_or(1);
        let typed_name = self.fields.prompt_name.read(cx).value().trim().to_owned();
        let typed_body = self.fields.prompt_body.read(cx).value().trim().to_owned();
        let name = if typed_name.is_empty() {
            format!("Prompt {number}")
        } else {
            typed_name
        };
        let prompt = if typed_body.is_empty() {
            "Clean up this transcript:\n${output}".to_owned()
        } else {
            typed_body
        };
        let id = format!("prompt_{number}");
        prompts.push(LlmPrompt {
            id: id.clone(),
            name,
            prompt,
        });
        self.commit(SettingChange::Prompts(prompts), cx);
        self.commit(SettingChange::SelectedPrompt(Some(id)), cx);
    }

    /* ───────────────────────── Voice / TTS ───────────────────────── */

    pub(super) fn speak_sample_text(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let phrase = self.fields.tts_test_text.read(cx).value().trim().to_owned();
        if !phrase.is_empty() {
            self.snapshot.tts_speaking = true;
            self.emit(ShellCommand::SpeakText(phrase));
            cx.notify();
        }
    }

    fn voice_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let tts = &self.snapshot.tts;
        let tts_cfg = &self.snapshot.settings.tts;
        let half_duplex = tts_cfg.half_duplex;
        let is_speaking = self.snapshot.tts_speaking;
        let (label, tone) = match tts.readiness {
            TtsReadiness::NotInstalled => ("not installed", tokens.dim),
            TtsReadiness::Loading => ("loading", tokens.warning),
            TtsReadiness::Ready => ("ready", tokens.ok),
            TtsReadiness::Failed => ("failed", tokens.danger),
        };
        let voice_pairs: Vec<(String, String)> = if !self.snapshot.tts_voices.is_empty() {
            self.snapshot
                .tts_voices
                .iter()
                .map(|v| (v.id.clone(), v.label.clone()))
                .collect()
        } else {
            tts.voices.iter().map(|v| (v.clone(), v.clone())).collect()
        };
        let has_voices = !voice_pairs.is_empty();
        let voices = voice_pairs
            .into_iter()
            .enumerate()
            .map(|(index, (id, lbl))| {
                let is_on =
                    tts.selected_voice.as_deref() == Some(id.as_str()) || tts_cfg.voice_id == id;
                parts::chip(format!("voice-{index}"), lbl, is_on, &tokens).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.snapshot.tts.selected_voice = Some(id.clone());
                        let mut cfg = this.snapshot.settings.tts.clone();
                        cfg.voice_id.clone_from(&id);
                        this.commit(SettingChange::Tts(cfg), cx);
                        this.emit(ShellCommand::SelectVoice(id.clone()));
                    },
                ))
            });

        parts::column().child(
            parts::card_header(
                "card-tts",
                "Voice runtime (audiocpp)",
                "Read transcripts aloud using the local audiocpp engine. Half-duplex pauses mic capture during playback so the app never transcribes itself.",
                Some(
                    div().child(
                        parts::row()
                            .child(parts::status_badge(label, tone, &tokens))
                            .child(parts::status_badge(
                                if self.snapshot.tts_runtime_available {
                                    "audiocpp.dll loaded"
                                } else {
                                    "runtime offline"
                                },
                                if self.snapshot.tts_runtime_available {
                                    tokens.ok
                                } else {
                                    tokens.dim
                                },
                                &tokens,
                            )),
                    ),
                ),
                &tokens,
            )
            .when(!tts.detail.is_empty(), |card| {
                card.child(parts::note(tts.detail.clone(), &tokens))
            })
            .child(parts::field("Voice", &tokens).children(voices))
            .when(!has_voices, |card| {
                card.child(parts::note(
                    "Voices appear once the audiocpp runtime is ready.",
                    &tokens,
                ))
            })
            .child(self.dials.ladder(Dial::TtsSpeed))
            .child(
                parts::toggle(
                    "tts-half-duplex",
                    "Half-duplex (auto-pause microphone while speaking)",
                    half_duplex,
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let mut cfg = this.snapshot.settings.tts.clone();
                    cfg.half_duplex = !half_duplex;
                    this.commit(SettingChange::Tts(cfg), cx);
                })),
            )
            .child(
                parts::row()
                    .child(
                        div()
                            .flex_1()
                            .min_w(parts::sz(220.0))
                            .child(Input::new(&self.fields.tts_test_text)),
                    )
                    .child(
                        parts::button_with(
                            "tts-test",
                            "Test voice",
                            Some(IconName::Play),
                            parts::ButtonVariant::Primary,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            let phrase = this.fields.tts_test_text.read(cx).value().trim().to_owned();
                            this.snapshot.tts_speaking = true;
                            if phrase.is_empty() {
                                this.emit(ShellCommand::TestVoice);
                            } else {
                                this.emit(ShellCommand::SpeakText(phrase));
                            }
                            cx.notify();
                        })),
                    )
                    .when(is_speaking, |row| {
                        row.child(
                            parts::button_with(
                                "tts-stop",
                                "Stop",
                                Some(IconName::Square),
                                parts::ButtonVariant::Danger,
                                tokens.danger,
                                &tokens,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.snapshot.tts_speaking = false;
                                this.emit(ShellCommand::StopSpeaking);
                                cx.notify();
                            })),
                        )
                    }),
            ),
        )
    }
}
