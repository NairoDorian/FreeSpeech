//! Workspace 3, Models & AI: the catalog, Multi-STT, post-processing with the local
//! llama-server, and the text-to-speech seam.

use fs_settings::{
    Accelerator, LlmPrompt, MULTI_STT_MAX_EXTRA_MODELS, MultiSttExtraModel,
    default_multi_stt_merge_prompt,
};
use fs_store::{ModelInfo, runs_on_cpu_only};
use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, FontWeight, InteractiveElement as _, IntoElement as _,
    ParentElement as _, StatefulInteractiveElement as _, Styled as _, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{LlamaRunState, ModelsTab, SettingChange, ShellCommand, TtsReadiness};
use super::status_bar::accelerator_label;
use crate::theme::{space, text_size};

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

/// Log lines of the local server the tab shows.
const LLAMA_TAIL: usize = 12;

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

/// Whether the model answers `query`, by name, id or description.
pub(super) fn model_matches(model: &ModelInfo, query: &str) -> bool {
    let needle = query.trim().to_lowercase();
    needle.is_empty()
        || [&model.name, &model.id, &model.description]
            .iter()
            .any(|field| field.to_lowercase().contains(&needle))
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
        let cards: Vec<Div> = self
            .snapshot
            .models
            .iter()
            .filter(|model| model_matches(model, &query))
            .enumerate()
            .map(|(index, model)| self.model_card(index, model, cx))
            .collect();
        let count = cards.len();
        parts::column()
            .child(
                div()
                    .debug_selector(|| "model-search".to_owned())
                    .w(px(320.0))
                    .child(Input::new(&self.fields.model_search)),
            )
            .child(parts::field("Backend", &tokens).children(backends))
            .child(parts::field("Unload when idle", &tokens).children(unloads))
            .children(cards)
            .when(count == 0, |column| {
                column.child(parts::note("No model matches", &tokens))
            })
    }

    fn model_card(&self, index: usize, model: &ModelInfo, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let id = model.id.clone();
        let is_selected = self.snapshot.settings.recognition.model == model.id;
        let progress = self.snapshot.downloads.get(&model.id).copied();
        let is_downloading = model.is_downloading || progress.is_some();
        let checksum = if self.snapshot.verified_models.contains(&model.id) {
            "SHA-256 verified"
        } else if model.is_downloaded {
            "SHA-256 not checked"
        } else {
            "SHA-256 checked after download"
        };
        let size = if model.size_mb >= 1024 {
            format!("{:.1} GB", f64::from(model.size_mb) / 1024.0)
        } else {
            format!("{} MB", model.size_mb)
        };
        let score = |label: &'static str, value: f32| {
            parts::row()
                .child(parts::note(label, &tokens))
                .child(parts::meter(value, tokens.accent, 90.0, &tokens))
        };
        let buttons = if is_downloading {
            let id = id.clone();
            parts::row()
                .child(parts::meter(
                    progress.unwrap_or(0.0),
                    tokens.accent,
                    200.0,
                    &tokens,
                ))
                .child(parts::note(
                    format!("{:.0}%", progress.unwrap_or(0.0) * 100.0),
                    &tokens,
                ))
                .child(
                    parts::button(
                        format!("model-cancel-{index}"),
                        "Cancel",
                        tokens.warning,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.snapshot.downloads.remove(&id);
                        this.emit(ShellCommand::CancelDownload(id.clone()));
                        cx.notify();
                    })),
                )
        } else if model.is_downloaded {
            let chosen = id.clone();
            let deleted = id.clone();
            parts::row()
                .child(
                    parts::button(
                        format!("model-use-{index}"),
                        if is_selected { "In use" } else { "Use" },
                        tokens.ok,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit(SettingChange::Model(chosen.clone()), cx);
                    })),
                )
                .child(
                    parts::button(
                        format!("model-delete-{index}"),
                        "Delete",
                        tokens.danger,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::DeleteModel(deleted.clone()));
                    })),
                )
        } else {
            let id = id.clone();
            parts::row().child(
                parts::button(
                    format!("model-download-{index}"),
                    "Download",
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
            .gap(px(space::S))
            .p(px(space::L))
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
                            .text_size(px(text_size::TITLE))
                            .font_weight(FontWeight::BOLD)
                            .child(model.name.clone()),
                    )
                    .child(parts::badge(size, tokens.dim, &tokens))
                    .when(model.is_recommended, |row| {
                        row.child(parts::badge("recommended", tokens.ok, &tokens))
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
            .child(buttons)
    }

    /* ───────────────────────── Multi-STT ───────────────────────── */

    /// Keeps a change of the Multi-STT settings.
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

    /// Removes slot `index`. One slot always stays.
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
                        .w(px(96.0))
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
                    parts::button(
                        format!("slot-remove-{index}"),
                        "Remove",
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
                parts::toggle("multi-enabled", "Multi-STT", enabled, &tokens).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.edit_multi_stt(cx, |multi| multi.enabled = !enabled);
                    }),
                ),
            )
            .child(
                parts::named_card("card-slots", "Model matrix", &tokens)
                    .child(parts::note(
                        format!("Model 1 (primary): {primary}   ${{output}}"),
                        &tokens,
                    ))
                    .children(slots)
                    .child(
                        parts::button("slot-add", "Add a model", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, cx| this.add_multi_stt_slot(cx))),
                    )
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
                parts::named_card("card-streaming", "Streaming first (experimental)", &tokens)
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
                    .child(Textarea::new(&self.fields.merge_prompt).h(px(140.0)))
                    .child(
                        parts::button("merge-save", "Save prompt", tokens.ok, &tokens)
                            .on_click(cx.listener(|this, _, _, cx| this.save_merge_prompt(cx))),
                    ),
            )
    }

    /* ───────────────────────── Post-process ───────────────────────── */

    /// Takes the typed model path and port of the local server.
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

    fn post_process_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let text = &self.snapshot.settings.text;
        let llama = &self.snapshot.settings.llama;
        let provider_id = text.post_process_provider_id.clone();
        let providers = text
            .post_process_providers
            .iter()
            .enumerate()
            .map(|(index, provider)| {
                let id = provider.id.clone();
                parts::chip(
                    format!("provider-{index}"),
                    format!("{} ({})", provider.label, provider.api_format),
                    provider_id.as_ref() == Some(&provider.id),
                    &tokens,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.commit(SettingChange::PostProcessProvider(id.clone()), cx);
                }))
            });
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
        // Only whether a key is stored is shown, never the key.
        let has_key = provider_id
            .as_ref()
            .and_then(|id| text.post_process_api_keys.get(id))
            .is_some_and(|key| !key.is_empty());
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
            .skip(status.log_tail.len().saturating_sub(LLAMA_TAIL))
            .map(|line| parts::note(fs_core::redact_secrets(line), &tokens));
        let on_demand = llama.start_on_demand;
        let stop_on_exit = llama.stop_on_exit;
        parts::column()
            .child(
                parts::named_card("card-provider", "Post-processing provider", &tokens)
                    .child(parts::row().children(providers))
                    .child(parts::note(
                        if has_key {
                            "An API key is stored for this provider"
                        } else {
                            "No API key stored for this provider"
                        },
                        &tokens,
                    )),
            )
            .child(
                parts::named_card("card-prompts", "Prompts", &tokens)
                    .child(parts::row().children(prompts))
                    .child(
                        parts::button("prompt-add", "New prompt", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, cx| this.add_prompt(cx))),
                    ),
            )
            .child(
                parts::named_card("card-validator", "Anti-hallucination validator", &tokens).child(
                    parts::note(
                        format!(
                            "Active · {} replies refused this session",
                            status.validator_rejections
                        ),
                        &tokens,
                    ),
                ),
            )
            .child(
                parts::named_card("card-llama", "Local llama-server", &tokens)
                    .child(
                        parts::row()
                            .child(parts::badge(state, tone, &tokens))
                            .child(
                                parts::button(
                                    "llama-run",
                                    if is_up { "Stop" } else { "Start" },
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
                    )
                    .child(
                        parts::field("Model", &tokens).child(
                            div()
                                .w(px(360.0))
                                .child(Input::new(&self.fields.llama_model)),
                        ),
                    )
                    .child(
                        parts::field("Port", &tokens).child(
                            div()
                                .w(px(100.0))
                                .child(Input::new(&self.fields.llama_port)),
                        ),
                    )
                    .child(self.dials.ladder(Dial::LlamaTemperature))
                    .child(
                        parts::row()
                            .child(
                                parts::toggle(
                                    "llama-on-demand",
                                    "Start on demand",
                                    on_demand,
                                    &tokens,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        let mut llama = this.snapshot.settings.llama.clone();
                                        llama.start_on_demand = !on_demand;
                                        this.commit(SettingChange::Llama(llama), cx);
                                    },
                                )),
                            )
                            .child(
                                parts::toggle(
                                    "llama-stop-on-exit",
                                    "Stop on exit",
                                    stop_on_exit,
                                    &tokens,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        let mut llama = this.snapshot.settings.llama.clone();
                                        llama.stop_on_exit = !stop_on_exit;
                                        this.commit(SettingChange::Llama(llama), cx);
                                    },
                                )),
                            ),
                    )
                    .child(
                        div()
                            .debug_selector(|| "llama-log".to_owned())
                            .flex()
                            .flex_col()
                            .font_family(self.faces.mono.clone())
                            .children(tail),
                    ),
            )
    }

    fn add_prompt(&mut self, cx: &mut Context<Self>) {
        let mut prompts = self.snapshot.settings.text.post_process_prompts.clone();
        let number = (1..)
            .find(|number| {
                let id = format!("prompt_{number}");
                prompts.iter().all(|prompt| prompt.id != id)
            })
            .unwrap_or(1);
        prompts.push(LlmPrompt {
            id: format!("prompt_{number}"),
            name: format!("Prompt {number}"),
            prompt: "Clean up this transcript:\n${output}".to_owned(),
        });
        self.commit(SettingChange::Prompts(prompts), cx);
    }

    /* ───────────────────────── Voice ───────────────────────── */

    fn voice_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let tts = &self.snapshot.tts;
        let (label, tone) = match tts.readiness {
            TtsReadiness::NotInstalled => ("not installed", tokens.dim),
            TtsReadiness::Loading => ("loading", tokens.warning),
            TtsReadiness::Ready => ("ready", tokens.ok),
            TtsReadiness::Failed => ("failed", tokens.danger),
        };
        let voices = tts.voices.iter().enumerate().map(|(index, voice)| {
            let name = voice.clone();
            let is_on = tts.selected_voice.as_ref() == Some(voice);
            parts::chip(format!("voice-{index}"), voice.clone(), is_on, &tokens).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.snapshot.tts.selected_voice = Some(name.clone());
                    this.emit(ShellCommand::SelectVoice(name.clone()));
                    cx.notify();
                }),
            )
        });
        parts::column().child(
            parts::named_card("card-tts", "Voice runtime (audiocpp)", &tokens)
                .child(parts::badge(label, tone, &tokens))
                .child(parts::note(tts.detail.clone(), &tokens))
                .child(parts::field("Voice", &tokens).children(voices))
                .when(tts.voices.is_empty(), |card| {
                    card.child(parts::note(
                        "Voices appear once the runtime is ready",
                        &tokens,
                    ))
                }),
        )
    }
}
