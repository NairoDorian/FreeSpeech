//! Workspace 2, Transcribe: history, the file queue, Live Mode and the Recall vault.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::PathBuf;

use fs_core::SecretText;
use fs_settings::{
    FileTranscriptionMode, HistoryRetention, LiveTranscriptGranularity, TranscriptOutputFormat,
};
use fs_store::{HistoryEntry, MIN_PASSPHRASE_LEN, MultiSttCandidate};
use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, ExternalPaths, FontWeight, HighlightStyle, InteractiveElement as _,
    IntoElement as _, ParentElement as _, Rgba, StatefulInteractiveElement as _, Styled as _,
    StyledText, UnderlineStyle, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{
    FileJob, FileJobStatus, SettingChange, ShellCommand, TranscribeTab, format_duration,
};
use crate::stream_reveal::{DEFAULT_DOUBT_THRESHOLD, classify_tokens, doubt_ranges};
use crate::theme::{ThemeTokens, space, text_size};

/// Most history entries laid out at once; a search narrows to the rest.
const LISTED_ENTRIES: usize = 50;

const RETENTIONS: [(HistoryRetention, u32, &str, &str); 6] = [
    (HistoryRetention::Never, 0, "Forever", "keep-never"),
    (HistoryRetention::Days3, 3, "3 days", "keep-3d"),
    (HistoryRetention::Weeks2, 14, "2 weeks", "keep-2w"),
    (HistoryRetention::Months1, 30, "1 month", "keep-1m"),
    (HistoryRetention::Months3, 90, "90 days", "keep-90d"),
    (
        HistoryRetention::PreserveLimit,
        90,
        "By count",
        "keep-count",
    ),
];

const FILE_MODES: [(FileTranscriptionMode, &str, &str); 4] = [
    (FileTranscriptionMode::Simple, "Single model", "mode-single"),
    (
        FileTranscriptionMode::PostProcess,
        "Post-process",
        "mode-post",
    ),
    (FileTranscriptionMode::MultiStt, "Multi-STT", "mode-multi"),
    (
        FileTranscriptionMode::MultiSttPostProcess,
        "Multi-STT + post",
        "mode-multi-post",
    ),
];

/// The byte ranges of `candidate`'s words that `reference` does not have.
pub(super) fn differing_words(reference: &str, candidate: &str) -> Vec<Range<usize>> {
    fn key(word: &str) -> String {
        word.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    }
    let known: BTreeSet<String> = reference.split_whitespace().map(key).collect();
    candidate
        .split_whitespace()
        .filter(|word| !known.contains(&key(word)))
        .map(|word| {
            // `split_whitespace` yields slices of `candidate`, so the offset is theirs.
            let start = word.as_ptr() as usize - candidate.as_ptr() as usize;
            start..start + word.len()
        })
        .collect()
}

fn marked_text(text: &str, ranges: Vec<Range<usize>>, tone: Rgba) -> StyledText {
    let style = HighlightStyle {
        color: Some(tone.into()),
        underline: Some(UnderlineStyle {
            thickness: px(1.0),
            color: Some(tone.into()),
            wavy: false,
        }),
        ..HighlightStyle::default()
    };
    StyledText::new(text.to_owned())
        .with_highlights(ranges.into_iter().map(move |range| (range, style)))
}

fn when_text(timestamp: f64) -> String {
    chrono::DateTime::from_timestamp(timestamp as i64, 0).map_or_else(
        || "—".to_owned(),
        |time| {
            time.with_timezone(&chrono::Local)
                .format("%Y-%m-%d %H:%M")
                .to_string()
        },
    )
}

fn job_label(status: &FileJobStatus) -> String {
    match status {
        FileJobStatus::Queued => "queued".to_owned(),
        FileJobStatus::Running => "running".to_owned(),
        FileJobStatus::Done => "done".to_owned(),
        FileJobStatus::Cancelled => "cancelled".to_owned(),
        FileJobStatus::Failed(reason) => format!("failed: {reason}"),
    }
}

/// One line of a Markdown preview: headings, list items and text.
fn preview_line(line: &str, tokens: &ThemeTokens) -> Div {
    let heading = line.trim_start_matches('#');
    if heading.len() < line.len() {
        return div()
            .text_size(px(text_size::TITLE))
            .font_weight(FontWeight::BOLD)
            .child(heading.trim().to_owned());
    }
    if let Some(item) = line
        .trim_start()
        .strip_prefix("- ")
        .or_else(|| line.trim_start().strip_prefix("* "))
    {
        return parts::text(format!("• {item}"), tokens).pl(px(space::L));
    }
    if line.trim().is_empty() {
        return div().h(px(space::M));
    }
    parts::text(line.to_owned(), tokens)
}

impl UltimateShellView {
    pub(super) fn render_transcribe(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let tabs = TranscribeTab::ALL.iter().map(|tab| {
            let tab = *tab;
            parts::chip(
                tab.selector(),
                tab.label(),
                tab == self.transcribe_tab,
                &tokens,
            )
            .on_click(cx.listener(move |this, _, window, cx| this.show_transcribe(tab, window, cx)))
        });
        let body: AnyElement = match self.transcribe_tab {
            TranscribeTab::History => self.history_tab(cx).into_any_element(),
            TranscribeTab::Files => self.files_tab(cx).into_any_element(),
            TranscribeTab::Live => self.live_tab(cx).into_any_element(),
            TranscribeTab::Recall => self.recall_tab(cx).into_any_element(),
        };
        parts::column()
            .child(parts::row().children(tabs))
            .child(body)
    }

    /* ───────────────────────── History ───────────────────────── */

    fn history_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let query = self.fields.history_search.read(cx).value();
        let found = self.snapshot.history_matching(&query);
        let count = found.len();
        let settings = &self.snapshot.settings.app;
        let retention = settings.history_retention;
        let keeps = RETENTIONS
            .into_iter()
            .map(|(choice, days, label, selector)| {
                let is_on = match retention {
                    HistoryRetention::Days(_) => false,
                    _ => choice == retention,
                };
                parts::chip(selector, label, is_on, &tokens).on_click(cx.listener(
                    move |this, _, _, cx| {
                        let days = if days == 0 {
                            this.snapshot.settings.app.history_retention_days
                        } else {
                            days
                        };
                        this.commit(
                            SettingChange::HistoryRetention {
                                retention: choice,
                                days,
                            },
                            cx,
                        );
                        this.dials.sync(&this.snapshot, cx);
                    },
                ))
            });
        let entries: Vec<Div> = found
            .into_iter()
            .take(LISTED_ENTRIES)
            .enumerate()
            .map(|(index, entry)| self.history_card(index, entry, cx))
            .collect();
        parts::column()
            .child(
                parts::row()
                    .child(
                        div()
                            .debug_selector(|| "history-search".to_owned())
                            .w(px(360.0))
                            .child(Input::new(&self.fields.history_search)),
                    )
                    .child(parts::note(format!("{count} transcripts"), &tokens)),
            )
            .child(parts::field("Keep history", &tokens).children(keeps))
            .child(self.dials.ladder(Dial::RetentionDays))
            .children(entries)
            .when(count == 0, |column| {
                column.child(parts::note("No transcripts", &tokens))
            })
    }

    fn history_card(&self, index: usize, entry: &HistoryEntry, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let id = entry.id;
        let doubts = self
            .snapshot
            .history_tokens
            .get(&id)
            .map(|words| {
                doubt_ranges(&classify_tokens(
                    &entry.transcription_text,
                    words,
                    DEFAULT_DOUBT_THRESHOLD,
                ))
            })
            .unwrap_or_default();
        let badges = entry.latency_receipt.map(|receipt| {
            parts::row()
                .child(parts::badge(
                    format!("STT {} ms", receipt.transcribe_ms),
                    tokens.accent,
                    &tokens,
                ))
                .child(parts::badge(
                    format!("total {} ms", receipt.total_end_to_end_ms()),
                    tokens.dim,
                    &tokens,
                ))
                .child(parts::badge(
                    format!("{:.0} WPM", receipt.wpm),
                    tokens.dim,
                    &tokens,
                ))
        });
        let candidates = entry.multi_stt_candidates.as_deref().unwrap_or_default();
        let is_expanded = self.expanded_history.contains(&id);
        let action = |name: &str, label: &'static str, tone: Rgba| {
            parts::button(format!("history-{name}-{index}"), label, tone, &tokens)
        };
        let reference = entry
            .post_processed_text
            .clone()
            .unwrap_or_else(|| entry.transcription_text.clone());

        parts::card(
            format!(
                "{}  ·  {}",
                when_text(entry.timestamp),
                entry.model_id.as_deref().unwrap_or("unknown model")
            ),
            &tokens,
        )
        .debug_selector(move || format!("history-entry-{index}"))
        .child(div().text_size(px(text_size::BODY)).child(marked_text(
            &entry.transcription_text,
            doubts,
            tokens.warning,
        )))
        .children(
            entry
                .post_processed_text
                .clone()
                .map(|text| parts::note(text, &tokens)),
        )
        .children(badges)
        .child(
            parts::row()
                .child(action("copy", "Copy", tokens.accent).on_click(
                    cx.listener(move |this, _, _, _| this.emit(ShellCommand::CopyHistory(id))),
                ))
                .child(action("repaste", "Re-paste", tokens.accent).on_click(
                    cx.listener(move |this, _, _, _| this.emit(ShellCommand::RepasteHistory(id))),
                ))
                .child(
                    action("recall", "Save to Recall", tokens.accent).on_click(cx.listener(
                        move |this, _, _, _| this.emit(ShellCommand::SaveHistoryToRecall(id)),
                    )),
                )
                .child(
                    action(
                        "save",
                        if entry.saved { "Unstar" } else { "Star" },
                        tokens.accent,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(entry) = this
                            .snapshot
                            .history
                            .iter_mut()
                            .find(|entry| entry.id == id)
                        {
                            entry.saved = !entry.saved;
                        }
                        this.emit(ShellCommand::ToggleHistorySaved(id));
                        cx.notify();
                    })),
                )
                .child(
                    action("delete", "Delete", tokens.danger).on_click(cx.listener(
                        move |this, _, _, cx| {
                            this.snapshot.history.retain(|entry| entry.id != id);
                            this.emit(ShellCommand::DeleteHistory(id));
                            cx.notify();
                        },
                    )),
                )
                .when(!candidates.is_empty(), |row| {
                    row.child(action("candidates", "Candidates", tokens.accent).on_click(
                        cx.listener(move |this, _, _, cx| this.toggle_candidates(id, cx)),
                    ))
                }),
        )
        .when(is_expanded, |card| {
            card.children(
                candidates
                    .iter()
                    .map(|candidate| self.candidate_row(&reference, candidate)),
            )
        })
    }

    fn candidate_row(&self, reference: &str, candidate: &MultiSttCandidate) -> Div {
        let tokens = self.tokens;
        let latency = candidate
            .latency_ms
            .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.0} ms"));
        let heading = format!(
            "{}{}  ·  {latency}",
            if candidate.selected { "● " } else { "" },
            candidate.model_id
        );
        let body = match &candidate.error {
            Some(error) => div()
                .text_color(tokens.danger)
                .child(error.clone())
                .into_any_element(),
            None => marked_text(
                &candidate.text,
                differing_words(reference, &candidate.text),
                tokens.accent,
            )
            .into_any_element(),
        };
        parts::column()
            .gap(px(space::XS))
            .border_l_2()
            .border_color(tokens.hairline)
            .pl(px(space::M))
            .child(parts::note(heading, &tokens))
            .child(body)
    }

    pub(super) fn toggle_candidates(&mut self, id: i32, cx: &mut Context<Self>) {
        if !self.expanded_history.remove(&id) {
            self.expanded_history.insert(id);
        }
        cx.notify();
    }

    /* ───────────────────────── Files ───────────────────────── */

    /// Adds `paths` to the queue, once each.
    pub fn queue_files(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        let mut added = Vec::new();
        for path in paths {
            if !self.snapshot.file_queue.iter().any(|job| &job.path == path) {
                self.snapshot.file_queue.push(FileJob::queued(path.clone()));
                added.push(path.clone());
            }
        }
        if !added.is_empty() {
            self.emit(ShellCommand::QueueFiles(added));
        }
        cx.notify();
    }

    fn files_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let files = &self.snapshot.settings.file_transcription;
        let mode = files.mode;
        let format = files.output_format;
        let overwrite = files.overwrite_existing;
        let subfolders = files.include_subfolders;
        let keep = files.save_to_history;
        let modes = FILE_MODES.into_iter().map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == mode, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut files = this.snapshot.settings.file_transcription.clone();
                    files.mode = choice;
                    this.commit(SettingChange::FileTranscription(files), cx);
                },
            ))
        });
        let formats = [
            (TranscriptOutputFormat::Txt, ".txt", "format-txt"),
            (TranscriptOutputFormat::Md, ".md", "format-md"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == format, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut files = this.snapshot.settings.file_transcription.clone();
                    files.output_format = choice;
                    this.commit(SettingChange::FileTranscription(files), cx);
                },
            ))
        });
        let jobs = self
            .snapshot
            .file_queue
            .iter()
            .enumerate()
            .map(|(index, job)| {
                let path = job.path.clone();
                let name = job.path.file_name().map_or_else(
                    || job.path.display().to_string(),
                    |name| name.to_string_lossy().into_owned(),
                );
                let tone = match job.status {
                    FileJobStatus::Failed(_) => tokens.danger,
                    FileJobStatus::Done => tokens.ok,
                    _ => tokens.accent,
                };
                parts::row()
                    .debug_selector(move || format!("file-job-{index}"))
                    .child(
                        div()
                            .w(px(260.0))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(parts::text(name, &tokens)),
                    )
                    .child(parts::meter(job.progress, tone, 160.0, &tokens))
                    .child(parts::note(job_label(&job.status), &tokens))
                    .child(
                        parts::button(
                            format!("file-remove-{index}"),
                            "Remove",
                            tokens.danger,
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.snapshot.file_queue.retain(|job| job.path != path);
                            this.emit(ShellCommand::RemoveQueuedFile(path.clone()));
                            cx.notify();
                        })),
                    )
            });
        let is_running = self.snapshot.is_file_job_running;
        parts::column()
            .child(
                div()
                    .debug_selector(|| "file-drop".to_owned())
                    .flex()
                    .flex_row()
                    .justify_center()
                    .items_center()
                    .h(px(72.0))
                    .border_1()
                    .border_dashed()
                    .border_color(tokens.hairline)
                    .drag_over::<ExternalPaths>(move |style, _, _, _| {
                        style.border_color(tokens.accent)
                    })
                    .on_drop(cx.listener(|this, dropped: &ExternalPaths, _, cx| {
                        this.queue_files(dropped.paths(), cx);
                    }))
                    .child(parts::note(
                        "Drop audio files or folders here (WAV, MP3, M4A, FLAC, OGG, Opus, WebM)",
                        &tokens,
                    )),
            )
            .child(parts::field("Mode", &tokens).children(modes))
            .child(parts::field("Write", &tokens).children(formats))
            .child(
                parts::row()
                    .child(
                        parts::toggle("files-overwrite", "Overwrite", overwrite, &tokens).on_click(
                            cx.listener(move |this, _, _, cx| {
                                let mut files = this.snapshot.settings.file_transcription.clone();
                                files.overwrite_existing = !overwrite;
                                this.commit(SettingChange::FileTranscription(files), cx);
                            }),
                        ),
                    )
                    .child(
                        parts::toggle("files-subfolders", "Subfolders", subfolders, &tokens)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let mut files = this.snapshot.settings.file_transcription.clone();
                                files.include_subfolders = !subfolders;
                                this.commit(SettingChange::FileTranscription(files), cx);
                            })),
                    )
                    .child(
                        parts::toggle("files-history", "Save to history", keep, &tokens).on_click(
                            cx.listener(move |this, _, _, cx| {
                                let mut files = this.snapshot.settings.file_transcription.clone();
                                files.save_to_history = !keep;
                                this.commit(SettingChange::FileTranscription(files), cx);
                            }),
                        ),
                    ),
            )
            .child(self.dials.ladder(Dial::SegmentMinutes))
            .child(
                parts::row()
                    .child(
                        parts::button("files-pick", "Pick files…", tokens.accent, &tokens)
                            .on_click(
                                cx.listener(|this, _, _, _| this.emit(ShellCommand::PickFiles)),
                            ),
                    )
                    .child(
                        parts::button(
                            "files-run",
                            if is_running { "Cancel" } else { "Transcribe" },
                            if is_running { tokens.danger } else { tokens.ok },
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, _| {
                            this.emit(if is_running {
                                ShellCommand::CancelFileQueue
                            } else {
                                ShellCommand::StartFileQueue
                            });
                        })),
                    )
                    .child(
                        parts::button("files-clear", "Clear", tokens.warning, &tokens).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.snapshot.file_queue.clear();
                                this.emit(ShellCommand::ClearFileQueue);
                                cx.notify();
                            }),
                        ),
                    )
                    .child(
                        parts::button("files-export", "Batch export", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::ExportTranscripts);
                            })),
                    ),
            )
            .children(jobs)
    }

    /* ───────────────────────── Live Mode ───────────────────────── */

    fn live_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let live = &self.snapshot.live;
        let settings = &self.snapshot.settings.live_mode;
        let is_active = live.is_active;
        let save_audio = settings.save_audio;
        let on_silence = settings.prefer_silence_boundary;
        let format = settings.transcript_format;
        let granularity = settings.granularity;
        let can_stream = self
            .snapshot
            .models
            .iter()
            .find(|model| model.id == self.snapshot.settings.recognition.model)
            .is_none_or(|model| model.supports_streaming);
        let formats = [
            (TranscriptOutputFormat::Txt, ".txt", "live-txt"),
            (TranscriptOutputFormat::Md, ".md", "live-md"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == format, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut live = this.snapshot.settings.live_mode.clone();
                    live.transcript_format = choice;
                    this.commit(SettingChange::LiveMode(live), cx);
                },
            ))
        });
        let granularities = [
            (
                LiveTranscriptGranularity::Character,
                "Character",
                "live-char",
            ),
            (LiveTranscriptGranularity::Word, "Word", "live-word"),
        ]
        .into_iter()
        .map(|(choice, label, selector)| {
            parts::chip(selector, label, choice == granularity, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    let mut live = this.snapshot.settings.live_mode.clone();
                    live.granularity = choice;
                    this.commit(SettingChange::LiveMode(live), cx);
                },
            ))
        });
        let segments = live
            .segments
            .iter()
            .map(|segment| parts::text(segment.clone(), &tokens));
        parts::column()
            .child(
                parts::row()
                    .child(
                        parts::button(
                            "live-run",
                            if is_active {
                                "Stop session"
                            } else {
                                "Start session"
                            },
                            if is_active { tokens.danger } else { tokens.ok },
                            &tokens,
                        )
                        .on_click(cx.listener(move |this, _, _, _| {
                            this.emit(if is_active {
                                ShellCommand::StopLiveMode
                            } else {
                                ShellCommand::StartLiveMode
                            });
                        })),
                    )
                    .child(parts::text(format_duration(live.elapsed_ms), &tokens))
                    .child(parts::note(format!("chunk {}", live.chunk_index), &tokens))
                    .child(parts::note(live.folder.clone(), &tokens))
                    .child(
                        parts::button("live-export", "Export", tokens.accent, &tokens).on_click(
                            cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::ExportLiveSession);
                            }),
                        ),
                    ),
            )
            .when(!can_stream, |column| {
                column.child(
                    parts::note("The selected model cannot stream", &tokens)
                        .text_color(tokens.warning),
                )
            })
            .child(self.dials.ladder(Dial::LiveChunkMinutes))
            .child(parts::field("Transcript", &tokens).children(formats))
            .child(parts::field("Update by", &tokens).children(granularities))
            .child(
                parts::row()
                    .child(
                        parts::toggle("live-audio", "Save audio", save_audio, &tokens).on_click(
                            cx.listener(move |this, _, _, cx| {
                                let mut live = this.snapshot.settings.live_mode.clone();
                                live.save_audio = !save_audio;
                                this.commit(SettingChange::LiveMode(live), cx);
                            }),
                        ),
                    )
                    .child(
                        parts::toggle("live-silence", "Cut chunks on a pause", on_silence, &tokens)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let mut live = this.snapshot.settings.live_mode.clone();
                                live.prefer_silence_boundary = !on_silence;
                                this.commit(SettingChange::LiveMode(live), cx);
                            })),
                    ),
            )
            .child(
                parts::named_card("live-transcript", "Transcript", &tokens)
                    .children(segments)
                    .when(!live.tentative.is_empty(), |card| {
                        card.child(parts::note(live.tentative.clone(), &tokens))
                    }),
            )
    }

    /* ───────────────────────── Recall ───────────────────────── */

    /// Sends the typed passphrase to unlock the vault and forgets it.
    pub(super) fn unlock_recall(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.snapshot.recall.is_locked() {
            return;
        }
        if let Some(secret) = self.take_passphrase(window, cx) {
            self.emit(ShellCommand::UnlockRecall(secret));
        }
    }

    pub(super) fn encrypt_recall(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.fields.passphrase.read(cx).value();
        if typed.chars().count() < MIN_PASSPHRASE_LEN {
            return;
        }
        if let Some(secret) = self.take_passphrase(window, cx) {
            self.emit(ShellCommand::EncryptRecall(secret));
        }
    }

    fn take_passphrase(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<SecretText> {
        let typed = self.fields.passphrase.read(cx).value();
        if typed.is_empty() {
            return None;
        }
        self.fields
            .passphrase
            .update(cx, |state, cx| state.set_value("", window, cx));
        Some(SecretText::new(typed.to_string()))
    }

    fn save_note(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self
            .snapshot
            .recall
            .open
            .as_ref()
            .map(|note| note.id.clone())
        else {
            return;
        };
        let body = self.fields.note_body.read(cx).value().to_string();
        if let Some(open) = self.snapshot.recall.open.as_mut() {
            open.body.clone_from(&body);
        }
        self.emit(ShellCommand::SaveNote { id, body });
        cx.notify();
    }

    fn recall_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let recall = &self.snapshot.recall;
        if recall.is_locked() {
            return parts::named_card("recall-locked", "The vault is locked", &tokens)
                .child(
                    parts::row()
                        .child(
                            div()
                                .debug_selector(|| "recall-passphrase".to_owned())
                                .w(px(280.0))
                                .child(Input::new(&self.fields.passphrase)),
                        )
                        .child(
                            parts::button("recall-unlock", "Unlock", tokens.accent, &tokens)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.unlock_recall(window, cx);
                                })),
                        ),
                )
                .children(
                    recall
                        .unlock_error
                        .clone()
                        .map(|error| parts::note(error, &tokens).text_color(tokens.danger)),
                );
        }

        let tags: BTreeSet<&str> = recall
            .notes
            .iter()
            .flat_map(|note| note.tags.iter().map(String::as_str))
            .collect();
        let tag_chips = tags.into_iter().enumerate().map(|(index, tag)| {
            let is_on = self.recall_tag.as_deref() == Some(tag);
            let tag = tag.to_owned();
            parts::chip(format!("tag-{index}"), tag.clone(), is_on, &tokens).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.recall_tag = (this.recall_tag.as_ref() != Some(&tag)).then(|| tag.clone());
                    cx.notify();
                },
            ))
        });
        let open_id = recall.open.as_ref().map(|note| note.id.clone());
        let notes = recall
            .notes
            .iter()
            .filter(|note| {
                self.recall_tag
                    .as_ref()
                    .is_none_or(|tag| note.tags.contains(tag))
            })
            .enumerate()
            .map(|(index, note)| {
                let id = note.id.clone();
                let title = if note.title.is_empty() {
                    note.id.clone()
                } else {
                    note.title.clone()
                };
                let is_on = open_id.as_deref() == Some(note.id.as_str());
                parts::chip(format!("note-{index}"), title, is_on, &tokens).on_click(
                    cx.listener(move |this, _, _, _| this.emit(ShellCommand::OpenNote(id.clone()))),
                )
            });
        let encryption = if recall.encryption.enabled {
            parts::row().child(
                parts::button("recall-lock", "Lock", tokens.warning, &tokens)
                    .on_click(cx.listener(|this, _, _, _| this.emit(ShellCommand::LockRecall))),
            )
        } else {
            parts::row()
                .child(
                    div()
                        .debug_selector(|| "recall-passphrase".to_owned())
                        .w(px(280.0))
                        .child(Input::new(&self.fields.passphrase)),
                )
                .child(
                    parts::button("recall-encrypt", "Encrypt vault", tokens.warning, &tokens)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.encrypt_recall(window, cx);
                        })),
                )
                .child(parts::note(
                    format!("At least {MIN_PASSPHRASE_LEN} characters; no plaintext is kept"),
                    &tokens,
                ))
        };
        let is_preview = self.is_note_preview;
        let editor = recall.open.as_ref().map(|note| {
            let id = note.id.clone();
            let body = self.fields.note_body.read(cx).value();
            parts::named_card("recall-editor", note.id.clone(), &tokens)
                .child(
                    parts::row()
                        .child(
                            parts::chip("note-edit", "Edit", !is_preview, &tokens).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.is_note_preview = false;
                                    cx.notify();
                                }),
                            ),
                        )
                        .child(
                            parts::chip("note-preview", "Preview", is_preview, &tokens).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.is_note_preview = true;
                                    cx.notify();
                                }),
                            ),
                        )
                        .child(
                            parts::button("note-save", "Save", tokens.ok, &tokens)
                                .on_click(cx.listener(|this, _, _, cx| this.save_note(cx))),
                        )
                        .child(
                            parts::button("note-delete", "Delete", tokens.danger, &tokens)
                                .on_click(cx.listener(move |this, _, _, _| {
                                    this.emit(ShellCommand::DeleteNote(id.clone()));
                                })),
                        ),
                )
                .when(!is_preview, |card| {
                    card.child(Textarea::new(&self.fields.note_body).h(px(200.0)))
                })
                .when(is_preview, |card| {
                    card.child(
                        div()
                            .debug_selector(|| "note-rendered".to_owned())
                            .flex()
                            .flex_col()
                            .children(body.lines().map(|line| preview_line(line, &tokens))),
                    )
                })
        });
        parts::column()
            .child(
                parts::row()
                    .child(
                        parts::button("note-new", "New note", tokens.accent, &tokens).on_click(
                            cx.listener(|this, _, _, _| this.emit(ShellCommand::NewNote)),
                        ),
                    )
                    .child(
                        parts::button("recall-export", "Export vault", tokens.accent, &tokens)
                            .on_click(cx.listener(|this, _, _, _| {
                                this.emit(ShellCommand::ExportRecall);
                            })),
                    ),
            )
            .child(encryption)
            .child(parts::row().children(tag_chips))
            .child(parts::row().children(notes))
            .children(editor)
    }
}
