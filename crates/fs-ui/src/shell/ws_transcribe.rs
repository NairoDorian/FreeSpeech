//! Workspace 2, Transcribe: history with inline AudioPlayer & undo, file queue,
//! Live Mode streaming view, and the Recall vault with passphrase confirmation.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::PathBuf;

use fs_core::SecretText;
use fs_settings::{
    FileTranscriptionMode, HistoryRetention, LiveTranscriptGranularity, TranscriptOutputFormat,
};
use fs_store::{HistoryEntry, MIN_PASSPHRASE_LEN, MultiSttCandidate};
use gpui_kit::component::IconName;
use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::component::notification::Notification;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, Div, ExternalPaths, FontWeight, HighlightStyle, InteractiveElement as _,
    IntoElement as _, ParentElement as _, Rgba, SharedString, StatefulInteractiveElement as _,
    Styled as _, StyledText, UnderlineStyle, Window, div, px,
};

use super::UltimateShellView;
use super::controls::Dial;
use super::parts;
use super::state::{
    FileJob, FileJobStatus, SettingChange, ShellCommand, TranscribeTab, format_duration, parse_list,
};
use crate::stream_reveal::{DEFAULT_DOUBT_THRESHOLD, classify_tokens, doubt_ranges};
use crate::theme::ThemeTokens;

/// Most history entries laid out at once; a search narrows to the rest.
const LISTED_ENTRIES: usize = 50;
/// Clickable scrubber segments in the inline History AudioPlayer.
const SCRUBBER_STEPS: usize = 20;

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
            .text_size(parts::sz(parts::type_px::CARD_TITLE))
            .font_weight(FontWeight::BOLD)
            .text_color(tokens.text)
            .child(heading.trim().to_owned());
    }
    if let Some(item) = line
        .trim_start()
        .strip_prefix("- ")
        .or_else(|| line.trim_start().strip_prefix("* "))
    {
        return parts::text(format!("• {item}"), tokens).pl(parts::sz(10.0));
    }
    if line.trim().is_empty() {
        return div().h(parts::sz(6.0));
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
        let undo_banner = self.last_deleted_history.as_ref().map(|deleted| {
            let id = deleted.id;
            div()
                .debug_selector(|| "history-undo-banner".to_owned())
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(parts::sz(8.0))
                .px(parts::sz(12.0))
                .py(parts::sz(8.0))
                .bg(tokens.warning.alpha(0.10))
                .border_1()
                .border_color(tokens.warning.alpha(0.55))
                .rounded(px(tokens.radius))
                .child(parts::note(
                    format!("Deleted \"{}\"", deleted.title),
                    &tokens,
                ))
                .child(
                    parts::row()
                        .child(
                            parts::button_with(
                                "history-undo",
                                "Undo",
                                Some(IconName::Undo2),
                                parts::ButtonVariant::Default,
                                tokens.warning,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    if let Some(restored) = this.last_deleted_history.take() {
                                        this.snapshot.history.insert(0, restored);
                                    }
                                    this.emit(ShellCommand::UndoDeleteHistory(id));
                                    cx.notify();
                                },
                            )),
                        )
                        .child(
                            parts::icon_button(
                                "history-undo-dismiss",
                                IconName::Close,
                                tokens.dim,
                                "Dismiss",
                                &tokens,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.last_deleted_history = None;
                                cx.notify();
                            })),
                        ),
                )
        });
        let entries: Vec<Div> = found
            .into_iter()
            .take(LISTED_ENTRIES)
            .enumerate()
            .map(|(index, entry)| self.history_card(index, entry, cx))
            .collect();
        parts::column()
            .children(undo_banner)
            .child(
                parts::row()
                    .child(
                        div()
                            .debug_selector(|| "history-search".to_owned())
                            .w(parts::sz(360.0))
                            .child(Input::new(&self.fields.history_search)),
                    )
                    .child(parts::mono_text(
                        format!("{count} transcripts"),
                        &self.faces.mono,
                        parts::type_px::LABEL,
                        tokens.dim,
                    )),
            )
            .child(parts::field("Keep history", &tokens).children(keeps))
            .child(self.dials.ladder(Dial::RetentionDays))
            .children(entries)
            .when(count == 0, |column| {
                column.child(parts::empty_state(
                    IconName::Inbox,
                    "No transcripts match this filter yet.",
                    None,
                    &tokens,
                ))
            })
    }

    fn history_audio_player(
        &self,
        index: usize,
        id: i32,
        fallback_duration_ms: u64,
        cx: &Context<Self>,
    ) -> Div {
        let tokens = self.tokens;
        let pb = &self.snapshot.playback;
        let is_this = pb.entry_id == Some(id);
        let is_playing = is_this && pb.is_playing && !pb.is_paused;
        let duration_ms = if is_this && pb.duration_ms > 0 {
            pb.duration_ms
        } else {
            fallback_duration_ms
        };
        let position_ms = if is_this { pb.position_ms } else { 0 };
        let fraction = if duration_ms > 0 {
            (position_ms as f64 / duration_ms as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let active_steps = (fraction * SCRUBBER_STEPS as f32).round() as usize;
        let scrubber_segments = (0..SCRUBBER_STEPS).map(|step| {
            let filled = step < active_steps;
            let seek_ms = if duration_ms > 0 {
                ((step as u64 + 1) * duration_ms) / SCRUBBER_STEPS as u64
            } else {
                0
            };
            div()
                .id(SharedString::from(format!("history-scrub-{index}-{step}")))
                .flex_1()
                .h_full()
                .bg(if filled {
                    tokens.accent
                } else {
                    tokens.hairline.alpha(0.45)
                })
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.snapshot.playback.entry_id = Some(id);
                    this.snapshot.playback.position_ms = seek_ms;
                    this.snapshot.playback.duration_ms = duration_ms;
                    this.emit(ShellCommand::SeekHistoryAudio {
                        id,
                        position_ms: seek_ms,
                    });
                    cx.notify();
                }))
        });

        let play_btn = parts::button_with(
            format!("history-play-{index}"),
            if is_playing { "Pause" } else { "Play" },
            Some(if is_playing {
                IconName::Pause
            } else {
                IconName::Play
            }),
            if is_playing {
                parts::ButtonVariant::Primary
            } else {
                parts::ButtonVariant::Default
            },
            tokens.accent,
            &tokens,
        )
        .on_click(cx.listener(move |this, _, _, cx| {
            let cur = &mut this.snapshot.playback;
            if cur.entry_id == Some(id) && cur.is_playing && !cur.is_paused {
                cur.is_paused = true;
                this.emit(ShellCommand::PauseHistoryAudio);
            } else if cur.entry_id == Some(id) && cur.is_paused {
                cur.is_paused = false;
                cur.is_playing = true;
                this.emit(ShellCommand::ResumeHistoryAudio);
            } else {
                cur.entry_id = Some(id);
                cur.is_playing = true;
                cur.is_paused = false;
                cur.position_ms = 0;
                cur.duration_ms = duration_ms;
                this.emit(ShellCommand::PlayHistoryAudio(id));
            }
            cx.notify();
        }));

        let stop_btn = is_this.then(|| {
            parts::icon_button(
                format!("history-stop-{index}"),
                IconName::Square,
                tokens.warning,
                "Stop playback",
                &tokens,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.snapshot.playback = Default::default();
                this.emit(ShellCommand::StopHistoryAudio);
                cx.notify();
            }))
        });

        div()
            .debug_selector(move || format!("history-player-{index}"))
            .flex()
            .flex_row()
            .items_center()
            .gap(parts::sz(8.0))
            .px(parts::sz(8.0))
            .py(parts::sz(5.0))
            .bg(tokens.raised)
            .border_1()
            .border_color(if is_this {
                tokens.accent.alpha(0.6)
            } else {
                tokens.hairline
            })
            .rounded(px(tokens.radius))
            .child(play_btn)
            .children(stop_btn)
            .child(
                div()
                    .flex_1()
                    .min_w(parts::sz(100.0))
                    .h(parts::sz(8.0))
                    .flex()
                    .flex_row()
                    .gap(px(1.0))
                    .rounded(px(tokens.radius))
                    .overflow_hidden()
                    .children(scrubber_segments),
            )
            .child(parts::mono_text(
                format!(
                    "{} / {}",
                    format_duration(position_ms),
                    format_duration(duration_ms)
                ),
                &self.faces.mono,
                parts::type_px::MICRO,
                tokens.dim,
            ))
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
        let reference = entry
            .post_processed_text
            .clone()
            .unwrap_or_else(|| entry.transcription_text.clone());
        let has_audio = !entry.file_name.trim().is_empty();
        let fallback_ms = entry.audio_duration_ms.unwrap_or(0.0).max(0.0) as u64;
        let speak_text = reference.clone();
        let is_speaking_tts = self.snapshot.tts_speaking;

        parts::card(
            format!(
                "{}  ·  {}",
                when_text(entry.timestamp),
                entry.model_id.as_deref().unwrap_or("unknown model")
            ),
            &tokens,
        )
        .debug_selector(move || format!("history-entry-{index}"))
        .child(
            div()
                .text_size(parts::sz(parts::type_px::BODY))
                .text_color(tokens.text)
                .child(marked_text(
                    &entry.transcription_text,
                    doubts,
                    tokens.warning,
                )),
        )
        .children(
            entry
                .post_processed_text
                .clone()
                .map(|text| parts::note(text, &tokens)),
        )
        .when(has_audio, |card| {
            card.child(self.history_audio_player(index, id, fallback_ms, cx))
        })
        .children(badges)
        .child(
            parts::row()
                .child(
                    parts::button_with(
                        format!("history-copy-{index}"),
                        "Copy",
                        Some(IconName::Copy),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.emit(ShellCommand::CopyHistory(id));
                        this.push_toast(Notification::info("Copied transcript"), window, cx);
                    })),
                )
                .child(
                    parts::button_with(
                        format!("history-repaste-{index}"),
                        "Re-paste",
                        Some(IconName::Replace),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::RepasteHistory(id));
                    })),
                )
                .child(
                    parts::button_with(
                        format!("history-speak-{index}"),
                        if is_speaking_tts { "Stop" } else { "Read" },
                        Some(if is_speaking_tts {
                            IconName::Square
                        } else {
                            IconName::Play
                        }),
                        parts::ButtonVariant::Ghost,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.snapshot.tts_speaking {
                            this.snapshot.tts_speaking = false;
                            this.emit(ShellCommand::StopSpeaking);
                        } else {
                            this.emit(ShellCommand::SpeakText(speak_text.clone()));
                        }
                        cx.notify();
                    })),
                )
                .child(
                    parts::button_with(
                        format!("history-retry-{index}"),
                        "Retry",
                        Some(IconName::RefreshCw),
                        parts::ButtonVariant::Ghost,
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::RetryHistory(id));
                    })),
                )
                .child(
                    parts::button(
                        format!("history-recall-{index}"),
                        "Save to Recall",
                        tokens.accent,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, _, _| {
                        this.emit(ShellCommand::SaveHistoryToRecall(id));
                    })),
                )
                .child(
                    parts::button_with(
                        format!("history-save-{index}"),
                        if entry.saved { "Unstar" } else { "Star" },
                        Some(if entry.saved {
                            IconName::StarFill
                        } else {
                            IconName::Star
                        }),
                        parts::ButtonVariant::Default,
                        tokens.accent,
                        &tokens,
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
                    parts::button_with(
                        format!("history-delete-{index}"),
                        "Delete",
                        Some(IconName::Delete),
                        parts::ButtonVariant::Danger,
                        tokens.danger,
                        &tokens,
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        if let Some(pos) = this
                            .snapshot
                            .history
                            .iter()
                            .position(|entry| entry.id == id)
                        {
                            this.last_deleted_history = Some(this.snapshot.history.remove(pos));
                        }
                        this.emit(ShellCommand::DeleteHistory(id));
                        this.push_toast(
                            Notification::warning("Entry deleted — click Undo to restore"),
                            window,
                            cx,
                        );
                        cx.notify();
                    })),
                )
                .when(!candidates.is_empty(), |row| {
                    row.child(
                        parts::button(
                            format!("history-candidates-{index}"),
                            "Candidates",
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(
                            cx.listener(move |this, _, _, cx| this.toggle_candidates(id, cx)),
                        ),
                    )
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
            .gap(parts::sz(2.0))
            .border_l_2()
            .border_color(tokens.hairline)
            .pl(parts::sz(8.0))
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
        let job_count = self.snapshot.file_queue.len();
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
                    FileJobStatus::Cancelled => tokens.warning,
                    _ => tokens.accent,
                };
                let pct = format!("{:>3.0}%", job.progress.clamp(0.0, 1.0) * 100.0);
                parts::row()
                    .debug_selector(move || format!("file-job-{index}"))
                    .child(
                        div()
                            .w(parts::sz(240.0))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(parts::text(name, &tokens)),
                    )
                    .child(parts::meter(job.progress, tone, 160.0, &tokens))
                    .child(parts::mono_text(
                        pct,
                        &self.faces.mono,
                        parts::type_px::MICRO,
                        tokens.dim,
                    ))
                    .child(parts::status_badge(job_label(&job.status), tone, &tokens))
                    .child(
                        parts::button_with(
                            format!("file-remove-{index}"),
                            "Remove",
                            Some(IconName::Delete),
                            parts::ButtonVariant::Danger,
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
                    .gap(parts::sz(8.0))
                    .h(parts::sz(76.0))
                    .bg(tokens.raised)
                    .border_1()
                    .border_dashed()
                    .border_color(tokens.hairline)
                    .rounded(px(tokens.radius))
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
                        parts::button_with(
                            "files-pick",
                            "Pick files…",
                            Some(IconName::FolderOpen),
                            parts::ButtonVariant::Default,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| this.emit(ShellCommand::PickFiles))),
                    )
                    .child(
                        parts::button_with(
                            "files-run",
                            if is_running { "Cancel" } else { "Transcribe" },
                            Some(if is_running {
                                IconName::Square
                            } else {
                                IconName::Play
                            }),
                            if is_running {
                                parts::ButtonVariant::Danger
                            } else {
                                parts::ButtonVariant::Primary
                            },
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
                        parts::button_with(
                            "files-export",
                            "Export transcripts",
                            Some(IconName::ExternalLink),
                            parts::ButtonVariant::Default,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.emit(ShellCommand::ExportTranscripts);
                        })),
                    ),
            )
            .children(jobs)
            .when(job_count == 0, |col| {
                col.child(parts::empty_state(
                    IconName::FolderOpen,
                    "Queue is empty — drop files above or click Pick files.",
                    None,
                    &tokens,
                ))
            })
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
        let word_count: usize = live
            .segments
            .iter()
            .chain(std::iter::once(&live.tentative))
            .map(|s| s.split_whitespace().count())
            .sum();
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
                        parts::button_with(
                            "live-run",
                            if is_active {
                                "Stop session"
                            } else {
                                "Start session"
                            },
                            Some(if is_active {
                                IconName::Square
                            } else {
                                IconName::Play
                            }),
                            if is_active {
                                parts::ButtonVariant::Danger
                            } else {
                                parts::ButtonVariant::Primary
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
                    .child(parts::mono_text(
                        format_duration(live.elapsed_ms),
                        &self.faces.mono,
                        parts::type_px::BODY,
                        tokens.text,
                    ))
                    .child(parts::status_badge(
                        if is_active { "live" } else { "idle" },
                        if is_active { tokens.ok } else { tokens.dim },
                        &tokens,
                    ))
                    .child(parts::mono_text(
                        format!("chunk {} · {word_count} words", live.chunk_index),
                        &self.faces.mono,
                        parts::type_px::LABEL,
                        tokens.dim,
                    ))
                    .child(
                        parts::button_with(
                            "live-export",
                            "Export",
                            Some(IconName::ExternalLink),
                            parts::ButtonVariant::Default,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.emit(ShellCommand::ExportLiveSession);
                        })),
                    ),
            )
            .when(!can_stream, |column| {
                column.child(parts::status_badge(
                    "Selected model does not support live streaming",
                    tokens.warning,
                    &tokens,
                ))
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
                parts::named_card("live-transcript", "Live transcript", &tokens)
                    .children(segments)
                    .when(!live.tentative.is_empty(), |card| {
                        card.child(
                            div()
                                .text_size(parts::sz(parts::type_px::BODY))
                                .text_color(tokens.accent)
                                .child(live.tentative.clone()),
                        )
                    })
                    .when(
                        live.segments.is_empty() && live.tentative.is_empty(),
                        |card| {
                            card.child(parts::note(
                                "Start a session to stream speech into this transcript.",
                                &tokens,
                            ))
                        },
                    ),
            )
    }

    /* ───────────────────────── Recall ───────────────────────── */

    /// Sends the typed passphrase to unlock the vault and forgets it.
    pub(super) fn unlock_recall(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.snapshot.recall.is_locked() {
            return;
        }
        if let Some(secret) = self.take_passphrase(window, cx) {
            self.recall_error = None;
            self.emit(ShellCommand::UnlockRecall(secret));
        }
    }

    /// Validates length + confirmation match before emitting `EncryptRecall`.
    pub(super) fn encrypt_recall(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = self.fields.passphrase.read(cx).value().to_string();
        let confirm = self.fields.passphrase_confirm.read(cx).value().to_string();
        if typed.chars().count() < MIN_PASSPHRASE_LEN {
            self.recall_error = Some(format!(
                "Passphrase must be at least {MIN_PASSPHRASE_LEN} characters."
            ));
            cx.notify();
            return;
        }
        if typed != confirm {
            self.recall_error = Some("Passphrases do not match.".to_owned());
            cx.notify();
            return;
        }
        self.recall_error = None;
        self.fields
            .passphrase_confirm
            .update(cx, |state, cx| state.set_value("", window, cx));
        if let Some(secret) = self.take_passphrase(window, cx) {
            self.emit(ShellCommand::EncryptRecall(secret));
        }
        cx.notify();
    }

    pub(super) fn decrypt_recall(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(secret) = self.take_passphrase(window, cx) {
            self.recall_error = None;
            self.emit(ShellCommand::DecryptRecall(secret));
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

    pub(super) fn save_note_meta(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self
            .snapshot
            .recall
            .open
            .as_ref()
            .map(|note| note.id.clone())
        else {
            return;
        };
        let title = self.fields.note_title.read(cx).value().trim().to_owned();
        let tags = parse_list(&self.fields.note_tags.read(cx).value());
        if let Some(meta) = self.snapshot.recall.notes.iter_mut().find(|n| n.id == id) {
            meta.title.clone_from(&title);
            meta.tags.clone_from(&tags);
        }
        self.emit(ShellCommand::UpdateNoteMeta { id, title, tags });
        cx.notify();
    }

    fn recall_tab(&self, cx: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let recall = &self.snapshot.recall;
        if recall.is_locked() {
            return parts::card_header(
                "recall-locked",
                "The vault is locked",
                "Enter your passphrase to unlock your encrypted Markdown notes.",
                None,
                &tokens,
            )
            .child(
                parts::row()
                    .child(
                        div()
                            .debug_selector(|| "recall-passphrase".to_owned())
                            .w(parts::sz(280.0))
                            .child(Input::new(&self.fields.passphrase)),
                    )
                    .child(
                        parts::button_with(
                            "recall-unlock",
                            "Unlock",
                            Some(IconName::Check),
                            parts::ButtonVariant::Primary,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.unlock_recall(window, cx);
                        })),
                    ),
            )
            .children(
                recall
                    .unlock_error
                    .clone()
                    .map(|error| parts::status_badge(error, tokens.danger, &tokens)),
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
            parts::column()
                .child(
                    parts::row()
                        .child(parts::status_badge("encrypted", tokens.ok, &tokens))
                        .child(
                            parts::button("recall-lock", "Lock", tokens.warning, &tokens).on_click(
                                cx.listener(|this, _, _, _| this.emit(ShellCommand::LockRecall)),
                            ),
                        )
                        .child(
                            div()
                                .w(parts::sz(220.0))
                                .child(Input::new(&self.fields.passphrase)),
                        )
                        .child(
                            parts::button_with(
                                "recall-decrypt",
                                "Decrypt vault",
                                None,
                                parts::ButtonVariant::Danger,
                                tokens.danger,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.decrypt_recall(window, cx);
                                },
                            )),
                        ),
                )
                .when_some(
                    self.recall_error
                        .as_deref()
                        .or(recall.unlock_error.as_deref()),
                    |col, err| {
                        col.child(parts::note(err.to_owned(), &tokens).text_color(tokens.danger))
                    },
                )
        } else {
            parts::column()
                .child(
                    parts::row()
                        .child(
                            div()
                                .debug_selector(|| "recall-passphrase".to_owned())
                                .w(parts::sz(220.0))
                                .child(Input::new(&self.fields.passphrase)),
                        )
                        .child(
                            div()
                                .debug_selector(|| "recall-passphrase-confirm".to_owned())
                                .w(parts::sz(220.0))
                                .child(Input::new(&self.fields.passphrase_confirm)),
                        )
                        .child(
                            parts::button(
                                "recall-encrypt",
                                "Encrypt vault",
                                tokens.warning,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.encrypt_recall(window, cx);
                                },
                            )),
                        ),
                )
                .child(parts::note(
                    format!("At least {MIN_PASSPHRASE_LEN} characters; both fields must match."),
                    &tokens,
                ))
                .when_some(self.recall_error.clone(), |col, err| {
                    col.child(parts::status_badge(err, tokens.danger, &tokens))
                })
        };
        let is_preview = self.is_note_preview;
        let editor = recall.open.as_ref().map(|note| {
            let id = note.id.clone();
            let body = self.fields.note_body.read(cx).value();
            parts::named_card("recall-editor", note.id.clone(), &tokens)
                .child(
                    parts::row()
                        .child(
                            div()
                                .w(parts::sz(240.0))
                                .child(Input::new(&self.fields.note_title)),
                        )
                        .child(
                            div()
                                .w(parts::sz(240.0))
                                .child(Input::new(&self.fields.note_tags)),
                        )
                        .child(
                            parts::button(
                                "note-meta-save",
                                "Update title/tags",
                                tokens.accent,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.save_note_meta(window, cx);
                                },
                            )),
                        ),
                )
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
                            parts::button_with(
                                "note-save",
                                "Save",
                                Some(IconName::Check),
                                parts::ButtonVariant::Primary,
                                tokens.ok,
                                &tokens,
                            )
                            .on_click(cx.listener(|this, _, _, cx| this.save_note(cx))),
                        )
                        .child(
                            parts::button_with(
                                "note-delete",
                                "Delete",
                                Some(IconName::Delete),
                                parts::ButtonVariant::Danger,
                                tokens.danger,
                                &tokens,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, _| {
                                    this.emit(ShellCommand::DeleteNote(id.clone()));
                                },
                            )),
                        ),
                )
                .when(!is_preview, |card| {
                    card.child(Textarea::new(&self.fields.note_body).h(parts::sz(200.0)))
                })
                .when(is_preview, |card| {
                    card.child(
                        div()
                            .debug_selector(|| "note-rendered".to_owned())
                            .flex()
                            .flex_col()
                            .gap(parts::sz(4.0))
                            .children(body.lines().map(|line| preview_line(line, &tokens))),
                    )
                })
        });
        parts::column()
            .child(
                parts::row()
                    .child(
                        parts::button_with(
                            "note-new",
                            "New note",
                            Some(IconName::Plus),
                            parts::ButtonVariant::Primary,
                            tokens.accent,
                            &tokens,
                        )
                        .on_click(cx.listener(|this, _, _, _| this.emit(ShellCommand::NewNote))),
                    )
                    .child(
                        parts::button_with(
                            "recall-export",
                            "Export vault",
                            Some(IconName::ExternalLink),
                            parts::ButtonVariant::Default,
                            tokens.accent,
                            &tokens,
                        )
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
