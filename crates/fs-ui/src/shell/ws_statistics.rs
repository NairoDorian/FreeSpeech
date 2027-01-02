//! Workspace 7, Statistics: tabular tiles, VRAM telemetry and daily charts over a
//! [`StatisticsSummary`], painted as quads.

use fs_store::{ModelBackendStats, StatisticsSummary};
use gpui_kit::component::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Bounds, Context, Div, FontWeight, InteractiveElement as _, IntoElement,
    ParentElement as _, Pixels, Rgba, SharedString, Styled as _, Window, canvas, div, px,
};

use super::UltimateShellView;
use super::parts;
use super::state::{DayBucket, format_duration};
use crate::overlay_scope::{Area, paint_rect};
use crate::theme::ThemeTokens;

const CHART_HEIGHT: f32 = 96.0;
const BAR_GAP: f32 = 2.0;

pub(super) fn bar_areas(area: Area, values: &[f32]) -> Vec<Area> {
    let peak = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0_f32, f32::max);
    if values.is_empty() || peak <= 0.0 || !area.is_visible() {
        return Vec::new();
    }
    let slot = area.w / values.len() as f32;
    let width = (slot - BAR_GAP).max(1.0);
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let share = if value.is_finite() {
                (value / peak).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let height = if share > 0.0 {
                (share * area.h).max(1.0)
            } else {
                0.0
            };
            Area {
                x: area.x + index as f32 * slot,
                y: area.bottom() - height,
                w: width,
                h: height,
            }
        })
        .collect()
}

fn bar_chart(values: Vec<f32>, tone: Rgba, baseline: Rgba) -> impl IntoElement {
    canvas(
        |_, _: &mut Window, _: &mut App| {},
        move |bounds: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
            let area = Area::of(bounds);
            paint_rect(
                window,
                Area {
                    y: area.bottom() - 1.0,
                    h: 1.0,
                    ..area
                },
                baseline,
            );
            for bar in bar_areas(area, &values) {
                paint_rect(window, bar, tone);
            }
        },
    )
    .size_full()
}

fn sparkline(values: Vec<f32>, tone: Rgba) -> impl IntoElement {
    canvas(
        |_, _: &mut Window, _: &mut App| {},
        move |bounds: Bounds<Pixels>, (), window: &mut Window, _: &mut App| {
            let area = Area::of(bounds);
            let max_y = (area.y + area.h - 2.0).max(area.y);
            let bars = bar_areas(area, &values);
            let mut previous: Option<f32> = None;
            for bar in bars {
                let y = bar.y.min(max_y);
                paint_rect(
                    window,
                    Area {
                        x: bar.x,
                        y,
                        w: bar.w,
                        h: 2.0,
                    },
                    tone,
                );
                if let Some(prev_y) = previous {
                    paint_rect(
                        window,
                        Area {
                            x: bar.x - BAR_GAP,
                            y: prev_y.min(y),
                            w: 1.0,
                            h: (prev_y - y).abs().max(1.0),
                        },
                        tone,
                    );
                }
                previous = Some(y);
            }
        },
    )
    .size_full()
}

fn chart_card(
    selector: &'static str,
    title: &'static str,
    chart: impl IntoElement,
    caption: String,
    mono_font: &SharedString,
    tokens: &ThemeTokens,
) -> Div {
    parts::named_card(selector, title, tokens)
        .child(div().h(parts::sz(CHART_HEIGHT)).w_full().child(chart))
        .child(parts::mono_text(
            caption,
            mono_font,
            parts::type_px::LABEL,
            tokens.dim,
        ))
}

fn tile(label: &'static str, value: String, mono_font: &SharedString, tokens: &ThemeTokens) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_none()
        .w(parts::sz(144.0))
        .p(parts::sz(12.0))
        .gap(parts::sz(2.0))
        .bg(tokens.panel)
        .border_1()
        .border_color(tokens.hairline)
        .rounded(px(tokens.radius))
        .child(
            div()
                .font_family(mono_font.clone())
                .text_size(parts::sz(parts::type_px::PAGE_TITLE))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(tokens.text)
                .child(value),
        )
        .child(parts::note(label, tokens))
}

fn span_of(days: &[DayBucket]) -> String {
    match (days.first(), days.last()) {
        (Some(first), Some(last)) => format!("{} – {}", first.label, last.label),
        _ => "No days yet".to_owned(),
    }
}

fn ms_text(value: Option<f64>) -> String {
    value.map_or_else(|| "—".to_owned(), |ms| format!("{ms:.0} ms"))
}

fn rtf_text(value: Option<f64>) -> String {
    value.map_or_else(|| "—".to_owned(), |rtf| format!("{rtf:.2}"))
}

fn vram_tile_value(used: Option<u32>, total: Option<u32>) -> String {
    let gb = |mb: u32| f64::from(mb) / 1024.0;
    match (used, total) {
        (Some(u), Some(t)) => format!("{:.1}/{:.1}G", gb(u), gb(t)),
        (Some(u), None) => format!("{:.1} GB", gb(u)),
        _ => "—".to_owned(),
    }
}

impl UltimateShellView {
    pub(super) fn render_statistics(&self, _: &Context<Self>) -> Div {
        let tokens = self.tokens;
        let mono = &self.faces.mono;
        let summary = self.snapshot.statistics.as_ref();
        let days = &self.snapshot.daily;

        let tiles = parts::row()
            .debug_selector(|| "stats-tiles".to_owned())
            .child(tile(
                "dictations",
                summary.map_or(0, |s| s.transcription_count).to_string(),
                mono,
                &tokens,
            ))
            .child(tile(
                "words",
                summary.map_or(0, |s| s.total_words).to_string(),
                mono,
                &tokens,
            ))
            .child(tile(
                "audio",
                format_duration(summary.map_or(0.0, |s| s.total_audio_duration_ms) as u64),
                mono,
                &tokens,
            ))
            .child(tile(
                "words per min",
                summary
                    .and_then(|s| s.approximate_words_per_minute)
                    .map_or_else(|| "—".to_owned(), |wpm| format!("{wpm:.0}")),
                mono,
                &tokens,
            ))
            .child(tile(
                "day streak",
                summary.map_or(0, |s| s.current_streak_days).to_string(),
                mono,
                &tokens,
            ))
            .child(tile(
                "VRAM",
                vram_tile_value(self.snapshot.vram_used_mb, self.snapshot.vram_total_mb),
                mono,
                &tokens,
            ));

        let dictations = days.iter().map(|day| day.dictations as f32).collect();
        let words = days.iter().map(|day| day.words as f32).collect();
        let speed = days.iter().map(|day| day.wpm).collect();
        let span = span_of(days);

        parts::column()
            .child(tiles)
            .when(
                summary.is_none_or(|s| s.transcription_count == 0),
                |column| {
                    column.child(parts::empty_state(
                        IconName::ChartPie,
                        "Complete a dictation to populate daily trends and latency percentiles.",
                        None,
                        &tokens,
                    ))
                },
            )
            .child(chart_card(
                "chart-dictations",
                "Dictations per day",
                bar_chart(dictations, tokens.accent, tokens.hairline),
                span.clone(),
                mono,
                &tokens,
            ))
            .child(chart_card(
                "chart-words",
                "Words per day",
                bar_chart(words, tokens.ok, tokens.hairline),
                span.clone(),
                mono,
                &tokens,
            ))
            .child(chart_card(
                "chart-wpm",
                "Words per minute trend",
                sparkline(speed, tokens.warning),
                span,
                mono,
                &tokens,
            ))
            .child(self.latency_card(summary))
            .child(self.breakdown_card(summary))
    }

    fn latency_card(&self, summary: Option<&StatisticsSummary>) -> Div {
        let tokens = self.tokens;
        let decode = summary
            .map(|s| s.transcription_latency.clone())
            .unwrap_or_default();
        let p99 = self.snapshot.latency_p99_ms;
        let values = [decode.p50_ms, decode.p95_ms, p99]
            .map(|value| value.unwrap_or(0.0) as f32)
            .to_vec();
        chart_card(
            "chart-latency",
            "Decode latency  (p50 · p95 · p99)",
            bar_chart(values, tokens.accent, tokens.hairline),
            format!(
                "p50 {} · p95 {} · p99 {} · {} samples",
                ms_text(decode.p50_ms),
                ms_text(decode.p95_ms),
                ms_text(p99),
                decode.sample_count
            ),
            &self.faces.mono,
            &tokens,
        )
    }

    fn breakdown_card(&self, summary: Option<&StatisticsSummary>) -> Div {
        let tokens = self.tokens;
        let groups: &[ModelBackendStats] = summary.map_or(&[], |s| s.by_model_backend.as_slice());
        let slowest = groups
            .iter()
            .filter_map(|group| group.rtf_average)
            .fold(0.0_f64, f64::max);
        let rows = groups.iter().enumerate().map(|(index, group)| {
            let share = match group.rtf_average {
                Some(rtf) if slowest > 0.0 => (rtf / slowest) as f32,
                _ => 0.0,
            };
            parts::row()
                .debug_selector(move || format!("stats-model-{index}"))
                .child(
                    div()
                        .w(parts::sz(240.0))
                        .flex_none()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .child(parts::text(
                            format!("{} · {}", group.model_id, group.backend),
                            &tokens,
                        )),
                )
                .child(parts::meter(share, tokens.accent, 160.0, &tokens))
                .child(parts::mono_text(
                    format!(
                        "RTF {} (p95 {}) · p50 {} · {} takes",
                        rtf_text(group.rtf_average),
                        rtf_text(group.rtf_p95),
                        ms_text(group.transcription_latency.p50_ms),
                        group.transcription_count
                    ),
                    &self.faces.mono,
                    parts::type_px::LABEL,
                    tokens.dim,
                ))
        });
        parts::card_header(
            "card-breakdown",
            "By model and backend",
            "Compare real-time factor and median decode latency across engines.",
            None,
            &tokens,
        )
        .children(rows)
        .when(groups.is_empty(), |card| {
            card.child(parts::note("No runs recorded yet", &tokens))
        })
    }
}
