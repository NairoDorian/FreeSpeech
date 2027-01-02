//! Transcription history & statistics persistence with additive FTS5 search
//! and an off-hot-path background writer thread.
//!
//! Compatibility contract:
//! - Preserves the exact 6 numbered `MIGRATIONS` from v0.11.0 (`user_version = 6`).
//! - New nullable columns (`language_source`, `latency_receipt_json`,
//!   `multi_stt_candidates_json`) are added outside `MIGRATIONS` so rolling back
//!   one release never fails a `user_version` check.
//! - FTS5 virtual table `transcription_history_fts` and its sync triggers are
//!   purely additive and backfilled once on creation.
//! - [`HistoryWriter`] accepts saves/stats/pruning over a bounded channel on a
//!   dedicated thread so clipboard paste is never blocked by SQLite I/O.

use chrono::{DateTime, Local, NaiveDate, Utc};
use fs_core::{FsError, LatencyReceipt};
use log::{error, info, warn};
use rusqlite::{
    Connection, OptionalExtension, Row, TransactionBehavior, params, types::Type as SqlType,
};
use rusqlite_migration::{M, Migrations};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Default retention window for unsaved dictations (90 days).
pub const DEFAULT_RETENTION_DAYS: i64 = 90;

/// Default bounded queue depth for [`HistoryWriter`].
pub const DEFAULT_WRITER_QUEUE_CAPACITY: usize = 1024;

/// Numbered schema migrations frozen at v0.11.0 (`user_version = 6`).
static MIGRATIONS: &[M] = &[
    M::up(
        "CREATE TABLE IF NOT EXISTS transcription_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            saved BOOLEAN NOT NULL DEFAULT 0,
            title TEXT NOT NULL,
            transcription_text TEXT NOT NULL
        );",
    ),
    M::up("ALTER TABLE transcription_history ADD COLUMN post_processed_text TEXT;"),
    M::up("ALTER TABLE transcription_history ADD COLUMN post_process_prompt TEXT;"),
    M::up(
        "ALTER TABLE transcription_history ADD COLUMN post_process_requested BOOLEAN NOT NULL DEFAULT 0;",
    ),
    M::up(
        "CREATE TABLE transcription_statistics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at_ms INTEGER NOT NULL CHECK (started_at_ms >= 0),
            completed_at_ms INTEGER NOT NULL CHECK (completed_at_ms >= started_at_ms),
            status TEXT NOT NULL CHECK (status IN ('success', 'empty', 'failed', 'cancelled')),
            origin TEXT NOT NULL CHECK (origin IN ('normal', 'history_retry', 'headless')),
            model_id TEXT CHECK (model_id IS NULL OR length(model_id) > 0),
            engine TEXT CHECK (engine IS NULL OR length(engine) > 0),
            backend TEXT CHECK (backend IS NULL OR length(backend) > 0),
            audio_duration_ms INTEGER CHECK (audio_duration_ms IS NULL OR audio_duration_ms >= 0),
            sample_rate_hz INTEGER CHECK (sample_rate_hz IS NULL OR sample_rate_hz > 0),
            word_count INTEGER CHECK (word_count IS NULL OR word_count >= 0),
            transcription_latency_ms INTEGER CHECK (transcription_latency_ms IS NULL OR transcription_latency_ms >= 0),
            post_processing_latency_ms INTEGER CHECK (post_processing_latency_ms IS NULL OR post_processing_latency_ms >= 0),
            post_processing_requested INTEGER NOT NULL CHECK (post_processing_requested IN (0, 1)),
            measurement_version INTEGER NOT NULL CHECK (measurement_version > 0),
            word_count_version INTEGER NOT NULL CHECK (word_count_version > 0),
            source_history_id INTEGER CHECK (source_history_id IS NULL OR source_history_id > 0),
            CHECK ((audio_duration_ms IS NULL) = (sample_rate_hz IS NULL)),
            CHECK (transcription_latency_ms IS NULL OR status = 'success'),
            CHECK (
                post_processing_latency_ms IS NULL OR
                (status = 'success' AND post_processing_requested = 1 AND
                 transcription_latency_ms IS NOT NULL AND
                 post_processing_latency_ms >= transcription_latency_ms)
            ),
            CHECK (
                status != 'success' OR
                (word_count IS NOT NULL AND word_count > 0 AND audio_duration_ms IS NOT NULL AND
                 sample_rate_hz IS NOT NULL)
            )
        );
        CREATE INDEX transcription_statistics_status_completed_idx
            ON transcription_statistics(status, completed_at_ms);",
    ),
    M::up(
        "ALTER TABLE transcription_history ADD COLUMN model_id TEXT;
         ALTER TABLE transcription_history ADD COLUMN engine TEXT;
         ALTER TABLE transcription_history ADD COLUMN audio_duration_ms REAL;
         ALTER TABLE transcription_history ADD COLUMN speech_duration_ms REAL;
         ALTER TABLE transcription_history ADD COLUMN sample_rate_hz INTEGER;
         ALTER TABLE transcription_history ADD COLUMN word_count INTEGER;
         ALTER TABLE transcription_history ADD COLUMN transcription_latency_ms REAL;
         ALTER TABLE transcription_history ADD COLUMN post_processing_latency_ms REAL;
         ALTER TABLE transcription_history ADD COLUMN language TEXT;
         ALTER TABLE transcription_history ADD COLUMN mode TEXT;
         ALTER TABLE transcription_history ADD COLUMN extra_models TEXT;",
    ),
];

/// Nullable columns added outside `MIGRATIONS` so `user_version` stays at 6.
const ADDED_COLUMNS: &[&str] = &[
    "language_source",
    "latency_receipt_json",
    "multi_stt_candidates_json",
];

const HISTORY_COLUMNS: &str = "id, file_name, timestamp, saved, title, transcription_text, post_processed_text, post_process_prompt, post_process_requested, model_id, engine, audio_duration_ms, speech_duration_ms, sample_rate_hz, word_count, transcription_latency_ms, post_processing_latency_ms, language, language_source, mode, extra_models, latency_receipt_json, multi_stt_candidates_json";

const HISTORY_COLUMNS_H: &str = "h.id, h.file_name, h.timestamp, h.saved, h.title, h.transcription_text, h.post_processed_text, h.post_process_prompt, h.post_process_requested, h.model_id, h.engine, h.audio_duration_ms, h.speech_duration_ms, h.sample_rate_hz, h.word_count, h.transcription_latency_ms, h.post_processing_latency_ms, h.language, h.language_source, h.mode, h.extra_models, h.latency_receipt_json, h.multi_stt_candidates_json";

fn migrations() -> Migrations<'static> {
    Migrations::new(MIGRATIONS.to_vec())
}

/// Apply all v0.11.0 migrations, additive nullable columns, and FTS5 index/triggers.
pub fn apply_migrations(conn: &mut Connection) -> Result<(), FsError> {
    migrate_from_tauri_plugin_sql(conn)?;

    let migrations = migrations();
    #[cfg(debug_assertions)]
    {
        log::debug!("Validating history migrations on an in-memory database");
        migrations
            .validate()
            .map_err(|e| FsError::new("history.migration_invalid", e.to_string()))?;
    }
    migrations
        .to_latest(conn)
        .map_err(|e| FsError::new("history.migrate", format!("migration failed: {e}")))?;

    for column in ADDED_COLUMNS {
        if !has_column(conn, "transcription_history", column)? {
            conn.execute(
                &format!("ALTER TABLE transcription_history ADD COLUMN {column} TEXT"),
                [],
            )
            .map_err(|e| {
                FsError::new(
                    "history.add_column",
                    format!("failed to add column {column}: {e}"),
                )
            })?;
            info!("Added additive column {column} to transcription_history");
        }
    }

    ensure_fts5_index(conn)?;
    Ok(())
}

fn has_column(conn: &Connection, table: &str, column: &str) -> Result<bool, FsError> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| db_err("history.pragma", e))?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>("name"))
        .map_err(|e| db_err("history.pragma_query", e))?;
    for name in names {
        if name.map_err(|e| db_err("history.pragma_row", e))? == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn table_exists(conn: &Connection, name: &str) -> Result<bool, FsError> {
    conn.query_row(
        "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |row| row.get(0),
    )
    .map_err(|e| db_err("history.schema_check", e))
}

fn migrate_from_tauri_plugin_sql(conn: &mut Connection) -> Result<(), FsError> {
    let has_sqlx = table_exists(conn, "_sqlx_migrations").unwrap_or(false);
    if !has_sqlx {
        return Ok(());
    }
    let current_version: i32 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .map_err(|e| db_err("history.user_version", e))?;
    if current_version > 0 {
        return Ok(());
    }
    let old_version: i32 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM _sqlx_migrations WHERE success = 1",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);
    if old_version > 0 {
        info!("Converting legacy _sqlx_migrations version {old_version} to user_version");
        conn.pragma_update(None, "user_version", old_version)
            .map_err(|e| db_err("history.user_version_update", e))?;
    }
    Ok(())
}

fn ensure_fts5_index(conn: &Connection) -> Result<(), FsError> {
    let tx = conn
        .unchecked_transaction()
        .map_err(|e| db_err("history.fts5_tx", e))?;
    let existed = table_exists(&tx, "transcription_history_fts")?;
    tx.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS transcription_history_fts USING fts5(
            title,
            transcription_text,
            post_processed_text,
            model_id,
            content='transcription_history',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER IF NOT EXISTS transcription_history_fts_ai
        AFTER INSERT ON transcription_history BEGIN
            INSERT INTO transcription_history_fts(rowid, title, transcription_text, post_processed_text, model_id)
            VALUES (new.id, new.title, new.transcription_text, new.post_processed_text, new.model_id);
        END;
        CREATE TRIGGER IF NOT EXISTS transcription_history_fts_ad
        AFTER DELETE ON transcription_history BEGIN
            INSERT INTO transcription_history_fts(transcription_history_fts, rowid, title, transcription_text, post_processed_text, model_id)
            VALUES ('delete', old.id, old.title, old.transcription_text, old.post_processed_text, old.model_id);
        END;
        CREATE TRIGGER IF NOT EXISTS transcription_history_fts_au
        AFTER UPDATE OF title, transcription_text, post_processed_text, model_id ON transcription_history BEGIN
            INSERT INTO transcription_history_fts(transcription_history_fts, rowid, title, transcription_text, post_processed_text, model_id)
            VALUES ('delete', old.id, old.title, old.transcription_text, old.post_processed_text, old.model_id);
            INSERT INTO transcription_history_fts(rowid, title, transcription_text, post_processed_text, model_id)
            VALUES (new.id, new.title, new.transcription_text, new.post_processed_text, new.model_id);
        END;",
    )
    .map_err(|e| db_err("history.fts5_setup", e))?;

    if !existed {
        tx.execute(
            "INSERT INTO transcription_history_fts(transcription_history_fts) VALUES('rebuild')",
            [],
        )
        .map_err(|e| db_err("history.fts5_backfill", e))?;
        info!("Created and backfilled additive FTS5 index transcription_history_fts");
    }
    tx.commit().map_err(|e| db_err("history.fts5_commit", e))?;
    Ok(())
}

/// Sanitize free-form user text into a safe FTS5 `MATCH` expression.
/// Preserves internal punctuation (e.g. `don't`, `3.5`) and combining marks
/// (e.g. Indic virama), skips tokens with no alphanumeric characters, doubles
/// embedded double quotes, and wraps each token in `"..."`.
#[must_use]
pub fn build_fts_query(raw: &str) -> Option<String> {
    let mut terms = Vec::new();
    for part in raw.split_whitespace() {
        if !part.chars().any(char::is_alphanumeric) {
            continue;
        }
        let escaped = part.replace('"', "\"\"");
        terms.push(format!("\"{escaped}\""));
    }
    (!terms.is_empty()).then(|| terms.join(" "))
}

fn db_err(code: &'static str, err: rusqlite::Error) -> FsError {
    FsError::new(code, err.to_string()).with_source(err)
}

fn configure_connection(conn: &Connection) -> Result<(), FsError> {
    conn.busy_timeout(Duration::from_secs(5))
        .map_err(|e| db_err("history.busy_timeout", e))?;
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    let _ = conn.pragma_update(None, "synchronous", "NORMAL");
    Ok(())
}

// ---------------------------------------------------------------------------
// DTOs
// ---------------------------------------------------------------------------

/// How a history row's language was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageSource {
    Selected,
    Model,
    Detected,
    Fallback,
}

impl LanguageSource {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::Model => "model",
            Self::Detected => "detected",
            Self::Fallback => "fallback",
        }
    }

    #[must_use]
    pub fn parse(stored: &str) -> Option<Self> {
        match stored {
            "selected" => Some(Self::Selected),
            "model" => Some(Self::Model),
            "detected" => Some(Self::Detected),
            "fallback" => Some(Self::Fallback),
            _ => None,
        }
    }
}

/// Retention policy for unsaved dictation rows. Defaults to 90 days.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingRetentionPeriod {
    Never,
    PreserveLimit,
    Days3,
    Weeks2,
    #[default]
    Months3,
}

/// One candidate output from a Multi-STT parallel transcription run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiSttCandidate {
    pub model_id: String,
    pub engine: Option<String>,
    pub text: String,
    pub latency_ms: Option<f64>,
    pub error: Option<String>,
    pub selected: bool,
}

/// One persisted transcription history entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: i32,
    pub file_name: String,
    pub timestamp: f64,
    pub saved: bool,
    pub title: String,
    pub transcription_text: String,
    pub post_processed_text: Option<String>,
    pub post_process_prompt: Option<String>,
    pub post_process_requested: bool,
    pub model_id: Option<String>,
    pub engine: Option<String>,
    pub audio_duration_ms: Option<f64>,
    pub speech_duration_ms: Option<f64>,
    pub sample_rate_hz: Option<i32>,
    pub word_count: Option<i32>,
    pub transcription_latency_ms: Option<f64>,
    pub post_processing_latency_ms: Option<f64>,
    pub language: Option<String>,
    pub language_source: Option<LanguageSource>,
    pub mode: Option<String>,
    pub extra_models: Option<Vec<String>>,
    pub latency_receipt: Option<LatencyReceipt>,
    pub multi_stt_candidates: Option<Vec<MultiSttCandidate>>,
}

/// Input payload for inserting a new history entry.
#[derive(Clone, Debug, Default)]
pub struct NewHistoryEntry {
    pub file_name: String,
    pub title: Option<String>,
    pub timestamp: Option<f64>,
    pub saved: bool,
    pub transcription_text: String,
    pub post_process_requested: bool,
    pub post_processed_text: Option<String>,
    pub post_process_prompt: Option<String>,
    pub model_id: Option<String>,
    pub engine: Option<String>,
    pub audio_duration_ms: Option<f64>,
    pub speech_duration_ms: Option<f64>,
    pub sample_rate_hz: Option<i32>,
    pub word_count: Option<i32>,
    pub transcription_latency_ms: Option<f64>,
    pub post_processing_latency_ms: Option<f64>,
    pub language: Option<String>,
    pub language_source: Option<LanguageSource>,
    pub mode: Option<String>,
    pub extra_models: Option<Vec<String>>,
    pub latency_receipt: Option<LatencyReceipt>,
    pub multi_stt_candidates: Option<Vec<MultiSttCandidate>>,
}

/// Paginated history page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaginatedHistory {
    pub entries: Vec<HistoryEntry>,
    pub has_more: bool,
}

/// One ranked FTS5 search hit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistorySearchHit {
    pub entry: HistoryEntry,
    /// SQLite BM25 score (lower/more negative = stronger match).
    pub rank: f64,
    pub snippet: Option<String>,
}

/// Count user-visible words (for `multi_stt`, counts the merged transcript).
#[must_use]
pub fn counted_word_count(
    transcription_text: &str,
    post_processed_text: Option<&str>,
    mode: Option<&str>,
) -> Option<i32> {
    let text = match (mode, post_processed_text) {
        (Some("multi_stt"), Some(merged)) => merged,
        _ => transcription_text,
    };
    (!text.trim().is_empty()).then(|| text.split_whitespace().count() as i32)
}

fn format_timestamp_title(timestamp: f64) -> String {
    if let Some(utc_dt) = DateTime::from_timestamp(timestamp as i64, 0) {
        utc_dt
            .with_timezone(&Local)
            .format("%B %e, %Y - %l:%M%p")
            .to_string()
    } else {
        format!("Recording {timestamp}")
    }
}

fn map_history_entry(row: &Row<'_>) -> rusqlite::Result<HistoryEntry> {
    let extra_models_str: Option<String> = row.get("extra_models").unwrap_or(None);
    let extra_models = extra_models_str.and_then(|s| serde_json::from_str(&s).ok());
    let receipt_str: Option<String> = row.get("latency_receipt_json").unwrap_or(None);
    let latency_receipt = receipt_str.and_then(|s| serde_json::from_str(&s).ok());
    let candidates_str: Option<String> = row.get("multi_stt_candidates_json").unwrap_or(None);
    let multi_stt_candidates = candidates_str.and_then(|s| serde_json::from_str(&s).ok());

    let transcription_text: String = row.get("transcription_text")?;
    let post_processed_text: Option<String> = row.get("post_processed_text")?;
    let mode: Option<String> = row.get("mode").unwrap_or(None);
    let word_count = row.get("word_count").unwrap_or(None).or_else(|| {
        counted_word_count(
            &transcription_text,
            post_processed_text.as_deref(),
            mode.as_deref(),
        )
    });

    Ok(HistoryEntry {
        id: row.get("id")?,
        file_name: row.get("file_name")?,
        timestamp: row.get("timestamp")?,
        saved: row.get("saved")?,
        title: row.get("title")?,
        transcription_text,
        post_processed_text,
        post_process_prompt: row.get("post_process_prompt")?,
        post_process_requested: row.get("post_process_requested")?,
        model_id: row.get("model_id").unwrap_or(None),
        engine: row.get("engine").unwrap_or(None),
        audio_duration_ms: row.get("audio_duration_ms").unwrap_or(None),
        speech_duration_ms: row.get("speech_duration_ms").unwrap_or(None),
        sample_rate_hz: row.get("sample_rate_hz").unwrap_or(None),
        word_count,
        transcription_latency_ms: row.get("transcription_latency_ms").unwrap_or(None),
        post_processing_latency_ms: row.get("post_processing_latency_ms").unwrap_or(None),
        language: row.get("language").unwrap_or(None),
        language_source: row
            .get::<_, Option<String>>("language_source")
            .unwrap_or(None)
            .as_deref()
            .and_then(LanguageSource::parse),
        mode,
        extra_models,
        latency_receipt,
        multi_stt_candidates,
    })
}

// ---------------------------------------------------------------------------
// Statistics DTOs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatisticsRunStatus {
    Success,
    Empty,
    Failed,
    Cancelled,
}

impl StatisticsRunStatus {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Empty => "empty",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl FromStr for StatisticsRunStatus {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "success" => Ok(Self::Success),
            "empty" => Ok(Self::Empty),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(format!("unknown statistics status: {value}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatisticsRunOrigin {
    Normal,
    HistoryRetry,
    Headless,
}

impl StatisticsRunOrigin {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::HistoryRetry => "history_retry",
            Self::Headless => "headless",
        }
    }
}

impl FromStr for StatisticsRunOrigin {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "normal" => Ok(Self::Normal),
            "history_retry" => Ok(Self::HistoryRetry),
            "headless" => Ok(Self::Headless),
            _ => Err(format!("unknown statistics origin: {value}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewStatisticsRun {
    pub started_at_ms: i64,
    pub completed_at_ms: i64,
    pub status: StatisticsRunStatus,
    pub origin: StatisticsRunOrigin,
    pub model_id: Option<String>,
    pub engine: Option<String>,
    pub backend: Option<String>,
    pub audio_duration_ms: Option<i64>,
    pub sample_rate_hz: Option<i64>,
    pub word_count: Option<i64>,
    pub transcription_latency_ms: Option<i64>,
    pub post_processing_latency_ms: Option<i64>,
    pub post_processing_requested: bool,
    pub measurement_version: i64,
    pub word_count_version: i64,
    pub source_history_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredStatisticsRun {
    pub id: i64,
    pub started_at_ms: i64,
    pub completed_at_ms: i64,
    pub status: StatisticsRunStatus,
    pub origin: StatisticsRunOrigin,
    pub model_id: Option<String>,
    pub engine: Option<String>,
    pub backend: Option<String>,
    pub audio_duration_ms: Option<i64>,
    pub sample_rate_hz: Option<i64>,
    pub word_count: Option<i64>,
    pub transcription_latency_ms: Option<i64>,
    pub post_processing_latency_ms: Option<i64>,
    pub post_processing_requested: bool,
    pub measurement_version: i64,
    pub word_count_version: i64,
    pub source_history_id: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatisticsRange {
    pub start_ms: f64,
    pub end_ms: f64,
}

impl StatisticsRange {
    pub fn validate(self) -> Result<(), FsError> {
        if self.start_ms < 0.0 {
            return Err(FsError::new(
                "statistics.range",
                "statistics range start must be non-negative",
            ));
        }
        if self.end_ms <= self.start_ms {
            return Err(FsError::new(
                "statistics.range",
                "statistics range end must be after its start",
            ));
        }
        Ok(())
    }
}

/// Summary distribution for stop-relative latency samples (ms).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DurationMetricSummary {
    pub sample_count: i32,
    pub minimum_ms: Option<f64>,
    pub average_ms: Option<f64>,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub p99_ms: Option<f64>,
    pub maximum_ms: Option<f64>,
}

/// Successful dictations of one UTC day.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DailyStatsRow {
    /// `YYYY-MM-DD`, the UTC date the recordings started.
    pub date: String,
    pub dictations: u32,
    pub words: u64,
    /// Words per minute of speech (of audio when no history row has the speech time).
    pub avg_wpm: f32,
}

/// Stop-relative latency and RTF breakdown grouped by `(model_id, backend)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelBackendStats {
    pub model_id: String,
    pub backend: String,
    pub transcription_count: i32,
    pub total_words: i64,
    pub transcription_latency: DurationMetricSummary,
    pub rtf_average: Option<f64>,
    pub rtf_p50: Option<f64>,
    pub rtf_p95: Option<f64>,
}

/// Aggregate statistics across a half-open `[start_ms, end_ms)` window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatisticsSummary {
    pub range: StatisticsRange,
    pub transcription_count: i32,
    pub total_words: i64,
    pub average_words: Option<f64>,
    pub total_audio_duration_ms: f64,
    pub average_audio_duration_ms: Option<f64>,
    pub approximate_words_per_minute: Option<f64>,
    pub current_streak_days: i32,
    pub transcription_latency: DurationMetricSummary,
    pub post_processing_latency: DurationMetricSummary,
    pub by_model_backend: Vec<ModelBackendStats>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted.get(idx.min(sorted.len() - 1)).copied()
}

fn summarize_durations(samples: &mut [f64]) -> DurationMetricSummary {
    if samples.is_empty() {
        return DurationMetricSummary::default();
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = samples.iter().sum();
    DurationMetricSummary {
        sample_count: samples.len() as i32,
        minimum_ms: samples.first().copied(),
        average_ms: Some(sum / samples.len() as f64),
        p50_ms: percentile_sorted(samples, 0.50),
        p95_ms: percentile_sorted(samples, 0.95),
        p99_ms: percentile_sorted(samples, 0.99),
        maximum_ms: samples.last().copied(),
    }
}

fn validate_stats_run(run: &NewStatisticsRun) -> Result<(), FsError> {
    let invalid = |msg: &str| Err(FsError::new("statistics.invalid", msg));
    if run.started_at_ms < 0 || run.completed_at_ms < run.started_at_ms {
        return invalid("invalid statistics run timestamps");
    }
    if run.measurement_version <= 0 || run.word_count_version <= 0 {
        return invalid("statistics versions must be positive");
    }
    for (name, val) in [
        ("model_id", run.model_id.as_deref()),
        ("engine", run.engine.as_deref()),
        ("backend", run.backend.as_deref()),
    ] {
        if val.is_some_and(str::is_empty) {
            return Err(FsError::new(
                "statistics.invalid",
                format!("{name} must not be empty when provided"),
            ));
        }
    }
    for val in [
        run.audio_duration_ms,
        run.word_count,
        run.transcription_latency_ms,
        run.post_processing_latency_ms,
    ] {
        if val.is_some_and(|v| v < 0) {
            return invalid("statistics durations and word counts must be non-negative");
        }
    }
    if run.sample_rate_hz.is_some_and(|v| v <= 0) {
        return invalid("statistics sample rate must be positive");
    }
    if run.audio_duration_ms.is_some() != run.sample_rate_hz.is_some() {
        return invalid("audio duration and sample rate must be provided together");
    }
    if run.source_history_id.is_some_and(|v| v <= 0) {
        return invalid("source_history_id must be positive");
    }
    if run.status != StatisticsRunStatus::Success
        && (run.transcription_latency_ms.is_some() || run.post_processing_latency_ms.is_some())
    {
        return invalid("latency samples require a successful statistics run");
    }
    if run.post_processing_latency_ms.is_some() && !run.post_processing_requested {
        return invalid("post_processing_latency_ms requires post_processing_requested = true");
    }
    if run.post_processing_latency_ms.is_some()
        && (run.transcription_latency_ms.is_none()
            || run.post_processing_latency_ms < run.transcription_latency_ms)
    {
        return invalid("post_processing_latency_ms cannot precede transcription_latency_ms");
    }
    if run.status == StatisticsRunStatus::Success
        && (run.word_count.is_none_or(|v| v <= 0)
            || run.audio_duration_ms.is_none()
            || run.sample_rate_hz.is_none())
    {
        return invalid("successful runs require positive word count, audio duration, and rate");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Direct HistoryStore
// ---------------------------------------------------------------------------

/// Direct synchronous handle to `history.db` (queries, FTS5 search, stats, CRUD).
#[derive(Clone, Debug)]
pub struct HistoryStore {
    db_path: PathBuf,
    recordings_dir: PathBuf,
}

impl HistoryStore {
    /// Open (or create) `history.db`, apply compatible migrations + FTS5 index,
    /// and ensure `recordings_dir` exists.
    pub fn open(db_path: PathBuf, recordings_dir: PathBuf) -> Result<Self, FsError> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                FsError::from_io(
                    "history.mkdir",
                    format!("cannot create {}", parent.display()),
                    e,
                )
            })?;
        }
        fs::create_dir_all(&recordings_dir).map_err(|e| {
            FsError::from_io(
                "history.mkdir",
                format!("cannot create {}", recordings_dir.display()),
                e,
            )
        })?;

        let store = Self {
            db_path,
            recordings_dir,
        };
        let mut conn = store.open_conn()?;
        apply_migrations(&mut conn)?;
        if let Err(e) = Self::repair_multi_stt_word_counts(&conn) {
            warn!("Failed to repair Multi-STT word counts: {e}");
        }
        Ok(store)
    }

    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    #[must_use]
    pub fn recordings_dir(&self) -> &Path {
        &self.recordings_dir
    }

    /// Spawn an off-hot-path [`HistoryWriter`] backed by this database.
    pub fn spawn_writer(&self, queue_capacity: usize) -> Result<HistoryWriter, FsError> {
        HistoryWriter::spawn(
            self.db_path.clone(),
            self.recordings_dir.clone(),
            queue_capacity,
        )
    }

    fn open_conn(&self) -> Result<Connection, FsError> {
        let conn = Connection::open(&self.db_path).map_err(|e| db_err("history.open", e))?;
        configure_connection(&conn)?;
        Ok(conn)
    }

    fn repair_multi_stt_word_counts(conn: &Connection) -> Result<(), FsError> {
        let mut stmt = conn
            .prepare(
                "SELECT id, transcription_text, post_processed_text, word_count
                 FROM transcription_history
                 WHERE mode = 'multi_stt' AND post_processed_text IS NOT NULL",
            )
            .map_err(|e| db_err("history.repair_query", e))?;
        let rows: Vec<(i32, String, Option<String>, Option<i32>)> = stmt
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .map_err(|e| db_err("history.repair_map", e))?
            .filter_map(Result::ok)
            .collect();
        drop(stmt);

        for (id, text, post, stored) in rows {
            let expected = counted_word_count(&text, post.as_deref(), Some("multi_stt"));
            if expected.is_some() && expected != stored {
                conn.execute(
                    "UPDATE transcription_history SET word_count = ?1 WHERE id = ?2",
                    params![expected, id],
                )
                .map_err(|e| db_err("history.repair_update", e))?;
            }
        }
        Ok(())
    }

    /// Insert a new history entry synchronously.
    pub fn save_entry(&self, new_entry: &NewHistoryEntry) -> Result<HistoryEntry, FsError> {
        let conn = self.open_conn()?;
        insert_entry_with_conn(&conn, new_entry)
    }

    /// Fetch paginated history entries, newest first.
    pub fn get_entries(
        &self,
        cursor: Option<i32>,
        limit: Option<u32>,
    ) -> Result<PaginatedHistory, FsError> {
        let conn = self.open_conn()?;
        let limit = limit.map(|l| l.clamp(1, 500));
        let mut entries: Vec<HistoryEntry> = match (cursor, limit) {
            (Some(cursor_id), Some(lim)) => {
                let mut stmt = conn
                    .prepare(&format!(
                        "SELECT {HISTORY_COLUMNS}
                         FROM transcription_history
                         WHERE id < ?1
                         ORDER BY id DESC
                         LIMIT ?2"
                    ))
                    .map_err(|e| db_err("history.list", e))?;
                stmt.query_map(params![cursor_id, (lim + 1) as i32], map_history_entry)
                    .map_err(|e| db_err("history.list_query", e))?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| db_err("history.list_row", e))?
            }
            (None, Some(lim)) => {
                let mut stmt = conn
                    .prepare(&format!(
                        "SELECT {HISTORY_COLUMNS}
                         FROM transcription_history
                         ORDER BY id DESC
                         LIMIT ?1"
                    ))
                    .map_err(|e| db_err("history.list", e))?;
                stmt.query_map(params![(lim + 1) as i32], map_history_entry)
                    .map_err(|e| db_err("history.list_query", e))?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| db_err("history.list_row", e))?
            }
            (_, None) => {
                let mut stmt = conn
                    .prepare(&format!(
                        "SELECT {HISTORY_COLUMNS}
                         FROM transcription_history
                         ORDER BY id DESC"
                    ))
                    .map_err(|e| db_err("history.list", e))?;
                stmt.query_map([], map_history_entry)
                    .map_err(|e| db_err("history.list_query", e))?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| db_err("history.list_row", e))?
            }
        };

        let has_more = limit.is_some_and(|lim| entries.len() > lim as usize);
        if has_more {
            entries.pop();
        }
        Ok(PaginatedHistory { entries, has_more })
    }

    /// Fetch one entry by id.
    pub fn get_entry_by_id(&self, id: i32) -> Result<Option<HistoryEntry>, FsError> {
        let conn = self.open_conn()?;
        conn.query_row(
            &format!("SELECT {HISTORY_COLUMNS} FROM transcription_history WHERE id = ?1"),
            [id],
            map_history_entry,
        )
        .optional()
        .map_err(|e| db_err("history.get_by_id", e))
    }

    /// Full-text search via the additive FTS5 index (`transcription_history_fts`).
    /// Falls back to recent entries when `query` contains no searchable terms.
    pub fn search_entries(
        &self,
        query: &str,
        limit: u32,
    ) -> Result<Vec<HistorySearchHit>, FsError> {
        let limit = limit.clamp(1, 500);
        let Some(fts_query) = build_fts_query(query) else {
            return Ok(self
                .get_entries(None, Some(limit))?
                .entries
                .into_iter()
                .map(|entry| HistorySearchHit {
                    entry,
                    rank: 0.0,
                    snippet: None,
                })
                .collect());
        };

        let conn = self.open_conn()?;
        let sql = format!(
            "SELECT {HISTORY_COLUMNS_H},
                    bm25(transcription_history_fts) AS rank,
                    snippet(transcription_history_fts, -1, '[', ']', '…', 16) AS match_snippet
             FROM transcription_history_fts
             JOIN transcription_history h ON h.id = transcription_history_fts.rowid
             WHERE transcription_history_fts MATCH ?1
             ORDER BY rank, h.id DESC
             LIMIT ?2"
        );
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| db_err("history.fts_prepare", e))?;
        let hits = stmt
            .query_map(params![fts_query, limit as i32], |row| {
                let entry = map_history_entry(row)?;
                let rank: f64 = row.get("rank").unwrap_or(0.0);
                let snippet: Option<String> = row.get("match_snippet").unwrap_or(None);
                Ok(HistorySearchHit {
                    entry,
                    rank,
                    snippet,
                })
            })
            .map_err(|e| db_err("history.fts_query", e))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| db_err("history.fts_row", e))?;
        Ok(hits)
    }

    /// Force a full rebuild of the FTS5 index from `transcription_history`.
    pub fn rebuild_fts_index(&self) -> Result<(), FsError> {
        let conn = self.open_conn()?;
        conn.execute(
            "INSERT INTO transcription_history_fts(transcription_history_fts) VALUES('rebuild')",
            [],
        )
        .map_err(|e| db_err("history.fts_rebuild", e))?;
        Ok(())
    }

    /// Replace the text of one entry. `post_processed_text` is stored as given, so `None`
    /// drops a post-processed version of the old text. The word count follows the new
    /// text and the FTS5 index is kept in step by its update trigger.
    pub fn update_entry_text(
        &self,
        id: i32,
        transcription_text: &str,
        post_processed_text: Option<&str>,
    ) -> Result<(), FsError> {
        let mut conn = self.open_conn()?;
        // Immediate: the mode read and the write must not straddle another writer's commit.
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| db_err("history.update_tx", e))?;
        let mode: Option<Option<String>> = tx
            .query_row(
                "SELECT mode FROM transcription_history WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| db_err("history.update_read", e))?;
        let Some(mode) = mode else {
            return Err(FsError::new(
                "history.not_found",
                format!("no history entry with id {id}"),
            ));
        };
        let word_count =
            counted_word_count(transcription_text, post_processed_text, mode.as_deref());
        tx.execute(
            "UPDATE transcription_history
             SET transcription_text = ?1, post_processed_text = ?2, word_count = ?3
             WHERE id = ?4",
            params![transcription_text, post_processed_text, word_count, id],
        )
        .map_err(|e| db_err("history.update_text", e))?;
        tx.commit().map_err(|e| db_err("history.update_commit", e))
    }

    /// Toggle the `saved` flag on one entry and return its new state.
    pub fn toggle_saved(&self, id: i32) -> Result<bool, FsError> {
        let conn = self.open_conn()?;
        let current: bool = conn
            .query_row(
                "SELECT saved FROM transcription_history WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .map_err(|e| db_err("history.toggle_read", e))?;
        let next = !current;
        conn.execute(
            "UPDATE transcription_history SET saved = ?1 WHERE id = ?2",
            params![next, id],
        )
        .map_err(|e| db_err("history.toggle_write", e))?;
        Ok(next)
    }

    /// Insert a statistics run synchronously.
    pub fn record_statistics(
        &self,
        run: &NewStatisticsRun,
    ) -> Result<StoredStatisticsRun, FsError> {
        let conn = self.open_conn()?;
        insert_stats_with_conn(&conn, run)
    }

    /// Compute full statistics summary including streaks, WPM, and per-(model, backend) percentiles.
    pub fn summarize_statistics(
        &self,
        range: StatisticsRange,
    ) -> Result<StatisticsSummary, FsError> {
        let conn = self.open_conn()?;
        summarize_stats_with_conn(&conn, range)
    }

    /// Per-day totals of the successful runs [`Self::summarize_statistics`] counts for
    /// `range`, oldest first, grouped by the UTC date each run started. Days without a
    /// run are absent.
    pub fn daily_statistics(&self, range: StatisticsRange) -> Result<Vec<DailyStatsRow>, FsError> {
        let conn = self.open_conn()?;
        daily_stats_with_conn(&conn, range)
    }

    /// Prune unsaved, non-file-import history rows according to `period`.
    pub fn prune_retention(
        &self,
        period: RecordingRetentionPeriod,
        preserve_limit: u32,
    ) -> Result<u32, FsError> {
        let conn = self.open_conn()?;
        prune_with_conn(&conn, &self.recordings_dir, period, preserve_limit)
    }
}

fn insert_entry_with_conn(
    conn: &Connection,
    new_entry: &NewHistoryEntry,
) -> Result<HistoryEntry, FsError> {
    let timestamp = new_entry
        .timestamp
        .unwrap_or_else(|| Utc::now().timestamp() as f64);
    let title = new_entry
        .title
        .clone()
        .unwrap_or_else(|| format_timestamp_title(timestamp));
    let extra_models_json = new_entry
        .extra_models
        .as_ref()
        .and_then(|m| serde_json::to_string(m).ok());
    let latency_receipt_json = new_entry
        .latency_receipt
        .as_ref()
        .and_then(|r| serde_json::to_string(r).ok());
    let candidates_json = new_entry
        .multi_stt_candidates
        .as_ref()
        .and_then(|c| serde_json::to_string(c).ok());
    let word_count = new_entry.word_count.or_else(|| {
        counted_word_count(
            &new_entry.transcription_text,
            new_entry.post_processed_text.as_deref(),
            new_entry.mode.as_deref(),
        )
    });

    conn.execute(
        "INSERT INTO transcription_history (
            file_name, timestamp, saved, title, transcription_text,
            post_processed_text, post_process_prompt, post_process_requested,
            model_id, engine, audio_duration_ms, speech_duration_ms,
            sample_rate_hz, word_count, transcription_latency_ms,
            post_processing_latency_ms, language, language_source,
            mode, extra_models, latency_receipt_json, multi_stt_candidates_json
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22)",
        params![
            &new_entry.file_name,
            timestamp as i64,
            new_entry.saved,
            &title,
            &new_entry.transcription_text,
            &new_entry.post_processed_text,
            &new_entry.post_process_prompt,
            new_entry.post_process_requested,
            &new_entry.model_id,
            &new_entry.engine,
            new_entry.audio_duration_ms,
            new_entry.speech_duration_ms,
            new_entry.sample_rate_hz,
            word_count,
            new_entry.transcription_latency_ms,
            new_entry.post_processing_latency_ms,
            &new_entry.language,
            new_entry.language_source.map(LanguageSource::as_str),
            &new_entry.mode,
            &extra_models_json,
            &latency_receipt_json,
            &candidates_json,
        ],
    )
    .map_err(|e| db_err("history.insert", e))?;

    Ok(HistoryEntry {
        id: conn.last_insert_rowid() as i32,
        file_name: new_entry.file_name.clone(),
        timestamp,
        saved: new_entry.saved,
        title,
        transcription_text: new_entry.transcription_text.clone(),
        post_processed_text: new_entry.post_processed_text.clone(),
        post_process_prompt: new_entry.post_process_prompt.clone(),
        post_process_requested: new_entry.post_process_requested,
        model_id: new_entry.model_id.clone(),
        engine: new_entry.engine.clone(),
        audio_duration_ms: new_entry.audio_duration_ms,
        speech_duration_ms: new_entry.speech_duration_ms,
        sample_rate_hz: new_entry.sample_rate_hz,
        word_count,
        transcription_latency_ms: new_entry.transcription_latency_ms,
        post_processing_latency_ms: new_entry.post_processing_latency_ms,
        language: new_entry.language.clone(),
        language_source: new_entry.language_source,
        mode: new_entry.mode.clone(),
        extra_models: new_entry.extra_models.clone(),
        latency_receipt: new_entry.latency_receipt,
        multi_stt_candidates: new_entry.multi_stt_candidates.clone(),
    })
}

fn delete_entries_and_files(
    conn: &Connection,
    recordings_dir: &Path,
    entries: &[(i32, String)],
) -> Result<u32, FsError> {
    if entries.is_empty() {
        return Ok(0);
    }
    let mut deleted = 0u32;
    for (id, file_name) in entries {
        conn.execute("DELETE FROM transcription_history WHERE id = ?1", [id])
            .map_err(|e| db_err("history.delete", e))?;
        deleted += 1;
        let path = recordings_dir.join(file_name);
        if path.exists()
            && let Err(e) = fs::remove_file(&path)
        {
            error!("Failed to remove recording {}: {e}", path.display());
        }
    }
    Ok(deleted)
}

fn prune_with_conn(
    conn: &Connection,
    recordings_dir: &Path,
    period: RecordingRetentionPeriod,
    preserve_limit: u32,
) -> Result<u32, FsError> {
    let entries: Vec<(i32, String)> = match period {
        RecordingRetentionPeriod::Never => return Ok(0),
        RecordingRetentionPeriod::PreserveLimit => {
            let mut stmt = conn
                .prepare(
                    "SELECT id, file_name FROM transcription_history
                     WHERE saved = 0 AND (mode IS NULL OR mode != 'file')
                     ORDER BY timestamp DESC, id DESC",
                )
                .map_err(|e| db_err("history.prune_query", e))?;
            let all = stmt
                .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
                .map_err(|e| db_err("history.prune_map", e))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| db_err("history.prune_row", e))?;
            if all.len() <= preserve_limit as usize {
                return Ok(0);
            }
            all.into_iter().skip(preserve_limit as usize).collect()
        }
        RecordingRetentionPeriod::Days3
        | RecordingRetentionPeriod::Weeks2
        | RecordingRetentionPeriod::Months3 => {
            let now = Utc::now();
            let cutoff = match period {
                RecordingRetentionPeriod::Days3 => now - chrono::Duration::days(3),
                RecordingRetentionPeriod::Weeks2 => now - chrono::Duration::weeks(2),
                RecordingRetentionPeriod::Months3 => {
                    now - chrono::Duration::days(DEFAULT_RETENTION_DAYS)
                }
                _ => return Ok(0),
            };
            let mut stmt = conn
                .prepare(
                    "SELECT id, file_name FROM transcription_history
                     WHERE timestamp < ?1 AND saved = 0 AND (mode IS NULL OR mode != 'file')",
                )
                .map_err(|e| db_err("history.prune_query", e))?;
            stmt.query_map([cutoff.timestamp()], |row| Ok((row.get(0)?, row.get(1)?)))
                .map_err(|e| db_err("history.prune_map", e))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| db_err("history.prune_row", e))?
        }
    };
    delete_entries_and_files(conn, recordings_dir, &entries)
}

fn map_stats_run(row: &Row<'_>) -> rusqlite::Result<StoredStatisticsRun> {
    let status_raw: String = row.get("status")?;
    let origin_raw: String = row.get("origin")?;
    let ppr_raw: i64 = row.get("post_processing_requested")?;
    let status = status_raw.parse().map_err(|e: String| {
        rusqlite::Error::FromSqlConversionFailure(3, SqlType::Text, e.into())
    })?;
    let origin = origin_raw.parse().map_err(|e: String| {
        rusqlite::Error::FromSqlConversionFailure(4, SqlType::Text, e.into())
    })?;
    let post_processing_requested = match ppr_raw {
        0 => false,
        1 => true,
        v => {
            return Err(rusqlite::Error::FromSqlConversionFailure(
                13,
                SqlType::Integer,
                format!("invalid post_processing_requested flag: {v}").into(),
            ));
        }
    };
    Ok(StoredStatisticsRun {
        id: row.get("id")?,
        started_at_ms: row.get("started_at_ms")?,
        completed_at_ms: row.get("completed_at_ms")?,
        status,
        origin,
        model_id: row.get("model_id")?,
        engine: row.get("engine")?,
        backend: row.get("backend")?,
        audio_duration_ms: row.get("audio_duration_ms")?,
        sample_rate_hz: row.get("sample_rate_hz")?,
        word_count: row.get("word_count")?,
        transcription_latency_ms: row.get("transcription_latency_ms")?,
        post_processing_latency_ms: row.get("post_processing_latency_ms")?,
        post_processing_requested,
        measurement_version: row.get("measurement_version")?,
        word_count_version: row.get("word_count_version")?,
        source_history_id: row.get("source_history_id")?,
    })
}

fn insert_stats_with_conn(
    conn: &Connection,
    run: &NewStatisticsRun,
) -> Result<StoredStatisticsRun, FsError> {
    validate_stats_run(run)?;
    conn.execute(
        "INSERT INTO transcription_statistics (
            started_at_ms, completed_at_ms, status, origin, model_id, engine, backend,
            audio_duration_ms, sample_rate_hz, word_count, transcription_latency_ms,
            post_processing_latency_ms, post_processing_requested, measurement_version,
            word_count_version, source_history_id
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        params![
            run.started_at_ms,
            run.completed_at_ms,
            run.status.as_str(),
            run.origin.as_str(),
            run.model_id,
            run.engine,
            run.backend,
            run.audio_duration_ms,
            run.sample_rate_hz,
            run.word_count,
            run.transcription_latency_ms,
            run.post_processing_latency_ms,
            run.post_processing_requested,
            run.measurement_version,
            run.word_count_version,
            run.source_history_id,
        ],
    )
    .map_err(|e| db_err("statistics.insert", e))?;
    let id = conn.last_insert_rowid();
    conn.query_row(
        "SELECT id, started_at_ms, completed_at_ms, status, origin, model_id, engine,
                backend, audio_duration_ms, sample_rate_hz, word_count,
                transcription_latency_ms, post_processing_latency_ms,
                post_processing_requested, measurement_version,
                word_count_version, source_history_id
         FROM transcription_statistics WHERE id = ?1",
        [id],
        map_stats_run,
    )
    .map_err(|e| db_err("statistics.fetch", e))
}

fn calculate_streak_with_conn(conn: &Connection) -> Result<i32, FsError> {
    let mut stmt = conn
        .prepare(
            "SELECT DISTINCT date(completed_at_ms / 1000, 'unixepoch', 'localtime') AS day
             FROM transcription_statistics
             WHERE status = 'success' AND completed_at_ms > 0
             ORDER BY day DESC",
        )
        .map_err(|e| db_err("statistics.streak_query", e))?;
    let days: Vec<String> = stmt
        .query_map([], |row| row.get(0))
        .map_err(|e| db_err("statistics.streak_map", e))?
        .filter_map(Result::ok)
        .collect();
    if days.is_empty() {
        return Ok(0);
    }
    let today = Local::now().format("%Y-%m-%d").to_string();
    let yesterday = (Local::now() - chrono::Duration::days(1))
        .format("%Y-%m-%d")
        .to_string();
    if days.first() != Some(&today) && days.first() != Some(&yesterday) {
        return Ok(0);
    }
    let mut streak = 1i32;
    for pair in days.windows(2) {
        if let (Ok(prev), Ok(curr)) = (
            NaiveDate::parse_from_str(&pair[0], "%Y-%m-%d"),
            NaiveDate::parse_from_str(&pair[1], "%Y-%m-%d"),
        ) && prev.signed_duration_since(curr).num_days() == 1
        {
            streak += 1;
        } else {
            break;
        }
    }
    Ok(streak)
}

fn summarize_stats_with_conn(
    conn: &Connection,
    range: StatisticsRange,
) -> Result<StatisticsSummary, FsError> {
    range.validate()?;
    let current_streak_days = calculate_streak_with_conn(conn).unwrap_or(0);

    let mut stmt = conn
        .prepare(
            "SELECT s.model_id,
                    s.backend,
                    s.word_count,
                    COALESCE(h.speech_duration_ms, s.audio_duration_ms) AS audio_ms,
                    s.transcription_latency_ms,
                    s.post_processing_latency_ms
             FROM transcription_statistics s
             LEFT JOIN transcription_history h ON s.source_history_id = h.id
             WHERE s.status = 'success' AND s.completed_at_ms >= ?1 AND s.completed_at_ms < ?2",
        )
        .map_err(|e| db_err("statistics.summarize_prepare", e))?;

    let mut count = 0i32;
    let mut total_words = 0i64;
    let mut total_audio_ms = 0.0f64;
    let mut tx_latencies = Vec::<f64>::new();
    let mut pp_latencies = Vec::<f64>::new();

    #[derive(Default)]
    struct GroupAgg {
        count: i32,
        words: i64,
        latencies: Vec<f64>,
        rtfs: Vec<f64>,
    }
    let mut groups: BTreeMap<(String, String), GroupAgg> = BTreeMap::new();

    let rows = stmt
        .query_map(params![range.start_ms, range.end_ms], |row| {
            Ok((
                row.get::<_, Option<String>>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, Option<f64>>(4)?,
                row.get::<_, Option<f64>>(5)?,
            ))
        })
        .map_err(|e| db_err("statistics.summarize_query", e))?;

    for row in rows {
        let (model_id, backend, words, audio_ms, tx_lat, pp_lat) =
            row.map_err(|e| db_err("statistics.summarize_row", e))?;
        count += 1;
        total_words += words;
        total_audio_ms += audio_ms;
        if let Some(ms) = tx_lat {
            tx_latencies.push(ms);
        }
        if let Some(ms) = pp_lat {
            pp_latencies.push(ms);
        }
        let key = (
            model_id.unwrap_or_else(|| "unknown".to_owned()),
            backend.unwrap_or_else(|| "unknown".to_owned()),
        );
        let agg = groups.entry(key).or_default();
        agg.count += 1;
        agg.words += words;
        if let Some(ms) = tx_lat {
            agg.latencies.push(ms);
            if audio_ms > 0.0 {
                agg.rtfs.push(ms / audio_ms);
            }
        }
    }

    let average_words = (count > 0).then_some(total_words as f64 / count as f64);
    let average_audio_duration_ms = (count > 0).then_some(total_audio_ms / count as f64);
    let approximate_words_per_minute =
        (total_audio_ms > 0.0).then_some(60_000.0 * total_words as f64 / total_audio_ms);

    let by_model_backend = groups
        .into_iter()
        .map(|((model_id, backend), mut agg)| {
            let transcription_latency = summarize_durations(&mut agg.latencies);
            agg.rtfs.sort_by(|a, b| a.total_cmp(b));
            let rtf_average = (!agg.rtfs.is_empty())
                .then(|| agg.rtfs.iter().sum::<f64>() / agg.rtfs.len() as f64);
            ModelBackendStats {
                model_id,
                backend,
                transcription_count: agg.count,
                total_words: agg.words,
                transcription_latency,
                rtf_average,
                rtf_p50: percentile_sorted(&agg.rtfs, 0.50),
                rtf_p95: percentile_sorted(&agg.rtfs, 0.95),
            }
        })
        .collect();

    Ok(StatisticsSummary {
        range,
        transcription_count: count,
        total_words,
        average_words,
        total_audio_duration_ms: total_audio_ms,
        average_audio_duration_ms,
        approximate_words_per_minute,
        current_streak_days,
        transcription_latency: summarize_durations(&mut tx_latencies),
        post_processing_latency: summarize_durations(&mut pp_latencies),
        by_model_backend,
    })
}

fn daily_stats_with_conn(
    conn: &Connection,
    range: StatisticsRange,
) -> Result<Vec<DailyStatsRow>, FsError> {
    range.validate()?;
    let mut stmt = conn
        .prepare(
            "SELECT strftime('%Y-%m-%d', s.started_at_ms / 1000, 'unixepoch') AS day,
                    COUNT(*),
                    SUM(s.word_count),
                    TOTAL(COALESCE(h.speech_duration_ms, s.audio_duration_ms))
             FROM transcription_statistics s
             LEFT JOIN transcription_history h ON s.source_history_id = h.id
             WHERE s.status = 'success' AND s.completed_at_ms >= ?1 AND s.completed_at_ms < ?2
             GROUP BY day
             ORDER BY day",
        )
        .map_err(|e| db_err("statistics.daily_prepare", e))?;
    let rows = stmt
        .query_map(params![range.start_ms, range.end_ms], |row| {
            let words = row.get::<_, i64>(2)?.max(0) as u64;
            let audio_ms: f64 = row.get(3)?;
            let avg_wpm = if audio_ms > 0.0 {
                (60_000.0 * words as f64 / audio_ms) as f32
            } else {
                0.0
            };
            Ok(DailyStatsRow {
                date: row.get(0)?,
                dictations: row.get(1)?,
                words,
                avg_wpm,
            })
        })
        .map_err(|e| db_err("statistics.daily_query", e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| db_err("statistics.daily_row", e))?;
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Off-hot-path background writer (HistoryWriter)
// ---------------------------------------------------------------------------

enum WriterCmd {
    SaveEntry(Box<NewHistoryEntry>),
    RecordStats(Box<NewStatisticsRun>),
    Prune {
        period: RecordingRetentionPeriod,
        preserve_limit: u32,
    },
    DeleteEntry {
        id: i32,
        done: SyncSender<Result<(), FsError>>,
    },
    ClearAll {
        done: SyncSender<Result<(), FsError>>,
    },
    Vacuum {
        done: Option<SyncSender<Result<(), FsError>>>,
    },
    Flush {
        done: SyncSender<()>,
    },
    Shutdown,
}

/// Non-blocking bounded-channel background writer for `history.db`.
///
/// The clipboard-paste hot path calls [`Self::try_save_entry`] and returns in
/// nanoseconds without ever touching disk or waiting on SQLite locks.
pub struct HistoryWriter {
    tx: Option<SyncSender<WriterCmd>>,
    handle: Option<JoinHandle<()>>,
    dropped: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
}

impl HistoryWriter {
    /// Spawn a dedicated `"fs-history-writer"` thread with a bounded queue.
    pub fn spawn(
        db_path: PathBuf,
        recordings_dir: PathBuf,
        queue_capacity: usize,
    ) -> Result<Self, FsError> {
        let cap = queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<WriterCmd>(cap);
        let dropped = Arc::new(AtomicU64::new(0));
        let errors = Arc::new(AtomicU64::new(0));
        let errors_bg = Arc::clone(&errors);

        let handle = thread::Builder::new()
            .name("fs-history-writer".to_owned())
            .spawn(move || {
                let mut conn = match Connection::open(&db_path) {
                    Ok(c) => c,
                    Err(e) => {
                        error!(
                            "fs-history-writer failed to open {}: {e}",
                            db_path.display()
                        );
                        errors_bg.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                };
                if let Err(e) =
                    configure_connection(&conn).and_then(|()| apply_migrations(&mut conn))
                {
                    error!(
                        "fs-history-writer failed to migrate {}: {e}",
                        db_path.display()
                    );
                    errors_bg.fetch_add(1, Ordering::Relaxed);
                    return;
                }

                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WriterCmd::SaveEntry(entry) => {
                            if let Err(e) = insert_entry_with_conn(&conn, &entry) {
                                error!("fs-history-writer save failed: {e}");
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        WriterCmd::RecordStats(run) => {
                            if let Err(e) = insert_stats_with_conn(&conn, &run) {
                                error!("fs-history-writer stats insert failed: {e}");
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        WriterCmd::Prune {
                            period,
                            preserve_limit,
                        } => {
                            if let Err(e) =
                                prune_with_conn(&conn, &recordings_dir, period, preserve_limit)
                            {
                                error!("fs-history-writer retention prune failed: {e}");
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        WriterCmd::DeleteEntry { id, done } => {
                            let res = (|| {
                                let file_name: Option<String> = conn
                                    .query_row(
                                        "SELECT file_name FROM transcription_history WHERE id = ?1",
                                        [id],
                                        |row| row.get(0),
                                    )
                                    .optional()
                                    .map_err(|e| db_err("history.delete_lookup", e))?;
                                if let Some(fname) = file_name {
                                    let _ = delete_entries_and_files(
                                        &conn,
                                        &recordings_dir,
                                        &[(id, fname)],
                                    )?;
                                }
                                Ok(())
                            })();
                            if res.is_err() {
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = done.send(res);
                        }
                        WriterCmd::ClearAll { done } => {
                            let res = (|| {
                                // Delete DB rows first so a database failure never loses audio files.
                                conn.execute("DELETE FROM transcription_history", [])
                                    .map_err(|e| db_err("history.clear", e))?;
                                if recordings_dir.exists()
                                    && let Ok(entries) = fs::read_dir(&recordings_dir)
                                {
                                    for entry in entries.flatten() {
                                        let p = entry.path();
                                        if p.is_dir() {
                                            let _ = fs::remove_dir_all(&p);
                                        } else {
                                            let _ = fs::remove_file(&p);
                                        }
                                    }
                                }
                                let _ = conn.execute("VACUUM", []);
                                Ok(())
                            })();
                            if res.is_err() {
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = done.send(res);
                        }
                        WriterCmd::Vacuum { done } => {
                            let res = conn
                                .execute("VACUUM", [])
                                .map(|_| ())
                                .map_err(|e| db_err("history.vacuum", e));
                            if res.is_err() {
                                errors_bg.fetch_add(1, Ordering::Relaxed);
                            }
                            if let Some(reply) = done {
                                let _ = reply.send(res);
                            }
                        }
                        WriterCmd::Flush { done } => {
                            let _ = done.send(());
                        }
                        WriterCmd::Shutdown => break,
                    }
                }
            })
            .map_err(|e| FsError::from_io("history.spawn", "failed to spawn writer thread", e))?;

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            dropped,
            errors,
        })
    }

    fn try_send(&self, cmd: WriterCmd) -> Result<(), FsError> {
        let Some(tx) = &self.tx else {
            return Err(FsError::new(
                "history.closed",
                "history writer is shut down",
            ));
        };
        match tx.try_send(cmd) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                Err(FsError::new(
                    "history.queue_full",
                    "history writer queue is full",
                ))
            }
            Err(TrySendError::Disconnected(_)) => Err(FsError::new(
                "history.disconnected",
                "history writer thread stopped",
            )),
        }
    }

    /// Enqueue a history entry save without blocking the caller.
    pub fn try_save_entry(&self, entry: NewHistoryEntry) -> Result<(), FsError> {
        self.try_send(WriterCmd::SaveEntry(Box::new(entry)))
    }

    /// Enqueue a statistics run insert without blocking the caller.
    pub fn try_record_stats(&self, run: NewStatisticsRun) -> Result<(), FsError> {
        self.try_send(WriterCmd::RecordStats(Box::new(run)))
    }

    /// Enqueue a retention pruning pass without blocking the caller.
    pub fn try_prune_retention(
        &self,
        period: RecordingRetentionPeriod,
        preserve_limit: u32,
    ) -> Result<(), FsError> {
        self.try_send(WriterCmd::Prune {
            period,
            preserve_limit,
        })
    }

    /// Enqueue a background `VACUUM` without blocking the caller.
    pub fn try_vacuum(&self) -> Result<(), FsError> {
        self.try_send(WriterCmd::Vacuum { done: None })
    }

    /// Wait until all previously queued commands have been processed.
    pub fn flush(&self, timeout: Duration) -> Result<(), FsError> {
        let Some(tx) = &self.tx else {
            return Ok(());
        };
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        tx.send(WriterCmd::Flush { done: done_tx })
            .map_err(|_| FsError::new("history.disconnected", "history writer stopped"))?;
        done_rx
            .recv_timeout(timeout)
            .map_err(|_| FsError::new("history.flush_timeout", "history writer flush timed out"))
    }

    /// Delete one entry and its WAV file on the writer thread and wait for completion.
    pub fn delete_entry(&self, id: i32, timeout: Duration) -> Result<(), FsError> {
        let Some(tx) = &self.tx else {
            return Err(FsError::new(
                "history.closed",
                "history writer is shut down",
            ));
        };
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        tx.send(WriterCmd::DeleteEntry { id, done: done_tx })
            .map_err(|_| FsError::new("history.disconnected", "history writer stopped"))?;
        done_rx
            .recv_timeout(timeout)
            .map_err(|_| FsError::new("history.timeout", "delete_entry timed out"))?
    }

    /// Clear all history entries and recordings, then VACUUM.
    pub fn clear_all(&self, timeout: Duration) -> Result<(), FsError> {
        let Some(tx) = &self.tx else {
            return Err(FsError::new(
                "history.closed",
                "history writer is shut down",
            ));
        };
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        tx.send(WriterCmd::ClearAll { done: done_tx })
            .map_err(|_| FsError::new("history.disconnected", "history writer stopped"))?;
        done_rx
            .recv_timeout(timeout)
            .map_err(|_| FsError::new("history.timeout", "clear_all timed out"))?
    }

    /// Number of commands dropped because the bounded queue was full.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Number of background SQLite errors encountered.
    #[must_use]
    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    /// Flush queued writes and join the background writer thread.
    pub fn shutdown(mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WriterCmd::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for HistoryWriter {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WriterCmd::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("fs-store-history-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn upgrades_v0110_schema_without_advancing_user_version_and_backfills_fts5() {
        let dir = temp_dir("v0110-compat");
        let db = dir.join("history.db");
        let recs = dir.join("recordings");

        // Simulate an existing v0.11.0 database before additive FTS5 / new columns.
        {
            let mut conn = Connection::open(&db).unwrap();
            migrations().to_latest(&mut conn).unwrap();
            conn.execute(
                "INSERT INTO transcription_history (file_name, timestamp, saved, title, transcription_text, model_id)
                 VALUES ('old.wav', 1000, 0, 'Architecture Review', 'quarterly roadmap discussion', 'parakeet-q8')",
                [],
            )
            .unwrap();
        }

        let store = HistoryStore::open(db.clone(), recs).unwrap();
        let conn = Connection::open(&db).unwrap();
        let user_version: i64 = conn
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(
            user_version,
            MIGRATIONS.len() as i64,
            "additive columns and FTS5 must not advance user_version"
        );
        for col in ADDED_COLUMNS {
            assert!(has_column(&conn, "transcription_history", col).unwrap());
        }

        let hits = store.search_entries("roadmap", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].entry.title, "Architecture Review");
        assert!(hits[0].snippet.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fts5_tracks_inserts_updates_and_handles_hostile_queries() {
        let dir = temp_dir("fts5");
        let store = HistoryStore::open(dir.join("history.db"), dir.join("recordings")).unwrap();

        let entry = store
            .save_entry(&NewHistoryEntry {
                file_name: "a.wav".to_owned(),
                title: Some("Café Meeting".to_owned()),
                transcription_text: "Discussed Kubernetes autoscaling".to_owned(),
                model_id: Some("tinyasr-en-es-it-pt".to_owned()),
                ..Default::default()
            })
            .unwrap();

        // Diacritic-insensitive unicode61 search + exact token matching.
        assert_eq!(store.search_entries("cafe", 10).unwrap().len(), 1);
        assert_eq!(store.search_entries("autoscaling", 10).unwrap().len(), 1);
        assert_eq!(store.search_entries("tinyasr", 10).unwrap().len(), 1);

        // Internal punctuation (contractions, decimals) and combining marks are preserved.
        let punct_entry = store
            .save_entry(&NewHistoryEntry {
                file_name: "p.wav".to_owned(),
                title: Some("Notes".to_owned()),
                transcription_text: "I don't forget Nemotron 3.5 नमस्ते".to_owned(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(build_fts_query("don't"), Some("\"don't\"".to_owned()));
        assert_eq!(build_fts_query("3.5"), Some("\"3.5\"".to_owned()));
        assert_eq!(build_fts_query("a\"b"), Some("\"a\"\"b\"".to_owned()));
        assert_eq!(store.search_entries("don't", 10).unwrap().len(), 1);
        assert_eq!(store.search_entries("3.5", 10).unwrap().len(), 1);
        assert_eq!(store.search_entries("नमस्ते", 10).unwrap().len(), 1);
        assert!(build_fts_query("  ::\"()***  ").is_none());
        let _ = store
            .search_entries("café: \"(meeting\" OR autoscal*", 10)
            .unwrap();
        let conn_clean = store.open_conn().unwrap();
        conn_clean
            .execute(
                "DELETE FROM transcription_history WHERE id = ?1",
                [punct_entry.id],
            )
            .unwrap();

        // Update trigger keeps FTS in sync.
        let conn = store.open_conn().unwrap();
        conn.execute(
            "UPDATE transcription_history SET transcription_text = 'Discussed Rust GPUI' WHERE id = ?1",
            [entry.id],
        )
        .unwrap();
        assert!(store.search_entries("autoscaling", 10).unwrap().is_empty());
        assert_eq!(store.search_entries("gpui", 10).unwrap().len(), 1);

        // Delete trigger removes row from FTS.
        conn.execute(
            "DELETE FROM transcription_history WHERE id = ?1",
            [entry.id],
        )
        .unwrap();
        assert!(store.search_entries("gpui", 10).unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_writer_flushes_entries_receipts_candidates_and_prunes_90d() {
        let dir = temp_dir("writer");
        let recs = dir.join("recordings");
        let store = HistoryStore::open(dir.join("history.db"), recs.clone()).unwrap();
        let writer = store.spawn_writer(DEFAULT_WRITER_QUEUE_CAPACITY).unwrap();

        let old_ts = (Utc::now() - chrono::Duration::days(120)).timestamp() as f64;
        fs::write(recs.join("old.wav"), b"old").unwrap();
        fs::write(recs.join("saved.wav"), b"saved").unwrap();
        fs::write(recs.join("imported.wav"), b"imported").unwrap();

        writer
            .try_save_entry(NewHistoryEntry {
                file_name: "old.wav".to_owned(),
                timestamp: Some(old_ts),
                saved: false,
                transcription_text: "expired dictation".to_owned(),
                ..Default::default()
            })
            .unwrap();
        writer
            .try_save_entry(NewHistoryEntry {
                file_name: "saved.wav".to_owned(),
                timestamp: Some(old_ts),
                saved: true,
                transcription_text: "pinned dictation".to_owned(),
                ..Default::default()
            })
            .unwrap();
        writer
            .try_save_entry(NewHistoryEntry {
                file_name: "imported.wav".to_owned(),
                timestamp: Some(old_ts),
                mode: Some("file".to_owned()),
                transcription_text: "imported audio".to_owned(),
                ..Default::default()
            })
            .unwrap();
        writer
            .try_save_entry(NewHistoryEntry {
                file_name: "recent.wav".to_owned(),
                transcription_text: "dump".to_owned(),
                post_processed_text: Some("clean merged output".to_owned()),
                mode: Some("multi_stt".to_owned()),
                language: Some("en".to_owned()),
                language_source: Some(LanguageSource::Detected),
                latency_receipt: Some(LatencyReceipt::from_timings(15, 2_000, 120, 8, 3)),
                multi_stt_candidates: Some(vec![MultiSttCandidate {
                    model_id: "whisper-large".to_owned(),
                    engine: Some("whisper".to_owned()),
                    text: "clean merged output".to_owned(),
                    latency_ms: Some(120.0),
                    error: None,
                    selected: true,
                }]),
                ..Default::default()
            })
            .unwrap();

        // Default retention is 90 days (never 5 entries).
        assert_eq!(
            RecordingRetentionPeriod::default(),
            RecordingRetentionPeriod::Months3
        );
        writer
            .try_prune_retention(RecordingRetentionPeriod::default(), 5)
            .unwrap();
        writer.flush(Duration::from_secs(5)).unwrap();
        assert_eq!(writer.error_count(), 0);
        assert_eq!(writer.dropped_count(), 0);

        let entries = store.get_entries(None, None).unwrap().entries;
        assert_eq!(entries.len(), 3);
        assert!(!recs.join("old.wav").exists());
        assert!(recs.join("saved.wav").exists());
        assert!(recs.join("imported.wav").exists());

        let recent = &entries[0];
        assert_eq!(recent.word_count, Some(3));
        assert_eq!(recent.language_source, Some(LanguageSource::Detected));
        assert_eq!(recent.latency_receipt.map(|r| r.transcribe_ms), Some(120));
        assert_eq!(recent.multi_stt_candidates.as_ref().map(Vec::len), Some(1));

        writer.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    fn success_run(
        started_at_ms: i64,
        audio_ms: i64,
        words: i64,
        source_history_id: Option<i64>,
    ) -> NewStatisticsRun {
        NewStatisticsRun {
            started_at_ms,
            completed_at_ms: started_at_ms + 100,
            status: StatisticsRunStatus::Success,
            origin: StatisticsRunOrigin::Normal,
            model_id: None,
            engine: None,
            backend: None,
            audio_duration_ms: Some(audio_ms),
            sample_rate_hz: Some(16_000),
            word_count: Some(words),
            transcription_latency_ms: Some(50),
            post_processing_latency_ms: None,
            post_processing_requested: false,
            measurement_version: 1,
            word_count_version: 1,
            source_history_id,
        }
    }

    #[test]
    fn daily_statistics_groups_successful_runs_by_utc_date() {
        let dir = temp_dir("daily");
        let store = HistoryStore::open(dir.join("history.db"), dir.join("recordings")).unwrap();
        const DAY_MS: i64 = 86_400_000;
        // 2027-01-01T00:00:00Z.
        let jan1 = 1_798_761_600_000_i64;

        // Speech time from the linked history row wins over the audio length.
        let entry = store
            .save_entry(&NewHistoryEntry {
                file_name: "d.wav".to_owned(),
                transcription_text: "spoken words".to_owned(),
                speech_duration_ms: Some(15_000.0),
                ..Default::default()
            })
            .unwrap();
        for run in [
            success_run(jan1 + DAY_MS - 1_000, 30_000, 30, Some(i64::from(entry.id))),
            success_run(jan1 + DAY_MS, 30_000, 40, None),
            success_run(jan1 + DAY_MS + 5_000, 30_000, 60, None),
        ] {
            store.record_statistics(&run).unwrap();
        }
        let mut failed = success_run(jan1 + 10, 30_000, 5, None);
        failed.status = StatisticsRunStatus::Failed;
        failed.transcription_latency_ms = None;
        store.record_statistics(&failed).unwrap();

        let rows = store
            .daily_statistics(StatisticsRange {
                start_ms: jan1 as f64,
                end_ms: (jan1 + 3 * DAY_MS) as f64,
            })
            .unwrap();
        assert_eq!(
            rows,
            vec![
                DailyStatsRow {
                    date: "2027-01-01".to_owned(),
                    dictations: 1,
                    words: 30,
                    avg_wpm: 120.0,
                },
                DailyStatsRow {
                    date: "2027-01-02".to_owned(),
                    dictations: 2,
                    words: 100,
                    avg_wpm: 100.0,
                },
            ]
        );

        let empty = StatisticsRange {
            start_ms: 0.0,
            end_ms: 1.0,
        };
        assert!(store.daily_statistics(empty).unwrap().is_empty());
        assert!(
            store
                .daily_statistics(StatisticsRange {
                    start_ms: 2.0,
                    end_ms: 1.0,
                })
                .is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn duration_summary_reports_p99() {
        let mut samples: Vec<f64> = (1..=100_i32).rev().map(f64::from).collect();
        let summary = summarize_durations(&mut samples);
        assert_eq!(summary.p50_ms, Some(51.0));
        assert_eq!(summary.p95_ms, Some(95.0));
        assert_eq!(summary.p99_ms, Some(99.0));
        assert_eq!(summarize_durations(&mut []).p99_ms, None);
    }

    #[test]
    fn update_entry_text_rewrites_row_word_count_and_search_index() {
        let dir = temp_dir("update-text");
        let store = HistoryStore::open(dir.join("history.db"), dir.join("recordings")).unwrap();
        let entry = store
            .save_entry(&NewHistoryEntry {
                file_name: "u.wav".to_owned(),
                title: Some("Standup".to_owned()),
                transcription_text: "kubernetes autoscaling".to_owned(),
                post_processed_text: Some("Kubernetes autoscaling.".to_owned()),
                mode: Some("multi_stt".to_owned()),
                ..Default::default()
            })
            .unwrap();

        store
            .update_entry_text(
                entry.id,
                "rust gpui shell",
                Some("A polished sentence here."),
            )
            .unwrap();
        let updated = store.get_entry_by_id(entry.id).unwrap().unwrap();
        assert_eq!(updated.transcription_text, "rust gpui shell");
        assert_eq!(
            updated.post_processed_text.as_deref(),
            Some("A polished sentence here.")
        );
        // Multi-STT rows count the merged text.
        assert_eq!(updated.word_count, Some(4));
        assert_eq!(updated.title, "Standup");
        assert_eq!(store.search_entries("gpui", 10).unwrap().len(), 1);
        assert_eq!(store.search_entries("polished", 10).unwrap().len(), 1);
        assert!(store.search_entries("autoscaling", 10).unwrap().is_empty());

        store.update_entry_text(entry.id, "just two", None).unwrap();
        let cleared = store.get_entry_by_id(entry.id).unwrap().unwrap();
        assert_eq!(cleared.post_processed_text, None);
        assert_eq!(cleared.word_count, Some(2));
        assert!(store.search_entries("polished", 10).unwrap().is_empty());

        assert!(store.update_entry_text(entry.id + 1, "x", None).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn statistics_summary_computes_percentiles_rtf_and_streak() {
        let dir = temp_dir("stats");
        let store = HistoryStore::open(dir.join("history.db"), dir.join("recordings")).unwrap();
        let now_ms = Utc::now().timestamp_millis();

        for (model, backend, latency, audio_ms, words) in [
            ("parakeet", "cuda", 100, 2_000, 10),
            ("parakeet", "cuda", 200, 2_000, 10),
            ("parakeet", "cuda", 400, 4_000, 20),
            ("tinyasr", "cpu", 300, 1_500, 6),
        ] {
            store
                .record_statistics(&NewStatisticsRun {
                    started_at_ms: now_ms - 500,
                    completed_at_ms: now_ms,
                    status: StatisticsRunStatus::Success,
                    origin: StatisticsRunOrigin::Normal,
                    model_id: Some(model.to_owned()),
                    engine: Some(model.to_owned()),
                    backend: Some(backend.to_owned()),
                    audio_duration_ms: Some(audio_ms),
                    sample_rate_hz: Some(16_000),
                    word_count: Some(words),
                    transcription_latency_ms: Some(latency),
                    post_processing_latency_ms: None,
                    post_processing_requested: false,
                    measurement_version: 1,
                    word_count_version: 1,
                    source_history_id: None,
                })
                .unwrap();
        }

        let summary = store
            .summarize_statistics(StatisticsRange {
                start_ms: (now_ms - 10_000) as f64,
                end_ms: (now_ms + 10_000) as f64,
            })
            .unwrap();

        assert_eq!(summary.transcription_count, 4);
        assert_eq!(summary.total_words, 46);
        assert_eq!(summary.current_streak_days, 1);
        assert_eq!(summary.transcription_latency.minimum_ms, Some(100.0));
        assert_eq!(summary.transcription_latency.maximum_ms, Some(400.0));
        assert!(summary.transcription_latency.p50_ms.is_some());
        assert!(summary.transcription_latency.p95_ms.is_some());
        assert_eq!(summary.transcription_latency.p99_ms, Some(400.0));
        assert_eq!(summary.by_model_backend.len(), 2);

        let parakeet = &summary.by_model_backend[0];
        assert_eq!(parakeet.model_id, "parakeet");
        assert_eq!(parakeet.backend, "cuda");
        assert_eq!(parakeet.rtf_p50, Some(0.1));
        assert_eq!(parakeet.rtf_p95, Some(0.1));

        let _ = fs::remove_dir_all(&dir);
    }
}
