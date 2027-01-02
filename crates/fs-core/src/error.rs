//! Structured errors and thread-safe fallback failure ledger.
//!
//! Inspired by Noodle's structured `Error` + `FailureLedger` discipline:
//! - Every [`FsError`] carries a stable dotted code (e.g. `"audio.device_open"`),
//!   a human-readable message, an optional actionable remedy, and an optional
//!   underlying source error.
//! - [`FailureLedger`] records every fallback rung in a thread-safe bounded ring
//!   so a silent fallback never masks root causes.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;

/// Boxed thread-safe error source.
type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Workspace result alias using [`FsError`].
pub type Result<T, E = FsError> = std::result::Result<T, E>;

/// Structured, machine-readable error with a stable dotted code, human message,
/// optional actionable remedy, and optional underlying cause.
pub struct FsError {
    code: Cow<'static, str>,
    message: String,
    remedy: Option<String>,
    source: Option<BoxError>,
}

impl FsError {
    /// Creates a new structured error with a stable dotted `code` and human `message`.
    #[must_use]
    pub fn new(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            remedy: None,
            source: None,
        }
    }

    /// Attaches an actionable remedy telling the user or operator how to fix the error.
    #[must_use]
    pub fn with_remedy(mut self, remedy: impl Into<String>) -> Self {
        self.remedy = Some(remedy.into());
        self
    }

    /// Attaches an underlying source error.
    #[must_use]
    pub fn with_source<E>(mut self, source: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        self.source = Some(Box::new(source));
        self
    }

    /// Prefixes the human message with additional context.
    #[must_use]
    pub fn context(mut self, context: impl fmt::Display) -> Self {
        self.message = format!("{context}: {}", self.message);
        self
    }

    /// Convenience constructor for I/O errors.
    #[must_use]
    pub fn from_io(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<String>,
        err: std::io::Error,
    ) -> Self {
        Self::new(code, message).with_source(err)
    }

    /// Stable dotted error code (e.g. `"audio.device_open"`).
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Human-readable error description.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Optional actionable remedy.
    #[must_use]
    pub fn remedy(&self) -> Option<&str> {
        self.remedy.as_deref()
    }
}

impl fmt::Debug for FsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FsError")
            .field("code", &self.code)
            .field("message", &self.message)
            .field("remedy", &self.remedy)
            .field("source", &self.source)
            .finish()
    }
}

impl fmt::Display for FsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)?;
        if let Some(remedy) = &self.remedy {
            write!(f, " — {remedy}")?;
        }
        Ok(())
    }
}

impl std::error::Error for FsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
    }
}

/// Default capacity (number of fallback records retained) for [`FailureLedger`].
pub const DEFAULT_LEDGER_CAPACITY: usize = 64;

/// Maximum UTF-8 character budget kept for a single rung identifier.
pub const MAX_RUNG_NAME_CHARS: usize = 48;

/// Maximum UTF-8 character budget kept for a single rung's failure reason.
pub const MAX_RUNG_NOTE_CHARS: usize = 120;

/// Maximum UTF-8 character budget for [`FailureLedger::format_detail`].
pub const MAX_LEDGER_DETAIL_CHARS: usize = 500;

/// One timestamped fallback event recorded in a [`FailureLedger`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureRecord {
    /// Unix epoch timestamp in milliseconds (UTC).
    pub timestamp_ms: i64,
    /// Name of the fallback rung that failed (e.g. `"cuda-backend"`, `"wasapi-exclusive"`).
    pub rung: String,
    /// Sanitized single-line reason the rung failed.
    pub reason: String,
}

impl FailureRecord {
    /// Converts `timestamp_ms` to a UTC [`DateTime`], when representable.
    #[must_use]
    pub fn timestamp_utc(&self) -> Option<DateTime<Utc>> {
        DateTime::from_timestamp_millis(self.timestamp_ms)
    }
}

/// Thread-safe bounded ring of `(timestamp, rung, reason)` fallback records.
///
/// Multi-rung subsystems (GPU backend selection, audio capture drivers, overlay
/// composition, paste strategies) record every failed rung here so fallback
/// silence is never a bug.
#[derive(Debug)]
pub struct FailureLedger {
    capacity: usize,
    entries: Mutex<VecDeque<FailureRecord>>,
}

impl Default for FailureLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl FailureLedger {
    /// Creates an empty ledger with [`DEFAULT_LEDGER_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_LEDGER_CAPACITY)
    }

    /// Creates an empty ledger retaining at most `capacity` (minimum 1) records.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            entries: Mutex::new(VecDeque::with_capacity(capacity.min(64))),
        }
    }

    /// Records a failed rung stamped with the current UTC time.
    pub fn record(&self, rung: impl Into<String>, reason: impl fmt::Display) {
        self.record_at(Utc::now().timestamp_millis(), rung, reason);
    }

    /// Records a failed rung with an explicit Unix epoch millisecond timestamp.
    pub fn record_at(&self, timestamp_ms: i64, rung: impl Into<String>, reason: impl fmt::Display) {
        let rung = sanitize_single_line(&rung.into(), MAX_RUNG_NAME_CHARS);
        let rung = if rung.is_empty() {
            "unknown".to_owned()
        } else {
            rung
        };
        let raw_reason = reason.to_string();
        let redacted_reason = crate::secret::redact_secrets(&raw_reason);
        let reason = sanitize_single_line(&redacted_reason, MAX_RUNG_NOTE_CHARS);
        let reason = if reason.is_empty() {
            "failed".to_owned()
        } else {
            reason
        };

        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(FailureRecord {
            timestamp_ms,
            rung,
            reason,
        });
    }

    /// Returns a chronological snapshot of all retained records.
    #[must_use]
    pub fn snapshot(&self) -> Vec<FailureRecord> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect()
    }

    /// Number of retained records.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.len()
    }

    /// Whether the ledger currently holds zero records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Configured ring capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears all retained records.
    pub fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    /// Formats retained records into a single bounded diagnostic line, or `None` when empty.
    #[must_use]
    pub fn format_detail(&self) -> Option<String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() {
            return None;
        }
        let mut out = String::new();
        for (idx, record) in guard.iter().enumerate() {
            let entry = format!("{}: {}", record.rung, record.reason);
            let sep = if idx == 0 { "" } else { "; " };
            let candidate_len = out.chars().count() + sep.chars().count() + entry.chars().count();
            if candidate_len > MAX_LEDGER_DETAIL_CHARS {
                let remaining = guard.len() - idx;
                let suffix = format!(" (+{remaining} more)");
                let budget = MAX_LEDGER_DETAIL_CHARS.saturating_sub(suffix.chars().count());
                out = out.chars().take(budget).collect();
                out.push_str(&suffix);
                break;
            }
            out.push_str(sep);
            out.push_str(&entry);
        }
        Some(out)
    }
}

/// Collapses control characters and whitespace runs to single spaces and clips to `max_chars`.
fn sanitize_single_line(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = if ch.is_control() || ch.is_whitespace() {
            ' '
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_owned()
    } else if max_chars <= 1 {
        trimmed.chars().take(max_chars).collect()
    } else {
        let mut clipped: String = trimmed.chars().take(max_chars - 1).collect();
        clipped.push('…');
        clipped
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as StdError;
    use std::sync::Arc;

    #[test]
    fn fs_error_formats_code_message_remedy_and_source() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "device missing");
        let err = FsError::from_io("audio.device_open", "could not open mic", io_err)
            .with_remedy("Select another input device in Settings");

        assert_eq!(err.code(), "audio.device_open");
        assert_eq!(err.message(), "could not open mic");
        assert_eq!(
            err.remedy(),
            Some("Select another input device in Settings")
        );
        assert!(err.source().is_some());
        assert_eq!(
            err.to_string(),
            "[audio.device_open] could not open mic — Select another input device in Settings"
        );
    }

    #[test]
    fn failure_ledger_evicts_oldest_when_full_and_sanitizes() {
        let ledger = FailureLedger::with_capacity(2);
        assert!(ledger.is_empty());
        assert_eq!(ledger.format_detail(), None);

        ledger.record_at(1000, "cuda", "driver\ntoo\told");
        ledger.record_at(2000, "vulkan", "extension missing");
        ledger.record_at(3000, "cpu", "fallback active");

        assert_eq!(ledger.len(), 2);
        let snap = ledger.snapshot();
        assert_eq!(snap[0].timestamp_ms, 2000);
        assert_eq!(snap[0].rung, "vulkan");
        assert_eq!(snap[1].timestamp_ms, 3000);
        assert_eq!(snap[1].rung, "cpu");
        assert_eq!(
            ledger.format_detail().as_deref(),
            Some("vulkan: extension missing; cpu: fallback active")
        );
    }

    #[test]
    fn failure_ledger_is_thread_safe_and_bounded() {
        let ledger = Arc::new(FailureLedger::with_capacity(8));
        let mut handles = Vec::new();
        for t in 0..4 {
            let l = Arc::clone(&ledger);
            handles.push(std::thread::spawn(move || {
                for i in 0..10 {
                    l.record(format!("rung-{t}-{i}"), "x".repeat(200));
                }
            }));
        }
        for h in handles {
            h.join().expect("thread finished");
        }
        assert_eq!(ledger.len(), 8);
        for rec in ledger.snapshot() {
            assert!(rec.reason.chars().count() <= MAX_RUNG_NOTE_CHARS);
        }
        let detail = ledger.format_detail().expect("non-empty detail");
        assert!(detail.chars().count() <= MAX_LEDGER_DETAIL_CHARS);
    }
}
