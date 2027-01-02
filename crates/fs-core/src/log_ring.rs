//! Lock-free 256 KiB in-memory flight recorder ring and control-byte sanitizer.
//!
//! Designed to back total-capture `Trace` logging across `fs-platform` and app
//! binaries without ever blocking the audio or UI threads on a mutex.

use log::Level;
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Default in-memory ring buffer size: 256 KiB.
pub const FLIGHT_RECORDER_BYTES: usize = 256 * 1024;

static ANSI_CSI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]").expect("valid ANSI CSI regex"));

/// Strips ANSI escape sequences and control characters from a log line so
/// terminal escapes or embedded newlines cannot spoof or corrupt log output.
///
/// Replaces `\r`, `\n`, and `\t` with ASCII spaces and removes all other
/// Unicode control characters. Returns [`Cow::Borrowed`] on the fast path when
/// `input` contains no control characters.
#[must_use]
pub fn sanitize_control_bytes(input: &str) -> Cow<'_, str> {
    if !input.chars().any(char::is_control) {
        return Cow::Borrowed(input);
    }

    let stripped_ansi = if input.contains('\x1b') {
        ANSI_CSI_RE.replace_all(input, "")
    } else {
        Cow::Borrowed(input)
    };

    let mut out = String::with_capacity(stripped_ansi.len());
    for ch in stripped_ansi.chars() {
        match ch {
            '\r' | '\n' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    Cow::Owned(out)
}

/// Maps a [`log::Level`] to its fixed index in [`FlightRecorder::level_counts`]:
/// `[Error, Warn, Info, Debug, Trace]`.
#[must_use]
pub const fn level_index(level: Level) -> usize {
    match level {
        Level::Error => 0,
        Level::Warn => 1,
        Level::Info => 2,
        Level::Debug => 3,
        Level::Trace => 4,
    }
}

/// Lock-free, fixed-memory in-memory ring buffer of sanitized log lines plus
/// atomic per-severity record counters.
pub struct FlightRecorder {
    buf: Box<[AtomicU8]>,
    capacity: usize,
    write_pos: AtomicU64,
    level_counts: [AtomicU64; 5],
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl FlightRecorder {
    /// Creates a new lock-free flight recorder backed by [`FLIGHT_RECORDER_BYTES`] (256 KiB).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(FLIGHT_RECORDER_BYTES)
    }

    /// Creates a flight recorder with a custom byte capacity (minimum 16 bytes).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.max(16);
        let buf: Vec<AtomicU8> = (0..capacity).map(|_| AtomicU8::new(0)).collect();
        Self {
            buf: buf.into_boxed_slice(),
            capacity,
            write_pos: AtomicU64::new(0),
            level_counts: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Configured ring buffer capacity in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Total bytes written since creation (monotonically increasing).
    #[must_use]
    pub fn total_bytes_written(&self) -> u64 {
        self.write_pos.load(Ordering::Acquire)
    }

    /// Atomic record counts indexed as `[Error, Warn, Info, Debug, Trace]`.
    #[must_use]
    pub fn level_counts(&self) -> [u64; 5] {
        [
            self.level_counts[0].load(Ordering::Relaxed),
            self.level_counts[1].load(Ordering::Relaxed),
            self.level_counts[2].load(Ordering::Relaxed),
            self.level_counts[3].load(Ordering::Relaxed),
            self.level_counts[4].load(Ordering::Relaxed),
        ]
    }

    /// Sanitizes and appends a log line to the ring buffer without taking any locks.
    pub fn push(&self, level: Level, line: &str) {
        self.level_counts[level_index(level)].fetch_add(1, Ordering::Relaxed);

        let sanitized = sanitize_control_bytes(line);
        let raw = sanitized.as_bytes();
        // Keep at most `capacity - 1` bytes of payload plus trailing newline.
        let payload = if raw.len() >= self.capacity {
            &raw[raw.len() - (self.capacity - 1)..]
        } else {
            raw
        };
        let total_len = payload.len() + 1;
        let start = self.write_pos.fetch_add(total_len as u64, Ordering::AcqRel);

        for (offset, &byte) in payload.iter().enumerate() {
            let idx = ((start as usize).wrapping_add(offset)) % self.capacity;
            self.buf[idx].store(byte, Ordering::Relaxed);
        }
        let nl_idx = ((start as usize).wrapping_add(payload.len())) % self.capacity;
        self.buf[nl_idx].store(b'\n', Ordering::Release);
    }

    /// Captures the retained tail of the ring buffer as a UTF-8 string.
    ///
    /// When the ring has wrapped, drops any truncated leading partial line up to
    /// the first newline (only when further bytes follow) so diagnostics begin cleanly
    /// on a record boundary. Because writes are lock-free, a concurrent snapshot taken
    /// mid-push may observe torn bytes; any NUL bytes from uninitialized slots are stripped.
    #[must_use]
    pub fn snapshot(&self) -> String {
        let end = self.write_pos.load(Ordering::Acquire);
        if end == 0 {
            return String::new();
        }
        let wrapped = end > self.capacity as u64;
        let len = (end as usize).min(self.capacity);
        let start = end.saturating_sub(len as u64);

        let mut bytes = Vec::with_capacity(len);
        for offset in 0..len {
            let idx = ((start as usize).wrapping_add(offset)) % self.capacity;
            let b = self.buf[idx].load(Ordering::Relaxed);
            if b != 0 {
                bytes.push(b);
            }
        }

        let slice = if wrapped {
            if let Some(pos) = bytes.iter().position(|&b| b == b'\n')
                && pos + 1 < bytes.len()
            {
                &bytes[pos + 1..]
            } else {
                &bytes[..]
            }
        } else {
            &bytes[..]
        };

        String::from_utf8_lossy(slice).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn sanitize_control_bytes_strips_ansi_and_controls() {
        assert!(matches!(
            sanitize_control_bytes("plain log line"),
            Cow::Borrowed("plain log line")
        ));
        assert_eq!(
            sanitize_control_bytes("\x1b[31merror\x1b[0m\r\nnext\tcol\x00\x07"),
            "error  next col"
        );
    }

    #[test]
    fn flight_recorder_tracks_levels_and_wraps_cleanly() {
        let ring = FlightRecorder::with_capacity(64);
        assert_eq!(ring.snapshot(), "");
        assert_eq!(ring.level_counts(), [0, 0, 0, 0, 0]);

        ring.push(Level::Error, "err-1");
        ring.push(Level::Warn, "warn-1");
        ring.push(Level::Info, "info-1");
        ring.push(Level::Debug, "dbg-1");
        ring.push(Level::Trace, "trace-1");

        assert_eq!(ring.level_counts(), [1, 1, 1, 1, 1]);
        let snap = ring.snapshot();
        assert!(snap.contains("err-1\n"));
        assert!(snap.contains("trace-1\n"));

        // Push enough lines to wrap the 64-byte ring several times.
        for i in 0..20 {
            ring.push(Level::Info, &format!("record-{i:02}"));
        }
        assert_eq!(ring.level_counts(), [1, 1, 21, 1, 1]);
        let wrapped = ring.snapshot();
        assert!(wrapped.contains("record-19\n"), "got: {wrapped:?}");
        assert!(!wrapped.contains("err-1"), "old record should be evicted");
        assert!(wrapped.len() <= 64);
    }

    #[test]
    fn flight_recorder_default_is_256_kib_and_concurrent_safe() {
        let ring = Arc::new(FlightRecorder::new());
        assert_eq!(ring.capacity(), FLIGHT_RECORDER_BYTES);

        let mut threads = Vec::new();
        for t in 0..4 {
            let r = Arc::clone(&ring);
            threads.push(std::thread::spawn(move || {
                for i in 0..50 {
                    r.push(Level::Trace, &format!("t{t}-msg-{i}"));
                }
            }));
        }
        for handle in threads {
            handle.join().expect("thread finished");
        }
        assert_eq!(ring.level_counts(), [0, 0, 0, 0, 200]);
        assert!(!ring.snapshot().is_empty());
    }
}
