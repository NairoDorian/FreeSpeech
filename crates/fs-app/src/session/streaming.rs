//! Live streaming & Multi-STT streaming snapshot coordinator.
//!
//! Enforces a hard **<= 30 Hz** throttle (`MIN_EMIT_INTERVAL = 33 ms`) on
//! intermediate updates while always delivering terminal/final snapshots
//! immediately so the overlay and Live Canvas stay fluid without flooding the
//! UI thread.

use std::sync::Arc;
use std::time::{Duration, Instant};

use fs_core::LatencyReceipt;
use serde::{Deserialize, Serialize};

use super::direct_stream::join_committed_and_partial;

/// Minimum spacing between non-final live stream snapshots (strict `<= 30 Hz` ceiling).
pub const MIN_EMIT_INTERVAL: Duration = Duration::from_nanos(33_333_334);

/// Lifecycle state of one Multi-STT slot during a live streaming take.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "error", rename_all = "snake_case")]
pub enum MultiSttSlotStatus {
    #[default]
    Pending,
    Streaming,
    Done,
    Failed(String),
}

/// Snapshot of a single Multi-STT recognizer slot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiSttSlotSnapshot {
    pub model_id: String,
    pub label: String,
    pub text: String,
    pub status: MultiSttSlotStatus,
}

/// Live transcript & Multi-STT progress delivered to UI surfaces (Overlay &
/// Live Canvas).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveStreamSnapshot {
    pub committed_text: String,
    pub partial_text: String,
    pub elapsed_ms: u64,
    pub word_count: usize,
    pub wpm: Option<f32>,
    pub multi_stt_slots: Vec<MultiSttSlotSnapshot>,
    pub merged_text: Option<String>,
    pub failed_chunks: u32,
}

impl LiveStreamSnapshot {
    /// Returns the user-visible text for this snapshot: `merged_text` when
    /// present and non-empty, otherwise `committed_text` joined with
    /// `partial_text`.
    #[must_use]
    pub fn display_text(&self) -> String {
        if let Some(merged) = self.merged_text.as_deref().filter(|s| !s.is_empty()) {
            return merged.to_owned();
        }
        join_committed_and_partial(&self.committed_text, &self.partial_text)
    }

    /// Counts whitespace-delimited words across `committed` and `partial`.
    #[must_use]
    pub fn compute_word_count(committed: &str, partial: &str) -> usize {
        committed.split_whitespace().count() + partial.split_whitespace().count()
    }

    /// Computes live words-per-minute when both `word_count` and `elapsed_ms`
    /// are non-zero.
    #[must_use]
    pub fn compute_wpm(word_count: usize, elapsed_ms: u64) -> Option<f32> {
        if word_count == 0 || elapsed_ms == 0 {
            return None;
        }
        Some(LatencyReceipt::compute_wpm(word_count, elapsed_ms))
    }
}

/// Callback registered by the host app to forward live streaming updates to
/// `OverlayWindow` and `LiveCanvasView`.
pub type LiveStreamSink = Arc<dyn Fn(LiveStreamSnapshot) + Send + Sync>;

/// Throttled emitter enforcing `<= 30 Hz` (`MIN_EMIT_INTERVAL`) on intermediate
/// snapshots while delivering terminal/final snapshots immediately.
pub struct LiveStreamEmitter {
    sink: Option<LiveStreamSink>,
    min_interval: Duration,
    last_emit: Option<Instant>,
    pending: Option<LiveStreamSnapshot>,
    emitted_count: u64,
    throttled_count: u64,
}

impl Default for LiveStreamEmitter {
    fn default() -> Self {
        Self::new(None)
    }
}

impl LiveStreamEmitter {
    #[must_use]
    pub fn new(sink: Option<LiveStreamSink>) -> Self {
        Self::with_min_interval(sink, MIN_EMIT_INTERVAL)
    }

    #[must_use]
    pub fn with_min_interval(sink: Option<LiveStreamSink>, min_interval: Duration) -> Self {
        Self {
            sink,
            min_interval,
            last_emit: None,
            pending: None,
            emitted_count: 0,
            throttled_count: 0,
        }
    }

    pub fn set_sink(&mut self, sink: Option<LiveStreamSink>) {
        self.sink = sink;
    }

    #[must_use]
    pub fn sink(&self) -> Option<&LiveStreamSink> {
        self.sink.as_ref()
    }

    #[must_use]
    pub fn emitted_count(&self) -> u64 {
        self.emitted_count
    }

    #[must_use]
    pub fn throttled_count(&self) -> u64 {
        self.throttled_count
    }

    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Resets throttle timestamps and drops any queued intermediate snapshot
    /// between takes.
    pub fn reset(&mut self) {
        self.last_emit = None;
        self.pending = None;
    }

    /// Emits an intermediate snapshot if `min_interval` has elapsed since the
    /// last delivery; otherwise coalesces it as pending. Returns `true` when
    /// delivered immediately.
    pub fn emit(&mut self, snapshot: LiveStreamSnapshot, now: Instant) -> bool {
        if self
            .last_emit
            .is_some_and(|last| now.saturating_duration_since(last) < self.min_interval)
        {
            self.pending = Some(snapshot);
            self.throttled_count += 1;
            return false;
        }
        self.deliver(snapshot, now)
    }

    /// Always delivers a terminal/final snapshot immediately, bypassing the
    /// throttle window and clearing any stale pending update.
    pub fn emit_final(&mut self, snapshot: LiveStreamSnapshot, now: Instant) -> bool {
        self.deliver(snapshot, now)
    }

    /// Delivers a coalesced pending snapshot if `min_interval` has now elapsed.
    pub fn flush_if_due(&mut self, now: Instant) -> bool {
        if self.pending.is_none()
            || self
                .last_emit
                .is_some_and(|last| now.saturating_duration_since(last) < self.min_interval)
        {
            return false;
        }
        self.pending
            .take()
            .is_some_and(|snapshot| self.deliver(snapshot, now))
    }

    /// Immediately flushes any pending snapshot without waiting for the
    /// throttle window.
    pub fn flush(&mut self, now: Instant) -> bool {
        match self.pending.take() {
            Some(snapshot) => self.deliver(snapshot, now),
            None => false,
        }
    }

    fn deliver(&mut self, snapshot: LiveStreamSnapshot, now: Instant) -> bool {
        self.pending = None;
        self.last_emit = Some(now);
        let Some(sink) = &self.sink else {
            return false;
        };
        self.emitted_count += 1;
        sink(snapshot);
        true
    }
}

/// Coordinates primary streaming text and parallel Multi-STT slot snapshots
/// through a throttled [`LiveStreamEmitter`].
pub struct MultiSttStreamCoordinator {
    started_at: Instant,
    committed_text: String,
    partial_text: String,
    slots: Vec<MultiSttSlotSnapshot>,
    merged_text: Option<String>,
    failed_chunks: u32,
    emitter: LiveStreamEmitter,
}

impl MultiSttStreamCoordinator {
    /// Creates a coordinator for a take starting at `started_at` with initial
    /// Multi-STT slot descriptors `(model_id, label)` in `Pending` state.
    #[must_use]
    pub fn new(
        slots: Vec<(String, String)>,
        started_at: Instant,
        sink: Option<LiveStreamSink>,
    ) -> Self {
        let slots = slots
            .into_iter()
            .map(|(model_id, label)| MultiSttSlotSnapshot {
                model_id,
                label,
                text: String::new(),
                status: MultiSttSlotStatus::Pending,
            })
            .collect();
        Self {
            started_at,
            committed_text: String::new(),
            partial_text: String::new(),
            slots,
            merged_text: None,
            failed_chunks: 0,
            emitter: LiveStreamEmitter::new(sink),
        }
    }

    #[must_use]
    pub fn emitter(&self) -> &LiveStreamEmitter {
        &self.emitter
    }

    pub fn emitter_mut(&mut self) -> &mut LiveStreamEmitter {
        &mut self.emitter
    }

    /// Builds a point-in-time [`LiveStreamSnapshot`] at `now`.
    #[must_use]
    pub fn snapshot(&self, now: Instant) -> LiveStreamSnapshot {
        let elapsed_ms = u64::try_from(now.saturating_duration_since(self.started_at).as_millis())
            .unwrap_or(u64::MAX);
        let word_count = match self.merged_text.as_deref().filter(|s| !s.is_empty()) {
            Some(merged) => merged.split_whitespace().count(),
            None => {
                LiveStreamSnapshot::compute_word_count(&self.committed_text, &self.partial_text)
            }
        };
        LiveStreamSnapshot {
            committed_text: self.committed_text.clone(),
            partial_text: self.partial_text.clone(),
            elapsed_ms,
            word_count,
            wpm: LiveStreamSnapshot::compute_wpm(word_count, elapsed_ms),
            multi_stt_slots: self.slots.clone(),
            merged_text: self.merged_text.clone(),
            failed_chunks: self.failed_chunks,
        }
    }

    /// Updates primary committed and partial text and emits a throttled update.
    pub fn update_primary(
        &mut self,
        committed: impl Into<String>,
        partial: impl Into<String>,
        now: Instant,
    ) -> bool {
        self.committed_text = committed.into();
        self.partial_text = partial.into();
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Marks `slot_index` as actively streaming with its latest text.
    pub fn mark_slot_streaming(
        &mut self,
        slot_index: usize,
        text: impl Into<String>,
        now: Instant,
    ) -> bool {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return false;
        };
        slot.text = text.into();
        slot.status = MultiSttSlotStatus::Streaming;
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Marks `slot_index` as finished with its final transcript.
    pub fn mark_slot_done(
        &mut self,
        slot_index: usize,
        text: impl Into<String>,
        now: Instant,
    ) -> bool {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return false;
        };
        slot.text = text.into();
        slot.status = MultiSttSlotStatus::Done;
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Marks `slot_index` as failed with an error description.
    pub fn mark_slot_failed(
        &mut self,
        slot_index: usize,
        error: impl Into<String>,
        now: Instant,
    ) -> bool {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return false;
        };
        slot.status = MultiSttSlotStatus::Failed(error.into());
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Increments the failed streaming chunk counter and emits a throttled update.
    pub fn record_failed_chunk(&mut self, now: Instant) -> bool {
        self.failed_chunks = self.failed_chunks.saturating_add(1);
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Sets the latest merged transcript and emits a throttled update.
    pub fn set_merged_text(&mut self, merged: impl Into<String>, now: Instant) -> bool {
        self.merged_text = Some(merged.into());
        let snap = self.snapshot(now);
        self.emitter.emit(snap, now)
    }

    /// Commits the final text (and optional merged text) and delivers a
    /// terminal snapshot immediately, bypassing the throttle.
    pub fn finalize(
        &mut self,
        final_committed: impl Into<String>,
        merged: Option<String>,
        now: Instant,
    ) -> LiveStreamSnapshot {
        self.committed_text = final_committed.into();
        self.partial_text.clear();
        if merged.is_some() {
            self.merged_text = merged;
        }
        let snap = self.snapshot(now);
        self.emitter.emit_final(snap.clone(), now);
        snap
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn recording_sink() -> (LiveStreamSink, Arc<Mutex<Vec<LiveStreamSnapshot>>>) {
        let received = Arc::new(Mutex::new(Vec::new()));
        let store = Arc::clone(&received);
        let sink: LiveStreamSink = Arc::new(move |snap| {
            store.lock().unwrap().push(snap);
        });
        (sink, received)
    }

    #[test]
    fn emitter_enforces_30hz_throttle_and_flushes_immediately_on_final() {
        let (sink, received) = recording_sink();
        let mut emitter = LiveStreamEmitter::new(Some(sink));
        let t0 = Instant::now();

        let snap = |text: &str| LiveStreamSnapshot {
            partial_text: text.to_owned(),
            ..LiveStreamSnapshot::default()
        };

        // First frame delivers immediately.
        assert!(emitter.emit(snap("a"), t0));
        // Frames inside the 33ms window are coalesced, not emitted.
        assert!(!emitter.emit(snap("ab"), t0 + Duration::from_millis(10)));
        assert!(!emitter.emit(snap("abc"), t0 + Duration::from_millis(20)));
        assert!(!emitter.emit(snap("abcd"), t0 + Duration::from_millis(32)));
        assert!(emitter.has_pending());
        assert_eq!(emitter.throttled_count(), 3);

        // Once 33ms elapses, the next frame emits.
        assert!(emitter.emit(snap("abcde"), t0 + MIN_EMIT_INTERVAL));
        assert!(!emitter.has_pending());

        // Final frame delivers immediately even 1ms after the previous emit.
        assert!(emitter.emit_final(
            snap("final"),
            t0 + MIN_EMIT_INTERVAL + Duration::from_millis(1)
        ));

        let log = received.lock().unwrap();
        let texts: Vec<&str> = log.iter().map(|s| s.partial_text.as_str()).collect();
        assert_eq!(texts, ["a", "abcde", "final"]);
        assert_eq!(emitter.emitted_count(), 3);
    }

    #[test]
    fn multi_stt_coordinator_tracks_slot_transitions_wpm_and_final_flush() {
        let (sink, received) = recording_sink();
        let t0 = Instant::now();
        let mut coord = MultiSttStreamCoordinator::new(
            vec![
                ("whisper".to_owned(), "Primary".to_owned()),
                ("parakeet".to_owned(), "Model 2".to_owned()),
                ("canary".to_owned(), "Model 3".to_owned()),
            ],
            t0,
            Some(sink),
        );

        let snap0 = coord.snapshot(t0);
        assert_eq!(snap0.multi_stt_slots.len(), 3);
        assert!(
            snap0
                .multi_stt_slots
                .iter()
                .all(|s| s.status == MultiSttSlotStatus::Pending)
        );
        assert_eq!(snap0.wpm, None);

        // Advance past throttle between transitions.
        let t1 = t0 + Duration::from_secs(2);
        assert!(coord.update_primary("hello", "world", t1));
        let t2 = t1 + Duration::from_millis(40);
        assert!(coord.mark_slot_streaming(0, "hello world", t2));
        let t3 = t2 + Duration::from_millis(40);
        assert!(coord.mark_slot_done(1, "hello world!", t3));
        let t4 = t3 + Duration::from_millis(40);
        assert!(coord.mark_slot_failed(2, "VRAM exhausted", t4));
        let t5 = t4 + Duration::from_millis(40);
        assert!(coord.record_failed_chunk(t5));

        // Finalize immediately 1ms later (must bypass throttle).
        let t_final = t5 + Duration::from_millis(1);
        let final_snap = coord.finalize("hello world", Some("Hello, world!".to_owned()), t_final);
        assert_eq!(final_snap.committed_text, "hello world");
        assert_eq!(final_snap.partial_text, "");
        assert_eq!(final_snap.merged_text.as_deref(), Some("Hello, world!"));
        assert_eq!(final_snap.display_text(), "Hello, world!");
        assert_eq!(final_snap.word_count, 2);
        assert!(final_snap.wpm.is_some_and(|w| w > 50.0 && w < 70.0));
        assert_eq!(final_snap.failed_chunks, 1);
        assert_eq!(
            final_snap.multi_stt_slots[0].status,
            MultiSttSlotStatus::Streaming
        );
        assert_eq!(
            final_snap.multi_stt_slots[1].status,
            MultiSttSlotStatus::Done
        );
        assert_eq!(
            final_snap.multi_stt_slots[2].status,
            MultiSttSlotStatus::Failed("VRAM exhausted".to_owned())
        );

        let log = received.lock().unwrap();
        assert_eq!(log.last().unwrap(), &final_snap);
    }
}
