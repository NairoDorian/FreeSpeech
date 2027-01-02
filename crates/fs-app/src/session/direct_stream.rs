//! Pure, deterministic incremental text delta writer for direct streaming
//! (`InsertMethod::DirectStreaming`).
//!
//! Computes the minimal backspace count and newly appended suffix when partial
//! streaming text revises, always counting Unicode scalar values (`char`s)
//! rather than UTF-8 bytes so accented, CJK, and emoji characters never split
//! across byte boundaries.

/// Incremental edit to transform the currently displayed text into a new target.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamDelta {
    /// Number of Unicode scalar values (`char`s) to backspace from the end of
    /// the currently displayed text before appending.
    pub backspaces: usize,
    /// Suffix to type after applying `backspaces`.
    pub append: String,
}

impl StreamDelta {
    /// Returns `true` when no keystrokes are needed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.backspaces == 0 && self.append.is_empty()
    }
}

/// Result of finalizing a [`DirectStreamWriter`] session at take end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalizeDirectStream {
    /// Final delta to bring the target document into exact agreement with
    /// `final_text`. Empty when the final text was already typed verbatim.
    pub delta: StreamDelta,
    /// When `true`, the direct-stream writer already typed text into the
    /// foreground document (and any remainder is in `delta`), so the caller
    /// must suppress the standard whole-text paste to avoid duplicate output.
    pub suppress_full_paste: bool,
    /// The finalized target text.
    pub final_text: String,
}

/// Counts how many leading Unicode scalar values (`char`s) match between `a`
/// and `b`.
#[must_use]
pub fn common_prefix_chars(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

/// Joins an immutable `committed` prefix and an unconfirmed `partial` suffix
/// with a single space when neither side already carries boundary whitespace.
#[must_use]
pub fn join_committed_and_partial(committed: &str, partial: &str) -> String {
    if committed.is_empty() {
        return partial.to_owned();
    }
    if partial.is_empty() {
        return committed.to_owned();
    }
    let needs_space =
        !committed.ends_with(char::is_whitespace) && !partial.starts_with(char::is_whitespace);
    let mut out = String::with_capacity(committed.len() + partial.len() + usize::from(needs_space));
    out.push_str(committed);
    if needs_space {
        out.push(' ');
    }
    out.push_str(partial);
    out
}

/// Computes the minimal backspace count (in Unicode scalar values) and suffix
/// to transform `previous_displayed` into `next_text` without retracting past
/// `committed` when `previous_displayed` begins with `committed`.
#[must_use]
pub fn compute_delta(committed: &str, previous_displayed: &str, next_text: &str) -> StreamDelta {
    let prev_chars = previous_displayed.chars().count();
    let committed_floor = if !committed.is_empty() && previous_displayed.starts_with(committed) {
        committed.chars().count()
    } else {
        0
    };
    let common = common_prefix_chars(previous_displayed, next_text);
    let keep = common.max(committed_floor).min(prev_chars);
    let backspaces = prev_chars.saturating_sub(keep);
    let append: String = next_text.chars().skip(keep).collect();
    StreamDelta { backspaces, append }
}

/// Applies `delta` in place to a simulated document buffer, respecting UTF-8
/// character boundaries.
pub fn apply_delta(displayed: &mut String, delta: &StreamDelta) {
    if delta.backspaces > 0 {
        let total_chars = displayed.chars().count();
        let keep_chars = total_chars.saturating_sub(delta.backspaces);
        let byte_pos = displayed
            .char_indices()
            .nth(keep_chars)
            .map_or(displayed.len(), |(idx, _)| idx);
        displayed.truncate(byte_pos);
    }
    if !delta.append.is_empty() {
        displayed.push_str(&delta.append);
    }
}

/// Stateful incremental writer for one direct-streaming dictation session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectStreamWriter {
    committed: String,
    displayed: String,
    finalized: bool,
    aborted: bool,
}

impl DirectStreamWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn committed(&self) -> &str {
        &self.committed
    }

    #[must_use]
    pub fn displayed(&self) -> &str {
        &self.displayed
    }

    #[must_use]
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }

    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// Whether any text has already been typed into the target document.
    #[must_use]
    pub fn has_typed(&self) -> bool {
        !self.displayed.is_empty()
    }

    /// Advances the writer to `next_text` while keeping [`Self::committed`]
    /// locked against mid-stream backspaces.
    pub fn push_partial(&mut self, next_text: &str) -> StreamDelta {
        if self.finalized || self.aborted {
            return StreamDelta::default();
        }
        let delta = compute_delta(&self.committed, &self.displayed, next_text);
        apply_delta(&mut self.displayed, &delta);
        delta
    }

    /// Commits a stable prefix. If the currently displayed text already starts
    /// with `prefix`, no keystrokes are emitted; otherwise the displayed text
    /// is synchronized to `prefix` first.
    pub fn commit_prefix(&mut self, prefix: &str) -> StreamDelta {
        if self.finalized || self.aborted {
            return StreamDelta::default();
        }
        if self.displayed.starts_with(prefix) {
            self.committed = prefix.to_owned();
            return StreamDelta::default();
        }
        let delta = compute_delta(&self.committed, &self.displayed, prefix);
        apply_delta(&mut self.displayed, &delta);
        self.committed = self.displayed.clone();
        delta
    }

    /// Pushes a streaming update expressed as `(committed, partial)` parts.
    pub fn push_segments(&mut self, committed: &str, partial: &str) -> StreamDelta {
        if self.finalized || self.aborted {
            return StreamDelta::default();
        }
        let target = join_committed_and_partial(committed, partial);
        // Lock the committed prefix only if it extends our existing lock without
        // contradicting already-committed characters.
        if !committed.is_empty()
            && committed.starts_with(&self.committed)
            && self.displayed.starts_with(committed)
        {
            self.committed = committed.to_owned();
        }
        let delta = compute_delta(&self.committed, &self.displayed, &target);
        apply_delta(&mut self.displayed, &delta);
        if !committed.is_empty() && self.displayed.starts_with(committed) {
            self.committed = committed.to_owned();
        }
        delta
    }

    /// Finalizes the session on take end. Unlike mid-stream partial revisions,
    /// finalization may revise any character (including committed prefixes) so
    /// post-processing or Multi-STT merge output matches the document verbatim.
    pub fn finalize(&mut self, final_text: &str) -> FinalizeDirectStream {
        if self.aborted {
            return FinalizeDirectStream {
                delta: StreamDelta::default(),
                suppress_full_paste: true,
                final_text: String::new(),
            };
        }
        let had_typed = !self.displayed.is_empty();
        let delta = compute_delta("", &self.displayed, final_text);
        apply_delta(&mut self.displayed, &delta);
        self.committed = self.displayed.clone();
        self.finalized = true;
        FinalizeDirectStream {
            suppress_full_paste: had_typed,
            delta,
            final_text: self.displayed.clone(),
        }
    }

    /// Aborts the session on cancel, returning the backspace delta required to
    /// erase any text typed so far and clearing internal state.
    pub fn abort(&mut self) -> StreamDelta {
        if self.aborted {
            return StreamDelta::default();
        }
        let backspaces = self.displayed.chars().count();
        self.committed.clear();
        self.displayed.clear();
        self.aborted = true;
        StreamDelta {
            backspaces,
            append: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_append_emits_only_new_suffix() {
        let mut writer = DirectStreamWriter::new();
        let mut doc = String::new();

        for (step, expected_bs, expected_append) in [
            ("Hel", 0, "Hel"),
            ("Hello", 0, "lo"),
            ("Hello world", 0, " world"),
            ("Hello world", 0, ""),
        ] {
            let delta = writer.push_partial(step);
            assert_eq!(delta.backspaces, expected_bs);
            assert_eq!(delta.append, expected_append);
            apply_delta(&mut doc, &delta);
            assert_eq!(doc, step);
        }
    }

    #[test]
    fn mid_word_revision_computes_minimal_backspaces() {
        let mut writer = DirectStreamWriter::new();
        let mut doc = String::new();

        let d1 = writer.push_partial("the cat sat on the mat");
        apply_delta(&mut doc, &d1);
        assert_eq!(doc, "the cat sat on the mat");

        let d2 = writer.push_partial("the cat sat on the log");
        assert_eq!(d2.backspaces, 3);
        assert_eq!(d2.append, "log");
        apply_delta(&mut doc, &d2);
        assert_eq!(doc, "the cat sat on the log");
    }

    #[test]
    fn unicode_accented_cjk_and_emoji_count_chars_not_bytes() {
        let delta = compute_delta("", "café crèx", "café crème");
        assert_eq!(delta.backspaces, 1);
        assert_eq!(delta.append, "me");

        let mut doc = "café crèx".to_owned();
        apply_delta(&mut doc, &delta);
        assert_eq!(doc, "café crème");

        let cjk = compute_delta("", "你好世界", "你好朋友");
        assert_eq!(cjk.backspaces, 2);
        assert_eq!(cjk.append, "朋友");
        let mut cjk_doc = "你好世界".to_owned();
        apply_delta(&mut cjk_doc, &cjk);
        assert_eq!(cjk_doc, "你好朋友");

        let emoji = compute_delta("", "hi 🚀!", "hi 🎉?");
        assert_eq!(emoji.backspaces, 2);
        assert_eq!(emoji.append, "🎉?");
        let mut emoji_doc = "hi 🚀!".to_owned();
        apply_delta(&mut emoji_doc, &emoji);
        assert_eq!(emoji_doc, "hi 🎉?");
    }

    #[test]
    fn committed_prefix_is_locked_during_partial_updates() {
        let mut writer = DirectStreamWriter::new();
        let mut doc = String::new();

        let d1 = writer.push_segments("Hello", "wrld");
        apply_delta(&mut doc, &d1);
        assert_eq!(doc, "Hello wrld");
        assert_eq!(writer.committed(), "Hello");

        // Partial revises only after the committed prefix.
        let d2 = writer.push_segments("Hello", "world");
        assert_eq!(d2.backspaces, 3);
        assert_eq!(d2.append, "orld");
        apply_delta(&mut doc, &d2);
        assert_eq!(doc, "Hello world");

        // Direct compute_delta refuses to retract into the locked committed prefix.
        let protected = compute_delta("Hello ", "Hello world", "Hallo earth");
        assert_eq!(protected.backspaces, 5);
        assert_eq!(protected.append, "earth");
    }

    #[test]
    fn finalization_suppresses_duplicate_paste_and_allows_tail_fix() {
        let mut writer = DirectStreamWriter::new();
        let mut doc = String::new();

        let d1 = writer.push_partial("hello world");
        apply_delta(&mut doc, &d1);

        // Exact match on finalize: empty delta, suppress full paste.
        let exact = writer.finalize("hello world");
        assert!(exact.delta.is_empty());
        assert!(exact.suppress_full_paste);
        assert_eq!(exact.final_text, "hello world");

        // Subsequent pushes after finalize are ignored.
        assert!(writer.push_partial("more").is_empty());

        // Finalize when nothing was streamed does NOT suppress fallback paste.
        let mut fresh = DirectStreamWriter::new();
        let cold = fresh.finalize("hello");
        assert!(!cold.suppress_full_paste);
        assert_eq!(cold.delta.backspaces, 0);
        assert_eq!(cold.delta.append, "hello");
    }

    #[test]
    fn abort_returns_clear_backspaces_and_silences_further_updates() {
        let mut writer = DirectStreamWriter::new();
        let mut doc = String::new();

        let d1 = writer.push_partial("café");
        apply_delta(&mut doc, &d1);
        assert_eq!(doc, "café");

        let clear = writer.abort();
        assert_eq!(clear.backspaces, 4);
        assert!(clear.append.is_empty());
        apply_delta(&mut doc, &clear);
        assert_eq!(doc, "");
        assert!(writer.is_aborted());
        assert!(writer.push_partial("ignored").is_empty());
        assert!(writer.finalize("ignored").delta.is_empty());
    }
}
