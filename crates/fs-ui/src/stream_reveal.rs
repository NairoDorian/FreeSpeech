//! Live transcript reveal, in-place corrections and Visible Doubt, as pure state machines.
//!
//! A stream hands over one text cut in two: `committed`, which the model will not rewrite, and
//! `tentative`, its volatile tail. The halves are one string and the seam is not a word boundary
//! (`turn le` + `ft` is intended), so the reveal grows **one** string and the two spans are
//! re-derived from the target on every read. No character can then be on screen twice.

use std::ops::Range;

use fs_core::TranscriptToken;

/// Tokens the model scored below this are drawn with a dotted underline.
pub const DEFAULT_DOUBT_THRESHOLD: f32 = 0.6;
/// Default reveal speed, ticks per second.
pub const DEFAULT_REVEAL_SPEED: u32 = 30;
/// How far past the previous token the next one is searched for, in bytes.
const TOKEN_SEARCH_WINDOW: usize = 64;
/// Most cells the character comparison of a correction fills.
const MAX_LCS_CELLS: usize = 65_536;

/* ───────────────────────── Typewriter reveal ───────────────────────── */

/// A prefix of the hypothesis that is on screen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamReveal {
    text: String,
    revealed_chars: usize,
    revealed_bytes: usize,
}

impl StreamReveal {
    /// The text on screen.
    #[must_use]
    pub fn shown(&self) -> &str {
        &self.text[..self.revealed_bytes]
    }

    /// Characters on screen.
    #[must_use]
    pub fn revealed(&self) -> usize {
        self.revealed_chars
    }

    /// Characters of the target still hidden.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.text[self.revealed_bytes..].chars().count()
    }

    /// Moves towards `full`. An extension grows by `stride` characters. Rewritten text either
    /// lands as one block or, with `back_correction`, rewinds to the last shared character and
    /// retypes from there. Returns whether the text on screen changed.
    pub fn advance(&mut self, full: &str, stride: usize, back_correction: bool) -> bool {
        if self.shown() == full {
            self.text.truncate(self.revealed_bytes);
            return false;
        }
        if full.starts_with(self.shown()) {
            self.retarget(full);
            self.reveal_to(self.revealed_chars + stride);
            return stride > 0;
        }
        if !back_correction {
            return self.finish(full);
        }
        let common = self
            .shown()
            .chars()
            .zip(full.chars())
            .take_while(|(a, b)| a == b)
            .count();
        self.retarget(full);
        self.reveal_to(common + stride);
        true
    }

    /// Shows all of `full` at once. Returns whether the text on screen changed.
    pub fn finish(&mut self, full: &str) -> bool {
        let changed = self.shown() != full;
        self.retarget(full);
        self.revealed_chars = full.chars().count();
        self.revealed_bytes = full.len();
        changed
    }

    /// The text on screen cut at `committed_bytes` of the target: `(committed, tentative)`.
    #[must_use]
    pub fn split(&self, committed_bytes: usize) -> (&str, &str) {
        let shown = self.shown();
        shown.split_at(floor_boundary(shown, committed_bytes))
    }

    fn retarget(&mut self, full: &str) {
        if self.text != full {
            self.text.clear();
            self.text.push_str(full);
        }
    }

    fn reveal_to(&mut self, chars: usize) {
        match self.text.char_indices().nth(chars) {
            Some((at, _)) => {
                self.revealed_chars = chars;
                self.revealed_bytes = at;
            }
            None => {
                self.revealed_chars = self.text.chars().count();
                self.revealed_bytes = self.text.len();
            }
        }
    }
}

/// The whole of what the model sent, joined the way the engine joins it.
#[must_use]
pub fn join_stream_text(committed: &str, tentative: &str) -> String {
    let mut joined = String::with_capacity(committed.len() + tentative.len());
    joined.push_str(committed);
    joined.push_str(tentative);
    joined
}

/// Characters one tick reveals: a longer stride while the reveal is more than a line behind.
#[must_use]
pub fn reveal_stride(remaining: usize, speed: u32) -> usize {
    let speed = if speed == 0 {
        DEFAULT_REVEAL_SPEED
    } else {
        speed
    };
    let threshold = ((f64::from(speed) * 0.6).round() as usize).max(15);
    if remaining > threshold * 2 {
        3
    } else if remaining > threshold {
        2
    } else {
        1
    }
}

/// The largest character boundary of `text` at or below `at`.
pub(crate) fn floor_boundary(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/* ───────────────────────── Visible Doubt ───────────────────────── */

/// Where one model token stands in the text, and whether the model doubted it.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenSpan {
    /// Byte range in the text, without surrounding whitespace.
    pub range: Range<usize>,
    /// The model's confidence, when it reported a usable one.
    pub confidence: Option<f32>,
    /// Confidence is known and below the threshold.
    pub is_uncertain: bool,
}

/// Places `tokens` in `text`, in order, and marks the ones scored below `threshold`.
///
/// A token that is not near where the previous one ended (a model may normalise its text after
/// decoding) is skipped rather than guessed, and a token without a finite confidence is never
/// marked: doubt is only shown when the model reported it.
#[must_use]
pub fn classify_tokens(text: &str, tokens: &[TranscriptToken], threshold: f32) -> Vec<TokenSpan> {
    let mut spans = Vec::with_capacity(tokens.len());
    let mut cursor = 0;
    for token in tokens {
        let word = token.text.trim();
        if word.is_empty() {
            continue;
        }
        let limit = floor_boundary(text, cursor + TOKEN_SEARCH_WINDOW + word.len());
        let Some(found) = text[cursor..limit].find(word) else {
            continue;
        };
        let range = cursor + found..cursor + found + word.len();
        cursor = range.end;
        let confidence = token.confidence.filter(|c| c.is_finite());
        spans.push(TokenSpan {
            range,
            confidence,
            is_uncertain: confidence.is_some_and(|c| c < threshold),
        });
    }
    spans
}

/// The uncertain stretches of `spans`, touching ones joined.
#[must_use]
pub fn doubt_ranges(spans: &[TokenSpan]) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for span in spans.iter().filter(|span| span.is_uncertain) {
        match ranges.last_mut() {
            Some(last) if last.end == span.range.start => last.end = span.range.end,
            _ => ranges.push(span.range.clone()),
        }
    }
    ranges
}

/* ───────────────────────── Live Canvas transcript ───────────────────────── */

/// The next character `shown` needs to become `target`, or `None` when it is there already or
/// `target` does not extend it.
#[must_use]
pub fn step_canvas_text(shown: &str, target: &str) -> Option<char> {
    target.strip_prefix(shown)?.chars().next()
}

/// The next word `shown` needs to become `target`, with the space in front of it. Scripts written
/// without spaces step one character at a time.
#[must_use]
pub fn step_canvas_word<'a>(shown: &str, target: &'a str) -> Option<&'a str> {
    let rest = target.strip_prefix(shown)?;
    if rest.is_empty() {
        return None;
    }
    let word_at = rest
        .find(|c: char| !c.is_whitespace())
        .unwrap_or(rest.len());
    let word = &rest[word_at..];
    let mut end = 0;
    for (at, c) in word.char_indices() {
        if c.is_whitespace() || (at > 0 && is_unspaced_script(c)) {
            break;
        }
        end = at + c.len_utf8();
        if is_unspaced_script(c) {
            break;
        }
    }
    Some(&rest[..word_at + end])
}

/// Whether `c` belongs to a script that breaks lines between any two characters.
pub(crate) fn is_unspaced_script(c: char) -> bool {
    matches!(u32::from(c),
        0x3040..=0x30ff      // Hiragana, Katakana
        | 0x3400..=0x4dbf    // CJK extension A
        | 0x4e00..=0x9fff    // CJK unified
        | 0xf900..=0xfaff    // CJK compatibility
        | 0x2_0000..=0x3_ffff)
}

/// A revision of text that is already on screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanvasCorrection {
    /// What the screen shows once corrected; words past it are revealed afterwards.
    pub corrected: String,
    /// Character indices of the old text that go.
    pub old_changed: Vec<usize>,
    /// Character indices of `corrected` that are new.
    pub new_changed: Vec<usize>,
}

/// Compares only the revised region of `shown` and `target`; shared glyphs stay where they are.
/// `None` when `target` merely extends `shown`.
#[must_use]
pub fn canvas_correction(shown: &str, target: &str) -> Option<CanvasCorrection> {
    if target.starts_with(shown) {
        return None;
    }
    // When the last word is revised and new words arrive in the same update, keep the old word
    // count for the morph and let the appended words be revealed after it.
    let old_words: Vec<Range<usize>> = word_ranges(shown).collect();
    let words: Vec<Range<usize>> = word_ranges(target).collect();
    let corrected = match old_words.last() {
        Some(last) if words.len() > old_words.len() => {
            let old_last = &shown[last.clone()];
            let end = words
                .iter()
                .rfind(|word| &target[(*word).clone()] == old_last)
                .unwrap_or(&words[old_words.len() - 1])
                .end;
            &target[..end]
        }
        _ => target,
    };
    let old: Vec<char> = shown.chars().collect();
    let new: Vec<char> = corrected.chars().collect();
    let shortest = old.len().min(new.len());
    let prefix = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
    let suffix = old
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take(shortest - prefix)
        .take_while(|(a, b)| a == b)
        .count();
    let (old_same, new_same) = shared_chars(
        &old[prefix..old.len() - suffix],
        &new[prefix..new.len() - suffix],
    );
    let changed = |same: &[bool]| {
        same.iter()
            .enumerate()
            .filter(|(_, same)| !**same)
            .map(|(at, _)| prefix + at)
            .collect()
    };
    Some(CanvasCorrection {
        corrected: corrected.to_owned(),
        old_changed: changed(&old_same),
        new_changed: changed(&new_same),
    })
}

/// Which characters of `old` and `new` belong to their longest common subsequence. A region too
/// large for the table is compared position by position.
fn shared_chars(old: &[char], new: &[char]) -> (Vec<bool>, Vec<bool>) {
    let (m, n) = (old.len(), new.len());
    let mut old_same = vec![false; m];
    let mut new_same = vec![false; n];
    if (m + 1).saturating_mul(n + 1) > MAX_LCS_CELLS {
        for at in 0..m.min(n) {
            let same = old[at] == new[at];
            old_same[at] = same;
            new_same[at] = same;
        }
        return (old_same, new_same);
    }
    let width = n + 1;
    let mut table = vec![0_u16; (m + 1) * width];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            table[i * width + j] = if old[i] == new[j] {
                1 + table[(i + 1) * width + j + 1]
            } else {
                table[(i + 1) * width + j].max(table[i * width + j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < m && j < n {
        if old[i] == new[j] {
            old_same[i] = true;
            new_same[j] = true;
            i += 1;
            j += 1;
        } else if table[(i + 1) * width + j] >= table[i * width + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (old_same, new_same)
}

/// Byte ranges of the whitespace-separated words of `text`.
fn word_ranges(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        let rest = &text[at..];
        let start = at + rest.find(|c: char| !c.is_whitespace())?;
        let end = text[start..]
            .find(char::is_whitespace)
            .map_or(text.len(), |len| start + len);
        at = end;
        Some(start..end)
    })
}

/// Byte ranges of the characters of `text` whose indices are in `chars` (ascending), runs joined.
#[must_use]
pub fn char_index_ranges(text: &str, chars: &[usize]) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut wanted = chars.iter().copied().peekable();
    for (index, (at, c)) in text.char_indices().enumerate() {
        if wanted.peek() != Some(&index) {
            continue;
        }
        wanted.next();
        let end = at + c.len_utf8();
        match ranges.last_mut() {
            Some(last) if last.end == at => last.end = end,
            _ => ranges.push(at..end),
        }
    }
    ranges
}

/// The session's transcript: finalized chunks, then the stream of the chunk being spoken.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CanvasTranscript {
    base: String,
    current: String,
    /// The final text of the last chunk, until the next one streams.
    last_final: Option<String>,
}

impl CanvasTranscript {
    /// Takes the running chunk's stream and returns the whole text.
    pub fn stream(&mut self, committed: &str, tentative: &str) -> String {
        self.current.clear();
        if !(committed.is_empty() && tentative.is_empty()) {
            self.last_final = None;
            self.current.push_str(committed);
            self.current.push_str(tentative);
        }
        join_stream_text(&self.base, &self.current)
    }

    /// Finalizes a chunk as `text`, less its first `hidden_bytes`, and returns the whole text.
    ///
    /// The same `text` again, with nothing streamed in between, is the same chunk reported twice
    /// and is ignored. Another text is a chunk that never streamed, and is kept.
    pub fn finish(&mut self, text: &str, hidden_bytes: usize) -> String {
        if self.last_final.as_deref() != Some(text) {
            self.base
                .push_str(&text[floor_boundary(text, hidden_bytes)..]);
            self.current.clear();
            self.last_final = Some(text.to_owned());
        }
        self.base.clone()
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn revealed(text: &str, chars: usize) -> StreamReveal {
        let mut reveal = StreamReveal::default();
        reveal.retarget(text);
        reveal.reveal_to(chars);
        reveal
    }

    fn token(text: &str, confidence: Option<f32>) -> TranscriptToken {
        TranscriptToken {
            text: text.to_owned(),
            confidence,
            start_ms: None,
            end_ms: None,
        }
    }

    #[test]
    fn an_extension_grows_by_the_stride() {
        let mut reveal = revealed("hello", 2);
        assert!(reveal.advance("hello world", 3, false));
        assert_eq!(reveal.shown(), "hello");
        assert_eq!(reveal.remaining(), 6);
        assert!(reveal.advance("hello world", 99, false));
        assert_eq!(reveal.shown(), "hello world");
        assert!(!reveal.advance("hello world", 1, false));
    }

    #[test]
    fn a_rewrite_lands_as_a_block_or_rewinds() {
        let mut block = revealed("hello world", 11);
        assert!(block.advance("hello there", 2, false));
        assert_eq!(block.revealed(), 11);
        let mut rewind = revealed("hello world", 11);
        assert!(rewind.advance("hello there", 2, true));
        assert_eq!(rewind.shown(), "hello th");
    }

    #[test]
    fn a_rewrite_past_the_reveal_is_only_an_extension() {
        let mut reveal = revealed("hello world", 6);
        assert!(reveal.advance("hello worth", 2, true));
        assert_eq!(reveal.shown(), "hello wo");
    }

    #[test]
    fn a_shorter_hypothesis_shrinks_the_text() {
        let mut reveal = revealed("hi there", 8);
        assert!(reveal.advance("hi", 1, false));
        assert_eq!(reveal.shown(), "hi");
        assert_eq!(reveal.remaining(), 0);
    }

    #[test]
    fn what_is_shown_is_always_a_prefix_of_the_latest_hypothesis() {
        let ticks = [
            "今天",
            "今天天气",
            "今天天汽很",
            "今天天气很好",
            "今天天气很好,我们",
        ];
        for back_correction in [false, true] {
            let mut reveal = StreamReveal::default();
            for tick in ticks {
                reveal.advance(tick, 1, back_correction);
                assert!(
                    tick.starts_with(reveal.shown()),
                    "{tick}: {}",
                    reveal.shown()
                );
            }
        }
    }

    #[test]
    fn the_seam_may_fall_inside_a_word_or_a_character() {
        let (committed, tentative) = ("turn le", "ft");
        let mut reveal = StreamReveal::default();
        reveal.finish(&join_stream_text(committed, tentative));
        assert_eq!(reveal.split(committed.len()), ("turn le", "ft"));
        // Nothing revealed past the seam yet: all of it is committed.
        assert_eq!(revealed("turn left", 4).split(7), ("turn", ""));
        // A cut inside a multi-byte character is moved back to its start.
        assert_eq!(revealed("天气", 2).split(4), ("天", "气"));
    }

    #[test]
    fn the_stride_grows_with_the_backlog() {
        assert_eq!(reveal_stride(0, 30), 1);
        assert_eq!(reveal_stride(1, 30), 1);
        assert_eq!(reveal_stride(20, 30), 2);
        assert_eq!(reveal_stride(100, 30), 3);
        assert_eq!(reveal_stride(100, 0), 3);
    }

    #[test]
    fn only_tokens_below_the_threshold_are_doubted() {
        let text = "the quick brown fox";
        let tokens = [
            token("the", Some(0.99)),
            token(" quick", Some(0.3)),
            token(" brown", None),
            token(" fox", Some(f32::NAN)),
        ];
        let spans = classify_tokens(text, &tokens, DEFAULT_DOUBT_THRESHOLD);
        assert_eq!(spans.len(), 4);
        let doubts = doubt_ranges(&spans);
        assert_eq!(doubts.len(), 1);
        assert_eq!(&text[doubts[0].clone()], "quick");
    }

    #[test]
    fn repeated_and_normalised_tokens_keep_their_places() {
        let text = "no no, 12 people";
        let tokens = [
            token("no", Some(0.9)),
            token(" no", Some(0.1)),
            token(" twelve", Some(0.1)),
            token(" people", Some(0.2)),
        ];
        let doubts = doubt_ranges(&classify_tokens(text, &tokens, 0.6));
        let words: Vec<&str> = doubts.iter().map(|range| &text[range.clone()]).collect();
        assert_eq!(words, ["no", "people"]);
        assert_eq!(doubts[0], 3..5);
    }

    #[test]
    fn touching_subword_doubts_are_one_stretch() {
        let tokens = [token("trans", Some(0.2)), token("cribe", Some(0.2))];
        let spans = classify_tokens("transcribe", &tokens, 0.6);
        let doubts = doubt_ranges(&spans);
        assert_eq!(doubts.len(), 1);
        assert_eq!(doubts[0], 0..10);
        assert!(classify_tokens("", &tokens, 0.6).is_empty());
    }

    #[test]
    fn the_canvas_steps_by_character_and_by_word() {
        assert_eq!(step_canvas_text("A", "A😀"), Some('😀'));
        assert_eq!(step_canvas_text("A", "A"), None);
        assert_eq!(step_canvas_text("A", "B"), None);
        assert_eq!(step_canvas_word("one", "one two three"), Some(" two"));
        assert_eq!(step_canvas_word("one tw", "one two"), Some("o"));
        assert_eq!(step_canvas_word("one", "one \n"), Some(" \n"));
        assert_eq!(step_canvas_word("", "今天"), Some("今"));
        assert_eq!(step_canvas_word("", "ok今天"), Some("ok"));
        assert_eq!(step_canvas_word("one", "one"), None);
    }

    #[test]
    fn a_correction_marks_only_what_changed() {
        let fix = canvas_correction("The cat", "The dog").unwrap();
        assert_eq!(fix.old_changed, [4, 5, 6]);
        assert_eq!(fix.new_changed, [4, 5, 6]);
        let fix = canvas_correction("colour", "color").unwrap();
        assert_eq!((fix.old_changed, fix.new_changed), (vec![4], vec![]));
        let fix = canvas_correction("A😀 tail", "A😎 tail").unwrap();
        assert_eq!((fix.old_changed, fix.new_changed), (vec![1], vec![1]));
        assert_eq!(canvas_correction("new", "new words"), None);
    }

    #[test]
    fn a_correction_leaves_appended_words_for_the_reveal() {
        let fix = canvas_correction("The cat sat", "The small cat sat again").unwrap();
        assert_eq!(fix.corrected, "The small cat sat");
        assert!(fix.old_changed.is_empty());
        let fix = canvas_correction("The dog runs", "The dog").unwrap();
        assert_eq!(fix.corrected, "The dog");
    }

    #[test]
    fn a_huge_rewrite_is_still_bounded() {
        let old = "a".repeat(2000);
        let new = "b".repeat(2000);
        let fix = canvas_correction(&old, &new).unwrap();
        assert_eq!(fix.new_changed.len(), 2000);
    }

    #[test]
    fn changed_characters_become_byte_ranges() {
        let joined = char_index_ranges("a😀bc", &[1, 2]);
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0], 1..6);
        assert_eq!(char_index_ranges("abc", &[0, 2]), [0..1, 2..3]);
        assert!(char_index_ranges("abc", &[]).is_empty());
    }

    #[test]
    fn a_chunk_is_finalized_once_and_the_next_one_follows() {
        let mut transcript = CanvasTranscript::default();
        assert_eq!(transcript.stream("one ", "tw"), "one tw");
        assert_eq!(transcript.finish("one two. ", 0), "one two. ");
        assert_eq!(transcript.finish("one two. ", 0), "one two. ");
        assert_eq!(transcript.stream("", ""), "one two. ");
        assert_eq!(transcript.stream("thr", "ee"), "one two. three");
        transcript.clear();
        assert_eq!(transcript.stream("", ""), "");
    }

    #[test]
    fn a_chunk_that_never_streamed_is_kept() {
        let mut transcript = CanvasTranscript::default();
        transcript.stream("one", "");
        assert_eq!(transcript.finish("one. ", 0), "one. ");
        assert_eq!(transcript.finish("two. ", 0), "one. two. ");
        assert_eq!(transcript.finish("two. ", 0), "one. two. ");
        // Said again in a chunk of its own, the same words count.
        transcript.stream("two", "");
        assert_eq!(transcript.finish("two. ", 0), "one. two. two. ");
    }

    #[test]
    fn a_repeat_of_a_partly_hidden_chunk_is_still_a_repeat() {
        let mut transcript = CanvasTranscript::default();
        assert_eq!(transcript.finish("one two. ", 4), "two. ");
        assert_eq!(transcript.finish("one two. ", 0), "two. ");
    }
}
