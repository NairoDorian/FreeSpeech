//! Fix-Last-Take: correct the text just inserted, in place, and learn the words
//! that keep needing the same correction.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use fs_core::FsError;
use fs_settings::{AfterInsert, InsertMethod};

use super::Desktop;
use super::pipeline::{Delivery, Destination};

/// After this long the caret has most likely moved on.
pub const FIX_WINDOW: Duration = Duration::from_secs(5 * 60);
/// A correction is learnt when it has been made this many times.
const LEARN_AFTER: u32 = 2;
/// Word diffs are quadratic; longer takes are not learnt from.
const MAX_DIFF_WORDS: usize = 600;
/// A replaced run longer than this is a rewrite, not a misheard word.
const MAX_CORRECTION_WORDS: usize = 3;

/// The text last put into an application.
#[derive(Clone, Debug)]
pub struct LastInsertion {
    pub text: String,
    pub app: Option<String>,
    pub method: InsertMethod,
    pub after: AfterInsert,
    pub at: Instant,
}

/// A word the recognizer gets wrong and what the user writes instead.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Correction {
    pub heard: String,
    pub meant: String,
}

fn bare(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

/// The short replaced runs between two versions of a sentence. Insertions,
/// deletions, and changes of punctuation or letter case alone are not
/// corrections of hearing.
fn corrections(before: &str, after: &str) -> Vec<Correction> {
    let old: Vec<&str> = before.split_whitespace().collect();
    let new: Vec<&str> = after.split_whitespace().collect();
    if old.len() > MAX_DIFF_WORDS || new.len() > MAX_DIFF_WORDS {
        return Vec::new();
    }
    let same = |a: &str, b: &str| bare(a).to_lowercase() == bare(b).to_lowercase();

    // Longest common subsequence, filled from the end.
    let mut table = vec![vec![0_u32; new.len() + 1]; old.len() + 1];
    for i in (0..old.len()).rev() {
        for j in (0..new.len()).rev() {
            table[i][j] = if same(old[i], new[j]) {
                table[i + 1][j + 1] + 1
            } else {
                table[i + 1][j].max(table[i][j + 1])
            };
        }
    }

    let mut found = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut from_i, mut from_j) = (0, 0);
    loop {
        let matched = i < old.len() && j < new.len() && same(old[i], new[j]);
        let done = i == old.len() && j == new.len();
        if matched || done {
            let (gone, came) = (&old[from_i..i], &new[from_j..j]);
            if (1..=MAX_CORRECTION_WORDS).contains(&gone.len())
                && (1..=MAX_CORRECTION_WORDS).contains(&came.len())
            {
                let join = |words: &[&str]| {
                    words
                        .iter()
                        .map(|w| bare(w))
                        .filter(|w| !w.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let (heard, meant) = (join(gone), join(came));
                if !heard.is_empty() && !meant.is_empty() {
                    found.push(Correction { heard, meant });
                }
            }
            if done {
                break;
            }
            i += 1;
            j += 1;
            (from_i, from_j) = (i, j);
        } else if j == new.len() || (i < old.len() && table[i + 1][j] >= table[i][j + 1]) {
            i += 1;
        } else {
            j += 1;
        }
    }
    found
}

/// Counts corrections and reports the ones worth a dictionary entry.
#[derive(Default)]
pub struct CorrectionLearner {
    seen: HashMap<Correction, u32>,
}

impl CorrectionLearner {
    /// The corrections that have now been made often enough. Each is reported
    /// once.
    pub fn observe(&mut self, before: &str, after: &str) -> Vec<Correction> {
        corrections(before, after)
            .into_iter()
            .filter(|correction| {
                let count = self.seen.entry(correction.clone()).or_insert(0);
                *count += 1;
                *count == LEARN_AFTER
            })
            .collect()
    }
}

/// The state behind Fix-Last-Take.
#[derive(Default)]
pub struct FixLastTake {
    last: Option<LastInsertion>,
    learner: CorrectionLearner,
}

impl FixLastTake {
    /// Remembers a delivered take. Anything not inserted as a whole cannot be
    /// replaced, so it clears the slot.
    pub fn remember(&mut self, delivery: &Delivery, now: Instant) {
        let after = delivery.after_insert;
        let replaceable = delivery.destination == Destination::Inserted
            && delivery.method != InsertMethod::DirectStreaming
            // Enter submitted the text; there is nothing left to edit.
            && after != AfterInsert::Enter;
        self.last = replaceable.then(|| LastInsertion {
            text: delivery.text.clone(),
            app: delivery.inserted_into.clone(),
            method: delivery.method,
            after,
            at: now,
        });
    }

    #[must_use]
    pub fn last(&self) -> Option<&LastInsertion> {
        self.last.as_ref()
    }

    pub fn forget(&mut self) {
        self.last = None;
    }

    /// Replaces the last insertion with `corrected` and returns the words to add
    /// to the dictionary.
    ///
    /// # Errors
    /// When there is nothing recent to fix, another application has focus (or
    /// either one is unknown), or the replacement fails. Text is never edited
    /// on a guess.
    pub fn apply(
        &mut self,
        desktop: &dyn Desktop,
        corrected: &str,
        now: Instant,
    ) -> Result<Vec<Correction>, FsError> {
        let Some(last) = self.last.as_mut() else {
            return Err(FsError::new("fix.nothing", "there is no take to fix"));
        };
        if now.saturating_duration_since(last.at) > FIX_WINDOW {
            self.last = None;
            return Err(FsError::new(
                "fix.expired",
                "the last take is too old to fix",
            ));
        }
        // Two unknown applications are not known to be the same one.
        if last.app.is_none() || desktop.foreground_app() != last.app {
            return Err(FsError::new(
                "fix.other_app",
                "the last take went into another application",
            )
            .with_remedy("Return to that application and try again"));
        }
        if corrected == last.text {
            return Ok(Vec::new());
        }
        desktop.replace(&last.text, corrected, last.method, last.after)?;
        let learnt = self.learner.observe(&last.text, corrected);
        last.text = corrected.to_owned();
        last.at = now;
        Ok(learnt)
    }
}

/// Adds the corrected spellings to the custom words. Returns whether anything
/// changed.
pub fn add_to_dictionary(custom_words: &mut Vec<String>, learnt: &[Correction]) -> bool {
    let mut changed = false;
    for correction in learnt {
        if !custom_words.contains(&correction.meant) {
            custom_words.push(correction.meant.clone());
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use fs_core::LatencyReceipt;

    use super::*;

    struct FakeDesktop {
        app: Mutex<Option<String>>,
        replaced: Mutex<Vec<(String, String)>>,
    }

    impl FakeDesktop {
        fn new(app: &str) -> Self {
            Self {
                app: Mutex::new(Some(app.to_owned())),
                replaced: Mutex::new(Vec::new()),
            }
        }
    }

    impl Desktop for FakeDesktop {
        fn foreground_app(&self) -> Option<String> {
            self.app.lock().unwrap().clone()
        }

        fn insert(&self, _: &str, _: InsertMethod, _: AfterInsert) -> Result<(), FsError> {
            Ok(())
        }

        fn replace(
            &self,
            previous: &str,
            text: &str,
            _: InsertMethod,
            _: AfterInsert,
        ) -> Result<(), FsError> {
            self.replaced
                .lock()
                .unwrap()
                .push((previous.to_owned(), text.to_owned()));
            Ok(())
        }
    }

    fn delivery(text: &str, destination: Destination, after_insert: AfterInsert) -> Delivery {
        Delivery {
            transcript: text.to_owned(),
            text: text.to_owned(),
            destination,
            method: InsertMethod::PasteRestore,
            receipt: LatencyReceipt::from_timings(0, 1000, 100, 10, 3),
            history_id: None,
            app: Some("Code.exe".to_owned()),
            inserted_into: Some("Code.exe".to_owned()),
            after_insert,
        }
    }

    #[test]
    fn a_repeated_correction_is_learnt_once() {
        let desktop = FakeDesktop::new("Code.exe");
        let mut fix = FixLastTake::default();
        let now = Instant::now();
        let mut learnt = Vec::new();
        for _ in 0..3 {
            fix.remember(
                &delivery(
                    "ship the nairo build.",
                    Destination::Inserted,
                    AfterInsert::Space,
                ),
                now,
            );
            learnt.push(fix.apply(&desktop, "ship the Nyro build.", now).unwrap());
        }
        assert_eq!(learnt[0], []);
        assert_eq!(
            learnt[1],
            [Correction {
                heard: "nairo".to_owned(),
                meant: "Nyro".to_owned()
            }]
        );
        assert_eq!(learnt[2], [], "reported once");
        assert_eq!(desktop.replaced.lock().unwrap().len(), 3);

        let mut words = Vec::new();
        assert!(add_to_dictionary(&mut words, &learnt[1]));
        assert!(!add_to_dictionary(&mut words, &learnt[1]));
        assert_eq!(words, ["Nyro"]);
    }

    #[test]
    fn rewrites_insertions_and_case_are_not_corrections() {
        assert_eq!(corrections("hello world", "Hello, world!"), []);
        assert_eq!(corrections("hello world", "hello big world"), []);
        assert_eq!(
            corrections(
                "one two three four five",
                "a completely different set of words here"
            ),
            []
        );
    }

    #[test]
    fn another_application_or_an_old_take_is_left_alone() {
        let desktop = FakeDesktop::new("Code.exe");
        let mut fix = FixLastTake::default();
        let now = Instant::now();
        fix.remember(
            &delivery("hello", Destination::Inserted, AfterInsert::Nothing),
            now,
        );

        *desktop.app.lock().unwrap() = Some("Slack.exe".to_owned());
        assert_eq!(
            fix.apply(&desktop, "Hello", now).unwrap_err().code(),
            "fix.other_app"
        );
        assert_eq!(
            fix.apply(&desktop, "Hello", now + FIX_WINDOW + Duration::from_secs(1))
                .unwrap_err()
                .code(),
            "fix.expired"
        );
        assert!(desktop.replaced.lock().unwrap().is_empty());
    }

    #[test]
    fn only_a_whole_insertion_can_be_fixed() {
        let mut fix = FixLastTake::default();
        let now = Instant::now();
        for (destination, after) in [
            (Destination::Recall, AfterInsert::Nothing),
            (Destination::InsertFailed, AfterInsert::Nothing),
            (Destination::Inserted, AfterInsert::Enter),
        ] {
            fix.remember(&delivery("hi", destination, after), now);
            assert!(fix.last().is_none());
        }
    }

    #[test]
    fn two_unknown_applications_are_not_the_same() {
        let desktop = FakeDesktop::new("Code.exe");
        *desktop.app.lock().unwrap() = None;
        let mut fix = FixLastTake::default();
        let now = Instant::now();
        let mut unknown = delivery("hello", Destination::Inserted, AfterInsert::Nothing);
        unknown.inserted_into = None;
        fix.remember(&unknown, now);
        assert_eq!(
            fix.apply(&desktop, "Hello", now).unwrap_err().code(),
            "fix.other_app"
        );
        assert!(desktop.replaced.lock().unwrap().is_empty());
    }
}
