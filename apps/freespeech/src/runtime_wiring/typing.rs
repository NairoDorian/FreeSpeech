//! Typing a dictation into the focused application while it is spoken
//! (`InsertMethod::DirectStreaming`).
//!
//! Keystrokes wait for the paste thread, so every take that types has a thread
//! of its own: neither the runtime nor the window ever waits for a key. What
//! was typed is corrected into the final text at the end, or taken back when
//! the take is cancelled. It is never typed a second time.

use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Duration;

use fs_app::session::Desktop;
use fs_app::session::direct_stream::{DirectStreamWriter, StreamDelta};
use fs_core::FsError;
use fs_platform::paste::PasteOutcome;
use fs_settings::{AfterInsert, InsertMethod};

/// How long the end of a take waits for the user to let go of the hotkey:
/// Ctrl+Backspace would erase whole words.
const RELEASE_POLL: Duration = Duration::from_millis(50);
const RELEASE_ATTEMPTS: u32 = 40;

/// The keyboard, as far as a text that is still changing needs it. Every call
/// blocks until the keys are sent.
pub trait LiveKeys: Send + Sync {
    fn focused_app(&self) -> Option<String>;
    fn type_text(&self, text: &str) -> PasteOutcome;
    /// Erases the last `count` characters that were typed, or nothing.
    fn backspace(&self, count: usize) -> PasteOutcome;
    /// What follows a complete text.
    fn finish(&self, after: AfterInsert);
    /// Puts a text that cannot be typed on the clipboard.
    fn copy(&self, text: &str) -> Result<(), FsError>;
}

/// Starts the typing of takes, one after the other.
pub struct Typist {
    keys: Arc<dyn LiveKeys>,
    /// Held while a take types, so the next one never types into what the last
    /// one is still taking back.
    turn: Arc<Mutex<()>>,
}

impl Typist {
    pub fn new(keys: Arc<dyn LiveKeys>) -> Self {
        Self {
            keys,
            turn: Arc::default(),
        }
    }

    /// Types into `app`, and only there: the insertion at the end of the take
    /// serves any other application.
    pub fn start(&self, app: Option<String>) -> std::io::Result<Typing> {
        let mut page = Page {
            keys: Arc::clone(&self.keys),
            app,
            writer: DirectStreamWriter::new(),
            is_stuck: false,
            is_lost: false,
        };
        let turn = Arc::clone(&self.turn);
        let (steps, inbox) = mpsc::channel();
        std::thread::Builder::new()
            .name("live-typing".to_owned())
            .spawn(move || {
                let _turn = turn.lock().unwrap_or_else(PoisonError::into_inner);
                page.run(&inbox);
            })?;
        Ok(Typing { steps })
    }
}

enum Step {
    Heard(String),
    Finish {
        text: String,
        after: AfterInsert,
        done: mpsc::Sender<Result<bool, FsError>>,
    },
    Erase,
}

/// One take that is typed while it is spoken. Dropping it leaves the text as it
/// is.
pub struct Typing {
    steps: mpsc::Sender<Step>,
}

impl Typing {
    /// Everything that was heard of the take so far. Never waits.
    pub fn heard(&self, text: String) {
        // A take that ended does not care.
        let _ = self.steps.send(Step::Heard(text));
    }

    /// Takes back what was typed. Never waits.
    pub fn erase(&self) {
        let _ = self.steps.send(Step::Erase);
    }

    /// Turns what was typed into `text`. `false` when nothing had been typed,
    /// so the text still has to be inserted.
    fn finish(&self, text: &str, after: AfterInsert) -> Result<bool, FsError> {
        let (done, answer) = mpsc::channel();
        let _ = self.steps.send(Step::Finish {
            text: text.to_owned(),
            after,
            done,
        });
        answer.recv().unwrap_or_else(|_| {
            Err(FsError::new(
                "paste.failed",
                "The live text was not completed",
            ))
        })
    }
}

/// How an edit went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edit {
    Done,
    /// The user holds a key that would change the ones to send.
    Held,
    Refused,
}

/// What a take has typed so far.
struct Page {
    keys: Arc<dyn LiveKeys>,
    app: Option<String>,
    /// Knows exactly what is in the document.
    writer: DirectStreamWriter,
    /// An edit was refused. Only the end tries again.
    is_stuck: bool,
    /// Typing failed halfway: nobody knows what is in the document.
    is_lost: bool,
}

/// The characters of `text` that reach a document, each erased by one key.
fn arriving(text: &str) -> String {
    text.replace(['\r', '\0'], "")
}

impl Page {
    fn run(&mut self, steps: &mpsc::Receiver<Step>) {
        while let Ok(mut step) = steps.recv() {
            // Only the newest text counts.
            while matches!(step, Step::Heard(_))
                && let Ok(newer) = steps.try_recv()
            {
                step = newer;
            }
            match step {
                Step::Heard(text) => self.follow(&text),
                Step::Finish { text, after, done } => {
                    let _ = done.send(self.finish(&text, after));
                    return;
                }
                Step::Erase => return self.erase(),
            }
        }
    }

    fn is_focused(&self) -> bool {
        self.keys.focused_app() == self.app
    }

    fn follow(&mut self, text: &str) {
        let text = arriving(text.trim());
        if text.is_empty() || self.is_stuck || self.is_lost || !self.is_focused() {
            return;
        }
        let mut delta = self.writer.clone().push_partial(&text);
        // A held key is no trouble: the next text brings the same correction.
        if self.edit(&mut delta) == Edit::Refused {
            self.is_stuck = true;
            log::warn!("The live text cannot be corrected here; it is completed at the end");
        }
    }

    fn finish(&mut self, text: &str, after: AfterInsert) -> Result<bool, FsError> {
        let end = self.writer.clone().finalize(&arriving(text));
        if !self.is_lost {
            if !end.suppress_full_paste {
                return Ok(false);
            }
            if self.is_focused() && self.edit_patiently(&end.delta) {
                if !text.is_empty() {
                    self.keys.finish(after);
                }
                return Ok(true);
            }
        }
        // Inserting it whole would leave the text there twice.
        self.keys.copy(text)?;
        Err(FsError::new(
            "paste.live",
            "What was typed while you spoke could not be completed",
        )
        .with_remedy("The whole text is on the clipboard; paste it over what was typed"))
    }

    fn erase(&mut self) {
        let delta = self.writer.clone().abort();
        if delta.is_empty() && !self.is_lost {
            return;
        }
        if self.is_lost || !self.is_focused() || !self.edit_patiently(&delta) {
            log::warn!("The text of a cancelled take could not be taken back");
        }
    }

    fn edit_patiently(&mut self, delta: &StreamDelta) -> bool {
        let mut remaining = delta.clone();
        for _ in 0..RELEASE_ATTEMPTS {
            match self.edit(&mut remaining) {
                Edit::Done => return true,
                Edit::Held => std::thread::sleep(RELEASE_POLL),
                Edit::Refused => return false,
            }
        }
        false
    }

    /// Sends the keys and notes what they did, one step at a time.
    ///
    /// Clears `delta.backspaces` once backspaces succeed so a subsequent `ModifiersHeld`
    /// retries only `delta.append` without truncating already-erased text.
    fn edit(&mut self, delta: &mut StreamDelta) -> Edit {
        if delta.backspaces > 0 {
            match self.keys.backspace(delta.backspaces) {
                PasteOutcome::Pasted { .. } | PasteOutcome::Skipped => {
                    let shown = self.writer.displayed();
                    let kept = shown.chars().count().saturating_sub(delta.backspaces);
                    let kept: String = shown.chars().take(kept).collect();
                    self.writer.push_partial(&kept);
                    delta.backspaces = 0;
                }
                PasteOutcome::ModifiersHeld => return Edit::Held,
                PasteOutcome::CopiedToClipboard
                | PasteOutcome::ElevatedTargetFallbackToClipboard
                | PasteOutcome::ElevatedTarget
                | PasteOutcome::CorrectionFallbackToClipboard
                | PasteOutcome::Failed(_) => return Edit::Refused,
            }
        }
        if delta.append.is_empty() {
            return Edit::Done;
        }
        match self.keys.type_text(&delta.append) {
            PasteOutcome::Pasted { .. } | PasteOutcome::Skipped => {
                let longer = format!("{}{}", self.writer.displayed(), delta.append);
                self.writer.push_partial(&longer);
                delta.append.clear();
                Edit::Done
            }
            PasteOutcome::ModifiersHeld => Edit::Held,
            PasteOutcome::Failed(_) => {
                self.is_lost = true;
                Edit::Refused
            }
            PasteOutcome::CopiedToClipboard
            | PasteOutcome::ElevatedTargetFallbackToClipboard
            | PasteOutcome::ElevatedTarget
            | PasteOutcome::CorrectionFallbackToClipboard => Edit::Refused,
        }
    }
}

/// The desktop of a take that is typed while it is spoken: its insertion
/// completes what is there instead of adding the text once more.
pub struct TypedDesktop {
    inner: Arc<dyn Desktop>,
    typing: Typing,
}

impl TypedDesktop {
    pub fn new(inner: Arc<dyn Desktop>, typing: Typing) -> Self {
        Self { inner, typing }
    }

    /// The take came to nothing.
    pub fn erase(&self) {
        self.typing.erase();
    }
}

impl Desktop for TypedDesktop {
    fn foreground_app(&self) -> Option<String> {
        self.inner.foreground_app()
    }

    fn insert(&self, text: &str, method: InsertMethod, after: AfterInsert) -> Result<(), FsError> {
        if self.typing.finish(text, after)? {
            return Ok(());
        }
        self.inner.insert(text, method, after)
    }

    fn replace(
        &self,
        previous: &str,
        text: &str,
        method: InsertMethod,
        after: AfterInsert,
    ) -> Result<(), FsError> {
        self.inner.replace(previous, text, method, after)
    }
}

/// A document that is typed into, shared with the tests of the runtime.
#[cfg(test)]
pub mod testing {
    use std::sync::MutexGuard;
    use std::time::Instant;

    use super::*;

    #[derive(Default)]
    pub struct Document {
        pub text: String,
        pub clipboard: Option<String>,
        pub focus: Option<String>,
        /// How many more backspaces find a modifier held down.
        pub held: u32,
        pub typing_fails: bool,
        /// Everything that was ever typed.
        pub typed: Vec<String>,
    }

    #[derive(Default)]
    pub struct FakeKeys(Mutex<Document>);

    impl FakeKeys {
        pub fn document(&self) -> MutexGuard<'_, Document> {
            self.0.lock().expect("not poisoned")
        }

        /// Waits until the document reads `text`.
        pub fn expect(&self, text: &str) {
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.document().text != text {
                let now = self.document().text.clone();
                assert!(Instant::now() < deadline, "{now:?} is not {text:?}");
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }

    impl LiveKeys for FakeKeys {
        fn focused_app(&self) -> Option<String> {
            self.document().focus.clone()
        }

        fn type_text(&self, text: &str) -> PasteOutcome {
            let mut document = self.document();
            if document.typing_fails {
                return PasteOutcome::Failed("no keyboard".to_owned());
            }
            document.text.push_str(text);
            document.typed.push(text.to_owned());
            PasteOutcome::Pasted {
                chars: text.chars().count(),
            }
        }

        fn backspace(&self, count: usize) -> PasteOutcome {
            let mut document = self.document();
            if document.held > 0 {
                document.held -= 1;
                return PasteOutcome::ModifiersHeld;
            }
            for _ in 0..count {
                assert!(document.text.pop().is_some(), "erased the user's own text");
            }
            PasteOutcome::Pasted { chars: 0 }
        }

        fn finish(&self, after: AfterInsert) {
            self.document().text.push_str(match after {
                AfterInsert::Nothing => "",
                AfterInsert::Space => " ",
                AfterInsert::Newline | AfterInsert::Enter => "\n",
            });
        }

        fn copy(&self, text: &str) -> Result<(), FsError> {
            self.document().clipboard = Some(text.to_owned());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::FakeKeys;
    use super::*;

    /// Counts the insertions that did not go through the keyboard.
    #[derive(Default)]
    struct Whole(Mutex<Vec<String>>);

    impl Desktop for Whole {
        fn foreground_app(&self) -> Option<String> {
            None
        }

        fn insert(&self, text: &str, _: InsertMethod, _: AfterInsert) -> Result<(), FsError> {
            self.0.lock().expect("not poisoned").push(text.to_owned());
            Ok(())
        }

        fn replace(
            &self,
            _: &str,
            _: &str,
            _: InsertMethod,
            _: AfterInsert,
        ) -> Result<(), FsError> {
            Ok(())
        }
    }

    struct Bench {
        keys: Arc<FakeKeys>,
        whole: Arc<Whole>,
        desktop: TypedDesktop,
    }

    impl Bench {
        fn new() -> Self {
            let keys = Arc::new(FakeKeys::default());
            let whole = Arc::new(Whole::default());
            let typing = Typist::new(keys.clone())
                .start(None)
                .expect("the thread starts");
            Self {
                keys,
                desktop: TypedDesktop::new(whole.clone(), typing),
                whole,
            }
        }

        /// Hears `text` and waits until it is typed.
        fn hear(&self, text: &str) {
            self.desktop.typing.heard(text.to_owned());
            self.keys.expect(text.trim());
        }

        fn insert(&self, text: &str, after: AfterInsert) -> Result<(), FsError> {
            self.desktop
                .insert(text, InsertMethod::DirectStreaming, after)
        }

        fn inserted_whole(&self) -> Vec<String> {
            self.whole.0.lock().expect("not poisoned").clone()
        }
    }

    #[test]
    fn a_take_is_typed_as_it_is_heard_and_only_once() {
        let bench = Bench::new();
        bench.hear(" the cat");
        bench.hear(" the cat sat on the mat");
        bench.hear(" the cat sat on the log");
        bench
            .insert("The cat sat on the log.", AfterInsert::Space)
            .expect("completed");
        assert_eq!(bench.keys.document().text, "The cat sat on the log. ");
        assert!(bench.inserted_whole().is_empty());
        // Only what changed was typed again.
        assert_eq!(
            bench.keys.document().typed[..3],
            ["the cat", " sat on the mat", "log"]
        );
    }

    #[test]
    fn a_polished_text_replaces_what_was_typed() {
        let bench = Bench::new();
        bench.hear("so um i think we should go");
        bench
            .insert("I think we should go.", AfterInsert::Nothing)
            .expect("completed");
        assert_eq!(bench.keys.document().text, "I think we should go.");
        assert!(bench.inserted_whole().is_empty());
    }

    #[test]
    fn a_take_that_typed_nothing_is_inserted_whole() {
        let bench = Bench::new();
        bench
            .insert("Hello.", AfterInsert::Nothing)
            .expect("inserted");
        assert_eq!(bench.inserted_whole(), ["Hello."]);
        assert!(bench.keys.document().text.is_empty());
    }

    #[test]
    fn a_cancelled_take_takes_back_its_own_text_and_nothing_else() {
        let bench = Bench::new();
        bench.keys.document().text = "Dear café, ".to_owned();
        bench.desktop.typing.heard("naïve wörds".to_owned());
        bench.keys.expect("Dear café, naïve wörds");
        bench.desktop.erase();
        bench.keys.expect("Dear café, ");
        // Nothing that comes late is typed.
        bench.desktop.typing.heard("naïve wörds again".to_owned());
        assert!(bench.insert("Naïve wörds.", AfterInsert::Nothing).is_err());
        assert_eq!(bench.keys.document().text, "Dear café, ");
        assert!(bench.inserted_whole().is_empty());
    }

    #[test]
    fn a_correction_waits_for_the_hotkey_to_be_released() {
        let bench = Bench::new();
        bench.hear("hello word");
        bench.keys.document().held = 2;
        bench
            .insert("hello world", AfterInsert::Nothing)
            .expect("completed");
        assert_eq!(bench.keys.document().text, "hello world");
    }

    #[test]
    fn a_moved_focus_keeps_the_text_together_on_the_clipboard() {
        let bench = Bench::new();
        bench.hear("hello");
        bench.keys.document().focus = Some("Other.exe".to_owned());
        bench.desktop.typing.heard("hello big world".to_owned());
        let refused = bench
            .insert("Hello big world.", AfterInsert::Enter)
            .expect_err("the document is out of reach");
        assert_eq!(refused.code(), "paste.live");
        assert!(refused.remedy().is_some());
        let document = bench.keys.document();
        assert_eq!(document.text, "hello", "nothing reached the other window");
        assert_eq!(document.clipboard.as_deref(), Some("Hello big world."));
        drop(document);
        assert!(bench.inserted_whole().is_empty());
    }

    #[test]
    fn typing_that_failed_halfway_is_not_continued() {
        let bench = Bench::new();
        bench.hear("hello");
        bench.keys.document().typing_fails = true;
        bench.desktop.typing.heard("hello world".to_owned());
        assert!(bench.insert("Hello world.", AfterInsert::Nothing).is_err());
        let document = bench.keys.document();
        assert_eq!(document.clipboard.as_deref(), Some("Hello world."));
        drop(document);
        assert!(bench.inserted_whole().is_empty());
    }
}
