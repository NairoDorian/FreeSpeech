//! Puts text into the focused application.
//!
//! [`PasteWorker`] owns one thread that runs insertions one after another: two overlapping pastes
//! would save each other's transcript as "the user's clipboard", and two overlapping chords leave a
//! modifier latched. Callers get a [`PasteReply`] to await, so no UI frame waits for the delays a
//! paste needs.
//!
//! On macOS keystrokes have to be posted from the main thread, so the worker hops there. Waiting
//! for a [`PasteReply`] *on* the main thread with [`PasteReply::wait`] would therefore deadlock;
//! await [`PasteReply::outcome`] instead.

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// How long the modifier of a paste chord stays down after the key. Most applications read it from
/// the key event, but some poll the keyboard state when they handle it.
const CHORD_HOLD: Duration = Duration::from_millis(100);

/// Time between the insertion and the auto-submit key.
const AUTO_SUBMIT_DELAY: Duration = Duration::from_millis(50);

/// How long a key that a held modifier would change waits for the user to let go of it.
const RELEASE_TIMEOUT: Duration = Duration::from_secs(1);
const RELEASE_POLL: Duration = Duration::from_millis(10);

/// Above this, a correction goes to the clipboard: erasing key by key would take seconds and could
/// not be stopped.
const MAX_ERASED_CHARS: usize = 10_000;

/// How text reaches the focused application. The names are those of the settings file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PasteMethod {
    /// Clipboard and Ctrl+V (Cmd+V on macOS).
    CtrlV,
    /// Types the text.
    Direct,
    /// Types the live transcript while it forms, through [`PasteWorker::type_text`],
    /// [`PasteWorker::backspace`] and [`PasteWorker::finish_live`]. Submitted as a whole, the text
    /// is typed as with `Direct`.
    DirectStreaming,
    /// Leaves the text on the clipboard and sends no key.
    ClipboardOnly,
    /// Does nothing, except for [`ClipboardHandling::CopyToClipboard`].
    None,
    /// Clipboard and Shift+Insert (Cmd+V on macOS, which has no such shortcut).
    ShiftInsert,
    /// Clipboard and Ctrl+Shift+V (Cmd+Shift+V on macOS).
    CtrlShiftV,
    /// Runs [`PasteOptions::external_script`] with the text as its argument.
    ExternalScript,
}

impl Default for PasteMethod {
    fn default() -> Self {
        if cfg!(target_os = "linux") {
            Self::Direct
        } else {
            Self::CtrlV
        }
    }
}

impl PasteMethod {
    /// Whether this method works by sending keystrokes to the focused window.
    pub fn sends_keys(self) -> bool {
        match self {
            Self::CtrlV
            | Self::CtrlShiftV
            | Self::ShiftInsert
            | Self::Direct
            | Self::DirectStreaming => true,
            Self::ClipboardOnly | Self::None | Self::ExternalScript => false,
        }
    }

    fn chord(self) -> Option<Combo> {
        let mac = cfg!(target_os = "macos");
        let paste = Combo {
            ctrl: !mac,
            shift: false,
            meta: mac,
            key: ComboKey::V,
        };
        match self {
            Self::CtrlV => Some(paste),
            Self::CtrlShiftV => Some(Combo {
                shift: true,
                ..paste
            }),
            Self::ShiftInsert if mac => Some(paste),
            Self::ShiftInsert => Some(Combo {
                shift: true,
                ..Combo::plain(ComboKey::Insert)
            }),
            _ => None,
        }
    }
}

/// What the clipboard holds once the text has been inserted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipboardHandling {
    /// What it held before.
    #[default]
    DontModify,
    /// The inserted text.
    CopyToClipboard,
}

/// The key sent after an insertion when [`PasteOptions::auto_submit`] is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoSubmitKey {
    #[default]
    Enter,
    CtrlEnter,
    CmdEnter,
}

impl AutoSubmitKey {
    fn combo(self) -> Combo {
        Combo {
            ctrl: self == Self::CtrlEnter,
            meta: self == Self::CmdEnter,
            ..Combo::plain(ComboKey::Return)
        }
    }
}

/// The program that types on Linux. Ignored elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypingTool {
    /// The first installed one that works on the running desktop.
    #[default]
    Auto,
    Wtype,
    Kwtype,
    Dotool,
    Ydotool,
    Xdotool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PasteOptions {
    pub method: PasteMethod,
    pub clipboard_handling: ClipboardHandling,
    /// Time between writing the clipboard and the paste chord.
    pub delay_before: Duration,
    /// Time between the paste chord and restoring the clipboard.
    pub delay_after: Duration,
    pub append_trailing_space: bool,
    pub append_trailing_newline: bool,
    pub auto_submit: bool,
    pub auto_submit_key: AutoSubmitKey,
    pub typing_tool: TypingTool,
    pub external_script: Option<String>,
}

impl Default for PasteOptions {
    fn default() -> Self {
        Self {
            method: PasteMethod::default(),
            clipboard_handling: ClipboardHandling::default(),
            delay_before: Duration::from_millis(60),
            delay_after: Duration::from_millis(60),
            append_trailing_space: false,
            append_trailing_newline: false,
            auto_submit: false,
            auto_submit_key: AutoSubmitKey::default(),
            typing_tool: TypingTool::default(),
            external_script: None,
        }
    }
}

impl PasteOptions {
    /// What is appended to a text that is not empty.
    fn trailer(&self) -> &'static str {
        match (self.append_trailing_space, self.append_trailing_newline) {
            (true, true) => " \n",
            (true, false) => " ",
            (false, true) => "\n",
            (false, false) => "",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PasteRequest {
    pub text: String,
    pub options: PasteOptions,
}

impl PasteRequest {
    /// The text with the configured trailing space and newline. Empty text stays empty.
    fn prepared_text(&self) -> String {
        let mut text = self.text.clone();
        if !text.is_empty() {
            text.push_str(self.options.trailer());
        }
        text
    }
}

/// What became of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PasteOutcome {
    /// The text was sent to the focused application, which does not acknowledge it. `chars` is the
    /// number of characters inserted, trailing space and newline included: the count
    /// [`PasteWorker::fix_last_take_replace`] takes.
    Pasted {
        chars: usize,
    },
    /// The text is on the clipboard, as configured.
    CopiedToClipboard,
    /// There was nothing to do: no text, or [`PasteMethod::None`].
    Skipped,
    /// The focused window belongs to a process with more rights than this one (Windows: "Run as
    /// administrator"), and Windows drops keystrokes sent to it. The text is on the clipboard
    /// instead, for the user to paste.
    ElevatedTargetFallbackToClipboard,
    /// As above for a keystroke of the live transcript: nothing was typed, and the clipboard is
    /// untouched because this was only a fragment.
    ElevatedTarget,
    /// The text to correct cannot be replaced safely, so nothing was erased and the corrected text
    /// is on the clipboard. The focus moved to another window or the platform does not tell where
    /// it is (Linux), the text was already submitted, it is too long, it has characters that
    /// editors erase in different ways, or a modifier key stayed down.
    CorrectionFallbackToClipboard,
    /// The user holds a modifier that would change the keys of this live job: Ctrl+Backspace erases
    /// a word. Nothing was sent; repeat the job once the key is released.
    ModifiersHeld,
    Failed(String),
}

/// The answer to one request.
#[derive(Debug)]
pub struct PasteReply(async_channel::Receiver<PasteOutcome>);

impl PasteReply {
    pub async fn outcome(self) -> PasteOutcome {
        self.0.recv().await.unwrap_or_else(|_| worker_is_gone())
    }

    /// Blocks until the request is done. Never call it on the main thread.
    pub fn wait(self) -> PasteOutcome {
        self.0.recv_blocking().unwrap_or_else(|_| worker_is_gone())
    }
}

fn worker_is_gone() -> PasteOutcome {
    PasteOutcome::Failed("the paste worker is not running".to_owned())
}

enum Job {
    Paste(PasteRequest),
    Type { text: String, tool: TypingTool },
    Backspace(usize),
    FinishLive(PasteOptions),
    FixLast { erase: usize, text: String },
}

/// Handle to the paste thread. Clones share it; it ends, after its queue, when the last is dropped.
#[derive(Clone)]
pub struct PasteWorker {
    jobs: mpsc::Sender<(Job, async_channel::Sender<PasteOutcome>)>,
}

impl PasteWorker {
    pub fn start() -> io::Result<Self> {
        Self::start_with(DesktopHost::default)
    }

    fn start_with<H: PasteHost>(host: impl FnOnce() -> H + Send + 'static) -> io::Result<Self> {
        let (jobs, queue) = mpsc::channel::<(Job, async_channel::Sender<PasteOutcome>)>();
        thread::Builder::new()
            .name("paste".to_owned())
            .spawn(move || {
                let mut inserter = Inserter::new(host());
                for (job, reply) in queue {
                    let outcome = catch_unwind(AssertUnwindSafe(|| inserter.run(job)))
                        .unwrap_or_else(|_| PasteOutcome::Failed("the paste panicked".to_owned()));
                    if let PasteOutcome::Failed(reason) = &outcome {
                        log::warn!("Paste failed: {reason}");
                    }
                    // The caller may not care about the outcome.
                    let _ = reply.try_send(outcome);
                }
            })?;
        Ok(Self { jobs })
    }

    /// Inserts a finished text.
    pub fn submit(&self, request: PasteRequest) -> PasteReply {
        self.queue(Job::Paste(request))
    }

    /// Types a fragment of the live transcript.
    pub fn type_text(&self, text: impl Into<String>, tool: TypingTool) -> PasteReply {
        self.queue(Job::Type {
            text: text.into(),
            tool,
        })
    }

    /// Erases the last `count` characters of the live transcript, or nothing at all: it fails when
    /// the focus has moved, or when those characters are not known to be in front of the caret.
    ///
    /// Await the outcome before typing what replaces them. During push-to-talk it can be
    /// [`PasteOutcome::ModifiersHeld`], and the correction then has to wait for the release.
    pub fn backspace(&self, count: usize) -> PasteReply {
        self.queue(Job::Backspace(count))
    }

    /// Ends a live transcript: types the trailing space and newline, and sends the auto-submit key,
    /// as `options` say. Its method and clipboard settings do not apply, because the live text may
    /// be spread over several windows.
    ///
    /// The `chars` of [`PasteOutcome::Pasted`] count the whole live text in this window, trailing
    /// space and newline included. Without such text the job is skipped.
    pub fn finish_live(&self, options: PasteOptions) -> PasteReply {
        self.queue(Job::FinishLive(options))
    }

    /// Replaces the last `prev_char_count` characters this worker inserted with `new_text`, sent
    /// the way they were (trailing space and newline included, auto-submit excluded).
    ///
    /// The caret has to be where the insertion left it: no platform tells whether it moved within
    /// the window. What can be checked is, see [`PasteOutcome::CorrectionFallbackToClipboard`].
    pub fn fix_last_take_replace(
        &self,
        prev_char_count: usize,
        new_text: impl Into<String>,
    ) -> PasteReply {
        self.queue(Job::FixLast {
            erase: prev_char_count,
            text: new_text.into(),
        })
    }

    fn queue(&self, job: Job) -> PasteReply {
        let (reply, outcome) = async_channel::bounded(1);
        // If the thread is gone, the sender is dropped with the job and the reply says so.
        let _ = self.jobs.send((job, reply));
        PasteReply(outcome)
    }
}

/// The executable name of the focused application, e.g. `Code.exe`, for per-application rules.
///
/// macOS has no such name and gives the localized application name. Linux returns `None`: Wayland
/// does not expose it. A handful of system calls; safe to call from any thread.
pub fn foreground_app_name() -> Option<String> {
    os::foreground_app_name()
}

/// Whether Windows drops the keystrokes this process sends to the focused window. Always `false` on
/// other platforms.
pub fn foreground_window_is_elevated() -> bool {
    os::foreground_blocks_input()
}

/// The Linux typing tools installed, `Auto` first. Empty on other platforms.
pub fn available_typing_tools() -> Vec<TypingTool> {
    #[cfg(target_os = "linux")]
    {
        linux::available_tools()
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComboKey {
    V,
    Insert,
    Return,
    Backspace,
}

/// A key with the modifiers held around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Combo {
    ctrl: bool,
    shift: bool,
    meta: bool,
    key: ComboKey,
}

impl Combo {
    const fn plain(key: ComboKey) -> Self {
        Self {
            ctrl: false,
            shift: false,
            meta: false,
            key,
        }
    }
}

/// Identifies the focused window: window and process, as far as the platform tells.
type Target = (usize, u32);

/// What an insertion needs from the desktop.
trait PasteHost {
    type Saved;

    /// The focused window; `None` where the platform does not tell.
    fn target(&mut self) -> Option<Target>;
    fn target_blocks_input(&mut self) -> bool;
    /// Whether the user holds a modifier that would combine with the keys sent.
    fn modifiers_held(&mut self) -> bool;
    fn save_clipboard(&mut self) -> Self::Saved;
    fn set_clipboard(&mut self, text: &str) -> Result<(), String>;
    fn restore_clipboard(&mut self, saved: Self::Saved);
    fn type_text(&mut self, text: &str, tool: TypingTool) -> Result<(), String>;
    /// Holds the modifiers, clicks the key `times` times, waits `hold`, releases the modifiers. They
    /// are released even when a click fails.
    fn press(&mut self, combo: Combo, times: usize, hold: Duration) -> Result<(), String>;
    fn run_script(&mut self, script: &str, text: &str) -> Result<(), String>;
    fn sleep(&mut self, duration: Duration);
}

/// Where the last insertion went, for the correction that may follow.
struct LastInsertion {
    options: PasteOptions,
    target: Option<Target>,
    /// What is known to end at the caret. Nothing beyond it is ever erased.
    text: String,
}

impl LastInsertion {
    /// Where the last `count` characters of the text start, if that many backspaces take away
    /// exactly those.
    fn erase_start(&self, count: usize) -> Option<usize> {
        if count == 0 {
            return Some(self.text.len());
        }
        let (start, _) = self.text.char_indices().rev().nth(count - 1)?;
        let (kept, erased) = self.text.split_at(start);
        let clustered = kept.ends_with('\u{200D}') || erased.chars().any(joins_neighbour);
        (!clustered).then_some(start)
    }
}

struct Inserter<H> {
    host: H,
    last: Option<LastInsertion>,
}

impl<H: PasteHost> Inserter<H> {
    fn new(host: H) -> Self {
        Self { host, last: None }
    }

    fn run(&mut self, job: Job) -> PasteOutcome {
        match job {
            Job::Paste(request) => self.paste(request),
            Job::Type { text, tool } => self.type_fragment(&text, tool),
            Job::Backspace(count) => self.erase_fragment(count),
            Job::FinishLive(options) => self.finish_live(options),
            Job::FixLast { erase, text } => self.fix_last(erase, text),
        }
    }

    fn paste(&mut self, request: PasteRequest) -> PasteOutcome {
        let text = request.prepared_text();
        if text.is_empty() {
            return PasteOutcome::Skipped;
        }
        let options = request.options;
        let target = self.host.target();
        let mut inserted = String::new();
        let outcome = self.deliver(&text, &options, &mut inserted);
        self.last = Some(LastInsertion {
            options,
            target,
            text: inserted,
        });
        outcome
    }

    /// `inserted` receives what a correction may erase afterwards.
    fn deliver(
        &mut self,
        text: &str,
        options: &PasteOptions,
        inserted: &mut String,
    ) -> PasteOutcome {
        match options.method {
            PasteMethod::None if options.clipboard_handling == ClipboardHandling::DontModify => {
                return PasteOutcome::Skipped;
            }
            PasteMethod::None | PasteMethod::ClipboardOnly => {
                return self.copy(text, PasteOutcome::CopiedToClipboard);
            }
            _ => {}
        }
        if options.method.sends_keys() && self.host.target_blocks_input() {
            return self.copy(text, PasteOutcome::ElevatedTargetFallbackToClipboard);
        }

        if let Err(reason) = self.insert(text, options, 0) {
            return PasteOutcome::Failed(reason);
        }
        let chars = inserted_chars(text);
        let submitted = self.auto_submit(options);
        // A script may have sent the text anywhere, and submitted text is out of reach.
        if options.method.sends_keys() && !submitted {
            *inserted = inserted_text(text);
        }
        self.copy_if_configured(text, options);
        PasteOutcome::Pasted { chars }
    }

    /// Sends the submit key if configured. Returns whether it was sent.
    fn auto_submit(&mut self, options: &PasteOptions) -> bool {
        if !options.auto_submit {
            return false;
        }
        self.host.sleep(AUTO_SUBMIT_DELAY);
        let pressed = if self.modifiers_released() {
            let combo = options.auto_submit_key.combo();
            self.host.press(combo, 1, Duration::ZERO)
        } else {
            Err("a modifier key is held down".to_owned())
        };
        if let Err(reason) = &pressed {
            log::warn!("The text was inserted, but not submitted: {reason}");
        }
        pressed.is_ok()
    }

    /// Waits a moment for the user to let go of the modifiers, typically those of the hotkey that
    /// led here. Returns whether they did.
    fn modifiers_released(&mut self) -> bool {
        let mut waited = Duration::ZERO;
        while self.host.modifiers_held() {
            if waited >= RELEASE_TIMEOUT {
                return false;
            }
            self.host.sleep(RELEASE_POLL);
            waited += RELEASE_POLL;
        }
        true
    }

    /// Erases `erase` characters and puts `text` in their place.
    fn insert(&mut self, text: &str, options: &PasteOptions, erase: usize) -> Result<(), String> {
        if options.method == PasteMethod::ExternalScript {
            let script = options
                .external_script
                .as_deref()
                .filter(|script| !script.is_empty())
                .ok_or("no external script is configured")?;
            return self.host.run_script(script, text);
        }
        let Some(chord) = options.method.chord() else {
            self.erase(erase)?;
            return self.host.type_text(text, options.typing_tool);
        };

        let saved = self.host.save_clipboard();
        // Not restored when this fails: the clipboard was not replaced, and restoring one that was
        // saved as empty would clear it.
        self.host.set_clipboard(text)?;
        self.host.sleep(options.delay_before);
        let pasted = self
            .erase(erase)
            .and_then(|()| self.host.press(chord, 1, CHORD_HOLD));
        self.host.sleep(options.delay_after);
        self.host.restore_clipboard(saved);
        pasted
    }

    fn erase(&mut self, count: usize) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let backspace = Combo::plain(ComboKey::Backspace);
        self.host.press(backspace, count, Duration::ZERO)
    }

    fn type_fragment(&mut self, text: &str, tool: TypingTool) -> PasteOutcome {
        if text.is_empty() {
            return PasteOutcome::Skipped;
        }
        if self.host.target_blocks_input() {
            return PasteOutcome::ElevatedTarget;
        }
        let target = self.host.target();
        // Fragments add up as long as they land in the same window.
        let mut inserted = match self.last.take() {
            Some(last)
                if last.options.method == PasteMethod::DirectStreaming && last.target == target =>
            {
                last.text
            }
            _ => String::new(),
        };
        let typed = self.host.type_text(text, tool);
        if typed.is_ok() {
            inserted.push_str(&inserted_text(text));
        } else {
            // Nobody knows how much of the fragment arrived.
            inserted.clear();
        }
        self.last = Some(LastInsertion {
            options: PasteOptions {
                method: PasteMethod::DirectStreaming,
                typing_tool: tool,
                ..PasteOptions::default()
            },
            target,
            text: inserted,
        });
        match typed {
            Ok(()) => PasteOutcome::Pasted {
                chars: inserted_chars(text),
            },
            Err(reason) => PasteOutcome::Failed(reason),
        }
    }

    fn erase_fragment(&mut self, count: usize) -> PasteOutcome {
        if count == 0 {
            return PasteOutcome::Skipped;
        }
        if self.host.target_blocks_input() {
            return PasteOutcome::ElevatedTarget;
        }
        let target = self.host.target();
        let start = self
            .last
            .as_ref()
            .filter(|last| last.target == target)
            .and_then(|last| last.erase_start(count));
        let Some(start) = start else {
            return PasteOutcome::Failed(format!(
                "nothing was erased: the last {count} characters may not be those of the live text"
            ));
        };
        // Not waited for: push-to-talk holds its keys for the whole take.
        if self.host.modifiers_held() {
            return PasteOutcome::ModifiersHeld;
        }
        let erased = self.erase(count);
        if let Some(last) = &mut self.last {
            // After a failure nobody knows what is in front of the caret.
            last.text.truncate(if erased.is_ok() { start } else { 0 });
        }
        match erased {
            Ok(()) => PasteOutcome::Pasted { chars: 0 },
            Err(reason) => PasteOutcome::Failed(reason),
        }
    }

    fn finish_live(&mut self, options: PasteOptions) -> PasteOutcome {
        let live_target = match &self.last {
            Some(last)
                if last.options.method == PasteMethod::DirectStreaming && !last.text.is_empty() =>
            {
                last.target
            }
            _ => return PasteOutcome::Skipped,
        };
        let trailer = options.trailer();
        if !trailer.is_empty() || options.auto_submit {
            if !self.modifiers_released() {
                return PasteOutcome::ModifiersHeld;
            }
            if self.host.target_blocks_input() {
                return PasteOutcome::ElevatedTarget;
            }
            // Enter must not reach a window that did not get the text.
            if self.host.target() != live_target {
                return PasteOutcome::Failed(
                    "the live text was not finished: the focus moved to another window".to_owned(),
                );
            }
        }
        if !trailer.is_empty() {
            let typed = self.type_fragment(trailer, options.typing_tool);
            if !matches!(typed, PasteOutcome::Pasted { .. }) {
                return typed;
            }
        }
        let submitted = self.auto_submit(&options);
        let Some(last) = &mut self.last else {
            return PasteOutcome::Skipped;
        };
        let chars = last.text.chars().count();
        // A correction appends the same trailing characters.
        last.options = PasteOptions {
            method: PasteMethod::DirectStreaming,
            clipboard_handling: ClipboardHandling::DontModify,
            ..options
        };
        if submitted {
            last.text.clear();
        }
        PasteOutcome::Pasted { chars }
    }

    fn fix_last(&mut self, erase: usize, new_text: String) -> PasteOutcome {
        let Some(last) = &self.last else {
            return PasteOutcome::Failed("nothing has been inserted yet".to_owned());
        };
        let target = last.target;
        // Where the platform does not name the focused window, it may be any.
        let can_replace =
            target.is_some() && erase <= MAX_ERASED_CHARS && last.erase_start(erase).is_some();
        let request = PasteRequest {
            text: new_text,
            options: PasteOptions {
                auto_submit: false,
                ..last.options.clone()
            },
        };
        if matches!(
            request.options.method,
            PasteMethod::None | PasteMethod::ClipboardOnly
        ) {
            return self.paste(request);
        }

        let text = request.prepared_text();
        let sends_keys = request.options.method.sends_keys();
        // The focus is looked at after the wait, in which it may move.
        if !can_replace
            || (sends_keys && !self.modifiers_released())
            || self.host.target() != target
            || (sends_keys && self.host.target_blocks_input())
        {
            if text.is_empty() {
                return PasteOutcome::Skipped;
            }
            return self.copy(&text, PasteOutcome::CorrectionFallbackToClipboard);
        }
        let options = request.options;
        let replaced = if text.is_empty() {
            self.erase(erase)
        } else {
            self.insert(&text, &options, erase)
        };
        let chars = inserted_chars(&text);
        self.last = Some(LastInsertion {
            options,
            target,
            // After a failure nobody knows what is in front of the caret.
            text: if replaced.is_ok() {
                inserted_text(&text)
            } else {
                String::new()
            },
        });
        if let Err(reason) = replaced {
            return PasteOutcome::Failed(reason);
        }
        if let Some(last) = &self.last {
            let options = last.options.clone();
            self.copy_if_configured(&text, &options);
        }
        PasteOutcome::Pasted { chars }
    }

    fn copy(&mut self, text: &str, outcome: PasteOutcome) -> PasteOutcome {
        match self.host.set_clipboard(text) {
            Ok(()) => outcome,
            Err(reason) => PasteOutcome::Failed(reason),
        }
    }

    fn copy_if_configured(&mut self, text: &str, options: &PasteOptions) {
        if options.clipboard_handling == ClipboardHandling::CopyToClipboard
            && !text.is_empty()
            && let Err(reason) = self.host.set_clipboard(text)
        {
            log::warn!("The text was inserted, but not copied: {reason}");
        }
    }
}

/// The characters of `text` that arrive. A line break is one, however it is spelled.
fn arriving(text: &str) -> impl Iterator<Item = char> {
    text.chars().filter(|c| !matches!(c, '\r' | '\0'))
}

fn inserted_text(text: &str) -> String {
    arriving(text).collect()
}

/// How many backspaces take `text` away again, unless it has a character that [`joins_neighbour`].
fn inserted_chars(text: &str) -> usize {
    arriving(text).count()
}

/// Whether `c` can form one visible character with the one next to it: combining marks, joiners,
/// the parts of an emoji, conjoining Hangul. Some editors erase such a group with one backspace,
/// others part by part, so the number of backspaces is not known.
///
/// Scripts that are written with many marks count as a whole. Saying yes too often only sends a
/// correction to the clipboard; saying no wrongly would erase the user's own text.
fn joins_neighbour(c: char) -> bool {
    matches!(
        u32::from(c),
        // Marks of Latin, Greek and Cyrillic.
        0x0300..=0x036F | 0x0483..=0x0489
        // Hebrew, Arabic, Syriac, Thaana, N'Ko, Samaritan and Mandaic marks.
        | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0600..=0x0605 | 0x0610..=0x061A | 0x061C | 0x064B..=0x065F | 0x0670
        | 0x06D6..=0x06ED | 0x070F | 0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0
        | 0x07EB..=0x07F3 | 0x07FD | 0x0816..=0x082D | 0x0859..=0x085B | 0x0890..=0x089F
        | 0x08CA..=0x08FF
        // The scripts of India, Thai, Lao, Tibetan and Myanmar.
        | 0x0900..=0x109F
        // Conjoining Hangul.
        | 0x1100..=0x11FF | 0xA960..=0xA97F | 0xD7B0..=0xD7FF
        // Ethiopic marks; the Philippine scripts, Khmer, Mongolian and others up to Vedic.
        | 0x135D..=0x135F | 0x1700..=0x18AF | 0x1900..=0x1CFF
        | 0x1DC0..=0x1DFF
        // Joiners and other invisible characters, and the enclosing marks of keycaps.
        | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0x20D0..=0x20FF
        | 0x2CEF..=0x2CF1 | 0x2D7F | 0x2DE0..=0x2DFF
        // Ideographic and kana marks, the halfwidth ones included.
        | 0x302A..=0x302F | 0x3099..=0x309A | 0xFF9E..=0xFF9F
        | 0xA66F..=0xA67D | 0xA69E..=0xA69F | 0xA6F0..=0xA6F1
        // Further scripts of South and South-East Asia.
        | 0xA800..=0xA95F | 0xA980..=0xAAFF | 0xABC0..=0xABFF
        | 0xFB1E | 0xFE20..=0xFE2F | 0xFEFF
        // Variation selectors, the letters of flags, skin tones, tags.
        | 0xFE00..=0xFE0F | 0x1F1E6..=0x1F1FF | 0x1F3FB..=0x1F3FF | 0xE0000..=0xE0FFF
        // Historic and minority scripts, musical and sign writing.
        | 0x101FD | 0x102E0 | 0x10376..=0x1037A | 0x10A00..=0x10A3F | 0x10AE5..=0x10AE6
        | 0x10D24..=0x10D6D | 0x10EAB..=0x10EFF | 0x10F46..=0x10F85 | 0x11000..=0x11FFF
        | 0x13430..=0x13455 | 0x16100..=0x1613F | 0x16AF0..=0x16B36 | 0x16F4F..=0x16FF1
        | 0x1BC9D..=0x1BCA3 | 0x1CF00..=0x1CF46 | 0x1D165..=0x1D1AD | 0x1D242..=0x1D244
        | 0x1DA00..=0x1DAFF | 0x1E000..=0x1E94A
    )
}

enum SavedClipboard {
    Text(String),
    Image(arboard::ImageData<'static>),
    /// It was empty, or held something that cannot be saved here, such as files.
    Nothing,
    /// It could not be read, e.g. because another application had it open.
    Unreadable,
}

/// The running desktop.
#[derive(Default)]
struct DesktopHost {
    input: os::Input,
    /// Kept open: on X11 the clipboard content lives in the process that set it.
    clipboard: Option<arboard::Clipboard>,
}

impl DesktopHost {
    fn clipboard(&mut self) -> Result<&mut arboard::Clipboard, String> {
        let clipboard = match self.clipboard.take() {
            Some(clipboard) => clipboard,
            None => arboard::Clipboard::new()
                .map_err(|err| format!("the clipboard is not available: {err}"))?,
        };
        Ok(self.clipboard.insert(clipboard))
    }
}

impl PasteHost for DesktopHost {
    type Saved = SavedClipboard;

    fn target(&mut self) -> Option<Target> {
        os::foreground_target()
    }

    fn target_blocks_input(&mut self) -> bool {
        os::foreground_blocks_input()
    }

    fn modifiers_held(&mut self) -> bool {
        os::modifiers_held()
    }

    fn save_clipboard(&mut self) -> SavedClipboard {
        let unreadable = |reason: String| {
            log::warn!("The clipboard could not be saved: {reason}");
            SavedClipboard::Unreadable
        };
        let clipboard = match self.clipboard() {
            Ok(clipboard) => clipboard,
            Err(reason) => return unreadable(reason),
        };
        match clipboard.get_text() {
            Ok(text) if !text.is_empty() => return SavedClipboard::Text(text),
            Ok(_) | Err(arboard::Error::ContentNotAvailable) => {}
            Err(err) => return unreadable(err.to_string()),
        }
        // Only looked for when there is no text: reading an image decodes the whole bitmap.
        match clipboard.get_image() {
            Ok(image) => SavedClipboard::Image(image),
            Err(arboard::Error::ContentNotAvailable) => SavedClipboard::Nothing,
            Err(err) => unreadable(err.to_string()),
        }
    }

    fn set_clipboard(&mut self, text: &str) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        if linux::uses_wl_copy() {
            return linux::wl_copy(Some(text));
        }
        self.clipboard()?
            .set_text(text)
            .map_err(|err| format!("the clipboard could not be written: {err}"))
    }

    fn restore_clipboard(&mut self, saved: SavedClipboard) {
        let restored = match saved {
            SavedClipboard::Text(text) => self.set_clipboard(&text),
            SavedClipboard::Image(image) => self
                .clipboard()
                .and_then(|clipboard| clipboard.set_image(image).map_err(|err| err.to_string())),
            // Cleared, so that the transcript does not stay behind.
            SavedClipboard::Nothing => {
                #[cfg(target_os = "linux")]
                if linux::uses_wl_copy()
                    && let Err(reason) = linux::wl_copy(None)
                {
                    log::warn!("The clipboard was not cleared: {reason}");
                }
                self.clipboard()
                    .and_then(|clipboard| clipboard.clear().map_err(|err| err.to_string()))
            }
            // Only a clipboard known to have been empty is cleared.
            SavedClipboard::Unreadable => Err("what it held is not known".to_owned()),
        };
        if let Err(reason) = restored {
            log::warn!("The clipboard was not restored: {reason}");
        }
    }

    fn type_text(&mut self, text: &str, tool: TypingTool) -> Result<(), String> {
        self.input.type_text(text, tool)
    }

    fn press(&mut self, combo: Combo, times: usize, hold: Duration) -> Result<(), String> {
        self.input.press(combo, times, hold)
    }

    fn run_script(&mut self, script: &str, text: &str) -> Result<(), String> {
        // Its output is not captured: a clipboard helper the script starts may keep the pipe open
        // for as long as it owns the clipboard.
        let status = Command::new(script)
            .arg(text)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|err| format!("the script '{script}' did not start: {err}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("the script '{script}' failed: {status}"))
        }
    }

    fn sleep(&mut self, duration: Duration) {
        thread::sleep(duration);
    }
}

/// One key of a typed text on Windows.
#[cfg(any(test, windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keystroke {
    /// A UTF-16 unit, sent without a key.
    Unicode(u16),
    Return,
    Tab,
}

/// Line breaks and tabs go as keys, because many applications ignore them as characters.
#[cfg(any(test, windows))]
fn keystrokes(text: &str) -> Vec<Keystroke> {
    let mut strokes = Vec::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => strokes.push(Keystroke::Return),
            '\t' => strokes.push(Keystroke::Tab),
            '\r' | '\0' => {}
            c => strokes.extend(
                c.encode_utf16(&mut [0; 2])
                    .iter()
                    .map(|unit| Keystroke::Unicode(*unit)),
            ),
        }
    }
    strokes
}

/// What the access token of a process says about its rights.
#[cfg(any(test, windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rights {
    elevated: bool,
    /// `0x2000` for a normal application, `0x3000` for one run as administrator.
    integrity: Option<u32>,
}

#[cfg(any(test, windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetRights {
    Known(Rights),
    /// Windows refused to tell, as it does for a process elevated under another account.
    Denied,
    /// No window is focused, or the query failed for another reason.
    Unknown,
}

/// Windows compares integrity levels; elevation stands in when one cannot be read. Without an
/// answer the insertion is attempted.
#[cfg(any(test, windows))]
fn blocks_input(target: TargetRights, ours: Option<Rights>) -> bool {
    match (target, ours) {
        (TargetRights::Denied, _) => true,
        (TargetRights::Known(theirs), Some(ours)) => match (theirs.integrity, ours.integrity) {
            (Some(theirs), Some(ours)) => theirs > ours,
            _ => theirs.elevated && !ours.elevated,
        },
        (TargetRights::Known(_), None) | (TargetRights::Unknown, _) => false,
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::path::Path;
    use std::sync::OnceLock;
    use std::thread;
    use std::time::Duration;

    use windows::Win32::Foundation::{E_ACCESSDENIED, HANDLE, HWND};
    use windows::Win32::Security::{
        GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, TOKEN_ELEVATION,
        TOKEN_MANDATORY_LABEL, TOKEN_QUERY, TokenElevation, TokenIntegrityLevel,
    };
    use windows::Win32::System::Threading::{
        GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT,
        KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC, MapVirtualKeyW,
        SendInput, VIRTUAL_KEY, VK_BACK, VK_CONTROL, VK_INSERT, VK_LWIN, VK_MENU, VK_RETURN,
        VK_RWIN, VK_SHIFT, VK_TAB, VK_V,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        FindWindowExW, GetForegroundWindow, GetWindowThreadProcessId,
    };
    use windows::core::{PCWSTR, PWSTR, w};

    use super::{Combo, ComboKey, Keystroke, Rights, Target, TargetRights, TypingTool};

    /// Events per `SendInput` call. Even, so that a press and its release stay together.
    const BATCH: usize = 1000;
    /// Time for the target to drain its queue between two batches.
    const BATCH_PAUSE: Duration = Duration::from_millis(5);

    #[derive(Default)]
    pub(super) struct Input;

    impl Input {
        pub(super) fn type_text(&mut self, text: &str, _tool: TypingTool) -> Result<(), String> {
            let events: Vec<INPUT> = super::keystrokes(text)
                .into_iter()
                .flat_map(|stroke| [stroke_event(stroke, false), stroke_event(stroke, true)])
                .collect();
            send(&events)
        }

        pub(super) fn press(
            &mut self,
            combo: Combo,
            times: usize,
            hold: Duration,
        ) -> Result<(), String> {
            let modifiers: Vec<VIRTUAL_KEY> = [
                (combo.ctrl, VK_CONTROL),
                (combo.shift, VK_SHIFT),
                (combo.meta, VK_LWIN),
            ]
            .into_iter()
            .filter_map(|(held, key)| held.then_some(key))
            .collect();
            // Virtual keys, not characters: Ctrl+V has to paste on a Russian layout too.
            let key = match combo.key {
                ComboKey::V => VK_V,
                ComboKey::Insert => VK_INSERT,
                ComboKey::Return => VK_RETURN,
                ComboKey::Backspace => VK_BACK,
            };

            let holds: Vec<INPUT> = modifiers.iter().map(|m| key_event(*m, false)).collect();
            let clicks: Vec<INPUT> = [key_event(key, false), key_event(key, true)].repeat(times);
            let mut releases = vec![];
            let clicked = send(&holds).and_then(|()| send(&clicks));
            if clicked.is_err() {
                releases.push(key_event(key, true));
            } else if !hold.is_zero() {
                thread::sleep(hold);
            }
            releases.extend(modifiers.iter().rev().map(|m| key_event(*m, true)));
            let released = send(&releases);
            clicked.and(released)
        }
    }

    fn stroke_event(stroke: Keystroke, up: bool) -> INPUT {
        match stroke {
            Keystroke::Return => key_event(VK_RETURN, up),
            Keystroke::Tab => key_event(VK_TAB, up),
            Keystroke::Unicode(unit) => event(VIRTUAL_KEY(0), unit, KEYEVENTF_UNICODE, up),
        }
    }

    fn key_event(key: VIRTUAL_KEY, up: bool) -> INPUT {
        // SAFETY: a table lookup on two integers.
        let scan = unsafe { MapVirtualKeyW(u32::from(key.0), MAPVK_VK_TO_VSC) };
        // Without the flag, Insert is the 0 of the numeric keypad.
        let flags = if key == VK_INSERT || key == VK_LWIN {
            KEYEVENTF_EXTENDEDKEY
        } else {
            KEYBD_EVENT_FLAGS(0)
        };
        event(key, scan as u16, flags, up)
    }

    fn event(key: VIRTUAL_KEY, scan: u16, flags: KEYBD_EVENT_FLAGS, up: bool) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: key,
                    wScan: scan,
                    dwFlags: if up { flags | KEYEVENTF_KEYUP } else { flags },
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn send(events: &[INPUT]) -> Result<(), String> {
        for (index, batch) in events.chunks(BATCH).enumerate() {
            if index > 0 {
                thread::sleep(BATCH_PAUSE);
            }
            // SAFETY: the slice holds initialized INPUT values, and the size is that of one.
            let sent = unsafe { SendInput(batch, size_of::<INPUT>() as i32) } as usize;
            if sent != batch.len() {
                return Err(format!(
                    "Windows took {sent} of {} key events: {}",
                    batch.len(),
                    io::Error::last_os_error()
                ));
            }
        }
        Ok(())
    }

    /// Keys sent with `SendInput` combine with whatever the user holds.
    pub(super) fn modifiers_held() -> bool {
        [VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN]
            .into_iter()
            .any(|key| {
                // SAFETY: takes a key code by value and touches no memory of this process.
                let state = unsafe { GetAsyncKeyState(i32::from(key.0)) };
                // The highest bit, which is the sign, says that the key is down.
                state < 0
            })
    }

    fn foreground() -> Option<(HWND, u32)> {
        // SAFETY: no arguments; the result is checked before it is used.
        let window = unsafe { GetForegroundWindow() };
        if window.is_invalid() {
            return None;
        }
        Some((window, window_process(window)?))
    }

    fn window_process(window: HWND) -> Option<u32> {
        let mut process = 0;
        // SAFETY: `process` outlives the call; a window that is gone makes it return 0.
        let thread = unsafe { GetWindowThreadProcessId(window, Some(&raw mut process)) };
        (thread != 0 && process != 0).then_some(process)
    }

    pub(super) fn foreground_target() -> Option<Target> {
        foreground().map(|(window, process)| (window.0 as usize, process))
    }

    pub(super) fn foreground_app_name() -> Option<String> {
        let (window, process) = foreground()?;
        let name = process_name(process)?;
        if !name.eq_ignore_ascii_case("ApplicationFrameHost.exe") {
            return Some(name);
        }
        // Store applications live in a child of a window that belongs to this shared host.
        // SAFETY: a parent that is gone makes the search fail; the class is a static string.
        let child = unsafe {
            FindWindowExW(
                Some(window),
                None,
                w!("Windows.UI.Core.CoreWindow"),
                PCWSTR::null(),
            )
        };
        child
            .ok()
            .and_then(window_process)
            .and_then(process_name)
            .or(Some(name))
    }

    pub(super) fn process_name(process: u32) -> Option<String> {
        let process = open_process(process).ok()?;
        // The longest path Windows knows.
        let mut buffer = vec![0u16; 32_768];
        let mut length = buffer.len() as u32;
        // SAFETY: the handle is open, and `length` is the size of the buffer, in units.
        unsafe {
            QueryFullProcessImageNameW(
                HANDLE(process.as_raw_handle()),
                PROCESS_NAME_WIN32,
                PWSTR(buffer.as_mut_ptr()),
                &raw mut length,
            )
        }
        .ok()?;
        let path = String::from_utf16_lossy(buffer.get(..length as usize)?);
        Some(Path::new(&path).file_name()?.to_string_lossy().into_owned())
    }

    fn open_process(process: u32) -> windows::core::Result<OwnedHandle> {
        // SAFETY: no pointer is passed; the result is checked.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process) }?;
        // SAFETY: the handle was just opened and has no other owner.
        Ok(unsafe { OwnedHandle::from_raw_handle(handle.0) })
    }

    pub(super) fn foreground_blocks_input() -> bool {
        static OURS: OnceLock<Option<Rights>> = OnceLock::new();
        let ours = *OURS.get_or_init(|| own_rights().ok());
        let target = match foreground() {
            None => TargetRights::Unknown,
            Some((_, process)) => match open_process(process)
                .and_then(|process| rights(HANDLE(process.as_raw_handle())))
            {
                Ok(rights) => TargetRights::Known(rights),
                Err(err) if err.code() == E_ACCESSDENIED => TargetRights::Denied,
                Err(err) => {
                    log::debug!("The rights of the focused process are unknown: {err}");
                    TargetRights::Unknown
                }
            },
        };
        super::blocks_input(target, ours)
    }

    pub(super) fn own_rights() -> windows::core::Result<Rights> {
        // SAFETY: returns a constant that stands for this process and needs no closing.
        rights(unsafe { GetCurrentProcess() })
    }

    fn rights(process: HANDLE) -> windows::core::Result<Rights> {
        let mut token = HANDLE::default();
        // SAFETY: `token` outlives the call; an unusable process handle makes it fail.
        unsafe { OpenProcessToken(process, TOKEN_QUERY, &raw mut token) }?;
        // SAFETY: the token was just opened and has no other owner.
        let token = unsafe { OwnedHandle::from_raw_handle(token.0) };

        let mut elevation = TOKEN_ELEVATION::default();
        let mut written = 0;
        // SAFETY: the buffer is a TOKEN_ELEVATION, which this class fills, and its size is given.
        unsafe {
            GetTokenInformation(
                HANDLE(token.as_raw_handle()),
                TokenElevation,
                Some((&raw mut elevation).cast::<c_void>()),
                size_of::<TOKEN_ELEVATION>() as u32,
                &raw mut written,
            )
        }?;
        Ok(Rights {
            elevated: elevation.TokenIsElevated != 0,
            integrity: integrity(&token).ok(),
        })
    }

    fn integrity(token: &OwnedHandle) -> windows::core::Result<u32> {
        // The label is followed by the SID it points to, 68 bytes at most; `u64` aligns both.
        let mut buffer = [0u64; 16];
        let mut written = 0;
        // SAFETY: the token is open, and the buffer is writable for the size given.
        unsafe {
            GetTokenInformation(
                HANDLE(token.as_raw_handle()),
                TokenIntegrityLevel,
                Some(buffer.as_mut_ptr().cast::<c_void>()),
                size_of_val(&buffer) as u32,
                &raw mut written,
            )
        }?;
        // SAFETY: the call succeeded, so the aligned buffer starts with a TOKEN_MANDATORY_LABEL.
        let label = unsafe { buffer.as_ptr().cast::<TOKEN_MANDATORY_LABEL>().read() };
        // SAFETY: the SID is valid and lies in `buffer`, which is still alive.
        let count = unsafe { *GetSidSubAuthorityCount(label.Label.Sid) };
        // The level is the last part of the SID.
        let last = u32::from(count).saturating_sub(1);
        // SAFETY: an integrity SID has at least one part, so `last` is a valid index.
        Ok(unsafe { *GetSidSubAuthority(label.Label.Sid, last) })
    }
}

#[cfg(not(windows))]
mod os {
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread;
    use std::time::Duration;

    use enigo::{Direction, Enigo, Key, Keyboard, Settings};

    use super::{Combo, ComboKey, Target, TypingTool};

    /// Clicks per turn on the main thread, so that a long erase does not freeze the interface.
    const CLICKS_PER_TURN: usize = 50;

    #[derive(Default)]
    pub(super) struct Input {
        enigo: Arc<Mutex<Option<Enigo>>>,
    }

    impl Input {
        pub(super) fn type_text(&mut self, text: &str, tool: TypingTool) -> Result<(), String> {
            #[cfg(target_os = "linux")]
            if super::linux::type_text(text, tool)? {
                return Ok(());
            }
            #[cfg(not(target_os = "linux"))]
            let _ = tool;

            let text = text.to_owned();
            self.with_enigo(move |enigo| {
                enigo
                    .text(&text)
                    .map_err(|err| format!("the text could not be typed: {err}"))
            })
        }

        pub(super) fn press(
            &mut self,
            combo: Combo,
            times: usize,
            hold: Duration,
        ) -> Result<(), String> {
            #[cfg(target_os = "linux")]
            if super::linux::press(combo, times)? {
                return Ok(());
            }
            let modifiers: Vec<Key> = [
                (combo.ctrl, Key::Control),
                (combo.shift, Key::Shift),
                (combo.meta, Key::Meta),
            ]
            .into_iter()
            .filter_map(|(held, key)| held.then_some(key))
            .collect();

            let mut clicked = self.send_modifiers(modifiers.clone(), Direction::Press);
            let mut left = times;
            while left > 0 && clicked.is_ok() {
                let clicks = left.min(CLICKS_PER_TURN);
                left -= clicks;
                clicked = self.with_enigo(move |enigo| {
                    let key = enigo_key(combo.key);
                    (0..clicks).try_for_each(|_| send(enigo, key, Direction::Click))
                });
            }
            if clicked.is_ok() && !hold.is_zero() {
                // Here and not in a turn: on macOS those run on the main thread.
                thread::sleep(hold);
            }
            // Also after a failure: a latched Ctrl is worse than a failed paste.
            let reversed = modifiers.into_iter().rev().collect();
            let released = self.send_modifiers(reversed, Direction::Release);
            clicked.and(released)
        }

        fn send_modifiers(&self, keys: Vec<Key>, direction: Direction) -> Result<(), String> {
            if keys.is_empty() {
                return Ok(());
            }
            self.with_enigo(move |enigo| {
                keys.into_iter()
                    .try_for_each(|key| send(enigo, key, direction))
            })
        }

        /// Runs `f` with the one enigo instance, which is opened on first use and dropped after a
        /// failure (the X server it was connected to may be gone).
        fn with_enigo(
            &self,
            f: impl FnOnce(&mut Enigo) -> Result<(), String> + Send + 'static,
        ) -> Result<(), String> {
            let slot = Arc::clone(&self.enigo);
            let run = move || -> Result<(), String> {
                let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
                let mut enigo = match slot.take() {
                    Some(enigo) => enigo,
                    None => Enigo::new(&Settings::default())
                        .map_err(|err| format!("the keyboard cannot be simulated: {err}"))?,
                };
                f(&mut enigo)?;
                *slot = Some(enigo);
                Ok(())
            };
            #[cfg(target_os = "macos")]
            {
                super::macos::on_main_thread(run)?
            }
            #[cfg(not(target_os = "macos"))]
            {
                run()
            }
        }
    }

    fn send(enigo: &mut Enigo, key: Key, direction: Direction) -> Result<(), String> {
        enigo
            .key(key, direction)
            .map_err(|err| format!("the key could not be sent: {err}"))
    }

    fn enigo_key(key: ComboKey) -> Key {
        match key {
            #[cfg(target_os = "macos")]
            ComboKey::V => Key::Other(super::macos::command_v_keycode()),
            #[cfg(not(target_os = "macos"))]
            ComboKey::V => Key::Unicode('v'),
            // kVK_Help, where a PC keyboard has Insert. Not sent: see `PasteMethod::chord`.
            #[cfg(target_os = "macos")]
            ComboKey::Insert => Key::Other(0x72),
            #[cfg(not(target_os = "macos"))]
            ComboKey::Insert => Key::Insert,
            ComboKey::Return => Key::Return,
            ComboKey::Backspace => Key::Backspace,
        }
    }

    pub(super) fn foreground_blocks_input() -> bool {
        false
    }

    /// Not looked at: macOS events carry their own modifiers, and on Linux, where the focused
    /// window is unknown too, a finished take is never erased.
    pub(super) fn modifiers_held() -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    pub(super) fn foreground_target() -> Option<Target> {
        let (process, _) = super::macos::frontmost_application()?;
        Some((super::macos::front_window(process)?, process))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn foreground_app_name() -> Option<String> {
        super::macos::frontmost_application()?.1
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn foreground_target() -> Option<Target> {
        None
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn foreground_app_name() -> Option<String> {
        None
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr;
    use std::sync::mpsc;

    use core_foundation::base::{CFType, TCFType};
    use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
    use core_foundation::number::CFNumber;
    use core_foundation::string::CFString;
    use core_graphics::window::{
        copy_window_info, kCGNullWindowID, kCGWindowLayer, kCGWindowListExcludeDesktopElements,
        kCGWindowListOptionOnScreenOnly, kCGWindowNumber, kCGWindowOwnerPID,
    };
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::AnyObject;
    use objc2::{MainThreadMarker, class, msg_send};
    use objc2_foundation::NSString;

    /// Where V is on an ANSI keyboard; used when the active layout cannot be read.
    const ANSI_V_KEYCODE: u16 = 9;
    const KEYCODE_COUNT: u16 = 128;
    const UC_KEY_ACTION_DISPLAY: u16 = 3;
    const UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK: u32 = 1;
    /// Carbon's `cmdKey` (bit 8), shifted right by 8 as `UCKeyTranslate` wants it.
    const COMMAND_MODIFIER_STATE: u32 = 1;

    #[repr(C)]
    struct DispatchQueue {
        _opaque: [u8; 0],
    }

    // SAFETY: these are the declarations of <dispatch/dispatch.h>, which every process links.
    unsafe extern "C" {
        static _dispatch_main_q: DispatchQueue;
        fn dispatch_async_f(
            queue: *const DispatchQueue,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
    }

    // SAFETY: these are the declarations of Carbon's TextInputSources.h and UnicodeUtilities.h.
    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        static kTISPropertyUnicodeKeyLayoutData: *const c_void;
        fn TISCopyCurrentKeyboardLayoutInputSource() -> *const c_void;
        fn TISGetInputSourceProperty(source: *const c_void, key: *const c_void) -> *const c_void;
        fn UCKeyTranslate(
            layout: *const u8,
            keycode: u16,
            action: u16,
            modifiers: u32,
            keyboard_type: u32,
            options: u32,
            dead_key_state: *mut u32,
            max_length: usize,
            length: *mut usize,
            chars: *mut u16,
        ) -> i32;
        fn LMGetKbdType() -> u8;
    }

    // SAFETY: these are the declarations of CFData.h and CFBase.h.
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataGetBytePtr(data: *const c_void) -> *const u8;
        fn CFRelease(value: *const c_void);
    }

    type Task = Box<dyn FnOnce() + Send>;

    extern "C" fn run_task(context: *mut c_void) {
        // SAFETY: `on_main_thread` made this pointer from a boxed `Task` and passes it on once.
        let task = unsafe { Box::from_raw(context.cast::<Task>()) };
        // A panic must not reach the C caller. It drops the task's sender, which the waiting
        // thread sees.
        let _ = catch_unwind(AssertUnwindSafe(task));
    }

    /// Runs `f` on the main thread and waits for it: the keyboard layout may only be read there.
    pub(super) fn on_main_thread<T: Send + 'static>(
        f: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, String> {
        if MainThreadMarker::new().is_some() {
            return Ok(f());
        }
        let (result, answer) = mpsc::sync_channel(1);
        let task: Task = Box::new(move || {
            let _ = result.send(f());
        });
        let context = Box::into_raw(Box::new(task)).cast::<c_void>();
        // SAFETY: the main queue exists for the whole process, and `run_task` takes ownership of
        // `context`, which is not used again here.
        unsafe { dispatch_async_f(&raw const _dispatch_main_q, context, run_task) };
        answer
            .recv()
            .map_err(|_| "the main thread dropped the request".to_owned())
    }

    /// The process id and name of the active application.
    pub(super) fn frontmost_application() -> Option<(u32, Option<String>)> {
        autoreleasepool(|_| {
            // SAFETY: the selector takes no argument and returns the shared, non-null workspace.
            let workspace: Retained<AnyObject> =
                unsafe { msg_send![class!(NSWorkspace), sharedWorkspace] };
            // SAFETY: the selector takes no argument and returns an object or nil.
            let application: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*workspace, frontmostApplication] };
            let application = application?;
            // SAFETY: the selector takes no argument and returns a `pid_t`.
            let process: i32 = unsafe { msg_send![&*application, processIdentifier] };
            // SAFETY: the selector takes no argument and returns an NSString or nil.
            let name: Option<Retained<NSString>> =
                unsafe { msg_send![&*application, localizedName] };
            Some((
                u32::try_from(process).ok()?,
                name.map(|name| name.to_string()),
            ))
        })
    }

    /// The number of the frontmost normal window of a process. Needs no permission: only the titles
    /// of windows are protected.
    pub(super) fn front_window(process: u32) -> Option<usize> {
        // SAFETY: a constant string of the framework, which is never released.
        let layer_key = unsafe { CFString::wrap_under_get_rule(kCGWindowLayer) };
        // SAFETY: as above.
        let owner_key = unsafe { CFString::wrap_under_get_rule(kCGWindowOwnerPID) };
        // SAFETY: as above.
        let number_key = unsafe { CFString::wrap_under_get_rule(kCGWindowNumber) };

        let windows = copy_window_info(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID,
        )?;
        // Front to back.
        windows.get_all_values().into_iter().find_map(|window| {
            // SAFETY: the list holds dictionaries with string keys, and `windows` keeps them alive.
            let window = unsafe {
                CFDictionary::<CFString, CFType>::wrap_under_get_rule(window as CFDictionaryRef)
            };
            let number = |key: &CFString| {
                window
                    .find(key)
                    .and_then(|value| value.downcast::<CFNumber>())
                    .and_then(|value| value.to_i64())
            };
            // Menus, panels and the Dock are in other layers.
            if number(&layer_key) != Some(0) || number(&owner_key) != Some(i64::from(process)) {
                return None;
            }
            usize::try_from(number(&number_key)?).ok()
        })
    }

    /// The key macOS reads as V while Command is held. Most non-Latin layouts map Command
    /// shortcuts to their ANSI place, Dvorak does not. Main thread only.
    pub(super) fn command_v_keycode() -> u32 {
        u32::from(find_command_v().unwrap_or_else(|| {
            log::warn!("The keyboard layout could not be read; using the ANSI place of V");
            ANSI_V_KEYCODE
        }))
    }

    struct InputSource(*const c_void);

    impl Drop for InputSource {
        fn drop(&mut self) {
            // SAFETY: the pointer is not null and owns one reference, released here.
            unsafe { CFRelease(self.0) };
        }
    }

    fn find_command_v() -> Option<u16> {
        // SAFETY: no arguments; called on the main thread, as Text Input Sources wants.
        let source = unsafe { TISCopyCurrentKeyboardLayoutInputSource() };
        if source.is_null() {
            return None;
        }
        let source = InputSource(source);
        // SAFETY: the source is retained, and the key is a constant of the framework.
        let data = unsafe { TISGetInputSourceProperty(source.0, kTISPropertyUnicodeKeyLayoutData) };
        if data.is_null() {
            return None;
        }
        // SAFETY: the property is a CFData that lives as long as `source`.
        let layout = unsafe { CFDataGetBytePtr(data) };
        if layout.is_null() {
            return None;
        }
        // SAFETY: no arguments.
        let keyboard_type = u32::from(unsafe { LMGetKbdType() });
        (0..KEYCODE_COUNT).find(|keycode| {
            let mut dead_key_state = 0;
            let mut length = 0;
            let mut chars = [0u16; 4];
            // SAFETY: `layout` is a keyboard layout kept alive by `source`; the other pointers are
            // to locals, and `chars` has the length given.
            let status = unsafe {
                UCKeyTranslate(
                    layout,
                    *keycode,
                    UC_KEY_ACTION_DISPLAY,
                    COMMAND_MODIFIER_STATE,
                    keyboard_type,
                    UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK,
                    ptr::from_mut(&mut dead_key_state),
                    chars.len(),
                    ptr::from_mut(&mut length),
                    chars.as_mut_ptr(),
                )
            };
            status == 0 && length == 1 && chars[0] == u16::from(b'v')
        })
    }
}

/// The arguments the Linux input tools take. Kept apart from running them so that every platform
/// tests them.
#[cfg(any(test, target_os = "linux"))]
mod tool_args {
    use super::{Combo, ComboKey};

    /// How `ydotool key` wants its keys: 0.x takes names, 1.x raw key codes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum YdotoolSyntax {
        Names,
        Keycodes,
    }

    /// Reads the syntax off `ydotool key --help`; its version is not reported consistently.
    pub(super) fn ydotool_syntax(help: &str) -> Option<YdotoolSyntax> {
        let help = help.to_ascii_lowercase();
        // The newer form first: its help may mention the old one.
        if help.contains("syntax: <keycode>:<pressed>")
            || help.contains("[keycodes]")
            || help.contains("using raw keycodes")
        {
            Some(YdotoolSyntax::Keycodes)
        } else if help.contains("separated by plus (+)")
            || (help.contains("<key sequence>") && help.contains("alt+r"))
        {
            Some(YdotoolSyntax::Names)
        } else {
            None
        }
    }

    fn modifiers(combo: Combo, [ctrl, shift, meta]: [&str; 3]) -> Vec<&str> {
        [(combo.ctrl, ctrl), (combo.shift, shift), (combo.meta, meta)]
            .into_iter()
            .filter_map(|(held, name)| held.then_some(name))
            .collect()
    }

    fn joined(combo: Combo, meta: &str, key: &str) -> String {
        let mut names = modifiers(combo, ["ctrl", "shift", meta]);
        names.push(key);
        names.join("+")
    }

    pub(super) fn wtype(combo: Combo, times: usize) -> Vec<String> {
        let held = modifiers(combo, ["ctrl", "shift", "logo"]);
        let key = match combo.key {
            ComboKey::V => "v",
            ComboKey::Insert => "Insert",
            ComboKey::Return => "Return",
            ComboKey::Backspace => "BackSpace",
        };
        let mut args = Vec::new();
        for name in &held {
            args.extend(["-M", name]);
        }
        for _ in 0..times {
            args.extend(["-k", key]);
        }
        for name in held.iter().rev() {
            args.extend(["-m", name]);
        }
        args.into_iter().map(str::to_owned).collect()
    }

    pub(super) fn xdotool(combo: Combo, times: usize) -> Vec<String> {
        let key = match combo.key {
            ComboKey::V => "v",
            ComboKey::Insert => "Insert",
            ComboKey::Return => "Return",
            ComboKey::Backspace => "BackSpace",
        };
        let mut args = vec!["key".to_owned(), "--clearmodifiers".to_owned()];
        args.extend(vec![joined(combo, "super", key); times]);
        args
    }

    pub(super) fn ydotool(combo: Combo, times: usize, syntax: YdotoolSyntax) -> Vec<String> {
        let mut args = vec!["key".to_owned()];
        if syntax == YdotoolSyntax::Names {
            let key = match combo.key {
                ComboKey::V => "v",
                ComboKey::Insert => "insert",
                ComboKey::Return => "enter",
                ComboKey::Backspace => "backspace",
            };
            args.extend(vec![joined(combo, "leftmeta", key); times]);
            return args;
        }
        // linux/input-event-codes.h: left Ctrl, left Shift, left Meta.
        let held = modifiers(combo, ["29", "42", "125"]);
        let key = match combo.key {
            ComboKey::V => "47",
            ComboKey::Insert => "110",
            ComboKey::Return => "28",
            ComboKey::Backspace => "14",
        };
        args.extend(held.iter().map(|code| format!("{code}:1")));
        for _ in 0..times {
            args.extend([format!("{key}:1"), format!("{key}:0")]);
        }
        args.extend(held.iter().rev().map(|code| format!("{code}:0")));
        args
    }

    /// Commands for `dotool`'s standard input.
    pub(super) fn dotool(combo: Combo, times: usize) -> String {
        let key = match combo.key {
            ComboKey::V => "v",
            ComboKey::Insert => "insert",
            ComboKey::Return => "enter",
            ComboKey::Backspace => "backspace",
        };
        format!("key {}\n", joined(combo, "super", key)).repeat(times)
    }

    /// `dotool` reads one command per line, so a line break inside the text has to become a key:
    /// passed through, the rest of the text would be read as commands.
    pub(super) fn dotool_text(text: &str) -> String {
        let mut commands = String::new();
        for (index, line) in text.split('\n').enumerate() {
            if index > 0 {
                commands.push_str("key enter\n");
            }
            let line = line.replace('\r', "");
            if !line.is_empty() {
                commands.push_str("type ");
                commands.push_str(&line);
                commands.push('\n');
            }
        }
        commands
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::env;
    use std::ffi::OsStr;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    use super::tool_args::{self, YdotoolSyntax};
    use super::{Combo, TypingTool};

    /// Clicks per command line.
    const CLICKS_PER_RUN: usize = 200;

    fn is_wayland() -> bool {
        env::var_os("WAYLAND_DISPLAY").is_some()
            || env::var("XDG_SESSION_TYPE").is_ok_and(|kind| kind.eq_ignore_ascii_case("wayland"))
    }

    fn desktop_is(name: &str) -> bool {
        env::var("XDG_CURRENT_DESKTOP").is_ok_and(|desktop| desktop.to_uppercase().contains(name))
    }

    fn is_kde() -> bool {
        desktop_is("KDE") || env::var_os("KDE_SESSION_VERSION").is_some()
    }

    /// Whether `program` is an executable in the search path. Looked up each time, so that a tool
    /// installed while the application runs is found.
    fn is_installed(program: &str) -> bool {
        env::var_os("PATH").is_some_and(|path| {
            env::split_paths(&path).any(|folder| {
                folder
                    .join(program)
                    .metadata()
                    .is_ok_and(|file| file.is_file() && file.permissions().mode() & 0o111 != 0)
            })
        })
    }

    fn program(tool: TypingTool) -> Option<&'static str> {
        match tool {
            TypingTool::Auto => None,
            TypingTool::Wtype => Some("wtype"),
            TypingTool::Kwtype => Some("kwtype"),
            TypingTool::Dotool => Some("dotool"),
            TypingTool::Ydotool => Some("ydotool"),
            TypingTool::Xdotool => Some("xdotool"),
        }
    }

    fn tool_is_installed(tool: TypingTool) -> bool {
        program(tool).is_some_and(is_installed)
    }

    pub(super) fn available_tools() -> Vec<TypingTool> {
        let mut tools = vec![TypingTool::Auto];
        tools.extend(
            [
                TypingTool::Wtype,
                TypingTool::Kwtype,
                TypingTool::Dotool,
                TypingTool::Ydotool,
                TypingTool::Xdotool,
            ]
            .into_iter()
            .filter(|tool| tool_is_installed(*tool)),
        );
        tools
    }

    /// The first installed tool that works on this desktop. `kwtype` only types text. KDE and
    /// GNOME do not implement the protocol `wtype` needs.
    fn preferred_tool(for_text: bool) -> Option<TypingTool> {
        let candidates: &[TypingTool] = if !is_wayland() {
            &[TypingTool::Xdotool, TypingTool::Ydotool]
        } else if is_kde() && for_text {
            &[TypingTool::Kwtype, TypingTool::Dotool, TypingTool::Ydotool]
        } else if is_kde() || desktop_is("GNOME") {
            &[TypingTool::Dotool, TypingTool::Ydotool]
        } else {
            &[TypingTool::Wtype, TypingTool::Dotool, TypingTool::Ydotool]
        };
        candidates
            .iter()
            .copied()
            .find(|tool| tool_is_installed(*tool))
    }

    /// Types with a tool. `false` when none is installed.
    pub(super) fn type_text(text: &str, tool: TypingTool) -> Result<bool, String> {
        let tool = if tool == TypingTool::Auto {
            match preferred_tool(true) {
                Some(tool) => tool,
                None => return Ok(false),
            }
        } else if tool_is_installed(tool) {
            tool
        } else {
            return Err(format!("the typing tool {tool:?} is not installed"));
        };
        match tool {
            TypingTool::Auto => return Ok(false),
            TypingTool::Wtype => run("wtype", ["--", text])?,
            TypingTool::Kwtype => run("kwtype", ["--", text])?,
            TypingTool::Ydotool => run("ydotool", ["type", "--", text])?,
            TypingTool::Dotool => run_dotool(&tool_args::dotool_text(text))?,
            TypingTool::Xdotool => {
                let typed = run("xdotool", ["type", "--clearmodifiers", "--", text]);
                release_modifiers();
                typed?;
            }
        }
        Ok(true)
    }

    /// `--clearmodifiers` presses the modifiers again that were held when `xdotool` started. One
    /// the user has released meanwhile would stay latched, so all of them are released. Locks are
    /// left out: an event toggles them.
    fn release_modifiers() {
        let released = run(
            "xdotool",
            [
                "keyup",
                "Control_L",
                "Control_R",
                "Shift_L",
                "Shift_R",
                "Alt_L",
                "Alt_R",
                "Super_L",
                "Super_R",
            ],
        );
        if let Err(reason) = released {
            log::warn!("The modifiers were not released: {reason}");
        }
    }

    /// Sends a key combination with a tool. `false` when none is installed.
    pub(super) fn press(combo: Combo, times: usize) -> Result<bool, String> {
        let Some(tool) = preferred_tool(false) else {
            return Ok(false);
        };
        let mut left = times;
        while left > 0 {
            let clicks = left.min(CLICKS_PER_RUN);
            left -= clicks;
            match tool {
                TypingTool::Wtype => run("wtype", tool_args::wtype(combo, clicks))?,
                TypingTool::Xdotool => run("xdotool", tool_args::xdotool(combo, clicks))?,
                TypingTool::Dotool => run_dotool(&tool_args::dotool(combo, clicks))?,
                TypingTool::Ydotool => run(
                    "ydotool",
                    tool_args::ydotool(combo, clicks, ydotool_syntax()),
                )?,
                TypingTool::Auto | TypingTool::Kwtype => return Ok(false),
            }
        }
        Ok(true)
    }

    fn ydotool_syntax() -> YdotoolSyntax {
        static SYNTAX: OnceLock<YdotoolSyntax> = OnceLock::new();
        if let Some(syntax) = SYNTAX.get() {
            return *syntax;
        }
        // 0.x writes its help to stderr, and the exit status varies.
        let detected = Command::new("ydotool")
            .args(["key", "--help"])
            .stdin(Stdio::null())
            .output()
            .ok()
            .and_then(|output| {
                let mut help = String::from_utf8_lossy(&output.stdout).into_owned();
                help.push('\n');
                help.push_str(&String::from_utf8_lossy(&output.stderr));
                tool_args::ydotool_syntax(&help)
            });
        match detected {
            Some(syntax) => *SYNTAX.get_or_init(|| syntax),
            // Not remembered: the next attempt may find the daemon running.
            None => YdotoolSyntax::Keycodes,
        }
    }

    fn run<S: AsRef<OsStr>>(
        program: &str,
        args: impl IntoIterator<Item = S>,
    ) -> Result<(), String> {
        let output = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .map_err(|err| format!("{program} did not start: {err}"))?;
        if output.status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("{program} failed: {}", stderr.trim()))
    }

    fn run_dotool(commands: &str) -> Result<(), String> {
        let mut child = Command::new("dotool")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("dotool did not start: {err}"))?;
        // Dropping the pipe at the end of this statement is what ends dotool.
        let written = child
            .stdin
            .take()
            .map_or(Ok(()), |mut stdin| stdin.write_all(commands.as_bytes()));
        let output = child
            .wait_with_output()
            .map_err(|err| format!("dotool was lost: {err}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("dotool failed: {}", stderr.trim()));
        }
        written.map_err(|err| format!("dotool did not take the text: {err}"))
    }

    pub(super) fn uses_wl_copy() -> bool {
        is_wayland() && is_installed("wl-copy")
    }

    /// Sets the clipboard, or clears it. The output is not captured: `wl-copy` leaves a process
    /// behind that would keep the pipe open.
    pub(super) fn wl_copy(text: Option<&str>) -> Result<(), String> {
        let mut command = Command::new("wl-copy");
        match text {
            Some(text) => command.args(["--", text]),
            None => command.arg("--clear"),
        };
        let status = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|err| format!("wl-copy did not start: {err}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("wl-copy failed: {status}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDITOR: Option<Target> = Some((1, 10));
    const BROWSER: Option<Target> = Some((2, 20));

    /// Records what an insertion does.
    #[derive(Default)]
    struct FakeHost {
        target: Option<Target>,
        elevated: bool,
        keys_fail: bool,
        clipboard_fails: bool,
        /// How many more times a modifier is reported as held.
        held: usize,
        clipboard: String,
        log: Vec<String>,
    }

    impl PasteHost for FakeHost {
        type Saved = String;

        fn target(&mut self) -> Option<Target> {
            self.target
        }

        fn target_blocks_input(&mut self) -> bool {
            self.elevated
        }

        fn modifiers_held(&mut self) -> bool {
            let held = self.held > 0;
            self.held = self.held.saturating_sub(1);
            held
        }

        fn save_clipboard(&mut self) -> String {
            self.log.push("save".to_owned());
            self.clipboard.clone()
        }

        fn set_clipboard(&mut self, text: &str) -> Result<(), String> {
            self.log.push(format!("set {text:?}"));
            if self.clipboard_fails {
                return Err("clipboard busy".to_owned());
            }
            self.clipboard = text.to_owned();
            Ok(())
        }

        fn restore_clipboard(&mut self, saved: String) {
            self.log.push("restore".to_owned());
            self.clipboard = saved;
        }

        fn type_text(&mut self, text: &str, _tool: TypingTool) -> Result<(), String> {
            assert_ne!(text, "panic");
            self.log.push(format!("type {text:?}"));
            if self.keys_fail {
                Err("no keys".to_owned())
            } else {
                Ok(())
            }
        }

        fn press(&mut self, combo: Combo, times: usize, _hold: Duration) -> Result<(), String> {
            self.log.push(format!("press {:?} x{times}", combo.key));
            if self.keys_fail {
                Err("no keys".to_owned())
            } else {
                Ok(())
            }
        }

        fn run_script(&mut self, script: &str, text: &str) -> Result<(), String> {
            self.log.push(format!("script {script} {text:?}"));
            Ok(())
        }

        fn sleep(&mut self, duration: Duration) {
            self.log.push(format!("sleep {}", duration.as_millis()));
        }
    }

    fn inserter() -> Inserter<FakeHost> {
        Inserter::new(FakeHost {
            target: EDITOR,
            clipboard: "mine".to_owned(),
            ..FakeHost::default()
        })
    }

    fn request(text: &str, method: PasteMethod) -> PasteRequest {
        PasteRequest {
            text: text.to_owned(),
            options: PasteOptions {
                method,
                ..PasteOptions::default()
            },
        }
    }

    #[test]
    fn settings_names_are_those_of_earlier_releases() {
        for (method, name) in [
            (PasteMethod::CtrlV, "\"ctrl_v\""),
            (PasteMethod::Direct, "\"direct\""),
            (PasteMethod::DirectStreaming, "\"direct_streaming\""),
            (PasteMethod::None, "\"none\""),
            (PasteMethod::ShiftInsert, "\"shift_insert\""),
            (PasteMethod::CtrlShiftV, "\"ctrl_shift_v\""),
            (PasteMethod::ExternalScript, "\"external_script\""),
            (PasteMethod::ClipboardOnly, "\"clipboard_only\""),
        ] {
            assert_eq!(serde_json::to_string(&method).unwrap(), name);
            assert_eq!(serde_json::from_str::<PasteMethod>(name).unwrap(), method);
        }
        assert_eq!(
            serde_json::to_string(&ClipboardHandling::CopyToClipboard).unwrap(),
            "\"copy_to_clipboard\""
        );
        assert_eq!(
            serde_json::to_string(&AutoSubmitKey::CtrlEnter).unwrap(),
            "\"ctrl_enter\""
        );
    }

    #[test]
    fn clipboard_paste_saves_waits_and_restores() {
        let mut inserter = inserter();
        let outcome = inserter.paste(request("hi", PasteMethod::CtrlV));
        assert_eq!(outcome, PasteOutcome::Pasted { chars: 2 });
        assert_eq!(
            inserter.host.log,
            [
                "save",
                "set \"hi\"",
                "sleep 60",
                "press V x1",
                "sleep 60",
                "restore"
            ]
        );
        assert_eq!(inserter.host.clipboard, "mine");
    }

    #[test]
    fn failed_keys_still_restore_the_clipboard() {
        let mut inserter = inserter();
        inserter.host.keys_fail = true;
        let outcome = inserter.paste(request("hi", PasteMethod::ShiftInsert));
        assert_eq!(outcome, PasteOutcome::Failed("no keys".to_owned()));
        assert_eq!(inserter.host.clipboard, "mine");
    }

    #[test]
    fn a_clipboard_that_was_not_replaced_is_not_touched() {
        let mut inserter = inserter();
        inserter.host.clipboard_fails = true;
        let outcome = inserter.paste(request("hi", PasteMethod::CtrlV));
        assert_eq!(outcome, PasteOutcome::Failed("clipboard busy".to_owned()));
        // No "restore": for a clipboard saved as empty it would be a wipe.
        assert_eq!(inserter.host.log, ["save", "set \"hi\""]);
        assert_eq!(inserter.host.clipboard, "mine");
    }

    #[test]
    fn trailing_space_comes_before_the_newline_and_both_count() {
        let mut inserter = inserter();
        let mut request = request("hi", PasteMethod::Direct);
        request.options.append_trailing_space = true;
        request.options.append_trailing_newline = true;
        let outcome = inserter.paste(request);
        assert_eq!(outcome, PasteOutcome::Pasted { chars: 4 });
        assert_eq!(inserter.host.log, ["type \"hi \\n\""]);
    }

    #[test]
    fn empty_text_does_nothing() {
        let mut inserter = inserter();
        let mut request = request("", PasteMethod::CtrlV);
        request.options.append_trailing_space = true;
        request.options.auto_submit = true;
        assert_eq!(inserter.paste(request), PasteOutcome::Skipped);
        assert!(inserter.host.log.is_empty());
    }

    #[test]
    fn elevated_target_gets_the_clipboard_and_no_keys() {
        for method in [
            PasteMethod::CtrlV,
            PasteMethod::Direct,
            PasteMethod::DirectStreaming,
        ] {
            let mut inserter = inserter();
            inserter.host.elevated = true;
            let outcome = inserter.paste(request("hi", method));
            assert_eq!(outcome, PasteOutcome::ElevatedTargetFallbackToClipboard);
            assert_eq!(inserter.host.log, ["set \"hi\""]);
        }
    }

    #[test]
    fn methods_without_keys_ignore_the_target() {
        let mut inserter = inserter();
        inserter.host.elevated = true;
        assert_eq!(
            inserter.paste(request("hi", PasteMethod::None)),
            PasteOutcome::Skipped
        );
        assert!(inserter.host.log.is_empty());
        assert_eq!(
            inserter.paste(request("hi", PasteMethod::ClipboardOnly)),
            PasteOutcome::CopiedToClipboard
        );
        let mut script = request("hi", PasteMethod::ExternalScript);
        assert!(matches!(
            inserter.paste(script.clone()),
            PasteOutcome::Failed(_)
        ));
        script.options.external_script = Some("paste.sh".to_owned());
        assert_eq!(inserter.paste(script), PasteOutcome::Pasted { chars: 2 });
        assert_eq!(inserter.host.log, ["set \"hi\"", "script paste.sh \"hi\""]);
    }

    #[test]
    fn copy_to_clipboard_applies_last_and_without_a_method() {
        let mut inserter = inserter();
        let mut request = request("hi", PasteMethod::CtrlV);
        request.options.clipboard_handling = ClipboardHandling::CopyToClipboard;
        inserter.paste(request.clone());
        assert_eq!(inserter.host.clipboard, "hi");

        request.text = "there".to_owned();
        request.options.method = PasteMethod::None;
        assert_eq!(inserter.paste(request), PasteOutcome::CopiedToClipboard);
        assert_eq!(inserter.host.clipboard, "there");
    }

    #[test]
    fn auto_submit_follows_the_text() {
        let mut inserter = inserter();
        let mut request = request("hi", PasteMethod::Direct);
        request.options.auto_submit = true;
        inserter.paste(request);
        assert_eq!(
            inserter.host.log,
            ["type \"hi\"", "sleep 50", "press Return x1"]
        );
    }

    #[test]
    fn correction_erases_the_last_take_and_keeps_its_options() {
        let mut inserter = inserter();
        let mut request = request("helo", PasteMethod::CtrlV);
        request.options.append_trailing_space = true;
        assert_eq!(inserter.paste(request), PasteOutcome::Pasted { chars: 5 });
        inserter.host.log.clear();

        let outcome = inserter.fix_last(5, "hello".to_owned());
        assert_eq!(outcome, PasteOutcome::Pasted { chars: 6 });
        assert_eq!(
            inserter.host.log,
            [
                "save",
                "set \"hello \"",
                "sleep 60",
                "press Backspace x5",
                "press V x1",
                "sleep 60",
                "restore"
            ]
        );
        // The correction can be corrected, here to nothing.
        inserter.host.log.clear();
        let outcome = inserter.fix_last(6, String::new());
        assert_eq!(outcome, PasteOutcome::Pasted { chars: 0 });
        assert_eq!(inserter.host.log, ["press Backspace x6"]);
    }

    #[test]
    fn correction_never_erases_what_it_did_not_insert() {
        let fallback = PasteOutcome::CorrectionFallbackToClipboard;

        let mut moved = inserter();
        moved.paste(request("helo", PasteMethod::Direct));
        moved.host.target = BROWSER;
        moved.host.log.clear();
        assert_eq!(moved.fix_last(4, "hello".to_owned()), fallback);
        assert_eq!(moved.host.log, ["set \"hello\""]);

        let mut too_many = inserter();
        too_many.paste(request("helo", PasteMethod::Direct));
        assert_eq!(too_many.fix_last(5, "hello".to_owned()), fallback);

        let mut submitted = inserter();
        let mut request_ = request("helo", PasteMethod::Direct);
        request_.options.auto_submit = true;
        submitted.paste(request_);
        assert_eq!(submitted.fix_last(4, "hello".to_owned()), fallback);

        let mut elevated = inserter();
        elevated.host.elevated = true;
        elevated.paste(request("helo", PasteMethod::Direct));
        assert_eq!(elevated.fix_last(4, "hello".to_owned()), fallback);

        assert!(matches!(
            inserter().fix_last(4, "hello".to_owned()),
            PasteOutcome::Failed(_)
        ));
    }

    #[test]
    fn correction_is_copied_where_the_focused_window_is_unknown() {
        let mut inserter = inserter();
        inserter.host.target = None;
        inserter.paste(request("helo", PasteMethod::Direct));
        inserter.host.log.clear();
        assert_eq!(
            inserter.fix_last(4, "hello".to_owned()),
            PasteOutcome::CorrectionFallbackToClipboard
        );
        assert_eq!(inserter.host.log, ["set \"hello\""]);
    }

    #[test]
    fn correction_waits_for_the_hotkey_to_be_released() {
        let mut inserter = inserter();
        inserter.paste(request("helo", PasteMethod::Direct));
        inserter.host.log.clear();
        inserter.host.held = 2;
        assert_eq!(
            inserter.fix_last(4, "hello".to_owned()),
            PasteOutcome::Pasted { chars: 5 }
        );
        assert_eq!(
            inserter.host.log,
            [
                "sleep 10",
                "sleep 10",
                "press Backspace x4",
                "type \"hello\""
            ]
        );

        inserter.host.log.clear();
        inserter.host.held = usize::MAX;
        assert_eq!(
            inserter.fix_last(5, "hallo".to_owned()),
            PasteOutcome::CorrectionFallbackToClipboard
        );
        // A second of waiting, then the copy.
        assert_eq!(inserter.host.log.len(), 101);
        assert_eq!(inserter.host.log.last().unwrap(), "set \"hallo\"");
    }

    #[test]
    fn correction_of_characters_made_of_several_is_copied() {
        for text in [
            // A flag, a family, a skin tone, a keycap.
            "\u{1F1EB}\u{1F1F7}",
            "\u{1F469}\u{200D}\u{1F467}",
            "\u{1F44D}\u{1F3FD}",
            "1\u{FE0F}\u{20E3}",
            // A decomposed accent, and Devanagari.
            "e\u{301}",
            "\u{928}\u{93F}",
        ] {
            let mut inserter = inserter();
            inserter.paste(request(text, PasteMethod::Direct));
            inserter.host.log.clear();
            assert_eq!(
                inserter.fix_last(text.chars().count(), "x".to_owned()),
                PasteOutcome::CorrectionFallbackToClipboard,
                "{text:?}"
            );
            assert_eq!(inserter.host.log, ["set \"x\""]);
        }

        // One scalar each, whatever their size in UTF-16.
        let mut inserter = inserter();
        inserter.paste(request(
            "\u{E9}\u{1F600}\u{6F22}\u{D55C}",
            PasteMethod::Direct,
        ));
        assert_eq!(
            inserter.fix_last(4, "x".to_owned()),
            PasteOutcome::Pasted { chars: 1 }
        );
    }

    #[test]
    fn correction_of_a_copied_take_is_copied() {
        let mut inserter = inserter();
        inserter.paste(request("helo", PasteMethod::ClipboardOnly));
        assert_eq!(
            inserter.fix_last(4, "hello".to_owned()),
            PasteOutcome::CopiedToClipboard
        );
        assert_eq!(inserter.host.clipboard, "hello");
    }

    #[test]
    fn live_fragments_add_up_per_window() {
        let mut inserter = inserter();
        inserter.type_fragment("hello wor", TypingTool::Auto);
        inserter.erase_fragment(3);
        inserter.type_fragment("there", TypingTool::Auto);
        assert_eq!(inserter.last.as_ref().unwrap().text, "hello there");

        // Half of the take went to another window: only that half may be erased there.
        inserter.host.target = BROWSER;
        inserter.type_fragment(" you", TypingTool::Auto);
        assert_eq!(
            inserter.fix_last(15, "hello there you".to_owned()),
            PasteOutcome::CorrectionFallbackToClipboard
        );

        inserter.host.elevated = true;
        inserter.host.log.clear();
        assert_eq!(
            inserter.type_fragment("x", TypingTool::Auto),
            PasteOutcome::ElevatedTarget
        );
        assert_eq!(inserter.erase_fragment(1), PasteOutcome::ElevatedTarget);
        assert!(inserter.host.log.is_empty());
    }

    #[test]
    fn live_backspace_stays_within_the_live_text() {
        let mut inserter = inserter();
        let refused = |outcome: PasteOutcome| matches!(outcome, PasteOutcome::Failed(_));
        assert!(refused(inserter.erase_fragment(1)));
        inserter.type_fragment("one", TypingTool::Auto);
        inserter.host.log.clear();

        // More than was typed.
        assert!(refused(inserter.erase_fragment(4)));
        // Another window.
        inserter.host.target = BROWSER;
        assert!(refused(inserter.erase_fragment(1)));
        // Ctrl+Backspace would erase the word.
        inserter.host.target = EDITOR;
        inserter.host.held = 1;
        assert_eq!(inserter.erase_fragment(1), PasteOutcome::ModifiersHeld);
        assert!(inserter.host.log.is_empty());

        // None of these changed what may be erased.
        let erased = PasteOutcome::Pasted { chars: 0 };
        assert_eq!(inserter.erase_fragment(3), erased);
        assert_eq!(inserter.host.log, ["press Backspace x3"]);
        assert!(refused(inserter.erase_fragment(1)));
    }

    #[test]
    fn live_backspace_does_not_split_a_group() {
        let mut inserter = inserter();
        inserter.type_fragment("\u{1F469}\u{200D}\u{1F467} ok", TypingTool::Auto);
        let erased = PasteOutcome::Pasted { chars: 0 };
        assert_eq!(inserter.erase_fragment(3), erased);
        assert!(matches!(
            inserter.erase_fragment(1),
            PasteOutcome::Failed(_)
        ));
    }

    #[test]
    fn finished_live_text_gets_the_trailer_and_the_submit_key() {
        let options = PasteOptions {
            append_trailing_space: true,
            auto_submit: true,
            auto_submit_key: AutoSubmitKey::CtrlEnter,
            ..PasteOptions::default()
        };
        let mut inserter = inserter();
        assert_eq!(inserter.finish_live(options.clone()), PasteOutcome::Skipped);
        inserter.type_fragment("hello", TypingTool::Auto);
        inserter.host.log.clear();
        assert_eq!(
            inserter.finish_live(options.clone()),
            PasteOutcome::Pasted { chars: 6 }
        );
        assert_eq!(
            inserter.host.log,
            ["type \" \"", "sleep 50", "press Return x1"]
        );
        // Submitted: out of reach, and not submitted twice.
        assert_eq!(inserter.finish_live(options), PasteOutcome::Skipped);
        assert_eq!(
            inserter.fix_last(6, "hallo".to_owned()),
            PasteOutcome::CorrectionFallbackToClipboard
        );
    }

    #[test]
    fn finished_live_text_can_be_corrected_with_its_trailer() {
        let mut inserter = inserter();
        inserter.type_fragment("helo", TypingTool::Auto);
        let outcome = inserter.finish_live(PasteOptions {
            append_trailing_space: true,
            ..PasteOptions::default()
        });
        assert_eq!(outcome, PasteOutcome::Pasted { chars: 5 });
        inserter.host.log.clear();
        assert_eq!(
            inserter.fix_last(5, "hello".to_owned()),
            PasteOutcome::Pasted { chars: 6 }
        );
        assert_eq!(inserter.host.log, ["press Backspace x5", "type \"hello \""]);
    }

    #[test]
    fn live_text_is_only_finished_where_it_was_typed() {
        let options = PasteOptions {
            auto_submit: true,
            ..PasteOptions::default()
        };
        let mut inserter = inserter();
        inserter.type_fragment("hello", TypingTool::Auto);
        inserter.host.log.clear();

        inserter.host.target = BROWSER;
        assert!(matches!(
            inserter.finish_live(options.clone()),
            PasteOutcome::Failed(_)
        ));
        inserter.host.elevated = true;
        assert_eq!(
            inserter.finish_live(options.clone()),
            PasteOutcome::ElevatedTarget
        );
        assert!(inserter.host.log.is_empty());

        inserter.host.elevated = false;
        inserter.host.target = EDITOR;
        inserter.host.held = usize::MAX;
        assert_eq!(
            inserter.finish_live(options.clone()),
            PasteOutcome::ModifiersHeld
        );
        // It can be repeated.
        inserter.host.held = 0;
        assert_eq!(
            inserter.finish_live(options),
            PasteOutcome::Pasted { chars: 5 }
        );
        assert_eq!(inserter.host.log.last().unwrap(), "press Return x1");
    }

    #[test]
    fn worker_answers_in_order_and_survives_a_panic() {
        let worker = PasteWorker::start_with(FakeHost::default).unwrap();
        let first = worker.submit(request("one", PasteMethod::Direct));
        let broken = worker.submit(request("panic", PasteMethod::Direct));
        let last = worker.submit(request("three", PasteMethod::Direct));
        assert_eq!(first.wait(), PasteOutcome::Pasted { chars: 3 });
        assert!(matches!(broken.wait(), PasteOutcome::Failed(_)));
        assert_eq!(last.wait(), PasteOutcome::Pasted { chars: 5 });
    }

    #[test]
    fn typed_text_sends_breaks_as_keys_and_emoji_as_pairs() {
        assert_eq!(
            keystrokes("a\r\n\té😀"),
            [
                Keystroke::Unicode(0x61),
                Keystroke::Return,
                Keystroke::Tab,
                Keystroke::Unicode(0xE9),
                Keystroke::Unicode(0xD83D),
                Keystroke::Unicode(0xDE00),
            ]
        );
        assert_eq!(inserted_chars("a\r\n\té😀"), 5);
    }

    #[test]
    fn only_a_target_with_more_rights_blocks_input() {
        let medium = Rights {
            elevated: false,
            integrity: Some(0x2000),
        };
        let high = Rights {
            elevated: true,
            integrity: Some(0x3000),
        };
        let unreadable = Rights {
            integrity: None,
            ..high
        };
        assert!(blocks_input(TargetRights::Known(high), Some(medium)));
        assert!(blocks_input(TargetRights::Known(unreadable), Some(medium)));
        assert!(blocks_input(TargetRights::Denied, Some(medium)));
        assert!(!blocks_input(TargetRights::Known(medium), Some(medium)));
        assert!(!blocks_input(TargetRights::Known(high), Some(high)));
        assert!(!blocks_input(TargetRights::Known(medium), Some(high)));
        assert!(!blocks_input(TargetRights::Known(high), None));
        assert!(!blocks_input(TargetRights::Unknown, Some(medium)));
    }

    #[test]
    fn linux_tools_get_the_arguments_of_earlier_releases() {
        use tool_args::YdotoolSyntax::{Keycodes, Names};

        let ctrl_v = Combo {
            ctrl: true,
            ..Combo::plain(ComboKey::V)
        };
        let ctrl_shift_v = Combo {
            shift: true,
            ..ctrl_v
        };
        let shift_insert = Combo {
            shift: true,
            ..Combo::plain(ComboKey::Insert)
        };
        let backspace = Combo::plain(ComboKey::Backspace);

        assert_eq!(
            tool_args::wtype(ctrl_shift_v, 1).join(" "),
            "-M ctrl -M shift -k v -m shift -m ctrl"
        );
        assert_eq!(
            tool_args::wtype(backspace, 2).join(" "),
            "-k BackSpace -k BackSpace"
        );
        assert_eq!(
            tool_args::xdotool(shift_insert, 1).join(" "),
            "key --clearmodifiers shift+Insert"
        );
        assert_eq!(tool_args::ydotool(ctrl_v, 1, Names).join(" "), "key ctrl+v");
        assert_eq!(
            tool_args::ydotool(ctrl_shift_v, 1, Keycodes).join(" "),
            "key 29:1 42:1 47:1 47:0 42:0 29:0"
        );
        assert_eq!(
            tool_args::ydotool(shift_insert, 1, Keycodes).join(" "),
            "key 42:1 110:1 110:0 42:0"
        );
        assert_eq!(tool_args::dotool(ctrl_v, 1), "key ctrl+v\n");
        assert_eq!(
            tool_args::dotool(backspace, 2),
            "key backspace\nkey backspace\n"
        );
    }

    #[test]
    fn dictated_lines_are_not_dotool_commands() {
        assert_eq!(
            tool_args::dotool_text("one\nkey super+r\n"),
            "type one\nkey enter\ntype key super+r\nkey enter\n"
        );
    }

    #[test]
    fn ydotool_syntax_is_read_off_its_help() {
        use tool_args::{YdotoolSyntax, ydotool_syntax};
        assert_eq!(
            ydotool_syntax("Usage: key [OPTION]... [KEYCODES]..."),
            Some(YdotoolSyntax::Keycodes)
        );
        assert_eq!(
            ydotool_syntax("Each key sequence can be any number of keys, separated by plus (+)"),
            Some(YdotoolSyntax::Names)
        );
        assert_eq!(ydotool_syntax("command not found"), None);
    }

    #[cfg(windows)]
    #[test]
    fn windows_tells_the_name_and_rights_of_this_process() {
        let exe = std::env::current_exe().unwrap();
        assert_eq!(
            os::process_name(std::process::id()),
            Some(exe.file_name().unwrap().to_string_lossy().into_owned())
        );
        assert!(os::own_rights().unwrap().integrity.is_some());
    }
}
