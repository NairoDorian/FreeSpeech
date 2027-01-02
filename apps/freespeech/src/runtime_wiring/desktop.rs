//! [`Desktop`] on the paste worker: where a finished take goes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use fs_app::session::Desktop;
use fs_core::FsError;
use fs_platform::paste::{
    ClipboardHandling, PasteMethod, PasteOptions, PasteOutcome, PasteRequest, PasteWorker,
    TypingTool, foreground_app_name,
};
use fs_settings::{AfterInsert, InsertMethod, Settings, TextSettings};

use super::typing::LiveKeys;

/// The current settings, for threads that ask now and then.
pub struct SettingsCell(RwLock<Arc<Settings>>);

impl SettingsCell {
    pub fn new(settings: Arc<Settings>) -> Self {
        Self(RwLock::new(settings))
    }

    pub fn get(&self) -> Arc<Settings> {
        Arc::clone(&self.0.read().unwrap_or_else(PoisonError::into_inner))
    }

    pub fn set(&self, settings: Arc<Settings>) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = settings;
    }
}

pub struct PasteDesktop {
    worker: PasteWorker,
    settings: Arc<SettingsCell>,
    /// Characters the last insertion put at the caret, trailer included: what
    /// a correction has to erase.
    last_chars: AtomicUsize,
}

impl PasteDesktop {
    pub fn new(worker: PasteWorker, settings: Arc<SettingsCell>) -> Self {
        Self {
            worker,
            settings,
            last_chars: AtomicUsize::new(0),
        }
    }

    fn settle(&self, outcome: PasteOutcome) -> Result<(), FsError> {
        let refused = |message: &str| {
            FsError::new("paste.refused", message)
                .with_remedy("The text is on the clipboard; paste it yourself")
        };
        match outcome {
            PasteOutcome::Pasted { chars } => {
                self.last_chars.store(chars, Ordering::Relaxed);
                Ok(())
            }
            PasteOutcome::CopiedToClipboard | PasteOutcome::Skipped => Ok(()),
            PasteOutcome::ElevatedTargetFallbackToClipboard => Err(refused(
                "The focused window runs as administrator and ignores this app's keys",
            )),
            PasteOutcome::CorrectionFallbackToClipboard => Err(refused(
                "The last insertion can no longer be replaced safely",
            )),
            PasteOutcome::ElevatedTarget => Err(FsError::new(
                "paste.elevated",
                "The focused window runs as administrator and ignores this app's keys",
            )),
            PasteOutcome::ModifiersHeld => Err(FsError::new(
                "paste.modifiers",
                "A modifier key was held down, so nothing was typed",
            )),
            PasteOutcome::Failed(why) => Err(FsError::new("paste.failed", why)),
        }
    }
}

fn options_for(text: &TextSettings, method: InsertMethod, after: AfterInsert) -> PasteOptions {
    let (method, clipboard_handling) = match method {
        InsertMethod::PasteRestore => (PasteMethod::default(), ClipboardHandling::DontModify),
        InsertMethod::PasteKeep => (PasteMethod::default(), ClipboardHandling::CopyToClipboard),
        InsertMethod::Type => (PasteMethod::Direct, ClipboardHandling::DontModify),
        InsertMethod::DirectStreaming => {
            (PasteMethod::DirectStreaming, ClipboardHandling::DontModify)
        }
        InsertMethod::None => (PasteMethod::None, ClipboardHandling::DontModify),
    };
    PasteOptions {
        method,
        clipboard_handling,
        delay_before: Duration::from_millis(u64::from(text.paste_delay_ms)),
        delay_after: Duration::from_millis(u64::from(text.paste_delay_after_ms)),
        append_trailing_space: after == AfterInsert::Space,
        append_trailing_newline: after == AfterInsert::Newline,
        auto_submit: after == AfterInsert::Enter,
        ..PasteOptions::default()
    }
}

impl Desktop for PasteDesktop {
    fn foreground_app(&self) -> Option<String> {
        foreground_app_name()
    }

    fn insert(&self, text: &str, method: InsertMethod, after: AfterInsert) -> Result<(), FsError> {
        let options = options_for(&self.settings.get().text, method, after);
        let reply = self.worker.submit(PasteRequest {
            text: text.to_owned(),
            options,
        });
        self.settle(reply.wait())
    }

    fn replace(
        &self,
        previous: &str,
        text: &str,
        _method: InsertMethod,
        after: AfterInsert,
    ) -> Result<(), FsError> {
        let erase = match self.last_chars.load(Ordering::Relaxed) {
            0 => previous.chars().count(),
            chars => chars,
        };
        let trailer = match after {
            AfterInsert::Space => " ",
            AfterInsert::Newline => "\n",
            AfterInsert::Nothing | AfterInsert::Enter => "",
        };
        let reply = self
            .worker
            .fix_last_take_replace(erase, format!("{text}{trailer}"));
        self.settle(reply.wait())
    }
}

impl LiveKeys for PasteDesktop {
    fn focused_app(&self) -> Option<String> {
        foreground_app_name()
    }

    fn type_text(&self, text: &str) -> PasteOutcome {
        self.worker.type_text(text, TypingTool::default()).wait()
    }

    fn backspace(&self, count: usize) -> PasteOutcome {
        self.worker.backspace(count).wait()
    }

    /// The text itself is there already, so a missing line break or Enter is no
    /// reason to call the take lost.
    fn finish(&self, after: AfterInsert) {
        let options = options_for(
            &self.settings.get().text,
            InsertMethod::DirectStreaming,
            after,
        );
        if let Err(e) = self.settle(self.worker.finish_live(options).wait()) {
            log::warn!("Nothing was added after the live text: {e}");
        }
    }

    fn copy(&self, text: &str) -> Result<(), FsError> {
        let reply = self.worker.submit(PasteRequest {
            text: text.to_owned(),
            options: PasteOptions {
                method: PasteMethod::ClipboardOnly,
                ..PasteOptions::default()
            },
        });
        self.settle(reply.wait())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_insert_method_maps_to_one_way_of_pasting() {
        let text = TextSettings::default();
        let map = |method| {
            let options = options_for(&text, method, AfterInsert::Nothing);
            (options.method, options.clipboard_handling)
        };
        assert_eq!(
            map(InsertMethod::PasteRestore),
            (PasteMethod::default(), ClipboardHandling::DontModify)
        );
        assert_eq!(
            map(InsertMethod::PasteKeep),
            (PasteMethod::default(), ClipboardHandling::CopyToClipboard)
        );
        assert_eq!(map(InsertMethod::Type).0, PasteMethod::Direct);
        assert_eq!(map(InsertMethod::None).0, PasteMethod::None);
    }

    #[test]
    fn what_follows_the_text_is_one_thing_at_most() {
        let text = TextSettings::default();
        let map = |after| {
            let o = options_for(&text, InsertMethod::PasteRestore, after);
            (
                o.append_trailing_space,
                o.append_trailing_newline,
                o.auto_submit,
            )
        };
        assert_eq!(map(AfterInsert::Nothing), (false, false, false));
        assert_eq!(map(AfterInsert::Space), (true, false, false));
        assert_eq!(map(AfterInsert::Newline), (false, true, false));
        assert_eq!(map(AfterInsert::Enter), (false, false, true));
    }
}
