//! The Recall vault. Its jobs read and write files, and a passphrase takes
//! about a second to check, so they run one after the other off the UI thread.

use std::path::{Path, PathBuf};

use fs_core::{NoticeSeverity, NoticeSource, SecretText};
use fs_platform::dialog::FilePicker;
use fs_ui::shell::OpenNote;
use gpui_kit::AsyncApp;

use super::{Shell, library};

/// What a job did to the note in the editor.
enum VaultChange {
    Nothing,
    Opened(OpenNote),
    Deleted(String),
    /// Nothing, but the user should know this.
    Said(String),
}

enum VaultError {
    /// About the passphrase; shown where it is typed.
    Passphrase(String),
    /// About a note; shown as a notice.
    Note(String),
}

type VaultResult = Result<VaultChange, VaultError>;

impl Shell {
    fn recall_vault_dir(&self) -> PathBuf {
        self.settings
            .recall
            .output_dir
            .as_deref()
            .filter(|dir| !dir.trim().is_empty())
            .map_or_else(|| self.paths.recall(), PathBuf::from)
    }

    /// Runs `job` after the ones before it, then shows the vault as it is.
    fn on_vault(&mut self, cx: &AsyncApp, job: impl FnOnce(&Path) -> VaultResult + Send + 'static) {
        let before = self.recall_busy.take();
        let root = self.recall_vault_dir();
        let events = self.events.clone();
        self.recall_busy = Some(cx.background_executor().spawn(async move {
            if let Some(before) = before {
                before.await;
            }
            let done = job(&root);
            let (encryption, notes) = library::vault(&root);
            events.post(move |shell, cx| {
                // The folder may have been changed in the settings meanwhile.
                if shell.recall_vault_dir() == root {
                    shell.view.recall.encryption = encryption;
                    shell.view.recall.notes = notes;
                }
                shell.vault_done(done);
                if shell.view.recall.is_locked() {
                    shell.view.recall.open = None;
                }
                shell.push_snapshot(cx);
            });
        }));
    }

    fn vault_done(&mut self, done: VaultResult) {
        let recall = &mut self.view.recall;
        match done {
            Ok(change) => {
                recall.unlock_error = None;
                match change {
                    VaultChange::Nothing => {}
                    VaultChange::Opened(note) => recall.open = Some(note),
                    VaultChange::Deleted(id) => {
                        if recall.open.as_ref().is_some_and(|open| open.id == id) {
                            recall.open = None;
                        }
                    }
                    VaultChange::Said(text) => {
                        self.raise(NoticeSource::App, NoticeSeverity::Info, "recall.done", text)
                    }
                }
            }
            Err(VaultError::Passphrase(why)) => recall.unlock_error = Some(why),
            Err(VaultError::Note(why)) => self.raise(
                NoticeSource::App,
                NoticeSeverity::Error,
                "recall.failed",
                why,
            ),
        }
    }

    pub(super) fn refresh_recall(&mut self, cx: &AsyncApp) {
        self.on_vault(cx, |_| Ok(VaultChange::Nothing));
    }

    /// Another folder: the key and the open note belong to the old one.
    pub(super) fn recall_moved(&mut self, cx: &AsyncApp) {
        self.view.recall.open = None;
        self.on_vault(cx, |_| {
            fs_store::session_lock();
            Ok(VaultChange::Nothing)
        });
    }

    pub(super) fn unlock_recall(&mut self, cx: &AsyncApp, secret: SecretText) {
        self.on_vault(cx, move |root| {
            fs_store::unlock(root, secret.expose()).map_err(VaultError::Passphrase)?;
            Ok(VaultChange::Nothing)
        });
    }

    pub(super) fn lock_recall(&mut self, cx: &mut AsyncApp) {
        self.view.recall.open = None;
        self.push_snapshot(cx);
        self.recall_moved(cx);
    }

    pub(super) fn encrypt_recall(&mut self, cx: &AsyncApp, secret: SecretText) {
        self.on_vault(cx, move |root| {
            fs_store::enable(root, secret.expose()).map_err(VaultError::Passphrase)?;
            Ok(VaultChange::Nothing)
        });
    }

    pub(super) fn decrypt_recall(&mut self, cx: &AsyncApp, secret: SecretText) {
        self.on_vault(cx, move |root| {
            let notes = fs_store::disable(root, secret.expose()).map_err(VaultError::Passphrase)?;
            Ok(VaultChange::Said(format!(
                "The vault is no longer encrypted: {notes} notes are plain files again"
            )))
        });
    }

    pub(super) fn open_note(&mut self, cx: &AsyncApp, id: String) {
        self.on_vault(cx, move |root| {
            let note = fs_store::read_note_any(root, &id).map_err(VaultError::Note)?;
            Ok(VaultChange::Opened(OpenNote {
                id: note.meta.id,
                body: note.body,
            }))
        });
    }

    pub(super) fn new_note(&mut self, cx: &AsyncApp) {
        self.on_vault(cx, |root| {
            let meta =
                fs_store::create_note_any(root, "Untitled note", &[]).map_err(VaultError::Note)?;
            Ok(VaultChange::Opened(OpenNote {
                id: meta.id,
                body: String::new(),
            }))
        });
    }

    pub(super) fn save_note(&mut self, cx: &AsyncApp, id: String, body: String) {
        self.on_vault(cx, move |root| {
            let meta = fs_store::read_note_any(root, &id)
                .and_then(|note| {
                    let meta = note.meta;
                    fs_store::write_note_any(root, &id, &meta.title, &meta.tags, &body)
                })
                .map_err(VaultError::Note)?;
            Ok(VaultChange::Opened(OpenNote { id: meta.id, body }))
        });
    }

    pub(super) fn describe_note(
        &mut self,
        cx: &AsyncApp,
        id: String,
        title: String,
        tags: Vec<String>,
    ) {
        self.on_vault(cx, move |root| {
            fs_store::read_note_any(root, &id)
                .and_then(|note| fs_store::write_note_any(root, &id, &title, &tags, &note.body))
                .map_err(VaultError::Note)?;
            Ok(VaultChange::Nothing)
        });
    }

    pub(super) fn delete_note(&mut self, cx: &AsyncApp, id: String) {
        self.on_vault(cx, move |root| {
            fs_store::delete_note_any(root, &id).map_err(VaultError::Note)?;
            Ok(VaultChange::Deleted(id))
        });
    }

    /// Files a history entry as a note, with its recording if there is one.
    pub(super) fn save_to_recall(&mut self, cx: &AsyncApp, id: i32) {
        let Some(entry) = self.view.history.iter().find(|entry| entry.id == id) else {
            return;
        };
        let text = library::entry_text(entry).to_owned();
        let model = entry.model_id.clone();
        let recording =
            (!entry.file_name.is_empty()).then(|| self.paths.recordings().join(&entry.file_name));
        self.on_vault(cx, move |root| {
            let recording = recording.as_deref().filter(|path| path.is_file());
            let tags = ["dictation".to_owned()];
            let note =
                fs_store::save_transcription_any(root, &text, None, model, None, &tags, recording)
                    .map_err(VaultError::Note)?;
            Ok(VaultChange::Said(format!(
                "Saved to Recall: {}",
                note.title
            )))
        });
    }

    pub(super) fn export_recall(&mut self, cx: &AsyncApp) {
        let dialog = FilePicker::new("Export the notes into a new folder in").pick_folder();
        self.pick(cx, dialog, |shell, cx, parent: PathBuf| {
            shell.on_vault(cx, move |root| {
                library::export_recall(root, &parent)
                    .map(VaultChange::Said)
                    .map_err(VaultError::Note)
            });
        });
    }
}
