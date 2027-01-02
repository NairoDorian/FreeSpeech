//! Native file and folder dialogs that do not block the thread that opens them.
//!
//! Each method of [`FilePicker`] opens its dialog at once and returns a future for the answer, to
//! be awaited in a GPUI task. macOS only allows that on the main thread, which is where GPUI runs
//! its handlers; elsewhere any thread will do. `None` or an empty list means the user cancelled.
//!
//! The texts are parameters because this crate has no translations.

use std::future::Future;
use std::path::{Path, PathBuf};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use rfd::AsyncFileDialog;

/// The audio files the application can transcribe, as lower-case extensions.
pub const AUDIO_EXTENSIONS: [&str; 10] = [
    "wav", "mp3", "m4a", "mp4", "aac", "flac", "ogg", "oga", "opus", "webm",
];

/// Whether `path` has one of [`AUDIO_EXTENSIONS`], for files that were dropped, not picked.
pub fn is_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            AUDIO_EXTENSIONS
                .iter()
                .any(|known| known.eq_ignore_ascii_case(extension))
        })
}

/// A dialog about to be opened.
#[must_use = "a picker does nothing until one of its `pick` or `save` methods is called"]
pub struct FilePicker {
    dialog: AsyncFileDialog,
}

impl FilePicker {
    pub fn new(title: &str) -> Self {
        Self {
            dialog: AsyncFileDialog::new().set_title(title),
        }
    }

    /// Starts in `folder`. A folder that does not exist is ignored: some platforms would not open
    /// the dialog.
    pub fn starting_in(mut self, folder: &Path) -> Self {
        if folder.is_dir() {
            self.dialog = self.dialog.set_directory(folder);
        }
        self
    }

    /// Keeps the dialog in front of `window`.
    pub fn parent(mut self, window: &(impl HasWindowHandle + HasDisplayHandle)) -> Self {
        self.dialog = self.dialog.set_parent(window);
        self
    }

    /// Audio files for File Transcription. `filter_name` describes them, e.g. "Audio files".
    pub fn pick_audio_files(self, filter_name: &str) -> impl Future<Output = Vec<PathBuf>> + use<> {
        let answer = self
            .dialog
            .add_filter(filter_name, &AUDIO_EXTENSIONS)
            .pick_files();
        async move {
            answer
                .await
                .unwrap_or_default()
                .into_iter()
                .map(PathBuf::from)
                .collect()
        }
    }

    /// A folder, e.g. for the Recall vault. The user can create one in the dialog.
    pub fn pick_folder(self) -> impl Future<Output = Option<PathBuf>> + use<> {
        let answer = self.dialog.set_can_create_directories(true).pick_folder();
        async move { answer.await.map(PathBuf::from) }
    }

    /// Where to write an export. `filter_name` describes files with `extension`, which is given
    /// without its dot. The dialog has asked before an existing file is returned.
    pub fn save_file(
        self,
        file_name: &str,
        filter_name: &str,
        extension: &str,
    ) -> impl Future<Output = Option<PathBuf>> + use<> {
        let answer = self
            .dialog
            .set_file_name(file_name)
            .add_filter(filter_name, &[extension])
            .set_can_create_directories(true)
            .save_file();
        async move { answer.await.map(PathBuf::from) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_files_are_known_by_their_extension() {
        assert!(is_audio_file(Path::new("folder.txt/Interview.MP3")));
        assert!(is_audio_file(Path::new("note.opus")));
        assert!(!is_audio_file(Path::new("notes.txt")));
        assert!(!is_audio_file(Path::new("wav")));
        assert!(!is_audio_file(Path::new("folder.wav/readme")));
    }
}
