//! Transcribe Files: decode, cut long audio at quiet points, transcribe, write
//! `.txt` / `.md`.

use std::collections::{HashSet, VecDeque};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_core::{FsError, Notice, NoticeSeverity, NoticeSource, identity};
use fs_settings::{FileTranscriptionMode, FileTranscriptionSettings, Settings};
use fs_store::NewHistoryEntry;
use log::warn;

use super::pipeline::{Engines, Services, merge_transcripts, post_process, transcribe_all};

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "m4a", "mp4", "aac", "flac", "ogg", "opus", "webm",
];
const SAMPLE_RATE: usize = fs_audio::WHISPER_SAMPLE_RATE as usize;
/// How far before a hard boundary a quiet cut point is looked for.
const SEARCH: usize = 20 * SAMPLE_RATE;
/// The width of the window whose energy is compared.
const QUIET_WINDOW: usize = SAMPLE_RATE / 10;
const MAX_FOLDER_DEPTH: usize = 16;

/// Whether the extension is one that can be queued.
#[must_use]
pub fn is_supported_audio(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        SUPPORTED_EXTENSIONS
            .iter()
            .any(|s| e.eq_ignore_ascii_case(s))
    })
}

/// Turns a file into mono 16 kHz samples. The application supplies one for
/// compressed formats; [`WavDecoder`] covers WAV.
pub trait AudioDecoder: Send + Sync {
    /// # Errors
    /// When the file cannot be read or understood.
    fn decode_16k_mono(&self, path: &Path) -> Result<Vec<f32>, FsError>;
}

/// WAV files through `fs-audio`.
pub struct WavDecoder;

impl AudioDecoder for WavDecoder {
    fn decode_16k_mono(&self, path: &Path) -> Result<Vec<f32>, FsError> {
        fs_audio::read_wav_samples(path)
            .map_err(|e| FsError::new("file.decode", format!("could not decode: {e}")))
    }
}

/// `(start, end)` sample ranges no longer than `max_len`, each cut at the
/// quietest window within `search` samples before the limit, so a cut does not
/// have to land inside a word.
#[must_use]
pub fn segment_boundaries(
    samples: &[f32],
    max_len: usize,
    search: usize,
    quiet_window: usize,
) -> Vec<(usize, usize)> {
    let mut segments = Vec::new();
    let mut start = 0;
    let window = quiet_window.max(1);
    while max_len > 0 && samples.len() - start > max_len {
        let hard = start + max_len;
        let mut position = hard.saturating_sub(search).max(start + 1);
        let mut quietest = (f32::INFINITY, hard);
        while position + window <= hard {
            let energy: f32 = samples[position..position + window]
                .iter()
                .map(|s| s * s)
                .sum();
            // `<=` prefers the latest of equally quiet windows.
            if energy <= quietest.0 {
                quietest = (energy, position + window / 2);
            }
            position += window;
        }
        let cut = quietest.1.clamp(start + 1, hard);
        segments.push((start, cut));
        start = cut;
    }
    if start < samples.len() {
        segments.push((start, samples.len()));
    }
    segments
}

/// Writes next to `preferred` without replacing anything, trying `-2`, `-3`, ….
/// `create_new` makes the existence check and the creation one step.
///
/// # Errors
/// When nothing can be created there.
pub fn write_without_overwrite(preferred: &Path, contents: &str) -> Result<PathBuf, FsError> {
    let stem = preferred
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let extension = preferred
        .extension()
        .map_or_else(String::new, |s| format!(".{}", s.to_string_lossy()));
    for attempt in 1..10_000 {
        let path = if attempt == 1 {
            preferred.to_path_buf()
        } else {
            preferred.with_file_name(format!("{stem}-{attempt}{extension}"))
        };
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                if let Err(e) = file.write_all(contents.as_bytes()) {
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                    return Err(FsError::from_io("file.write", "could not write", e));
                }
                return Ok(path);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(FsError::from_io("file.write", "could not create", e)),
        }
    }
    Err(FsError::new("file.write", "too many files with this name"))
}

fn collect_folder(folder: &Path, recurse: bool, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        warn!("Could not read folder {}", folder.display());
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        // The entry's own type: links are not followed, so no cycles.
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if recurse && depth < MAX_FOLDER_DEPTH {
                collect_folder(&path, recurse, depth + 1, out);
            }
        } else if kind.is_file() && is_supported_audio(&path) {
            out.push(path);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStatus {
    Queued,
    Decoding,
    Transcribing,
    Merging,
    PostProcessing,
    Saving,
    Done,
    Failed,
    Cancelled,
}

/// One status change of one file.
#[derive(Clone, Debug)]
pub struct FileProgress {
    pub path: PathBuf,
    pub status: FileStatus,
    pub segment: usize,
    pub segments: usize,
    pub output: Option<PathBuf>,
    pub error: Option<String>,
    /// Set on the last event of a batch.
    pub batch_finished: bool,
}

impl FileProgress {
    fn of(path: &Path, status: FileStatus) -> Self {
        Self {
            path: path.to_path_buf(),
            status,
            segment: 0,
            segments: 0,
            output: None,
            error: None,
            batch_finished: false,
        }
    }
}

/// What a batch needs besides the files.
pub struct FileJob<'a> {
    pub services: &'a Services,
    pub settings: &'a Settings,
    pub engines: &'a Engines,
    pub decoder: &'a dyn AudioDecoder,
    pub cancel: &'a Arc<AtomicBool>,
}

/// The files waiting to be transcribed.
///
/// Run it on a worker thread while holding
/// [`crate::coordinator::ExclusiveOwner::FileTranscription`].
#[derive(Default)]
pub struct FileTranscriptionQueue {
    files: VecDeque<PathBuf>,
}

impl FileTranscriptionQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a file, or a folder's audio files. Returns how many were added.
    pub fn add(&mut self, path: &Path, include_subfolders: bool) -> usize {
        let mut found = Vec::new();
        if path.is_dir() {
            collect_folder(path, include_subfolders, 0, &mut found);
            found.sort();
        } else if path.is_file() && is_supported_audio(path) {
            found.push(path.to_path_buf());
        }
        let before = self.files.len();
        for file in found {
            if !self.files.contains(&file) {
                self.files.push_back(file);
            }
        }
        self.files.len() - before
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn clear(&mut self) {
        self.files.clear();
    }

    /// Transcribes every queued file and returns how many succeeded. A failed
    /// file does not stop the batch; cancelling does.
    pub fn run(&mut self, job: &FileJob<'_>, progress: &mut dyn FnMut(FileProgress)) -> usize {
        let mut done = 0;
        // Outputs of this batch: "talk.wav" and "talk.mp3" both want "talk.txt",
        // and overwriting is meant for earlier runs, not for the file before.
        let mut taken = HashSet::new();
        while let Some(path) = self.files.pop_front() {
            let mut last = if job.cancel.load(Ordering::Acquire) {
                FileProgress::of(&path, FileStatus::Cancelled)
            } else {
                match transcribe_file(job, &path, &mut taken, progress) {
                    Ok(Some(output)) => {
                        done += 1;
                        FileProgress {
                            output: Some(output),
                            ..FileProgress::of(&path, FileStatus::Done)
                        }
                    }
                    Ok(None) => FileProgress::of(&path, FileStatus::Cancelled),
                    Err(e) => {
                        job.services.notices.raise(Notice::from_error(
                            NoticeSource::App,
                            NoticeSeverity::Error,
                            &e,
                        ));
                        FileProgress {
                            error: Some(e.to_string()),
                            ..FileProgress::of(&path, FileStatus::Failed)
                        }
                    }
                }
            };
            last.batch_finished = self.files.is_empty();
            progress(last);
        }
        done
    }
}

fn output_path(settings: &FileTranscriptionSettings, source: &Path) -> Result<PathBuf, FsError> {
    let stem = source
        .file_stem()
        .ok_or_else(|| FsError::new("file.name", "the file has no name"))?;
    let folder = match settings.output_dir.as_deref() {
        Some(folder) if !folder.trim().is_empty() => PathBuf::from(folder),
        _ => source.parent().map(Path::to_path_buf).unwrap_or_default(),
    };
    std::fs::create_dir_all(&folder)
        .map_err(|e| FsError::from_io("file.write", "could not create the output folder", e))?;
    let mut name = stem.to_os_string();
    name.push(".");
    name.push(settings.output_format.extension());
    Ok(folder.join(name))
}

fn render(settings: &Settings, source: &Path, model: &str, text: &str) -> String {
    let options = &settings.file_transcription;
    if options.output_format.extension() != "md" {
        return format!("{text}\n");
    }
    let name = source
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let mode = match options.mode {
        FileTranscriptionMode::Simple => "simple",
        FileTranscriptionMode::PostProcess => "post-processed",
        FileTranscriptionMode::MultiStt => "multi-model",
        FileTranscriptionMode::MultiSttPostProcess => "multi-model, post-processed",
    };
    let date = chrono::Local::now().format("%Y-%m-%d %H:%M");
    format!("# {name}\n\n*Mode: {mode} · Model: {model} · {date}*\n\n{text}\n")
}

/// `Ok(None)` means cancelled.
fn transcribe_file(
    job: &FileJob<'_>,
    path: &Path,
    taken: &mut HashSet<String>,
    progress: &mut dyn FnMut(FileProgress),
) -> Result<Option<PathBuf>, FsError> {
    let settings = job.settings;
    let options = &settings.file_transcription;
    let multi = matches!(
        options.mode,
        FileTranscriptionMode::MultiStt | FileTranscriptionMode::MultiSttPostProcess
    );
    let cancelled = || job.cancel.load(Ordering::Acquire);

    progress(FileProgress::of(path, FileStatus::Decoding));
    let samples = job.decoder.decode_16k_mono(path)?;
    let minutes = options.max_segment_minutes.max(1) as usize;
    let segments = segment_boundaries(&samples, minutes * 60 * SAMPLE_RATE, SEARCH, QUIET_WINDOW);

    let mut parts = Vec::new();
    for (index, &(start, end)) in segments.iter().enumerate() {
        if cancelled() {
            return Ok(None);
        }
        let status = |status| FileProgress {
            segment: index + 1,
            segments: segments.len(),
            ..FileProgress::of(path, status)
        };
        progress(status(FileStatus::Transcribing));
        let transcripts = transcribe_all(
            settings,
            job.engines,
            multi,
            &samples[start..end],
            settings.text.remove_fillers,
            &job.services.ledger,
        )?;
        let text = if multi {
            progress(status(FileStatus::Merging));
            merge_transcripts(
                settings,
                job.services.merge.as_ref(),
                &transcripts,
                job.cancel,
                &job.services.ledger,
            )
        } else {
            transcripts.primary().to_owned()
        };
        if !text.is_empty() {
            parts.push(text);
        }
    }
    let mut text = parts.join(" ");

    let wants_post_process = matches!(
        options.mode,
        FileTranscriptionMode::PostProcess | FileTranscriptionMode::MultiSttPostProcess
    );
    if wants_post_process && !text.is_empty() {
        progress(FileProgress::of(path, FileStatus::PostProcessing));
        if let Some(processed) = post_process(
            settings,
            job.services.post_process.as_ref(),
            &text,
            job.cancel,
            &job.services.ledger,
        ) {
            text = processed;
        }
    }
    if cancelled() {
        return Ok(None);
    }

    progress(FileProgress::of(path, FileStatus::Saving));
    let model = job.engines.primary.model_id();
    let preferred = output_path(options, path)?;
    let contents = render(settings, path, model, &text);
    // Lowercased, as Windows and macOS compare names.
    let key = |path: &Path| path.to_string_lossy().to_lowercase();
    let written = if options.overwrite_existing && !taken.contains(&key(&preferred)) {
        std::fs::write(&preferred, contents)
            .map_err(|e| FsError::from_io("file.write", "could not write", e))?;
        preferred
    } else {
        write_without_overwrite(&preferred, &contents)?
    };
    taken.insert(key(&written));
    if options.save_to_history {
        save_to_history(job.services, path, &samples, &text, model);
    }
    Ok(Some(written))
}

/// A History failure is logged and does not fail the file.
fn save_to_history(services: &Services, source: &Path, samples: &[f32], text: &str, model: &str) {
    let Some(history) = &services.history else {
        return;
    };
    let now = chrono::Utc::now().timestamp_millis();
    let file_name = format!("file-{}", identity::recording_file_name(now));
    if let Err(e) = fs_audio::save_wav_file(history.recordings_dir().join(&file_name), samples) {
        services.ledger.record("history", &e);
        return;
    }
    let entry = NewHistoryEntry {
        file_name,
        title: source.file_name().map(|n| n.to_string_lossy().into_owned()),
        transcription_text: text.to_owned(),
        model_id: Some(model.to_owned()),
        audio_duration_ms: Some(samples.len() as f64 * 1000.0 / SAMPLE_RATE as f64),
        word_count: i32::try_from(text.split_whitespace().count()).ok(),
        mode: Some("file".to_owned()),
        ..NewHistoryEntry::default()
    };
    if let Err(e) = history.save_entry(&entry) {
        services.ledger.record("history", &e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::testing::{FakeDesktop, FakeEngine, services};
    use crate::util::TempDir;

    struct Tone;

    impl AudioDecoder for Tone {
        fn decode_16k_mono(&self, _: &Path) -> Result<Vec<f32>, FsError> {
            Ok(vec![0.1; SAMPLE_RATE])
        }
    }

    #[test]
    fn one_batch_never_overwrites_its_own_output() {
        let dir = TempDir::new("batch-names");
        for name in ["talk.mp3", "talk.wav"] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        std::fs::write(dir.path().join("talk.txt"), "from an earlier run").unwrap();
        let services = services(dir.path(), Arc::new(FakeDesktop::default()));
        let mut settings = Settings::default();
        settings.file_transcription.overwrite_existing = true;
        let engines = Engines {
            primary: Arc::new(FakeEngine("hello world")),
            extras: Vec::new(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let job = FileJob {
            services: &services,
            settings: &settings,
            engines: &engines,
            decoder: &Tone,
            cancel: &cancel,
        };
        let mut queue = FileTranscriptionQueue::new();
        assert_eq!(queue.add(dir.path(), false), 2);
        let mut outputs = Vec::new();
        assert_eq!(queue.run(&job, &mut |p| outputs.extend(p.output)), 2);
        assert_eq!(
            outputs,
            [dir.path().join("talk.txt"), dir.path().join("talk-2.txt")]
        );
        let first = std::fs::read_to_string(&outputs[0]).unwrap();
        assert_ne!(first, "from an earlier run", "earlier runs are replaced");
    }

    #[test]
    fn segments_cut_at_the_quiet_spot_and_cover_everything() {
        let mut samples = vec![0.5_f32; 1000];
        samples[170..190].fill(0.0);
        let segments = segment_boundaries(&samples, 200, 60, 10);
        assert_eq!(segments[0].0, 0);
        assert!((170..190).contains(&segments[0].1), "{segments:?}");
        assert!(segments.iter().all(|(a, b)| b - a <= 200 && a < b));
        assert!(segments.windows(2).all(|w| w[0].1 == w[1].0));
        assert_eq!(segments.last().unwrap().1, 1000);
        assert_eq!(segment_boundaries(&samples[..100], 200, 60, 10), [(0, 100)]);
        assert!(segment_boundaries(&[], 200, 60, 10).is_empty());
    }

    #[test]
    fn existing_outputs_are_never_replaced() {
        let dir = TempDir::new("no-overwrite");
        let preferred = dir.path().join("talk.txt");
        assert_eq!(write_without_overwrite(&preferred, "a").unwrap(), preferred);
        let second = write_without_overwrite(&preferred, "b").unwrap();
        assert_eq!(second, dir.path().join("talk-2.txt"));
        assert_eq!(std::fs::read_to_string(preferred).unwrap(), "a");
    }

    #[test]
    fn folders_queue_audio_only() {
        let dir = TempDir::new("queue");
        let sub = dir.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        for name in ["a.WAV", "b.txt", "sub/c.mp3"] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        let mut queue = FileTranscriptionQueue::new();
        assert_eq!(queue.add(dir.path(), false), 1);
        assert_eq!(queue.add(dir.path(), true), 1, "no duplicates");
        assert_eq!(queue.len(), 2);
    }
}
