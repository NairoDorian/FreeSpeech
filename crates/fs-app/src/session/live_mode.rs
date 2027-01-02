//! Continuous chunked Live Mode session manager.
//!
//! Creates `<recordings_dir>/live_<YYYYMMDD_HHMMSS>/` containing:
//! - `transcript.md`: append-only timestamped markdown segments
//! - `chunk_0001.wav`, `chunk_0002.wav`, ...: 16 kHz mono WAV chunks rotated
//!   cleanly on VAD silence boundaries (after `min_chunk_duration`) with a hard
//!   `max_chunk_duration` ceiling so continuous speech never grows unbounded.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fs_core::{FrameVad, FsError};
use fs_settings::{LiveModeSettings, LiveTranscriptGranularity};
use serde::{Deserialize, Serialize};

use super::files::segment_boundaries;

const SAMPLE_RATE: usize = fs_audio::WHISPER_SAMPLE_RATE as usize;

/// Default minimum chunk length before a silence gap triggers rotation (5 s).
pub const DEFAULT_MIN_CHUNK_DURATION: Duration = Duration::from_secs(5);
/// Default hard ceiling for a single live chunk (30 s).
pub const DEFAULT_MAX_CHUNK_DURATION: Duration = Duration::from_secs(30);
/// Default silence gap required to trigger a clean boundary rotation (1.2 s).
pub const DEFAULT_SILENCE_GAP: Duration = Duration::from_millis(1_200);

/// Tuning parameters for a continuous chunked [`LiveModeSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveModeConfig {
    /// Minimum accumulated audio before a VAD silence gap rotates a chunk.
    pub min_chunk_duration: Duration,
    /// Hard maximum chunk duration; continuous speech rotates at the quietest
    /// window near this ceiling so buffers never grow unbounded.
    pub max_chunk_duration: Duration,
    /// Trailing silence required to cut at a pause boundary.
    pub silence_gap: Duration,
    /// Whether to write `chunk_XXXX.wav` files to the session folder.
    pub save_audio: bool,
    /// Whether silence boundaries are preferred over fixed-length cuts.
    pub prefer_silence_boundary: bool,
    /// Granularity for the live unconfirmed tail.
    pub granularity: LiveTranscriptGranularity,
}

impl Default for LiveModeConfig {
    fn default() -> Self {
        Self {
            min_chunk_duration: DEFAULT_MIN_CHUNK_DURATION,
            max_chunk_duration: DEFAULT_MAX_CHUNK_DURATION,
            silence_gap: DEFAULT_SILENCE_GAP,
            save_audio: true,
            prefer_silence_boundary: true,
            granularity: LiveTranscriptGranularity::Character,
        }
    }
}

impl LiveModeConfig {
    /// Derives a [`LiveModeConfig`] from persisted [`LiveModeSettings`].
    #[must_use]
    pub fn from_settings(settings: &LiveModeSettings) -> Self {
        let max_secs = u64::from(settings.chunk_minutes.max(1)).saturating_mul(60);
        // Keep per-transcription chunk ceiling bounded (30 s..=configured minutes).
        let max_chunk_duration = Duration::from_secs(max_secs.min(600));
        let min_chunk_duration = DEFAULT_MIN_CHUNK_DURATION.min(max_chunk_duration);
        Self {
            min_chunk_duration,
            max_chunk_duration,
            silence_gap: DEFAULT_SILENCE_GAP,
            save_audio: settings.save_audio,
            prefer_silence_boundary: settings.prefer_silence_boundary,
            granularity: settings.granularity,
        }
    }

    fn min_chunk_samples(&self) -> usize {
        duration_to_samples(self.min_chunk_duration).max(1)
    }

    fn max_chunk_samples(&self) -> usize {
        duration_to_samples(self.max_chunk_duration).max(self.min_chunk_samples())
    }

    fn silence_gap_samples(&self) -> usize {
        duration_to_samples(self.silence_gap).max(1)
    }
}

fn duration_to_samples(duration: Duration) -> usize {
    let samples = duration.as_millis().saturating_mul(SAMPLE_RATE as u128) / 1000;
    usize::try_from(samples).unwrap_or(usize::MAX)
}

/// Emitted UI-ready snapshot of a Live Mode session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveModeSnapshot {
    pub active: bool,
    pub session_dir: Option<PathBuf>,
    pub chunks_completed: u32,
    pub elapsed_ms: u64,
    pub word_count: usize,
    pub transcript_tail: String,
    pub full_transcript: String,
}

/// One rotated audio chunk ready for transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveChunk {
    /// 1-based chunk file index (`chunk_0001.wav` => `1`).
    pub index: u32,
    /// 0-based commit sequence number.
    pub seq: u64,
    /// Path to `chunk_XXXX.wav` when `save_audio` is enabled.
    pub wav_path: Option<PathBuf>,
    /// Start offset of this chunk relative to session start, in milliseconds.
    pub start_offset_ms: u64,
    /// End offset of this chunk relative to session start, in milliseconds.
    pub end_offset_ms: u64,
    /// Mono 16 kHz PCM samples of this chunk.
    pub samples: Vec<f32>,
}

/// Formats an audio offset in milliseconds as `MM:SS` or `HH:MM:SS`.
#[must_use]
pub fn format_offset_timestamp(offset_ms: u64) -> String {
    let total_secs = offset_ms / 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

fn live_io(message: &'static str) -> impl FnOnce(std::io::Error) -> FsError {
    move |e| FsError::from_io("live_mode.io", message, e)
}

/// Formats a live tail according to `granularity`.
#[must_use]
pub fn apply_tail_granularity(tail: &str, granularity: LiveTranscriptGranularity) -> String {
    match granularity {
        LiveTranscriptGranularity::Character => tail.to_owned(),
        LiveTranscriptGranularity::Word => {
            if tail.is_empty() || tail.ends_with(char::is_whitespace) {
                tail.trim_end().to_owned()
            } else {
                match tail.rfind(char::is_whitespace) {
                    Some(idx) => tail[..idx].trim_end().to_owned(),
                    None => tail.to_owned(),
                }
            }
        }
    }
}

/// Continuous chunked Live Mode session manager.
pub struct LiveModeSession {
    active: bool,
    config: LiveModeConfig,
    session_dir: PathBuf,
    transcript_path: PathBuf,
    started_at: Instant,
    started_label: String,
    vad: Option<Box<dyn FrameVad>>,
    pending: Vec<f32>,
    scored: usize,
    speech_end: Option<usize>,
    total_emitted_samples: u64,
    chunk_index: u32,
    next_seq: u64,
    next_commit: u64,
    completed_segments: BTreeMap<u64, (u64, String)>,
    chunks_completed: u32,
    committed_lines: Vec<String>,
    full_transcript: String,
    transcript_tail: String,
}

impl LiveModeSession {
    /// Creates `<recordings_dir>/live_<YYYYMMDD_HHMMSS>/` with an initialized
    /// `transcript.md` header and resets `vad` if supplied.
    ///
    /// # Errors
    /// When the session directory or `transcript.md` cannot be created.
    pub fn start(
        recordings_dir: &Path,
        config: LiveModeConfig,
        mut vad: Option<Box<dyn FrameVad>>,
    ) -> Result<Self, FsError> {
        std::fs::create_dir_all(recordings_dir)
            .map_err(live_io("could not create the Live Mode recordings folder"))?;
        let now_local = chrono::Local::now();
        let stamp = now_local.format("%Y%m%d_%H%M%S").to_string();
        let started_label = now_local.format("%Y-%m-%d %H:%M:%S").to_string();

        let mut session_dir = recordings_dir.join(format!("live_{stamp}"));
        let mut attempt = 1_u32;
        while let Err(e) = std::fs::create_dir(&session_dir) {
            attempt += 1;
            if e.kind() != std::io::ErrorKind::AlreadyExists || attempt > 100 {
                return Err(live_io("could not create the Live Mode session folder")(e));
            }
            session_dir = recordings_dir.join(format!("live_{stamp}_{attempt}"));
        }

        let transcript_path = session_dir.join("transcript.md");
        let header = format!("# Live Transcript ({started_label})\n\n");
        std::fs::write(&transcript_path, &header)
            .map_err(live_io("could not create transcript.md"))?;

        if let Some(vad) = &mut vad {
            vad.reset();
        }

        Ok(Self {
            active: true,
            config,
            session_dir,
            transcript_path,
            started_at: Instant::now(),
            started_label,
            vad,
            pending: Vec::new(),
            scored: 0,
            speech_end: None,
            total_emitted_samples: 0,
            chunk_index: 0,
            next_seq: 0,
            next_commit: 0,
            completed_segments: BTreeMap::new(),
            chunks_completed: 0,
            committed_lines: Vec::new(),
            full_transcript: String::new(),
            transcript_tail: String::new(),
        })
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[must_use]
    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    #[must_use]
    pub fn transcript_path(&self) -> &Path {
        &self.transcript_path
    }

    /// Feeds mono 16 kHz PCM samples and returns zero or more rotated chunks.
    ///
    /// # Errors
    /// When a rotated `chunk_XXXX.wav` file cannot be written to disk.
    pub fn feed(&mut self, samples: &[f32]) -> Result<Vec<LiveChunk>, FsError> {
        if !self.active || samples.is_empty() {
            return Ok(Vec::new());
        }
        self.pending.extend_from_slice(samples);
        self.score_vad();

        let min_samples = self.config.min_chunk_samples();
        let max_samples = self.config.max_chunk_samples();
        let silence_gap = self.config.silence_gap_samples();

        let mut rotated = Vec::new();
        loop {
            let cut = if self.pending.len() >= max_samples {
                // Hard ceiling: cut at the quietest window in the final third so
                // continuous speech never grows unbounded.
                let search = (max_samples / 3).max(1);
                segment_boundaries(
                    &self.pending,
                    max_samples,
                    search,
                    (SAMPLE_RATE / 10).max(1),
                )
                .first()
                .map_or(max_samples, |&(_, end)| end)
            } else if self.config.prefer_silence_boundary
                && self.pending.len() >= min_samples
                && let Some(speech_end) = self.speech_end
                && self.scored.saturating_sub(speech_end) >= silence_gap
            {
                // Clean silence-boundary rotation after minimum chunk duration.
                self.pending.len()
            } else {
                break;
            };

            if let Some(chunk) = self.emit_chunk(cut)? {
                rotated.push(chunk);
            } else {
                break;
            }
        }
        Ok(rotated)
    }

    fn score_vad(&mut self) {
        let Some(vad) = &mut self.vad else {
            self.scored = self.pending.len();
            if !self.pending.is_empty() {
                self.speech_end = Some(self.pending.len());
            }
            return;
        };
        let frame = vad.frame_samples().max(1);
        while self.scored + frame <= self.pending.len() {
            let end = self.scored + frame;
            let is_speech = vad
                .process_frame(&self.pending[self.scored..end])
                .map_or(true, |decision| decision.is_speech);
            if is_speech {
                self.speech_end = Some(end);
            }
            self.scored = end;
        }
    }

    fn emit_chunk(&mut self, cut: usize) -> Result<Option<LiveChunk>, FsError> {
        if cut == 0 || cut > self.pending.len() {
            return Ok(None);
        }
        let rest = self.pending.split_off(cut);
        let chunk_samples = std::mem::replace(&mut self.pending, rest);
        self.scored = self.scored.saturating_sub(cut);
        self.speech_end = self
            .speech_end
            .and_then(|end| end.checked_sub(cut))
            .filter(|&end| end > 0);

        let start_offset_ms = self.total_emitted_samples * 1000 / SAMPLE_RATE as u64;
        self.total_emitted_samples += chunk_samples.len() as u64;
        let end_offset_ms = self.total_emitted_samples * 1000 / SAMPLE_RATE as u64;

        self.chunk_index += 1;
        let index = self.chunk_index;
        let seq = self.next_seq;
        self.next_seq += 1;

        let wav_path = if self.config.save_audio {
            let path = self.session_dir.join(format!("chunk_{index:04}.wav"));
            fs_audio::save_wav_file(&path, &chunk_samples).map_err(|e| {
                FsError::new("live_mode.wav", format!("could not write chunk WAV: {e}"))
            })?;
            Some(path)
        } else {
            None
        };

        Ok(Some(LiveChunk {
            index,
            seq,
            wav_path,
            start_offset_ms,
            end_offset_ms,
            samples: chunk_samples,
        }))
    }

    /// Commits a chunk's transcript in strict sequence order and appends
    /// timestamped markdown lines to `transcript.md`.
    ///
    /// # Errors
    /// When `transcript.md` cannot be appended to.
    pub fn commit_transcript(
        &mut self,
        seq: u64,
        start_offset_ms: u64,
        text: &str,
    ) -> Result<Vec<String>, FsError> {
        let mut newly_committed = Vec::new();
        if seq < self.next_commit {
            return Ok(newly_committed);
        }
        self.completed_segments
            .insert(seq, (start_offset_ms, text.trim().to_owned()));

        let mut to_append = String::new();
        while let Some((offset_ms, segment)) = self.completed_segments.remove(&self.next_commit) {
            self.next_commit += 1;
            self.chunks_completed += 1;
            if segment.is_empty() {
                continue;
            }
            let stamp = format_offset_timestamp(offset_ms);
            let md_line = format!("- [{stamp}] {segment}\n");
            to_append.push_str(&md_line);
            self.committed_lines.push(md_line);
            if !self.full_transcript.is_empty() {
                self.full_transcript.push('\n');
            }
            self.full_transcript.push_str(&segment);
            newly_committed.push(segment);
        }

        if !to_append.is_empty() {
            let mut file = OpenOptions::new()
                .append(true)
                .open(&self.transcript_path)
                .map_err(live_io("could not open transcript.md for append"))?;
            file.write_all(to_append.as_bytes())
                .and_then(|()| file.flush())
                .map_err(live_io("could not append to transcript.md"))?;
        }
        Ok(newly_committed)
    }

    /// Updates the live unconfirmed transcript tail shown in [`Self::snapshot`].
    pub fn set_transcript_tail(&mut self, tail: &str) {
        self.transcript_tail = apply_tail_granularity(tail, self.config.granularity);
    }

    /// Stops the session and flushes any remaining audio containing speech (or
    /// any remaining buffered audio when no VAD is attached) as the final chunk.
    ///
    /// # Errors
    /// When the final `chunk_XXXX.wav` file cannot be written.
    pub fn stop(&mut self) -> Result<Option<LiveChunk>, FsError> {
        self.active = false;
        self.transcript_tail.clear();
        let should_flush =
            !self.pending.is_empty() && (self.vad.is_none() || self.speech_end.is_some());
        let final_chunk = if should_flush {
            let len = self.pending.len();
            self.emit_chunk(len)?
        } else {
            None
        };
        self.pending.clear();
        self.scored = 0;
        self.speech_end = None;
        Ok(final_chunk)
    }

    /// Returns a point-in-time [`LiveModeSnapshot`] of the session.
    #[must_use]
    pub fn snapshot(&self, now: Instant) -> LiveModeSnapshot {
        let elapsed_ms = u64::try_from(now.saturating_duration_since(self.started_at).as_millis())
            .unwrap_or(u64::MAX);
        let word_count = self.full_transcript.split_whitespace().count()
            + self.transcript_tail.split_whitespace().count();
        LiveModeSnapshot {
            active: self.active,
            session_dir: Some(self.session_dir.clone()),
            chunks_completed: self.chunks_completed,
            elapsed_ms,
            word_count,
            transcript_tail: self.transcript_tail.clone(),
            full_transcript: self.full_transcript.clone(),
        }
    }

    /// Renders and writes the session's timestamped markdown transcript to
    /// `target`, creating parent directories as needed.
    ///
    /// # Errors
    /// When `target` or its parent directory cannot be written.
    pub fn export_markdown(&self, target: &Path) -> Result<PathBuf, FsError> {
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(live_io("could not create export directory"))?;
        }
        let mut content = format!("# Live Transcript ({})\n\n", self.started_label);
        for line in &self.committed_lines {
            content.push_str(line);
        }
        if !self.transcript_tail.is_empty() {
            content.push_str("\n*");
            content.push_str(&self.transcript_tail);
            content.push_str("*\n");
        }
        std::fs::write(target, content).map_err(live_io("could not export markdown"))?;
        Ok(target.to_path_buf())
    }
}

#[cfg(test)]
mod tests {
    use fs_core::VadDecision;

    use super::*;
    use crate::util::TempDir;

    struct ThresholdVad;

    impl FrameVad for ThresholdVad {
        fn sample_rate(&self) -> u32 {
            fs_audio::WHISPER_SAMPLE_RATE
        }

        fn frame_samples(&self) -> usize {
            256
        }

        fn process_frame(&mut self, frame: &[f32]) -> fs_core::Result<VadDecision> {
            let is_speech = frame.iter().any(|s| s.abs() > 0.01);
            Ok(VadDecision {
                is_speech,
                probability: f32::from(u8::from(is_speech)),
            })
        }

        fn reset(&mut self) {}
    }

    fn short_config() -> LiveModeConfig {
        LiveModeConfig {
            min_chunk_duration: Duration::from_secs(1),
            max_chunk_duration: Duration::from_secs(3),
            silence_gap: Duration::from_millis(500),
            save_audio: true,
            prefer_silence_boundary: true,
            granularity: LiveTranscriptGranularity::Character,
        }
    }

    #[test]
    fn creates_timestamped_session_dir_transcript_md_and_rotates_on_silence() {
        let dir = TempDir::new("live-mode-silence");
        let mut session =
            LiveModeSession::start(dir.path(), short_config(), Some(Box::new(ThresholdVad)))
                .unwrap();

        let dir_name = session
            .session_dir()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(dir_name.starts_with("live_"), "{dir_name}");
        assert!(session.transcript_path().is_file());
        assert_eq!(
            session.transcript_path().file_name().unwrap(),
            "transcript.md"
        );

        // 1 s of speech: not enough silence to rotate yet.
        let speech_1s = vec![0.2_f32; SAMPLE_RATE];
        assert!(session.feed(&speech_1s).unwrap().is_empty());
        // 0.6 s of silence (>= 0.5 s gap, total >= 1 s min): rotates cleanly!
        let silence_600ms = vec![0.0_f32; SAMPLE_RATE * 6 / 10];
        let chunks = session.feed(&silence_600ms).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].index, 1);
        assert_eq!(chunks[0].seq, 0);
        let wav_path = chunks[0].wav_path.as_ref().expect("wav saved");
        assert_eq!(wav_path.file_name().unwrap(), "chunk_0001.wav");
        assert!(wav_path.is_file());
        assert_eq!(
            fs_audio::read_wav_samples(wav_path).unwrap().len(),
            chunks[0].samples.len()
        );

        // Feed another speech burst and stop to flush chunk_0002.wav.
        let speech_half = vec![0.15_f32; SAMPLE_RATE / 2];
        assert!(session.feed(&speech_half).unwrap().is_empty());
        let last = session.stop().unwrap().expect("final chunk");
        assert_eq!(last.index, 2);
        assert_eq!(last.seq, 1);
        assert_eq!(
            last.wav_path.as_ref().unwrap().file_name().unwrap(),
            "chunk_0002.wav"
        );

        // Out-of-order commits still write in strict sequence order.
        assert!(
            session
                .commit_transcript(1, last.start_offset_ms, "Second segment.")
                .unwrap()
                .is_empty()
        );
        let committed = session
            .commit_transcript(0, chunks[0].start_offset_ms, "First segment.")
            .unwrap();
        assert_eq!(committed, ["First segment.", "Second segment."]);

        let md = std::fs::read_to_string(session.transcript_path()).unwrap();
        assert!(md.contains("- [00:00] First segment.\n"), "{md}");
        assert!(md.contains("Second segment.\n"), "{md}");

        let snap = session.snapshot(Instant::now());
        assert!(!snap.active);
        assert_eq!(snap.chunks_completed, 2);
        assert_eq!(snap.word_count, 4);
        assert_eq!(snap.full_transcript, "First segment.\nSecond segment.");

        // Markdown export creates parent folders and writes full transcript.
        let export_target = dir.path().join("exports").join("meeting.md");
        let exported = session.export_markdown(&export_target).unwrap();
        assert_eq!(exported, export_target);
        let exported_text = std::fs::read_to_string(&exported).unwrap();
        assert!(exported_text.contains("- [00:00] First segment.\n"));
        assert!(exported_text.contains("Second segment.\n"));
    }

    #[test]
    fn continuous_speech_rotates_at_max_duration_ceiling() {
        let dir = TempDir::new("live-mode-max");
        let mut session =
            LiveModeSession::start(dir.path(), short_config(), Some(Box::new(ThresholdVad)))
                .unwrap();

        // Feed 7 seconds of uninterrupted speech with max_chunk_duration = 3 s.
        let speech_1s = vec![0.3_f32; SAMPLE_RATE];
        let mut total_chunks = Vec::new();
        for _ in 0..7 {
            total_chunks.extend(session.feed(&speech_1s).unwrap());
        }
        assert_eq!(total_chunks.len(), 2);
        assert_eq!(total_chunks[0].index, 1);
        assert_eq!(total_chunks[1].index, 2);
        assert!(total_chunks[0].samples.len() <= 3 * SAMPLE_RATE);
        assert!(total_chunks[1].samples.len() <= 3 * SAMPLE_RATE);

        let tail = session.stop().unwrap().expect("remaining 1 s flushed");
        assert_eq!(tail.index, 3);
    }

    #[test]
    fn word_granularity_trims_trailing_partial_word() {
        assert_eq!(
            apply_tail_granularity("hello wor", LiveTranscriptGranularity::Word),
            "hello"
        );
        assert_eq!(
            apply_tail_granularity("hello world ", LiveTranscriptGranularity::Word),
            "hello world"
        );
        assert_eq!(
            apply_tail_granularity("hello wor", LiveTranscriptGranularity::Character),
            "hello wor"
        );
    }
}
