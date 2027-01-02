//! Live Mode: audio goes to disk as it arrives, in chunk files that never drop
//! a sample; the transcript is cut separately, at pauses, and committed in
//! order.
//!
//! Capture therefore runs unfiltered, and the voice detector here only decides
//! where the *transcript* is cut. The controller has no thread and no clock:
//! its owner feeds it audio, asks for the next segment, and hands the text
//! back, while holding [`crate::coordinator::ExclusiveOwner::LiveMode`].

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_core::{FrameVad, FsError};
use fs_settings::{LiveModeSettings, LiveTranscriptGranularity};

use super::files::segment_boundaries;
use super::live_mode::{LiveModeSnapshot, apply_tail_granularity};

const SAMPLE_RATE: usize = fs_audio::WHISPER_SAMPLE_RATE as usize;
/// A pause this long (1.2 s) ends a transcript segment.
pub const SILENCE_BOUNDARY: usize = SAMPLE_RATE * 12 / 10;
/// A segment is cut at its quietest spot once it reaches this length.
const MAX_SEGMENT: usize = 30 * SAMPLE_RATE;
/// Silence kept ahead of speech, so the detector's lag clips nothing.
const LEAD_IN: usize = SAMPLE_RATE;
const HEADER_LEN: u64 = 44;

fn io(message: &'static str) -> impl FnOnce(std::io::Error) -> FsError {
    move |e| FsError::from_io("live.io", message, e)
}

/// A 16-bit mono 16 kHz WAV written as it is recorded. The header is brought up
/// to date every second, so a crash leaves a playable file.
struct WavStream {
    file: BufWriter<File>,
    samples: usize,
    unsynced: usize,
}

fn wav_header(samples: usize) -> [u8; HEADER_LEN as usize] {
    let data = u32::try_from(samples.saturating_mul(2)).unwrap_or(u32::MAX - 36);
    let rate = fs_audio::WHISPER_SAMPLE_RATE;
    let mut header = [0_u8; HEADER_LEN as usize];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&data.saturating_add(36).to_le_bytes());
    header[8..16].copy_from_slice(b"WAVEfmt ");
    header[16..20].copy_from_slice(&16_u32.to_le_bytes());
    header[20..22].copy_from_slice(&1_u16.to_le_bytes()); // PCM
    header[22..24].copy_from_slice(&1_u16.to_le_bytes()); // mono
    header[24..28].copy_from_slice(&rate.to_le_bytes());
    header[28..32].copy_from_slice(&(rate * 2).to_le_bytes());
    header[32..34].copy_from_slice(&2_u16.to_le_bytes());
    header[34..36].copy_from_slice(&16_u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data.to_le_bytes());
    header
}

impl WavStream {
    fn create(path: &Path) -> Result<Self, FsError> {
        let mut file =
            BufWriter::new(File::create_new(path).map_err(io("could not create audio"))?);
        file.write_all(&wav_header(0))
            .map_err(io("could not write audio"))?;
        Ok(Self {
            file,
            samples: 0,
            unsynced: 0,
        })
    }

    fn write(&mut self, samples: &[f32]) -> Result<(), FsError> {
        for &sample in samples {
            let value = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            self.file
                .write_all(&value.to_le_bytes())
                .map_err(io("could not write audio"))?;
        }
        self.samples += samples.len();
        self.unsynced += samples.len();
        if self.unsynced >= SAMPLE_RATE {
            self.patch_header()?;
        }
        Ok(())
    }

    fn patch_header(&mut self) -> Result<(), FsError> {
        let header = wav_header(self.samples);
        let end = HEADER_LEN + self.samples as u64 * 2;
        self.file
            .seek(SeekFrom::Start(0))
            .and_then(|_| self.file.write_all(&header))
            .and_then(|()| self.file.seek(SeekFrom::Start(end)))
            .and_then(|_| self.file.flush())
            .map_err(io("could not finish audio"))?;
        self.unsynced = 0;
        Ok(())
    }
}

/// The transcript file: a committed prefix that only grows, and a live tail
/// that is rewritten in place.
struct TranscriptWriter {
    file: File,
    committed: u64,
}

impl TranscriptWriter {
    fn create(path: &Path) -> Result<Self, FsError> {
        Ok(Self {
            file: File::create_new(path).map_err(io("could not create the transcript"))?,
            committed: 0,
        })
    }

    fn rewrite_tail(&mut self, tail: &str) -> Result<(), FsError> {
        self.file
            .seek(SeekFrom::Start(self.committed))
            .and_then(|_| self.file.write_all(tail.as_bytes()))
            .and_then(|()| self.file.set_len(self.committed + tail.len() as u64))
            .and_then(|()| self.file.flush())
            .map_err(io("could not write the transcript"))
    }

    fn commit(&mut self, text: &str) -> Result<(), FsError> {
        self.rewrite_tail(text)?;
        self.committed += text.len() as u64;
        Ok(())
    }
}

/// Audio waiting to be transcribed.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSegment {
    /// Hand this back with the text; segments are committed in this order.
    pub seq: u64,
    pub samples: Vec<f32>,
}

/// One Live Mode session.
pub struct LiveModeController {
    folder: PathBuf,
    save_audio: bool,
    prefer_silence: bool,
    granularity: LiveTranscriptGranularity,
    separator: &'static str,
    chunk_samples: usize,
    chunk_index: u32,
    audio: Option<WavStream>,
    transcript: TranscriptWriter,
    /// Without one every frame counts as speech and segments are cut by length.
    vad: Option<Box<dyn FrameVad>>,
    /// Audio not yet handed out for transcription.
    pending: Vec<f32>,
    /// How much of `pending` the detector has seen.
    scored: usize,
    /// Where the last speech in `pending` ends; `None` while it is all silence.
    speech_end: Option<usize>,
    next_seq: u64,
    next_commit: u64,
    finished: BTreeMap<u64, String>,
    active: bool,
    started_at: Instant,
    chunks_completed: u32,
    full_transcript: String,
    live_tail: String,
}

impl LiveModeController {
    /// Creates `live_<date>_<time>/` under the configured folder, or
    /// `default_root`.
    ///
    /// # Errors
    /// When the folder or the transcript cannot be created.
    pub fn start(
        settings: &LiveModeSettings,
        default_root: &Path,
        mut vad: Option<Box<dyn FrameVad>>,
    ) -> Result<Self, FsError> {
        let root = settings
            .output_dir
            .as_deref()
            .filter(|d| !d.trim().is_empty())
            .map_or_else(|| default_root.to_path_buf(), PathBuf::from);
        std::fs::create_dir_all(&root).map_err(io("could not create the Live Mode folder"))?;
        let stamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        let mut folder = root.join(format!("live_{stamp}"));
        let mut attempt = 1;
        while let Err(e) = std::fs::create_dir(&folder) {
            attempt += 1;
            if e.kind() != std::io::ErrorKind::AlreadyExists || attempt > 100 {
                return Err(io("could not create the session folder")(e));
            }
            folder = root.join(format!("live_{stamp}-{attempt}"));
        }
        let extension = settings.transcript_format.extension();
        let transcript = TranscriptWriter::create(&folder.join(format!("transcript.{extension}")))?;
        if let Some(vad) = &mut vad {
            vad.reset();
        }
        Ok(Self {
            folder,
            save_audio: settings.save_audio,
            prefer_silence: settings.prefer_silence_boundary,
            granularity: settings.granularity,
            separator: if extension == "md" { "\n\n" } else { "\n" },
            chunk_samples: settings.chunk_minutes.max(1) as usize * 60 * SAMPLE_RATE,
            chunk_index: 0,
            audio: None,
            transcript,
            vad,
            pending: Vec::new(),
            scored: 0,
            speech_end: None,
            next_seq: 0,
            next_commit: 0,
            finished: BTreeMap::new(),
            active: true,
            started_at: Instant::now(),
            chunks_completed: 0,
            full_transcript: String::new(),
            live_tail: String::new(),
        })
    }

    #[must_use]
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// Takes captured 16 kHz audio. A block that crosses a chunk boundary is
    /// split, so consecutive files join without a gap.
    ///
    /// # Errors
    /// When the audio cannot be written.
    pub fn feed(&mut self, samples: &[f32]) -> Result<(), FsError> {
        self.pending.extend_from_slice(samples);
        self.score();
        if !self.save_audio {
            return Ok(());
        }
        let mut rest = samples;
        while !rest.is_empty() {
            let chunk_samples = self.chunk_samples;
            if self
                .audio
                .as_ref()
                .is_none_or(|a| a.samples >= chunk_samples)
            {
                self.close_chunk()?;
                self.chunk_index += 1;
                let name = format!("chunk_{:04}.wav", self.chunk_index);
                self.audio = Some(WavStream::create(&self.folder.join(name))?);
            }
            let Some(audio) = self.audio.as_mut() else {
                break;
            };
            let room = chunk_samples.saturating_sub(audio.samples).min(rest.len());
            audio.write(&rest[..room])?;
            rest = &rest[room..];
        }
        Ok(())
    }

    fn score(&mut self) {
        let Some(vad) = &mut self.vad else {
            self.scored = self.pending.len();
            self.speech_end = (!self.pending.is_empty()).then_some(self.pending.len());
            return;
        };
        let frame = vad.frame_samples().max(1);
        while self.scored + frame <= self.pending.len() {
            let end = self.scored + frame;
            // A frame the detector cannot judge is kept.
            let speech = vad
                .process_frame(&self.pending[self.scored..end])
                .map_or(true, |decision| decision.is_speech);
            if speech {
                self.speech_end = Some(end);
            }
            self.scored = end;
        }
    }

    fn close_chunk(&mut self) -> Result<(), FsError> {
        match self.audio.take() {
            Some(mut audio) => audio.patch_header(),
            None => Ok(()),
        }
    }

    /// The next segment to transcribe, if one is complete.
    pub fn next_segment(&mut self) -> Option<LiveSegment> {
        let Some(speech_end) = self.speech_end else {
            // Silence is not worth holding or decoding.
            if self.pending.len() > 2 * LEAD_IN {
                let drop = self.pending.len() - LEAD_IN;
                self.pending.drain(..drop);
                self.scored = self.scored.saturating_sub(drop);
            }
            return None;
        };
        let paused = self.prefer_silence && self.scored - speech_end >= SILENCE_BOUNDARY;
        let cut = if paused {
            self.pending.len()
        } else if self.pending.len() > MAX_SEGMENT {
            let search = MAX_SEGMENT / 3;
            segment_boundaries(&self.pending, MAX_SEGMENT, search, SAMPLE_RATE / 10)
                .first()
                .map_or(MAX_SEGMENT, |&(_, end)| end)
        } else {
            return None;
        };
        self.take_segment(cut)
    }

    fn take_segment(&mut self, cut: usize) -> Option<LiveSegment> {
        if cut == 0 {
            return None;
        }
        let rest = self.pending.split_off(cut);
        let samples = std::mem::replace(&mut self.pending, rest);
        self.scored = self.scored.saturating_sub(cut);
        // Speech after the cut still belongs to the next segment.
        self.speech_end = self
            .speech_end
            .and_then(|end| end.checked_sub(cut))
            .filter(|&end| end > 0);
        let seq = self.next_seq;
        self.next_seq += 1;
        Some(LiveSegment { seq, samples })
    }

    /// Records the text of a segment (empty when it failed) and returns what is
    /// now committed, in order.
    ///
    /// # Errors
    /// When the transcript cannot be written.
    pub fn complete(&mut self, seq: u64, text: &str) -> Result<Vec<String>, FsError> {
        let mut committed = Vec::new();
        if seq < self.next_commit {
            return Ok(committed);
        }
        self.finished.insert(seq, text.trim().to_owned());
        while let Some(text) = self.finished.remove(&self.next_commit) {
            self.next_commit += 1;
            self.chunks_completed += 1;
            if text.is_empty() {
                continue;
            }
            self.transcript
                .commit(&format!("{text}{}", self.separator))?;
            if !self.full_transcript.is_empty() {
                self.full_transcript.push_str(self.separator);
            }
            self.full_transcript.push_str(&text);
            committed.push(text);
        }
        Ok(committed)
    }

    /// Shows a recognizer's unconfirmed text after the committed part.
    ///
    /// # Errors
    /// When the transcript cannot be written.
    pub fn set_live_tail(&mut self, tail: &str) -> Result<(), FsError> {
        let formatted = apply_tail_granularity(tail, self.granularity);
        self.live_tail = formatted.clone();
        self.transcript.rewrite_tail(&formatted)
    }

    /// Point-in-time UI snapshot of this Live Mode session.
    #[must_use]
    pub fn snapshot(&self, now: Instant) -> LiveModeSnapshot {
        let elapsed_ms = u64::try_from(now.saturating_duration_since(self.started_at).as_millis())
            .unwrap_or(u64::MAX);
        let word_count = self.full_transcript.split_whitespace().count()
            + self.live_tail.split_whitespace().count();
        LiveModeSnapshot {
            active: self.active,
            session_dir: Some(self.folder.clone()),
            chunks_completed: self.chunks_completed,
            elapsed_ms,
            word_count,
            transcript_tail: self.live_tail.clone(),
            full_transcript: self.full_transcript.clone(),
        }
    }

    /// Exports the accumulated transcript as a standalone Markdown file.
    ///
    /// # Errors
    /// When `target` or its parent directory cannot be written.
    pub fn export_markdown(&self, target: &Path) -> Result<PathBuf, FsError> {
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(io("could not create export folder"))?;
        }
        let mut body = String::from("# Live Transcript\n\n");
        if !self.full_transcript.is_empty() {
            body.push_str(&self.full_transcript);
            body.push('\n');
        }
        if !self.live_tail.is_empty() {
            body.push_str("\n*");
            body.push_str(&self.live_tail);
            body.push_str("*\n");
        }
        std::fs::write(target, body).map_err(io("could not export the transcript"))?;
        Ok(target.to_path_buf())
    }

    /// Closes the audio and returns the last segment, which the caller still
    /// transcribes and [`Self::complete`]s.
    ///
    /// # Errors
    /// When the audio header cannot be written.
    pub fn stop(&mut self) -> Result<Option<LiveSegment>, FsError> {
        self.active = false;
        self.live_tail.clear();
        self.close_chunk()?;
        let cut = if self.speech_end.is_some() {
            self.pending.len()
        } else {
            0
        };
        let last = self.take_segment(cut);
        self.pending.clear();
        self.scored = 0;
        Ok(last)
    }
}

impl Drop for LiveModeController {
    fn drop(&mut self) {
        if let Err(e) = self.close_chunk() {
            log::warn!("Live Mode audio was not closed cleanly: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use fs_core::VadDecision;

    use super::*;
    use crate::util::TempDir;

    /// Speech is anything that is not silent.
    struct Loud;

    impl FrameVad for Loud {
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

    fn session(dir: &TempDir) -> LiveModeController {
        let settings = LiveModeSettings {
            save_audio: true,
            prefer_silence_boundary: true,
            ..LiveModeSettings::default()
        };
        LiveModeController::start(&settings, dir.path(), Some(Box::new(Loud))).unwrap()
    }

    fn data_len(path: &Path) -> u64 {
        std::fs::metadata(path).unwrap().len() - HEADER_LEN
    }

    #[test]
    fn chunk_files_split_blocks_without_losing_a_sample() {
        let dir = TempDir::new("live-chunks");
        let mut live = session(&dir);
        live.chunk_samples = 1000;
        for _ in 0..3 {
            live.feed(&[0.25; 700]).unwrap();
        }
        live.stop().unwrap();
        let lengths: Vec<u64> = (1..=3)
            .map(|n| data_len(&live.folder().join(format!("chunk_{n:04}.wav"))))
            .collect();
        assert_eq!(lengths, [2000, 2000, 200]);
    }

    #[test]
    fn a_pause_cuts_and_texts_commit_in_order() {
        let dir = TempDir::new("live-order");
        let mut live = session(&dir);
        live.feed(&[0.1; 16_000]).unwrap();
        assert!(live.next_segment().is_none());
        live.feed(&vec![0.0; 2 * SILENCE_BOUNDARY]).unwrap();
        let first = live.next_segment().expect("the pause ends the segment");
        live.feed(&[0.1; 16_000]).unwrap();
        let second = live.stop().unwrap().expect("the tail");
        assert_eq!((first.seq, second.seq), (0, 1));

        assert!(live.complete(second.seq, "world").unwrap().is_empty());
        assert_eq!(
            live.complete(first.seq, "hello").unwrap(),
            ["hello", "world"]
        );
        let written = std::fs::read_to_string(live.folder().join("transcript.txt")).unwrap();
        assert_eq!(written, "hello\nworld\n");
    }

    #[test]
    fn silence_is_trimmed_not_decoded() {
        let dir = TempDir::new("live-silence");
        let mut live = session(&dir);
        live.feed(&vec![0.0; 10 * SAMPLE_RATE]).unwrap();
        assert!(live.next_segment().is_none());
        assert_eq!(live.pending.len(), LEAD_IN);
        assert!(live.stop().unwrap().is_none());
    }
}
