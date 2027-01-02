//! Dependency-inversion traits and pure protocol/telemetry DTOs.
//!
//! Higher layers (`fs-audio`, `fs-engine`, `fs-app`, `fs-ui`) depend on these
//! traits and DTOs so domain logic can be tested without GPUI, C++ engines, or
//! OS audio hardware.

use crate::error::{FsError, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

// ---------------------------------------------------------------------------
// Audio / DSP traits
// ---------------------------------------------------------------------------

/// Voice activity decision for one audio frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadDecision {
    pub is_speech: bool,
    pub probability: f32,
}

/// Frame-level voice activity detector (dependency-inversion seam for `fs-audio`).
pub trait FrameVad: Send {
    /// Expected sample rate in Hz (typically `16_000`).
    fn sample_rate(&self) -> u32;
    /// Expected mono frame length in samples.
    fn frame_samples(&self) -> usize;
    /// Evaluates one mono PCM `f32` frame.
    fn process_frame(&mut self, frame: &[f32]) -> Result<VadDecision>;
    /// Resets internal recurrent/hangover state between utterances.
    fn reset(&mut self);
}

/// Frame-level audio denoiser (e.g. RNNoise or pass-through).
pub trait FrameDenoiser: Send {
    /// Expected sample rate in Hz (e.g. `48_000`).
    fn sample_rate(&self) -> u32;
    /// Expected mono frame length in samples (e.g. `480`).
    fn frame_samples(&self) -> usize;
    /// Denoises `input` into `output` (both slices have length `frame_samples()`).
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<()>;
    /// Resets internal filter state between utterances.
    fn reset(&mut self);
}

// ---------------------------------------------------------------------------
// STT / TTS engine traits and token DTOs
// ---------------------------------------------------------------------------

/// Single token emitted by an STT engine, carrying optional confidence for
/// Visible Doubt UI highlighting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptToken {
    pub text: String,
    /// Normalized confidence in `0.0..=1.0`, if reported by the model.
    pub confidence: Option<f32>,
    /// Optional start offset in milliseconds relative to recording start.
    pub start_ms: Option<u64>,
    /// Optional end offset in milliseconds relative to recording start.
    pub end_ms: Option<u64>,
}

/// Per-request options passed to [`SttEngine::transcribe`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttOptions {
    pub language: Option<String>,
    pub translate_to_english: bool,
    pub custom_words: Vec<String>,
}

/// Output returned by [`SttEngine::transcribe`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SttOutput {
    pub text: String,
    pub detected_language: Option<String>,
    pub tokens: Vec<TranscriptToken>,
    pub compute_ms: u64,
}

/// Speech-to-text engine abstraction (implemented by `fs-engine`, mocked in `fs-app`).
pub trait SttEngine: Send + Sync {
    /// Identifier of the currently loaded model.
    fn model_id(&self) -> &str;
    /// Transcribes mono 16 kHz `f32` PCM samples.
    fn transcribe(&self, samples_16khz: &[f32], options: &SttOptions) -> Result<SttOutput>;
}

/// Synthesis request passed to [`TtsEngine::synthesize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TtsRequest {
    pub text: String,
    pub voice: Option<String>,
    pub speed: f32,
}

impl Default for TtsRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            voice: None,
            speed: 1.0,
        }
    }
}

/// Audio output returned by [`TtsEngine::synthesize`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TtsOutput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Text-to-speech engine abstraction (Day-1 seam for Phase 7 `audiocpp-rs`).
pub trait TtsEngine: Send + Sync {
    /// Active voice identifier.
    fn voice_id(&self) -> &str;
    /// Synthesizes text to mono `f32` PCM samples.
    fn synthesize(&self, request: &TtsRequest) -> Result<TtsOutput>;
}

// ---------------------------------------------------------------------------
// Notices & Diagnostic Strip Telemetry
// ---------------------------------------------------------------------------

/// Subsystem that originated a user-facing [`Notice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeSource {
    Audio,
    Engine,
    Platform,
    Settings,
    Updater,
    Door,
    App,
}

/// Severity of a user-facing [`Notice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeSeverity {
    Info,
    Warning,
    Error,
}

/// Stable dotted machine code identifying a [`Notice`] kind.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoticeCode(pub Cow<'static, str>);

impl NoticeCode {
    /// Creates a new [`NoticeCode`] from a static or owned dotted string.
    #[must_use]
    pub fn new(code: impl Into<Cow<'static, str>>) -> Self {
        Self(code.into())
    }

    /// Returns the dotted code string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// User-facing diagnostic notice surfaced in the overlay or diagnostic strip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Notice {
    pub source: NoticeSource,
    pub code: NoticeCode,
    pub severity: NoticeSeverity,
    pub message: String,
    pub remedy: Option<String>,
    pub timestamp_ms: i64,
}

impl Notice {
    /// Creates a new notice stamped with the current UTC time.
    #[must_use]
    pub fn new(
        source: NoticeSource,
        code: impl Into<Cow<'static, str>>,
        severity: NoticeSeverity,
        message: impl Into<String>,
    ) -> Self {
        Self {
            source,
            code: NoticeCode::new(code),
            severity,
            message: message.into(),
            remedy: None,
            timestamp_ms: Utc::now().timestamp_millis(),
        }
    }

    /// Attaches an actionable remedy to this notice.
    #[must_use]
    pub fn with_remedy(mut self, remedy: impl Into<String>) -> Self {
        self.remedy = Some(remedy.into());
        self
    }

    /// Builds a notice directly from an [`FsError`].
    #[must_use]
    pub fn from_error(source: NoticeSource, severity: NoticeSeverity, err: &FsError) -> Self {
        Self {
            source,
            code: NoticeCode::new(err.code().to_owned()),
            severity,
            message: err.message().to_owned(),
            remedy: err.remedy().map(str::to_owned),
            timestamp_ms: Utc::now().timestamp_millis(),
        }
    }
}

/// Per-utterance latency breakdown displayed in the 22 px Diagnostic Strip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyReceipt {
    pub hotkey_to_first_sample_ms: u64,
    pub speech_ms: u64,
    pub transcribe_ms: u64,
    pub paste_ms: u64,
    pub wpm: f32,
}

impl LatencyReceipt {
    /// Computes speaking rate in words per minute from `word_count` and `speech_ms`.
    #[must_use]
    pub fn compute_wpm(word_count: usize, speech_ms: u64) -> f32 {
        if word_count == 0 || speech_ms == 0 {
            return 0.0;
        }
        (word_count as f64 / (speech_ms as f64 / 60_000.0)) as f32
    }

    /// Builds a receipt from stage durations and the transcribed word count.
    #[must_use]
    pub fn from_timings(
        hotkey_to_first_sample_ms: u64,
        speech_ms: u64,
        transcribe_ms: u64,
        paste_ms: u64,
        word_count: usize,
    ) -> Self {
        Self {
            hotkey_to_first_sample_ms,
            speech_ms,
            transcribe_ms,
            paste_ms,
            wpm: Self::compute_wpm(word_count, speech_ms),
        }
    }

    /// Total end-to-end latency across all four stages.
    #[must_use]
    pub fn total_end_to_end_ms(&self) -> u64 {
        self.hotkey_to_first_sample_ms
            .saturating_add(self.speech_ms)
            .saturating_add(self.transcribe_ms)
            .saturating_add(self.paste_ms)
    }

    /// Formats a compact single-line telemetry summary for the Diagnostic Strip.
    #[must_use]
    pub fn format_strip(&self) -> String {
        format!(
            "FIRST {:03} ms · STT {:03} ms · PASTE {:03} ms · {:.0} WPM",
            self.hotkey_to_first_sample_ms,
            self.transcribe_ms,
            self.paste_ms,
            self.wpm.round()
        )
    }
}

// ---------------------------------------------------------------------------
// Authenticated loopback seam (fs-door / fs-mcp) DTOs
// ---------------------------------------------------------------------------

/// Capability scope required by a [`DoorRequest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoorCapability {
    Status,
    ListModels,
    TranscribeFile,
    DictateOnce,
    ReadHistory,
}

/// Per-request or time-bounded capability grant issued for `fs-door` / `fs-mcp`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoorGrant {
    pub grant_id: String,
    pub capability: DoorCapability,
    /// Optional Unix epoch expiration timestamp in milliseconds.
    pub expires_at_ms: Option<i64>,
    /// When `true`, the grant is consumed after a single authorized request.
    pub single_use: bool,
}

impl DoorGrant {
    /// Returns whether this grant authorizes `required` at `now_ms`.
    #[must_use]
    pub fn is_valid_at(&self, now_ms: i64, required: DoorCapability) -> bool {
        if self.capability != required {
            return false;
        }
        self.expires_at_ms.is_none_or(|exp| now_ms < exp)
    }
}

/// Request sent over the authenticated `fs-door` loopback channel.
///
/// Deliberately omits any paste verb in v1 (per architecture security contract).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DoorRequest {
    Ping,
    Status,
    ListModels,
    TranscribeFile {
        path: String,
        language: Option<String>,
    },
    DictateOnce {
        max_duration_ms: Option<u64>,
    },
    ReadHistory {
        query: Option<String>,
        limit: u32,
    },
}

impl DoorRequest {
    /// Returns the capability required to execute this request, or `None` for
    /// unprivileged health pings.
    #[must_use]
    pub const fn required_capability(&self) -> Option<DoorCapability> {
        match self {
            Self::Ping => None,
            Self::Status => Some(DoorCapability::Status),
            Self::ListModels => Some(DoorCapability::ListModels),
            Self::TranscribeFile { .. } => Some(DoorCapability::TranscribeFile),
            Self::DictateOnce { .. } => Some(DoorCapability::DictateOnce),
            Self::ReadHistory { .. } => Some(DoorCapability::ReadHistory),
        }
    }
}

/// Response returned by `fs-door`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DoorResponse {
    Ok {
        payload: serde_json::Value,
    },
    Denied {
        reason: String,
        required_capability: Option<DoorCapability>,
    },
    Error {
        code: String,
        message: String,
        remedy: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_receipt_computes_wpm_totals_and_strip_format() {
        let receipt = LatencyReceipt::from_timings(18, 10_000, 142, 9, 27);
        assert_eq!(receipt.total_end_to_end_ms(), 169 + 10_000);
        assert!((receipt.wpm - 162.0).abs() < 0.01);
        assert_eq!(
            receipt.format_strip(),
            "FIRST 018 ms · STT 142 ms · PASTE 009 ms · 162 WPM"
        );

        let zero = LatencyReceipt::from_timings(0, 0, 0, 0, 10);
        assert_eq!(zero.wpm, 0.0);
    }

    #[test]
    fn notice_converts_from_fs_error() {
        let err = FsError::new("engine.oom", "VRAM exhausted")
            .with_remedy("Switch to CPU fallback or a smaller quant");
        let notice = Notice::from_error(NoticeSource::Engine, NoticeSeverity::Warning, &err);
        assert_eq!(notice.source, NoticeSource::Engine);
        assert_eq!(notice.code.as_str(), "engine.oom");
        assert_eq!(notice.severity, NoticeSeverity::Warning);
        assert_eq!(notice.message, "VRAM exhausted");
        assert_eq!(
            notice.remedy.as_deref(),
            Some("Switch to CPU fallback or a smaller quant")
        );
    }

    #[test]
    fn door_grant_and_request_serde_round_trip() {
        let grant = DoorGrant {
            grant_id: "g-1".to_owned(),
            capability: DoorCapability::TranscribeFile,
            expires_at_ms: Some(5_000),
            single_use: true,
        };
        assert!(grant.is_valid_at(4_999, DoorCapability::TranscribeFile));
        assert!(!grant.is_valid_at(5_000, DoorCapability::TranscribeFile));
        assert!(!grant.is_valid_at(4_000, DoorCapability::DictateOnce));

        let req = DoorRequest::TranscribeFile {
            path: "sample.wav".to_owned(),
            language: Some("en".to_owned()),
        };
        assert_eq!(
            req.required_capability(),
            Some(DoorCapability::TranscribeFile)
        );
        let json = serde_json::to_string(&req).expect("serialize request");
        let decoded: DoorRequest = serde_json::from_str(&json).expect("deserialize request");
        assert_eq!(decoded, req);

        let resp = DoorResponse::Denied {
            reason: "grant expired".to_owned(),
            required_capability: Some(DoorCapability::TranscribeFile),
        };
        let resp_json = serde_json::to_string(&resp).expect("serialize response");
        let decoded_resp: DoorResponse =
            serde_json::from_str(&resp_json).expect("deserialize response");
        assert_eq!(decoded_resp, resp);
    }
}
