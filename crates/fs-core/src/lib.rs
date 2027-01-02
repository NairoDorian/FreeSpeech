//! Layer 0 base crate for the pure-Rust GPUI workspace.
//!
//! Zero workspace dependencies, zero GUI/renderer crates, zero native C++
//! bindings, and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod error;
pub mod identity;
pub mod log_ring;
pub mod secret;
pub mod text;
pub mod traits;

pub use error::{FailureLedger, FailureRecord, FsError, Result};
pub use log_ring::{FLIGHT_RECORDER_BYTES, FlightRecorder, sanitize_control_bytes};
pub use secret::{REDACTED, SecretText, contains_secret, is_secret_key_name, redact_secrets};
pub use text::{
    ChineseScript, ChineseVariety, OutputLanguageEvidence, apply_chinese_script,
    apply_custom_words, chinese_script_for_locale, chinese_variety_for_text,
    convert_chinese_script, drop_vocabulary_echo, echoes_vocabulary,
    normalize_transcription_output, remove_filler_words,
};
pub use traits::{
    DoorCapability, DoorGrant, DoorRequest, DoorResponse, FrameDenoiser, FrameVad, LatencyReceipt,
    Notice, NoticeCode, NoticeSeverity, NoticeSource, SttEngine, SttOptions, SttOutput,
    TranscriptToken, TtsEngine, TtsOutput, TtsRequest, VadDecision,
};
