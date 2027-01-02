//! Pure spoken-language policy (`Fixed` / `Native` / `Detect`) and the
//! VoxLingua107 ECAPA CPU language detector (`LangIdDetector`), cached per
//! utterance across Multi-STT slots.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use fs_core::{FsError, Result};
use log::{debug, info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use transcribe_cpp::{Backend, LangIdOptions, LangIdSession, Model, ModelOptions, Task};

use crate::vad_denoise::{EarshotVadGate, VAD_OFFLINE_HANGOVER_MS};

/// Metadata describing the pinned VoxLingua107 ECAPA detector model file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetectorFile {
    pub id: &'static str,
    pub repo_id: &'static str,
    pub revision: &'static str,
    pub filename: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
}

/// Pinned VoxLingua107 ECAPA Q8_0 language detector file.
pub const DETECTOR: DetectorFile = DetectorFile {
    id: "lang-id-voxlingua107-ecapa",
    repo_id: "handy-computer/lang-id-voxlingua107-ecapa-gguf",
    revision: "41cf26039e317c6b8883bf0a61b0785dc663fc26",
    filename: "lang-id-voxlingua107-ecapa-Q8_0.gguf",
    size_bytes: 26_693_632,
    sha256: "063e6cb0af3d53085fc7d68356dfde5ecee2ffa7bc79855f7e4ff930081bfe3a",
};

/// All 107 labels emitted by VoxLingua107 ECAPA (including legacy ISO codes
/// `iw`, `jw`, `tl`, `no`).
pub const DETECTOR_LABELS: &[&str] = &[
    "ab", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "ceb",
    "cs", "cy", "da", "de", "el", "en", "eo", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gn",
    "gu", "gv", "ha", "haw", "hi", "hr", "ht", "hu", "hy", "ia", "id", "is", "it", "iw", "ja",
    "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml",
    "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru",
    "sa", "sco", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te",
    "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "war", "yi", "yo", "zh",
];

/// Bounds for the speech window handed to the detector (in seconds).
pub const WINDOW_SECS: std::ops::RangeInclusive<u32> = 2..=30;

/// Minimum speech samples (0.5 s at 16 kHz) required before scoring.
pub const MIN_SPEECH_SAMPLES: usize = 16_000 / 2;

/// Ratio threshold below which a detector pick is logged as uncertain.
const UNSURE_RATIO: f32 = 1.5;

/// Whether external spoken-language detection runs only when the model lacks
/// native LID, or always on non-streaming runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageDetectionMode {
    #[default]
    WhenNeeded,
    Always,
}

/// How a transcription's language was chosen (stored in History's
/// `language_source` column).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageSource {
    /// Explicitly chosen by the user, or the single spoken language supported.
    Selected,
    /// Chosen by the ASR model itself, or its sole supported language.
    Model,
    /// Chosen by the VoxLingua107 detector.
    Detected,
    /// Fallback when detection could not run or had no matching language.
    Fallback,
}

impl LanguageSource {
    /// Canonical string representation stored in SQLite.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::Model => "model",
            Self::Detected => "detected",
            Self::Fallback => "fallback",
        }
    }

    /// Parses a stored SQLite value back into a [`LanguageSource`].
    #[must_use]
    pub fn parse(stored: &str) -> Option<Self> {
        match stored {
            "selected" => Some(Self::Selected),
            "model" => Some(Self::Model),
            "detected" => Some(Self::Detected),
            "fallback" => Some(Self::Fallback),
            _ => None,
        }
    }
}

/// Resolved language choice for one transcription run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageDecision {
    /// Concrete model language code, or `None` to let the model auto-detect.
    pub language: Option<String>,
    pub source: LanguageSource,
}

impl LanguageDecision {
    /// Unknown/unreported model decision.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            language: None,
            source: LanguageSource::Model,
        }
    }

    /// Returns the concrete code or `"auto"`.
    #[must_use]
    pub fn intent(&self) -> &str {
        self.language.as_deref().unwrap_or("auto")
    }
}

/// Model language metadata fed into [`LanguagePolicy::resolve`].
#[derive(Clone, Copy, Debug)]
pub struct ModelLanguageProfile<'a> {
    /// Model's own supported language codes; empty if language-agnostic/unknown.
    pub languages: &'a [String],
    /// Whether the model supports native audio language detection.
    pub detects: bool,
    /// Whether the run is live-streaming (external detector does not run mid-stream).
    pub streaming: bool,
}

/// What a [`LanguagePolicy::Detect`] falls back to when the detector cannot decide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectFallback {
    FirstLanguage,
    Native,
}

/// Normalizes CJK region tags (`zh-Hans`/`zh-Hant` -> `zh`) for engine calls.
fn normalize_cjk_language(code: &str) -> &str {
    match code {
        "zh-Hans" | "zh-Hant" => "zh",
        other => other,
    }
}

/// Decides a `transcribe-cpp` run's `(task, target_language)` from intent.
///
/// Mirrors `src-tauri/src/managers/transcription.rs::cpp_translation_task`:
/// `Task::Translate` requires an explicit `target_language = Some("en")` and
/// skips models without `supports_translate` as well as English source audio.
#[must_use]
pub fn cpp_translation_task(
    translate_to_english: bool,
    model_supports_translate: bool,
    source_language: Option<&str>,
) -> (Task, Option<String>) {
    let translate_to_en =
        translate_to_english && model_supports_translate && source_language != Some("en");
    if translate_to_en {
        (Task::Translate, Some("en".to_owned()))
    } else {
        (Task::Transcribe, None)
    }
}

/// Filters `spoken_languages` into an allowlist compatible with the loaded
/// model (`Feature::LanguageAllowlist`). Returns empty when an explicit
/// `language` is already pinned, the model lacks allowlist support, or none of
/// the spoken languages match the model's vocabulary.
#[must_use]
pub fn spoken_language_allowlist(
    language: Option<&str>,
    spoken_languages: &[String],
    model_supports_allowlist: bool,
    model_languages: &[String],
) -> Vec<String> {
    if language.is_some() || spoken_languages.is_empty() || !model_supports_allowlist {
        return Vec::new();
    }
    let mut list: Vec<String> = Vec::with_capacity(spoken_languages.len());
    for code in spoken_languages {
        let code = normalize_cjk_language(code.trim());
        if code.is_empty() || code == "auto" {
            continue;
        }
        let identity = canonical_language_code(code);
        if !list
            .iter()
            .any(|known| canonical_language_code(known) == identity)
        {
            list.push(code.to_owned());
        }
    }
    let model_knows_one = list.iter().any(|code| {
        let identity = canonical_language_code(code);
        model_languages
            .iter()
            .any(|l| canonical_language_code(l) == identity)
    });
    if model_knows_one { list } else { Vec::new() }
}

/// Resolved `transcribe-cpp` task/language/allowlist parameters for one run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunLanguagePlan {
    pub task: Task,
    pub language: Option<String>,
    pub target_language: Option<String>,
    pub allowed_languages: Vec<String>,
}

/// Builds a safe [`RunLanguagePlan`] for both batch and streaming runs so
/// unsupported languages never trigger `UNSUPPORTED_LANGUAGE` and translation
/// always supplies `target_language = Some("en")`.
#[must_use]
pub fn plan_run_languages(
    translate_to_english: bool,
    requested_language: Option<&str>,
    model_languages: &[String],
    model_supports_translate: bool,
    spoken_languages: &[String],
    model_supports_allowlist: bool,
) -> RunLanguagePlan {
    let requested = requested_language
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
        .map(|s| normalize_cjk_language(s).to_owned());
    let language = requested.filter(|lang| model_languages.iter().any(|l| l == lang));
    let (task, target_language) = cpp_translation_task(
        translate_to_english,
        model_supports_translate,
        language.as_deref(),
    );
    let allowed_languages = spoken_language_allowlist(
        language.as_deref(),
        spoken_languages,
        model_supports_allowlist,
        model_languages,
    );
    RunLanguagePlan {
        task,
        language,
        target_language,
        allowed_languages,
    }
}

/// Pure language execution plan decided before inference begins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LanguagePolicy {
    /// Run with one fixed model code; no external detection.
    Fixed {
        language: String,
        source: LanguageSource,
    },
    /// Defer language detection to the ASR model itself.
    Native,
    /// Score audio with VoxLingua107 over `allowed` labels and map back to
    /// `languages` (model codes in user preference order).
    Detect {
        languages: Vec<String>,
        allowed: Vec<String>,
        fallback: DetectFallback,
    },
}

/// UI-facing language picker state derived directly from [`LanguagePolicy`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LanguageStatus {
    Selected {
        language: String,
    },
    Auto,
    DetectorMissing {
        fallback: String,
    },
    AutoUnavailable {
        language: String,
        reason: AutoUnavailableReason,
    },
}

/// Why automatic language detection is unavailable for the active model/settings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AutoUnavailableReason {
    OneLanguage,
    Undetectable { languages: Vec<String> },
    NoMatch,
}

/// Ranked result returned by a language identification run.
#[derive(Clone, Debug, PartialEq)]
pub struct Identified {
    pub candidates: Vec<(String, f32)>,
    pub allowed_mass: f32,
    pub elapsed: Duration,
}

/// Error returned by an identification callback inside [`LanguagePolicy::decide`].
#[derive(Debug)]
pub enum IdentifyError {
    Missing,
    Failed(FsError),
}

// ---------------------------------------------------------------------------
// Pure language-code normalization helpers
// ---------------------------------------------------------------------------

fn recognition_language(language: &str) -> &str {
    match language {
        "zh-Hans" | "zh-Hant" => "zh",
        other => other,
    }
}

fn base_language(language: &str) -> &str {
    language.split(['-', '_']).next().unwrap_or(language)
}

/// Maps equivalent legacy/regional ISO codes to one canonical base code for
/// comparison (`nb` -> `no`, `fil` -> `tl`, `iw` -> `he`, `jw` -> `jv`).
#[must_use]
pub fn canonical_language_code(language: &str) -> &str {
    match base_language(language) {
        "nb" => "no",
        "fil" => "tl",
        "iw" => "he",
        "jw" => "jv",
        base => base,
    }
}

/// Finds the model's own language code matching `language`, preferring an exact
/// base-subtag match before falling back to [`canonical_language_code`].
#[must_use]
pub fn supported_code<'a>(language: &str, supported_languages: &'a [String]) -> Option<&'a String> {
    supported_languages
        .iter()
        .find(|code| base_language(code).eq_ignore_ascii_case(base_language(language)))
        .or_else(|| {
            let want = canonical_language_code(language).to_ascii_lowercase();
            supported_languages
                .iter()
                .find(|code| canonical_language_code(code).to_ascii_lowercase() == want)
        })
}

/// Fallback language when no detector can run: the user's single spoken
/// language if supported, else English, else the model's first language.
#[must_use]
pub fn fallback_language(preferred: &[String], supported_languages: &[String]) -> String {
    if let [only] = preferred
        && let Some(code) = supported_code(only, supported_languages)
    {
        return code.clone();
    }
    if let Some(en) = supported_languages
        .iter()
        .find(|language| base_language(language).eq_ignore_ascii_case("en"))
    {
        return en.clone();
    }
    supported_languages
        .first()
        .map(|language| recognition_language(language).to_owned())
        .unwrap_or_else(|| "auto".to_owned())
}

/// Maps a language code to its VoxLingua107 label (e.g. `he` -> `iw`).
#[must_use]
pub fn detector_label(labels: &[&str], language: &str) -> Option<String> {
    let identity = canonical_language_code(&language.to_ascii_lowercase()).to_owned();
    labels
        .iter()
        .find(|label| canonical_language_code(&label.to_ascii_lowercase()) == identity)
        .map(|label| (*label).to_owned())
}

/// Spoken languages supported by the model, in preference order, deduplicated
/// by canonical language identity.
#[must_use]
pub fn compatible_preferences(languages: &[String], preferred: &[String]) -> Vec<String> {
    let mut compatible = Vec::new();
    for preference in preferred {
        if let Some(code) = supported_code(preference, languages) {
            let identity = canonical_language_code(code).to_ascii_lowercase();
            if !compatible
                .iter()
                .any(|c: &String| canonical_language_code(c).to_ascii_lowercase() == identity)
            {
                compatible.push(code.clone());
            }
        }
    }
    compatible
}

fn is_multilingual(languages: &[String]) -> bool {
    let Some(first) = languages.first() else {
        return false;
    };
    let first_canon = canonical_language_code(first).to_ascii_lowercase();
    languages
        .iter()
        .skip(1)
        .any(|l| canonical_language_code(l).to_ascii_lowercase() != first_canon)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AutoLanguage {
    Native,
    Single(String),
    Detect {
        languages: Vec<String>,
        allowed: Vec<String>,
    },
    Undetectable {
        compatible: Vec<String>,
        undetectable: Vec<String>,
    },
    NoMatch,
}

fn auto_language(
    model: &ModelLanguageProfile<'_>,
    preferred: &[String],
    labels: &[&str],
) -> AutoLanguage {
    if model.detects {
        return AutoLanguage::Native;
    }
    if !is_multilingual(model.languages) {
        return AutoLanguage::Single(fallback_language(preferred, model.languages));
    }
    let compatible = compatible_preferences(model.languages, preferred);
    let allowed: Vec<Option<String>> = compatible
        .iter()
        .map(|language| detector_label(labels, language))
        .collect();
    match compatible.len() {
        0 => AutoLanguage::NoMatch,
        1 => AutoLanguage::Single(compatible[0].clone()),
        _ if allowed.iter().any(Option::is_none) => AutoLanguage::Undetectable {
            undetectable: compatible
                .iter()
                .zip(&allowed)
                .filter(|(_, label)| label.is_none())
                .map(|(language, _)| language.clone())
                .collect(),
            compatible,
        },
        _ => AutoLanguage::Detect {
            languages: compatible,
            allowed: allowed.into_iter().flatten().collect(),
        },
    }
}

impl LanguagePolicy {
    /// Computes the pure [`LanguagePolicy`] for a transcription run.
    #[must_use]
    pub fn resolve(
        intent: &str,
        preferred: &[String],
        model: &ModelLanguageProfile<'_>,
        mode: LanguageDetectionMode,
        labels: &[&str],
    ) -> Self {
        if model.languages.is_empty() {
            return match intent {
                "auto" => Self::Native,
                language => Self::Fixed {
                    language: language.to_owned(),
                    source: LanguageSource::Selected,
                },
            };
        }
        if intent != "auto"
            && let Some(code) = supported_code(intent, model.languages)
        {
            return Self::Fixed {
                language: code.clone(),
                source: LanguageSource::Selected,
            };
        }

        match auto_language(model, preferred, labels) {
            AutoLanguage::Native => {
                if mode == LanguageDetectionMode::Always && !model.streaming {
                    let unrestricted = ModelLanguageProfile {
                        detects: false,
                        ..*model
                    };
                    match auto_language(&unrestricted, preferred, labels) {
                        AutoLanguage::Detect { languages, allowed } => {
                            return Self::Detect {
                                languages,
                                allowed,
                                fallback: DetectFallback::Native,
                            };
                        }
                        AutoLanguage::Single(language) => {
                            return Self::Fixed {
                                language,
                                source: LanguageSource::Selected,
                            };
                        }
                        _ => {}
                    }
                }
                Self::Native
            }
            AutoLanguage::Single(language) => Self::Fixed {
                source: if is_multilingual(model.languages) {
                    LanguageSource::Selected
                } else {
                    LanguageSource::Model
                },
                language,
            },
            AutoLanguage::Detect { languages, allowed } => Self::Detect {
                languages,
                allowed,
                fallback: DetectFallback::FirstLanguage,
            },
            AutoLanguage::Undetectable { compatible, .. } => Self::Fixed {
                language: compatible[0].clone(),
                source: LanguageSource::Fallback,
            },
            AutoLanguage::NoMatch => Self::Fixed {
                language: fallback_language(preferred, model.languages),
                source: LanguageSource::Fallback,
            },
        }
    }

    /// Derives the UI-facing [`LanguageStatus`] from the exact same policy.
    #[must_use]
    pub fn status(
        intent: &str,
        preferred: &[String],
        model: &ModelLanguageProfile<'_>,
        mode: LanguageDetectionMode,
        labels: &[&str],
        detector_ready: bool,
    ) -> LanguageStatus {
        let explicit = intent != "auto"
            && (model.languages.is_empty() || supported_code(intent, model.languages).is_some());
        match Self::resolve(intent, preferred, model, mode, labels) {
            Self::Native => LanguageStatus::Auto,
            Self::Detect {
                languages,
                fallback: DetectFallback::FirstLanguage,
                ..
            } if !detector_ready => LanguageStatus::DetectorMissing {
                fallback: languages[0].clone(),
            },
            Self::Detect { .. } => LanguageStatus::Auto,
            Self::Fixed { language, .. } if explicit => LanguageStatus::Selected { language },
            Self::Fixed { language, .. } => LanguageStatus::AutoUnavailable {
                reason: match auto_language(model, preferred, labels) {
                    AutoLanguage::Undetectable { undetectable, .. } => {
                        AutoUnavailableReason::Undetectable {
                            languages: undetectable,
                        }
                    }
                    AutoLanguage::NoMatch => AutoUnavailableReason::NoMatch,
                    _ => AutoUnavailableReason::OneLanguage,
                },
                language,
            },
        }
    }

    /// Whether this policy requires running the external language detector.
    #[must_use]
    pub fn detects(&self) -> bool {
        matches!(self, Self::Detect { .. })
    }

    /// Executes the policy against optional gated `speech` using `identify`,
    /// never failing a transcription (falls back cleanly when audio is too
    /// short, detector is missing, or inference fails).
    pub fn decide(
        &self,
        speech: Option<&[f32]>,
        identify: impl FnOnce(&[f32], &[String]) -> std::result::Result<Identified, IdentifyError>,
    ) -> LanguageDecision {
        let (languages, allowed, fallback) = match self {
            Self::Fixed { language, source } => {
                return LanguageDecision {
                    language: Some(language.clone()),
                    source: *source,
                };
            }
            Self::Native => {
                return LanguageDecision {
                    language: None,
                    source: LanguageSource::Model,
                };
            }
            Self::Detect {
                languages,
                allowed,
                fallback,
            } => (languages, allowed, *fallback),
        };

        let fallback_decision = LanguageDecision {
            language: match fallback {
                DetectFallback::FirstLanguage => languages.first().cloned(),
                DetectFallback::Native => None,
            },
            source: LanguageSource::Fallback,
        };

        let Some(speech) = speech else {
            info!("Language detection skipped: detector not available; using fallback");
            return fallback_decision;
        };
        if speech.len() < MIN_SPEECH_SAMPLES {
            info!(
                "Language detection skipped: {:.2} s of speech is under 0.5 s minimum; using fallback",
                speech.len() as f32 / 16_000.0
            );
            return fallback_decision;
        }

        let identified = match identify(speech, allowed) {
            Ok(identified) => identified,
            Err(IdentifyError::Missing) => {
                info!("Language detection skipped: detector model missing; using fallback");
                return fallback_decision;
            }
            Err(IdentifyError::Failed(err)) => {
                warn!("Language detection failed ({err}); using fallback");
                return fallback_decision;
            }
        };

        let top = identified.candidates.first();
        let language = top
            .filter(|(_, p)| p.is_finite())
            .and_then(|(label, _)| allowed.iter().position(|a| a == label))
            .and_then(|idx| languages.get(idx))
            .cloned();

        let uncertain = matches!(
            (top, identified.candidates.get(1)),
            (Some((_, first)), Some((_, second))) if *first < UNSURE_RATIO * second
        );
        info!(
            "Language detection: picked={} allowed_mass={:.1}%{} ({} ms)",
            language.as_deref().unwrap_or("none"),
            identified.allowed_mass * 100.0,
            if uncertain { " (uncertain)" } else { "" },
            identified.elapsed.as_millis()
        );

        match language {
            Some(language) => LanguageDecision {
                language: Some(language),
                source: LanguageSource::Detected,
            },
            None => fallback_decision,
        }
    }
}

/// Extracts up to `max_samples` of voiced speech from `audio` using
/// [`EarshotVadGate`] so the language detector does not waste its window on
/// leading silence.
#[must_use]
pub fn speech_head(audio: &[f32], max_samples: usize) -> Vec<f32> {
    let mut gate = match EarshotVadGate::new(0.5, VAD_OFFLINE_HANGOVER_MS) {
        Ok(gate) => gate,
        Err(err) => {
            warn!("Language detection: Earshot gate unavailable: {err}");
            return Vec::new();
        }
    };
    let frame = crate::vad_denoise::VAD_FRAME_SAMPLES;
    let mut speech = Vec::with_capacity(max_samples.min(audio.len()));
    for chunk in audio.chunks_exact(frame) {
        if let Ok(out) = gate.feed_audio(chunk)
            && !out.audio.is_empty()
        {
            speech.extend_from_slice(out.audio);
            if speech.len() >= max_samples {
                break;
            }
        }
    }
    speech.truncate(max_samples);
    speech
}

/// Clamps `window_secs` to [`WINDOW_SECS`] and converts to 16 kHz sample count.
#[must_use]
pub fn window_samples(window_secs: u32) -> usize {
    let (min, max) = (*WINDOW_SECS.start(), *WINDOW_SECS.end());
    window_secs.clamp(min, max) as usize * 16_000
}

/// Verifies a downloaded VoxLingua107 detector file against [`DETECTOR`]'s
/// pinned SHA-256 digest.
pub fn verify_detector_sha256(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path).map_err(|err| {
        FsError::from_io(
            "engine.langid_open",
            format!("cannot open language detector {}", path.display()),
            err,
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let read = file.read(&mut buf).map_err(|err| {
            FsError::from_io(
                "engine.langid_read",
                format!("cannot read language detector {}", path.display()),
                err,
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(hex.eq_ignore_ascii_case(DETECTOR.sha256))
}

/// Cheap FNV-1a speech-window fingerprint used to share one detector run across
/// every Multi-STT slot of the same utterance.
fn fingerprint(speech: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ speech.len() as u64;
    for sample in speech.iter().step_by(61) {
        hash ^= u64::from(sample.to_bits());
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

struct LoadedDetector {
    path: PathBuf,
    session: LangIdSession,
    last: Option<(u64, Vec<String>, Identified)>,
}

impl LoadedDetector {
    fn open(path: &Path) -> Result<Self> {
        let started = Instant::now();
        let model = Model::load_with(
            path,
            &ModelOptions {
                backend: Backend::Cpu,
                device: None,
                ..Default::default()
            },
        )
        .map_err(|err| {
            FsError::new(
                "engine.langid_load",
                format!("failed to load language detector {}: {err}", path.display()),
            )
        })?;
        let session = model.langid_session().map_err(|err| {
            FsError::new(
                "engine.langid_role",
                format!("model {} is not a LANGID detector: {err}", path.display()),
            )
        })?;
        info!(
            "Loaded VoxLingua107 detector {} on CPU in {} ms",
            path.file_name().unwrap_or_default().to_string_lossy(),
            started.elapsed().as_millis()
        );
        Ok(Self {
            path: path.to_path_buf(),
            session,
            last: None,
        })
    }
}

/// In-process VoxLingua107 ECAPA CPU detector with per-utterance caching across
/// Multi-STT slots and non-blocking unload.
#[derive(Default)]
pub struct LangIdDetector {
    loaded: Mutex<Option<LoadedDetector>>,
    unload_requested: AtomicBool,
}

impl std::fmt::Debug for LangIdDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LangIdDetector")
            .field(
                "unload_requested",
                &self.unload_requested.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl LangIdDetector {
    /// Creates an idle detector; the GGUF model is loaded lazily on CPU on the
    /// first [`Self::identify`] call.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ranks `allowed` detector labels for 16 kHz mono `speech`. Results for
    /// identical `(speech_fingerprint, allowed)` queries are served from cache
    /// so Multi-STT slots share a single detector pass.
    pub fn identify(&self, path: &Path, speech: &[f32], allowed: &[String]) -> Result<Identified> {
        let result = self.run(path, speech, allowed);
        if self.unload_requested.load(Ordering::SeqCst) {
            self.unload();
        }
        result
    }

    fn run(&self, path: &Path, speech: &[f32], allowed: &[String]) -> Result<Identified> {
        let mut guard = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.as_ref().is_some_and(|l| l.path != path) {
            *guard = None;
        }
        let loaded = match &mut *guard {
            Some(loaded) => loaded,
            slot @ None => slot.insert(LoadedDetector::open(path)?),
        };
        let key = fingerprint(speech);
        if let Some((last_key, last_allowed, identified)) = &loaded.last
            && *last_key == key
            && last_allowed == allowed
        {
            return Ok(Identified {
                elapsed: Duration::ZERO,
                ..identified.clone()
            });
        }
        let started = Instant::now();
        let result = loaded
            .session
            .run(
                speech,
                &LangIdOptions {
                    allowed: Some(allowed.to_vec()),
                },
            )
            .map_err(|err| {
                FsError::new(
                    "engine.langid_run",
                    format!("language detection failed: {err}"),
                )
            })?;
        let identified = Identified {
            candidates: result
                .candidates
                .into_iter()
                .map(|c| (c.code, c.p))
                .collect(),
            allowed_mass: result.allowed_mass,
            elapsed: started.elapsed(),
        };
        loaded.last = Some((key, allowed.to_vec(), identified.clone()));
        Ok(identified)
    }

    /// Requests unload without blocking; if an identification is in flight,
    /// that call drops the detector immediately upon completion.
    pub fn unload(&self) {
        self.unload_requested.store(true, Ordering::SeqCst);
        let mut guard = match self.loaded.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        self.unload_requested.store(false, Ordering::SeqCst);
        if guard.take().is_some() {
            debug!("VoxLingua107 language detector unloaded");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(list: &str) -> Vec<String> {
        list.split_whitespace().map(str::to_owned).collect()
    }

    const SAMPLE_LABELS: &[&str] = &["de", "en", "es", "fr", "iw", "ja", "zh"];

    #[test]
    fn policy_resolves_fixed_native_and_detect_plans() {
        let canary_langs = codes("en he fr yue");
        let canary = ModelLanguageProfile {
            languages: &canary_langs,
            detects: false,
            streaming: false,
        };

        // Explicit language supported by the model always wins.
        assert_eq!(
            LanguagePolicy::resolve(
                "fr",
                &codes("he en"),
                &canary,
                LanguageDetectionMode::Always,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Fixed {
                language: "fr".to_owned(),
                source: LanguageSource::Selected,
            }
        );

        // Two supported spoken languages -> external Detect with legacy Hebrew mapping (`he` -> `iw`).
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("he ja en"),
                &canary,
                LanguageDetectionMode::WhenNeeded,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Detect {
                languages: codes("he en"),
                allowed: codes("iw en"),
                fallback: DetectFallback::FirstLanguage,
            }
        );

        // Only one spoken language supported -> Fixed Selected without detector.
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("ja fr"),
                &canary,
                LanguageDetectionMode::WhenNeeded,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Fixed {
                language: "fr".to_owned(),
                source: LanguageSource::Selected,
            }
        );

        // Undetectable spoken language (`yue` not in labels) -> Fallback to first compatible.
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("yue en"),
                &canary,
                LanguageDetectionMode::WhenNeeded,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Fixed {
                language: "yue".to_owned(),
                source: LanguageSource::Fallback,
            }
        );

        // Native detection kept unless Always + offline.
        let whisper_langs = codes("en de");
        let whisper_offline = ModelLanguageProfile {
            languages: &whisper_langs,
            detects: true,
            streaming: false,
        };
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("en de"),
                &whisper_offline,
                LanguageDetectionMode::WhenNeeded,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Native
        );
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("en de"),
                &whisper_offline,
                LanguageDetectionMode::Always,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Detect {
                languages: codes("en de"),
                allowed: codes("en de"),
                fallback: DetectFallback::Native,
            }
        );
        let whisper_streaming = ModelLanguageProfile {
            languages: &whisper_langs,
            detects: true,
            streaming: true,
        };
        assert_eq!(
            LanguagePolicy::resolve(
                "auto",
                &codes("en de"),
                &whisper_streaming,
                LanguageDetectionMode::Always,
                SAMPLE_LABELS,
            ),
            LanguagePolicy::Native
        );
    }

    #[test]
    fn policy_decide_maps_detector_label_and_falls_back_gracefully() {
        let speech = vec![0.1f32; 16_000];
        let policy = LanguagePolicy::Detect {
            languages: codes("he en"),
            allowed: codes("iw en"),
            fallback: DetectFallback::FirstLanguage,
        };
        let picked = policy.decide(Some(&speech), |_, allowed| {
            assert_eq!(allowed, codes("iw en"));
            Ok(Identified {
                candidates: vec![("iw".to_owned(), 0.92), ("en".to_owned(), 0.08)],
                allowed_mass: 0.95,
                elapsed: Duration::from_millis(12),
            })
        });
        assert_eq!(
            picked,
            LanguageDecision {
                language: Some("he".to_owned()),
                source: LanguageSource::Detected,
            }
        );

        // Too-short speech falls back without invoking the detector.
        let short = &speech[..MIN_SPEECH_SAMPLES - 1];
        let fallback = policy.decide(Some(short), |_, _| {
            panic!("detector must not run on speech shorter than 0.5 s")
        });
        assert_eq!(
            fallback,
            LanguageDecision {
                language: Some("he".to_owned()),
                source: LanguageSource::Fallback,
            }
        );

        // Missing detector falls back cleanly.
        let missing = policy.decide(Some(&speech), |_, _| Err(IdentifyError::Missing));
        assert_eq!(missing.source, LanguageSource::Fallback);
        assert_eq!(missing.language.as_deref(), Some("he"));
    }

    #[test]
    fn detector_labels_and_fingerprint_invariants_hold() {
        assert_eq!(DETECTOR_LABELS.len(), 107);
        for legacy in ["iw", "jw", "tl", "no", "zh", "en"] {
            assert!(DETECTOR_LABELS.contains(&legacy), "missing {legacy}");
        }
        assert_eq!(DETECTOR.sha256.len(), 64);

        let a = vec![0.1f32; 16_000];
        let mut b = a.clone();
        b[61 * 5] = 0.25;
        assert_eq!(fingerprint(&a), fingerprint(&a.clone()));
        assert_ne!(fingerprint(&a), fingerprint(&b));
        assert_ne!(fingerprint(&a), fingerprint(&a[..15_999]));
    }

    #[test]
    fn translation_and_language_filtering_match_engine_contract() {
        assert_eq!(
            cpp_translation_task(true, true, Some("fr")),
            (Task::Translate, Some("en".to_owned()))
        );
        // English source and non-translating models stay on Transcribe.
        assert_eq!(
            cpp_translation_task(true, true, Some("en")),
            (Task::Transcribe, None)
        );
        assert_eq!(
            cpp_translation_task(true, false, Some("fr")),
            (Task::Transcribe, None)
        );

        let model_langs = codes("en fr de");
        // Unsupported requested language drops to auto instead of erroring.
        let unsupported = plan_run_languages(
            true,
            Some("ja"),
            &model_langs,
            true,
            &codes("zh-Hans fr fr"),
            true,
        );
        assert_eq!(unsupported.language, None);
        assert_eq!(unsupported.task, Task::Translate);
        assert_eq!(unsupported.target_language.as_deref(), Some("en"));
        assert_eq!(unsupported.allowed_languages, codes("zh fr"));

        // Explicit supported language clears allowlist.
        let explicit =
            plan_run_languages(false, Some("en"), &model_langs, true, &codes("en fr"), true);
        assert_eq!(explicit.language.as_deref(), Some("en"));
        assert!(explicit.allowed_languages.is_empty());

        // Disjoint spoken languages yield an empty allowlist.
        assert!(spoken_language_allowlist(None, &codes("ja ko"), true, &model_langs).is_empty());
    }
}
