use super::model_capabilities::{
    CapabilityProbe, CapabilityProber, Compatibility, GgufHeaderProber,
};
use crate::settings::{get_settings, write_settings};
use anyhow::Result;
use log::{debug, error, info, warn};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tauri_specta::Event;
use tokio_util::sync::CancellationToken;

mod download;

use download::HttpDownloadOutcome;

/// Where a model comes from and how the app obtains it — the routing discriminant
/// for downloading and on-disk resolution.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub enum ModelSource {
    /// Direct HTTP download from a URL (the legacy .bin table's own hosting).
    Url {
        url: String,
        /// Expected SHA-256 for integrity verification; `None` skips it.
        sha256: Option<String>,
    },
    /// A file inside a Hugging Face Hub repo, downloaded straight into the app's
    /// own models folder under its real name (`models/<model id>`, see
    /// [`local_model_path`]). The file within the repo is
    /// [`ModelInfo::filename`].
    HuggingFace { repo_id: String, revision: String },
    /// Already present on disk — a user-provided custom model. Nothing to
    /// download.
    Local,
}

/// Which transcribe-cpp stream extension a catalog streaming model exposes for
/// low-latency tuning. `None` means the model has no configurable latency
/// extension (non-streaming models).
///
/// The first three variants are *preset* families: their extension takes a
/// coarse operating point (`Fastest`/`Fast`/`Balanced`) and the module
/// `native_streaming_latency` owns the mapping. `R2T2ChunkMs` is deliberately
/// different — see its own doc comment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum NativeStreamingLatencyKind {
    ParakeetBuffered,
    #[serde(rename = "nemotron_3_5_cache_aware")]
    Nemotron35CacheAware,
    NemotronSpeechCacheAware,
    /// Confucius4-R2T2: a `qwen3_asr`-architecture model whose native streaming
    /// chunk size is a continuous millisecond value in 80..=2000, NOT a preset.
    ///
    /// This is the one family whose latency control is a free integer, so it
    /// does not participate in `NativeStreamingLatencyPreset` at all — the
    /// chosen value lives in `AppSettings::native_streaming_chunk_ms` keyed by
    /// model id, and the resolver passes it through verbatim. Deliberately not
    /// called something like `Qwen3AsrStreaming`: R2T2 shares an architecture
    /// string with the offline-only Qwen3-ASR model, so inferring a streaming
    /// extension from the architecture would advertise a latency picker for a
    /// model that cannot stream. The id-hint match in
    /// [`native_streaming_latency_kind`] keys on the R2T2 package name instead.
    #[serde(rename = "r2t2_chunk_ms")]
    R2T2ChunkMs,
}

/// Infer the stream-extension family from a model id hint. Matches on the HF
/// repo slug so it works for both catalog seeds and on-disk discoveries.
pub fn native_streaming_latency_kind(hint: &str) -> Option<NativeStreamingLatencyKind> {
    let hint = hint.to_ascii_lowercase();
    if hint.contains("confucius4-r2t2") || hint.contains("r2t2-") {
        Some(NativeStreamingLatencyKind::R2T2ChunkMs)
    } else if hint.contains("parakeet-unified") || hint.contains("nemotron-labs-unified-asr") {
        Some(NativeStreamingLatencyKind::ParakeetBuffered)
    } else if hint.contains("nemotron-3.5-asr-streaming") {
        Some(NativeStreamingLatencyKind::Nemotron35CacheAware)
    } else if hint.contains("nemotron-speech-streaming") {
        Some(NativeStreamingLatencyKind::NemotronSpeechCacheAware)
    } else {
        None
    }
}

/// Whether the engine runs this model on the CPU only and refuses to load it
/// on a GPU. Matches on the id like [`native_streaming_latency_kind`], and
/// `runsOnCpuOnly` in `src/lib/modelId.ts` is its mirror.
pub fn runs_on_cpu_only(model_id: &str) -> bool {
    model_id.to_ascii_lowercase().contains("tinyasr")
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub filename: String,
    pub source: ModelSource,
    pub size_mb: u32,
    pub is_downloaded: bool,
    pub is_downloading: bool,
    #[specta(type = f64)]
    pub partial_size: u64,
    pub accuracy_score: f32,        // 0.0 to 1.0, higher is more accurate
    pub speed_score: f32,           // 0.0 to 1.0, higher is faster
    pub supports_translation: bool, // Whether the model supports translating to English
    pub is_recommended: bool,       // Whether this is the recommended model for new users
    pub supported_languages: Vec<String>, // Languages this model can transcribe
    pub supports_language_selection: bool, // Whether the user can explicitly pick a language
    pub is_custom: bool,            // Whether this is a user-provided custom model
    pub supports_streaming: bool, // Whether this model supports live streaming preview (transcribe-cpp)
    pub supports_language_detection: bool, // Whether the model can auto-detect language (gates the "Auto" option)
    /// Which native streaming latency extension the model supports (if any).
    /// Populated for catalog streaming models; `None` for legacy/custom.
    #[serde(default)]
    pub native_streaming_latency_kind: Option<NativeStreamingLatencyKind>,
}

const CHINESE_LANGUAGE_CODE: &str = "zh";

fn recognition_language(language: &str) -> &str {
    match language {
        "zh-Hans" | "zh-Hant" => CHINESE_LANGUAGE_CODE,
        other => other,
    }
}

/// A tag's primary language subtag, with any BCP-47 region/script suffix
/// dropped (`en-US` → `en`, `zh-Hant` → `zh`).
fn base_language(language: &str) -> &str {
    language.split(&['-', '_'][..]).next().unwrap_or(language)
}

/// The stable user intent used to compare language codes across model
/// families. Norwegian Bokmål (`nb`) maps to Norwegian (`no`), while Nynorsk
/// (`nn`) remains distinct; Filipino (`fil`) maps to Tagalog (`tl`); the
/// legacy ISO 639 codes the language detector and Whisper still use map to
/// the current ones (`iw` → `he`, `jw` → `jv`). This is only for matching:
/// callers must return/pass the model's original code.
pub(crate) fn canonical_language_code(language: &str) -> &str {
    match base_language(language) {
        "nb" => "no",
        "fil" => "tl",
        "iw" => "he",
        "jw" => "jv",
        base => base,
    }
}

/// The model's own code for `language`, if it hears it. The same base first
/// (with both `no` and `nb` listed, an explicit `nb` must pick `nb`), then
/// an equivalent code ([`canonical_language_code`]).
pub(crate) fn supported_code<'a>(
    language: &str,
    supported_languages: &'a [String],
) -> Option<&'a String> {
    supported_languages
        .iter()
        .find(|code| base_language(code) == base_language(language))
        .or_else(|| {
            supported_languages
                .iter()
                .find(|code| canonical_language_code(code) == canonical_language_code(language))
        })
}

/// The language a run falls back to when it has to pick one without
/// detecting: the user's one spoken language if the model hears it, else
/// English, else the model's first.
pub(crate) fn fallback_language(preferred: &[String], supported_languages: &[String]) -> String {
    if let [only] = preferred
        && let Some(code) = supported_code(only, supported_languages)
    {
        return code.clone();
    }
    if let Some(en) = supported_languages
        .iter()
        .find(|language| base_language(language) == "en")
    {
        return en.clone();
    }
    supported_languages
        .first()
        .map(|language| recognition_language(language).to_string())
        .unwrap_or_else(|| "auto".to_string())
}

fn canonicalize_supported_languages(languages: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut canonical = Vec::with_capacity(languages.len());

    for language in languages {
        let language = recognition_language(&language).to_string();
        if seen.insert(language.clone()) {
            canonical.push(language);
        }
    }

    canonical
}

/// One downloadable quantization of a model. Mirrors a `files[]` entry in
/// `catalog.json`, so it deserializes straight from the catalog.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantFile {
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
    /// Content sha256 — the trust anchor for downloads from any source (HF or
    /// mirror). `None` only for catalogs predating the field.
    #[serde(default)]
    pub sha256: Option<String>,
    /// HF repo hosting this one file when it is not the model's own repo (a
    /// quant published elsewhere, e.g. R2T2's Q4_K_M). The registry id still
    /// uses the model's repo so the file stays a sibling quant; only
    /// acquisition and the cache lookup go to this repo.
    #[serde(default)]
    pub repo: Option<String>,
    /// Pinned revision of [`Self::repo`]; required whenever `repo` is set.
    #[serde(default)]
    pub revision: Option<String>,
    /// Where to download a file that is not on Hugging Face (TinyASR's, on a
    /// GitHub release). Its model keeps a `<publisher>/<repo>` id like any
    /// other, so everything but the download treats it the same.
    #[serde(default)]
    pub url: Option<String>,
}

impl QuantFile {
    /// Where this file is fetched from: its own repo when it has one, else
    /// the model's `source`.
    pub fn source(&self, model_source: &ModelSource) -> ModelSource {
        match (&self.repo, &self.revision) {
            (Some(repo_id), Some(revision)) => ModelSource::HuggingFace {
                repo_id: repo_id.clone(),
                revision: revision.clone(),
            },
            _ => model_source.clone(),
        }
    }
}

/// Pick the default quant among `files`: the one whose `quant` matches
/// `default_quant`, else the first file. The single source of the "which file do
/// we surface" rule — shared by [`ModelDescriptor::default_file`] and the
/// catalog's id construction so the two can never drift.
pub(crate) fn default_quant_file<'a>(
    files: &'a [QuantFile],
    default_quant: Option<&str>,
) -> Option<&'a QuantFile> {
    files
        .iter()
        .find(|f| Some(f.quant.as_str()) == default_quant)
        .or_else(|| files.first())
}

/// Live, on-disk status — the half of [`ModelInfo`] that isn't part of the
/// static spec. Kept separate so a descriptor stays purely descriptive and
/// status can be recomputed without rebuilding it.
#[derive(Debug, Clone, Default)]
pub struct DiskStatus {
    pub is_downloaded: bool,
    pub is_downloading: bool,
    pub partial_size: u64,
}

/// The spec of a bundled catalog model: everything in `catalog.json` normalised
/// into one shape, rendered into the frontend-facing [`ModelInfo`] via
/// [`ModelDescriptor::to_model_info`] by combining it with a [`DiskStatus`].
/// (The catalog is the only producer that routes through this; the legacy table
/// and on-disk scans build `ModelInfo` directly.)
#[derive(Debug, Clone)]
pub struct ModelDescriptor {
    pub id: String,
    pub source: ModelSource,
    pub name: String,
    pub description: String,
    pub caps: CapabilityProbe,
    pub files: Vec<QuantFile>,
    pub default_quant: Option<String>,
    pub speed_score: f32,
    pub accuracy_score: f32,
    /// Editorial sort priority across the whole catalog (lower = higher). Drives
    /// list ordering; independent of `recommended`.
    pub recommended_rank: Option<u32>,
    /// Whether this is part of the small curated set shown to new users in
    /// onboarding (and badged "Recommended"). A model can be ranked for ordering
    /// without being in this set.
    pub recommended: bool,
}

impl ModelDescriptor {
    /// The quant we surface for download/size: the declared default, else the
    /// first file.
    fn default_file(&self) -> Option<&QuantFile> {
        default_quant_file(&self.files, self.default_quant.as_deref())
    }

    /// Render the frontend-facing [`ModelInfo`] by combining this spec with live
    /// disk `status`.
    pub fn to_model_info(&self, status: &DiskStatus) -> ModelInfo {
        self.render_model_info(self.default_file(), status)
    }

    /// [`ModelInfo`] for one specific quant `file` of this catalog model — how
    /// alternate-quant files found on disk surface with full catalog metadata
    /// instead of as anonymous customs. The default quant keeps the plain
    /// catalog name; any other quant appends it ("Name (Q4_K_M)") so two
    /// quants of one model stay tellable apart, and only the default carries
    /// the Recommended badge. Identity stays `"{repo_id}/{filename}"`, so the
    /// default quant renders identically to the seeded entry.
    pub fn to_model_info_for_file(&self, file: &QuantFile, status: &DiskStatus) -> ModelInfo {
        self.render_model_info(Some(file), status)
    }

    fn render_model_info(&self, file: Option<&QuantFile>, status: &DiskStatus) -> ModelInfo {
        let is_default = match (file, self.default_file()) {
            (Some(f), Some(d)) => f.filename == d.filename,
            _ => true,
        };
        let id = match (&self.source, file) {
            (ModelSource::HuggingFace { repo_id, .. }, Some(f)) => {
                format!("{}/{}", repo_id, f.filename)
            }
            _ => self.id.clone(),
        };
        let name = if is_default {
            self.name.clone()
        } else {
            format!(
                "{} ({})",
                self.name,
                file.map(|f| f.quant.as_str()).unwrap_or("")
            )
        };
        let languages =
            canonicalize_supported_languages(self.caps.languages.clone().unwrap_or_default());
        ModelInfo {
            id,
            name,
            description: self.description.clone(),
            filename: file.map(|f| f.filename.clone()).unwrap_or_default(),
            source: file.map_or_else(|| self.source.clone(), |f| f.source(&self.source)),
            size_mb: file
                .map(|f| f.size_bytes.div_ceil(1024 * 1024) as u32)
                .unwrap_or(0),
            is_downloaded: status.is_downloaded,
            is_downloading: status.is_downloading,
            partial_size: status.partial_size,
            accuracy_score: self.accuracy_score,
            speed_score: self.speed_score,
            supports_translation: self.caps.supports_translation.unwrap_or(false),
            is_recommended: self.recommended && is_default,
            supports_language_selection: languages.len() > 1,
            supported_languages: languages,
            // Catalog models are always HF-sourced downloads, never user-dropped
            // custom files (those bypass the descriptor and set this directly).
            is_custom: false,
            supports_streaming: self.caps.supports_streaming.unwrap_or(false),
            supports_language_detection: self.caps.supports_language_detect.unwrap_or(false),
            native_streaming_latency_kind: native_streaming_latency_kind(&self.id),
        }
    }
}

/// Resolve the user's persisted language *intent* (`"auto"` or a language code)
/// into the language a given model will actually use.
///
/// The canonical coercion used on every transcription path: computed at the
/// point of use and **never written back** to settings, so the user's last
/// explicit intent survives switching to an incompatible model and back.
///
/// Matching is base-aware ([`base_language`]) and returns the model's own
/// *concrete* code, so a bare intent (`en`) resolves to the exact string the
/// engine's prompt table expects (`en-US`) for models that advertise full
/// BCP-47 locales. Chinese *script* intents (`zh-Hans`/`zh-Hant`) are the sole
/// exception: they pass through unchanged so the downstream Simplified /
/// Traditional output conversion still fires (the engine path collapses them to
/// a plain Chinese code separately).
pub fn effective_language(
    intent: &str,
    supported_languages: &[String],
    supports_language_detection: bool,
) -> String {
    if supported_languages.is_empty() {
        return intent.to_string();
    }

    if intent != "auto" {
        // Prefer the same base code before considering an equivalence alias. If
        // a future model advertises both `no` and `nb`, an explicit `nb` intent
        // must select `nb`, regardless of capability-list order.
        if let Some(code) = supported_code(intent, supported_languages) {
            if intent == "zh-Hans" || intent == "zh-Hant" {
                return intent.to_string();
            }
            return code.clone();
        }
    }

    if supports_language_detection {
        return "auto".to_string();
    }

    // Model can't auto-detect and the intent isn't usable: fall back to a
    // concrete language (prefer English) so we never hand the engine "auto".
    if let Some(en) = supported_languages
        .iter()
        .find(|language| base_language(language) == "en")
    {
        return en.clone();
    }
    recognition_language(&supported_languages[0]).to_string()
}

// The model lifecycle events, typed so `bindings.ts` carries their names and
// payloads (`events.modelDownloadComplete.listen(…)`) instead of each
// listener spelling both. Emitted as `app.emit(Event::NAME, payload)`: an id
// event's payload is the id itself, which is exactly what its one-field
// struct serializes to, so the wire format is the one the app always used.

/// A model finished downloading (`model-download-complete`); payload: its id.
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-download-complete")]
pub struct ModelDownloadComplete(pub String);

/// A download was cancelled (`model-download-cancelled`); payload: the id.
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-download-cancelled")]
pub struct ModelDownloadCancelled(pub String);

/// A download failed (`model-download-failed`).
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-download-failed")]
pub struct ModelDownloadFailed {
    pub model_id: String,
    pub error: String,
}

/// A downloaded file's checksum is being verified
/// (`model-verification-started`); payload: the id.
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-verification-started")]
pub struct ModelVerificationStarted(pub String);

/// The checksum verification finished (`model-verification-completed`).
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-verification-completed")]
pub struct ModelVerificationCompleted(pub String);

/// A model's files were deleted (`model-deleted`); payload: the id.
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-deleted")]
pub struct ModelDeleted(pub String);

/// The model list changed on disk (`models-updated`); no payload.
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "models-updated")]
pub struct ModelsUpdated;

/// Download progress of one model (`model-download-progress`).
#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
#[tauri_specta(event_name = "model-download-progress")]
pub struct DownloadProgress {
    pub model_id: String,
    // Byte counts stay u64 in Rust (catalog files exceed 4 GiB) and cross to
    // TypeScript as `number`; f64 represents them exactly up to 2^53.
    #[specta(type = f64)]
    pub downloaded: u64,
    #[specta(type = f64)]
    pub total: u64,
    pub percentage: f64,
}

/// Root of the shared Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`,
/// else `~/.cache/huggingface/hub`). Nothing is downloaded there any more:
/// the app only reads it to move the speech models earlier versions left there
/// into its own folder ([`adopt_hf_cache_models`]), and to use one that could
/// not be moved yet.
pub fn hf_cache_dir() -> PathBuf {
    if let Ok(cache) = std::env::var("HF_HUB_CACHE") {
        PathBuf::from(cache)
    } else if let Ok(home) = std::env::var("HF_HOME") {
        PathBuf::from(home).join("hub")
    } else if let Some(mut path) = dirs::home_dir() {
        path.push(".cache");
        path.push("huggingface");
        path.push("hub");
        path
    } else {
        PathBuf::from(".cache/huggingface/hub")
    }
}

/// Resolve a Hugging Face model file in the shared HF cache
/// ([`hf_cache_dir`]), if already present.
///
/// hf-hub resolves purely through `refs/<revision>`. Pinned downloads write
/// `refs/<commit-sha>`, but caches populated before pinning — or by other
/// tools, which download via `main` — only have `refs/main`, so lookup falls
/// back to it. Grandfathered `main` copies may predate the pin; per policy a
/// working local model is never invalidated by routine catalog regeneration.
fn hf_cached_path(repo_id: &str, revision: &str, filename: &str) -> Option<PathBuf> {
    hf_cached_path_among(&hf_cache_dirs(), repo_id, revision, filename)
}

/// The caches a model is looked up in: the active one ([`hf_cache_dir`]) and,
/// in portable mode, the one in use before portable mode redirected `HF_HOME`
/// (`portable::previous_hf_home`, or hf-hub's default when it was unset).
/// Downloads only ever write to the active cache.
fn hf_cache_dirs() -> Vec<PathBuf> {
    let active = hf_cache_dir();
    let mut dirs = vec![active.clone()];
    if crate::portable::is_portable() {
        let legacy = match crate::portable::previous_hf_home() {
            Some(home) => Some(home.join("hub")),
            None => {
                dirs::home_dir().map(|home| home.join(".cache").join("huggingface").join("hub"))
            }
        };
        if let Some(legacy) = legacy
            && legacy != active
        {
            dirs.push(legacy);
        }
    }
    dirs
}

/// [`hf_cached_path_in`] over several caches, first match wins.
fn hf_cached_path_among(
    cache_dirs: &[PathBuf],
    repo_id: &str,
    revision: &str,
    filename: &str,
) -> Option<PathBuf> {
    cache_dirs
        .iter()
        .find_map(|dir| hf_cached_path_in(dir, repo_id, revision, filename))
}

fn hf_cached_path_in(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    filename: &str,
) -> Option<PathBuf> {
    let repo_path = cache_dir.join(hf_repo_folder(repo_id));

    let resolve_commit = |rev: &str| -> Option<String> {
        if rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()) {
            Some(rev.to_string())
        } else {
            let ref_file = repo_path.join("refs").join(rev);
            fs::read_to_string(ref_file)
                .ok()
                .map(|s| s.trim().to_string())
        }
    };

    let check_snapshot = |commit: &str| -> Option<PathBuf> {
        let path = repo_path.join("snapshots").join(commit).join(filename);
        path.exists().then_some(path)
    };

    if let Some(commit) = resolve_commit(revision)
        && let Some(p) = check_snapshot(&commit)
    {
        return Some(p);
    }

    if revision != "main"
        && let Some(commit) = resolve_commit("main")
        && let Some(p) = check_snapshot(&commit)
    {
        return Some(p);
    }

    // Neither the pin nor `main` resolved through a ref. The policy the note
    // above states applies one step further out: a working local model is never
    // invalidated, and it must not be hidden either. Two shapes reach here — a
    // cache folder carrying no `refs/` at all (copied in by hand, or written by
    // a tool that does not create refs; the R2T2 package on this machine is that
    // shape), and a pin naming a commit this machine never downloaded while an
    // older snapshot of the same file sits right there. The filename is what the
    // caller actually asked for, so the last resort is to look for it by name.
    hf_snapshots_newest_first(&repo_path)
        .into_iter()
        .map(|snapshot| snapshot.join(filename))
        .find(|path| path.exists())
}

/// hf-hub's folder name for a model repo: `org/name` → `models--org--name`.
fn hf_repo_folder(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

/// Every cached copy of `filename` in `repo_id` across `cache_dirs`: the
/// file under each snapshot of the repo (the pin, `main`, an older pin and a
/// ref-less folder alike — [`hf_cached_path_in`] accepts each of them), with
/// dangling pointers included so a delete cleans those up too.
fn hf_cached_copies_in(cache_dirs: &[PathBuf], repo_id: &str, filename: &str) -> Vec<PathBuf> {
    cache_dirs
        .iter()
        .flat_map(|dir| hf_snapshots_newest_first(&dir.join(hf_repo_folder(repo_id))))
        .map(|snapshot| snapshot.join(filename))
        .filter(|path| path.is_file() || path.is_symlink())
        .collect()
}

/// The `models--org--name` dir a cached file lives in.
fn hf_repo_dir(cached_file: &Path) -> Option<PathBuf> {
    cached_file
        .ancestors()
        .find(|dir| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("models--"))
        })
        .map(Path::to_path_buf)
}

/// The blob a snapshot pointer owns, if it may be deleted along with it
/// (upstream `93c9ee0`): `None` for a plain file (on Windows hf-hub's symlink
/// fallback renames the blob into the snapshot, so the pointer is the data), a
/// dangling pointer (copies at other pins can share a blob that is already
/// gone), a target outside the repo's `blobs/`, and a blob another filename
/// still references.
fn unshared_blob(pointer: &Path, deleting: &HashSet<PathBuf>) -> std::io::Result<Option<PathBuf>> {
    let is_symlink = fs::symlink_metadata(pointer)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    let Some(repo_dir) = hf_repo_dir(pointer).filter(|_| is_symlink) else {
        return Ok(None);
    };
    let blob = match fs::canonicalize(pointer) {
        Ok(blob) => blob,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    // Only ever an HF blob, never an arbitrary symlink target.
    let blobs = fs::canonicalize(repo_dir.join("blobs"))?;
    if blob.parent() != Some(blobs.as_path())
        || blob_is_shared(&repo_dir.join("snapshots"), &blob, deleting)?
    {
        return Ok(None);
    }
    Ok(Some(blob))
}

/// Whether a pointer other than the ones being deleted resolves to `blob`,
/// subfolders included. A listing error is returned rather than guessing that
/// the blob is unshared.
fn blob_is_shared(dir: &Path, blob: &Path, deleting: &HashSet<PathBuf>) -> std::io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if deleting.contains(&path) {
            continue;
        }
        let kind = entry.file_type()?;
        if kind.is_dir() {
            if blob_is_shared(&path, blob, deleting)? {
                return Ok(true);
            }
        } else if kind.is_symlink() {
            match fs::canonicalize(&path) {
                Ok(target) if target == blob => return Ok(true),
                Ok(_) => {}
                // Another dangling pointer cannot be holding this blob.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(false)
}

/// `fs::remove_file`, where a file that is already gone counts as nothing
/// removed rather than an error (deleting stays idempotent), and a failure
/// names the file: a delete can stop partway through several copies.
fn remove_file_if_present(path: &Path) -> std::io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(std::io::Error::new(
            e.kind(),
            format!("couldn't remove {}: {}", path.display(), e),
        )),
    }
}

/// Where the app keeps a Hugging Face model: `<models dir>/<model id>`, that is
/// `models/<publisher>/<repo>/<file>` — the real filename, under folders that
/// say where it came from (a catalog quant hosted in another repo still sits
/// under its model's repo, like its id). `None` for an id that is not a plain
/// relative path (`..`, a drive, a root), which must never escape the folder.
pub(crate) fn local_model_path(models_dir: &Path, model_id: &str) -> Option<PathBuf> {
    let relative = Path::new(model_id);
    let plain = relative.components().count() >= 2
        && relative
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)));
    plain.then(|| models_dir.join(relative))
}

/// The resumable download beside `path`: `<file>.partial`.
fn partial_path_of(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".partial");
    path.with_file_name(name)
}

/// The complete local copy of a Hugging Face model: its own place
/// (`models/<id>`), else a file of the same name at the top of the models
/// folder (a mirror download from before that layout, or a manual drop-in).
fn local_hf_copy(models_dir: &Path, model_id: &str, filename: &str) -> Option<PathBuf> {
    local_model_path(models_dir, model_id)
        .filter(|path| path.is_file())
        .or_else(|| Some(models_dir.join(filename)).filter(|path| path.is_file()))
}

/// Move the speech models earlier versions downloaded into the shared Hugging
/// Face cache — hash-named blobs behind snapshot links — into the app's own
/// folder under their real names ([`local_model_path`]). Runs at startup
/// before the folder is scanned. Only a catalog file, or a GGUF that
/// transcribe-cpp recognises, is taken: the cache is shared with other tools
/// (LLMs, TTS, datasets), and everything else in it is left alone. A repo
/// folder is removed once no file is left in its snapshots.
///
/// A move is a rename, so it is instant on the same drive. A file that cannot
/// be renamed — on another drive, open in another program, or sharing its blob
/// with another file — stays where it is and keeps working from the cache;
/// the next start tries again. Returns how many files were moved.
fn adopt_hf_cache_models(models_dir: &Path) -> usize {
    hf_cache_dirs()
        .iter()
        .map(|cache_dir| adopt_hf_cache_models_from(cache_dir, models_dir))
        .sum()
}

fn adopt_hf_cache_models_from(cache_dir: &Path, models_dir: &Path) -> usize {
    let Ok(repos) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut moved = 0;
    for repo in repos.flatten() {
        let folder = repo.file_name().to_string_lossy().to_string();
        let Some(rest) = folder.strip_prefix("models--") else {
            continue;
        };
        let repo_id = rest.replace("--", "/");
        let repo_path = repo.path();
        let mut touched = false;
        for snapshot in hf_snapshots_newest_first(&repo_path) {
            let Ok(files) = fs::read_dir(&snapshot) else {
                continue;
            };
            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if !fname.ends_with(".gguf") {
                    continue;
                }
                let pointer = file.path();
                let data_present = pointer.exists();
                let model_id = if let Some((desc, quant)) =
                    crate::catalog::file_in_catalog(&fname, Some(&repo_id))
                {
                    desc.to_model_info_for_file(quant, &DiskStatus::default())
                        .id
                } else if data_present
                    && GgufHeaderProber.probe_file(&pointer).verdict == Compatibility::Compatible
                {
                    format!("{repo_id}/{fname}")
                } else {
                    // Not a speech model this app runs (an LLM, a TTS model):
                    // another tool's file.
                    continue;
                };
                touched = true;
                if !data_present {
                    // A link whose blob is gone: nothing to move.
                    if fs::remove_file(&pointer).is_ok() {
                        info!("Removed a broken HF cache link: {}", pointer.display());
                    }
                    continue;
                }
                let Some(dest) = local_model_path(models_dir, &model_id) else {
                    continue;
                };
                match adopt_cached_file(&pointer, &dest, cache_dir) {
                    Ok(true) => {
                        moved += 1;
                        info!(
                            "Moved {} out of the HF cache into {}",
                            model_id,
                            dest.display()
                        );
                    }
                    Ok(false) => {}
                    Err(e) => warn!(
                        "Left {} in the HF cache ({}); it stays usable from there",
                        model_id, e
                    ),
                }
            }
        }
        if touched {
            remove_repo_if_empty(cache_dir, &repo_path);
        }
    }
    moved
}

/// Move a catalog file lying at the top of the models folder (a mirror
/// download from before the per-repo layout, or a manual drop-in) into its own
/// place, `models/<publisher>/<repo>/<file>`. Its id does not change: a
/// top-level catalog file already registers under its catalog id
/// ([`local_hf_copy`] finds it in either place). Only a file whose size is the
/// catalog's is taken, so a custom model that happens to share a catalog file
/// name stays where the user put it, and nothing is moved over an existing
/// file. Returns how many files were moved.
fn tidy_top_level_catalog_files(models_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(models_dir) else {
        return 0;
    };
    let mut moved = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let fname = entry.file_name().to_string_lossy().to_string();
        if !fname.ends_with(".gguf") || !path.is_file() {
            continue;
        }
        let Some((desc, quant)) = crate::catalog::file_in_catalog(&fname, None) else {
            continue;
        };
        if fs::metadata(&path).map(|m| m.len()).ok() != Some(quant.size_bytes) {
            continue;
        }
        let model_id = desc
            .to_model_info_for_file(quant, &DiskStatus::default())
            .id;
        let Some(dest) = local_model_path(models_dir, &model_id) else {
            continue;
        };
        if dest.exists() {
            continue;
        }
        let renamed = dest
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::rename(&path, &dest));
        match renamed {
            Ok(()) => {
                moved += 1;
                info!("Moved {} into {}", fname, dest.display());
            }
            Err(e) => warn!("Left {} at the top of the models folder ({})", fname, e),
        }
    }
    moved
}

/// Move one cached file to `dest`. `Ok(true)` when it moved, `Ok(false)` when
/// `dest` already held the same file and the cache copy was only removed.
fn adopt_cached_file(pointer: &Path, dest: &Path, cache_dir: &Path) -> std::io::Result<bool> {
    if dest.is_file() {
        // Moved before, or downloaded again since: the cache copy is spare.
        if fs::metadata(pointer)?.len() != fs::metadata(dest)?.len() {
            return Err(std::io::Error::other(format!(
                "{} already exists with another size",
                dest.display()
            )));
        }
        if let Some((data, links)) = cached_data_of(pointer, cache_dir)? {
            remove_file_if_present(&data)?;
            remove_links(&links, &data);
        }
        remove_file_if_present(pointer)?;
        return Ok(false);
    }
    let (data, links) = cached_data_of(pointer, cache_dir)?.ok_or_else(|| {
        std::io::Error::other("its blob is shared with another file in the cache")
    })?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(&data, dest)?;
    remove_links(&links, &data);
    Ok(true)
}

/// The data file behind a cached file that nothing else in the cache uses,
/// and the links that lead to it (dangling once it moves). `None` when another
/// file shares the data.
///
/// Three shapes are found in the wild: the snapshot file is the data itself
/// (Windows without symlinks); a snapshot link to the repo's own blob (the
/// standard layout); and a snapshot link to a repo blob that is itself a link
/// into a deduplicated store at the cache root (`hub/blobs/<xx>/<hash>`, left
/// by another tool). The last is taken only when the data is inside the cache
/// and no other link anywhere in the cache reaches it.
fn cached_data_of(
    pointer: &Path,
    cache_dir: &Path,
) -> std::io::Result<Option<(PathBuf, Vec<PathBuf>)>> {
    if !fs::symlink_metadata(pointer)?.file_type().is_symlink() {
        return Ok(Some((pointer.to_path_buf(), Vec::new())));
    }
    let only_this: HashSet<PathBuf> = HashSet::from([pointer.to_path_buf()]);
    if let Some(blob) = unshared_blob(pointer, &only_this)? {
        return Ok(Some((blob, vec![pointer.to_path_buf()])));
    }
    // Follow the chain one link at a time.
    let mut links = Vec::new();
    let mut at = pointer.to_path_buf();
    while fs::symlink_metadata(&at)?.file_type().is_symlink() {
        if links.len() == 8 {
            return Ok(None);
        }
        let target = fs::read_link(&at)?;
        let next = match at.parent() {
            Some(parent) if target.is_relative() => parent.join(target),
            _ => target,
        };
        links.push(at);
        at = next;
    }
    let data = fs::canonicalize(&at)?;
    if links.len() < 2 || !data.is_file() || !data.starts_with(fs::canonicalize(cache_dir)?) {
        return Ok(None);
    }
    let ours: HashSet<PathBuf> = links.iter().filter_map(|l| link_key(l)).collect();
    if reached_by_another_link(cache_dir, &data, &ours)? {
        return Ok(None);
    }
    Ok(Some((data, links)))
}

/// A link's path with its folder canonicalised, so the same link spelled with
/// `..` steps or a different prefix compares equal.
fn link_key(link: &Path) -> Option<PathBuf> {
    Some(
        fs::canonicalize(link.parent()?)
            .ok()?
            .join(link.file_name()?),
    )
}

/// Whether a link under `dir`, other than `ours`, resolves to `data`. Folders
/// are walked without following links; a listing error is returned rather
/// than guessing that nothing else uses the data.
fn reached_by_another_link(
    dir: &Path,
    data: &Path,
    ours: &HashSet<PathBuf>,
) -> std::io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            if reached_by_another_link(&path, data, ours)? {
                return Ok(true);
            }
        } else if kind.is_symlink()
            && !link_key(&path).is_some_and(|key| ours.contains(&key))
            && fs::canonicalize(&path).is_ok_and(|target| target == data)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Remove the links that led to moved or deleted data, and the data's folder
/// when that leaves it empty (a dedup store's `blobs/<xx>/`).
fn remove_links(links: &[PathBuf], data: &Path) {
    for link in links {
        let _ = fs::remove_file(link);
    }
    if links.len() > 1
        && let Some(folder) = data.parent()
    {
        // Only succeeds on an empty folder.
        let _ = fs::remove_dir(folder);
    }
}

/// Remove a cache repo folder (and its lock folder) once its snapshots hold no
/// file: what is left then is only refs and orphaned blobs.
fn remove_repo_if_empty(cache_dir: &Path, repo_path: &Path) {
    fn holds_a_file(dir: &Path) -> bool {
        fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .any(|entry| {
                let path = entry.path();
                match entry.file_type() {
                    Ok(kind) if kind.is_dir() => holds_a_file(&path),
                    Ok(_) => true,
                    Err(_) => true,
                }
            })
    }
    if holds_a_file(&repo_path.join("snapshots")) {
        return;
    }
    match fs::remove_dir_all(repo_path) {
        Ok(()) => {
            info!(
                "Removed the emptied HF cache folder {}",
                repo_path.display()
            );
            if let Some(name) = repo_path.file_name() {
                let _ = fs::remove_dir_all(cache_dir.join(".locks").join(name));
            }
        }
        Err(e) => warn!("Could not remove {}: {}", repo_path.display(), e),
    }
}

/// Remove `path`'s parent folders up to (not including) `root` while they are
/// empty, so a deleted model leaves no empty publisher/repo folders behind.
fn remove_empty_parents(path: &Path, root: &Path) {
    let mut dir = path.parent();
    while let Some(current) = dir {
        if current == root || !current.starts_with(root) || fs::remove_dir(current).is_err() {
            break;
        }
        dir = current.parent();
    }
}

/// A cache repo folder's snapshot directories, newest first.
///
/// A snapshot is named by its commit id, and a hash says nothing about age, so
/// a directory's own timestamp is what orders them; the name breaks ties, and an
/// unreadable timestamp falls back to it. Used wherever no ref names the
/// snapshot to use — see `hf_cached_path` and `ModelManager::pick_hf_snapshot`.
fn hf_snapshots_newest_first(repo_path: &Path) -> Vec<PathBuf> {
    let mut snapshots: Vec<PathBuf> = fs::read_dir(repo_path.join("snapshots"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    snapshots.sort_by(|a, b| {
        let modified = |path: &PathBuf| fs::metadata(path).and_then(|m| m.modified()).ok();
        modified(b).cmp(&modified(a)).then_with(|| b.cmp(a))
    });
    snapshots
}

/// Friendly name advertised by GGUF metadata, if present. Empty strings are not
/// useful display names, so callers can keep their filename/repo fallback.
fn probed_display_name(probe: &CapabilityProbe) -> Option<String> {
    probe
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

/// Capability fields for a locally-discovered on-disk model, derived from its
/// GGUF header probe. Anything without readable GGUF metadata — a legacy `.bin`
/// file, or a header that simply omits a key — collapses to "no advertised
/// capability"; transcribe-cpp still reconciles the real values at load time.
/// Shared by both local discovery paths (custom models dir + HF cache) so they
/// surface capabilities identically.
struct LocalCaps {
    supports_streaming: bool,
    supports_translation: bool,
    supports_language_selection: bool,
    supports_language_detection: bool,
    supported_languages: Vec<String>,
}

fn local_caps(probe: &CapabilityProbe) -> LocalCaps {
    let languages = canonicalize_supported_languages(probe.languages.clone().unwrap_or_default());
    LocalCaps {
        supports_streaming: probe.supports_streaming.unwrap_or(false),
        supports_translation: probe.supports_translation.unwrap_or(false),
        // Only offer a language picker when there's more than one to choose.
        supports_language_selection: languages.len() > 1,
        supports_language_detection: probe.supports_language_detect.unwrap_or(false),
        supported_languages: languages,
    }
}

/// RAII guard that clears the `is_rescanning` single-flight flag on drop, so the
/// slot is released on every exit path (including early returns and `?`).
struct RescanGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for RescanGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// RAII guard that cleans up download state (`is_downloading` flag and cancel flag)
/// when dropped, unless explicitly disarmed. This ensures consistent cleanup on
/// every error path without requiring manual cleanup at each `?` or `return Err`.
struct DownloadCleanup<'a> {
    available_models: &'a Mutex<HashMap<String, ModelInfo>>,
    cancel_flags: &'a Arc<Mutex<HashMap<String, CancellationToken>>>,
    model_id: String,
    disarmed: bool,
}

impl<'a> Drop for DownloadCleanup<'a> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        {
            let mut models = self.available_models.lock().unwrap();
            if let Some(model) = models.get_mut(self.model_id.as_str()) {
                model.is_downloading = false;
            }
        }
        self.cancel_flags.lock().unwrap().remove(&self.model_id);
    }
}

pub struct ModelManager {
    app_handle: AppHandle,
    models_dir: PathBuf,
    available_models: Mutex<HashMap<String, ModelInfo>>,
    cancel_flags: Arc<Mutex<HashMap<String, CancellationToken>>>,
    /// Single-flight guard for [`Self::rescan_local_models`] so concurrent
    /// refresh requests coalesce instead of scanning the disk in parallel.
    is_rescanning: Arc<AtomicBool>,
    /// Single-flight guard for [`Self::download_language_detector`]: a
    /// second request while one runs is a no-op.
    detector_downloading: Arc<AtomicBool>,
}

impl ModelManager {
    pub fn new(app_handle: &AppHandle) -> Result<Self> {
        // Create models directory in app data
        let models_dir = crate::portable::app_data_dir(app_handle)
            .map_err(|e| anyhow::anyhow!("Failed to get app data dir: {}", e))?
            .join("models");

        if !models_dir.exists() {
            fs::create_dir_all(&models_dir)?;
        }

        let mut available_models = HashMap::new();

        // Whisper supported languages (100 codes from the large-v3 tokenizer, incl. yue)
        let whisper_languages: Vec<String> = vec![
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar",
            "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu",
            "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa",
            "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn",
            "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
            "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
            "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw",
            "su", "yue",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        available_models.insert(
            "small".to_string(),
            ModelInfo {
                id: "small".to_string(),
                name: "Whisper Small".to_string(),
                description: "Fast and fairly accurate.".to_string(),
                filename: "ggml-small.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://blob.handy.computer/ggml-small.bin".to_string(),
                    sha256: Some(
                        "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"
                            .to_string(),
                    ),
                },
                size_mb: 465,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.60,
                speed_score: 0.85,
                supports_translation: true,
                is_recommended: false,
                supported_languages: whisper_languages.clone(),
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        // Add downloadable models
        available_models.insert(
            "medium".to_string(),
            ModelInfo {
                id: "medium".to_string(),
                name: "Whisper Medium".to_string(),
                description: "Good accuracy, medium speed".to_string(),
                filename: "whisper-medium-q4_1.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://blob.handy.computer/whisper-medium-q4_1.bin".to_string(),
                    sha256: Some(
                        "79283fc1f9fe12ca3248543fbd54b73292164d8df5a16e095e2bceeaaabddf57"
                            .to_string(),
                    ),
                },
                size_mb: 469,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.75,
                speed_score: 0.60,
                supports_translation: true,
                is_recommended: false,
                supported_languages: whisper_languages.clone(),
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        available_models.insert(
            "turbo".to_string(),
            ModelInfo {
                id: "turbo".to_string(),
                name: "Whisper Turbo".to_string(),
                description: "Balanced accuracy and speed.".to_string(),
                filename: "ggml-large-v3-turbo.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://blob.handy.computer/ggml-large-v3-turbo.bin".to_string(),
                    sha256: Some(
                        "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"
                            .to_string(),
                    ),
                },
                size_mb: 1549,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.80,
                speed_score: 0.40,
                supports_translation: false, // Turbo doesn't support translation
                is_recommended: false,
                supported_languages: whisper_languages.clone(),
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        available_models.insert(
            "large".to_string(),
            ModelInfo {
                id: "large".to_string(),
                name: "Whisper Large".to_string(),
                description: "Good accuracy, but slow.".to_string(),
                filename: "ggml-large-v3-q5_0.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://blob.handy.computer/ggml-large-v3-q5_0.bin".to_string(),
                    sha256: Some(
                        "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1"
                            .to_string(),
                    ),
                },
                size_mb: 1031,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.85,
                speed_score: 0.30,
                supports_translation: true,
                is_recommended: false,
                supported_languages: whisper_languages.clone(),
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        available_models.insert(
            "breeze-asr".to_string(),
            ModelInfo {
                id: "breeze-asr".to_string(),
                name: "Breeze ASR".to_string(),
                description: "Optimized for Taiwanese Mandarin. Code-switching support."
                    .to_string(),
                filename: "breeze-asr-q5_k.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://blob.handy.computer/breeze-asr-q5_k.bin".to_string(),
                    sha256: Some(
                        "8efbf0ce8a3f50fe332b7617da787fb81354b358c288b008d3bdef8359df64c6"
                            .to_string(),
                    ),
                },
                size_mb: 1030,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.85,
                speed_score: 0.35,
                supports_translation: false,
                is_recommended: false,
                supported_languages: whisper_languages,
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        // Seed the bundled offline catalog before the on-disk scans, so a model
        // already on disk dedups onto its richer catalog entry (the scans only
        // insert ids not already present) instead of showing as a bare find.
        // Additive — see `seed_catalog_models`.
        Self::seed_catalog_models(&mut available_models);

        // Models earlier versions left in the shared HF cache move into this
        // app's own folder first, so the scans below find them there.
        let from_cache = adopt_hf_cache_models(&models_dir);
        let from_top = tidy_top_level_catalog_files(&models_dir);
        if from_cache + from_top > 0 {
            info!(
                "Moved {} model file(s) into their place in {}: {} from the Hugging Face \
                 cache, {} from the top of the folder",
                from_cache + from_top,
                models_dir.display(),
                from_cache,
                from_top
            );
        }

        // Hugging Face models in their own place, models/<publisher>/<repo>/<file>.
        Self::discover_local_hf_models(&models_dir, &mut available_models);

        // Auto-discover custom transcribe-cpp models (.bin / .gguf) in the models directory
        if let Err(e) = Self::discover_custom_transcribe_models(&models_dir, &mut available_models)
        {
            warn!("Failed to discover custom models: {}", e);
        }

        // Whatever could not be moved out of the HF cache (another drive, a
        // file in use) stays usable from there until the next start moves it.
        Self::discover_hf_cache_models(&mut available_models);

        let manager = Self {
            app_handle: app_handle.clone(),
            models_dir,
            available_models: Mutex::new(available_models),
            cancel_flags: Arc::new(Mutex::new(HashMap::new())),
            is_rescanning: Arc::new(AtomicBool::new(false)),
            detector_downloading: Arc::new(AtomicBool::new(false)),
        };

        // Migrate any bundled models to user directory
        manager.migrate_bundled_models()?;

        // Check which models are already downloaded
        manager.update_download_status()?;

        // Auto-select a model if none is currently selected
        manager.auto_select_model_if_needed()?;

        Ok(manager)
    }

    pub fn get_available_models(&self) -> Vec<ModelInfo> {
        let mut list: Vec<ModelInfo> = {
            let models = self.available_models.lock().unwrap();
            models.values().cloned().collect()
        };
        // Stable, reasonable order: catalog editorial rank first (lower = higher
        // priority), then any other recommended model, then by accuracy, speed,
        // and name. `ModelInfo` doesn't carry rank, so resolve it by id from the
        // catalog here.
        list.sort_by(|a, b| {
            crate::catalog::rank_of(&a.id)
                .cmp(&crate::catalog::rank_of(&b.id))
                .then((!a.is_recommended).cmp(&(!b.is_recommended)))
                .then(b.accuracy_score.total_cmp(&a.accuracy_score))
                .then(b.speed_score.total_cmp(&a.speed_score))
                .then_with(|| a.name.cmp(&b.name))
        });
        list
    }

    /// Seed the bundled catalog ([`crate::catalog::CATALOG`]) into the registry,
    /// inserting each model whose id isn't already present (additive).
    ///
    /// Catalog (`.gguf`, `HuggingFace`) and legacy (`.bin`, `Url`) entries
    /// stay SEPARATE — different files, ids, and runtimes. Nothing is merged or
    /// removed; the UI just hides not-on-disk `Url` entries to deprecate legacy
    /// downloads, while already-downloaded ones stay runnable. Runs before the
    /// on-disk scans so a cached model dedups onto its catalog entry.
    fn seed_catalog_models(available_models: &mut HashMap<String, ModelInfo>) {
        use std::collections::hash_map::Entry;
        let mut added = 0usize;
        for desc in crate::catalog::CATALOG.iter() {
            if let Entry::Vacant(slot) = available_models.entry(desc.id.clone()) {
                slot.insert(desc.to_model_info(&DiskStatus::default()));
                added += 1;
            }
        }
        info!("Seeded {} catalog model(s) into the registry", added);
    }

    /// Claim the single rescan slot. Returns a guard that releases it on drop,
    /// or `None` if a rescan is already running (callers should just skip).
    fn try_start_rescan(&self) -> Option<RescanGuard> {
        if self.is_rescanning.swap(true, Ordering::SeqCst) {
            None
        } else {
            Some(RescanGuard {
                flag: self.is_rescanning.clone(),
            })
        }
    }

    /// Re-run the local discovery scans (custom models dir + shared HF cache) so
    /// models dropped in or downloaded outside the app show up without a restart.
    /// The merge is additive: only new ids are inserted, so existing entries keep
    /// their values — including runtime-probed capabilities from
    /// [`Self::set_runtime_capabilities`]. It then runs [`Self::update_download_status`],
    /// which recomputes disk-derived flags for *every* entry; a rescan racing an
    /// in-flight download can briefly clear its `is_downloading`, but the download
    /// continues and the event-driven UI self-corrects.
    ///
    /// The disk walk and 64 KiB header probes run against a cloned snapshot
    /// *off-lock* so readers never block on I/O; only the brief merge takes the
    /// registry lock. Concurrent calls coalesce via [`Self::try_start_rescan`].
    pub fn rescan_local_models(&self) -> Result<()> {
        let _guard = match self.try_start_rescan() {
            Some(g) => g,
            None => {
                debug!("Model rescan already in progress; skipping");
                return Ok(());
            }
        };

        // Snapshot the current registry and discover against the copy off-lock.
        // The discover_* helpers are purely additive (they skip ids already in
        // the map), so the snapshot ends up as {current} ∪ {newly-found}.
        let mut snapshot = self.available_models.lock().unwrap().clone();
        Self::discover_local_hf_models(&self.models_dir, &mut snapshot);
        if let Err(e) = Self::discover_custom_transcribe_models(&self.models_dir, &mut snapshot) {
            warn!("Rescan: failed to discover custom models: {}", e);
        }
        Self::discover_hf_cache_models(&mut snapshot);

        // Merge only the genuinely-new ids back into the live registry. `or_insert`
        // leaves every existing entry exactly as it was.
        let mut added = 0usize;
        {
            let mut live = self.available_models.lock().unwrap();
            for (id, info) in snapshot {
                if let std::collections::hash_map::Entry::Vacant(entry) = live.entry(id) {
                    entry.insert(info);
                    added += 1;
                }
            }
        }

        self.update_download_status()?;
        self.auto_select_model_if_needed()?;
        if added > 0 {
            info!("Model rescan discovered {} new model(s)", added);
        }
        let _ = self.app_handle.emit(ModelsUpdated::NAME, ());
        Ok(())
    }

    /// The spoken-language detector's file, if it is on disk: the app's own
    /// models folder, or a Hugging Face cache another tool filled.
    pub fn language_detector_path(&self) -> Option<PathBuf> {
        let d = &crate::language_detection::DETECTOR;
        let own = self.models_dir.join(d.filename);
        if own.is_file() {
            return Some(own);
        }
        hf_cached_path(d.repo_id, d.revision, d.filename)
    }

    /// Fetch the language detector (≈27 MB, once) into the models folder,
    /// resumable and checked against the pinned size and sha256 — decision
    /// D8's "only when needed": callers start it when a plan wants the
    /// detector and it is missing. Progress goes out as a model download
    /// under [`crate::language_detection::DETECTOR`]'s id. A no-op when the
    /// file is there or a download already runs.
    pub async fn download_language_detector(&self) -> Result<()> {
        if self.language_detector_path().is_some()
            || self.detector_downloading.swap(true, Ordering::SeqCst)
        {
            return Ok(());
        }
        let d = &crate::language_detection::DETECTOR;
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            d.repo_id, d.revision, d.filename
        );
        let final_path = self.models_dir.join(d.filename);
        let partial_path = self.models_dir.join(format!("{}.partial", d.filename));
        let cancel_token = CancellationToken::new();
        self.cancel_flags
            .lock()
            .unwrap()
            .insert(d.id.to_string(), cancel_token.clone());
        info!("Downloading the language detector from {url}");
        let outcome = self
            .download_http_resumable(
                d.id,
                &url,
                &partial_path,
                Some(d.size_bytes),
                Some(d.sha256),
                &cancel_token,
            )
            .await;
        self.cancel_flags.lock().unwrap().remove(d.id);
        let result = match outcome {
            Ok(HttpDownloadOutcome::Completed) => fs::rename(&partial_path, &final_path)
                .map_err(|e| anyhow::anyhow!("Failed to finalize the language detector: {e}"))
                .map(|()| {
                    info!("Language detector downloaded to {}", final_path.display());
                    let _ = self.app_handle.emit(ModelDownloadComplete::NAME, d.id);
                }),
            Ok(HttpDownloadOutcome::Cancelled) => Ok(()),
            Err(e) => Err(e),
        };
        self.detector_downloading.store(false, Ordering::SeqCst);
        result
    }

    pub fn get_model_info(&self, model_id: &str) -> Option<ModelInfo> {
        let models = self.available_models.lock().unwrap();
        models.get(model_id).cloned()
    }

    /// Reconcile a model's advertised capabilities with the ground truth from the
    /// loaded model (transcribe-cpp's GGUF-derived capabilities), overwriting the
    /// pre-download view (catalog metadata or a header probe — see
    /// [`super::model_capabilities`]).
    ///
    /// This corrects the header probe's gaps. It matters most for **streaming**
    /// (transcribe-cpp infers it at load for parakeet/streaming families, where
    /// the flat GGUF key can be absent, and it gates whether streaming is even
    /// attempted — see `actions.rs`) and for **language detection** / the
    /// **supported-language set**, which feed [`effective_language`]; a mislabeled
    /// header would otherwise coerce an "auto" intent to a forced language for good.
    /// Translate is reconciled too for badge accuracy, though run paths re-read it
    /// live regardless.
    pub fn set_runtime_capabilities(
        &self,
        model_id: &str,
        supports_streaming: bool,
        supports_translation: bool,
        supports_language_detection: bool,
        supported_languages: Vec<String>,
    ) {
        let supported_languages = canonicalize_supported_languages(supported_languages);
        let mut models = self.available_models.lock().unwrap();
        if let Some(model) = models.get_mut(model_id) {
            model.supports_streaming = supports_streaming;
            model.supports_translation = supports_translation;
            model.supports_language_detection = supports_language_detection;
            // An empty set means the model is language-agnostic — but it is also
            // what a failed capability read leaves behind, so keep the probed /
            // catalog list rather than blanking a known one to nothing.
            if !supported_languages.is_empty() {
                model.supports_language_selection = supported_languages.len() > 1;
                model.supported_languages = supported_languages;
            }
        }
    }

    fn migrate_bundled_models(&self) -> Result<()> {
        // Check for bundled models and copy them to user directory
        let bundled_models = ["ggml-small.bin"]; // Add other bundled models here if any

        for filename in &bundled_models {
            let bundled_path = self.app_handle.path().resolve(
                format!("resources/models/{}", filename),
                tauri::path::BaseDirectory::Resource,
            );

            if let Ok(bundled_path) = bundled_path
                && bundled_path.exists()
            {
                let user_path = self.models_dir.join(filename);

                // Only copy if user doesn't already have the model
                if !user_path.exists() {
                    info!("Migrating bundled model {} to user directory", filename);
                    fs::copy(&bundled_path, &user_path)?;
                    info!("Successfully migrated {}", filename);
                }
            }
        }

        Ok(())
    }

    fn update_download_status(&self) -> Result<()> {
        // Snapshot in-flight download ids before taking the registry lock (the
        // two locks are never nested) so a mid-download entry is never dropped.
        let downloading_ids: HashSet<String> =
            self.cancel_flags.lock().unwrap().keys().cloned().collect();
        let mut models = self.available_models.lock().unwrap();
        let mut vanished_models: Vec<String> = Vec::new();

        for model in models.values_mut() {
            if let ModelSource::HuggingFace { repo_id, revision } = &model.source {
                // Its own place in the models folder (or a top-level drop-in);
                // a copy still in the HF cache counts until it can be moved.
                let partial_path = local_model_path(&self.models_dir, &model.id)
                    .map(|path| partial_path_of(&path))
                    .unwrap_or_else(|| self.models_dir.join(format!("{}.partial", model.filename)));
                model.is_downloaded = local_hf_copy(&self.models_dir, &model.id, &model.filename)
                    .is_some()
                    || hf_cached_path(repo_id, revision, &model.filename).is_some();
                model.is_downloading = false;
                model.partial_size = partial_path.metadata().map(|m| m.len()).unwrap_or(0);
                // Alternate-quant entries exist only because their file was
                // discovered on disk — the catalog offers just the default
                // quant, so they are never presented for download. When the
                // file is gone, the entry goes with it.
                if !model.is_downloaded
                    && !downloading_ids.contains(&model.id)
                    && Self::disappears_when_missing(model)
                {
                    vanished_models.push(model.id.clone());
                }
                continue;
            }
            let model_path = self.models_dir.join(&model.filename);
            let partial_path = self.models_dir.join(format!("{}.partial", model.filename));

            model.is_downloaded = model_path.exists();
            model.is_downloading = false;

            // Get partial file size if it exists
            if partial_path.exists() {
                model.partial_size = partial_path.metadata().map(|m| m.len()).unwrap_or(0);
            } else {
                model.partial_size = 0;
            }

            // Custom entries are discovered from files and have no download
            // source. Once their file is gone, keeping the entry would offer a
            // Download action that can never succeed.
            if !model.is_downloaded
                && !downloading_ids.contains(&model.id)
                && Self::disappears_when_missing(model)
            {
                vanished_models.push(model.id.clone());
            }
        }

        for id in vanished_models {
            models.remove(&id);
        }

        Ok(())
    }

    /// Whether `filename` is a catalog-listed quant of `repo_id` other than
    /// the default — the only quant the catalog seeds and offers for download.
    fn is_catalog_alternate_quant(repo_id: &str, filename: &str) -> bool {
        crate::catalog::file_in_catalog(filename, Some(repo_id)).is_some_and(|(desc, file)| {
            desc.default_file()
                .is_some_and(|d| d.filename != file.filename)
        })
    }

    /// Entries discovered exclusively from disk should disappear with their
    /// files. Catalog defaults remain so the UI can offer them for download.
    fn disappears_when_missing(model: &ModelInfo) -> bool {
        model.is_custom
            || match &model.source {
                ModelSource::HuggingFace { repo_id, .. } => {
                    Self::is_catalog_alternate_quant(repo_id, &model.filename)
                }
                _ => false,
            }
    }

    fn selected_model_is_available(models: &HashMap<String, ModelInfo>, model_id: &str) -> bool {
        models
            .get(model_id)
            .is_some_and(|model| model.is_downloaded)
    }

    /// Remove every cached copy of `filename` and its unshared blobs from the
    /// HF caches. Everything else in the repo (other quants, refs, empty
    /// directories) is left alone. Returns whether anything was removed, or the
    /// error that kept the model's file on disk.
    fn delete_hf_cache_file(repo_id: &str, filename: &str) -> std::io::Result<bool> {
        Self::delete_hf_cache_file_in(&hf_cache_dirs(), repo_id, filename)
    }

    fn delete_hf_cache_file_in(
        cache_dirs: &[PathBuf],
        repo_id: &str,
        filename: &str,
    ) -> std::io::Result<bool> {
        let pointers = hf_cached_copies_in(cache_dirs, repo_id, filename);
        let deleting: HashSet<PathBuf> = pointers.iter().cloned().collect();

        let mut deleted = false;
        for pointer in pointers {
            // The blob goes first: if it cannot be removed, the pointer still
            // marks the model as downloaded, which stays true.
            match unshared_blob(&pointer, &deleting) {
                Ok(Some(blob)) => {
                    info!("Deleting HF cache blob at: {:?}", blob);
                    deleted |= remove_file_if_present(&blob)?;
                }
                Ok(None) => {}
                // Cannot tell which blob it is or whether it is shared (e.g.
                // canonicalize is unsupported on some Windows volumes): keep
                // the blob rather than fail the delete or guess. At worst its
                // space stays used.
                Err(e) => warn!("Keeping HF cache blob for {:?}: {}", pointer, e),
            }
            info!("Deleting HF cache file at: {:?}", pointer);
            deleted |= remove_file_if_present(&pointer)?;
        }
        Ok(deleted)
    }

    fn auto_select_model_if_needed(&self) -> Result<()> {
        let mut settings = get_settings(&self.app_handle);

        // A model cannot remain selected after its files disappear. Catalog
        // entries stay in the registry so they can be downloaded again, so
        // checking only whether the id exists is not sufficient.
        if !settings.selected_model.is_empty() {
            let is_available = {
                let models = self.available_models.lock().unwrap();
                Self::selected_model_is_available(&models, &settings.selected_model)
            };

            if !is_available {
                info!(
                    "Selected model '{}' is not available on disk; clearing selection",
                    settings.selected_model
                );
                settings.selected_model = String::new();
                write_settings(&self.app_handle, settings.clone());
            }
        }

        // If onboarding is still pending, do not auto-select just because a
        // compatible model exists on disk or in the shared HF cache. The
        // onboarding model step should present that choice explicitly.
        if !settings.onboarding_completed {
            debug!("Skipping model auto-selection until onboarding is complete");
            return Ok(());
        }

        // If no model is selected, pick the first downloaded one using the same
        // ranked order the UI receives.
        if settings.selected_model.is_empty()
            && let Some(available_model) = self
                .get_available_models()
                .into_iter()
                .find(|model| model.is_downloaded)
        {
            info!(
                "Auto-selecting model: {} ({})",
                available_model.id, available_model.name
            );

            // Update settings with the selected model
            let mut updated_settings = settings;
            updated_settings.selected_model = available_model.id.clone();
            write_settings(&self.app_handle, updated_settings);

            info!("Successfully auto-selected model: {}", available_model.id);
        }

        Ok(())
    }

    /// Discover custom transcribe-cpp models in the models directory: legacy
    /// GGML `.bin` files and `.gguf` files (both load through transcribe-cpp).
    /// Skips files that match predefined model filenames.
    fn discover_custom_transcribe_models(
        models_dir: &Path,
        available_models: &mut HashMap<String, ModelInfo>,
    ) -> Result<()> {
        if !models_dir.exists() {
            return Ok(());
        }

        // Collect filenames of predefined models to skip
        let predefined_filenames: HashSet<String> = available_models
            .values()
            .map(|m| m.filename.clone())
            .collect();

        // Scan models directory for .bin / .gguf files
        for entry in fs::read_dir(models_dir)? {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    warn!("Failed to read directory entry: {}", e);
                    continue;
                }
            };

            let path = entry.path();

            // Skip directories; the .bin / .gguf extension filter is below.
            if !path.is_file() {
                continue;
            }

            let filename = match path.file_name().and_then(|s| s.to_str()) {
                Some(name) => name.to_string(),
                None => continue,
            };

            // Skip hidden files
            if filename.starts_with('.') {
                continue;
            }

            // Only process transcribe-cpp model files: legacy GGML `.bin` or
            // GGUF `.gguf` (both load through transcribe-cpp). Anything else —
            // including `.partial` downloads like "model.bin.partial" — is
            // skipped, since it ends in neither extension. The model ID is the
            // filename with its extension removed.
            let (model_id, is_gguf) = if let Some(stem) = filename.strip_suffix(".bin") {
                (stem.to_string(), false)
            } else if let Some(stem) = filename.strip_suffix(".gguf") {
                (stem.to_string(), true)
            } else {
                continue;
            };

            // Skip predefined model files
            if predefined_filenames.contains(&filename) {
                continue;
            }

            // A file matching ANY catalog-listed quant surfaces as that catalog
            // model — full name/description/scores, quant-suffixed name for
            // non-defaults — instead of as an anonymous custom entry. (Default
            // quants never reach here: they're in `predefined_filenames`.)
            if let Some((desc, quant_file)) = crate::catalog::file_in_catalog(&filename, None) {
                let info = desc.to_model_info_for_file(
                    quant_file,
                    &DiskStatus {
                        is_downloaded: true,
                        ..Default::default()
                    },
                );
                if !available_models.contains_key(&info.id) {
                    info!(
                        "Discovered catalog quant in models dir: {} ({})",
                        info.id, filename
                    );
                    available_models.insert(info.id.clone(), info);
                }
                continue;
            }

            // Skip if model ID already exists (shouldn't happen, but be safe)
            if available_models.contains_key(&model_id) {
                continue;
            }

            // Generate display name: replace - and _ with space, capitalize words
            let fallback_display_name = model_id
                .replace(['-', '_'], " ")
                .split_whitespace()
                .map(|word| {
                    let mut chars = word.chars();
                    match chars.next() {
                        None => String::new(),
                        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");

            // Get file size in MB
            let size_mb = match path.metadata() {
                Ok(meta) => (meta.len() / (1024 * 1024)) as u32,
                Err(e) => {
                    warn!("Failed to get metadata for {}: {}", filename, e);
                    0
                }
            };

            // Probe GGUF headers for advertised capabilities so a dropped-in
            // model surfaces streaming / translation / languages just like an
            // app-downloaded one. Legacy `.bin` files have no GGUF header, so
            // they stay "unknown" until transcribe-cpp reconciles them at load.
            let probe = if is_gguf {
                GgufHeaderProber.probe_file(&path)
            } else {
                CapabilityProbe::default()
            };
            let caps = local_caps(&probe);
            let display_name = probed_display_name(&probe).unwrap_or(fallback_display_name);

            info!(
                "Discovered custom transcribe-cpp model: {} ({}, {} MB, streaming={})",
                model_id, filename, size_mb, caps.supports_streaming
            );

            available_models.insert(
                model_id.clone(),
                ModelInfo {
                    id: model_id,
                    name: display_name,
                    description: "Not officially supported".to_string(),
                    filename,
                    source: ModelSource::Local, // already on disk; nothing to download
                    size_mb,
                    is_downloaded: true, // Already present on disk
                    is_downloading: false,
                    partial_size: 0,
                    accuracy_score: 0.0, // Sentinel: UI hides score bars when both are 0
                    speed_score: 0.0,
                    supports_translation: caps.supports_translation,
                    is_recommended: false,
                    supported_languages: caps.supported_languages,
                    supports_language_selection: caps.supports_language_selection,
                    is_custom: true,
                    supports_streaming: caps.supports_streaming,
                    supports_language_detection: caps.supports_language_detection,
                    native_streaming_latency_kind: None,
                },
            );
        }

        Ok(())
    }

    /// Discover transcribe-cpp-compatible GGUF models already present in the
    /// shared Hugging Face cache, so models downloaded here (or by any other
    /// tool) appear in "Your Models" without re-downloading. Only architectures
    /// transcribe-cpp recognises are surfaced; arbitrary (e.g. LLM) GGUFs that
    /// share the cache are ignored.
    fn discover_hf_cache_models(available_models: &mut HashMap<String, ModelInfo>) {
        let before: HashSet<String> = available_models.keys().cloned().collect();
        for cache_dir in hf_cache_dirs() {
            Self::discover_hf_cache_models_in(&cache_dir, available_models);
        }
        let mut found: Vec<&str> = available_models
            .keys()
            .filter(|id| !before.contains(*id))
            .map(String::as_str)
            .collect();
        found.sort();
        if !found.is_empty() {
            info!(
                "HF cache: {} model file(s) already on disk: {}",
                found.len(),
                found.join(", ")
            );
        }
    }

    /// Scan a Hugging Face cache root (`<cache>/models--*`) for GGUF snapshots.
    /// Split from [`Self::discover_hf_cache_models`] so it can be tested against
    /// a synthetic cache directory.
    fn discover_hf_cache_models_in(
        cache_root: &Path,
        available_models: &mut HashMap<String, ModelInfo>,
    ) {
        if !cache_root.is_dir() {
            return;
        }

        // Repo+file pairs already represented (e.g. recommended/added models) so
        // the same file is not listed twice.
        let known_hf: HashSet<(String, String)> = available_models
            .values()
            .filter_map(|m| match &m.source {
                ModelSource::HuggingFace { repo_id, .. } => {
                    Some((repo_id.clone(), m.filename.clone()))
                }
                _ => None,
            })
            .collect();

        let prober = GgufHeaderProber;

        let entries = match fs::read_dir(cache_root) {
            Ok(entries) => entries,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            let folder = entry.file_name();
            let folder = folder.to_string_lossy();
            let Some(rest) = folder.strip_prefix("models--") else {
                continue;
            };
            // Reverse hf-hub's `org/name` -> `models--org--name` folder naming.
            let repo_id = rest.replace("--", "/");

            let Some((snapshot, revision)) = Self::pick_hf_snapshot(&entry.path()) else {
                continue;
            };
            let Ok(files) = fs::read_dir(&snapshot) else {
                continue;
            };

            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if !fname.ends_with(".gguf") {
                    continue;
                }
                if known_hf.contains(&(repo_id.clone(), fname.clone())) {
                    continue;
                }
                Self::register_found_gguf(
                    available_models,
                    &prober,
                    &repo_id,
                    &revision,
                    &snapshot.join(&fname),
                    "HF cache",
                );
            }
        }
    }

    /// Scan the app's own layout, `models/<publisher>/<repo>/<file>.gguf`
    /// (see [`local_model_path`]): every file there is a Hugging Face model
    /// whose id is its path under the folder.
    fn discover_local_hf_models(
        models_dir: &Path,
        available_models: &mut HashMap<String, ModelInfo>,
    ) {
        let subdirs = |dir: &Path| -> Vec<PathBuf> {
            fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect()
        };
        let prober = GgufHeaderProber;
        for publisher in subdirs(models_dir) {
            for repo in subdirs(&publisher) {
                let (Some(owner), Some(name)) = (
                    publisher.file_name().and_then(|n| n.to_str()),
                    repo.file_name().and_then(|n| n.to_str()),
                ) else {
                    continue;
                };
                let repo_id = format!("{owner}/{name}");
                for file in fs::read_dir(&repo).into_iter().flatten().flatten() {
                    let path = file.path();
                    if path.is_file()
                        && path
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    {
                        Self::register_found_gguf(
                            available_models,
                            &prober,
                            &repo_id,
                            "main",
                            &path,
                            "models folder",
                        );
                    }
                }
            }
        }
    }

    /// Register one GGUF found on disk under `repo_id`. A catalog quant surfaces
    /// with full catalog metadata — quant-suffixed name for non-defaults — and
    /// skips the header probe (the catalog is authoritative for its own
    /// models); any other file only when transcribe-cpp recognises its
    /// architecture, so an LLM or TTS GGUF never shows up as a speech model.
    fn register_found_gguf(
        available_models: &mut HashMap<String, ModelInfo>,
        prober: &GgufHeaderProber,
        repo_id: &str,
        revision: &str,
        path: &Path,
        place: &str,
    ) {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        let model_id = format!("{}/{}", repo_id, fname);
        if available_models.contains_key(&model_id) {
            return;
        }

        if let Some((desc, quant_file)) = crate::catalog::file_in_catalog(fname, Some(repo_id)) {
            let info = desc.to_model_info_for_file(
                quant_file,
                &DiskStatus {
                    is_downloaded: true,
                    ..Default::default()
                },
            );
            if !available_models.contains_key(&info.id) {
                debug!("Discovered catalog quant in {}: {}", place, info.id);
                available_models.insert(info.id.clone(), info);
            }
            return;
        }

        let probe = prober.probe_file(path);
        if probe.verdict != Compatibility::Compatible {
            return;
        }
        let caps = local_caps(&probe);
        let size_mb = path
            .metadata()
            .map(|m| (m.len() / (1024 * 1024)) as u32)
            .unwrap_or(0);
        let display = probed_display_name(&probe)
            .unwrap_or_else(|| fname.trim_end_matches(".gguf").to_string());

        debug!("Discovered model in {}: {}", place, model_id);
        let latency_kind = native_streaming_latency_kind(&model_id);
        available_models.insert(
            model_id.clone(),
            ModelInfo {
                id: model_id,
                name: display,
                description: format!("From Hugging Face: {}", repo_id),
                filename: fname.to_string(),
                source: ModelSource::HuggingFace {
                    repo_id: repo_id.to_string(),
                    revision: revision.to_string(),
                },
                size_mb,
                is_downloaded: true,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.0,
                speed_score: 0.0,
                supports_translation: caps.supports_translation,
                is_recommended: false,
                supported_languages: caps.supported_languages,
                supports_language_selection: caps.supports_language_selection,
                is_custom: false,
                supports_streaming: caps.supports_streaming,
                supports_language_detection: caps.supports_language_detection,
                native_streaming_latency_kind: latency_kind,
            },
        );
    }

    /// Pick a cache ref to resolve a snapshot from, preferring `main`.
    fn pick_hf_revision(refs_dir: &Path) -> Option<String> {
        if refs_dir.join("main").is_file() {
            return Some("main".to_string());
        }
        fs::read_dir(refs_dir).ok()?.flatten().find_map(|e| {
            if e.path().is_file() {
                e.file_name().to_str().map(str::to_string)
            } else {
                None
            }
        })
    }

    /// Resolve the snapshot directory of a cache repo to list, with the
    /// revision it was reached through.
    ///
    /// `refs/` is the normal route: it names the revision, and the file under
    /// it is the commit, so the snapshot is `<commit>` by construction. It is
    /// not the only one — a copy that came in by file transfer (rsync, a zip, a
    /// mounted cache) can legitimately hold complete snapshots and no `refs/` at
    /// all, and refusing those hides a model that is already on disk. So the
    /// fallback lists `snapshots/` directly and takes the newest, which is what
    /// a repo with no refs has to mean. Newest by mtime, with the directory name
    /// — a commit hash — as the tiebreak so the choice is stable.
    ///
    /// The revision returned with it is what downstream path resolution needs
    /// (`hf_cached_path`): the ref name when one was found, else the snapshot
    /// directory's own name, which is the commit that directory holds.
    fn pick_hf_snapshot(repo_path: &Path) -> Option<(PathBuf, String)> {
        let refs_dir = repo_path.join("refs");
        if let Some(revision) = Self::pick_hf_revision(&refs_dir)
            && let Ok(commit) = fs::read_to_string(refs_dir.join(&revision))
        {
            let snapshot = repo_path.join("snapshots").join(commit.trim());
            if snapshot.is_dir() {
                return Some((snapshot, revision));
            }
        }
        let snapshot = hf_snapshots_newest_first(repo_path).into_iter().next()?;
        let revision = snapshot.file_name()?.to_str()?.to_string();
        Some((snapshot, revision))
    }

    /// Download a Hugging Face-sourced model straight into the app's own models
    /// folder, under its real name (`models/<publisher>/<repo>/<file>`, see
    /// [`local_model_path`]), never into the shared HF cache. The file comes
    /// from `resolve/<revision>` — the catalog's pinned commit — through the
    /// same resumable downloader the mirrors use, checked against the catalog's
    /// size and SHA-256 when it lists the file. Progress is the usual
    /// `model-download-progress` event.
    async fn download_hf_model(
        &self,
        model_info: &ModelInfo,
        repo_id: String,
        revision: String,
    ) -> Result<()> {
        let model_id = model_info.id.clone();
        let filename = model_info.filename.clone();
        let dest = local_model_path(&self.models_dir, &model_id)
            .ok_or_else(|| anyhow::anyhow!("Not a valid model id: {}", model_id))?;

        // Already in the models folder, or still in the HF cache (the next
        // start moves it)? Done.
        if local_hf_copy(&self.models_dir, &model_id, &filename).is_some()
            || hf_cached_path(&repo_id, &revision, &filename).is_some()
        {
            self.update_download_status()?;
            let _ = self.app_handle.emit(ModelDownloadComplete::NAME, &model_id);
            return Ok(());
        }

        // Mark downloading; the guard resets the flag on any error path.
        {
            let mut models = self.available_models.lock().unwrap();
            if let Some(model) = models.get_mut(&model_id) {
                model.is_downloading = true;
            }
        }

        // Register a cancellation token so `cancel_download` can abort this
        // transfer promptly. The guard removes it on every exit path.
        let cancel_token = CancellationToken::new();
        {
            let mut flags = self.cancel_flags.lock().unwrap();
            flags.insert(model_id.clone(), cancel_token.clone());
        }

        let mut cleanup = DownloadCleanup {
            available_models: &self.available_models,
            cancel_flags: &self.cancel_flags,
            model_id: model_id.clone(),
            disarmed: false,
        };

        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let partial = partial_path_of(&dest);
        let catalog_file =
            crate::catalog::file_in_catalog(&filename, Some(&repo_id)).map(|(_, f)| f);
        let expected_size = catalog_file.map(|f| f.size_bytes);
        let expected_sha256 = catalog_file.and_then(|f| f.sha256.clone());
        let url = match catalog_file.and_then(|f| f.url.clone()) {
            Some(url) => url,
            None => format!("https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"),
        };
        info!(
            "Downloading {} from {} into {}",
            model_id,
            url,
            dest.display()
        );

        // A dropped connection, a 429 or a CDN blip should not fail the whole
        // download: every attempt resumes from the `.partial` the previous one
        // left, so a retry only fetches what is still missing.
        const ATTEMPTS: u32 = 4;
        let mut attempt: u32 = 1;
        let hf_error = loop {
            match self
                .download_http_resumable(
                    &model_id,
                    &url,
                    &partial,
                    expected_size,
                    expected_sha256.as_deref(),
                    &cancel_token,
                )
                .await
            {
                Ok(HttpDownloadOutcome::Cancelled) => {
                    // The partial stays for a later resume; the guard resets
                    // is_downloading, and `cancel_download` already emitted
                    // `model-download-cancelled`.
                    info!("Download cancelled for: {}", model_id);
                    return Ok(());
                }
                Ok(HttpDownloadOutcome::Completed) => break None,
                Err(e) if attempt >= ATTEMPTS => break Some(e),
                Err(e) => {
                    let delay = Duration::from_secs(1_u64 << attempt);
                    warn!(
                        "Download attempt {}/{} failed for {}: {:#}; resuming in {}s",
                        attempt,
                        ATTEMPTS,
                        model_id,
                        e,
                        delay.as_secs()
                    );
                    tokio::select! {
                        _ = tokio::time::sleep(delay) => {}
                        _ = cancel_token.cancelled() => {
                            info!("Download cancelled for: {}", model_id);
                            return Ok(());
                        }
                    }
                    attempt += 1;
                }
            }
        };

        if let Some(hf_error) = hf_error {
            error!(
                "Download failed for {} from {} after {} attempt(s): {:#}",
                model_id, url, attempt, hf_error
            );
            let mirrors = crate::catalog::mirror_fallbacks(&model_id);
            if mirrors.is_empty() {
                return Err(anyhow::anyhow!(
                    "Download failed after {} attempt(s): {}",
                    attempt,
                    hf_error
                ));
            }
            let mut completed = false;
            for mirror in &mirrors {
                info!("Falling back to mirror for {}: {}", model_id, mirror.url);
                match self
                    .download_from_mirror(&model_id, &dest, mirror, cancel_token.clone())
                    .await
                {
                    Ok(true) => {
                        completed = true;
                        break;
                    }
                    Ok(false) => {
                        info!("Mirror download cancelled for: {}", model_id);
                        return Ok(());
                    }
                    Err(e) => {
                        warn!(
                            "Mirror download failed for {} from {}: {:?}",
                            model_id, mirror.url, e
                        );
                    }
                }
            }
            if !completed {
                return Err(anyhow::anyhow!(
                    "Download failed from its own host ({}) and {} mirror(s)",
                    hf_error,
                    mirrors.len()
                ));
            }
        } else {
            fs::rename(&partial, &dest)?;
        }

        cleanup.disarmed = true;
        self.update_download_status()?;
        self.cancel_flags.lock().unwrap().remove(&model_id);
        let _ = self.app_handle.emit(ModelDownloadComplete::NAME, &model_id);
        info!("Model {} downloaded to {}", model_id, dest.display());
        Ok(())
    }

    /// Direct-HTTP download of a catalog model's file from a mirror to `dest`
    /// (its place in the models folder), resuming the same `.partial` the
    /// Hugging Face attempts left. Returns `Ok(true)` on completion, `Ok(false)`
    /// if cancelled (partial kept).
    async fn download_from_mirror(
        &self,
        model_id: &str,
        dest: &Path,
        mirror: &crate::catalog::MirrorFile,
        cancel_token: CancellationToken,
    ) -> Result<bool> {
        if dest.exists() {
            return Ok(true);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let partial_path = partial_path_of(dest);

        match self
            .download_http_resumable(
                model_id,
                &mirror.url,
                &partial_path,
                Some(mirror.size_bytes),
                Some(&mirror.sha256),
                &cancel_token,
            )
            .await?
        {
            HttpDownloadOutcome::Cancelled => Ok(false),
            HttpDownloadOutcome::Completed => {
                fs::rename(&partial_path, dest)?;
                info!(
                    "Mirror download of {} completed and verified ({:?})",
                    model_id, dest
                );
                Ok(true)
            }
        }
    }

    /// Registers a specific quantization variant of a catalog model in
    /// [`Self::available_models`] (if not already present) and then delegates
    /// to [`Self::download_model`]. This lets users pick a non-default quant
    /// (e.g. Q5_K_M instead of Q4_K_M) from the UI.
    pub async fn download_catalog_quant(&self, model_id: &str) -> Result<()> {
        let (repo_id, filename) = model_id
            .rsplit_once('/')
            .ok_or_else(|| anyhow::anyhow!("Invalid model id: {}", model_id))?;

        let (descriptor, file) = crate::catalog::file_in_catalog(filename, Some(repo_id))
            .ok_or_else(|| anyhow::anyhow!("Model '{}' is not a catalog model", model_id))?;

        // Register the quant variant so the download pipeline recognises it.
        {
            let info = descriptor.to_model_info_for_file(file, &DiskStatus::default());
            let mut models = self.available_models.lock().unwrap();
            models.entry(model_id.to_string()).or_insert(info);
        }

        self.download_model(model_id).await
    }

    pub async fn download_model(&self, model_id: &str) -> Result<()> {
        let model_info = {
            let models = self.available_models.lock().unwrap();
            models.get(model_id).cloned()
        };

        let model_info =
            model_info.ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        let (url, expected_sha256) = match &model_info.source {
            ModelSource::Url { url, sha256 } => (url.clone(), sha256.clone()),
            ModelSource::HuggingFace { repo_id, revision } => {
                return self
                    .download_hf_model(&model_info, repo_id.clone(), revision.clone())
                    .await;
            }
            ModelSource::Local => {
                return Err(anyhow::anyhow!("No download source for model"));
            }
        };
        let model_path = self.models_dir.join(&model_info.filename);
        let partial_path = self
            .models_dir
            .join(format!("{}.partial", model_info.filename));

        // Don't download if complete version already exists
        if model_path.exists() {
            // Clean up any partial file that might exist
            if partial_path.exists() {
                let _ = fs::remove_file(&partial_path);
            }
            self.update_download_status()?;
            return Ok(());
        }

        // Mark as downloading
        {
            let mut models = self.available_models.lock().unwrap();
            if let Some(model) = models.get_mut(model_id) {
                model.is_downloading = true;
            }
        }

        // Create cancellation token for this download
        let cancel_token = CancellationToken::new();
        {
            let mut flags = self.cancel_flags.lock().unwrap();
            flags.insert(model_id.to_string(), cancel_token.clone());
        }

        // Guard ensures is_downloading and cancel_flags are cleaned up on every
        // error path. Disarmed only on success (which sets is_downloaded = true).
        let mut cleanup = DownloadCleanup {
            available_models: &self.available_models,
            cancel_flags: &self.cancel_flags,
            model_id: model_id.to_string(),
            disarmed: false,
        };

        // URL sources carry no authoritative size, so the helper falls back to
        // the server's content-length for progress and completeness checks.
        match self
            .download_http_resumable(
                model_id,
                &url,
                &partial_path,
                None,
                expected_sha256.as_deref(),
                &cancel_token,
            )
            .await?
        {
            HttpDownloadOutcome::Cancelled => {
                info!("Download cancelled for: {}", model_id);
                // Keep partial file for resume functionality.
                // Guard handles is_downloading + cancel_flags cleanup on drop.
                return Ok(());
            }
            HttpDownloadOutcome::Completed => {}
        }
        // Move the completed download to its final location
        fs::rename(&partial_path, &model_path)?;

        // Disarm the guard — success path does its own cleanup because it
        // additionally sets is_downloaded = true.
        cleanup.disarmed = true;
        {
            let mut models = self.available_models.lock().unwrap();
            if let Some(model) = models.get_mut(model_id) {
                model.is_downloading = false;
                model.is_downloaded = true;
                model.partial_size = 0;
            }
        }
        self.cancel_flags.lock().unwrap().remove(model_id);

        // Emit completion event
        let _ = self.app_handle.emit(ModelDownloadComplete::NAME, model_id);

        info!(
            "Successfully downloaded model {} to {:?}",
            model_id, model_path
        );

        Ok(())
    }

    pub fn delete_model(&self, model_id: &str) -> Result<()> {
        debug!("ModelManager: delete_model called for: {}", model_id);

        let model_info = {
            let models = self.available_models.lock().unwrap();
            models.get(model_id).cloned()
        };

        let model_info =
            model_info.ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        debug!("ModelManager: Found model info: {:?}", model_info);

        if let ModelSource::HuggingFace { repo_id, .. } = &model_info.source {
            // Only this entry's own file, every cached copy of it (upstream
            // `93c9ee0`). Other quants of the repo are separate entries:
            // deleting the default must not take a Q4_K_M the user also
            // downloaded with it, which removing the whole repo folder did.
            // Per product decision this hard-removes from every HF cache,
            // including one shared with other apps. A file that cannot be
            // removed (in use on Windows, permissions) fails the delete so the
            // UI says so; copies removed before it stay removed.
            let removal = (|| -> std::io::Result<bool> {
                let mut deleted = Self::delete_hf_cache_file(repo_id, &model_info.filename)?;
                // Its own place (models/<id>), a top-level copy (an older mirror
                // download or a manual drop-in), and the resumable partial next
                // to each.
                let own = local_model_path(&self.models_dir, &model_info.id);
                let top = self.models_dir.join(&model_info.filename);
                let mut paths: Vec<PathBuf> = own
                    .iter()
                    .flat_map(|path| [path.clone(), partial_path_of(path)])
                    .collect();
                paths.extend([top.clone(), partial_path_of(&top)]);
                for path in &paths {
                    if path.exists() {
                        info!("Deleting model file at: {:?}", path);
                    }
                    deleted |= remove_file_if_present(path)?;
                }
                if let Some(own) = own {
                    remove_empty_parents(&own, &self.models_dir);
                }
                Ok(deleted)
            })();
            // Whatever went, the registry says what is left: the entry reads as
            // downloaded while any copy remains, and an alternate quant (which
            // exists only while its file is on disk) leaves the list once its
            // last copy is gone.
            self.update_download_status()?;
            match removal {
                // Files already missing (e.g. removed outside the app) are not a
                // failure: deleting is idempotent, and the stale "Downloaded"
                // entry is cleared above rather than left stuck.
                Ok(false) => debug!(
                    "ModelManager: no HF cache/model files found on disk for {}; clearing stale entry",
                    model_id
                ),
                Ok(true) => {}
                Err(e) => {
                    let _ = self.app_handle.emit(ModelDeleted::NAME, model_id);
                    return Err(e.into());
                }
            }
            let _ = self.app_handle.emit(ModelDeleted::NAME, model_id);
            return Ok(());
        }

        let model_path = self.models_dir.join(&model_info.filename);
        let partial_path = self
            .models_dir
            .join(format!("{}.partial", model_info.filename));
        debug!("ModelManager: Model path: {:?}", model_path);
        debug!("ModelManager: Partial path: {:?}", partial_path);

        let mut deleted_something = false;

        // The complete model file and a resumable partial, each if present; a
        // failure names the file it could not remove.
        for path in [&model_path, &partial_path] {
            if path.exists() {
                info!("Deleting model file at: {:?}", path);
            }
            deleted_something |= remove_file_if_present(path)?;
        }

        // Files already missing (e.g. removed outside the app) is not a failure —
        // deleting is idempotent, so this still needs to fall through and clear
        // the stale "Downloaded" entry rather than erroring out and leaving it stuck.
        if !deleted_something {
            debug!(
                "ModelManager: no files found on disk for {}; clearing stale entry",
                model_id
            );
        }

        // Custom models should be removed from the list entirely since they
        // have no download URL and can't be re-downloaded
        if model_info.is_custom {
            let mut models = self.available_models.lock().unwrap();
            models.remove(model_id);
            debug!("ModelManager: removed custom model from available models");
        } else {
            // Update download status (marks predefined models as not downloaded)
            self.update_download_status()?;
            debug!("ModelManager: download status updated");
        }

        // Emit event to notify UI
        let _ = self.app_handle.emit(ModelDeleted::NAME, model_id);

        Ok(())
    }

    /// Reconcile a model that was advertised as downloaded but whose path has
    /// since disappeared. This is deliberately narrower than a full rescan: it
    /// only runs after a definitive missing-path check and cannot disturb an
    /// unrelated in-flight download.
    fn mark_model_unavailable(&self, model_id: &str) {
        let removed = {
            let mut models = self.available_models.lock().unwrap();
            let should_remove = models
                .get(model_id)
                .is_some_and(Self::disappears_when_missing);
            if should_remove {
                models.remove(model_id);
                true
            } else if let Some(model) = models.get_mut(model_id) {
                model.is_downloaded = false;
                false
            } else {
                return;
            }
        };

        if removed {
            info!("Removing vanished discovered model '{}'", model_id);
        } else {
            info!("Marking model '{}' as unavailable on disk", model_id);
        }
        // Keep the persisted preference here: an already-loaded engine may
        // still be usable, and re-downloading this model should restore it.
        // Startup and explicit Rescan perform the broader selection cleanup.
        let _ = self.app_handle.emit(ModelsUpdated::NAME, ());
    }

    pub fn get_model_path(&self, model_id: &str) -> Result<PathBuf> {
        let model_info = self
            .get_model_info(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        if !model_info.is_downloaded {
            return Err(anyhow::anyhow!("Model not available: {}", model_id));
        }

        // Ensure we don't return partial files/directories
        if model_info.is_downloading {
            return Err(anyhow::anyhow!(
                "Model is currently downloading: {}",
                model_id
            ));
        }

        if let ModelSource::HuggingFace { repo_id, revision } = &model_info.source {
            // The models folder first. The complete file only ever appears
            // after verification, so a stale `.partial` beside it is leftover
            // noise, not a veto — clear it rather than declaring the model
            // missing.
            if let Some(local_path) =
                local_hf_copy(&self.models_dir, &model_info.id, &model_info.filename)
            {
                let partial_path = partial_path_of(&local_path);
                if partial_path.exists() {
                    let _ = fs::remove_file(&partial_path);
                }
                return Ok(local_path);
            }
            // A copy the startup move could not take out of the HF cache yet.
            if let Some(path) = hf_cached_path(repo_id, revision, &model_info.filename) {
                return Ok(path);
            }
            self.mark_model_unavailable(model_id);
            return Err(anyhow::anyhow!(
                "Complete model file not found in HF cache or models dir: {}",
                model_id
            ));
        }

        let model_path = self.models_dir.join(&model_info.filename);
        let partial_path = self
            .models_dir
            .join(format!("{}.partial", model_info.filename));

        if !model_path.exists() {
            self.mark_model_unavailable(model_id);
            return Err(anyhow::anyhow!(
                "Complete model file not found: {}",
                model_id
            ));
        }
        if partial_path.exists() {
            return Err(anyhow::anyhow!("Model file is incomplete: {}", model_id));
        }
        Ok(model_path)
    }

    pub fn cancel_download(&self, model_id: &str) -> Result<()> {
        debug!("ModelManager: cancel_download called for: {}", model_id);

        // Trigger the cancellation token to stop the download. The HF path
        // aborts its in-flight chunk tasks and unwinds promptly; the URL path
        // observes it on the next chunk of its stream loop.
        {
            let flags = self.cancel_flags.lock().unwrap();
            if let Some(token) = flags.get(model_id) {
                token.cancel();
                info!("Cancellation token triggered for: {}", model_id);
            } else {
                warn!("No active download found for: {}", model_id);
            }
        }

        // Update state immediately for UI responsiveness
        {
            let mut models = self.available_models.lock().unwrap();
            if let Some(model) = models.get_mut(model_id) {
                model.is_downloading = false;
            }
        }

        // Update download status to reflect current state
        self.update_download_status()?;

        // Emit cancellation event so all UI components can clear their state
        let _ = self.app_handle.emit(ModelDownloadCancelled::NAME, model_id);

        info!("Download cancellation initiated for: {}", model_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use tempfile::TempDir;

    /// Lay out one cached file the way hf-hub does: `refs/<rev>` naming a
    /// snapshot folder that holds the file.
    fn add_cached_model(cache: &Path, repo_id: &str, revision: &str, filename: &str) -> PathBuf {
        let repo_dir = cache.join(format!("models--{}", repo_id.replace('/', "--")));
        let snapshot = repo_dir.join("snapshots").join(revision).join(filename);
        fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        fs::write(repo_dir.join("refs").join(revision), revision).unwrap();
        fs::write(&snapshot, b"model").unwrap();
        snapshot
    }

    #[test]
    fn test_delete_removes_every_copy_and_keeps_the_other_quants() {
        // hf-hub's no-symlink layout (Windows without developer mode): the
        // snapshot holds the data itself. Copies at the pin, at an older
        // snapshot and in the pre-portable cache all go; the repo's other
        // quant and its refs stay.
        let active = TempDir::new().unwrap();
        let legacy = TempDir::new().unwrap();
        let dirs = vec![active.path().to_path_buf(), legacy.path().to_path_buf()];
        let repo = "org/model-gguf";
        let q8 = add_cached_model(active.path(), repo, "pin", "model-Q8_0.gguf");
        let q4 = add_cached_model(active.path(), repo, "pin", "model-Q4_K_M.gguf");
        let older = add_cached_model(active.path(), repo, "older", "model-Q8_0.gguf");
        let portable = add_cached_model(legacy.path(), repo, "main", "model-Q8_0.gguf");

        assert!(
            ModelManager::delete_hf_cache_file_in(&dirs, repo, "model-Q8_0.gguf").unwrap(),
            "copies were on disk"
        );
        for copy in [&q8, &older, &portable] {
            assert!(!copy.exists(), "{copy:?} survived");
        }
        assert_eq!(
            hf_cached_path_among(&dirs, repo, "pin", "model-Q8_0.gguf"),
            None,
            "the deleted model still reads as downloaded"
        );
        assert!(q4.is_file(), "the other quant went with it");
        assert!(hf_repo_dir(&q4).unwrap().join("refs").join("pin").is_file());

        // Idempotent: nothing left to remove is not an error.
        assert!(!ModelManager::delete_hf_cache_file_in(&dirs, repo, "model-Q8_0.gguf").unwrap());
    }

    #[cfg(windows)]
    #[test]
    fn test_delete_reports_a_file_it_cant_remove() {
        // A file another handle holds without delete sharing (how a loaded,
        // memory-mapped GGUF looks to the delete) must fail the delete,
        // naming the file, not report success while the model stays on disk.
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        let cache = TempDir::new().unwrap();
        let dirs = vec![cache.path().to_path_buf()];
        let file = add_cached_model(cache.path(), "org/model", "main", "model.gguf");
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(&file)
            .unwrap();

        let result = ModelManager::delete_hf_cache_file_in(&dirs, "org/model", "model.gguf");
        drop(held);

        let err = result.expect_err("a file in use read as deleted");
        assert!(
            err.to_string().contains("model.gguf"),
            "the error does not name the file: {err}"
        );
        assert!(file.exists());
    }

    /// An HF-style cached file: a snapshot symlink to a blob named after its
    /// content, so copies at several revisions can share one blob.
    #[cfg(unix)]
    fn add_cached_blob(cache: &Path, repo_id: &str, commit: &str, filename: &str) -> PathBuf {
        let repo_dir = cache.join(format!("models--{}", repo_id.replace('/', "--")));
        let blob = repo_dir.join("blobs").join("b".repeat(64));
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, b"model").unwrap();
        let pointer = repo_dir.join("snapshots").join(commit).join(filename);
        fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &pointer).unwrap();
        pointer
    }

    #[cfg(unix)]
    #[test]
    fn test_delete_preserves_other_filenames_sharing_a_blob() {
        let cache = TempDir::new().unwrap();
        let dirs = vec![cache.path().to_path_buf()];
        let repo = "someone/model";
        let first = add_cached_blob(cache.path(), repo, "first", "model.gguf");
        let second = add_cached_blob(cache.path(), repo, "second", "model.gguf");
        let other = add_cached_blob(cache.path(), repo, "second", "other.gguf");
        let blob = fs::canonicalize(&other).unwrap();

        assert!(ModelManager::delete_hf_cache_file_in(&dirs, repo, "model.gguf").unwrap());
        assert!(fs::symlink_metadata(first).is_err());
        assert!(fs::symlink_metadata(second).is_err());
        assert!(other.is_file());
        assert!(ModelManager::delete_hf_cache_file_in(&dirs, repo, "other.gguf").unwrap());
        assert!(!blob.exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_delete_reports_a_blob_it_cant_remove() {
        // A symlinked blob in a read-only blobs dir: the pointer stays, so the
        // entry still (correctly) reads as downloaded.
        use std::os::unix::fs::PermissionsExt;
        let lock =
            |dir: &Path, mode| fs::set_permissions(dir, fs::Permissions::from_mode(mode)).unwrap();
        let cache = TempDir::new().unwrap();
        let dirs = vec![cache.path().to_path_buf()];
        let pointer = add_cached_blob(cache.path(), "org/model", "main", "model.gguf");
        let blobs = hf_repo_dir(&pointer).unwrap().join("blobs");
        lock(&blobs, 0o555);
        let result = ModelManager::delete_hf_cache_file_in(&dirs, "org/model", "model.gguf");
        lock(&blobs, 0o755);
        assert!(result.is_err(), "undeletable blob read as {result:?}");
        assert!(pointer.exists(), "pointer removed while its blob stayed");
    }

    #[test]
    fn test_hf_cached_path_falls_back_to_the_pre_portable_cache() {
        let active = TempDir::new().unwrap();
        let legacy = TempDir::new().unwrap();
        let dirs = vec![active.path().to_path_buf(), legacy.path().to_path_buf()];

        // Only in the cache used before portable mode redirected HF_HOME.
        let old = add_cached_model(legacy.path(), "org/model", "main", "model.gguf");
        assert_eq!(
            hf_cached_path_among(&dirs, "org/model", "main", "model.gguf"),
            Some(old)
        );

        // Present in both: the active cache wins.
        let new = add_cached_model(active.path(), "org/model", "main", "model.gguf");
        assert_eq!(
            hf_cached_path_among(&dirs, "org/model", "main", "model.gguf"),
            Some(new)
        );
        assert_eq!(
            hf_cached_path_among(&dirs, "org/model", "main", "missing.gguf"),
            None
        );
    }

    #[test]
    fn test_pick_hf_snapshot_follows_refs_and_survives_without_them() {
        // The normal shape: refs/main names a revision whose file is the commit.
        let repo = TempDir::new().unwrap();
        let refs = repo.path().join("refs");
        fs::create_dir_all(&refs).unwrap();
        let pinned = "a8e6b385d7df7eae9519363e07034a209004797a";
        let other = "0000000000000000000000000000000000000000";
        fs::create_dir_all(repo.path().join("snapshots").join(pinned)).unwrap();
        fs::create_dir_all(repo.path().join("snapshots").join(other)).unwrap();
        fs::write(refs.join("main"), format!("{pinned}\n")).unwrap();

        let (snapshot, revision) = ModelManager::pick_hf_snapshot(repo.path()).unwrap();
        assert_eq!(snapshot, repo.path().join("snapshots").join(pinned));
        assert_eq!(revision, "main");

        // A copy that came in without refs — complete snapshots, nothing naming
        // one of them. The newest has to be it, and its directory name is the
        // revision downstream path resolution needs. The names are chosen so the
        // name tiebreak would pick the wrong one, leaving mtime as the only
        // thing that can get this right.
        let copied = TempDir::new().unwrap();
        let older = copied
            .path()
            .join("snapshots")
            .join("ff00000000000000000000000000000000000000");
        let newer = copied
            .path()
            .join("snapshots")
            .join("00aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        fs::create_dir_all(&older).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::create_dir_all(&newer).unwrap();

        let (snapshot, revision) = ModelManager::pick_hf_snapshot(copied.path()).unwrap();
        assert_eq!(snapshot, newer);
        assert_eq!(revision, "00aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");

        // Nothing to resolve: not a repo folder, and a repo with no snapshots.
        assert!(ModelManager::pick_hf_snapshot(&copied.path().join("refs")).is_none());
        let empty = TempDir::new().unwrap();
        fs::create_dir_all(empty.path().join("snapshots")).unwrap();
        assert!(ModelManager::pick_hf_snapshot(empty.path()).is_none());
    }

    #[test]
    fn test_effective_language_accepts_chinese_script_intent_for_zh_capability() {
        let languages = vec!["zh".to_string()];

        assert_eq!(effective_language("zh-Hans", &languages, false), "zh-Hans");
        assert_eq!(effective_language("zh-Hant", &languages, false), "zh-Hant");
    }

    #[test]
    fn test_effective_language_falls_back_to_canonical_chinese() {
        let languages = vec!["zh-Hant".to_string()];

        assert_eq!(effective_language("auto", &languages, false), "zh");
    }

    #[test]
    fn test_effective_language_resolves_bare_intent_to_concrete_locale() {
        // A model advertising full BCP-47 locales (e.g. Nemotron Streaming):
        // a bare intent must resolve to the exact code the engine expects, not
        // be handed back as the bare form the prompt table may not contain.
        let languages = vec![
            "en-US".to_string(),
            "en-GB".to_string(),
            "es-ES".to_string(),
            "zh-CN".to_string(),
            "ja-JP".to_string(),
        ];

        assert_eq!(effective_language("en", &languages, true), "en-US");
        assert_eq!(effective_language("es", &languages, true), "es-ES");
        // `zh`/`ja` have no bare entry in this model's table; resolve to locale.
        assert_eq!(effective_language("zh", &languages, true), "zh-CN");
        assert_eq!(effective_language("ja", &languages, true), "ja-JP");
        // An unsupported intent still auto-detects when the model can.
        assert_eq!(effective_language("fr", &languages, true), "auto");
    }

    #[test]
    fn test_effective_language_preserves_chinese_script_intent_for_locale_model() {
        // Script intents survive so Simplified/Traditional output conversion
        // still fires, even when the model advertises a regioned Chinese code.
        let languages = vec!["en-US".to_string(), "zh-CN".to_string()];

        assert_eq!(effective_language("zh-Hans", &languages, true), "zh-Hans");
        assert_eq!(effective_language("zh-Hant", &languages, true), "zh-Hant");
    }

    #[test]
    fn test_effective_language_preserves_intent_across_model_code_variants() {
        assert_eq!(effective_language("no", &["nb".to_string()], true), "nb");
        assert_eq!(effective_language("nb", &["no".to_string()], true), "no");
        assert_eq!(effective_language("tl", &["fil".to_string()], true), "fil");
        assert_eq!(effective_language("fil", &["tl".to_string()], true), "tl");
    }

    #[test]
    fn test_effective_language_prefers_exact_norwegian_code() {
        let languages = vec!["no".to_string(), "nb".to_string()];

        assert_eq!(effective_language("nb", &languages, true), "nb");
        assert_eq!(effective_language("no", &languages, true), "no");
    }

    #[test]
    fn test_canonicalize_supported_languages_collapses_chinese_scripts() {
        let languages = canonicalize_supported_languages(
            vec!["en", "zh", "zh-Hans", "zh-Hant", "yue"]
                .into_iter()
                .map(String::from)
                .collect(),
        );

        assert_eq!(languages, vec!["en", "zh", "yue"]);
    }

    fn build_test_gguf_string_metadata(kvs: &[(&str, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, value) in kvs {
            push_gguf_str(&mut out, key);
            out.extend_from_slice(&8u32.to_le_bytes()); // GGUF string value type.
            push_gguf_str(&mut out, value);
        }
        out
    }

    #[test]
    fn test_discover_custom_transcribe_models() {
        let temp_dir = TempDir::new().unwrap();
        let models_dir = temp_dir.path().to_path_buf();

        // Create test .bin files
        let mut custom_file = File::create(models_dir.join("my-custom-model.bin")).unwrap();
        custom_file.write_all(b"fake model data").unwrap();

        let mut another_file = File::create(models_dir.join("whisper_medical_v2.bin")).unwrap();
        another_file.write_all(b"another fake model").unwrap();

        // Custom GGUF model (also supported by transcribe-cpp)
        let mut gguf_file = File::create(models_dir.join("my-gguf-model.gguf")).unwrap();
        gguf_file
            .write_all(&build_test_gguf_string_metadata(&[(
                "general.name",
                "Friendly GGUF Name",
            )]))
            .unwrap();

        // Create files that should be ignored
        File::create(models_dir.join(".hidden-model.bin")).unwrap(); // Hidden file
        File::create(models_dir.join("readme.txt")).unwrap(); // Non-model file
        File::create(models_dir.join("ggml-small.bin")).unwrap(); // Predefined filename
        File::create(models_dir.join("download.bin.partial")).unwrap(); // Partial download
        fs::create_dir(models_dir.join("some-directory.bin")).unwrap(); // Directory

        // Set up available_models with a predefined Whisper model
        let mut models = HashMap::new();
        models.insert(
            "small".to_string(),
            ModelInfo {
                id: "small".to_string(),
                name: "Whisper Small".to_string(),
                description: "Test".to_string(),
                filename: "ggml-small.bin".to_string(),
                source: ModelSource::Url {
                    url: "https://example.com".to_string(),
                    sha256: None,
                },
                size_mb: 100,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: 0.5,
                speed_score: 0.5,
                supports_translation: true,
                is_recommended: false,
                supported_languages: vec!["en".to_string()],
                supports_language_selection: true,
                is_custom: false,
                supports_streaming: false,
                // Legacy entry: preserve the historical "Auto offered" behavior.
                // (Catalog GGUFs and on-disk probes derive this from metadata.)
                supports_language_detection: true,
                native_streaming_latency_kind: None,
            },
        );

        // Discover custom models
        ModelManager::discover_custom_transcribe_models(&models_dir, &mut models).unwrap();

        // Should have discovered 2 custom models (my-custom-model and whisper_medical_v2)
        assert!(models.contains_key("my-custom-model"));
        assert!(models.contains_key("whisper_medical_v2"));

        // Verify custom model properties
        let custom = models.get("my-custom-model").unwrap();
        assert_eq!(custom.name, "My Custom Model");
        assert_eq!(custom.filename, "my-custom-model.bin");
        assert!(matches!(custom.source, ModelSource::Local)); // Custom models have no remote source
        assert!(custom.is_downloaded);
        assert!(custom.is_custom);
        assert!(ModelManager::disappears_when_missing(custom));
        assert_eq!(custom.accuracy_score, 0.0);
        assert_eq!(custom.speed_score, 0.0);
        assert!(custom.supported_languages.is_empty());

        // Verify underscore handling
        let medical = models.get("whisper_medical_v2").unwrap();
        assert_eq!(medical.name, "Whisper Medical V2");

        // Verify .gguf models are discovered too (extension stripped for the id)
        assert!(models.contains_key("my-gguf-model"));
        let gguf = models.get("my-gguf-model").unwrap();
        assert_eq!(gguf.filename, "my-gguf-model.gguf");
        assert_eq!(gguf.name, "Friendly GGUF Name");
        assert!(gguf.is_custom);

        // Should NOT have discovered hidden, non-model, predefined, partial, or directories
        assert!(!models.contains_key(".hidden-model"));
        assert!(!models.contains_key("readme"));
        assert!(!models.contains_key("download.bin"));
        assert!(!models.contains_key("some-directory"));
    }

    #[test]
    fn test_discover_custom_models_empty_dir() {
        let temp_dir = TempDir::new().unwrap();
        let models_dir = temp_dir.path().to_path_buf();

        let mut models = HashMap::new();
        let count_before = models.len();

        ModelManager::discover_custom_transcribe_models(&models_dir, &mut models).unwrap();

        // No new models should be added
        assert_eq!(models.len(), count_before);
    }

    #[test]
    fn test_discover_custom_models_nonexistent_dir() {
        let models_dir = PathBuf::from("/nonexistent/path/that/does/not/exist");

        let mut models = HashMap::new();
        let count_before = models.len();

        // Should not error, just return Ok
        let result = ModelManager::discover_custom_transcribe_models(&models_dir, &mut models);
        assert!(result.is_ok());
        assert_eq!(models.len(), count_before);
    }

    #[test]
    fn test_catalog_quant_rendering() {
        let desc = ModelDescriptor {
            id: "org/repo/model-Q8_0.gguf".to_string(),
            source: ModelSource::HuggingFace {
                repo_id: "org/repo".to_string(),
                revision: "main".to_string(),
            },
            name: "Model".to_string(),
            description: "desc".to_string(),
            caps: CapabilityProbe::default(),
            files: vec![
                QuantFile {
                    filename: "model-Q4_K_M.gguf".to_string(),
                    quant: "Q4_K_M".to_string(),
                    size_bytes: 1,
                    sha256: None,
                    repo: None,
                    revision: None,
                    url: None,
                },
                QuantFile {
                    filename: "model-Q8_0.gguf".to_string(),
                    quant: "Q8_0".to_string(),
                    size_bytes: 2,
                    sha256: None,
                    repo: None,
                    revision: None,
                    url: None,
                },
            ],
            default_quant: Some("Q8_0".to_string()),
            speed_score: 0.5,
            accuracy_score: 0.5,
            recommended_rank: None,
            recommended: true,
        };
        let status = DiskStatus::default();

        // Default quant: plain name, badge intact.
        let default_info = desc.to_model_info(&status);
        assert_eq!(default_info.name, "Model");
        assert!(default_info.is_recommended);

        // Alternate quant: suffixed name, own id, no badge.
        let alt_info = desc.to_model_info_for_file(&desc.files[0], &status);
        assert_eq!(alt_info.id, "org/repo/model-Q4_K_M.gguf");
        assert_eq!(alt_info.name, "Model (Q4_K_M)");
        assert_eq!(alt_info.filename, "model-Q4_K_M.gguf");
        assert!(!alt_info.is_recommended);
        assert!(!alt_info.is_custom);

        // Catalog defaults stay visible for re-download when their file is gone.
        assert!(!ModelManager::disappears_when_missing(&default_info));

        let mut selection_models = HashMap::new();
        selection_models.insert(default_info.id.clone(), default_info.clone());
        assert!(!ModelManager::selected_model_is_available(
            &selection_models,
            &default_info.id
        ));
        selection_models
            .get_mut(&default_info.id)
            .unwrap()
            .is_downloaded = true;
        assert!(ModelManager::selected_model_is_available(
            &selection_models,
            &default_info.id
        ));

        // The default rendered through the per-file path matches to_model_info,
        // so seeded entries and discovered defaults can never diverge.
        let same = desc.to_model_info_for_file(&desc.files[1], &status);
        assert_eq!(same.id, default_info.id);
        assert_eq!(same.name, default_info.name);
        assert_eq!(same.is_recommended, default_info.is_recommended);
    }

    #[test]
    fn test_discover_catalog_alternate_quant_in_models_dir() {
        // A real catalog model with more than one quant.
        let desc = crate::catalog::CATALOG
            .iter()
            .find(|d| d.files.len() > 1)
            .expect("catalog has multi-quant models");
        let default_filename = default_quant_file(&desc.files, desc.default_quant.as_deref())
            .unwrap()
            .filename
            .clone();
        let alt = desc
            .files
            .iter()
            .find(|f| f.filename != default_filename)
            .unwrap();

        let temp_dir = TempDir::new().unwrap();
        // Content is never probed for catalog-matched files, so empty files do.
        fs::write(temp_dir.path().join(&alt.filename), b"").unwrap();
        fs::write(temp_dir.path().join(&default_filename), b"").unwrap();

        let mut models = HashMap::new();
        ModelManager::seed_catalog_models(&mut models);
        let seeded = models.len();
        ModelManager::discover_custom_transcribe_models(temp_dir.path(), &mut models).unwrap();

        // The alternate quant surfaces as a catalog-grade HF entry…
        let ModelSource::HuggingFace { repo_id, .. } = &desc.source else {
            panic!("catalog descriptors are HF-sourced");
        };
        let alt_id = format!("{}/{}", repo_id, alt.filename);
        let info = models.get(&alt_id).expect("alternate quant discovered");
        assert_eq!(info.name, format!("{} ({})", desc.name, alt.quant));
        assert_eq!(info.description, desc.description);
        assert!(info.is_downloaded);
        assert!(!info.is_custom);
        assert!(matches!(info.source, ModelSource::HuggingFace { .. }));
        assert!(ModelManager::disappears_when_missing(info));

        // …while the default-quant file dedups onto its seeded entry: exactly
        // one new id, and no filename-stem custom entries for either file.
        assert_eq!(models.len(), seeded + 1);
        assert!(!models.contains_key(alt.filename.trim_end_matches(".gguf")));
        assert!(!models.contains_key(default_filename.trim_end_matches(".gguf")));
    }

    /// A catalog model hosted in its own repo, with its default file and id.
    fn own_repo_catalog_file() -> (&'static ModelDescriptor, &'static QuantFile, String) {
        let desc = crate::catalog::CATALOG
            .iter()
            .find(|d| d.files.iter().all(|f| f.repo.is_none()))
            .expect("catalog has self-hosted models");
        let file = default_quant_file(&desc.files, desc.default_quant.as_deref()).unwrap();
        let ModelSource::HuggingFace { repo_id, .. } = &desc.source else {
            panic!("catalog descriptors are HF-sourced");
        };
        (desc, file, repo_id.clone())
    }

    /// A catalog file at the top of the models folder moves into its own
    /// place; one whose size is not the catalog's (a custom model sharing the
    /// name) and one whose place is taken stay where they are.
    #[test]
    fn test_tidy_moves_top_level_catalog_files_only_when_they_are_the_catalog_file() {
        let (desc, file, _) = own_repo_catalog_file();
        let id = desc.to_model_info_for_file(file, &DiskStatus::default()).id;

        // The size check reads only the length, so a sparse file stands in
        // for the real model.
        let sized = |path: &Path, len: u64| {
            fs::File::create(path).unwrap().set_len(len).unwrap();
        };

        let dir = tempfile::tempdir().unwrap();
        let top = dir.path().join(&file.filename);
        sized(&top, file.size_bytes);
        fs::write(dir.path().join("unknown.gguf"), b"custom").unwrap();
        assert_eq!(tidy_top_level_catalog_files(dir.path()), 1);
        let dest = local_model_path(dir.path(), &id).unwrap();
        assert!(dest.is_file() && !top.exists());
        assert!(dir.path().join("unknown.gguf").is_file());

        let other_size = tempfile::tempdir().unwrap();
        let top = other_size.path().join(&file.filename);
        sized(&top, file.size_bytes - 1);
        assert_eq!(tidy_top_level_catalog_files(other_size.path()), 0);
        assert!(top.is_file());

        let taken = tempfile::tempdir().unwrap();
        let top = taken.path().join(&file.filename);
        sized(&top, file.size_bytes);
        let dest = local_model_path(taken.path(), &id).unwrap();
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"already here").unwrap();
        assert_eq!(tidy_top_level_catalog_files(taken.path()), 0);
        assert!(top.is_file());
        assert_eq!(fs::read(&dest).unwrap(), b"already here");
    }

    #[test]
    fn test_local_model_path_stays_inside_the_models_folder() {
        let root = Path::new("models");
        assert_eq!(
            local_model_path(root, "org/repo/file.gguf"),
            Some(root.join("org").join("repo").join("file.gguf"))
        );
        for bad in [
            "../escape.gguf",
            "org/../../x.gguf",
            "/abs/x.gguf",
            "single.gguf",
            "",
        ] {
            assert_eq!(local_model_path(root, bad), None, "{bad:?}");
        }
    }

    #[test]
    fn test_adopt_moves_speech_models_out_of_the_cache_and_leaves_the_rest() {
        let temp = TempDir::new().unwrap();
        let cache = temp.path().join("hub");
        let models = temp.path().join("models");
        let (desc, file, repo_id) = own_repo_catalog_file();
        add_cached_model(&cache, &repo_id, "rev1", &file.filename);
        // Another tool's GGUF (an LLM): not a model this app runs.
        let llm = add_cached_model(&cache, "someone/llm-gguf", "rev2", "llm-Q4_K_M.gguf");

        assert_eq!(adopt_hf_cache_models_from(&cache, &models), 1);

        let id = desc.to_model_info_for_file(file, &DiskStatus::default()).id;
        let dest = local_model_path(&models, &id).unwrap();
        assert_eq!(
            fs::read(&dest).unwrap(),
            b"model",
            "moved under its real name"
        );
        assert!(
            !cache.join(hf_repo_folder(&repo_id)).exists(),
            "the emptied cache repo folder is removed"
        );
        assert!(llm.is_file(), "another tool's file is left alone");

        // Nothing left to move the second time.
        assert_eq!(adopt_hf_cache_models_from(&cache, &models), 0);

        // And the app's own layout is what the scan reads back.
        let mut found = HashMap::new();
        ModelManager::discover_local_hf_models(&models, &mut found);
        assert!(
            found.contains_key(&id),
            "{id} discovered in the models folder"
        );
        assert!(found.values().all(|m| !m.is_custom));
    }

    /// A symlink in a test, or `false` where the OS does not let this user
    /// make one (Windows without Developer Mode).
    fn try_symlink(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        let made = std::os::unix::fs::symlink(target, link);
        #[cfg(windows)]
        let made = std::os::windows::fs::symlink_file(target, link);
        made.is_ok()
    }

    /// A snapshot link to a repo blob that is itself a link into a dedup store
    /// at the cache root: the data moves once nothing else reaches it, and the
    /// links and the emptied store folder go with it.
    #[test]
    fn test_adopt_follows_a_blob_link_into_a_dedup_store_unless_shared() {
        let temp = TempDir::new().unwrap();
        let cache = temp.path().join("hub");
        let models = temp.path().join("models");
        let (desc, file, repo_id) = own_repo_catalog_file();
        let repo = cache.join(hf_repo_folder(&repo_id));
        let store = cache.join("blobs").join("02");
        fs::create_dir_all(&store).unwrap();
        let data = store.join("02data");
        fs::write(&data, b"model").unwrap();
        fs::create_dir_all(repo.join("blobs")).unwrap();
        let snapshot = repo.join("snapshots").join("rev1");
        fs::create_dir_all(&snapshot).unwrap();
        // Relative targets with the OS separator, as the Hugging Face client
        // writes them (a `/` in a relative target does not resolve on Windows).
        let up_two = |rest: &[&str]| {
            rest.iter()
                .fold(PathBuf::from("..").join(".."), |p, s| p.join(s))
        };
        if !try_symlink(
            &up_two(&["blobs", "02", "02data"]),
            &repo.join("blobs").join("7f"),
        ) {
            eprintln!("skipped: this user cannot create symlinks");
            return;
        }
        assert!(try_symlink(
            &up_two(&["blobs", "7f"]),
            &snapshot.join(&file.filename)
        ));
        // Another tool's file reaching the same data.
        let other = cache
            .join("models--someone--else")
            .join("snapshots")
            .join("r");
        fs::create_dir_all(&other).unwrap();
        assert!(try_symlink(&data, &other.join("shared.bin")));

        assert_eq!(adopt_hf_cache_models_from(&cache, &models), 0);
        assert!(data.is_file(), "shared data stays in the cache");

        fs::remove_file(other.join("shared.bin")).unwrap();
        assert_eq!(adopt_hf_cache_models_from(&cache, &models), 1);
        let id = desc.to_model_info_for_file(file, &DiskStatus::default()).id;
        let dest = local_model_path(&models, &id).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"model");
        assert!(!data.exists());
        assert!(!store.exists(), "the emptied store folder is removed");
        assert!(!repo.exists(), "the emptied repo folder is removed");
    }

    #[test]
    fn test_adopt_drops_a_cache_copy_the_models_folder_already_has() {
        let temp = TempDir::new().unwrap();
        let cache = temp.path().join("hub");
        let models = temp.path().join("models");
        let (desc, file, repo_id) = own_repo_catalog_file();
        let cached = add_cached_model(&cache, &repo_id, "rev1", &file.filename);
        let id = desc.to_model_info_for_file(file, &DiskStatus::default()).id;
        let dest = local_model_path(&models, &id).unwrap();
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"MODEL").unwrap();

        assert_eq!(adopt_hf_cache_models_from(&cache, &models), 0);
        assert!(!cached.exists(), "the spare cache copy is removed");
        assert_eq!(
            fs::read(&dest).unwrap(),
            b"MODEL",
            "the folder's copy is kept"
        );
    }

    #[test]
    fn test_delete_leaves_no_empty_publisher_folder() {
        let temp = TempDir::new().unwrap();
        let models = temp.path().join("models");
        let file = models.join("org").join("repo").join("m.gguf");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, b"").unwrap();
        fs::write(models.join("keep.gguf"), b"").unwrap();
        fs::remove_file(&file).unwrap();
        remove_empty_parents(&file, &models);
        assert!(!models.join("org").exists());
        assert!(
            models.join("keep.gguf").is_file(),
            "the models folder itself stays"
        );
    }

    fn push_gguf_str(out: &mut Vec<u8>, val: &str) {
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    }

    fn write_synthetic_gguf(path: &Path, arch: &str, languages: &[&str]) {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // magic "GGUF"
        out.extend_from_slice(&3u32.to_le_bytes()); // version
        out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&2u64.to_le_bytes()); // kv_count
        // general.architecture : string
        push_gguf_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_gguf_str(&mut out, arch);
        // general.languages : array<string>
        push_gguf_str(&mut out, "general.languages");
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&8u32.to_le_bytes()); // elem STRING
        out.extend_from_slice(&(languages.len() as u64).to_le_bytes());
        for l in languages {
            push_gguf_str(&mut out, l);
        }
        fs::write(path, out).unwrap();
    }

    #[test]
    fn test_discover_hf_cache_models_filters_by_arch() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        // ASR repo: a whisper gguf -> should be discovered.
        let repo = root.join("models--handy-computer--whisper-test");
        fs::create_dir_all(repo.join("snapshots").join("abc123")).unwrap();
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::write(repo.join("refs").join("main"), "abc123").unwrap();
        write_synthetic_gguf(
            &repo
                .join("snapshots")
                .join("abc123")
                .join("whisper-q8.gguf"),
            "whisper",
            &["en", "de"],
        );

        // Non-ASR (llama) gguf -> must be ignored.
        let repo2 = root.join("models--someone--llama-7b");
        fs::create_dir_all(repo2.join("snapshots").join("def456")).unwrap();
        fs::create_dir_all(repo2.join("refs")).unwrap();
        fs::write(repo2.join("refs").join("main"), "def456").unwrap();
        write_synthetic_gguf(
            &repo2.join("snapshots").join("def456").join("llama-q8.gguf"),
            "llama",
            &[],
        );

        let mut models = HashMap::new();
        ModelManager::discover_hf_cache_models_in(root, &mut models);

        let id = "handy-computer/whisper-test/whisper-q8.gguf";
        let m = models.get(id).expect("whisper gguf should be discovered");
        assert!(m.is_downloaded);
        assert!(
            matches!(&m.source, ModelSource::HuggingFace { repo_id, revision }
            if repo_id == "handy-computer/whisper-test" && revision == "main")
        );
        assert_eq!(
            m.supported_languages,
            vec!["en".to_string(), "de".to_string()]
        );
        assert!(
            !models.contains_key("someone/llama-7b/llama-q8.gguf"),
            "non-ASR gguf must be ignored"
        );
    }

    #[test]
    fn nemotron_labs_unified_asr_maps_to_parakeet_buffered() {
        assert_eq!(
            native_streaming_latency_kind(
                "handy-computer/nemotron-labs-unified-asr-0.6b-gguf/nemotron-labs-unified-asr-0.6b-Q8_0.gguf"
            ),
            Some(NativeStreamingLatencyKind::ParakeetBuffered)
        );
    }
}
