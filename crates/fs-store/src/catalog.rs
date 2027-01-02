//! Bundled offline model catalog (including TinyASR packs), model path layout,
//! and Hugging Face cache adoption helpers.
//!
//! `catalog.json` is compiled into the binary so the app ships a complete
//! catalog with zero network access.

use crate::gguf::{CapabilityProbe, CapabilityProber, Compatibility, GgufHeaderProber};
use log::{info, warn};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

const CHINESE_LANGUAGE_CODE: &str = "zh";

/// Where a model comes from and how the app obtains it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelSource {
    /// Direct HTTP download from a URL (e.g. TinyASR GitHub release packs).
    Url {
        url: String,
        /// Expected SHA-256 hex digest for integrity verification.
        sha256: Option<String>,
    },
    /// File inside a Hugging Face Hub repo, stored locally at
    /// `<models_dir>/<publisher>/<repo>/<filename>`.
    HuggingFace { repo_id: String, revision: String },
    /// Already present on disk (user-provided custom model).
    Local,
}

/// Which `transcribe-cpp` stream extension a catalog streaming model exposes
/// for low-latency tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeStreamingLatencyKind {
    ParakeetBuffered,
    #[serde(rename = "nemotron_3_5_cache_aware")]
    Nemotron35CacheAware,
    NemotronSpeechCacheAware,
    #[serde(rename = "r2t2_chunk_ms")]
    R2T2ChunkMs,
}

/// Infer the stream-extension family from a model id hint.
#[must_use]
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

/// Whether the engine runs this model on the CPU only.
#[must_use]
pub fn runs_on_cpu_only(model_id: &str) -> bool {
    model_id.to_ascii_lowercase().contains("tinyasr")
}

/// UI-facing model metadata rendered from a [`ModelDescriptor`] plus disk status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub filename: String,
    pub source: ModelSource,
    pub size_mb: u32,
    pub is_downloaded: bool,
    pub is_downloading: bool,
    pub partial_size: u64,
    pub accuracy_score: f32,
    pub speed_score: f32,
    pub supports_translation: bool,
    pub is_recommended: bool,
    pub supported_languages: Vec<String>,
    pub supports_language_selection: bool,
    pub is_custom: bool,
    pub supports_streaming: bool,
    pub supports_language_detection: bool,
    #[serde(default)]
    pub native_streaming_latency_kind: Option<NativeStreamingLatencyKind>,
}

/// One downloadable quantization of a model.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantFile {
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
    /// Hosting HF repo when different from the model's own repo.
    #[serde(default)]
    pub repo: Option<String>,
    /// Pinned revision of `repo`.
    #[serde(default)]
    pub revision: Option<String>,
    /// Direct download URL when not hosted on Hugging Face (e.g. TinyASR).
    #[serde(default)]
    pub url: Option<String>,
}

impl QuantFile {
    /// Where this file is fetched from: direct URL when set, its own HF repo
    /// when set, otherwise the model's source.
    #[must_use]
    pub fn source(&self, model_source: &ModelSource) -> ModelSource {
        if let Some(url) = &self.url {
            return ModelSource::Url {
                url: url.clone(),
                sha256: self.sha256.clone(),
            };
        }
        match (&self.repo, &self.revision) {
            (Some(repo_id), Some(revision)) => ModelSource::HuggingFace {
                repo_id: repo_id.clone(),
                revision: revision.clone(),
            },
            _ => model_source.clone(),
        }
    }
}

/// Live on-disk state combined with a static [`ModelDescriptor`].
#[derive(Debug, Clone, Default)]
pub struct DiskStatus {
    pub is_downloaded: bool,
    pub is_downloading: bool,
    pub partial_size: u64,
}

/// Normalized static specification for a bundled catalog model.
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
    pub recommended_rank: Option<u32>,
    pub recommended: bool,
}

impl ModelDescriptor {
    /// The declared default quant, else the first listed file.
    #[must_use]
    pub fn default_file(&self) -> Option<&QuantFile> {
        default_quant_file(&self.files, self.default_quant.as_deref())
    }

    /// Render a [`ModelInfo`] for the default quant combined with `status`.
    #[must_use]
    pub fn to_model_info(&self, status: &DiskStatus) -> ModelInfo {
        self.render_model_info(self.default_file(), status)
    }

    /// Render a [`ModelInfo`] for a specific quant `file` combined with `status`.
    #[must_use]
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
                format!("{repo_id}/{}", f.filename)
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
            is_custom: false,
            supports_streaming: self.caps.supports_streaming.unwrap_or(false),
            supports_language_detection: self.caps.supports_language_detect.unwrap_or(false),
            native_streaming_latency_kind: native_streaming_latency_kind(&self.id),
        }
    }
}

fn default_quant_file<'a>(
    files: &'a [QuantFile],
    default_quant: Option<&str>,
) -> Option<&'a QuantFile> {
    files
        .iter()
        .find(|f| Some(f.quant.as_str()) == default_quant)
        .or_else(|| files.first())
}

fn recognition_language(language: &str) -> &str {
    match language {
        "zh-Hans" | "zh-Hant" => CHINESE_LANGUAGE_CODE,
        other => other,
    }
}

fn base_language(language: &str) -> &str {
    language.split(&['-', '_'][..]).next().unwrap_or(language)
}

/// Canonical language code used only for cross-family intent matching.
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

/// The model's own code matching `language`, if supported.
#[must_use]
pub fn supported_code<'a>(language: &str, supported_languages: &'a [String]) -> Option<&'a String> {
    supported_languages
        .iter()
        .find(|code| base_language(code) == base_language(language))
        .or_else(|| {
            supported_languages
                .iter()
                .find(|code| canonical_language_code(code) == canonical_language_code(language))
        })
}

/// Concrete fallback language when a model cannot auto-detect.
#[must_use]
pub fn fallback_language(preferred: &[String], supported_languages: &[String]) -> String {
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
        .map(|language| recognition_language(language).to_owned())
        .unwrap_or_else(|| "auto".to_owned())
}

fn canonicalize_supported_languages(languages: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut canonical = Vec::with_capacity(languages.len());
    for language in languages {
        let language = recognition_language(&language).to_owned();
        if seen.insert(language.clone()) {
            canonical.push(language);
        }
    }
    canonical
}

/// Resolve user language intent (`"auto"` or code) against a model's capabilities.
#[must_use]
pub fn effective_language(
    intent: &str,
    supported_languages: &[String],
    supports_language_detection: bool,
) -> String {
    if supported_languages.is_empty() {
        return intent.to_owned();
    }
    if intent != "auto"
        && let Some(code) = supported_code(intent, supported_languages)
    {
        if intent == "zh-Hans" || intent == "zh-Hant" {
            return intent.to_owned();
        }
        return code.clone();
    }
    if supports_language_detection {
        return "auto".to_owned();
    }
    if let Some(en) = supported_languages
        .iter()
        .find(|language| base_language(language) == "en")
    {
        return en.clone();
    }
    recognition_language(&supported_languages[0]).to_owned()
}

// ---------------------------------------------------------------------------
// Bundled catalog.json
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CatalogRoot {
    #[serde(default)]
    mirrors: Vec<String>,
    models: Vec<CatalogModel>,
}

#[derive(Deserialize)]
struct CatalogModel {
    id: String,
    revision: Option<String>,
    name: String,
    description: String,
    architecture: Option<String>,
    languages: Vec<String>,
    capabilities: CatalogCaps,
    speed_score: Option<f32>,
    accuracy_score: Option<f32>,
    files: Vec<QuantFile>,
    default_quant: Option<String>,
    recommended_rank: Option<u32>,
    #[serde(default)]
    recommended: bool,
}

#[derive(Deserialize)]
struct CatalogCaps {
    streaming: bool,
    translate: bool,
    lang_detect: bool,
}

impl From<&CatalogModel> for ModelDescriptor {
    fn from(m: &CatalogModel) -> Self {
        let default_filename = default_quant_file(&m.files, m.default_quant.as_deref())
            .map(|f| f.filename.clone())
            .unwrap_or_default();

        Self {
            id: format!("{}/{}", m.id, default_filename),
            source: ModelSource::HuggingFace {
                repo_id: m.id.clone(),
                revision: m.revision.clone().unwrap_or_else(|| "main".to_owned()),
            },
            name: m.name.clone(),
            description: m.description.clone(),
            caps: CapabilityProbe {
                verdict: Compatibility::Compatible,
                display_name: None,
                architecture: m.architecture.clone(),
                variant: None,
                languages: Some(m.languages.clone()),
                supports_streaming: Some(m.capabilities.streaming),
                supports_translation: Some(m.capabilities.translate),
                supports_language_detect: Some(m.capabilities.lang_detect),
            },
            files: m.files.clone(),
            default_quant: m.default_quant.clone(),
            speed_score: m.speed_score.unwrap_or(0.0) / 100.0,
            accuracy_score: m.accuracy_score.unwrap_or(0.0) / 100.0,
            recommended_rank: m.recommended_rank,
            recommended: m.recommended,
        }
    }
}

static ROOT: LazyLock<CatalogRoot> = LazyLock::new(|| {
    serde_json::from_str(include_str!("catalog.json"))
        .expect("bundled catalog.json must be valid JSON matching the catalog schema")
});

static CATALOG: LazyLock<Vec<ModelDescriptor>> =
    LazyLock::new(|| ROOT.models.iter().map(ModelDescriptor::from).collect());

static RANK_BY_ID: LazyLock<HashMap<String, u32>> = LazyLock::new(|| {
    CATALOG
        .iter()
        .filter_map(|d| d.recommended_rank.map(|r| (d.id.clone(), r)))
        .collect()
});

/// All bundled catalog model descriptors.
#[must_use]
pub fn catalog() -> &'static [ModelDescriptor] {
    CATALOG.as_slice()
}

/// Canonical Hugging Face resolve URL for a pinned repo file.
#[must_use]
pub fn hf_resolve_url(repo_id: &str, revision: &str, filename: &str) -> String {
    format!("https://huggingface.co/{repo_id}/resolve/{revision}/{filename}")
}

/// A mirror copy of a catalog model file with its mandatory SHA-256 trust anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirrorFile {
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
}

/// Ordered mirror URLs for any listed quant of a catalog model.
#[must_use]
pub fn mirror_fallbacks(model_id: &str) -> Vec<MirrorFile> {
    let Some((m, file)) = ROOT.models.iter().find_map(|m| {
        m.files
            .iter()
            .find(|f| format!("{}/{}", m.id, f.filename) == model_id)
            .map(|f| (m, f))
    }) else {
        return Vec::new();
    };
    let (repo, revision) = match (file.repo.as_deref(), file.revision.as_deref()) {
        (Some(repo), Some(revision)) => (repo, revision),
        _ => match m.revision.as_deref() {
            Some(revision) => (m.id.as_str(), revision),
            None => return Vec::new(),
        },
    };
    let Some(sha256) = file.sha256.as_deref() else {
        return Vec::new();
    };
    ROOT.mirrors
        .iter()
        .map(|base| MirrorFile {
            url: format!(
                "{}/{}/{}/{}",
                base.trim_end_matches('/'),
                repo,
                revision,
                file.filename
            ),
            sha256: sha256.to_owned(),
            size_bytes: file.size_bytes,
        })
        .collect()
}

/// Look up the catalog descriptor and `files[]` entry owning `filename`.
#[must_use]
pub fn file_in_catalog(
    filename: &str,
    repo_id: Option<&str>,
) -> Option<(&'static ModelDescriptor, &'static QuantFile)> {
    CATALOG.iter().find_map(|d| {
        let file = d.files.iter().find(|f| f.filename == filename)?;
        let repo_matches = |repo: &str| {
            file.repo.as_deref() == Some(repo)
                || matches!(&d.source, ModelSource::HuggingFace { repo_id: r, .. } if r == repo)
        };
        repo_id.is_none_or(repo_matches).then_some((d, file))
    })
}

/// Registry id (`"{repo_id}/{default filename}"`) for `repo_id`, if catalogued.
#[must_use]
pub fn default_id_for_repo(repo_id: &str) -> Option<String> {
    CATALOG
        .iter()
        .find(|d| matches!(&d.source, ModelSource::HuggingFace { repo_id: r, .. } if r == repo_id))
        .map(|d| d.id.clone())
}

/// Recommended sort rank (lower = higher priority; `u32::MAX` when unranked).
#[must_use]
pub fn rank_of(model_id: &str) -> u32 {
    RANK_BY_ID.get(model_id).copied().unwrap_or(u32::MAX)
}

// ---------------------------------------------------------------------------
// Local model layout & Hugging Face cache adoption
// ---------------------------------------------------------------------------

/// Canonical local storage path `<models_dir>/<publisher>/<repo>/<file>`.
/// Returns `None` if `model_id` attempts traversal or does not have at least
/// two normal path components.
#[must_use]
pub fn local_model_path(models_dir: &Path, model_id: &str) -> Option<PathBuf> {
    let relative = Path::new(model_id);
    let plain = relative.components().count() >= 2
        && relative
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    plain.then(|| models_dir.join(relative))
}

/// Resumable partial download path beside `path`: `<filename>.partial`.
#[must_use]
pub fn partial_path_of(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".partial");
    path.with_file_name(name)
}

/// Existing local copy of a model: `<models_dir>/<model_id>`, falling back to
/// `<models_dir>/<filename>` for pre-layout mirror downloads or drop-ins.
#[must_use]
pub fn local_hf_copy(models_dir: &Path, model_id: &str, filename: &str) -> Option<PathBuf> {
    local_model_path(models_dir, model_id)
        .filter(|path| path.is_file())
        .or_else(|| Some(models_dir.join(filename)).filter(|path| path.is_file()))
}

/// Shared Hugging Face Hub cache directory honoring `HF_HUB_CACHE` and `HF_HOME`.
#[must_use]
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

/// hf-hub folder name for `repo_id`: `org/name` -> `models--org--name`.
#[must_use]
pub fn hf_repo_folder(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

/// List snapshot directories in `repo_path/snapshots/`, newest modified first.
#[must_use]
pub fn hf_snapshots_newest_first(repo_path: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(repo_path.join("snapshots")) else {
        return Vec::new();
    };
    let mut snapshots: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            let meta = e.metadata().ok()?;
            meta.is_dir()
                .then(|| (meta.modified().unwrap_or(std::time::UNIX_EPOCH), path))
        })
        .collect();
    snapshots.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    snapshots.into_iter().map(|(_, path)| path).collect()
}

/// Resolve a Hugging Face cached file inside `cache_dir` (pin, `main`, then newest snapshot).
#[must_use]
pub fn hf_cached_path_in(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    filename: &str,
) -> Option<PathBuf> {
    let repo_path = cache_dir.join(hf_repo_folder(repo_id));
    let resolve_commit = |rev: &str| -> Option<String> {
        if rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()) {
            Some(rev.to_owned())
        } else {
            fs::read_to_string(repo_path.join("refs").join(rev))
                .ok()
                .map(|s| s.trim().to_owned())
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
    hf_snapshots_newest_first(&repo_path)
        .into_iter()
        .map(|snapshot| snapshot.join(filename))
        .find(|path| path.exists())
}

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

fn remove_file_if_present(path: &Path) -> std::io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(std::io::Error::new(
            e.kind(),
            format!("couldn't remove {}: {e}", path.display()),
        )),
    }
}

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
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(false)
}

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
    let blobs = fs::canonicalize(repo_dir.join("blobs"))?;
    if blob.parent() != Some(blobs.as_path())
        || blob_is_shared(&repo_dir.join("snapshots"), &blob, deleting)?
    {
        return Ok(None);
    }
    Ok(Some(blob))
}

fn link_key(link: &Path) -> Option<PathBuf> {
    Some(
        fs::canonicalize(link.parent()?)
            .ok()?
            .join(link.file_name()?),
    )
}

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
        } else if kind.is_symlink() {
            if link_key(&path).is_some_and(|k| ours.contains(&k)) {
                continue;
            }
            if fs::canonicalize(&path).is_ok_and(|target| target == data) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn cached_data_of(
    pointer: &Path,
    cache_dir: &Path,
) -> std::io::Result<Option<(PathBuf, Vec<PathBuf>)>> {
    if !fs::symlink_metadata(pointer)?.file_type().is_symlink() {
        return Ok(Some((pointer.to_path_buf(), Vec::new())));
    }
    let only_this = HashSet::from([pointer.to_path_buf()]);
    if let Some(blob) = unshared_blob(pointer, &only_this)? {
        return Ok(Some((blob, vec![pointer.to_path_buf()])));
    }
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

fn remove_links(links: &[PathBuf], data: &Path) {
    for link in links {
        if link != data {
            let _ = remove_file_if_present(link);
        }
    }
}

fn adopt_cached_file(pointer: &Path, dest: &Path, cache_dir: &Path) -> std::io::Result<bool> {
    if dest.is_file() {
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
    let (data, links) = cached_data_of(pointer, cache_dir)?
        .ok_or_else(|| std::io::Error::other("blob is shared with another cache entry"))?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(&data, dest)?;
    remove_links(&links, &data);
    Ok(true)
}

fn remove_repo_if_empty(repo_path: &Path) {
    let has_files = hf_snapshots_newest_first(repo_path).iter().any(|snap| {
        fs::read_dir(snap)
            .map(|mut it| it.next().is_some())
            .unwrap_or(true)
    });
    if !has_files {
        let _ = fs::remove_dir_all(repo_path);
    }
}

/// Move compatible ASR GGUF models out of `cache_dir` into
/// `<models_dir>/<publisher>/<repo>/<file>`. Leaves unrelated LLMs/TTS models
/// untouched. Returns the number of files moved.
pub fn adopt_hf_cache_models_from(cache_dir: &Path, models_dir: &Path) -> usize {
    let Ok(repos) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut moved = 0;
    for repo in repos.flatten() {
        let folder = repo.file_name().to_string_lossy().into_owned();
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
                let fname = file.file_name().to_string_lossy().into_owned();
                if !fname.ends_with(".gguf") {
                    continue;
                }
                let pointer = file.path();
                let data_present = pointer.exists();
                let model_id = if let Some((desc, quant)) = file_in_catalog(&fname, Some(&repo_id))
                {
                    desc.to_model_info_for_file(quant, &DiskStatus::default())
                        .id
                } else if data_present
                    && GgufHeaderProber.probe_file(&pointer).verdict == Compatibility::Compatible
                {
                    format!("{repo_id}/{fname}")
                } else {
                    continue;
                };
                touched = true;
                if !data_present {
                    if fs::remove_file(&pointer).is_ok() {
                        info!("Removed broken HF cache link: {}", pointer.display());
                    }
                    continue;
                }
                let Some(dest) = local_model_path(models_dir, &model_id) else {
                    continue;
                };
                match adopt_cached_file(&pointer, &dest, cache_dir) {
                    Ok(true) => {
                        moved += 1;
                        info!("Adopted {} into {}", model_id, dest.display());
                    }
                    Ok(false) => {}
                    Err(e) => warn!(
                        "Left {} in HF cache ({e}); it stays usable from there",
                        model_id
                    ),
                }
            }
        }
        if touched {
            remove_repo_if_empty(&repo_path);
        }
    }
    moved
}

/// Move top-level catalog GGUF files matching their exact catalog byte size into
/// `<models_dir>/<publisher>/<repo>/<file>`. Returns the number of files moved.
pub fn tidy_top_level_catalog_files(models_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(models_dir) else {
        return 0;
    };
    let mut moved = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let fname = entry.file_name().to_string_lossy().into_owned();
        if !fname.ends_with(".gguf") || !path.is_file() {
            continue;
        }
        let Some((desc, quant)) = file_in_catalog(&fname, None) else {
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
                info!("Moved {fname} into {}", dest.display());
            }
            Err(e) => warn!("Left {fname} at top of models folder ({e})"),
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufValue, KNOWN_ARCHES};
    use std::collections::BTreeSet;

    #[test]
    fn catalog_parses_unique_known_asr_models_with_mirrors() {
        let list = catalog();
        assert!(!list.is_empty());

        let mut ids: Vec<&str> = list.iter().map(|d| d.id.as_str()).collect();
        ids.sort_unstable();
        let before = ids.len();
        ids.dedup();
        assert_eq!(before, ids.len(), "catalog ids must be unique");

        const NON_ASR: &[&str] = &[
            "sortformer",
            "nemotron3_diar",
            "silero_vad",
            "smart_turn",
            "ecapa_tdnn",
            "sava",
        ];
        for d in list {
            assert!((0.0..=1.0).contains(&d.speed_score));
            assert!((0.0..=1.0).contains(&d.accuracy_score));
            assert!(
                d.caps
                    .architecture
                    .as_deref()
                    .is_none_or(|a| !NON_ASR.contains(&a))
            );
            let mirrors = mirror_fallbacks(&d.id);
            assert!(!mirrors.is_empty(), "{}: missing mirrors", d.id);
            for m in mirrors {
                assert_eq!(m.sha256.len(), 64);
                assert!(m.size_bytes > 0);
                assert!(m.url.starts_with("https://"));
            }
        }

        let missing: BTreeSet<&str> = list
            .iter()
            .filter_map(|d| d.caps.architecture.as_deref())
            .filter(|arch| !KNOWN_ARCHES.contains(arch))
            .collect();
        assert!(missing.is_empty(), "missing KNOWN_ARCHES: {missing:?}");
    }

    #[test]
    fn tinyasr_packs_are_catalogued_with_github_release_urls() {
        const RELEASE: &str =
            "https://github.com/NairoDorian/transcribe.cpp/releases/download/0.6.0-fork.1";
        for (pack, languages) in [
            ("en-es-it-pt", &["en", "es", "it", "pt"][..]),
            ("en-ru-uk", &["en", "ru", "uk"][..]),
            ("fr-de", &["fr", "de"][..]),
        ] {
            let filename = format!("tinyasr-{pack}-Q8_0.gguf");
            let repo = format!("Nairod785/tinyasr-{pack}-gguf");
            let expected_url = format!("{RELEASE}/{filename}");
            let (desc, file) = file_in_catalog(&filename, Some(&repo)).expect("tinyasr catalogued");
            assert_eq!(desc.id, format!("{repo}/{filename}"));
            assert_eq!(file.url.as_deref(), Some(expected_url.as_str()));
            assert_eq!(file.sha256.as_deref().map(str::len), Some(64));

            let info = desc.to_model_info(&DiskStatus::default());
            assert_eq!(info.supported_languages, languages);
            assert!(info.supports_streaming);
            assert!(info.supports_language_selection);
            assert!(!info.supports_language_detection);
            assert!(runs_on_cpu_only(&info.id));
            assert!(matches!(
                info.source,
                ModelSource::Url { ref url, sha256: Some(_) } if url == &expected_url
            ));
        }
    }

    #[test]
    fn r2t2_sibling_quants_and_parakeet_variants_present() {
        let model_repo = "davidxifeng/Confucius4-R2T2-gguf";
        let host_repo = "Nairod785/Confucius4-R2T2-1.7B-GGUF";
        let (desc, file) = file_in_catalog("r2t2-1.7b-q4_k_m.gguf", Some(host_repo)).unwrap();
        let info = desc.to_model_info_for_file(file, &DiskStatus::default());
        assert_eq!(info.id, format!("{model_repo}/r2t2-1.7b-q4_k_m.gguf"));
        assert_eq!(
            native_streaming_latency_kind(&info.id),
            Some(NativeStreamingLatencyKind::R2T2ChunkMs)
        );
        assert!(matches!(
            info.source,
            ModelSource::HuggingFace { ref repo_id, ref revision }
            if repo_id == host_repo && revision.len() == 40
        ));

        assert!(
            file_in_catalog(
                "parakeet-ultra-0.6b-Q8_0.gguf",
                Some("Nairod785/parakeet-ultra-gguf")
            )
            .is_some()
        );
        assert!(
            file_in_catalog(
                "parakeet-redux-0.6b-TQ1_Q4_K.gguf",
                Some("Nairod785/parakeet-redux-gguf")
            )
            .is_some()
        );
    }

    #[test]
    fn local_model_path_rejects_traversal() {
        let base = Path::new("/models");
        assert_eq!(
            local_model_path(base, "org/repo/model.gguf"),
            Some(base.join("org").join("repo").join("model.gguf"))
        );
        assert!(local_model_path(base, "single.gguf").is_none());
        assert!(local_model_path(base, "../escape/model.gguf").is_none());
        assert!(local_model_path(base, "/abs/path.gguf").is_none());
    }

    #[test]
    fn adopts_compatible_model_from_hf_cache_and_ignores_llm() {
        let root = std::env::temp_dir().join(format!("fs-store-hf-adopt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cache = root.join("hub");
        let models = root.join("models");

        let asr_snap = cache
            .join("models--acme--my-whisper-gguf")
            .join("snapshots")
            .join("0123456789012345678901234567890123456789");
        let llm_snap = cache
            .join("models--acme--some-llm-gguf")
            .join("snapshots")
            .join("abcdefabcdefabcdefabcdefabcdefabcdefabcd");
        fs::create_dir_all(&asr_snap).unwrap();
        fs::create_dir_all(&llm_snap).unwrap();

        let asr_bytes = crate::gguf::tests::build_gguf(&[(
            "general.architecture",
            GgufValue::String("whisper".into()),
        )]);
        let llm_bytes = crate::gguf::tests::build_gguf(&[(
            "general.architecture",
            GgufValue::String("llama".into()),
        )]);
        fs::write(asr_snap.join("my-whisper-Q8_0.gguf"), asr_bytes).unwrap();
        fs::write(llm_snap.join("some-llm-Q4_K_M.gguf"), llm_bytes).unwrap();

        let moved = adopt_hf_cache_models_from(&cache, &models);
        assert_eq!(moved, 1);
        assert!(
            models
                .join("acme/my-whisper-gguf/my-whisper-Q8_0.gguf")
                .is_file()
        );
        assert!(llm_snap.join("some-llm-Q4_K_M.gguf").is_file());
        let _ = fs::remove_dir_all(&root);
    }
}
