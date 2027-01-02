//! Recall encrypted/plain Markdown note vault.
//!
//! Plain vaults store `.md` files with simple `key: value` YAML-like frontmatter
//! under `notes/`, audio copies under `audio/`, and a rebuildable `index.json`.
//! Encrypted vaults wrap both notes and audio in `.rcl` envelopes via
//! [`crate::recall_crypto`].

use crate::recall_crypto;
use chrono::{Local, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

const KEY_TITLE: &str = "title";
const KEY_CREATED: &str = "created";
const KEY_UPDATED: &str = "updated";
const KEY_TAGS: &str = "tags";
const KEY_SOURCE: &str = "source";
const KEY_AUDIO: &str = "audio";

/// Sub-folder holding note files (`.md` or `.rcl`).
pub const NOTES_SUBDIR: &str = "notes";
/// Sub-folder holding copied audio recordings.
pub const AUDIO_SUBDIR: &str = "audio";
/// Derived, rebuildable metadata cache (removed when encryption is enabled).
pub const INDEX_FILE: &str = "index.json";

const MAX_SLUG_LEN: usize = 80;

static VAULT_OP: Mutex<()> = Mutex::new(());

/// Serialize vault operations so encryption toggles never interleave with writes.
pub fn lock_vault() -> MutexGuard<'static, ()> {
    VAULT_OP.lock().unwrap_or_else(|e| e.into_inner())
}

/// Metadata for one note in the vault.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallNoteMeta {
    pub id: String,
    pub title: String,
    pub created_ms: i64,
    pub updated_ms: i64,
    pub tags: Vec<String>,
    pub word_count: u32,
    pub source: Option<String>,
    pub audio_file: Option<String>,
}

/// Full note opened for reading or editing.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallNoteContent {
    pub meta: RecallNoteMeta,
    pub body: String,
}

/// High-level summary of a vault directory on disk.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallVaultInfo {
    pub root: String,
    pub note_count: u32,
    pub audio_count: u32,
}

/// Tag count entry inside `index.json`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallTagCount {
    pub tag: String,
    pub count: u32,
}

/// Rebuildable vault summary written to `index.json`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallIndex {
    pub generated_ms: i64,
    pub note_count: u32,
    pub tags: Vec<RecallTagCount>,
}

/// Summary returned by [`export_decrypted_vault`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct VaultExportReport {
    pub out_dir: String,
    pub notes_exported: u32,
    pub audio_exported: u32,
}

pub(crate) fn notes_dir(root: &Path) -> PathBuf {
    root.join(NOTES_SUBDIR)
}

fn note_path(root: &Path, id: &str) -> PathBuf {
    notes_dir(root).join(format!("{id}.md"))
}

fn sanitize_id(id: &str) -> Result<&str, String> {
    let id = id.trim();
    let ok = !id.is_empty()
        && !id.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
        && !id.starts_with('.')
        && !id.ends_with('.')
        && !is_windows_device_name(id);
    if ok {
        Ok(id)
    } else {
        Err(format!("Invalid note id: {id:?}"))
    }
}

fn ensure_dirs(root: &Path) -> Result<(), String> {
    fs::create_dir_all(notes_dir(root))
        .map_err(|e| format!("Failed to create notes folder: {e}"))?;
    fs::create_dir_all(root.join(AUDIO_SUBDIR))
        .map_err(|e| format!("Failed to create audio folder: {e}"))?;
    Ok(())
}

fn slugify(text: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = true;
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "note".to_owned()
    } else {
        slug
    }
}

fn is_windows_device_name(id: &str) -> bool {
    let stem = id
        .split('.')
        .next()
        .unwrap_or(id)
        .trim()
        .to_ascii_lowercase();
    matches!(
        stem.as_str(),
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

fn now_ms() -> i64 {
    Utc::now().timestamp_millis()
}

fn local_date_prefix() -> String {
    Local::now().format("%Y-%m-%d").to_string()
}

fn fresh_note_id(root: &Path, title: &str) -> String {
    let slug = slugify(title);
    let slug = slug[..slug.len().min(MAX_SLUG_LEN)].trim_end_matches('-');
    let base = format!("{}-{slug}", local_date_prefix());
    let mut candidate = base.clone();
    let mut n = 2;
    while note_path(root, &candidate).exists()
        || recall_crypto::encrypted_note_path(root, &candidate).exists()
    {
        candidate = format!("{base}-{n}");
        n += 1;
    }
    candidate
}

fn escape_value(value: &str) -> String {
    value.replace(['\r', '\n'], " ")
}

fn serialize_note(meta: &RecallNoteMeta, body: &str) -> String {
    let mut out = String::from("---\n");
    out.push_str(&format!("{KEY_TITLE}: {}\n", escape_value(&meta.title)));
    out.push_str(&format!("{KEY_CREATED}: {}\n", meta.created_ms));
    out.push_str(&format!("{KEY_UPDATED}: {}\n", meta.updated_ms));
    if !meta.tags.is_empty() {
        out.push_str(&format!(
            "{KEY_TAGS}: {}\n",
            escape_value(&meta.tags.join(", "))
        ));
    }
    if let Some(source) = &meta.source {
        out.push_str(&format!("{KEY_SOURCE}: {}\n", escape_value(source)));
    }
    if let Some(audio) = &meta.audio_file {
        out.push_str(&format!("{KEY_AUDIO}: {}\n", escape_value(audio)));
    }
    out.push_str("---\n\n");
    out.push_str(body.trim_end());
    out.push('\n');
    out
}

fn parse_note(id: &str, raw: &str, file_updated_ms: i64) -> RecallNoteContent {
    let normalized;
    let raw = if raw.contains("\r\n") {
        normalized = raw.replace("\r\n", "\n");
        normalized.as_str()
    } else {
        raw
    };

    let mut title = String::new();
    let mut created_ms: Option<i64> = None;
    let mut updated_ms: Option<i64> = None;
    let mut tags: Vec<String> = Vec::new();
    let mut source: Option<String> = None;
    let mut audio_file: Option<String> = None;
    let mut body = raw;

    if let Some(rest) = raw.strip_prefix("---\n")
        && let Some(end) = rest.find("\n---")
    {
        let block = &rest[..end];
        body = rest[end + 4..].trim_start_matches('\n');
        for line in block.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .unwrap_or(value);
            match key.trim() {
                KEY_TITLE => title = value.to_owned(),
                KEY_CREATED => created_ms = value.parse().ok(),
                KEY_UPDATED => updated_ms = value.parse().ok(),
                KEY_TAGS => {
                    tags = value
                        .split(',')
                        .map(|t| t.trim().to_owned())
                        .filter(|t| !t.is_empty())
                        .collect();
                }
                KEY_SOURCE => source = Some(value.to_owned()),
                KEY_AUDIO => audio_file = Some(value.to_owned()),
                _ => {}
            }
        }
    }

    if title.is_empty() {
        title = id.to_owned();
    }

    RecallNoteContent {
        meta: RecallNoteMeta {
            id: id.to_owned(),
            title,
            created_ms: created_ms.unwrap_or(file_updated_ms),
            updated_ms: updated_ms.unwrap_or(file_updated_ms),
            tags,
            word_count: count_words(body),
            source,
            audio_file,
        },
        body: body.to_owned(),
    }
}

fn count_words(text: &str) -> u32 {
    text.split_whitespace().count() as u32
}

fn file_updated_ms(path: &Path) -> i64 {
    path.metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn write_note_file(root: &Path, meta: &RecallNoteMeta, body: &str) -> Result<(), String> {
    let path = note_path(root, &meta.id);
    let tmp = path.with_extension("md.tmp");
    fs::write(&tmp, serialize_note(meta, body))
        .map_err(|e| format!("Failed to write note {}: {e}", meta.id))?;
    fs::rename(&tmp, &path).map_err(|e| format!("Failed to finalize note {}: {e}", meta.id))?;
    Ok(())
}

fn persist_plain(root: &Path, meta: &RecallNoteMeta, body: &str) -> Result<(), String> {
    write_note_file(root, meta, body)?;
    rebuild_index(root)
}

fn persist(root: &Path, meta: &RecallNoteMeta, body: &str) -> Result<(), String> {
    if !recall_crypto::is_encrypted(root) {
        return persist_plain(root, meta, body);
    }
    let key = recall_crypto::session_key()?;
    let raw = serialize_note(meta, body);
    recall_crypto::write_note_encrypted(root, &meta.id, &key, raw.as_bytes())
}

fn created_meta(root: &Path, title: &str, tags: &[String]) -> RecallNoteMeta {
    let title = title.trim();
    let title = if title.is_empty() { "Untitled" } else { title };
    let now = now_ms();
    RecallNoteMeta {
        id: fresh_note_id(root, title),
        title: title.to_owned(),
        created_ms: now,
        updated_ms: now,
        tags: tags.to_vec(),
        word_count: 0,
        source: Some("manual".to_owned()),
        audio_file: None,
    }
}

fn updated_meta(
    id: &str,
    existing: RecallNoteMeta,
    title: &str,
    tags: &[String],
    body: &str,
) -> RecallNoteMeta {
    let title = title.trim();
    RecallNoteMeta {
        id: id.to_owned(),
        title: if title.is_empty() {
            existing.title
        } else {
            title.to_owned()
        },
        created_ms: existing.created_ms,
        updated_ms: now_ms(),
        tags: tags.to_vec(),
        word_count: count_words(body),
        source: existing.source,
        audio_file: existing.audio_file,
    }
}

fn guess_title(title: Option<String>, text: &str) -> String {
    title
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().to_owned())
        .unwrap_or_else(|| {
            let first_line = text.lines().next().unwrap_or("").trim();
            let guessed: String = first_line.chars().take(60).collect();
            if guessed.is_empty() {
                "Transcription".to_owned()
            } else {
                guessed
            }
        })
}

fn locked_meta(id: &str) -> RecallNoteMeta {
    RecallNoteMeta {
        id: id.to_owned(),
        title: id.to_owned(),
        created_ms: 0,
        updated_ms: 0,
        tags: Vec::new(),
        word_count: 0,
        source: None,
        audio_file: None,
    }
}

fn note_bytes_to_content(id: &str, bytes: &[u8], root: &Path) -> Result<RecallNoteContent, String> {
    let raw =
        std::str::from_utf8(bytes).map_err(|_| format!("Corrupt note {id}: not valid UTF-8"))?;
    Ok(parse_note(
        id,
        raw,
        file_updated_ms(&recall_crypto::encrypted_note_path(root, id)),
    ))
}

// ---------------------------------------------------------------------------
// Public CRUD API
// ---------------------------------------------------------------------------

/// List all plaintext `.md` notes, newest update first.
pub fn list_notes(root: &Path) -> Result<Vec<RecallNoteMeta>, String> {
    let dir = notes_dir(root);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut notes = Vec::new();
    let entries = fs::read_dir(&dir).map_err(|e| format!("Failed to read vault: {e}"))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        notes.push(parse_note(id, &raw, file_updated_ms(&path)).meta);
    }
    notes.sort_by(|a, b| b.updated_ms.cmp(&a.updated_ms).then(a.id.cmp(&b.id)));
    Ok(notes)
}

/// Read one plaintext `.md` note.
pub fn read_note(root: &Path, id: &str) -> Result<RecallNoteContent, String> {
    let id = sanitize_id(id)?;
    let path = note_path(root, id);
    let raw = fs::read_to_string(&path).map_err(|e| format!("Failed to read note {id}: {e}"))?;
    Ok(parse_note(id, &raw, file_updated_ms(&path)))
}

/// Delete one plaintext `.md` note and rebuild `index.json`.
pub fn delete_note(root: &Path, id: &str) -> Result<(), String> {
    let id = sanitize_id(id)?;
    fs::remove_file(note_path(root, id)).map_err(|e| format!("Failed to delete note {id}: {e}"))?;
    rebuild_index(root)
}

/// List notes in either a plain or encrypted vault. Returns `(notes, locked)`.
pub fn list_notes_any(root: &Path) -> Result<(Vec<RecallNoteMeta>, bool), String> {
    if recall_crypto::is_encrypted(root) {
        match recall_crypto::session_key() {
            Ok(key) => {
                let mut notes = Vec::new();
                for id in recall_crypto::note_ids_encrypted(root)? {
                    match recall_crypto::read_note_encrypted(root, &id, &key)
                        .and_then(|bytes| note_bytes_to_content(&id, &bytes, root))
                    {
                        Ok(content) => notes.push(content.meta),
                        Err(e) => log::warn!("Recall: skipping unreadable note {id}: {e}"),
                    }
                }
                notes.sort_by(|a, b| b.updated_ms.cmp(&a.updated_ms).then(a.id.cmp(&b.id)));
                Ok((notes, false))
            }
            Err(_) => {
                let mut notes: Vec<RecallNoteMeta> = recall_crypto::note_ids_encrypted(root)?
                    .iter()
                    .map(|id| locked_meta(id))
                    .collect();
                notes.sort_by(|a, b| a.id.cmp(&b.id));
                Ok((notes, true))
            }
        }
    } else {
        Ok((list_notes(root)?, false))
    }
}

/// Read a note from either a plain or unlocked encrypted vault.
pub fn read_note_any(root: &Path, id: &str) -> Result<RecallNoteContent, String> {
    let id = sanitize_id(id)?;
    if recall_crypto::is_encrypted(root) {
        let key = recall_crypto::session_key()?;
        let bytes = recall_crypto::read_note_encrypted(root, id, &key)?;
        note_bytes_to_content(id, &bytes, root)
    } else {
        read_note(root, id)
    }
}

/// Create a new empty note in either a plain or unlocked encrypted vault.
pub fn create_note_any(
    root: &Path,
    title: &str,
    tags: &[String],
) -> Result<RecallNoteMeta, String> {
    ensure_dirs(root)?;
    let meta = created_meta(root, title, tags);
    persist(root, &meta, "")?;
    Ok(meta)
}

/// Update an existing note in either a plain or unlocked encrypted vault.
pub fn write_note_any(
    root: &Path,
    id: &str,
    title: &str,
    tags: &[String],
    body: &str,
) -> Result<RecallNoteMeta, String> {
    let id = sanitize_id(id)?;
    let existing = read_note_any(root, id)?;
    let meta = updated_meta(id, existing.meta, title, tags, body);
    persist(root, &meta, body)?;
    Ok(meta)
}

/// Append `text` to an existing note in either a plain or unlocked encrypted vault.
pub fn append_to_note_any(
    root: &Path,
    id: &str,
    text: &str,
    separator: &str,
) -> Result<RecallNoteMeta, String> {
    let id = sanitize_id(id)?;
    let existing = read_note_any(root, id)?;
    let mut body = existing.body.trim_end().to_owned();
    if !body.is_empty() && !text.is_empty() {
        body.push_str(separator);
    }
    body.push_str(text);
    let tags = existing.meta.tags.clone();
    let meta = updated_meta(id, existing.meta, "", &tags, &body);
    persist(root, &meta, &body)?;
    Ok(meta)
}

/// Append `text` to a standalone Markdown file (creating parent dirs and the file if needed).
pub fn append_to_markdown_file(path: &Path, text: &str, separator: &str) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
    }
    let needs_sep = path.metadata().map(|m| m.len() > 0).unwrap_or(false);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    if needs_sep {
        file.write_all(separator.as_bytes())
            .map_err(|e| format!("Failed to append to {}: {e}", path.display()))?;
    }
    file.write_all(text.as_bytes())
        .map_err(|e| format!("Failed to append to {}: {e}", path.display()))?;
    if !text.ends_with('\n') {
        file.write_all(b"\n")
            .map_err(|e| format!("Failed to append newline to {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Copy an audio recording into `root/audio/` (encrypted if the vault is encrypted).
pub fn attach_audio_file(root: &Path, source: &Path) -> Result<Option<String>, String> {
    if !source.exists() {
        return Ok(None);
    }
    fs::create_dir_all(root.join(AUDIO_SUBDIR))
        .map_err(|e| format!("Failed to create audio folder: {e}"))?;
    let name = source
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("Bad recording path {}", source.display()))?;
    if recall_crypto::is_encrypted(root) {
        let key = recall_crypto::session_key()?;
        let bytes = fs::read(source).map_err(|e| format!("Failed to read recording: {e}"))?;
        let dest = root.join(AUDIO_SUBDIR).join(format!("{name}.rcl"));
        recall_crypto::write_encrypted_file(&dest, &key, &bytes)?;
    } else {
        let dest = root.join(AUDIO_SUBDIR).join(&name);
        fs::copy(source, &dest).map_err(|e| format!("Failed to copy recording: {e}"))?;
    }
    Ok(Some(name))
}

/// Save a transcription as a new note (and copy its recording if provided).
pub fn save_transcription_any(
    root: &Path,
    text: &str,
    title: Option<String>,
    model_source: Option<String>,
    audio_file: Option<String>,
    tags: &[String],
    audio_source: Option<&Path>,
) -> Result<RecallNoteMeta, String> {
    ensure_dirs(root)?;
    let title = guess_title(title, text);
    let vault_audio = match audio_source {
        Some(path) => attach_audio_file(root, path)?,
        None => None,
    };
    let now = now_ms();
    let meta = RecallNoteMeta {
        id: fresh_note_id(root, &title),
        title,
        created_ms: now,
        updated_ms: now,
        tags: tags.to_vec(),
        word_count: count_words(text),
        source: model_source.or_else(|| Some("transcription".to_owned())),
        audio_file: vault_audio.or(audio_file),
    };
    persist(root, &meta, text)?;
    Ok(meta)
}

/// Delete a note from either a plain or unlocked encrypted vault.
pub fn delete_note_any(root: &Path, id: &str) -> Result<(), String> {
    let id = sanitize_id(id)?;
    if recall_crypto::is_encrypted(root) {
        let key = recall_crypto::session_key()?;
        let _ = recall_crypto::read_note_encrypted(root, id, &key)?;
        fs::remove_file(recall_crypto::encrypted_note_path(root, id))
            .map_err(|e| format!("Failed to delete note {id}: {e}"))?;
        Ok(())
    } else {
        delete_note(root, id)
    }
}

/// Summarize note and audio counts inside `root`.
pub fn vault_info(root: &Path) -> Result<RecallVaultInfo, String> {
    let note_count = fs::read_dir(notes_dir(root))
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| {
                    matches!(
                        e.path().extension().and_then(|e| e.to_str()),
                        Some("md") | Some("rcl")
                    )
                })
                .count() as u32
        })
        .unwrap_or(0);
    let audio_count = fs::read_dir(root.join(AUDIO_SUBDIR))
        .map(|entries| entries.flatten().count() as u32)
        .unwrap_or(0);
    Ok(RecallVaultInfo {
        root: root.to_string_lossy().into_owned(),
        note_count,
        audio_count,
    })
}

/// Rebuild `index.json` from all plaintext `.md` notes in `root`.
pub fn rebuild_index(root: &Path) -> Result<(), String> {
    let notes = list_notes(root)?;
    let mut counts: HashMap<String, u32> = HashMap::new();
    for note in &notes {
        for tag in &note.tags {
            *counts.entry(tag.clone()).or_insert(0) += 1;
        }
    }
    let mut tags: Vec<RecallTagCount> = counts
        .into_iter()
        .map(|(tag, count)| RecallTagCount { tag, count })
        .collect();
    tags.sort_by(|a, b| b.count.cmp(&a.count).then(a.tag.cmp(&b.tag)));
    let index = RecallIndex {
        generated_ms: now_ms(),
        note_count: notes.len() as u32,
        tags,
    };
    let tmp = root.join(format!("{INDEX_FILE}.tmp"));
    fs::create_dir_all(root).map_err(|e| format!("Failed to create vault: {e}"))?;
    fs::write(
        &tmp,
        serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Failed to write index: {e}"))?;
    fs::rename(&tmp, root.join(INDEX_FILE))
        .map_err(|e| format!("Failed to finalize index: {e}"))?;
    Ok(())
}

/// Export a decrypted copy of `vault_dir` into `out_dir` without modifying the
/// source vault or unlocking the process-global session key.
///
/// Designed for `freespeech-cli recall-export --decrypt`.
pub fn export_decrypted_vault(
    vault_dir: &Path,
    passphrase: &str,
    out_dir: &Path,
) -> Result<VaultExportReport, String> {
    if !vault_dir.exists() {
        return Err(format!("Vault does not exist: {}", vault_dir.display()));
    }
    if let (Ok(src), Ok(dst)) = (fs::canonicalize(vault_dir), fs::canonicalize(out_dir))
        && src == dst
    {
        return Err("Export output directory must differ from the source vault".to_owned());
    }
    if out_dir == vault_dir {
        return Err("Export output directory must differ from the source vault".to_owned());
    }

    let key = if recall_crypto::is_encrypted(vault_dir) {
        Some(recall_crypto::derive_master_key_for_export(
            vault_dir, passphrase,
        )?)
    } else {
        None
    };

    ensure_dirs(out_dir)?;

    let mut notes_exported = 0u32;
    let src_notes = notes_dir(vault_dir);
    if src_notes.exists() {
        for entry in fs::read_dir(&src_notes)
            .map_err(|e| format!("Failed to read notes folder: {e}"))?
            .flatten()
        {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            match path.extension().and_then(|e| e.to_str()) {
                Some("rcl") => {
                    let Some(master) = key.as_ref() else {
                        return Err(format!(
                            "Found encrypted note {} without vault.json",
                            path.display()
                        ));
                    };
                    let bytes = recall_crypto::read_encrypted_file(&path, master)?;
                    let dest = notes_dir(out_dir).join(format!("{stem}.md"));
                    fs::write(&dest, bytes)
                        .map_err(|e| format!("Failed to write {}: {e}", dest.display()))?;
                    notes_exported += 1;
                }
                Some("md") => {
                    let dest = notes_dir(out_dir).join(format!("{stem}.md"));
                    fs::copy(&path, &dest)
                        .map_err(|e| format!("Failed to copy {}: {e}", dest.display()))?;
                    notes_exported += 1;
                }
                _ => {}
            }
        }
    }

    let mut audio_exported = 0u32;
    let src_audio = vault_dir.join(AUDIO_SUBDIR);
    if src_audio.exists() {
        for entry in fs::read_dir(&src_audio)
            .map_err(|e| format!("Failed to read audio folder: {e}"))?
            .flatten()
        {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                continue;
            };
            if let Some(plain_name) = name.strip_suffix(".rcl") {
                let Some(master) = key.as_ref() else {
                    return Err(format!(
                        "Found encrypted audio {} without vault.json",
                        path.display()
                    ));
                };
                let bytes = recall_crypto::read_encrypted_file(&path, master)?;
                let dest = out_dir.join(AUDIO_SUBDIR).join(plain_name);
                fs::write(&dest, bytes)
                    .map_err(|e| format!("Failed to write {}: {e}", dest.display()))?;
                audio_exported += 1;
            } else {
                let dest = out_dir.join(AUDIO_SUBDIR).join(&name);
                fs::copy(&path, &dest)
                    .map_err(|e| format!("Failed to copy {}: {e}", dest.display()))?;
                audio_exported += 1;
            }
        }
    }

    rebuild_index(out_dir)?;
    Ok(VaultExportReport {
        out_dir: out_dir.to_string_lossy().into_owned(),
        notes_exported,
        audio_exported,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("fs-store-recall-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn plain_crud_append_and_index() {
        let root = temp_root("crud");
        let meta = create_note_any(&root, "Meeting Notes", &["work".into()]).unwrap();
        assert_eq!(meta.title, "Meeting Notes");

        append_to_note_any(&root, &meta.id, "First line", "\n\n").unwrap();
        let updated = append_to_note_any(&root, &meta.id, "Second line", "\n\n").unwrap();
        assert_eq!(updated.word_count, 4);
        assert_eq!(updated.tags, vec!["work".to_owned()]);

        let read = read_note(&root, &meta.id).unwrap();
        assert_eq!(read.body, "First line\n\nSecond line\n");
        assert!(root.join(INDEX_FILE).exists());

        let md = root.join("journal.md");
        append_to_markdown_file(&md, "Entry one", "\n---\n").unwrap();
        append_to_markdown_file(&md, "Entry two", "\n---\n").unwrap();
        let content = fs::read_to_string(&md).unwrap();
        assert_eq!(content, "Entry one\n\n---\nEntry two\n");

        delete_note(&root, &meta.id).unwrap();
        assert!(list_notes(&root).unwrap().is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_traversal_and_windows_device_names() {
        assert!(sanitize_id("../secret").is_err());
        assert!(sanitize_id("a/b").is_err());
        assert!(sanitize_id(".hidden").is_err());
        assert!(sanitize_id("trailing.").is_err());
        assert!(sanitize_id("CON").is_err());
        assert!(sanitize_id("aux.txt").is_err());
        assert!(sanitize_id("Valid réunion note").is_ok());
    }

    #[test]
    fn parses_crlf_and_quoted_frontmatter() {
        let raw = "---\r\ntitle: \"He said \"hi\"\"\r\ncreated: 10\r\nupdated: 20\r\ntags: a, b\r\n---\r\n\r\nHello world\r\n";
        let note = parse_note("id-1", raw, 99);
        assert_eq!(note.meta.title, "He said \"hi\"");
        assert_eq!(note.meta.created_ms, 10);
        assert_eq!(note.meta.updated_ms, 20);
        assert_eq!(note.meta.tags, vec!["a", "b"]);
        assert_eq!(note.meta.word_count, 2);
        assert_eq!(note.body, "Hello world\n");
    }
}
