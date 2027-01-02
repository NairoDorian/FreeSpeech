//! Recall vault encryption (Argon2id + XChaCha20-Poly1305 `.rcl` envelope).
//!
//! 100% wire-compatible with the existing v0.11.0 vault format:
//! - `vault.json` — `{ version, kdf, salt_hex, verifier_nonce_hex, verifier_ct_hex }`
//! - `notes/<id>.rcl` and `audio/<name>.rcl` —
//!   `magic (8) ‖ wrapped_nonce (24) ‖ wrapped_key (32+16) ‖ content_nonce (24) ‖ ciphertext`
//!
//! Safe Rust only (`#![forbid(unsafe_code)]`): key buffers are wiped on drop
//! via [`zeroize::Zeroize`].

use crate::recall::{AUDIO_SUBDIR, INDEX_FILE, notes_dir};
use argon2::Argon2;
use chacha20poly1305::{
    XChaCha20Poly1305, XNonce,
    aead::{Aead, KeyInit},
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use zeroize::Zeroize;

/// Current `.rcl` envelope magic header.
const NOTE_MAGIC: &[u8; 8] = b"FSRCL001";
/// Pre-0.10.1 envelope magic header, kept strictly as raw bytes for read compatibility.
const LEGACY_NOTE_MAGIC: &[u8; 8] = &[0x5a, 0x45, 0x52, 0x30, b'R', b'C', b'L', b'1'];

pub const KEY_FILE: &str = "vault.json";
const SALT_LEN: usize = 32;
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 24;
const TAG_LEN: usize = 16;

/// Fixed verifier plaintext sealed under the master key in `vault.json`.
const VERIFIER_PLAINTEXT: &[u8] = b"freespeech-recall-vault-verifier-v1";
/// Pre-0.10.1 verifier plaintext, kept strictly as raw bytes for read compatibility.
const LEGACY_VERIFIER_PLAINTEXT: &[u8] = &[
    0x7a, 0x65, 0x72, 0x30, b'-', b'r', b'e', b'c', b'a', b'l', b'l', b'-', b'v', b'a', b'u', b'l',
    b't', b'-', b'v', b'e', b'r', b'i', b'f', b'i', b'e', b'r', b'-', b'v', b'1',
];

const LEGACY_BACKUP_DIR: &str = "backup";
const DECRYPT_FAILED: &str = "Decryption failed (wrong key or corrupt file)";

/// Minimum passphrase length in Unicode scalar values.
pub const MIN_PASSPHRASE_LEN: usize = 8;

/// Argon2id defaults: 64 MiB memory, 3 passes, 4 lanes.
pub const DEFAULT_M_COST_KIB: u32 = 65536;
pub const DEFAULT_T_COST: u32 = 3;
pub const DEFAULT_P_COST: u32 = 4;

/// Stored Argon2id parameters inside `vault.json`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct KdfParams {
    pub m_cost_kib: u32,
    pub t_cost: u32,
    pub p_cost: u32,
}

/// On-disk `vault.json` metadata.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct VaultKeyFile {
    pub version: u32,
    pub kdf: KdfParams,
    pub salt_hex: String,
    pub verifier_nonce_hex: String,
    pub verifier_ct_hex: String,
}

/// Derived master key or per-file content key, zeroized on drop.
#[derive(Clone)]
pub struct MasterKey([u8; KEY_LEN]);

impl MasterKey {
    fn cipher(&self) -> XChaCha20Poly1305 {
        XChaCha20Poly1305::new((&self.0).into())
    }
}

impl Drop for MasterKey {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

/// Report returned by [`enable`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct EnableReport {
    pub notes_encrypted: u32,
}

/// Current vault encryption status.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct RecallEncryptionStatus {
    pub enabled: bool,
    pub unlocked: bool,
}

static SESSION_KEY: Mutex<Option<MasterKey>> = Mutex::new(None);

/// Whether the process currently holds a derived vault master key in memory.
#[must_use]
pub fn is_unlocked() -> bool {
    SESSION_KEY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
}

/// Drop the in-memory session key, locking the vault.
pub fn session_lock() {
    *SESSION_KEY.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn session_unlock_with(key: MasterKey) {
    *SESSION_KEY.lock().unwrap_or_else(|e| e.into_inner()) = Some(key);
}

pub(crate) fn session_key() -> Result<MasterKey, String> {
    SESSION_KEY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or_else(|| "Vault is locked".to_owned())
}

fn random_bytes(len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    rand::rng().fill_bytes(&mut buf);
    buf
}

fn derive_master_key(
    passphrase: &str,
    salt: &[u8],
    params: &KdfParams,
) -> Result<MasterKey, String> {
    let argon = Argon2::new(
        argon2::Algorithm::Argon2id,
        argon2::Version::default(),
        argon2::Params::new(
            params.m_cost_kib,
            params.t_cost,
            params.p_cost,
            Some(KEY_LEN),
        )
        .map_err(|e| format!("Bad KDF parameters: {e}"))?,
    );
    let mut out = [0u8; KEY_LEN];
    argon
        .hash_password_into(passphrase.as_bytes(), salt, &mut out)
        .map_err(|e| format!("Key derivation failed: {e}"))?;
    Ok(MasterKey(out))
}

fn seal(key: &MasterKey, plaintext: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let nonce_bytes = random_bytes(NONCE_LEN);
    let nonce = XNonce::try_from(&nonce_bytes[..]).map_err(|_| "Bad nonce length".to_owned())?;
    let ct = key
        .cipher()
        .encrypt(&nonce, plaintext)
        .map_err(|e| format!("Encryption failed: {e}"))?;
    Ok((nonce_bytes, ct))
}

fn open(key: &MasterKey, nonce: &[u8], ct: &[u8]) -> Result<Vec<u8>, String> {
    if nonce.len() != NONCE_LEN {
        return Err("Corrupt vault file: bad nonce length".to_owned());
    }
    let nonce = XNonce::try_from(nonce).map_err(|_| "Bad nonce length".to_owned())?;
    key.cipher()
        .decrypt(&nonce, ct)
        .map_err(|_| DECRYPT_FAILED.to_owned())
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(hex: &str) -> Result<Vec<u8>, String> {
    if !hex.len().is_multiple_of(2) || !hex.is_ascii() {
        return Err("Corrupt vault file: bad hex".to_owned());
    }
    (0..hex.len() / 2)
        .map(|i| {
            u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
                .map_err(|e| format!("Corrupt vault file: {e}"))
        })
        .collect()
}

fn remove_legacy_backup(root: &Path) {
    let dir = root.join(LEGACY_BACKUP_DIR);
    if !dir.is_dir() {
        return;
    }
    match fs::remove_dir_all(&dir) {
        Ok(()) => log::info!(
            "Recall: removed legacy plaintext backup folder ({})",
            dir.display()
        ),
        Err(e) => log::warn!(
            "Recall: could not remove legacy plaintext backup {}: {e}",
            dir.display()
        ),
    }
}

fn shred_file(path: &Path) -> std::io::Result<()> {
    let len = fs::metadata(path)?.len();
    {
        let mut file = OpenOptions::new().write(true).open(path)?;
        let zeros = [0u8; 8192];
        let mut left = len;
        while left > 0 {
            let n = left.min(zeros.len() as u64) as usize;
            file.write_all(&zeros[..n])?;
            left -= n as u64;
        }
        file.sync_all()?;
    }
    fs::remove_file(path)
}

/// Read and parse `vault.json`, if present and valid JSON.
#[must_use]
pub fn key_file(root: &Path) -> Option<VaultKeyFile> {
    let raw = fs::read_to_string(root.join(KEY_FILE)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Whether the vault has encryption enabled (`vault.json` exists).
#[must_use]
pub fn is_encrypted(root: &Path) -> bool {
    root.join(KEY_FILE).exists()
}

fn existing_key_file(root: &Path) -> Result<VaultKeyFile, String> {
    if !is_encrypted(root) {
        return Err("Encryption is not enabled".to_owned());
    }
    key_file(root).ok_or_else(|| "Corrupt vault key file".to_owned())
}

fn verify_passphrase(file: &VaultKeyFile, passphrase: &str) -> Result<MasterKey, String> {
    let salt = hex_decode(&file.salt_hex)?;
    let key = derive_master_key(passphrase, &salt, &file.kdf)?;
    let nonce = hex_decode(&file.verifier_nonce_hex)?;
    let ct = hex_decode(&file.verifier_ct_hex)?;
    let plain = open(&key, &nonce, &ct).map_err(|e| {
        if e == DECRYPT_FAILED {
            "Wrong passphrase".to_owned()
        } else {
            e
        }
    })?;
    if plain != VERIFIER_PLAINTEXT && plain != LEGACY_VERIFIER_PLAINTEXT {
        return Err("Wrong passphrase".to_owned());
    }
    Ok(key)
}

/// Verify `passphrase` against `root/vault.json` and return the derived
/// [`MasterKey`] without modifying the global session state. Used by CLI export.
pub(crate) fn derive_master_key_for_export(
    root: &Path,
    passphrase: &str,
) -> Result<MasterKey, String> {
    let file = existing_key_file(root)?;
    verify_passphrase(&file, passphrase)
}

fn write_key_file(root: &Path, file: &VaultKeyFile) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|e| format!("Failed to create vault: {e}"))?;
    let json = serde_json::to_string_pretty(file).map_err(|e| e.to_string())?;
    let path = root.join(KEY_FILE);
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, json).map_err(|e| format!("Failed to write vault key file: {e}"))?;
    fs::rename(&tmp, &path).map_err(|e| format!("Failed to finalize vault key file: {e}"))?;
    Ok(())
}

/// Encrypt `bytes` into `path` using a fresh per-file content key wrapped by `master`.
pub fn write_encrypted_file(path: &Path, master: &MasterKey, bytes: &[u8]) -> Result<(), String> {
    let file_key = MasterKey({
        let mut k = [0u8; KEY_LEN];
        rand::rng().fill_bytes(&mut k);
        k
    });
    let (wrapped_nonce, wrapped_ct) = seal(master, &file_key.0)?;
    let (content_nonce, content_ct) = seal(&file_key, bytes)?;

    let mut out = Vec::with_capacity(
        NOTE_MAGIC.len() + NONCE_LEN + wrapped_ct.len() + NONCE_LEN + content_ct.len(),
    );
    out.extend_from_slice(NOTE_MAGIC);
    out.extend_from_slice(&wrapped_nonce);
    out.extend_from_slice(&wrapped_ct);
    out.extend_from_slice(&content_nonce);
    out.extend_from_slice(&content_ct);

    let tmp = path.with_extension("enc.tmp");
    fs::write(&tmp, out).map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("Failed to finalize {}: {e}", path.display()))?;
    Ok(())
}

/// Decrypt an `.rcl` envelope written by this crate or an earlier release.
pub fn read_encrypted_file(path: &Path, master: &MasterKey) -> Result<Vec<u8>, String> {
    let file = fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let min_len = NOTE_MAGIC.len() + NONCE_LEN + KEY_LEN + TAG_LEN + NONCE_LEN + TAG_LEN;
    if file.len() < min_len
        || (&file[..NOTE_MAGIC.len()] != NOTE_MAGIC
            && &file[..NOTE_MAGIC.len()] != LEGACY_NOTE_MAGIC)
    {
        return Err(format!("Corrupt encrypted file {}", path.display()));
    }

    let mut at = NOTE_MAGIC.len();
    let wrapped_nonce = &file[at..at + NONCE_LEN];
    at += NONCE_LEN;
    let wrapped_ct = &file[at..at + KEY_LEN + TAG_LEN];
    at += KEY_LEN + TAG_LEN;
    let content_nonce = &file[at..at + NONCE_LEN];
    let content_ct = &file[at + NONCE_LEN..];

    let mut file_key_bytes = open(master, wrapped_nonce, wrapped_ct)?;
    let file_key = (file_key_bytes.len() == KEY_LEN).then(|| {
        let mut k = [0u8; KEY_LEN];
        k.copy_from_slice(&file_key_bytes);
        MasterKey(k)
    });
    file_key_bytes.zeroize();
    let file_key = file_key.ok_or_else(|| "Bad key length".to_owned())?;
    open(&file_key, content_nonce, content_ct)
}

pub(crate) fn encrypted_note_path(root: &Path, id: &str) -> PathBuf {
    notes_dir(root).join(format!("{id}.rcl"))
}

pub fn write_note_encrypted(
    root: &Path,
    id: &str,
    master: &MasterKey,
    bytes: &[u8],
) -> Result<(), String> {
    write_encrypted_file(&encrypted_note_path(root, id), master, bytes)
}

pub fn read_note_encrypted(root: &Path, id: &str, master: &MasterKey) -> Result<Vec<u8>, String> {
    read_encrypted_file(&encrypted_note_path(root, id), master)
}

pub(crate) fn note_ids_in(root: &Path, extension: &str) -> Result<Vec<String>, String> {
    let dir = notes_dir(root);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut ids = Vec::new();
    for entry in fs::read_dir(&dir)
        .map_err(|e| format!("Failed to read vault: {e}"))?
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some(extension)
            && let Some(id) = path.file_stem().and_then(|s| s.to_str())
        {
            ids.push(id.to_owned());
        }
    }
    ids.sort();
    Ok(ids)
}

pub(crate) fn note_ids_encrypted(root: &Path) -> Result<Vec<String>, String> {
    note_ids_in(root, "rcl")
}

/// Enable vault encryption in place, round-trip verifying every note before
/// shredding its plaintext `.md` copy. Leaves the session unlocked.
pub fn enable(root: &Path, passphrase: &str) -> Result<EnableReport, String> {
    if passphrase.chars().count() < MIN_PASSPHRASE_LEN {
        return Err(format!(
            "Use at least {MIN_PASSPHRASE_LEN} characters for the passphrase"
        ));
    }
    if is_encrypted(root) {
        return Err("Encryption is already enabled".to_owned());
    }

    let ids = note_ids_in(root, "md")?;
    let salt = random_bytes(SALT_LEN);
    let kdf = KdfParams {
        m_cost_kib: DEFAULT_M_COST_KIB,
        t_cost: DEFAULT_T_COST,
        p_cost: DEFAULT_P_COST,
    };
    let key = derive_master_key(passphrase, &salt, &kdf)?;
    let (verifier_nonce, verifier_ct) = seal(&key, VERIFIER_PLAINTEXT)?;
    write_key_file(
        root,
        &VaultKeyFile {
            version: 1,
            kdf,
            salt_hex: hex_encode(&salt),
            verifier_nonce_hex: hex_encode(&verifier_nonce),
            verifier_ct_hex: hex_encode(&verifier_ct),
        },
    )?;

    let mut encrypted = 0u32;
    for id in &ids {
        let plain_path = notes_dir(root).join(format!("{id}.md"));
        let raw = fs::read(&plain_path).map_err(|e| format!("Failed to read note {id}: {e}"))?;
        write_note_encrypted(root, id, &key, &raw)?;
        let round_trip = read_encrypted_file(&encrypted_note_path(root, id), &key)?;
        if round_trip != raw {
            return Err(format!(
                "Encrypting note {id} did not round-trip; it was left unencrypted"
            ));
        }
        shred_file(&plain_path)
            .map_err(|e| format!("Failed to remove plaintext note {id}: {e}"))?;
        encrypted += 1;
    }

    encrypt_audio_dir(root, &key)?;
    remove_legacy_backup(root);
    let _ = fs::remove_file(root.join(INDEX_FILE));

    session_unlock_with(key);
    Ok(EnableReport {
        notes_encrypted: encrypted,
    })
}

fn encrypt_audio_dir(root: &Path, key: &MasterKey) -> Result<u32, String> {
    let audio_dir = root.join(AUDIO_SUBDIR);
    if !audio_dir.exists() {
        return Ok(0);
    }
    let mut count = 0u32;
    for entry in fs::read_dir(&audio_dir)
        .map_err(|e| format!("Failed to read audio folder: {e}"))?
        .flatten()
    {
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) == Some("rcl") {
            continue;
        }
        let bytes =
            fs::read(&path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let name = path
            .file_name()
            .ok_or_else(|| format!("Bad audio file name {}", path.display()))?
            .to_os_string();
        let dest = audio_dir.join(format!("{}.rcl", name.to_string_lossy()));
        write_encrypted_file(&dest, key, &bytes)?;
        fs::remove_file(&path)
            .map_err(|e| format!("Failed to remove plaintext audio {}: {e}", path.display()))?;
        count += 1;
    }
    Ok(count)
}

fn decrypt_audio_dir(root: &Path, key: &MasterKey) -> Result<u32, String> {
    let audio_dir = root.join(AUDIO_SUBDIR);
    if !audio_dir.exists() {
        return Ok(0);
    }
    let mut count = 0u32;
    for entry in fs::read_dir(&audio_dir)
        .map_err(|e| format!("Failed to read audio folder: {e}"))?
        .flatten()
    {
        let path = entry.path();
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let Some(plain_name) = name.strip_suffix(".rcl") else {
            continue;
        };
        let bytes = read_encrypted_file(&path, key)?;
        let dest = audio_dir.join(plain_name);
        let tmp = dest.with_extension("plain.tmp");
        fs::write(&tmp, &bytes).map_err(|e| format!("Failed to write {}: {e}", dest.display()))?;
        fs::rename(&tmp, &dest)
            .map_err(|e| format!("Failed to finalize {}: {e}", dest.display()))?;
        fs::remove_file(&path)
            .map_err(|e| format!("Failed to remove encrypted audio {}: {e}", path.display()))?;
        count += 1;
    }
    Ok(count)
}

/// Disable encryption in place, restoring all notes and audio to plaintext,
/// removing `vault.json`, locking the session, and rebuilding `index.json`.
pub fn disable(root: &Path, passphrase: &str) -> Result<u32, String> {
    let file = existing_key_file(root)?;
    let key = verify_passphrase(&file, passphrase)?;

    let ids = note_ids_in(root, "rcl")?;
    let mut decrypted = 0u32;
    for id in &ids {
        let bytes = read_note_encrypted(root, id, &key)?;
        let path = notes_dir(root).join(format!("{id}.md"));
        let tmp = path.with_extension("md.tmp");
        fs::write(&tmp, &bytes).map_err(|e| format!("Failed to write note {id}: {e}"))?;
        fs::rename(&tmp, &path).map_err(|e| format!("Failed to finalize note {id}: {e}"))?;
        fs::remove_file(encrypted_note_path(root, id))
            .map_err(|e| format!("Failed to remove encrypted note {id}: {e}"))?;
        decrypted += 1;
    }

    decrypt_audio_dir(root, &key)?;
    fs::remove_file(root.join(KEY_FILE)).map_err(|e| format!("Failed to remove key file: {e}"))?;
    session_lock();
    crate::recall::rebuild_index(root)?;
    Ok(decrypted)
}

/// Verify `passphrase` and hold the derived master key in memory.
pub fn unlock(root: &Path, passphrase: &str) -> Result<(), String> {
    let file = existing_key_file(root)?;
    let key = verify_passphrase(&file, passphrase)?;
    session_unlock_with(key);
    remove_legacy_backup(root);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recall::{
        create_note_any, delete_note_any, export_decrypted_vault, list_notes_any, read_note,
        read_note_any, save_transcription_any, write_note_any,
    };

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    const PASS: &str = "correct horse battery";

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("fs-store-rcl-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn legacy_magic_and_verifier_still_open() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(LEGACY_NOTE_MAGIC.len(), NOTE_MAGIC.len());
        assert!(LEGACY_VERIFIER_PLAINTEXT.ends_with(b"-recall-vault-verifier-v1"));

        let root = temp_root("legacy");
        let salt = random_bytes(SALT_LEN);
        let kdf = KdfParams {
            m_cost_kib: 8,
            t_cost: 1,
            p_cost: 1,
        };
        let key = derive_master_key(PASS, &salt, &kdf).unwrap();
        let (nonce, ct) = seal(&key, LEGACY_VERIFIER_PLAINTEXT).unwrap();
        let file = VaultKeyFile {
            version: 1,
            kdf,
            salt_hex: hex_encode(&salt),
            verifier_nonce_hex: hex_encode(&nonce),
            verifier_ct_hex: hex_encode(&ct),
        };
        assert!(verify_passphrase(&file, PASS).is_ok());
        assert!(verify_passphrase(&file, "wrong passphrase!").is_err());

        fs::create_dir_all(&root).unwrap();
        let note = root.join("note.rcl");
        write_encrypted_file(&note, &key, b"old note body").unwrap();
        let mut bytes = fs::read(&note).unwrap();
        bytes[..LEGACY_NOTE_MAGIC.len()].copy_from_slice(LEGACY_NOTE_MAGIC);
        fs::write(&note, &bytes).unwrap();
        assert_eq!(read_encrypted_file(&note, &key).unwrap(), b"old note body");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn enable_roundtrip_export_and_disable() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("roundtrip");
        let export_dir = temp_root("export");
        session_lock();

        let meta = create_note_any(&root, "Secret", &["private".into()]).unwrap();
        write_note_any(
            &root,
            &meta.id,
            "Secret",
            &["private".into()],
            "Body line\n\nsecond",
        )
        .unwrap();

        let recording = root.join("source-recording.wav");
        fs::write(&recording, b"fake wav bytes").unwrap();
        let _tx = save_transcription_any(
            &root,
            "spoken words",
            None,
            Some("test-model".to_owned()),
            None,
            &[],
            Some(&recording),
        )
        .unwrap();

        let report = enable(&root, PASS).unwrap();
        assert_eq!(report.notes_encrypted, 2);
        assert!(is_encrypted(&root));
        assert!(!notes_dir(&root).join(format!("{}.md", meta.id)).exists());
        assert!(!root.join(INDEX_FILE).exists());

        // Export decrypted copy while the vault stays locked!
        session_lock();
        assert!(!is_unlocked());
        let export_report = export_decrypted_vault(&root, PASS, &export_dir).unwrap();
        assert_eq!(export_report.notes_exported, 2);
        assert_eq!(export_report.audio_exported, 1);
        assert!(!is_unlocked(), "export must not unlock the global session");
        assert_eq!(
            fs::read(export_dir.join(AUDIO_SUBDIR).join("source-recording.wav")).unwrap(),
            b"fake wav bytes"
        );
        assert_eq!(
            read_note(&export_dir, &meta.id).unwrap().body,
            "Body line\n\nsecond\n"
        );
        assert!(export_dir.join(INDEX_FILE).exists());
        assert!(export_decrypted_vault(&root, PASS, &root).is_err());

        // Locked reads fail; unlock restores transparent access.
        assert!(read_note_any(&root, &meta.id).is_err());
        assert!(matches!(list_notes_any(&root), Ok((_, true))));
        assert!(unlock(&root, "wrong-passphrase").is_err());
        unlock(&root, PASS).unwrap();
        write_note_any(&root, &meta.id, "Secret", &["private".into()], "Edited").unwrap();
        delete_note_any(&root, &_tx.id).unwrap();

        assert!(disable(&root, "wrong-passphrase").is_err());
        let count = disable(&root, PASS).unwrap();
        assert_eq!(count, 1);
        assert!(!is_encrypted(&root));
        assert!(root.join(INDEX_FILE).exists());
        assert_eq!(read_note(&root, &meta.id).unwrap().body, "Edited\n");

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&export_dir);
    }

    #[test]
    fn short_passphrases_and_bad_hex_rejected() {
        let root = temp_root("short");
        assert!(enable(&root, "short").is_err());
        assert!(enable(&root, "日本語").is_err());
        assert_eq!(hex_decode("0aff").unwrap(), vec![0x0a, 0xff]);
        assert!(hex_decode("abc").is_err());
        assert!(hex_decode("é0").is_err());
        assert!(hex_decode("zz").is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn zeroize_clears_key_buffer() {
        let mut bytes = [0xA5u8; KEY_LEN];
        bytes.zeroize();
        assert_eq!(bytes, [0u8; KEY_LEN]);
    }
}
