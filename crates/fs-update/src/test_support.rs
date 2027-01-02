//! Helpers shared by the unit tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

/// A throwaway key that signs the way Tauri's release signer does.
pub struct Signer {
    keys: minisign::KeyPair,
    /// Base64-wrapped public key, as in `tauri.conf.json`.
    pub public_key: String,
}

impl Signer {
    pub fn new() -> Self {
        let keys = minisign::KeyPair::generate_unencrypted_keypair(minisign::KeyAlgorithm::Ed25519)
            .expect("key pair");
        let text = keys.pk.to_box().expect("public key box").into_string();
        Self {
            public_key: STANDARD.encode(text),
            keys,
        }
    }

    /// Base64-wrapped `.sig` contents for `data`.
    pub fn sign(&self, data: &[u8], trusted_comment: &str) -> String {
        let signature = minisign::sign(
            Some(&self.keys.pk),
            &self.keys.sk,
            std::io::Cursor::new(data),
            Some(trusted_comment),
            Some("signature from a test key"),
        )
        .expect("sign");
        STANDARD.encode(signature.into_string())
    }
}

/// A new directory under the system temp directory, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(purpose: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "{}-test-{purpose}-{}-{}",
            fs_core::identity::SLUG,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
