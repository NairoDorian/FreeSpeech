//! Tauri-compatible minisign verification.
//!
//! Both the public key and each `.sig` are a whole minisign text file wrapped
//! in one more layer of base64.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use minisign_verify::{PublicKey, Signature};

use crate::UpdateError;

/// The release public key, byte for byte the value v0.11.0 ships in
/// `plugins.updater.pubkey`. Replacing it strands every existing install.
pub const PUBLIC_KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDk3RDlERTVCRDg1Q0NBQkEKUldTNnlsellXOTdabHovVEt3cHRvSzVqM2dSYmpsYytSWE9VMEM1VEs3aG5UK0NpSVZTSEUwWmEK";

fn unwrap_base64(wrapped: &str, what: &str) -> Result<String, UpdateError> {
    let bytes = STANDARD
        .decode(wrapped.trim())
        .map_err(|e| UpdateError::Signature(format!("{what} is not base64: {e}")))?;
    String::from_utf8(bytes)
        .map_err(|_| UpdateError::Signature(format!("{what} does not decode to text")))
}

/// Decodes a base64-wrapped minisign public key.
pub fn decode_public_key(wrapped: &str) -> Result<PublicKey, UpdateError> {
    PublicKey::decode(&unwrap_base64(wrapped, "public key")?)
        .map_err(|e| UpdateError::Signature(format!("bad public key: {e}")))
}

/// Decodes a base64-wrapped minisign signature.
pub fn decode_signature(wrapped: &str) -> Result<Signature, UpdateError> {
    Signature::decode(&unwrap_base64(wrapped, "signature")?)
        .map_err(|e| UpdateError::Signature(format!("bad signature: {e}")))
}

/// Fields of a trusted comment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrustedComment {
    /// The whole comment.
    pub raw: String,
    /// `timestamp:` in Unix seconds.
    pub timestamp: Option<u64>,
    /// `file:`, the name the artifact had when it was signed.
    pub file: Option<String>,
    /// `version:`, the version the artifact was signed as. Older signers omit
    /// it.
    pub version: Option<String>,
}

impl TrustedComment {
    /// Parses tab-separated `key:value` fields. Tauri's signer writes
    /// `timestamp:<n>\tfile:<name>`, and current releases add
    /// `version:<semver>`; unknown fields are ignored and none is required.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let mut comment = Self {
            raw: raw.to_owned(),
            ..Self::default()
        };
        for field in raw.split('\t') {
            let Some((key, value)) = field.split_once(':') else {
                continue;
            };
            match key.trim() {
                "timestamp" => comment.timestamp = value.trim().parse().ok(),
                "file" => comment.file = Some(value.trim_end_matches(['\r', '\n']).to_owned()),
                "version" => comment.version = Some(value.trim().to_owned()),
                _ => {}
            }
        }
        comment
    }
}

/// Verifies `data` against a wrapped signature and public key, returning the
/// authenticated trusted comment.
///
/// The file name in the comment is informational: release staging renames
/// macOS archives after signing.
pub fn verify(
    data: &[u8],
    signature: &str,
    public_key: &str,
) -> Result<TrustedComment, UpdateError> {
    let key = decode_public_key(public_key)?;
    let signature = decode_signature(signature)?;
    // `true` also accepts non-prehashed signatures, as the Tauri updater does.
    key.verify(data, &signature, true)
        .map_err(|e| UpdateError::Signature(format!("verification failed: {e}")))?;
    Ok(TrustedComment::parse(signature.trusted_comment()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::Signer;

    #[test]
    fn the_release_public_key_decodes() {
        let text = unwrap_base64(PUBLIC_KEY, "public key").unwrap();
        assert!(text.starts_with("untrusted comment: minisign public key: "));
        decode_public_key(PUBLIC_KEY).unwrap();
    }

    /// Every shipped install trusts this key ID only; a changed key strands them.
    #[test]
    fn the_release_public_key_has_expected_key_id() {
        let text = unwrap_base64(PUBLIC_KEY, "public key").unwrap();
        let (comment, key) = text.trim_end().split_once('\n').unwrap();
        assert_eq!(
            comment,
            "untrusted comment: minisign public key: 97D9DE5BD85CCABA"
        );
        assert!(key.starts_with("RWS6ylzYW97Z"), "{key}");

        // `Ed` algorithm tag, little-endian key ID, then the 32-byte Ed25519 key.
        let raw = STANDARD.decode(key).unwrap();
        assert_eq!(raw.len(), 42);
        assert_eq!(&raw[..2], b"Ed");
        let key_id = u64::from_le_bytes(raw[2..10].try_into().unwrap());
        assert_eq!(key_id, 0x97D9_DE5B_D85C_CABA);
        decode_public_key(PUBLIC_KEY).unwrap();
    }

    #[test]
    fn a_good_signature_yields_its_trusted_comment() {
        let signer = Signer::new();
        let signature = signer.sign(b"installer bytes", "timestamp:1798772645\tfile:setup.exe");
        let comment = verify(b"installer bytes", &signature, &signer.public_key).unwrap();
        assert_eq!(comment.timestamp, Some(1_798_772_645));
        assert_eq!(comment.file.as_deref(), Some("setup.exe"));
    }

    #[test]
    fn a_tampered_byte_is_rejected() {
        let signer = Signer::new();
        let signature = signer.sign(b"installer bytes", "timestamp:1\tfile:a");
        let result = verify(b"installer bytez", &signature, &signer.public_key);
        assert!(matches!(result, Err(UpdateError::Signature(_))));
    }

    #[test]
    fn an_altered_trusted_comment_is_rejected() {
        let signer = Signer::new();
        let signature = signer.sign(b"data", "timestamp:1\tfile:a");
        let text = unwrap_base64(&signature, "signature").unwrap();
        let forged = STANDARD.encode(text.replace("file:a", "file:b"));
        assert!(verify(b"data", &forged, &signer.public_key).is_err());
    }

    #[test]
    fn another_key_is_rejected() {
        let signature = Signer::new().sign(b"data", "timestamp:1\tfile:a");
        assert!(verify(b"data", &signature, PUBLIC_KEY).is_err());
        assert!(verify(b"data", &signature, &Signer::new().public_key).is_err());
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        assert!(verify(b"x", "", PUBLIC_KEY).is_err());
        assert!(verify(b"x", "not base64!", PUBLIC_KEY).is_err());
        assert!(verify(b"x", &STANDARD.encode("hello"), PUBLIC_KEY).is_err());
        assert!(decode_public_key(&STANDARD.encode([0xff, 0xfe])).is_err());
    }

    #[test]
    fn trusted_comment_needs_no_version_prefix() {
        let comment = TrustedComment::parse("timestamp:5\tfile:My App_1.0.0_x64-setup.exe");
        assert_eq!(comment.timestamp, Some(5));
        assert_eq!(comment.file.as_deref(), Some("My App_1.0.0_x64-setup.exe"));

        let extra = TrustedComment::parse("version:2\tfile:a:b\tprehashed");
        assert_eq!(extra.timestamp, None);
        assert_eq!(extra.file.as_deref(), Some("a:b"));
        assert_eq!(extra.version.as_deref(), Some("2"));
        assert_eq!(TrustedComment::parse("").file, None);
        assert_eq!(comment.version, None);

        let versioned = TrustedComment::parse("timestamp:5\tfile:a\tversion:0.10.1\r\n");
        assert_eq!(versioned.version.as_deref(), Some("0.10.1"));
    }
}
