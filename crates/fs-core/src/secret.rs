//! Secret wrapper and log/diagnostic redaction.
//!
//! Inspired by Noodle's `secret_text.rs`:
//! - [`SecretText`] redacts itself in both `Debug` and `Display` so secrets
//!   cannot leak through `{:?}` or `{}` formatting.
//! - [`redact_secrets`] strips known provider token prefixes (`sk-`, `hf_`,
//!   `ghp_`, `gho_`, `github_pat_`, `glpat-`, `xoxb-`, `xoxp-`, `AKIA`, `AIza`),
//!   `Authorization: Bearer ...` headers, `api_key=...` assignments, URL
//!   credentials, and PEM private keys.

use regex::Regex;
use std::borrow::Cow;
use std::fmt;
use std::sync::LazyLock;

/// Replacement placeholder written wherever a secret is redacted.
pub const REDACTED: &str = "[REDACTED]";

/// Setting/field name substrings that denote a secret value (`_` normalized for `-`).
const SECRET_NAMES: [&str; 10] = [
    "password",
    "passwd",
    "passphrase",
    "secret",
    "api_key",
    "apikey",
    "access_key",
    "private_key",
    "stream_key",
    "credential",
];

/// Well-known service key prefixes and their minimum total token length.
const KEYS_BEGIN: [(&str, usize); 10] = [
    ("sk-", 16),
    ("hf_", 16),
    ("ghp_", 20),
    ("gho_", 20),
    ("github_pat_", 30),
    ("glpat-", 20),
    ("xoxb-", 20),
    ("xoxp-", 20),
    ("AKIA", 20),
    ("AIza", 30),
];

/// Marker for PEM private key headers/footers.
const PRIVATE_KEY_MARKER: &str = concat!("PRIVATE ", "KEY-----");

/// Wrapper for secret strings that never prints its contents in `Debug` or `Display`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct SecretText(String);

impl SecretText {
    /// Wraps a secret string.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Explicitly accesses the underlying secret text.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Returns whether the secret is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Byte length of the underlying secret.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl From<String> for SecretText {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for SecretText {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl fmt::Debug for SecretText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

impl fmt::Display for SecretText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Returns whether a setting or field `name` denotes a secret.
///
/// Variable-name indirections (`*_variable`) are not themselves secrets.
#[must_use]
pub fn is_secret_key_name(name: &str) -> bool {
    let normalized = name.to_ascii_lowercase().replace('-', "_");
    !normalized.ends_with("_variable")
        && (normalized.ends_with("token")
            || SECRET_NAMES
                .iter()
                .any(|secret| normalized.contains(secret)))
}

static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:(Bearer)\s+[A-Za-z0-9._~+/=-]{6,}|(Authorization\s*:\s*Basic)\s+[A-Za-z0-9+/=]{6,}|(Basic)\s+(?:[A-Za-z0-9+/=]*[0-9+/=][A-Za-z0-9+/=]*))",
    )
    .expect("valid bearer regex")
});

static SERVICE_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?-u:\b)(?:sk-[A-Za-z0-9_-]{13,}|hf_[A-Za-z0-9]{13,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{19,}|glpat-[A-Za-z0-9_-]{14,}|xox[bp]-[A-Za-z0-9-]{15,}|AKIA[0-9A-Z]{16,}|AIza[0-9A-Za-z_-]{26,})(?-u:\b)",
    )
    .expect("valid service token regex")
});

static KEY_VALUE_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)((?:api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|client[_-]?secret|auth[_-]?token|access[_-]?token|refresh[_-]?token|secret|token|password|passwd|passphrase)\s*["']?\s*[:=]\s*(?:Some\s*\(\s*)?)("[^"]*"|'[^']*'|[^"'\s&,;}{<>()]+)"#,
    )
    .expect("valid key-value secret regex")
});

static URL_CREDS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(://[^/\s:@]+:)([^/\s@]+)(@)").expect("valid url creds regex"));

fn strip_quotes(value: &str) -> &str {
    if value.len() >= 2
        && ((value.starts_with('"') && value.ends_with('"'))
            || (value.starts_with('\'') && value.ends_with('\'')))
    {
        &value[1..value.len() - 1]
    } else {
        value
    }
}

fn is_placeholder(value: &str) -> bool {
    let inner = strip_quotes(value).trim();
    inner.is_empty() || inner.starts_with('$') || inner.starts_with('<') || inner.contains('{')
}

fn is_service_key_word(word: &str) -> bool {
    KEYS_BEGIN
        .iter()
        .any(|(prefix, min_len)| word.starts_with(*prefix) && word.len() >= *min_len)
        && word
            .chars()
            .any(|c| c.is_ascii_digit() || c.is_ascii_alphabetic())
}

/// Returns whether `text` appears to contain a secret token, credential, or private key.
#[must_use]
pub fn contains_secret(text: &str) -> bool {
    if text.contains(PRIVATE_KEY_MARKER) {
        return true;
    }
    if BEARER_RE.is_match(text) || SERVICE_TOKEN_RE.is_match(text) {
        return true;
    }
    if URL_CREDS_RE
        .captures_iter(text)
        .any(|cap| cap.get(2).is_some_and(|m| !is_placeholder(m.as_str())))
    {
        return true;
    }
    if KEY_VALUE_SECRET_RE
        .captures_iter(text)
        .any(|cap| cap.get(2).is_some_and(|m| !is_placeholder(m.as_str())))
    {
        return true;
    }
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-')))
        .any(is_service_key_word)
}

/// Redacts known secret tokens, bearer headers, API key assignments, URL
/// credentials, and PEM private keys from `text`.
#[must_use]
pub fn redact_secrets(text: &str) -> Cow<'_, str> {
    if !contains_secret(text) {
        return Cow::Borrowed(text);
    }
    if text.contains(PRIVATE_KEY_MARKER) {
        return Cow::Borrowed(REDACTED);
    }

    let step1 = BEARER_RE.replace_all(text, |caps: &regex::Captures<'_>| {
        let scheme = caps
            .get(1)
            .or_else(|| caps.get(2))
            .or_else(|| caps.get(3))
            .map_or("Bearer", |m| m.as_str());
        format!("{scheme} {REDACTED}")
    });

    let step2 = SERVICE_TOKEN_RE.replace_all(&step1, REDACTED);

    let step3 = URL_CREDS_RE.replace_all(&step2, |caps: &regex::Captures<'_>| {
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let pass = caps.get(2).map_or("", |m| m.as_str());
        let at = caps.get(3).map_or("@", |m| m.as_str());
        if is_placeholder(pass) {
            caps.get(0)
                .map_or_else(String::new, |m| m.as_str().to_owned())
        } else {
            format!("{prefix}{REDACTED}{at}")
        }
    });

    let step4 = KEY_VALUE_SECRET_RE.replace_all(&step3, |caps: &regex::Captures<'_>| {
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let val = caps.get(2).map_or("", |m| m.as_str());
        if is_placeholder(val) {
            caps.get(0)
                .map_or_else(String::new, |m| m.as_str().to_owned())
        } else if val.starts_with('"') && val.ends_with('"') {
            format!("{prefix}\"{REDACTED}\"")
        } else if val.starts_with('\'') && val.ends_with('\'') {
            format!("{prefix}'{REDACTED}'")
        } else {
            format!("{prefix}{REDACTED}")
        }
    });

    Cow::Owned(step4.into_owned())
}

/// Redacts a named setting's `value` if its `name` denotes a secret or if `value`
/// itself contains a secret.
#[must_use]
pub fn redact_setting<'a>(name: &str, value: &'a str) -> Cow<'a, str> {
    if !value.trim().is_empty() && is_secret_key_name(name) {
        return Cow::Borrowed(REDACTED);
    }
    redact_secrets(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_text_redacts_debug_and_display() {
        let secret = SecretText::new("sk-1234567890abcdefghijklmnop");
        assert_eq!(format!("{secret}"), REDACTED);
        assert_eq!(format!("{secret:?}"), REDACTED);
        assert_eq!(secret.expose(), "sk-1234567890abcdefghijklmnop");
        assert!(!secret.is_empty());
        assert_eq!(secret.len(), 29);
    }

    #[test]
    fn redacts_service_prefixes_bearer_api_keys_and_urls() {
        let openai = "using key sk-proj1234567890abcdef for llm";
        assert_eq!(redact_secrets(openai), "using key [REDACTED] for llm");

        let hf = "download token hf_abcdefghijklmnopqrstuvwxyz1234";
        assert_eq!(redact_secrets(hf), "download token [REDACTED]");

        let bearer = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig";
        assert_eq!(redact_secrets(bearer), "Authorization: Bearer [REDACTED]");

        let kv = "request ?api_key=mysecretvalue123&model=whisper";
        assert_eq!(
            redact_secrets(kv),
            "request ?api_key=[REDACTED]&model=whisper"
        );

        let url = "https://alice:s3cr3tpass@example.com/api";
        assert_eq!(
            redact_secrets(url),
            "https://alice:[REDACTED]@example.com/api"
        );

        let pem = concat!(
            "-----BEGIN PRIVATE ",
            "KEY-----\nMIIEvQIBADANBgkq\n-----END PRIVATE ",
            "KEY-----"
        );
        assert_eq!(redact_secrets(pem), REDACTED);
    }

    #[test]
    fn leaves_non_secrets_and_placeholders_untouched() {
        for safe in [
            "Transcription completed in 142 ms",
            "api_key=$FREESPEECH_API_KEY",
            "max_tokens = 4096",
            "password_variable = \"MY_SECRET_ENV\"",
        ] {
            assert!(!contains_secret(safe), "false positive on: {safe}");
            assert_eq!(redact_secrets(safe), safe);
        }
        assert!(is_secret_key_name("api_key"));
        assert!(is_secret_key_name("LLAMA_API_KEY"));
        assert!(!is_secret_key_name("api_key_variable"));
        assert_eq!(redact_setting("api_key", "raw-value"), REDACTED);
        assert_eq!(redact_setting("api_key", ""), "");
    }
}
