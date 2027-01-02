//! Small shared helpers: secrets, loopback URLs and test scratch folders.

use std::fmt::Write as _;

use fs_core::FsError;

/// Compares two byte strings without an early exit, so the time taken does not
/// tell a caller how much of a token it guessed.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

/// A 128-bit token from the operating system's generator, as 32 hex digits.
///
/// Fails closed: there is no weaker fallback. Whatever needs a token does not
/// start without one.
pub(crate) fn random_token() -> Result<String, FsError> {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| {
        FsError::new(
            "security.random",
            format!("the operating system's random generator failed: {e}"),
        )
    })?;
    let mut token = String::with_capacity(32);
    for byte in bytes {
        let _ = write!(token, "{byte:02x}");
    }
    Ok(token)
}

/// The port a loopback base URL points at, or `None` when it is not loopback.
///
/// The authority is parsed rather than substring-matched, so a remote host that
/// merely contains "localhost" is never mistaken for this machine.
pub(crate) fn loopback_port(base_url: &str) -> Option<u16> {
    let (scheme, rest) = base_url.split_once("://")?;
    let default_port = if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        80
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let (host, port) = if let Some(tail) = authority.strip_prefix('[') {
        let (host, tail) = tail.split_once(']')?;
        let port = match tail.strip_prefix(':') {
            Some(p) => p.parse::<u16>().ok()?,
            None => default_port,
        };
        (host, port)
    } else {
        match authority.rsplit_once(':') {
            Some((host, p)) => (host, p.parse::<u16>().ok()?),
            None => (authority, default_port),
        }
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
    .then_some(port)
}

/// A scratch folder removed on drop (the workspace carries no `tempfile`).
#[cfg(test)]
pub(crate) struct TempDir(std::path::PathBuf);

#[cfg(test)]
impl TempDir {
    pub(crate) fn new(label: &str) -> Self {
        let token = random_token().expect("random token");
        let path = std::env::temp_dir().join(format!("fs-app-{label}-{token}"));
        std::fs::create_dir_all(&path).expect("create scratch folder");
        Self(path)
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(test)]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_matches_slice_equality() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
        assert!(!constant_time_eq(b"abc", b""));
        // A shorter string padded with NULs is still a different string.
        assert!(!constant_time_eq(b"ab\0", b"ab"));
    }

    #[test]
    fn tokens_are_32_hex_digits_and_differ() {
        let a = random_token().unwrap();
        let b = random_token().unwrap();
        assert_eq!(a.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn loopback_port_reads_the_authority_only() {
        assert_eq!(loopback_port("http://127.0.0.1:18080/v1"), Some(18080));
        assert_eq!(loopback_port("http://[::1]:8080/v1"), Some(8080));
        assert_eq!(loopback_port("https://localhost/v1"), Some(443));
        assert_eq!(loopback_port("http://localhost.example.com:1/v1"), None);
        assert_eq!(loopback_port("https://example.com/127.0.0.1:18080"), None);
    }
}
