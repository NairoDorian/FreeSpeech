//! Manifest fetch and artifact download over `ureq` (rustls, webpki roots).
//!
//! An artifact is written to `<name>.part`, verified, and only then renamed to
//! its final name, so a file under the final name has passed verification.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use fs_core::identity;

use crate::UpdateError;
use crate::manifest::{Manifest, PlatformEntry};
use crate::verify::{self, TrustedComment};

const MANIFEST_LIMIT: u64 = 1024 * 1024;
const ARTIFACT_LIMIT: u64 = 2 * 1024 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const MANIFEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Upper bound on a whole artifact transfer.
const BODY_TIMEOUT: Duration = Duration::from_secs(60 * 60);
/// Longest silence between two reads before a download is abandoned.
const STALL_TIMEOUT: Duration = Duration::from_secs(30);
/// How often cancellation is observed while waiting for bytes.
const CANCEL_POLL: Duration = Duration::from_millis(100);
const CHUNK: usize = 64 * 1024;

/// Bytes received so far and the total, when the server sends one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// Bytes written.
    pub downloaded: u64,
    /// `Content-Length`, if present.
    pub total: Option<u64>,
}

/// A downloaded artifact whose signature has been checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedArtifact {
    /// Final path of the file.
    pub path: PathBuf,
    /// The signature it passed, kept so it can be checked again before launch.
    pub signature: String,
    /// The signed comment.
    pub comment: TrustedComment,
}

impl VerifiedArtifact {
    /// Reads the file again and re-checks it. Call right before running it: it
    /// sat in a temporary directory since the download.
    pub fn reverify(&self, public_key: &str) -> Result<(), UpdateError> {
        let bytes = fs::read(&self.path)?;
        verify::verify(&bytes, &self.signature, public_key).map(drop)
    }
}

/// HTTPS is required. Plain HTTP is allowed to loopback only, for the local
/// upgrade rehearsal; signatures are checked either way.
fn check_url(url: &str) -> Result<bool, UpdateError> {
    if url.starts_with("https://") {
        return Ok(true);
    }
    let host = url
        .strip_prefix("http://")
        .and_then(|rest| rest.split(['/', '?', '#']).next())
        .unwrap_or_default();
    let loopback = ["127.0.0.1", "localhost", "[::1]"].iter().any(|name| {
        host.strip_prefix(name).is_some_and(|rest| {
            rest.is_empty()
                || rest
                    .strip_prefix(':')
                    .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        })
    });
    if loopback {
        Ok(false)
    } else {
        Err(UpdateError::InsecureUrl(url.to_owned()))
    }
}

fn agent(https: bool, app_version: &str, body_timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(https)
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(STALL_TIMEOUT))
        .timeout_recv_body(Some(body_timeout))
        .user_agent(identity::user_agent(app_version))
        .build()
        .into()
}

fn http_error(error: ureq::Error) -> UpdateError {
    match error {
        ureq::Error::StatusCode(code) => UpdateError::Status(code),
        ureq::Error::Timeout(_) => UpdateError::Stalled,
        other => UpdateError::Network(other.to_string()),
    }
}

fn is_transient(error: &UpdateError) -> bool {
    matches!(
        error,
        UpdateError::Status(404 | 502 | 503 | 504) | UpdateError::Stalled
    )
}

fn cancelled(cancel: &AtomicBool) -> Result<(), UpdateError> {
    if cancel.load(Ordering::Relaxed) {
        Err(UpdateError::Cancelled)
    } else {
        Ok(())
    }
}

/// Runs `attempt`, retrying after each of `backoffs` while the failure is
/// transient. A rolling release tag is briefly missing while it is replaced.
fn with_retry<T>(
    backoffs: &[Duration],
    cancel: &AtomicBool,
    mut attempt: impl FnMut() -> Result<T, UpdateError>,
) -> Result<T, UpdateError> {
    let mut remaining = backoffs.iter();
    loop {
        cancelled(cancel)?;
        match attempt() {
            Err(error) if is_transient(&error) => {
                let Some(backoff) = remaining.next() else {
                    return Err(error);
                };
                log::debug!("update check failed transiently, retrying: {error}");
                let mut waited = Duration::ZERO;
                while waited < *backoff {
                    cancelled(cancel)?;
                    std::thread::sleep(CANCEL_POLL);
                    waited += CANCEL_POLL;
                }
            }
            other => return other,
        }
    }
}

/// Fetches and parses a `latest.json`.
pub fn fetch_manifest(
    url: &str,
    app_version: &str,
    cancel: &AtomicBool,
) -> Result<Manifest, UpdateError> {
    let https = check_url(url)?;
    let agent = agent(https, app_version, MANIFEST_TIMEOUT);
    let backoffs = [Duration::from_secs(1), Duration::from_secs(2)];
    let text = with_retry(&backoffs, cancel, || {
        let mut response = agent.get(url).call().map_err(http_error)?;
        response
            .body_mut()
            .with_config()
            .limit(MANIFEST_LIMIT)
            .read_to_string()
            .map_err(http_error)
    })?;
    Manifest::parse(&text)
}

/// The local file name for a download URL: its last path segment, reduced to a
/// safe character set.
pub fn file_name_from_url(url: &str) -> Result<String, UpdateError> {
    let path = url.split(['?', '#']).next().unwrap_or_default();
    let last = path.rsplit('/').next().unwrap_or_default();

    let mut bytes = Vec::with_capacity(last.len());
    let mut rest = last.as_bytes();
    while let Some((&first, tail)) = rest.split_first() {
        let escaped = (first == b'%')
            .then(|| tail.get(..2))
            .flatten()
            .filter(|hex| hex.iter().all(u8::is_ascii_hexdigit))
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match escaped {
            Some(byte) => {
                bytes.push(byte);
                rest = &tail[2..];
            }
            None => {
                bytes.push(first);
                rest = tail;
            }
        }
    }

    let name: String = String::from_utf8_lossy(&bytes)
        .chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() => c,
            '.' | '_' | '-' | '+' | ' ' | '(' | ')' => c,
            _ => '_',
        })
        .collect();
    let name = name.trim_matches([' ', '.']).to_owned();
    if name.is_empty() {
        Err(UpdateError::Manifest(format!("no file name in `{url}`")))
    } else {
        Ok(name)
    }
}

/// Copies `reader` into `sink`, reporting progress.
///
/// Reading happens on a helper thread so that cancellation and a silent server
/// are noticed while a read is blocked; `ureq` has no per-read timeout. An
/// abandoned helper ends when its socket does, at the latest at `BODY_TIMEOUT`.
fn copy_body(
    mut reader: impl Read + Send + 'static,
    sink: &mut impl Write,
    total: Option<u64>,
    stall: Duration,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<u64, UpdateError> {
    let (sender, receiver) = mpsc::sync_channel::<std::io::Result<Vec<u8>>>(4);
    std::thread::Builder::new()
        .name("update-download".into())
        .spawn(move || {
            let mut buffer = vec![0; CHUNK];
            loop {
                let message = match reader.read(&mut buffer) {
                    Ok(count) => Ok(buffer[..count].to_vec()),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => Err(e),
                };
                let last = !matches!(&message, Ok(chunk) if !chunk.is_empty());
                if sender.send(message).is_err() || last {
                    break;
                }
            }
        })?;

    let mut downloaded = 0u64;
    let mut silent = Duration::ZERO;
    loop {
        cancelled(cancel)?;
        let chunk = match receiver.recv_timeout(CANCEL_POLL.min(stall)) {
            Ok(Ok(chunk)) => chunk,
            Ok(Err(e)) => return Err(UpdateError::Network(e.to_string())),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                silent += CANCEL_POLL.min(stall);
                if silent >= stall {
                    return Err(UpdateError::Stalled);
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(UpdateError::Network("download thread stopped".into()));
            }
        };
        if chunk.is_empty() {
            break;
        }
        silent = Duration::ZERO;
        downloaded += chunk.len() as u64;
        if downloaded > ARTIFACT_LIMIT {
            return Err(UpdateError::Network(
                "artifact exceeds the size limit".into(),
            ));
        }
        sink.write_all(&chunk)?;
        progress(Progress { downloaded, total });
    }

    match total {
        Some(expected) if expected != downloaded => Err(UpdateError::Network(format!(
            "truncated: got {downloaded} of {expected} bytes"
        ))),
        _ => Ok(downloaded),
    }
}

/// Verifies `part` and renames it to `target`. `part` is removed on failure.
fn finalize(
    part: &Path,
    target: &Path,
    signature: &str,
    public_key: &str,
) -> Result<VerifiedArtifact, UpdateError> {
    let outcome = fs::read(part)
        .map_err(UpdateError::from)
        .and_then(|bytes| verify::verify(&bytes, signature, public_key))
        .and_then(|comment| {
            fs::rename(part, target)?;
            Ok(VerifiedArtifact {
                path: target.to_owned(),
                signature: signature.to_owned(),
                comment,
            })
        });
    if outcome.is_err() {
        let _ = fs::remove_file(part);
    }
    outcome
}

/// Downloads `entry` into `dir` and verifies it.
pub fn download_artifact(
    entry: &PlatformEntry,
    dir: &Path,
    public_key: &str,
    app_version: &str,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<VerifiedArtifact, UpdateError> {
    let https = check_url(&entry.url)?;
    // Fail before downloading if the manifest's signature cannot be used.
    verify::decode_signature(&entry.signature)?;
    cancelled(cancel)?;

    let name = file_name_from_url(&entry.url)?;
    let target = dir.join(&name);
    let part = dir.join(format!("{name}.part"));

    // The size check below needs the bytes as served: ask for no compression,
    // and take the length of the body as `ureq` hands it over, not the header.
    let response = agent(https, app_version, BODY_TIMEOUT)
        .get(&entry.url)
        .header("accept-encoding", "identity")
        .call()
        .map_err(http_error)?;
    let total = response.body().content_length();

    let written = File::create(&part)
        .map_err(UpdateError::from)
        .and_then(|mut file| {
            copy_body(
                response.into_body().into_reader(),
                &mut file,
                total,
                STALL_TIMEOUT,
                cancel,
                progress,
            )?;
            file.sync_all()?;
            Ok(())
        });
    if let Err(error) = written {
        let _ = fs::remove_file(&part);
        return Err(error);
    }
    finalize(&part, &target, &entry.signature, public_key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{Signer, TempDir};

    #[test]
    fn only_https_or_loopback_is_fetched() {
        assert!(check_url("https://example.invalid/a").unwrap());
        assert!(!check_url("http://127.0.0.1:8080/latest.json").unwrap());
        assert!(!check_url("http://localhost/x").unwrap());
        assert!(!check_url("http://[::1]:9000/x").unwrap());
        for url in [
            "http://example.invalid/a",
            "http://localhost.example.invalid/a",
            "http://127.0.0.1@example.invalid/a",
            "http://localhost:80@example.invalid/a",
            "file:///etc/passwd",
        ] {
            assert!(check_url(url).is_err(), "{url}");
        }
    }

    #[test]
    fn file_names_are_decoded_and_sanitized() {
        let name = |url| file_name_from_url(url).unwrap();
        assert_eq!(
            name("https://h/d/App_1.0_x64-setup.exe"),
            "App_1.0_x64-setup.exe"
        );
        assert_eq!(
            name("https://h/d/My%20App.app.tar.gz?x=1"),
            "My App.app.tar.gz"
        );
        assert_eq!(name("https://h/d/..%2F..%5Cevil.exe"), "_.._evil.exe");
        assert_eq!(name("https://h/d/100%.exe"), "100_.exe");
        assert!(file_name_from_url("https://h/d/").is_err());
        assert!(file_name_from_url("https://h/d/..").is_err());
    }

    #[test]
    fn a_body_is_copied_with_progress() {
        let data = vec![7u8; CHUNK * 3 + 5];
        let mut sink = Vec::new();
        let mut seen = Vec::new();
        let count = copy_body(
            std::io::Cursor::new(data.clone()),
            &mut sink,
            Some(data.len() as u64),
            STALL_TIMEOUT,
            &AtomicBool::new(false),
            &mut |p| seen.push(p.downloaded),
        )
        .unwrap();
        assert_eq!(count, data.len() as u64);
        assert_eq!(sink, data);
        assert!(seen.is_sorted());
        assert_eq!(seen.last(), Some(&(data.len() as u64)));
    }

    #[test]
    fn a_short_body_and_cancellation_are_errors() {
        let copy = |total, cancel: bool| {
            copy_body(
                std::io::Cursor::new(vec![1u8; 10]),
                &mut Vec::new(),
                total,
                STALL_TIMEOUT,
                &AtomicBool::new(cancel),
                &mut |_| {},
            )
        };
        assert!(matches!(
            copy(Some(11), false),
            Err(UpdateError::Network(_))
        ));
        assert!(matches!(copy(None, true), Err(UpdateError::Cancelled)));
    }

    /// Blocks until the test drops its sender.
    struct Silent(mpsc::Receiver<()>);

    impl Read for Silent {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            let _ = self.0.recv();
            Ok(0)
        }
    }

    #[test]
    fn a_silent_server_stalls() {
        let (keep_open, blocked) = mpsc::channel();
        let result = copy_body(
            Silent(blocked),
            &mut Vec::new(),
            None,
            Duration::from_millis(250),
            &AtomicBool::new(false),
            &mut |_| {},
        );
        assert!(matches!(result, Err(UpdateError::Stalled)));
        drop(keep_open);
    }

    #[test]
    fn only_a_verified_file_gets_the_final_name() {
        let dir = TempDir::new("finalize");
        let signer = Signer::new();
        let signature = signer.sign(b"good", "timestamp:1\tfile:a.exe");
        let part = dir.path().join("a.exe.part");
        let target = dir.path().join("a.exe");

        fs::write(&part, b"evil").unwrap();
        assert!(finalize(&part, &target, &signature, &signer.public_key).is_err());
        assert!(!part.exists() && !target.exists());

        fs::write(&part, b"good").unwrap();
        let artifact = finalize(&part, &target, &signature, &signer.public_key).unwrap();
        assert!(!part.exists() && target.exists());
        artifact.reverify(&signer.public_key).unwrap();

        fs::write(&target, b"swapped").unwrap();
        assert!(artifact.reverify(&signer.public_key).is_err());
    }

    #[test]
    fn transient_failures_are_retried_and_others_are_not() {
        let cancel = AtomicBool::new(false);
        let backoffs = [Duration::from_millis(1); 2];

        let mut calls = 0;
        let result = with_retry(&backoffs, &cancel, || {
            calls += 1;
            if calls < 3 {
                Err(UpdateError::Status(404))
            } else {
                Ok(calls)
            }
        });
        assert_eq!(result.unwrap(), 3);

        let mut calls = 0;
        let result: Result<(), _> = with_retry(&backoffs, &cancel, || {
            calls += 1;
            Err(UpdateError::Status(403))
        });
        assert!(matches!(result, Err(UpdateError::Status(403))));
        assert_eq!(calls, 1);
    }
}
