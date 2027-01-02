//! Resumable, SHA-256 verified HTTP model downloader built on `ureq` 3.x + `rustls`.
//!
//! Pure synchronous streaming I/O designed to run on a dedicated background
//! thread with cooperative cancellation via [`AtomicBool`] and throttled
//! progress callbacks.

use fs_core::FsError;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use ureq::Agent;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// Connection setup bound for direct HTTP downloads.
pub const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// No headers or body bytes for this long aborts the transfer (keeping the
/// partial file for resume).
pub const DOWNLOAD_STALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Default minimum spacing between progress callbacks (~10 Hz).
const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);

/// Configuration for [`download_http_resumable`] and [`download_model_to_path`].
#[derive(Debug, Clone)]
pub struct DownloadConfig {
    pub connect_timeout: Duration,
    pub stall_timeout: Duration,
    pub user_agent: String,
    pub progress_throttle: Duration,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            connect_timeout: HTTP_CONNECT_TIMEOUT,
            stall_timeout: DOWNLOAD_STALL_TIMEOUT,
            user_agent: fs_core::identity::user_agent(env!("CARGO_PKG_VERSION")),
            progress_throttle: PROGRESS_THROTTLE,
        }
    }
}

/// Progress snapshot emitted while downloading a model file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub downloaded: u64,
    pub total: u64,
    pub percentage: f64,
}

/// Lifecycle events emitted by the downloader.
#[derive(Debug, Clone, PartialEq)]
pub enum DownloadEvent {
    Progress(DownloadProgress),
    VerificationStarted { model_id: String },
    VerificationCompleted { model_id: String },
}

/// Outcome of a resumable download request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpDownloadOutcome {
    /// Full file downloaded (and SHA-256 verified when a hash was provided).
    Completed,
    /// Cancelled cooperatively; partial bytes are preserved for resume.
    Cancelled,
}

/// Build a `ureq` 3.x agent using `rustls` + WebPKI roots and manual status handling.
#[must_use]
pub fn build_agent(config: &DownloadConfig) -> Agent {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(RootCerts::WebPki)
        .build();
    Agent::config_builder()
        .tls_config(tls)
        .user_agent(config.user_agent.as_str())
        .timeout_connect(Some(config.connect_timeout))
        .timeout_recv_response(Some(config.stall_timeout))
        .timeout_per_read(Some(config.stall_timeout))
        .http_status_as_error(false)
        .build()
        .new_agent()
}

/// Start offset of a `Content-Range: bytes <start>-<end>/<total>` header.
#[must_use]
fn content_range_start(value: &str) -> Option<u64> {
    let range = value.trim().strip_prefix("bytes")?.trim_start();
    range.split('-').next()?.trim().parse().ok()
}

/// Compute the lowercase hex SHA-256 digest of `path` using 64 KiB chunks.
pub fn compute_sha256(path: &Path) -> Result<String, FsError> {
    let mut file = File::open(path).map_err(|e| {
        FsError::from_io(
            "download.sha256_open",
            format!("cannot open {} for SHA-256 verification", path.display()),
            e,
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(|e| {
            FsError::from_io(
                "download.sha256_read",
                format!("failed reading {} for SHA-256 verification", path.display()),
                e,
            )
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Verify `path`'s SHA-256 against `expected_sha256` (if provided).
/// Deletes `path` on mismatch or read error so the next attempt starts clean.
pub fn verify_sha256(
    path: &Path,
    expected_sha256: Option<&str>,
    model_id: &str,
) -> Result<(), FsError> {
    let Some(expected) = expected_sha256 else {
        return Ok(());
    };
    match compute_sha256(path) {
        Ok(actual) if actual.eq_ignore_ascii_case(expected) => {
            info!("SHA-256 verified for model {model_id}");
            Ok(())
        }
        Ok(actual) => {
            warn!("SHA-256 mismatch for model {model_id}: expected {expected}, got {actual}");
            let _ = fs::remove_file(path);
            Err(FsError::new(
                "download.sha256_mismatch",
                format!("Download verification failed for model {model_id}: file is corrupt"),
            )
            .with_remedy("Retry the download"))
        }
        Err(err) => {
            let _ = fs::remove_file(path);
            Err(err.context(format!("failed to verify download for model {model_id}")))
        }
    }
}

fn verify_with_events(
    model_id: &str,
    path: &Path,
    expected_sha256: Option<&str>,
    on_event: &(dyn Fn(DownloadEvent) + '_),
) -> Result<(), FsError> {
    on_event(DownloadEvent::VerificationStarted {
        model_id: model_id.to_owned(),
    });
    verify_sha256(path, expected_sha256, model_id)?;
    on_event(DownloadEvent::VerificationCompleted {
        model_id: model_id.to_owned(),
    });
    Ok(())
}

/// Download `url` into `partial_path` with Range resume, strict size bounds,
/// cooperative cancellation, and optional SHA-256 verification.
///
/// Leaves verified bytes in `partial_path` on [`HttpDownloadOutcome::Completed`];
/// final rename is the caller's responsibility (or use
/// [`download_model_to_path`]).
#[allow(clippy::too_many_arguments)]
pub fn download_http_resumable(
    model_id: &str,
    url: &str,
    partial_path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    cancel: &AtomicBool,
    config: &DownloadConfig,
    on_event: impl Fn(DownloadEvent),
) -> Result<HttpDownloadOutcome, FsError> {
    if cancel.load(Ordering::Acquire) {
        return Ok(HttpDownloadOutcome::Cancelled);
    }

    if let Some(parent) = partial_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            FsError::from_io(
                "download.mkdir",
                format!("cannot create directory {}", parent.display()),
                e,
            )
        })?;
    }

    let mut resume_from = partial_path.metadata().map(|m| m.len()).unwrap_or(0);
    if let Some(expected) = expected_size {
        if resume_from > expected {
            let _ = fs::remove_file(partial_path);
            resume_from = 0;
        } else if resume_from == expected && expected > 0 {
            info!("Partial download of {model_id} is already full-size; verifying");
            verify_with_events(model_id, partial_path, expected_sha256, &on_event)?;
            return Ok(HttpDownloadOutcome::Completed);
        }
    }

    if resume_from > 0 {
        info!("Resuming download of {model_id} from byte {resume_from}");
    } else {
        info!("Starting fresh download of {model_id} from {url}");
    }

    let agent = build_agent(config);
    let mut request = agent.get(url);
    if resume_from > 0 {
        request = request.header("Range", format!("bytes={resume_from}-"));
    }

    let response = request.call().map_err(|e| {
        FsError::new("download.request", format!("HTTP request failed: {e}"))
            .with_source(e)
            .with_remedy("Check network connectivity and retry")
    })?;

    if cancel.load(Ordering::Acquire) {
        return Ok(HttpDownloadOutcome::Cancelled);
    }

    let status = response.status();
    let status_code = status.as_u16();
    let content_range = response
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);

    // 416 Range Not Satisfiable.
    if resume_from > 0 && status_code == 416 {
        if expected_size.is_some() || expected_sha256.is_none() {
            let _ = fs::remove_file(partial_path);
            let msg = if expected_size.is_some() {
                "server object ends before the expected size (HTTP 416)"
            } else {
                "server rejected resume range and no SHA-256 hash can verify the partial (HTTP 416)"
            };
            return Err(FsError::new("download.range_invalid", msg));
        }
        verify_with_events(model_id, partial_path, expected_sha256, &on_event)?;
        return Ok(HttpDownloadOutcome::Completed);
    }

    // 200 to a Range request means server ignored Range — restart cleanly.
    if resume_from > 0 && status_code == 200 {
        let _ = fs::remove_file(partial_path);
        resume_from = 0;
    }

    if !status.is_success() {
        return Err(FsError::new(
            "download.http_status",
            format!("server returned HTTP {status_code}"),
        ));
    }

    // On 206 Partial Content, verify the server starts at exactly our offset.
    if resume_from > 0 && status_code == 206 {
        let starts_at = content_range.as_deref().and_then(content_range_start);
        if starts_at != Some(resume_from) {
            let _ = fs::remove_file(partial_path);
            return Err(FsError::new(
                "download.content_range",
                format!(
                    "server returned Content-Range starting at {starts_at:?}, expected {resume_from}"
                ),
            ));
        }
    }

    let body = response.into_body();
    let content_length = body.content_length();
    if let (Some(expected), Some(len)) = (expected_size, content_length)
        && resume_from + len != expected
    {
        return Err(FsError::new(
            "download.size_mismatch",
            format!(
                "server advertises {} bytes, expected {expected}",
                resume_from + len
            ),
        ));
    }

    let known_total = expected_size.or_else(|| content_length.map(|l| resume_from + l));
    let total_size = known_total.unwrap_or(0);
    let mut downloaded = resume_from;

    let mut file = if resume_from > 0 {
        OpenOptions::new().append(true).open(partial_path)
    } else {
        File::create(partial_path)
    }
    .map_err(|e| {
        FsError::from_io(
            "download.file_open",
            format!("cannot open partial file {}", partial_path.display()),
            e,
        )
    })?;

    let emit_progress = |done: u64| {
        on_event(DownloadEvent::Progress(DownloadProgress {
            model_id: model_id.to_owned(),
            downloaded: done,
            total: total_size,
            percentage: if total_size > 0 {
                (done as f64 / total_size as f64) * 100.0
            } else {
                0.0
            },
        }));
    };
    emit_progress(downloaded);

    let mut reader = body.into_with_config().limit(u64::MAX).reader();
    let mut buf = [0u8; 65536];
    let mut last_emit = Instant::now();

    loop {
        if cancel.load(Ordering::Acquire) {
            let _ = file.flush();
            return Ok(HttpDownloadOutcome::Cancelled);
        }

        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                let _ = file.flush();
                return Err(FsError::from_io(
                    "download.read",
                    "transfer interrupted or stalled",
                    e,
                )
                .with_remedy("Retry to resume from the partial download"));
            }
        };

        if let Some(cap) = known_total
            && downloaded.saturating_add(n as u64) > cap
        {
            drop(file);
            let _ = fs::remove_file(partial_path);
            return Err(FsError::new(
                "download.oversize",
                format!("server sent more than the expected {cap} bytes"),
            ));
        }

        file.write_all(&buf[..n]).map_err(|e| {
            FsError::from_io(
                "download.write",
                format!("failed writing to {}", partial_path.display()),
                e,
            )
        })?;
        downloaded = downloaded.saturating_add(n as u64);

        if last_emit.elapsed() >= config.progress_throttle {
            emit_progress(downloaded);
            last_emit = Instant::now();
        }
    }

    file.flush().map_err(|e| {
        FsError::from_io(
            "download.flush",
            format!("failed flushing {}", partial_path.display()),
            e,
        )
    })?;
    drop(file);
    emit_progress(downloaded);

    if let Some(expected) = known_total {
        let actual = partial_path.metadata().map(|m| m.len()).unwrap_or(0);
        if actual != expected {
            let _ = fs::remove_file(partial_path);
            return Err(FsError::new(
                "download.incomplete",
                format!("download incomplete: expected {expected} bytes, got {actual}"),
            ));
        }
    }

    verify_with_events(model_id, partial_path, expected_sha256, &on_event)?;
    Ok(HttpDownloadOutcome::Completed)
}

/// Download `url` into `<dest_path>.partial`, verify size + SHA-256, and
/// atomically rename into `dest_path` on completion.
#[allow(clippy::too_many_arguments)]
pub fn download_model_to_path(
    model_id: &str,
    url: &str,
    dest_path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    cancel: &AtomicBool,
    config: &DownloadConfig,
    on_event: impl Fn(DownloadEvent),
) -> Result<HttpDownloadOutcome, FsError> {
    let partial = crate::catalog::partial_path_of(dest_path);
    let outcome = download_http_resumable(
        model_id,
        url,
        &partial,
        expected_size,
        expected_sha256,
        cancel,
        config,
        on_event,
    )?;
    if outcome == HttpDownloadOutcome::Completed {
        if let Some(parent) = dest_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                FsError::from_io(
                    "download.mkdir",
                    format!("cannot create directory {}", parent.display()),
                    e,
                )
            })?;
        }
        fs::rename(&partial, dest_path).map_err(|e| {
            FsError::from_io(
                "download.finalize",
                format!(
                    "failed to move {} into {}",
                    partial.display(),
                    dest_path.display()
                ),
                e,
            )
        })?;
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn sha_hex(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn spawn_server(
        handler: impl FnOnce(String, &mut std::net::TcpStream) + Send + 'static,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]).into_owned();
            handler(req, &mut stream);
        });
        (format!("http://{addr}/model.gguf"), handle)
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fs-store-dl-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn verify_sha256_accepts_match_and_deletes_mismatch() {
        let dir = temp_dir("sha");
        let path = dir.join("model.partial");
        fs::write(&path, b"hello world").unwrap();
        let good = sha_hex(b"hello world");

        assert!(verify_sha256(&path, None, "m").is_ok());
        assert!(verify_sha256(&path, Some(&good), "m").is_ok());
        assert!(path.exists());

        let bad = "0".repeat(64);
        let err = verify_sha256(&path, Some(&bad), "m").unwrap_err();
        assert_eq!(err.code(), "download.sha256_mismatch");
        assert!(!path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_download_verifies_hash_and_renames() {
        let payload = b"tinyasr-payload-bytes-0123456789".to_vec();
        let expected_hash = sha_hex(&payload);
        let body = payload.clone();
        let (url, server) = spawn_server(move |_req, stream| {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        });

        let dir = temp_dir("fresh");
        let dest = dir.join("model.gguf");
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_cb = Arc::clone(&events);
        let cancel = AtomicBool::new(false);

        let outcome = download_model_to_path(
            "test/model",
            &url,
            &dest,
            Some(payload.len() as u64),
            Some(&expected_hash),
            &cancel,
            &DownloadConfig::default(),
            move |ev| events_cb.lock().unwrap().push(ev),
        )
        .unwrap();

        server.join().unwrap();
        assert_eq!(outcome, HttpDownloadOutcome::Completed);
        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert!(!crate::catalog::partial_path_of(&dest).exists());
        let recorded = events.lock().unwrap();
        assert!(
            recorded
                .iter()
                .any(|e| matches!(e, DownloadEvent::VerificationCompleted { .. }))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resumes_from_partial_with_206_content_range() {
        let full = b"0123456789abcdef-resumed-tail".to_vec();
        let expected_hash = sha_hex(&full);
        let split = 10usize;
        let tail = full[split..].to_vec();
        let total = full.len();

        let (url, server) = spawn_server(move |req, stream| {
            assert!(
                req.to_ascii_lowercase().contains("range: bytes=10-"),
                "expected Range header, got: {req}"
            );
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {split}-{}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                total - 1,
                tail.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(&tail).unwrap();
        });

        let dir = temp_dir("resume");
        let dest = dir.join("model.gguf");
        let partial = crate::catalog::partial_path_of(&dest);
        fs::write(&partial, &full[..split]).unwrap();

        let cancel = AtomicBool::new(false);
        let outcome = download_model_to_path(
            "test/resume",
            &url,
            &dest,
            Some(total as u64),
            Some(&expected_hash),
            &cancel,
            &DownloadConfig::default(),
            |_| {},
        )
        .unwrap();

        server.join().unwrap();
        assert_eq!(outcome, HttpDownloadOutcome::Completed);
        assert_eq!(fs::read(&dest).unwrap(), full);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_cancelled_download_skips_network() {
        let dir = temp_dir("cancel");
        let partial = dir.join("model.partial");
        let cancel = AtomicBool::new(true);
        let outcome = download_http_resumable(
            "test/cancel",
            "http://127.0.0.1:1/never-called",
            &partial,
            None,
            None,
            &cancel,
            &DownloadConfig::default(),
            |_| {},
        )
        .unwrap();
        assert_eq!(outcome, HttpDownloadOutcome::Cancelled);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_content_range_discards_partial() {
        let (url, server) = spawn_server(|_req, stream| {
            let body = b"wrong";
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-4/20\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        });
        let dir = temp_dir("badrange");
        let partial = dir.join("model.partial");
        fs::write(&partial, b"0123456789").unwrap();
        let cancel = AtomicBool::new(false);
        let err = download_http_resumable(
            "test/badrange",
            &url,
            &partial,
            Some(20),
            None,
            &cancel,
            &DownloadConfig::default(),
            |_| {},
        )
        .unwrap_err();
        server.join().unwrap();
        assert_eq!(err.code(), "download.content_range");
        assert!(!partial.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_agent_uses_per_read_stall_timeout_not_total_body_timeout() {
        let cfg = DownloadConfig {
            connect_timeout: Duration::from_secs(7),
            stall_timeout: Duration::from_secs(23),
            ..Default::default()
        };
        let agent = build_agent(&cfg);
        assert_eq!(
            agent.config().timeout_per_read(),
            Some(Duration::from_secs(23))
        );
        assert_eq!(
            agent.config().timeouts().recv_body,
            None,
            "must not cap total body transfer duration for large models"
        );
        assert_eq!(
            agent.config().timeouts().connect,
            Some(Duration::from_secs(7))
        );
    }
}
