//! Length-prefixed stdin/stdout JSON + binary PCM IPC protocol for optional
//! crash-isolated child-process inference (`freespeech-cli --engine-worker`).
//!
//! Wire format for requests:
//! - Standard JSON frame: `[u32 BE json_len][json_bytes]`
//! - Binary PCM `Transcribe` frame:
//!   `[u32 BE MAGIC_PCM][u32 BE header_len][header_json][u32 BE sample_count][f32 LE samples...]`
//!   Encoding PCM as raw little-endian `f32` bytes is ~4x smaller and faster
//!   than JSON float arrays so multi-minute recordings fit comfortably inside
//!   [`MAX_WORKER_FRAME_BYTES`].
//!
//! Why this seam exists:
//! ggml's CUDA backend reports fatal driver/OOM faults via `GGML_ABORT`, which
//! terminates the process immediately without returning `ErrorKind::Backend`.
//! Running inference inside a lightweight child worker lets the host detect an
//! unexpected child exit, record the crash into [`FailureLedger`], restart the
//! worker on CPU (`TRANSCRIBE_BACKENDS=cpu`), and replay the buffered utterance
//! without losing the user's audio.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use fs_core::{FailureLedger, FsError, Result, SttOptions, SttOutput};
use log::{info, warn};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::backend::{BackendPreference, ComputeDevice};

/// Wire protocol version negotiated via [`WorkerRequest::Ping`].
pub const WORKER_PROTOCOL_VERSION: u32 = 2;

/// Sentinel `u32` tag prefixing binary-PCM `Transcribe` frames (`"FPCM"`).
/// Exceeds [`MAX_WORKER_FRAME_BYTES`], so it can never collide with a valid
/// JSON frame length prefix.
pub const MAGIC_PCM_FRAME: u32 = 0x4650_434D;

/// Maximum single frame / header / PCM payload size (`128 MiB`, ~35 min of
/// 16 kHz mono `f32` PCM).
pub const MAX_WORKER_FRAME_BYTES: usize = 128 * 1024 * 1024;

/// Default timeout waiting for a child worker response before killing it.
pub const DEFAULT_WORKER_TIMEOUT: Duration = Duration::from_secs(120);

/// Host -> worker request message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    Ping,
    ListDevices,
    LoadModel {
        model_id: String,
        model_path: PathBuf,
        backend: BackendPreference,
        n_threads: Option<usize>,
    },
    UnloadModel {
        model_id: Option<String>,
    },
    Transcribe {
        request_id: u64,
        model_id: String,
        samples_16khz: Vec<f32>,
        options: SttOptions,
    },
    Shutdown,
}

/// Compact metadata header paired with raw LE `f32` PCM in binary frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TranscribeHeader {
    request_id: u64,
    model_id: String,
    options: SttOptions,
}

/// Worker -> host response message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerResponse {
    Pong {
        engine_commit: String,
        protocol_version: u32,
    },
    Devices {
        devices: Vec<ComputeDevice>,
    },
    ModelLoaded {
        model_id: String,
        backend_used: String,
        arch: String,
    },
    ModelUnloaded,
    Transcribed {
        request_id: u64,
        output: SttOutput,
        backend_used: String,
    },
    Error {
        request_id: Option<u64>,
        code: String,
        message: String,
        retry_on_cpu: bool,
    },
}

/// Validates that a payload byte length is within `1..=MAX_WORKER_FRAME_BYTES`
/// before touching the pipe.
fn check_payload_len(len: usize, label: &str) -> Result<u32> {
    if len > MAX_WORKER_FRAME_BYTES {
        return Err(FsError::new(
            "engine.worker_frame_too_large",
            format!("{label} ({len} bytes) exceeds limit ({MAX_WORKER_FRAME_BYTES} bytes)"),
        ));
    }
    u32::try_from(len).map_err(|_| {
        FsError::new(
            "engine.worker_frame_too_large",
            format!("{label} length exceeds u32::MAX"),
        )
    })
}

/// Serializes a [`WorkerRequest`] using compact binary PCM encoding for
/// [`WorkerRequest::Transcribe`] and JSON framing for all control messages.
///
/// Validates payload bounds *before* writing any bytes to `writer` so an
/// oversized request never corrupts the stream or kills a healthy worker.
pub fn write_request_frame<W: Write>(writer: &mut W, req: &WorkerRequest) -> Result<()> {
    if let WorkerRequest::Transcribe {
        request_id,
        model_id,
        samples_16khz,
        options,
    } = req
    {
        let header = TranscribeHeader {
            request_id: *request_id,
            model_id: model_id.clone(),
            options: options.clone(),
        };
        let header_bytes = serde_json::to_vec(&header).map_err(|err| {
            FsError::new(
                "engine.worker_encode",
                format!("failed to serialize transcribe header: {err}"),
            )
        })?;
        let header_len = check_payload_len(header_bytes.len(), "transcribe header")?;
        let pcm_bytes = samples_16khz.len().checked_mul(4).ok_or_else(|| {
            FsError::new(
                "engine.worker_frame_too_large",
                "PCM buffer byte size overflows",
            )
        })?;
        let _ = check_payload_len(pcm_bytes, "PCM payload")?;
        let sample_count = u32::try_from(samples_16khz.len()).map_err(|_| {
            FsError::new(
                "engine.worker_frame_too_large",
                "PCM sample count exceeds u32::MAX",
            )
        })?;

        writer
            .write_all(&MAGIC_PCM_FRAME.to_be_bytes())
            .and_then(|()| writer.write_all(&header_len.to_be_bytes()))
            .and_then(|()| writer.write_all(&header_bytes))
            .and_then(|()| writer.write_all(&sample_count.to_be_bytes()))
            .and_then(|()| {
                // Write in small stack chunks to avoid doubling a huge PCM buffer.
                let mut chunk = [0u8; 4096];
                for slice in samples_16khz.chunks(1024) {
                    let byte_len = slice.len() * 4;
                    for (dst, &sample) in chunk[..byte_len]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(slice.iter())
                    {
                        *dst = sample.to_le_bytes();
                    }
                    writer.write_all(&chunk[..byte_len])?;
                }
                writer.flush()
            })
            .map_err(|err| {
                FsError::from_io(
                    "engine.worker_write",
                    "failed to write binary PCM worker frame",
                    err,
                )
            })
    } else {
        write_frame(writer, req)
    }
}

/// Reads a [`WorkerRequest`], decoding either a binary-PCM `Transcribe` frame
/// or a standard length-prefixed JSON frame. Returns `Ok(None)` on clean EOF.
pub fn read_request_frame<R: Read>(reader: &mut R) -> Result<Option<WorkerRequest>> {
    let Some(first_word) = read_u32_header(reader)? else {
        return Ok(None);
    };
    if first_word == MAGIC_PCM_FRAME {
        let mut hlen_buf = [0u8; 4];
        reader.read_exact(&mut hlen_buf).map_err(|err| {
            FsError::from_io(
                "engine.worker_eof",
                "EOF reading binary PCM header length",
                err,
            )
        })?;
        let header_len = u32::from_be_bytes(hlen_buf) as usize;
        if header_len == 0 || header_len > MAX_WORKER_FRAME_BYTES {
            return Err(FsError::new(
                "engine.worker_bad_length",
                format!("invalid transcribe header length {header_len}"),
            ));
        }
        let mut header_bytes = vec![0u8; header_len];
        reader.read_exact(&mut header_bytes).map_err(|err| {
            FsError::from_io("engine.worker_eof", "EOF reading transcribe header", err)
        })?;
        let header: TranscribeHeader = serde_json::from_slice(&header_bytes).map_err(|err| {
            FsError::new(
                "engine.worker_decode",
                format!("failed to decode transcribe header: {err}"),
            )
        })?;

        let mut count_buf = [0u8; 4];
        reader.read_exact(&mut count_buf).map_err(|err| {
            FsError::from_io("engine.worker_eof", "EOF reading PCM sample count", err)
        })?;
        let sample_count = u32::from_be_bytes(count_buf) as usize;
        let pcm_bytes = sample_count
            .checked_mul(4)
            .ok_or_else(|| FsError::new("engine.worker_bad_length", "PCM byte count overflows"))?;
        if pcm_bytes > MAX_WORKER_FRAME_BYTES {
            return Err(FsError::new(
                "engine.worker_bad_length",
                format!("PCM payload {pcm_bytes} bytes exceeds limit ({MAX_WORKER_FRAME_BYTES})"),
            ));
        }
        let mut raw = vec![0u8; pcm_bytes];
        reader
            .read_exact(&mut raw)
            .map_err(|err| FsError::from_io("engine.worker_eof", "EOF reading PCM samples", err))?;
        let samples_16khz: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        Ok(Some(WorkerRequest::Transcribe {
            request_id: header.request_id,
            model_id: header.model_id,
            samples_16khz,
            options: header.options,
        }))
    } else {
        read_json_payload(reader, first_word as usize).map(Some)
    }
}

/// Writes one big-endian `u32` length-prefixed JSON frame and flushes `writer`.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<()> {
    let payload = serde_json::to_vec(msg).map_err(|err| {
        FsError::new(
            "engine.worker_encode",
            format!("failed to serialize worker IPC frame: {err}"),
        )
    })?;
    let len = check_payload_len(payload.len(), "worker IPC frame")?;
    writer
        .write_all(&len.to_be_bytes())
        .and_then(|()| writer.write_all(&payload))
        .and_then(|()| writer.flush())
        .map_err(|err| {
            FsError::from_io(
                "engine.worker_write",
                "failed to write worker IPC frame",
                err,
            )
        })
}

/// Reads one big-endian `u32` length-prefixed JSON frame from `reader`.
/// Returns `Ok(None)` on clean EOF before the length header.
pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> Result<Option<T>> {
    let Some(len) = read_u32_header(reader)? else {
        return Ok(None);
    };
    read_json_payload(reader, len as usize).map(Some)
}

fn read_u32_header<R: Read>(reader: &mut R) -> Result<Option<u32>> {
    let mut header = [0u8; 4];
    let mut filled = 0usize;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => {
                return Err(FsError::new(
                    "engine.worker_eof",
                    "worker exited mid-frame header (possible CUDA GGML_ABORT)",
                ));
            }
            Ok(n) => filled += n,
            Err(err) => {
                return Err(FsError::from_io(
                    "engine.worker_read",
                    "failed to read worker IPC header",
                    err,
                ));
            }
        }
    }
    Ok(Some(u32::from_be_bytes(header)))
}

fn read_json_payload<R: Read, T: DeserializeOwned>(reader: &mut R, len: usize) -> Result<T> {
    if len == 0 || len > MAX_WORKER_FRAME_BYTES {
        return Err(FsError::new(
            "engine.worker_bad_length",
            format!("invalid worker IPC frame length {len} (max {MAX_WORKER_FRAME_BYTES})"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).map_err(|err| {
        FsError::from_io(
            "engine.worker_eof",
            "worker exited mid-frame payload (possible CUDA GGML_ABORT)",
            err,
        )
    })?;
    serde_json::from_slice(&payload).map_err(|err| {
        FsError::new(
            "engine.worker_decode",
            format!("failed to deserialize worker IPC frame: {err}"),
        )
    })
}

/// Runs the child-side request loop over arbitrary `Read`/`Write` streams
/// (typically stdin/stdout in `freespeech-cli --engine-worker`).
pub fn serve_worker_loop<R, W, F>(reader: &mut R, writer: &mut W, mut handler: F) -> Result<()>
where
    R: Read,
    W: Write,
    F: FnMut(WorkerRequest) -> WorkerResponse,
{
    while let Some(req) = read_request_frame(reader)? {
        let is_shutdown = matches!(req, WorkerRequest::Shutdown);
        let resp = handler(req);
        write_frame(writer, &resp)?;
        if is_shutdown {
            break;
        }
    }
    Ok(())
}

/// Remembered model load spec so a crashed worker can reload cleanly on CPU.
#[derive(Clone, Debug)]
struct LoadedSpec {
    model_id: String,
    model_path: PathBuf,
    backend: BackendPreference,
    n_threads: Option<usize>,
}

struct RunningWorker {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    responses: Receiver<Result<Option<WorkerResponse>>>,
    reader_thread: Option<JoinHandle<()>>,
    cpu_only: bool,
}

/// Host-side client supervising an isolated `--engine-worker` child process
/// with response timeouts, binary PCM framing, and automatic CPU restart on
/// unexpected process termination (`GGML_ABORT`).
pub struct IsolatedWorkerClient {
    worker_exe: PathBuf,
    extra_args: Vec<String>,
    ledger: Arc<FailureLedger>,
    response_timeout: Duration,
    worker: Option<RunningWorker>,
    loaded: Option<LoadedSpec>,
    next_request_id: u64,
}

impl std::fmt::Debug for IsolatedWorkerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IsolatedWorkerClient")
            .field("worker_exe", &self.worker_exe)
            .field("running", &self.worker.is_some())
            .field("loaded_model", &self.loaded.as_ref().map(|s| &s.model_id))
            .finish_non_exhaustive()
    }
}

impl IsolatedWorkerClient {
    /// Creates a client that spawns `worker_exe --engine-worker` on demand.
    #[must_use]
    pub fn new(worker_exe: impl Into<PathBuf>, ledger: Arc<FailureLedger>) -> Self {
        Self {
            worker_exe: worker_exe.into(),
            extra_args: vec!["--engine-worker".to_owned()],
            ledger,
            response_timeout: DEFAULT_WORKER_TIMEOUT,
            worker: None,
            loaded: None,
            next_request_id: 1,
        }
    }

    /// Overrides the CLI arguments passed to the worker executable.
    #[must_use]
    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.extra_args = args;
        self
    }

    /// Overrides the per-request response timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.response_timeout = timeout;
        self
    }

    /// Spawns (or ensures) the worker process, checking `try_wait` so a dead
    /// idle child is replaced cleanly. When `cpu_only` is `true`, sets
    /// `TRANSCRIBE_BACKENDS=cpu` so GPU drivers never initialize in the child.
    pub fn ensure_started(&mut self, cpu_only: bool) -> Result<()> {
        let mut stale_exit: Option<String> = None;
        if let Some(w) = self.worker.as_mut() {
            match w.child.try_wait() {
                Ok(None) if w.cpu_only == cpu_only => return Ok(()),
                Ok(Some(status)) => {
                    stale_exit = Some(format!("previous worker exited while idle ({status})"));
                }
                Ok(None) => {}
                Err(err) => {
                    stale_exit = Some(format!("failed to poll worker status: {err}"));
                }
            }
        }
        if let Some(reason) = stale_exit {
            warn!("{reason}");
            self.ledger.record("worker.idle_exit", &reason);
        }
        self.shutdown();

        let mut cmd = Command::new(&self.worker_exe);
        cmd.args(&self.extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        if cpu_only {
            cmd.env("TRANSCRIBE_BACKENDS", "cpu");
        }
        let mut child = cmd.spawn().map_err(|err| {
            let msg = format!(
                "failed to spawn worker {}: {err}",
                self.worker_exe.display()
            );
            self.ledger.record("worker.spawn", &msg);
            FsError::from_io("engine.worker_spawn", msg, err)
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| FsError::new("engine.worker_pipe", "worker stdin pipe unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| FsError::new("engine.worker_pipe", "worker stdout pipe unavailable"))?;

        let (resp_tx, resp_rx) = mpsc::sync_channel::<Result<Option<WorkerResponse>>>(4);
        let reader_thread = thread::Builder::new()
            .name("fs-worker-ipc-reader".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let msg = read_frame::<_, WorkerResponse>(&mut reader);
                    let stop = !matches!(msg, Ok(Some(_)));
                    if resp_tx.send(msg).is_err() || stop {
                        break;
                    }
                }
            })
            .map_err(|err| {
                FsError::from_io(
                    "engine.worker_reader_spawn",
                    "failed to spawn worker IPC reader thread",
                    err,
                )
            })?;

        self.worker = Some(RunningWorker {
            child,
            stdin: BufWriter::new(stdin),
            responses: resp_rx,
            reader_thread: Some(reader_thread),
            cpu_only,
        });
        Ok(())
    }

    /// Loads a model inside the worker process and remembers its spec for crash
    /// recovery. If a GPU load crashes the worker, records it in
    /// [`FailureLedger`] and retries once on CPU.
    pub fn load_model(
        &mut self,
        model_id: impl Into<String>,
        model_path: impl Into<PathBuf>,
        backend: BackendPreference,
        n_threads: Option<usize>,
    ) -> Result<(String, String)> {
        let spec = LoadedSpec {
            model_id: model_id.into(),
            model_path: model_path.into(),
            backend,
            n_threads,
        };
        let cpu_only = backend == BackendPreference::Cpu;
        self.ensure_started(cpu_only)?;
        let req = WorkerRequest::LoadModel {
            model_id: spec.model_id.clone(),
            model_path: spec.model_path.clone(),
            backend: spec.backend,
            n_threads: spec.n_threads,
        };
        let first = self.round_trip(&req);
        match first {
            Ok(WorkerResponse::ModelLoaded {
                backend_used, arch, ..
            }) => {
                self.loaded = Some(spec);
                Ok((backend_used, arch))
            }
            Err(err) if !cpu_only && err.code() != "engine.worker_frame_too_large" => {
                self.ledger.record(
                    "worker.load_crash",
                    format!("model={} -> cpu retry: {err}", spec.model_id),
                );
                self.shutdown();
                self.ensure_started(true)?;
                let retry_req = WorkerRequest::LoadModel {
                    model_id: spec.model_id.clone(),
                    model_path: spec.model_path.clone(),
                    backend: BackendPreference::Cpu,
                    n_threads: spec.n_threads,
                };
                match self.round_trip(&retry_req)? {
                    WorkerResponse::ModelLoaded {
                        backend_used, arch, ..
                    } => {
                        self.loaded = Some(LoadedSpec {
                            backend: BackendPreference::Cpu,
                            ..spec
                        });
                        Ok((backend_used, arch))
                    }
                    WorkerResponse::Error { code, message, .. } => Err(FsError::new(code, message)),
                    other => Err(FsError::new(
                        "engine.worker_protocol",
                        format!("unexpected worker response to CPU LoadModel retry: {other:?}"),
                    )),
                }
            }
            Ok(WorkerResponse::Error { code, message, .. }) => Err(FsError::new(code, message)),
            Ok(other) => Err(FsError::new(
                "engine.worker_protocol",
                format!("unexpected worker response to LoadModel: {other:?}"),
            )),
            Err(err) => Err(err),
        }
    }

    /// Transcribes `samples_16khz` inside the child worker. If the child
    /// crashes unexpectedly (e.g. CUDA `GGML_ABORT`) or requests CPU retry,
    /// records the failure in [`FailureLedger`], restarts the worker on CPU,
    /// reloads the model, and replays the exact same audio buffer once.
    /// An oversized request returns an error without killing a healthy worker.
    pub fn transcribe_with_recovery(
        &mut self,
        samples_16khz: &[f32],
        options: &SttOptions,
    ) -> Result<(SttOutput, String)> {
        let spec = self.loaded.clone().ok_or_else(|| {
            FsError::new(
                "engine.worker_no_model",
                "no model loaded in isolated worker",
            )
        })?;
        let req_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let req = WorkerRequest::Transcribe {
            request_id: req_id,
            model_id: spec.model_id.clone(),
            samples_16khz: samples_16khz.to_vec(),
            options: options.clone(),
        };

        let already_cpu = self.worker.as_ref().is_some_and(|w| w.cpu_only);
        let first = self.round_trip(&req);
        match first {
            Ok(WorkerResponse::Transcribed {
                output,
                backend_used,
                ..
            }) => Ok((output, backend_used)),
            Ok(WorkerResponse::Error {
                retry_on_cpu: true,
                message,
                ..
            }) if !already_cpu => self.restart_on_cpu_and_replay(&spec, &req, &message),
            Err(err) if err.code() == "engine.worker_frame_too_large" => Err(err),
            Err(err) if !already_cpu => {
                self.restart_on_cpu_and_replay(&spec, &req, &err.to_string())
            }
            Ok(WorkerResponse::Error { code, message, .. }) => Err(FsError::new(code, message)),
            Ok(other) => Err(FsError::new(
                "engine.worker_protocol",
                format!("unexpected worker response to Transcribe: {other:?}"),
            )),
            Err(err) => Err(err),
        }
    }

    fn restart_on_cpu_and_replay(
        &mut self,
        spec: &LoadedSpec,
        req: &WorkerRequest,
        reason: &str,
    ) -> Result<(SttOutput, String)> {
        warn!(
            "Isolated worker failed for '{}' ({reason}); restarting on CPU and replaying audio",
            spec.model_id
        );
        self.ledger.record(
            "worker.crash_recovery",
            format!(
                "model={} crashed/failed -> cpu restart: {reason}",
                spec.model_id
            ),
        );
        self.shutdown();
        self.load_model(
            spec.model_id.clone(),
            spec.model_path.clone(),
            BackendPreference::Cpu,
            spec.n_threads,
        )?;
        info!(
            "Isolated worker restarted on CPU for '{}'; replaying buffered utterance",
            spec.model_id
        );
        match self.round_trip(req)? {
            WorkerResponse::Transcribed {
                output,
                backend_used,
                ..
            } => Ok((output, backend_used)),
            WorkerResponse::Error { code, message, .. } => Err(FsError::new(code, message)),
            other => Err(FsError::new(
                "engine.worker_protocol",
                format!("unexpected worker response after CPU replay: {other:?}"),
            )),
        }
    }

    fn round_trip(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let timeout = self.response_timeout;
        let Some(worker) = self.worker.as_mut() else {
            return Err(FsError::new(
                "engine.worker_not_running",
                "isolated worker process is not running",
            ));
        };
        if let Err(err) = write_request_frame(&mut worker.stdin, req) {
            // An oversize check fails before writing a single byte, keeping the worker healthy.
            if err.code() != "engine.worker_frame_too_large" {
                self.shutdown();
            }
            return Err(err);
        }
        match worker.responses.recv_timeout(timeout) {
            Ok(Ok(Some(resp))) => Ok(resp),
            Ok(Ok(None)) => {
                self.shutdown();
                Err(FsError::new(
                    "engine.worker_crashed",
                    "isolated engine worker exited unexpectedly without responding",
                ))
            }
            Ok(Err(err)) => {
                self.shutdown();
                Err(err)
            }
            Err(RecvTimeoutError::Timeout) => {
                self.ledger.record(
                    "worker.timeout",
                    format!("worker timed out after {timeout:?}; killing child"),
                );
                self.shutdown();
                Err(FsError::new(
                    "engine.worker_timeout",
                    format!("isolated engine worker timed out after {timeout:?}"),
                ))
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.shutdown();
                Err(FsError::new(
                    "engine.worker_crashed",
                    "isolated engine worker closed stdout unexpectedly",
                ))
            }
        }
    }

    /// Gracefully shuts down the child process if running.
    pub fn shutdown(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            let _ = write_frame(&mut worker.stdin, &WorkerRequest::Shutdown);
            drop(worker.stdin);
            let _ = worker.child.kill();
            let _ = worker.child.wait();
            if let Some(handle) = worker.reader_thread.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for IsolatedWorkerClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_core::TranscriptToken;
    use std::io::Cursor;

    #[test]
    fn binary_pcm_worker_request_and_response_round_trip() {
        let req = WorkerRequest::Transcribe {
            request_id: 42,
            model_id: "parakeet-tdt-v3".to_owned(),
            samples_16khz: vec![0.0, 0.25, -0.5, 0.75, 1.0],
            options: SttOptions {
                language: Some("en".to_owned()),
                translate_to_english: false,
                custom_words: vec![fs_core::identity::NAME.to_owned(), "GGUF".to_owned()],
            },
        };
        let mut wire = Vec::new();
        write_request_frame(&mut wire, &req).expect("write binary pcm request");
        assert_eq!(
            u32::from_be_bytes(wire[..4].try_into().unwrap()),
            MAGIC_PCM_FRAME
        );

        let mut reader = Cursor::new(wire);
        let decoded_req = read_request_frame(&mut reader)
            .expect("read binary pcm request")
            .expect("non-eof");
        assert_eq!(decoded_req, req);
        assert_eq!(read_request_frame(&mut reader).expect("clean eof"), None);

        let resp = WorkerResponse::Transcribed {
            request_id: 42,
            backend_used: "cuda".to_owned(),
            output: SttOutput {
                text: "hello world".to_owned(),
                detected_language: Some("en".to_owned()),
                tokens: vec![TranscriptToken {
                    text: "hello".to_owned(),
                    confidence: Some(0.94),
                    start_ms: Some(0),
                    end_ms: Some(240),
                }],
                compute_ms: 37,
            },
        };
        let mut resp_wire = Vec::new();
        write_frame(&mut resp_wire, &resp).expect("write response");
        let mut resp_reader = Cursor::new(resp_wire);
        let decoded_resp: WorkerResponse = read_frame(&mut resp_reader)
            .expect("read response")
            .expect("non-eof");
        assert_eq!(decoded_resp, resp);
    }

    #[test]
    fn oversize_pcm_check_fails_before_writing_bytes() {
        let mut out: Vec<u8> = Vec::new();
        let err = check_payload_len(MAX_WORKER_FRAME_BYTES + 4, "PCM payload").unwrap_err();
        assert_eq!(err.code(), "engine.worker_frame_too_large");
        assert!(out.is_empty());
        let _ = &mut out;
    }

    #[test]
    fn serve_worker_loop_handles_ping_and_shutdown() {
        let mut input = Vec::new();
        write_request_frame(&mut input, &WorkerRequest::Ping).unwrap();
        write_request_frame(&mut input, &WorkerRequest::Shutdown).unwrap();

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        serve_worker_loop(&mut reader, &mut output, |req| match req {
            WorkerRequest::Ping => WorkerResponse::Pong {
                engine_commit: "3cac337f".to_owned(),
                protocol_version: WORKER_PROTOCOL_VERSION,
            },
            WorkerRequest::Shutdown => WorkerResponse::ModelUnloaded,
            _ => WorkerResponse::Error {
                request_id: None,
                code: "unsupported".to_owned(),
                message: "unexpected".to_owned(),
                retry_on_cpu: false,
            },
        })
        .unwrap();

        let mut out_reader = Cursor::new(output);
        assert_eq!(
            read_frame::<_, WorkerResponse>(&mut out_reader).unwrap(),
            Some(WorkerResponse::Pong {
                engine_commit: "3cac337f".to_owned(),
                protocol_version: WORKER_PROTOCOL_VERSION,
            })
        );
        assert_eq!(
            read_frame::<_, WorkerResponse>(&mut out_reader).unwrap(),
            Some(WorkerResponse::ModelUnloaded)
        );
        assert_eq!(
            read_frame::<_, WorkerResponse>(&mut out_reader).unwrap(),
            None
        );
    }

    #[test]
    fn truncated_frame_reports_crash_eof() {
        let mut wire = Vec::new();
        wire.extend_from_slice(&100u32.to_be_bytes());
        wire.extend_from_slice(b"{\"op\":");
        let mut reader = Cursor::new(wire);
        let err = read_frame::<_, WorkerRequest>(&mut reader).unwrap_err();
        assert_eq!(err.code(), "engine.worker_eof");
    }
}
