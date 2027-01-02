//! The optional user hook: an executable `<app data>/hooks/transcription.*`
//! receives the text about to be inserted on stdin, and its stdout is inserted
//! instead.
//!
//! Opt-in by the file existing. A hook that fails, prints invalid UTF-8, runs
//! past its deadline or is cancelled leaves the text unchanged; one that
//! succeeds and prints nothing means "insert nothing".
//!
//! Windows has no shebang, so the hook is looked up under the extensions it can
//! run. A `.ps1` goes through Windows PowerShell with UTF-8 on both pipes.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use fs_core::{FailureLedger, FsError};
use log::{debug, error};

/// A hung hook is killed so it cannot leave dictation stuck.
pub const HOOK_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_HOOK_OUTPUT: u64 = 1024 * 1024;
const POLL: Duration = Duration::from_millis(10);

/// The file names a hook is looked up under, first match wins.
#[cfg(windows)]
pub const HOOK_NAMES: &[&str] = &[
    "transcription.exe",
    "transcription.cmd",
    "transcription.bat",
    "transcription.ps1",
    "transcription",
];
/// The file names a hook is looked up under.
#[cfg(not(windows))]
pub const HOOK_NAMES: &[&str] = &["transcription"];

/// The hook under `app_data/hooks`, if there is one.
#[must_use]
pub fn find_hook(app_data: &Path) -> Option<PathBuf> {
    let dir = app_data.join("hooks");
    HOOK_NAMES
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
}

/// The hook's output, or `text` unchanged when there is no hook or it fails.
pub fn run_transcription_hook(
    app_data: &Path,
    text: String,
    timeout: Duration,
    cancel: &AtomicBool,
    ledger: &FailureLedger,
) -> String {
    if text.is_empty() {
        return text;
    }
    let Some(hook) = find_hook(app_data) else {
        return text;
    };
    let started = Instant::now();
    match execute(&hook, &text, timeout, cancel) {
        Ok(output) => {
            debug!("Transcription hook ran in {:?}", started.elapsed());
            output
        }
        Err(e) => {
            error!("Transcription hook failed, using the original text: {e}");
            ledger.record("transcription-hook", &e);
            text
        }
    }
}

fn hook_command(hook: &Path) -> Command {
    #[cfg(windows)]
    if hook
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ps1"))
    {
        // Windows PowerShell uses the console code page on redirected pipes,
        // which mangles accents; the wrapper switches both to UTF-8. The path
        // is a single-quoted literal, so only `'` needs escaping.
        let literal = hook.to_string_lossy().replace('\'', "''");
        let script = format!(
            "$utf8 = New-Object System.Text.UTF8Encoding $false; \
             [Console]::InputEncoding = $utf8; [Console]::OutputEncoding = $utf8; \
             [Console]::In.ReadToEnd() | & '{literal}'"
        );
        let mut command = Command::new("powershell.exe");
        command.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &script,
        ]);
        return command;
    }
    // `.exe` directly; the standard library runs `.cmd` / `.bat` through
    // cmd.exe with its own argument escaping.
    Command::new(hook)
}

/// Reads a pipe on its own thread so neither side blocks on a full buffer.
/// Keeps at most one byte more than the limit and discards the rest.
fn collect(source: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut source = source;
        let mut kept = Vec::new();
        let _ = (&mut source)
            .take(MAX_HOOK_OUTPUT + 1)
            .read_to_end(&mut kept);
        let _ = std::io::copy(&mut source, &mut std::io::sink());
        let _ = tx.send(kept);
    });
    rx
}

/// Waits for a value until `deadline`, giving up when `cancel` is set.
fn receive(
    rx: &mpsc::Receiver<Vec<u8>>,
    deadline: Instant,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, FsError> {
    loop {
        match rx.recv_timeout(POLL) {
            Ok(bytes) => return Ok(bytes),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(FsError::new("hook.io", "its output could not be read"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        check_deadline(deadline, cancel)?;
    }
}

fn check_deadline(deadline: Instant, cancel: &AtomicBool) -> Result<(), FsError> {
    if cancel.load(Ordering::Acquire) {
        return Err(FsError::new("hook.cancelled", "cancelled"));
    }
    if Instant::now() >= deadline {
        return Err(FsError::new("hook.timeout", "it timed out"));
    }
    Ok(())
}

fn execute(
    hook: &Path,
    text: &str,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<String, FsError> {
    let mut command = hook_command(hook);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        // CREATE_NO_WINDOW: a console hook would flash over the target window.
        command.creation_flags(0x0800_0000);
    }
    let deadline = Instant::now() + timeout;
    let mut child = command
        .spawn()
        .map_err(|e| FsError::from_io("hook.spawn", format!("could not start it: {e}"), e))?;

    if let Some(mut stdin) = child.stdin.take() {
        let input = text.as_bytes().to_vec();
        std::thread::spawn(move || {
            // A hook may exit without reading; dropping `stdin` closes it.
            let _ = stdin.write_all(&input);
        });
    }
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(FsError::new("hook.io", "its pipes are missing"));
    };
    let stdout = collect(stdout);
    let stderr = collect(stderr);

    let finished = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {}
            Err(e) => break Err(FsError::from_io("hook.wait", "could not watch it", e)),
        }
        if let Err(e) = check_deadline(deadline, cancel) {
            break Err(e);
        }
        std::thread::sleep(POLL);
    };
    let status = match finished {
        Ok(status) => status,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };

    let output = receive(&stdout, deadline, cancel)?;
    if !status.success() {
        let said = receive(&stderr, deadline, cancel).unwrap_or_default();
        return Err(FsError::new(
            "hook.failed",
            format!(
                "it exited with {status}: {}",
                String::from_utf8_lossy(&said).trim()
            ),
        ));
    }
    if output.len() as u64 > MAX_HOOK_OUTPUT {
        return Err(FsError::new("hook.output", "it printed too much"));
    }
    let output = String::from_utf8(output)
        .map_err(|_| FsError::new("hook.output", "its output is not UTF-8"))?;
    Ok(strip_one_line_ending(&output).to_owned())
}

/// Drops one trailing line ending, so `echo` output does not submit a terminal
/// line; any other whitespace is the hook's to keep.
fn strip_one_line_ending(output: &str) -> &str {
    output
        .strip_suffix("\r\n")
        .or_else(|| output.strip_suffix('\n'))
        .unwrap_or(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TempDir;

    /// Accented text through a hook: the pipes must stay UTF-8.
    const SAMPLE: &str = "Ça marche — déjà vu, 東京";

    fn run(dir: &TempDir, timeout: Duration) -> (String, FailureLedger) {
        let ledger = FailureLedger::new();
        let out = run_transcription_hook(
            dir.path(),
            SAMPLE.to_owned(),
            timeout,
            &AtomicBool::new(false),
            &ledger,
        );
        (out, ledger)
    }

    #[cfg(windows)]
    fn write_hook(dir: &TempDir, name: &str, body: &str) {
        let hooks = dir.path().join("hooks");
        std::fs::create_dir_all(&hooks).unwrap();
        std::fs::write(hooks.join(name), body).unwrap();
    }

    #[test]
    fn without_a_hook_the_text_is_unchanged() {
        let dir = TempDir::new("no-hook");
        let (out, ledger) = run(&dir, HOOK_TIMEOUT);
        assert_eq!(out, SAMPLE);
        assert!(ledger.is_empty());
    }

    #[test]
    fn one_line_ending_is_dropped_and_no_more() {
        assert_eq!(strip_one_line_ending("hello\r\n"), "hello");
        assert_eq!(strip_one_line_ending("hello\n\n"), "hello\n");
        assert_eq!(strip_one_line_ending("hello "), "hello ");
    }

    #[cfg(windows)]
    #[test]
    fn a_powershell_hook_rewrites_the_text_in_utf8() {
        let dir = TempDir::new("ps1-hook");
        write_hook(
            &dir,
            "transcription.ps1",
            "$text = -join $input\n\"[$text]\"\n",
        );
        let (out, ledger) = run(&dir, HOOK_TIMEOUT);
        assert_eq!(out, format!("[{SAMPLE}]"), "{:?}", ledger.format_detail());
    }

    #[cfg(windows)]
    #[test]
    fn a_failing_or_hung_hook_leaves_the_text() {
        let dir = TempDir::new("bad-hook");
        write_hook(
            &dir,
            "transcription.cmd",
            "@echo off\r\necho broken 1>&2\r\nexit /b 3\r\n",
        );
        let (out, ledger) = run(&dir, HOOK_TIMEOUT);
        assert_eq!(out, SAMPLE);
        assert!(ledger.format_detail().unwrap().contains("broken"));

        let dir = TempDir::new("hung-hook");
        write_hook(&dir, "transcription.ps1", "Start-Sleep -Seconds 20\n");
        let (out, ledger) = run(&dir, Duration::from_secs(2));
        assert_eq!(out, SAMPLE);
        assert!(ledger.format_detail().unwrap().contains("timed out"));
    }

    #[cfg(unix)]
    #[test]
    fn a_shell_hook_rewrites_the_text() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("sh-hook");
        let hooks = dir.path().join("hooks");
        std::fs::create_dir_all(&hooks).unwrap();
        let hook = hooks.join("transcription");
        std::fs::write(&hook, "#!/bin/sh\nprintf '[%s]\\n' \"$(cat)\"\n").unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();
        let (out, _) = run(&dir, HOOK_TIMEOUT);
        assert_eq!(out, format!("[{SAMPLE}]"));
    }
}
