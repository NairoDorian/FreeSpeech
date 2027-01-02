//! Monthly-subscription CLI agent backends (`agy` and `claude`).
//!
//! Uses only official, documented CLI flags (`agy -p`, `agy models`,
//! `claude -p --bare --no-session-persistence --tools ""`). Never reads private
//! tokens, cookies, or undocumented local ports, and never passes user
//! transcripts on command-line arguments (all dictated text goes strictly over
//! child stdin).

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use fs_core::{FsError, redact_secrets, sanitize_control_bytes};
use fs_settings::CliAgentSettings;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::http::{CANCEL_POLL, Completion, MAX_REPLY_BYTES, cancelled_error};
use crate::validator::PromptPair;

const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_STDERR_BYTES: u64 = 64 * 1024;

/// The Antigravity CLI executable name on this platform.
pub const AGY_EXE: &str = if cfg!(windows) { "agy.exe" } else { "agy" };

/// The Claude Code CLI executable name on this platform.
pub const CLAUDE_EXE: &str = if cfg!(windows) {
    "claude.exe"
} else {
    "claude"
};

/// A model reported by a CLI agent backend (e.g. `agy models`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliModelInfo {
    pub id: String,
    pub label: String,
    pub provider: String,
}

fn probe_cli_in(
    configured: &str,
    exe_name: &str,
    path_env: Option<&OsStr>,
    fallback_candidates: &[PathBuf],
) -> Option<PathBuf> {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let explicit = PathBuf::from(trimmed);
        if explicit.is_file() {
            return Some(explicit);
        }
        let nested = explicit.join(exe_name);
        if nested.is_file() {
            return Some(nested);
        }
    }
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    fallback_candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
}

fn default_agy_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            let base = PathBuf::from(local_app_data);
            dirs.push(base.join("agy").join("bin").join(AGY_EXE));
            dirs.push(
                base.join("Programs")
                    .join("Antigravity")
                    .join("bin")
                    .join(AGY_EXE),
            );
        }
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            dirs.push(
                PathBuf::from(profile)
                    .join(".local")
                    .join("bin")
                    .join(AGY_EXE),
            );
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join(".local").join("bin").join(AGY_EXE));
        }
        dirs.push(PathBuf::from("/usr/local/bin").join(AGY_EXE));
        dirs.push(PathBuf::from("/opt/homebrew/bin").join(AGY_EXE));
    }
    dirs
}

fn default_claude_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            dirs.push(
                PathBuf::from(profile)
                    .join(".local")
                    .join("bin")
                    .join(CLAUDE_EXE),
            );
        }
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            let base = PathBuf::from(local_app_data);
            dirs.push(base.join("Programs").join("claude").join(CLAUDE_EXE));
            dirs.push(base.join("claude").join("bin").join(CLAUDE_EXE));
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(
                PathBuf::from(home)
                    .join(".local")
                    .join("bin")
                    .join(CLAUDE_EXE),
            );
        }
        dirs.push(PathBuf::from("/usr/local/bin").join(CLAUDE_EXE));
        dirs.push(PathBuf::from("/opt/homebrew/bin").join(CLAUDE_EXE));
    }
    dirs
}

/// Locates the `agy` binary via explicit path, `PATH`, or standard user install directories.
#[must_use]
pub fn probe_agy_binary(configured: &str) -> Option<PathBuf> {
    let path_env = std::env::var_os("PATH");
    let candidates = default_agy_candidates();
    probe_cli_in(configured, AGY_EXE, path_env.as_deref(), &candidates)
}

/// Locates the `claude` binary via explicit path, `PATH`, or standard user install directories.
#[must_use]
pub fn probe_claude_binary(configured: &str) -> Option<PathBuf> {
    let path_env = std::env::var_os("PATH");
    let candidates = default_claude_candidates();
    probe_cli_in(configured, CLAUDE_EXE, path_env.as_deref(), &candidates)
}

/// Pure argument builder for `agy` print mode.
///
/// User transcripts are never placed in argv; they are sent strictly over stdin.
#[must_use]
pub fn build_agy_args(settings: &CliAgentSettings, timeout_secs: u64) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("-p"),
        OsString::from("--output-format"),
        OsString::from("text"),
        OsString::from("--disable-slash-commands"),
    ];
    let model = settings.agy_model.trim();
    if !model.is_empty() {
        args.push(OsString::from("--model"));
        args.push(OsString::from(model));
    }
    let effort = settings.agy_effort.trim();
    if !effort.is_empty() {
        args.push(OsString::from("--effort"));
        args.push(OsString::from(effort));
    }
    args.push(OsString::from("--print-timeout"));
    args.push(OsString::from(format!("{}s", timeout_secs.max(1))));
    args
}

/// Pure argument builder for `claude` bare print mode.
///
/// `system_prompt` is strictly the static application instruction; the user's
/// dictated transcript is always piped over stdin and never passed on argv.
#[must_use]
pub fn build_claude_args(settings: &CliAgentSettings, system_prompt: &str) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("-p"),
        OsString::from("--output-format"),
        OsString::from("text"),
        OsString::from("--bare"),
        OsString::from("--no-session-persistence"),
        OsString::from("--tools"),
        OsString::from(""),
    ];
    let model = settings.claude_model.trim();
    if !model.is_empty() {
        args.push(OsString::from("--model"));
        args.push(OsString::from(model));
    }
    let effort = settings.claude_effort.trim();
    if !effort.is_empty() {
        args.push(OsString::from("--effort"));
        args.push(OsString::from(effort));
    }
    let system = system_prompt.trim();
    if !system.is_empty() {
        args.push(OsString::from("--system-prompt"));
        args.push(OsString::from(system));
    }
    args
}

fn infer_provider(model_id: &str) -> String {
    if let Some((prefix, _)) = model_id.split_once('/')
        && !prefix.is_empty()
    {
        return prefix.to_ascii_lowercase();
    }
    let lower = model_id.to_ascii_lowercase();
    if lower.starts_with("gemini") || lower.starts_with("gemma") {
        "google".to_owned()
    } else if lower.starts_with("claude") {
        "anthropic".to_owned()
    } else if lower.starts_with("gpt")
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
    {
        "openai".to_owned()
    } else {
        "agy".to_owned()
    }
}

fn parse_json_models(value: &Value) -> Option<Vec<CliModelInfo>> {
    let items = match value {
        Value::Array(arr) => arr,
        Value::Object(map) => map
            .get("models")
            .or_else(|| map.get("data"))
            .and_then(Value::as_array)?,
        _ => return None,
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items {
        let info = match item {
            Value::String(s) => {
                let id = s.trim();
                if id.is_empty() {
                    continue;
                }
                CliModelInfo {
                    id: id.to_owned(),
                    label: id.to_owned(),
                    provider: infer_provider(id),
                }
            }
            Value::Object(obj) => {
                let Some(id) = obj
                    .get("id")
                    .or_else(|| obj.get("model"))
                    .or_else(|| obj.get("name"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let label = obj
                    .get("label")
                    .or_else(|| obj.get("display_name"))
                    .or_else(|| obj.get("displayName"))
                    .or_else(|| obj.get("name"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id);
                let provider = obj
                    .get("provider")
                    .or_else(|| obj.get("vendor"))
                    .or_else(|| obj.get("owned_by"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| infer_provider(id), str::to_owned);
                CliModelInfo {
                    id: id.to_owned(),
                    label: label.to_owned(),
                    provider,
                }
            }
            _ => continue,
        };
        if seen.insert(info.id.clone()) {
            out.push(info);
        }
    }
    Some(out)
}

fn is_separator_line(line: &str) -> bool {
    !line.is_empty()
        && line.chars().all(|c| {
            matches!(
                c,
                '-' | '='
                    | '_'
                    | '+'
                    | '|'
                    | '─'
                    | '━'
                    | '═'
                    | '┼'
                    | '┬'
                    | '┴'
                    | '┌'
                    | '┐'
                    | '└'
                    | '┘'
                    | ' '
                    | '\t'
            )
        })
}

fn strip_bullet(text: &str) -> &str {
    let mut s = text.trim();
    for prefix in ["* ", "- ", "• ", "> ", "✓ ", "✔ "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
        }
    }
    s
}

fn split_multi_space(line: &str) -> Vec<&str> {
    let mut cols = Vec::new();
    let mut start = None;
    let mut spaces = 0_usize;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            if start.is_some() {
                spaces += 1;
                if spaces == 2 {
                    let s = start.take().unwrap_or(0);
                    let col = line[s..i - 1].trim();
                    if !col.is_empty() {
                        cols.push(col);
                    }
                }
            }
        } else {
            if start.is_none() {
                start = Some(i);
            }
            spaces = 0;
        }
        i += 1;
    }
    if let Some(s) = start {
        let col = line[s..].trim();
        if !col.is_empty() {
            cols.push(col);
        }
    }
    cols
}

fn is_header_cell(cell: &str) -> bool {
    matches!(
        cell.to_ascii_lowercase().as_str(),
        "id" | "model" | "models" | "model id" | "model_id" | "name" | "slug" | "available models"
    )
}

fn looks_like_model_id(token: &str) -> bool {
    !token.is_empty()
        && !token.chars().any(char::is_whitespace)
        && token.chars().any(|c| c.is_ascii_alphanumeric())
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':'))
}

/// Parses stdout from `agy models` into deduplicated [`CliModelInfo`] entries.
///
/// Supports JSON (array or `{"models": [...]}`), pipe/markdown tables,
/// multi-space or tab-separated tables, and plain line lists, skipping blank
/// lines, separators, and headers.
#[must_use]
pub fn parse_agy_models_output(stdout: &str) -> Vec<CliModelInfo> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if (trimmed.starts_with('[') || trimmed.starts_with('{'))
        && let Ok(value) = serde_json::from_str::<Value>(trimmed)
        && let Some(models) = parse_json_models(&value)
    {
        return models;
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || is_separator_line(line) {
            continue;
        }
        let cols: Vec<&str> = if line.contains('|') {
            line.trim_matches('|')
                .split('|')
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect()
        } else if line.contains('\t') {
            line.split('\t')
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect()
        } else {
            split_multi_space(line)
        };

        if cols.is_empty() {
            continue;
        }

        let first = strip_bullet(cols[0]);
        if first.is_empty() || first.ends_with(':') || is_header_cell(first) {
            continue;
        }

        let (id, label, provider) = if cols.len() >= 3 {
            (first.to_owned(), cols[1].to_owned(), cols[2].to_owned())
        } else if cols.len() == 2 {
            // Handle single-space collision between col 0 (`id label`) and col 1 (`provider`),
            // or standard two-column `id  label`.
            if let Some((head, tail)) = first.split_once(' ') {
                let tail = tail.trim();
                if looks_like_model_id(head) && !tail.is_empty() {
                    (head.to_owned(), tail.to_owned(), cols[1].to_owned())
                } else {
                    continue;
                }
            } else {
                (first.to_owned(), cols[1].to_owned(), infer_provider(first))
            }
        } else if let Some((id_part, rest)) = first.split_once('(')
            && let Some(label_part) = rest.strip_suffix(')')
        {
            let id = id_part.trim();
            let label = label_part.trim();
            (
                id.to_owned(),
                if label.is_empty() {
                    id.to_owned()
                } else {
                    label.to_owned()
                },
                infer_provider(id),
            )
        } else if let Some((head, tail)) = first.split_once(' ') {
            // Only accept a single-space line if the first token looks like a real model ID
            // (contains `-`, `/`, `_`, or `.`) so prose sentences are ignored.
            if looks_like_model_id(head) && head.contains(['-', '/', '_', '.']) {
                (
                    head.to_owned(),
                    tail.trim().to_owned(),
                    infer_provider(head),
                )
            } else {
                continue;
            }
        } else {
            (first.to_owned(), first.to_owned(), infer_provider(first))
        };

        if !looks_like_model_id(&id) {
            continue;
        }
        if seen.insert(id.clone()) {
            out.push(CliModelInfo {
                id,
                label,
                provider,
            });
        }
    }

    out
}

fn is_auth_stderr(lower_stderr: &str) -> bool {
    const AUTH_MARKERS: [&str; 12] = [
        "not logged in",
        "sign in",
        "login required",
        "unauthenticated",
        "unauthorized",
        "authentication required",
        "please authenticate",
        "auth expired",
        "session expired",
        "no active session",
        "invalid api key",
        "credentials",
    ];
    AUTH_MARKERS.iter().any(|m| lower_stderr.contains(m))
}

fn classify_cli_error(tool: &str, status_desc: &str, stderr: &str) -> FsError {
    let clean = sanitize_control_bytes(stderr.trim());
    let redacted = redact_secrets(&clean);
    let preview: String = redacted.chars().take(300).collect();
    if is_auth_stderr(&preview.to_ascii_lowercase()) {
        let detail = if preview.is_empty() {
            format!("{tool} requires authentication")
        } else {
            format!("{tool} requires authentication: {preview}")
        };
        return FsError::new("llm.cli_auth_required", detail).with_remedy(format!(
            "Run `{tool} login` in a terminal to sign in to your subscription"
        ));
    }
    let detail = if preview.is_empty() {
        format!("{tool} exited with {status_desc}")
    } else {
        format!("{tool} exited with {status_desc}: {preview}")
    };
    FsError::new("llm.cli_failed", detail)
}

fn run_cli_subprocess(
    tool_name: &str,
    exe: &Path,
    args: &[OsString],
    stdin_payload: Option<&[u8]>,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<String, FsError> {
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled_error());
    }

    let mut command = Command::new(exe);
    command
        .args(args)
        .stdin(if stdin_payload.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        // CREATE_NO_WINDOW
        command.creation_flags(0x0800_0000);
    }

    let mut child = command.spawn().map_err(|e| {
        FsError::from_io(
            "llm.cli_failed",
            format!("could not start {tool_name} ({})", exe.display()),
            e,
        )
    })?;

    if let (Some(bytes), Some(mut stdin)) = (stdin_payload, child.stdin.take()) {
        let owned = bytes.to_vec();
        if let Err(e) = std::thread::Builder::new()
            .name(format!("{tool_name}-stdin"))
            .spawn(move || {
                let _ = stdin.write_all(&owned);
            })
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(FsError::from_io(
                "llm.thread",
                format!("could not write {tool_name} stdin"),
                e,
            ));
        }
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::Builder::new()
        .name(format!("{tool_name}-stdout"))
        .spawn(move || {
            let mut out = Vec::new();
            if let Some(pipe) = stdout_pipe {
                let _ = pipe.take(MAX_REPLY_BYTES).read_to_end(&mut out);
            }
            out
        })
        .map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            FsError::from_io(
                "llm.thread",
                format!("could not read {tool_name} stdout"),
                e,
            )
        })?;

    let stderr_thread = std::thread::Builder::new()
        .name(format!("{tool_name}-stderr"))
        .spawn(move || {
            let mut out = Vec::new();
            if let Some(pipe) = stderr_pipe {
                let _ = pipe.take(MAX_STDERR_BYTES).read_to_end(&mut out);
            }
            out
        })
        .map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            FsError::from_io(
                "llm.thread",
                format!("could not read {tool_name} stderr"),
                e,
            )
        })?;

    let started = Instant::now();
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(cancelled_error());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(FsError::new(
                        "llm.timeout",
                        format!("{tool_name} timed out after {}s", timeout.as_secs()),
                    ));
                }
                std::thread::sleep(CANCEL_POLL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(FsError::from_io(
                    "llm.cli_failed",
                    format!("failed waiting for {tool_name}"),
                    e,
                ));
            }
        }
    };

    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(classify_cli_error(tool_name, &status.to_string(), &stderr));
    }

    Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

fn cli_not_found_error(tool: &str, install_hint: &str) -> FsError {
    FsError::new(
        "llm.cli_not_found",
        format!("{tool} CLI binary was not found"),
    )
    .with_remedy(install_hint)
}

/// Runs `agy models` with a 10-second timeout and parses the available model list.
///
/// # Errors
/// `llm.cli_not_found`, `llm.cli_auth_required`, `llm.cli_failed`, `llm.timeout`.
pub fn discover_agy_models(configured: &str) -> Result<Vec<CliModelInfo>, FsError> {
    let exe = probe_agy_binary(configured).ok_or_else(|| {
        cli_not_found_error(
            "agy",
            "Install Antigravity CLI (`agy`) or set its path in CLI Agent settings",
        )
    })?;
    let cancel = AtomicBool::new(false);
    let args = [OsString::from("models")];
    let stdout = run_cli_subprocess("agy", &exe, &args, None, DISCOVERY_TIMEOUT, &cancel)?;
    Ok(parse_agy_models_output(&stdout))
}

fn format_agy_stdin(prompt: &PromptPair) -> String {
    if prompt.system.trim().is_empty() {
        prompt.user.clone()
    } else {
        format!("{}\n\n{}", prompt.system.trim(), prompt.user)
    }
}

/// [`Completion`] backed by the Antigravity CLI (`agy -p`) on the user's subscription.
#[derive(Clone, Debug)]
pub struct AgyCompletion {
    pub settings: CliAgentSettings,
}

impl AgyCompletion {
    #[must_use]
    pub fn new(settings: CliAgentSettings) -> Self {
        Self { settings }
    }
}

impl Completion for AgyCompletion {
    fn complete(&self, prompt: &PromptPair, cancel: &Arc<AtomicBool>) -> Result<String, FsError> {
        if cancel.load(Ordering::Acquire) {
            return Err(cancelled_error());
        }
        let exe = probe_agy_binary(self.settings.agy_binary.as_deref().unwrap_or("")).ok_or_else(
            || {
                cli_not_found_error(
                    "agy",
                    "Install Antigravity CLI (`agy`) or set its path in CLI Agent settings",
                )
            },
        )?;
        let timeout_secs = self.settings.agy_timeout_secs.max(5);
        let args = build_agy_args(&self.settings, timeout_secs);
        let stdin_text = format_agy_stdin(prompt);
        let stdout = run_cli_subprocess(
            "agy",
            &exe,
            &args,
            Some(stdin_text.as_bytes()),
            Duration::from_secs(timeout_secs),
            cancel,
        )?;
        let reply = stdout.trim().to_owned();
        if reply.is_empty() {
            return Err(FsError::new("llm.empty", "agy returned no text"));
        }
        Ok(reply)
    }
}

/// [`Completion`] backed by Claude Code CLI (`claude -p --bare`) on the user's subscription.
#[derive(Clone, Debug)]
pub struct ClaudeCodeCompletion {
    pub settings: CliAgentSettings,
}

impl ClaudeCodeCompletion {
    #[must_use]
    pub fn new(settings: CliAgentSettings) -> Self {
        Self { settings }
    }
}

impl Completion for ClaudeCodeCompletion {
    fn complete(&self, prompt: &PromptPair, cancel: &Arc<AtomicBool>) -> Result<String, FsError> {
        if cancel.load(Ordering::Acquire) {
            return Err(cancelled_error());
        }
        let exe = probe_claude_binary(self.settings.claude_binary.as_deref().unwrap_or(""))
            .ok_or_else(|| {
                cli_not_found_error(
                    "claude",
                    "Install Claude Code CLI (`claude`) or set its path in CLI Agent settings",
                )
            })?;
        let timeout_secs = self.settings.claude_timeout_secs.max(5);
        let args = build_claude_args(&self.settings, &prompt.system);
        let stdout = run_cli_subprocess(
            "claude",
            &exe,
            &args,
            Some(prompt.user.as_bytes()),
            Duration::from_secs(timeout_secs),
            cancel,
        )?;
        let reply = stdout.trim().to_owned();
        if reply.is_empty() {
            return Err(FsError::new("llm.empty", "claude returned no text"));
        }
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TempDir;

    fn as_strings(args: Vec<OsString>) -> Vec<String> {
        args.into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn build_agy_args_uses_safe_flags_and_omits_empty_optionals() {
        let settings = CliAgentSettings {
            agy_model: "gemini-4-neon-medium".to_owned(),
            agy_effort: "high".to_owned(),
            ..CliAgentSettings::default()
        };
        let args = as_strings(build_agy_args(&settings, 45));
        assert_eq!(
            args,
            [
                "-p",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--model",
                "gemini-4-neon-medium",
                "--effort",
                "high",
                "--print-timeout",
                "45s",
            ]
        );

        let minimal = CliAgentSettings {
            agy_model: "   ".to_owned(),
            agy_effort: String::new(),
            ..CliAgentSettings::default()
        };
        let args = as_strings(build_agy_args(&minimal, 30));
        assert_eq!(
            args,
            [
                "-p",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--print-timeout",
                "30s",
            ]
        );
    }

    #[test]
    fn build_claude_args_includes_bare_isolation_and_never_takes_user_transcript() {
        let settings = CliAgentSettings {
            claude_model: "claude-sonnet-5-6".to_owned(),
            claude_effort: "medium".to_owned(),
            ..CliAgentSettings::default()
        };
        let system = "Clean up dictation strictly.";
        let user_transcript = "SECRET_USER_DICTATION_12345";
        let args = as_strings(build_claude_args(&settings, system));
        assert_eq!(
            args,
            [
                "-p",
                "--output-format",
                "text",
                "--bare",
                "--no-session-persistence",
                "--tools",
                "",
                "--model",
                "claude-sonnet-5-6",
                "--effort",
                "medium",
                "--system-prompt",
                system,
            ]
        );
        assert!(!args.iter().any(|a| a.contains(user_transcript)));
    }

    #[test]
    fn parse_agy_models_handles_json_table_and_plain_lists() {
        let json_out = r#"{
            "models": [
                {"id": "gemini-4-neon-medium", "label": "Gemini 4 Neon Medium", "provider": "google"},
                {"id": "claude-sonnet-5-6", "display_name": "Claude Sonnet 5.6", "provider": "anthropic"},
                {"id": "gemini-4-neon-medium", "label": "Duplicate", "provider": "google"}
            ]
        }"#;
        let parsed_json = parse_agy_models_output(json_out);
        assert_eq!(
            parsed_json,
            vec![
                CliModelInfo {
                    id: "gemini-4-neon-medium".to_owned(),
                    label: "Gemini 4 Neon Medium".to_owned(),
                    provider: "google".to_owned(),
                },
                CliModelInfo {
                    id: "claude-sonnet-5-6".to_owned(),
                    label: "Claude Sonnet 5.6".to_owned(),
                    provider: "anthropic".to_owned(),
                },
            ]
        );

        let table_out = "\
ID                     NAME                    PROVIDER
----------------------------------------------------------
* gemini-4-neon-medium Gemini 4 Neon Medium    google
  gemini-4-carbon-high Gemini 4 Carbon High    google
  claude-sonnet-5-6    Claude Sonnet 5.6       anthropic
";
        let parsed_table = parse_agy_models_output(table_out);
        assert_eq!(parsed_table.len(), 3);
        assert_eq!(parsed_table[0].id, "gemini-4-neon-medium");
        assert_eq!(parsed_table[0].label, "Gemini 4 Neon Medium");
        assert_eq!(parsed_table[0].provider, "google");
        assert_eq!(parsed_table[2].id, "claude-sonnet-5-6");

        let pipe_table = "\
| MODEL | LABEL | PROVIDER |
|---|---|---|
| gemini-4-neon-low | Gemini 4 Neon Low | google |
| openai/gpt-5 | GPT 5 | openai |
";
        let parsed_pipe = parse_agy_models_output(pipe_table);
        assert_eq!(parsed_pipe.len(), 2);
        assert_eq!(parsed_pipe[0].id, "gemini-4-neon-low");
        assert_eq!(parsed_pipe[1].id, "openai/gpt-5");
        assert_eq!(parsed_pipe[1].provider, "openai");

        let plain_lines = "\
Available models:
- gemini-4-neon-medium (Gemini 4 Neon Medium)
- claude-sonnet-5-6
- gemini-4-neon-medium (dup)
";
        let parsed_plain = parse_agy_models_output(plain_lines);
        assert_eq!(parsed_plain.len(), 2);
        assert_eq!(parsed_plain[0].id, "gemini-4-neon-medium");
        assert_eq!(parsed_plain[0].label, "Gemini 4 Neon Medium");
        assert_eq!(parsed_plain[1].id, "claude-sonnet-5-6");
        assert_eq!(parsed_plain[1].provider, "anthropic");
    }

    #[test]
    fn missing_binary_returns_cli_not_found() {
        let dir = TempDir::new("cli-missing");
        let missing = dir
            .path()
            .join("definitely-missing-binary-xyz")
            .to_string_lossy()
            .into_owned();
        // Verify pure probe returns None when explicit path, PATH, and fallbacks are absent.
        assert!(probe_cli_in(&missing, AGY_EXE, None, &[]).is_none());
        assert!(probe_cli_in(&missing, CLAUDE_EXE, None, &[]).is_none());
        assert_eq!(
            cli_not_found_error("agy", "install agy").code(),
            "llm.cli_not_found"
        );
        assert_eq!(
            cli_not_found_error("claude", "install claude").code(),
            "llm.cli_not_found"
        );

        // When not installed on this host, discovery / completion returns `llm.cli_not_found`.
        if probe_agy_binary("").is_none() {
            let err = discover_agy_models(&missing).unwrap_err();
            assert_eq!(err.code(), "llm.cli_not_found");
        }
        if probe_claude_binary("").is_none() {
            let completion = ClaudeCodeCompletion::new(CliAgentSettings {
                claude_binary: Some(missing),
                ..CliAgentSettings::default()
            });
            let prompt = PromptPair {
                system: "sys".to_owned(),
                user: "hello".to_owned(),
            };
            let err = completion
                .complete(&prompt, &Arc::new(AtomicBool::new(false)))
                .unwrap_err();
            assert_eq!(err.code(), "llm.cli_not_found");
        }
    }

    #[test]
    fn classify_cli_error_redacts_secrets_and_detects_auth_failures() {
        let auth_err = classify_cli_error(
            "agy",
            "exit code: 1",
            "Error: not logged in; token=sk-secretvalue1234567890",
        );
        assert_eq!(auth_err.code(), "llm.cli_auth_required");
        assert!(!auth_err.message().contains("sk-secretvalue1234567890"));
        assert!(auth_err.remedy().is_some());

        let fail_err = classify_cli_error(
            "claude",
            "exit code: 2",
            "request failed with Authorization: Bearer superSecretToken999",
        );
        assert_eq!(fail_err.code(), "llm.cli_failed");
        assert!(!fail_err.message().contains("superSecretToken999"));
        assert!(fail_err.message().contains("[REDACTED]"));
    }

    #[test]
    fn completions_respect_pre_cancellation() {
        let prompt = PromptPair {
            system: "sys".to_owned(),
            user: "hello".to_owned(),
        };
        let cancel = Arc::new(AtomicBool::new(true));
        let agy_err = AgyCompletion::new(CliAgentSettings::default())
            .complete(&prompt, &cancel)
            .unwrap_err();
        assert_eq!(agy_err.code(), "llm.cancelled");

        let claude_err = ClaudeCodeCompletion::new(CliAgentSettings::default())
            .complete(&prompt, &cancel)
            .unwrap_err();
        assert_eq!(claude_err.code(), "llm.cancelled");
    }
}
