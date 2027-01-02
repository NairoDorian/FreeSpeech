//! Blocking HTTP client for OpenAI- and Anthropic-style language-model endpoints.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use fs_core::{FsError, SecretText, identity, redact_secrets};
use fs_settings::{LlamaSettings, TextSettings};
use serde_json::{Value, json};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use super::llama::LlamaSupervisor;
use crate::util::loopback_port;
use crate::validator::PromptPair;

/// Deadline for one request, not counting a server start.
pub const LLM_STEP_TIMEOUT: Duration = Duration::from_secs(60);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const CANCEL_POLL: Duration = Duration::from_millis(50);
pub(crate) const MAX_REPLY_BYTES: u64 = 4 * 1024 * 1024;
/// `max_tokens` is required by the Anthropic Messages API.
const ANTHROPIC_MAX_TOKENS: u32 = 4096;

pub(crate) fn cancelled_error() -> FsError {
    FsError::new("llm.cancelled", "the request was cancelled")
}

/// The wire format of an endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ApiFormat {
    #[default]
    OpenAi,
    Anthropic,
}

/// Where a request goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmEndpoint {
    pub base_url: String,
    pub model: String,
    pub api_key: SecretText,
    pub format: ApiFormat,
}

impl LlmEndpoint {
    /// The provider selected for post-processing and merging, if it is complete.
    #[must_use]
    pub fn from_text_settings(text: &TextSettings) -> Option<Self> {
        let id = text.post_process_provider_id.as_deref()?;
        let provider = text.post_process_providers.iter().find(|p| p.id == id)?;
        let model = text
            .post_process_models
            .get(id)
            .filter(|m| !m.trim().is_empty())?;
        if provider.base_url.trim().is_empty() {
            return None;
        }
        Some(Self {
            base_url: provider.base_url.clone(),
            model: model.clone(),
            api_key: text
                .post_process_api_keys
                .get(id)
                .map(|k| SecretText::new(k.clone()))
                .unwrap_or_default(),
            format: if provider.api_format.eq_ignore_ascii_case("anthropic") {
                ApiFormat::Anthropic
            } else {
                ApiFormat::OpenAi
            },
        })
    }

    /// The cleanup endpoint when one is set, else the post-processing provider.
    #[must_use]
    pub fn for_cleanup(text: &TextSettings) -> Option<Self> {
        if text.cleanup_endpoint.trim().is_empty() {
            return Self::from_text_settings(text);
        }
        Some(Self {
            base_url: text.cleanup_endpoint.clone(),
            model: if text.cleanup_model.trim().is_empty() {
                "default".to_owned()
            } else {
                text.cleanup_model.clone()
            },
            api_key: SecretText::default(),
            format: ApiFormat::OpenAi,
        })
    }

    fn url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        match self.format {
            ApiFormat::OpenAi => format!("{base}/chat/completions"),
            ApiFormat::Anthropic => format!("{base}/messages"),
        }
    }

    fn headers(&self) -> Vec<(&'static str, String)> {
        let mut headers = vec![("content-type", "application/json".to_owned())];
        if self.format == ApiFormat::Anthropic {
            headers.push(("anthropic-version", "2023-06-01".to_owned()));
        }
        if !self.api_key.is_empty() {
            match self.format {
                ApiFormat::OpenAi => {
                    headers.push(("authorization", format!("Bearer {}", self.api_key.expose())));
                }
                ApiFormat::Anthropic => {
                    headers.push(("x-api-key", self.api_key.expose().to_owned()));
                }
            }
        }
        headers
    }

    fn body(&self, prompt: &PromptPair) -> Value {
        match self.format {
            ApiFormat::OpenAi => {
                let mut body = json!({
                    "model": self.model,
                    "messages": [
                        { "role": "system", "content": prompt.system },
                        { "role": "user", "content": prompt.user },
                    ],
                    "stream": false,
                });
                // llama.cpp reuses the fixed instructions from its prompt cache.
                if loopback_port(&self.base_url).is_some() {
                    body["cache_prompt"] = Value::Bool(true);
                }
                body
            }
            ApiFormat::Anthropic => json!({
                "model": self.model,
                "max_tokens": ANTHROPIC_MAX_TOKENS,
                "system": prompt.system,
                "messages": [{ "role": "user", "content": prompt.user }],
            }),
        }
    }
}

/// The text of a reply. A reply cut off at the output limit is an error: using
/// it would silently drop the end of what was said.
fn reply_text(format: ApiFormat, reply: &Value) -> Result<String, FsError> {
    let truncated = || FsError::new("llm.truncated", "the reply was cut off at the output limit");
    let text = match format {
        ApiFormat::OpenAi => {
            let choice = &reply["choices"][0];
            if choice["finish_reason"] == "length" {
                return Err(truncated());
            }
            choice["message"]["content"].as_str().map(str::to_owned)
        }
        ApiFormat::Anthropic => {
            if reply["stop_reason"] == "max_tokens" {
                return Err(truncated());
            }
            reply["content"].as_array().map(|blocks| {
                blocks
                    .iter()
                    .filter(|b| b["type"] == "text")
                    .filter_map(|b| b["text"].as_str())
                    .collect()
            })
        }
    };
    text.filter(|t| !t.is_empty())
        .ok_or_else(|| FsError::new("llm.empty", "the reply carried no text"))
}

/// Blocking HTTP client with cancellation.
#[derive(Clone, Debug)]
pub struct LlmClient {
    user_agent: String,
    timeout: Duration,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LlmClient {
    #[must_use]
    pub fn new() -> Self {
        Self {
            user_agent: identity::user_agent(env!("CARGO_PKG_VERSION")),
            timeout: LLM_STEP_TIMEOUT,
        }
    }

    /// Replaces the per-request deadline.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn agent(&self, base_url: &str) -> ureq::Agent {
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::WebPki)
            .build();
        let mut builder = ureq::Agent::config_builder()
            .tls_config(tls)
            .user_agent(self.user_agent.as_str())
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(self.timeout))
            .http_status_as_error(false)
            // A followed redirect would carry the key and the text elsewhere.
            .max_redirects(0);
        if loopback_port(base_url).is_some() {
            // A system proxy has no part in reaching this machine.
            builder = builder.proxy(None);
        }
        builder.build().new_agent()
    }

    /// Sends one prompt and returns the reply's text. Returns as soon as
    /// `cancel` is set, even while the endpoint is silent.
    ///
    /// # Errors
    /// `llm.cancelled`, `llm.http`, `llm.status`, `llm.truncated`, `llm.empty`.
    pub fn complete(
        &self,
        endpoint: &LlmEndpoint,
        prompt: &PromptPair,
        cancel: &Arc<AtomicBool>,
    ) -> Result<String, FsError> {
        if cancel.load(Ordering::Acquire) {
            return Err(cancelled_error());
        }
        let (tx, rx) = mpsc::channel();
        let agent = self.agent(&endpoint.base_url);
        let endpoint = endpoint.clone();
        let body = endpoint.body(prompt).to_string();
        let stop = Arc::clone(cancel);
        // A blocking request cannot be interrupted, so it runs on its own
        // short-lived thread that the caller may walk away from.
        std::thread::Builder::new()
            .name("llm-request".into())
            .spawn(move || {
                let _ = tx.send(exchange(&agent, &endpoint, &body, &stop));
            })
            .map_err(|e| FsError::from_io("llm.thread", "could not start the request", e))?;
        loop {
            match rx.recv_timeout(CANCEL_POLL) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.load(Ordering::Acquire) {
                        return Err(cancelled_error());
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(FsError::new("llm.http", "the request thread stopped"));
                }
            }
        }
    }
}

fn exchange(
    agent: &ureq::Agent,
    endpoint: &LlmEndpoint,
    body: &str,
    cancel: &AtomicBool,
) -> Result<String, FsError> {
    let mut request = agent.post(endpoint.url().as_str());
    for (name, value) in endpoint.headers() {
        request = request.header(name, value);
    }
    let mut response = request.send(body.as_bytes()).map_err(|e| {
        let msg = redact_secrets(&format!("the endpoint was not reached: {e}")).into_owned();
        FsError::new("llm.http", msg)
    })?;
    let status = response.status().as_u16();

    let mut reader = response.body_mut().as_reader().take(MAX_REPLY_BYTES);
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(cancelled_error());
        }
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(e) => {
                return Err(FsError::from_io("llm.http", "the reply broke off", e));
            }
        }
    }

    let reply: Option<Value> = serde_json::from_slice(&bytes).ok();
    if !(200..300).contains(&status) {
        // Only the endpoint's own error message: a whole body may quote the
        // transcript, and it ends up in the ledger and the log.
        let raw_said = reply
            .as_ref()
            .and_then(|r| r["error"]["message"].as_str())
            .unwrap_or_default();
        let mut said = redact_secrets(raw_said).into_owned();
        if !endpoint.api_key.is_empty() {
            said = said.replace(endpoint.api_key.expose(), "[REDACTED]");
        }
        let said: String = said.chars().take(160).collect();
        return Err(FsError::new(
            "llm.status",
            format!("the endpoint answered {status} {said}"),
        ));
    }
    let reply =
        reply.ok_or_else(|| FsError::new("llm.parse", "the reply was not the expected JSON"))?;
    reply_text(endpoint.format, &reply)
}

/// One model call, as the pipeline sees it.
pub trait Completion: Send + Sync {
    /// # Errors
    /// Whatever kept the model from answering.
    fn complete(&self, prompt: &PromptPair, cancel: &Arc<AtomicBool>) -> Result<String, FsError>;
}

/// [`Completion`] against a configured endpoint, starting the local server
/// first when the endpoint is the supervised one.
pub struct ProviderCompletion {
    pub client: LlmClient,
    pub endpoint: LlmEndpoint,
    pub llama: Option<(Arc<LlamaSupervisor>, LlamaSettings)>,
}

impl Completion for ProviderCompletion {
    fn complete(&self, prompt: &PromptPair, cancel: &Arc<AtomicBool>) -> Result<String, FsError> {
        // The lease keeps the idle stop away while the request runs, and the
        // start happens before the request's own deadline begins.
        let lease = match &self.llama {
            Some((supervisor, settings)) => {
                supervisor.ensure_ready_for_provider(settings, &self.endpoint.base_url, cancel)?
            }
            None => None,
        };
        let mut endpoint = self.endpoint.clone();
        if let Some(lease) = &lease {
            endpoint.api_key = lease.api_key().clone();
        }
        self.client.complete(&endpoint, prompt, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_cut_off_at_the_limit_are_errors() {
        let open_ai = json!({"choices":[{"finish_reason":"length","message":{"content":"cut"}}]});
        assert_eq!(
            reply_text(ApiFormat::OpenAi, &open_ai).unwrap_err().code(),
            "llm.truncated"
        );
        let anthropic = json!({"stop_reason":"end_turn","content":[
            {"type":"thinking","thinking":"hm"},
            {"type":"text","text":"Hello"},
            {"type":"text","text":" world"}
        ]});
        assert_eq!(
            reply_text(ApiFormat::Anthropic, &anthropic).unwrap(),
            "Hello world"
        );
        assert_eq!(
            reply_text(ApiFormat::OpenAi, &json!({}))
                .unwrap_err()
                .code(),
            "llm.empty"
        );
    }

    #[test]
    fn a_cancelled_request_is_never_sent() {
        let endpoint = LlmEndpoint {
            base_url: "http://127.0.0.1:1/v1".to_owned(),
            model: "m".to_owned(),
            api_key: SecretText::default(),
            format: ApiFormat::OpenAi,
        };
        let prompt = PromptPair {
            system: String::new(),
            user: String::new(),
        };
        let cancel = Arc::new(AtomicBool::new(true));
        let err = LlmClient::new()
            .complete(&endpoint, &prompt, &cancel)
            .unwrap_err();
        assert_eq!(err.code(), "llm.cancelled");
    }

    #[test]
    fn endpoint_from_text_settings_selects_wire_format_and_cleanup_override() {
        let mut text = TextSettings {
            post_process_provider_id: Some("anthropic".to_owned()),
            ..TextSettings::default()
        };
        text.post_process_models
            .insert("anthropic".to_owned(), "claude-sonnet-5-6".to_owned());
        text.post_process_api_keys
            .insert("anthropic".to_owned(), "sk-ant-test-key-123456".to_owned());

        let endpoint = LlmEndpoint::from_text_settings(&text).expect("anthropic endpoint");
        assert_eq!(endpoint.format, ApiFormat::Anthropic);
        assert_eq!(endpoint.model, "claude-sonnet-5-6");
        assert_eq!(endpoint.url(), "https://api.anthropic.com/v1/messages");

        text.cleanup_endpoint = "http://127.0.0.1:18080/v1".to_owned();
        text.cleanup_model = "gemma-4".to_owned();
        let cleanup = LlmEndpoint::for_cleanup(&text).expect("cleanup endpoint");
        assert_eq!(cleanup.format, ApiFormat::OpenAi);
        assert_eq!(cleanup.model, "gemma-4");
        assert_eq!(cleanup.url(), "http://127.0.0.1:18080/v1/chat/completions");
    }
}
