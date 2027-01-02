//! Language-model multi-engine brain:
//! - [`http`]: OpenAI- and Anthropic-compatible HTTP client (`ureq`) and [`Completion`] trait
//! - [`llama`]: hardened local `llama-server` supervisor
//! - [`litert`]: local `litert-lm` supervisor & one-shot runner for Gemma 4 desktop accelerators
//! - [`cli_agents`]: monthly-subscription CLI agent backends (`agy` and `claude`)
//! - [`UnifiedBrainCompletion`] & [`resolve_brain_route`]: single routing layer across all backends

pub mod cli_agents;
pub mod http;
pub mod litert;
pub mod llama;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_core::{FailureLedger, FsError, SecretText};
use fs_settings::{CliAgentSettings, LiteRtSettings, LlamaSettings, Settings};
use log::warn;

use crate::validator::{PromptPair, accept_or_fallback};

pub use cli_agents::{
    AGY_EXE, AgyCompletion, CLAUDE_EXE, ClaudeCodeCompletion, CliModelInfo, build_agy_args,
    build_claude_args, discover_agy_models, parse_agy_models_output, probe_agy_binary,
    probe_claude_binary,
};
pub use http::{
    ApiFormat, Completion, LLM_STEP_TIMEOUT, LlmClient, LlmEndpoint, ProviderCompletion,
};
pub use litert::{
    GEMMA4_PRESETS, Gemma4Preset, LITERT_EXE, LiteRtSupervisor, backend_accelerator_hint,
    backend_cli_flag, build_litert_config_json, build_run_args, build_serve_args,
    find_gemma4_preset, import_gemma_model, import_preset_via_cli, probe_litert_binary,
    run_one_shot,
};
pub use llama::{
    DEFAULT_IDLE_STOP, LOG_CAPACITY, LlamaLease, LlamaStatus, LlamaSupervisor, NoSpawnHook,
    SERVER_EXE, ServerStatus, SpawnHook, build_args, child_environment, resolve_server_exe,
    split_args,
};

/// Selected language-model execution route for cleanup, post-processing, or Multi-STT merge.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum BrainRoute {
    /// Hosted or self-hosted HTTP endpoint (OpenAI, Anthropic, OpenRouter, Ollama, or custom).
    Http(LlmEndpoint),
    /// Supervised local `llama-server`.
    LocalLlama {
        model: String,
        settings: LlamaSettings,
    },
    /// Supervised local `litert-lm` (Gemma 4) with automatic one-shot stdin fallback.
    LocalLiteRt { settings: LiteRtSettings },
    /// Antigravity CLI subscription agent (`agy -p`).
    CliAgy { settings: CliAgentSettings },
    /// Claude Code CLI subscription agent (`claude -p --bare`).
    CliClaude { settings: CliAgentSettings },
}

/// Alias for [`BrainRoute`].
pub type BrainBackend = BrainRoute;

/// Resolves which [`BrainRoute`] should serve a request based on [`Settings`].
///
/// When `for_cleanup` is `true` and `settings.text.cleanup_endpoint` is non-empty,
/// that explicit HTTP endpoint takes precedence over `post_process_provider_id`.
#[must_use]
pub fn resolve_brain_route(settings: &Settings, for_cleanup: bool) -> Option<BrainRoute> {
    if for_cleanup && !settings.text.cleanup_endpoint.trim().is_empty() {
        return LlmEndpoint::for_cleanup(&settings.text).map(BrainRoute::Http);
    }

    let provider_id = settings.text.post_process_provider_id.as_deref()?;
    match provider_id {
        "local_llama" => {
            let model = settings
                .text
                .post_process_models
                .get("local_llama")
                .map(|m| m.trim())
                .filter(|m| !m.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    let alias = settings.llama.alias.trim();
                    if alias.is_empty() {
                        "default".to_owned()
                    } else {
                        alias.to_owned()
                    }
                });
            Some(BrainRoute::LocalLlama {
                model,
                settings: settings.llama.clone(),
            })
        }
        "local_litert" => Some(BrainRoute::LocalLiteRt {
            settings: settings.litert.clone(),
        }),
        "cli_agy" => {
            let mut cli = settings.cli_agent.clone();
            if cli.agy_model.trim().is_empty()
                && let Some(model) = settings
                    .text
                    .post_process_models
                    .get("cli_agy")
                    .map(|m| m.trim())
                    .filter(|m| !m.is_empty())
            {
                cli.agy_model = model.to_owned();
            }
            Some(BrainRoute::CliAgy { settings: cli })
        }
        "cli_claude" => {
            let mut cli = settings.cli_agent.clone();
            if cli.claude_model.trim().is_empty()
                && let Some(model) = settings
                    .text
                    .post_process_models
                    .get("cli_claude")
                    .map(|m| m.trim())
                    .filter(|m| !m.is_empty())
            {
                cli.claude_model = model.to_owned();
            }
            Some(BrainRoute::CliClaude { settings: cli })
        }
        _ => LlmEndpoint::from_text_settings(&settings.text).map(BrainRoute::Http),
    }
}

/// Unified [`Completion`] router across HTTP endpoints, supervised `llama-server`,
/// supervised `litert-lm` (with one-shot fallback), and subscription CLI agents.
pub struct UnifiedBrainCompletion {
    pub client: LlmClient,
    pub route: BrainRoute,
    pub llama: Arc<LlamaSupervisor>,
    pub litert: Arc<LiteRtSupervisor>,
}

impl UnifiedBrainCompletion {
    #[must_use]
    pub fn new(
        client: LlmClient,
        route: BrainRoute,
        llama: Arc<LlamaSupervisor>,
        litert: Arc<LiteRtSupervisor>,
    ) -> Self {
        Self {
            client,
            route,
            llama,
            litert,
        }
    }

    /// Resolves the active route from `settings` and wraps it in a [`UnifiedBrainCompletion`].
    #[must_use]
    pub fn from_settings(
        settings: &Settings,
        for_cleanup: bool,
        llama: Arc<LlamaSupervisor>,
        litert: Arc<LiteRtSupervisor>,
    ) -> Option<Self> {
        let route = resolve_brain_route(settings, for_cleanup)?;
        Some(Self::new(LlmClient::new(), route, llama, litert))
    }

    #[must_use]
    pub fn route(&self) -> &BrainRoute {
        &self.route
    }

    /// Completes `prompt` and passes the reply through the deterministic merge/cleanup
    /// firewall ([`accept_or_fallback`]), recording any failure or rejection on `ledger`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn complete_validated(
        &self,
        prompt: &PromptPair,
        primary: &str,
        candidates: &[&str],
        vocabulary: &[String],
        rung: &str,
        cancel: &Arc<AtomicBool>,
        ledger: &FailureLedger,
    ) -> String {
        accept_or_fallback(
            self.complete(prompt, cancel),
            primary,
            candidates,
            vocabulary,
            rung,
            ledger,
        )
    }
}

impl Completion for UnifiedBrainCompletion {
    fn complete(&self, prompt: &PromptPair, cancel: &Arc<AtomicBool>) -> Result<String, FsError> {
        match &self.route {
            BrainRoute::Http(endpoint) => self.client.complete(endpoint, prompt, cancel),
            BrainRoute::LocalLlama { model, settings } => {
                let mut endpoint = LlmEndpoint {
                    base_url: format!("http://127.0.0.1:{}/v1", settings.port),
                    model: model.clone(),
                    api_key: SecretText::default(),
                    format: ApiFormat::OpenAi,
                };
                let lease =
                    self.llama
                        .ensure_ready_for_provider(settings, &endpoint.base_url, cancel)?;
                if let Some(lease) = &lease {
                    endpoint.api_key = lease.api_key().clone();
                }
                self.client.complete(&endpoint, prompt, cancel)
            }
            BrainRoute::LocalLiteRt { settings } => {
                match self.litert.ensure_running_leased(settings, cancel) {
                    Ok((endpoint, _lease)) => self.client.complete(&endpoint, prompt, cancel),
                    Err(err)
                        if cancel.load(Ordering::Acquire)
                            || err.code() == "llm.cancelled"
                            || err.code() == "llm.litert_not_found" =>
                    {
                        Err(err)
                    }
                    Err(err) => {
                        warn!(
                            "litert-lm serve unavailable ({}); falling back to one-shot run",
                            err.code()
                        );
                        litert::run_one_shot(settings, prompt, cancel)
                    }
                }
            }
            BrainRoute::CliAgy { settings } => {
                AgyCompletion::new(settings.clone()).complete(prompt, cancel)
            }
            BrainRoute::CliClaude { settings } => {
                ClaudeCodeCompletion::new(settings.clone()).complete(prompt, cancel)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_with_provider(provider_id: &str, model: Option<&str>) -> Settings {
        let mut settings = Settings::default();
        settings.text.post_process_provider_id = Some(provider_id.to_owned());
        if let Some(m) = model {
            settings
                .text
                .post_process_models
                .insert(provider_id.to_owned(), m.to_owned());
        }
        settings
    }

    #[test]
    fn resolve_brain_route_returns_none_when_unconfigured() {
        let settings = Settings::default();
        assert!(resolve_brain_route(&settings, false).is_none());
        assert!(resolve_brain_route(&settings, true).is_none());
    }

    #[test]
    fn resolve_brain_route_handles_all_eight_default_providers() {
        // 1. OpenAI
        let s = settings_with_provider("openai", Some("gpt-5-mini"));
        match resolve_brain_route(&s, false) {
            Some(BrainRoute::Http(ep)) => {
                assert_eq!(ep.format, ApiFormat::OpenAi);
                assert_eq!(ep.model, "gpt-5-mini");
                assert_eq!(ep.base_url, "https://api.openai.com/v1");
            }
            other => panic!("expected Http openai route, got {other:?}"),
        }

        // 2. Anthropic
        let s = settings_with_provider("anthropic", Some("claude-sonnet-5-6"));
        match resolve_brain_route(&s, false) {
            Some(BrainRoute::Http(ep)) => {
                assert_eq!(ep.format, ApiFormat::Anthropic);
                assert_eq!(ep.model, "claude-sonnet-5-6");
            }
            other => panic!("expected Http anthropic route, got {other:?}"),
        }

        // 3. OpenRouter
        let s = settings_with_provider("openrouter", Some("google/gemma-4-e4b"));
        assert!(matches!(
            resolve_brain_route(&s, false),
            Some(BrainRoute::Http(ep)) if ep.base_url.contains("openrouter.ai")
        ));

        // 4. Ollama
        let s = settings_with_provider("ollama", Some("gemma4:e4b"));
        assert!(matches!(
            resolve_brain_route(&s, false),
            Some(BrainRoute::Http(ep)) if ep.base_url.contains("127.0.0.1:11434")
        ));

        // 5. Local llama-server (falls back to llama.alias when no model map entry is set)
        let s = settings_with_provider("local_llama", None);
        match resolve_brain_route(&s, false) {
            Some(BrainRoute::LocalLlama { model, settings }) => {
                assert_eq!(model, settings.alias);
            }
            other => panic!("expected LocalLlama route, got {other:?}"),
        }

        // 6. Local LiteRT-LM (Gemma 4)
        let s = settings_with_provider("local_litert", None);
        assert!(matches!(
            resolve_brain_route(&s, false),
            Some(BrainRoute::LocalLiteRt { .. })
        ));

        // 7. Antigravity CLI
        let s = settings_with_provider("cli_agy", None);
        assert!(matches!(
            resolve_brain_route(&s, false),
            Some(BrainRoute::CliAgy { .. })
        ));

        // 8. Claude Code CLI
        let s = settings_with_provider("cli_claude", None);
        assert!(matches!(
            resolve_brain_route(&s, false),
            Some(BrainRoute::CliClaude { .. })
        ));
    }

    #[test]
    fn resolve_brain_route_honors_cleanup_endpoint_override() {
        let mut settings = settings_with_provider("cli_agy", None);
        settings.text.cleanup_endpoint = "http://127.0.0.1:18089/v1".to_owned();
        settings.text.cleanup_model = "gemma-4-cleanup".to_owned();

        // Post-processing / merge still routes to cli_agy.
        assert!(matches!(
            resolve_brain_route(&settings, false),
            Some(BrainRoute::CliAgy { .. })
        ));

        // Cleanup uses the explicit cleanup HTTP endpoint override.
        match resolve_brain_route(&settings, true) {
            Some(BrainRoute::Http(ep)) => {
                assert_eq!(ep.base_url, "http://127.0.0.1:18089/v1");
                assert_eq!(ep.model, "gemma-4-cleanup");
                assert_eq!(ep.format, ApiFormat::OpenAi);
            }
            other => panic!("expected cleanup Http override, got {other:?}"),
        }
    }

    #[test]
    fn unified_brain_completion_respects_cancellation_and_falls_back_cleanly() {
        let settings = settings_with_provider("cli_claude", None);
        let llama = Arc::new(LlamaSupervisor::new(Box::new(NoSpawnHook)));
        let litert = Arc::new(LiteRtSupervisor::new());
        let brain = UnifiedBrainCompletion::from_settings(&settings, false, llama, litert)
            .expect("cli_claude brain");

        let prompt = PromptPair {
            system: "clean".to_owned(),
            user: "hello world".to_owned(),
        };
        let cancel = Arc::new(AtomicBool::new(true));
        let ledger = FailureLedger::default();
        let result = brain.complete_validated(
            &prompt,
            "hello world",
            &["hello world"],
            &[],
            "cleanup",
            &cancel,
            &ledger,
        );
        assert_eq!(result, "hello world");
        assert_eq!(ledger.snapshot().len(), 1);
        assert_eq!(ledger.snapshot()[0].rung, "cleanup");
    }
}
