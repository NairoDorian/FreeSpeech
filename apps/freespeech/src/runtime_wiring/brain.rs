//! The language model behind cleanup, post-processing and merging: an HTTP
//! endpoint, one of the two local servers, or a subscription's command line.
//!
//! The route is resolved from the settings of each take, so another provider
//! applies to the next take without a restart.

use std::process::Child;
use std::sync::Arc;

use fs_app::llm::{
    Completion, LiteRtSupervisor, LlamaSupervisor, LlmClient, SpawnHook, UnifiedBrainCompletion,
    resolve_brain_route,
};
use fs_app::session::pipeline::Services;
use fs_platform::job_object::ProcessJob;
use fs_settings::Settings;

/// Ties a model server to this process, so it cannot outlive a crash.
struct JobHook(Option<ProcessJob>);

impl JobHook {
    fn new() -> Self {
        Self(
            ProcessJob::new()
                .inspect_err(|e| log::warn!("No process job for the model servers: {e:#}"))
                .ok(),
        )
    }
}

impl SpawnHook for JobHook {
    fn spawned(&self, child: &Child) {
        if let Some(job) = &self.0
            && let Err(e) = job.assign_child(child)
        {
            log::warn!("A model server could outlive a crash of this app: {e:#}");
        }
    }
}

/// The two supervised servers. They stop with the last handle.
#[derive(Clone)]
pub struct Brain {
    pub llama: Arc<LlamaSupervisor>,
    pub litert: Arc<LiteRtSupervisor>,
    client: LlmClient,
}

impl Brain {
    pub fn new() -> Self {
        Self {
            llama: Arc::new(LlamaSupervisor::new(Box::new(JobHook::new()))),
            litert: Arc::new(LiteRtSupervisor::with_hook(Box::new(JobHook::new()))),
            client: LlmClient::new(),
        }
    }

    /// `None` when the settings name no provider.
    pub fn completion(
        &self,
        settings: &Settings,
        for_cleanup: bool,
    ) -> Option<Arc<dyn Completion>> {
        let route = resolve_brain_route(settings, for_cleanup)?;
        Some(Arc::new(UnifiedBrainCompletion::new(
            self.client.clone(),
            route,
            Arc::clone(&self.llama),
            Arc::clone(&self.litert),
        )))
    }

    /// `base` with the providers `settings` ask for.
    pub fn services(&self, base: &Services, settings: &Settings) -> Arc<Services> {
        Arc::new(Services {
            desktop: Arc::clone(&base.desktop),
            cleanup: self.completion(settings, true),
            post_process: self.completion(settings, false),
            merge: self.completion(settings, false),
            history: base.history.clone(),
            app_data: base.app_data.clone(),
            notices: Arc::clone(&base.notices),
            ledger: Arc::clone(&base.ledger),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_picked_later_is_used_without_a_restart() {
        let brain = Brain::new();
        let mut settings = Settings::default();
        settings.text.post_process_provider_id = None;
        assert!(brain.completion(&settings, false).is_none());
        for provider in ["local_llama", "local_litert", "cli_agy", "cli_claude"] {
            settings.text.post_process_provider_id = Some(provider.to_owned());
            assert!(brain.completion(&settings, false).is_some(), "{provider}");
        }
    }
}
