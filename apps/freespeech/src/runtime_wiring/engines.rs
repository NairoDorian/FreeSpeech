//! Speech models: which ones the settings ask for, and loading them.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use fs_app::session::pipeline::{Engines, ExtraEngine};
use fs_core::{FailureLedger, FsError};
use fs_engine::backend::{BackendPreference, BackendResolver, ComputeBudgetManager};
use fs_engine::{TranscribeEngine, TranscribeEngineConfig};
use fs_settings::{Accelerator, Settings};

/// The settings a loaded set of engines depends on. Anything else can change
/// without loading a model again.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineSelection {
    model: String,
    /// Slot index and model id.
    extras: Vec<(usize, String)>,
    accelerator: Accelerator,
    gpu_device: Option<String>,
    spoken_languages: Vec<String>,
}

impl EngineSelection {
    pub fn new(settings: &Settings) -> Self {
        let recognition = &settings.recognition;
        let extras = if settings.multi_stt.enabled {
            settings
                .multi_stt
                .extra_model_ids()
                .into_iter()
                .enumerate()
                .filter_map(|(slot, id)| Some((slot, id?)))
                .filter(|(_, id)| !id.trim().is_empty())
                .collect()
        } else {
            Vec::new()
        };
        Self {
            model: recognition.model.trim().to_owned(),
            extras,
            accelerator: recognition.accelerator,
            gpu_device: recognition.gpu_device.clone(),
            spoken_languages: recognition.spoken_languages.clone(),
        }
    }

    /// Whether any model is selected at all.
    pub fn names_a_model(&self) -> bool {
        !self.model.is_empty()
    }
}

/// The primary recognizer as the engine it is: a live stream needs more than
/// the pipeline's trait offers. Weak, so unloading still frees the memory.
#[derive(Default)]
pub struct StreamSource(Mutex<Weak<TranscribeEngine>>);

impl StreamSource {
    pub fn get(&self) -> Option<Arc<TranscribeEngine>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade()
    }

    fn set(&self, engine: &Arc<TranscribeEngine>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(engine);
    }
}

/// Loads models. Slow: run it on a worker thread.
pub struct EngineLoader {
    models_dir: PathBuf,
    /// Where an installed CUDA add-on lives.
    app_data: PathBuf,
    resolver: BackendResolver,
    budget: ComputeBudgetManager,
    ledger: Arc<FailureLedger>,
    backends: OnceLock<Result<(), String>>,
    stream: Arc<StreamSource>,
}

impl EngineLoader {
    pub fn new(models_dir: PathBuf, app_data: PathBuf, ledger: Arc<FailureLedger>) -> Self {
        Self {
            models_dir,
            app_data,
            resolver: BackendResolver::new(Arc::clone(&ledger)),
            budget: ComputeBudgetManager::default(),
            ledger,
            backends: OnceLock::new(),
            stream: Arc::default(),
        }
    }

    pub fn stream_source(&self) -> Arc<StreamSource> {
        Arc::clone(&self.stream)
    }

    /// The compute backends, once per process: probing a GPU costs hundreds of
    /// milliseconds, so it waits until a model is really wanted.
    fn init_backends(&self) -> Result<(), FsError> {
        let outcome = self.backends.get_or_init(|| {
            fs_engine::init_transcribe_backend().map_err(|e| e.to_string())?;
            fs_engine::gpu_addons::register_installed(&self.app_data);
            for device in fs_engine::describe_compute_devices() {
                log::info!("Compute device: {device}");
            }
            Ok(())
        });
        outcome
            .clone()
            .map_err(|why| FsError::new("engine.backend", why))
    }

    /// `None` when no model is selected.
    ///
    /// # Errors
    /// When the primary model cannot be loaded. An extra model that fails is
    /// recorded and left out, because the primary alone is still useful.
    pub fn load(&self, selection: &EngineSelection) -> Result<Option<Engines>, FsError> {
        if selection.model.is_empty() {
            return Ok(None);
        }
        self.init_backends()?;
        let primary = self.open(selection, &selection.model)?;
        self.stream.set(&primary);
        let mut extras = Vec::with_capacity(selection.extras.len());
        for (slot, id) in &selection.extras {
            match self.open(selection, id) {
                Ok(engine) => extras.push(ExtraEngine {
                    slot: *slot,
                    engine,
                }),
                Err(e) => {
                    log::warn!("Multi-STT model {} is left out: {e}", slot + 2);
                    self.ledger.record("multi-stt-model", &e);
                }
            }
        }
        Ok(Some(Engines { primary, extras }))
    }

    fn open(
        &self,
        selection: &EngineSelection,
        id: &str,
    ) -> Result<Arc<TranscribeEngine>, FsError> {
        let path = model_file(&self.models_dir, id).ok_or_else(|| {
            FsError::new("engine.model_missing", format!("{id} is not downloaded"))
                .with_remedy("Download it, or pick another model in the settings")
        })?;
        let config = TranscribeEngineConfig {
            global_backend: preference(selection.accelerator),
            preferred_gpu_key: selection.gpu_device.clone(),
            spoken_languages: selection.spoken_languages.clone(),
            ..TranscribeEngineConfig::new(id, path)
        };
        let engine = TranscribeEngine::load(config, self.resolver.clone(), self.budget.clone())?;
        log::info!("Loaded {id} on {}", engine.backend_used());
        Ok(Arc::new(engine))
    }
}

pub fn preference(accelerator: Accelerator) -> BackendPreference {
    match accelerator {
        Accelerator::Auto => BackendPreference::Auto,
        Accelerator::Cuda => BackendPreference::Cuda,
        Accelerator::Vulkan => BackendPreference::Vulkan,
        Accelerator::Metal => BackendPreference::Metal,
        Accelerator::Cpu => BackendPreference::Cpu,
    }
}

/// The model's file: the id is its path under the models folder, and a catalog
/// id without a file name means the catalog's default file.
pub fn model_file(models_dir: &Path, id: &str) -> Option<PathBuf> {
    let name = id.rsplit('/').next().unwrap_or(id);
    fs_store::local_hf_copy(models_dir, id, name).or_else(|| {
        let model = fs_store::catalog().iter().find(|model| model.id == id)?;
        let file = &model.default_file()?.filename;
        fs_store::local_hf_copy(models_dir, &format!("{id}/{file}"), file)
    })
}

#[cfg(test)]
mod tests {
    use fs_settings::MultiSttExtraModel;

    use super::*;

    fn loader(dir: &Path) -> EngineLoader {
        EngineLoader::new(
            dir.to_path_buf(),
            dir.to_path_buf(),
            Arc::new(FailureLedger::new()),
        )
    }

    #[test]
    fn no_selected_model_loads_nothing_and_touches_no_backend() {
        let loader = loader(Path::new("missing"));
        let loaded = loader
            .load(&EngineSelection::new(&Settings::default()))
            .expect("not an error");
        assert!(loaded.is_none());
        assert!(loader.backends.get().is_none());
    }

    #[test]
    fn a_missing_file_is_named_with_a_remedy() {
        let error = loader(Path::new("missing"))
            .open(
                &EngineSelection::new(&Settings::default()),
                "publisher/repo/model.gguf",
            )
            .expect_err("the file does not exist");
        assert_eq!(error.code(), "engine.model_missing");
        assert!(error.remedy().is_some());
    }

    #[test]
    fn extra_models_keep_their_slot_and_need_the_feature_on() {
        let mut settings = Settings::default();
        settings.multi_stt.extra_models = vec![
            MultiSttExtraModel::default(),
            MultiSttExtraModel {
                model_id: Some("a/b/c.gguf".to_owned()),
                ..MultiSttExtraModel::default()
            },
        ];
        assert!(EngineSelection::new(&settings).extras.is_empty());
        settings.multi_stt.enabled = true;
        assert_eq!(
            EngineSelection::new(&settings).extras,
            vec![(1, "a/b/c.gguf".to_owned())]
        );
    }

    #[test]
    fn unrelated_settings_do_not_change_the_selection() {
        let mut settings = Settings::default();
        let before = EngineSelection::new(&settings);
        settings.input.vad_threshold = 0.3;
        settings.recognition.custom_words.push("Noodle".to_owned());
        assert_eq!(EngineSelection::new(&settings), before);
        settings.recognition.accelerator = Accelerator::Cpu;
        assert_ne!(EngineSelection::new(&settings), before);
    }
}
