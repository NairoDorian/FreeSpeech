//! Everything between the stored settings and `fs-engine`: profile locations,
//! model resolution, engine loading, the capture recorder and the worker-side
//! request handler.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, bail};
use fs_audio::AudioRecorder;
use fs_core::{FailureLedger, FrameDenoiser, FrameVad, SttEngine, VadDecision};
use fs_engine::backend::{BackendPreference, BackendResolver, ComputeBudgetManager};
use fs_engine::{
    DenoiseParams, EarshotVadGate, RnnoiseDenoiser, TranscribeEngine, TranscribeEngineConfig,
    VAD_OFFLINE_HANGOVER_MS, WORKER_PROTOCOL_VERSION, WorkerRequest, WorkerResponse,
    init_transcribe_backend, list_compute_devices,
};
use fs_platform::paths::AppPaths;
use fs_settings::{Accelerator, Settings};
use fs_store::{DiskStatus, catalog, default_id_for_repo, local_hf_copy, local_model_path};
use log::warn;

/// Where this installation keeps its files, and what the user chose.
pub struct Profile {
    pub paths: AppPaths,
    pub settings: Settings,
}

/// Reads `path` as settings without ever writing `.corrupt.<ts>` copies to disk.
pub fn load_settings_readonly(path: &Path) -> fs_settings::LoadResult {
    match std::fs::read_to_string(path) {
        Ok(raw) => fs_settings::parse_toml(&raw),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => fs_settings::LoadResult {
            settings: Settings::default(),
            warnings: Vec::new(),
            was_corrupt: false,
            read_failed: false,
        },
        Err(err) => fs_settings::LoadResult {
            settings: Settings::default(),
            warnings: vec![format!("cannot read {}: {err}", path.display())],
            was_corrupt: false,
            read_failed: true,
        },
    }
}

impl Profile {
    /// Reads the profile. A settings file that cannot be parsed is reported and
    /// replaced by defaults for this run only; nothing is written.
    pub fn load() -> Result<Self> {
        let paths = AppPaths::resolve().context("cannot locate the application folders")?;
        let loaded = load_settings_readonly(&paths.settings_toml());
        for warning in &loaded.warnings {
            warn!("settings: {warning}");
        }
        Ok(Self {
            paths,
            settings: loaded.settings,
        })
    }
}

/// `settings` with a run-time language override. Never persisted.
pub fn with_language(mut settings: Settings, language: Option<&str>) -> Settings {
    if let Some(language) = language {
        let language = language.trim();
        settings.recognition.selected_language = if language.is_empty() {
            "auto".to_owned()
        } else {
            language.to_owned()
        };
    }
    settings
}

pub fn backend_preference(accelerator: Accelerator) -> BackendPreference {
    match accelerator {
        Accelerator::Auto => BackendPreference::Auto,
        Accelerator::Cuda => BackendPreference::Cuda,
        Accelerator::Vulkan => BackendPreference::Vulkan,
        Accelerator::Metal => BackendPreference::Metal,
        Accelerator::Cpu => BackendPreference::Cpu,
    }
}

pub fn engine_config(settings: &Settings, model: &ResolvedModel) -> TranscribeEngineConfig {
    let recognition = &settings.recognition;
    TranscribeEngineConfig {
        global_backend: backend_preference(recognition.accelerator),
        preferred_gpu_key: recognition.gpu_device.clone(),
        spoken_languages: recognition.spoken_languages.clone(),
        ..TranscribeEngineConfig::new(model.id.clone(), model.path.clone())
    }
}

/// A model id and the file that holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModel {
    pub id: String,
    pub path: PathBuf,
}

/// The installed file of the catalog entry with this id (any quantization).
fn catalog_file(models_dir: &Path, id: &str) -> Option<Option<PathBuf>> {
    catalog().iter().find_map(|descriptor| {
        descriptor.files.iter().find_map(|file| {
            let info = descriptor.to_model_info_for_file(file, &DiskStatus::default());
            (info.id == id).then(|| local_hf_copy(models_dir, &info.id, &info.filename))
        })
    })
}

/// Finds the model named by `requested`, or by the settings. Accepts a catalog
/// id, a catalog repository id, a path under the models folder or a GGUF file.
pub fn resolve_model(
    requested: Option<&str>,
    settings: &Settings,
    models_dir: &Path,
) -> Result<ResolvedModel> {
    let wanted = requested
        .unwrap_or(&settings.recognition.model)
        .trim()
        .to_owned();
    if wanted.is_empty() {
        bail!("no model is selected; pass --model <ID> (see `models --installed`)");
    }
    let id = default_id_for_repo(&wanted).unwrap_or_else(|| wanted.clone());
    if let Some(installed) = catalog_file(models_dir, &id) {
        let path = installed.ok_or_else(|| anyhow!("model {id} is not installed"))?;
        return Ok(ResolvedModel { id, path });
    }
    let direct = PathBuf::from(&wanted);
    if direct.is_file() {
        return Ok(ResolvedModel {
            id: wanted,
            path: direct,
        });
    }
    match local_model_path(models_dir, &wanted).filter(|path| path.is_file()) {
        Some(path) => Ok(ResolvedModel { id: wanted, path }),
        None => bail!("unknown model {wanted}; see `models`"),
    }
}

/// Registers the compute backends and loads `model`.
pub fn load_engine(
    settings: &Settings,
    model: &ResolvedModel,
    ledger: &Arc<FailureLedger>,
) -> Result<TranscribeEngine> {
    init_transcribe_backend()?;
    Ok(TranscribeEngine::load(
        engine_config(settings, model),
        BackendResolver::new(Arc::clone(ledger)),
        ComputeBudgetManager::default(),
    )?)
}

/// Stands in when the detector cannot be built: every frame is kept.
struct KeepEverything;

impl FrameVad for KeepEverything {
    fn sample_rate(&self) -> u32 {
        fs_audio::WHISPER_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        fs_audio::VAD_FRAME_SAMPLES
    }

    fn process_frame(&mut self, _frame: &[f32]) -> fs_core::Result<VadDecision> {
        Ok(VadDecision {
            is_speech: true,
            probability: 1.0,
        })
    }

    fn reset(&mut self) {}
}

/// Stands in when the denoiser cannot be built.
struct PassThrough;

impl FrameDenoiser for PassThrough {
    fn sample_rate(&self) -> u32 {
        fs_engine::RNNOISE_SAMPLE_RATE
    }

    fn frame_samples(&self) -> usize {
        fs_engine::RNNOISE_FRAME_SAMPLES
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> fs_core::Result<()> {
        let len = input.len().min(output.len());
        output[..len].copy_from_slice(&input[..len]);
        Ok(())
    }

    fn reset(&mut self) {}
}

/// The capture pipeline with the engine's voice detector and denoiser.
pub fn recorder(settings: &Settings) -> AudioRecorder {
    let input = &settings.input;
    let threshold = input.vad_threshold.clamp(0.05, 0.95);
    let denoise = DenoiseParams {
        // `AudioRecorder` applies `input.denoise_strength` wet/dry mix once;
        // keep RNNoise at full wet strength here to avoid squaring the mix.
        strength: 1.0,
        vad_threshold: input.denoise_vad_threshold,
        vad_grace_ms: input.denoise_vad_grace_ms,
    };
    AudioRecorder::new()
        .with_vad_factory(move || -> Box<dyn FrameVad> {
            match EarshotVadGate::new(threshold, VAD_OFFLINE_HANGOVER_MS) {
                Ok(gate) => Box::new(gate),
                Err(error) => {
                    warn!("Voice detection is unavailable: {error}");
                    Box::new(KeepEverything)
                }
            }
        })
        .with_denoiser_factory(move || -> Box<dyn FrameDenoiser> {
            match RnnoiseDenoiser::new(denoise) {
                Ok(denoiser) => Box::new(denoiser),
                Err(error) => {
                    warn!("Noise suppression is unavailable: {error}");
                    Box::new(PassThrough)
                }
            }
        })
        .with_pre_roll_enabled(input.pre_roll_enabled)
}

/// The child side of the engine-worker protocol.
pub struct EngineWorker {
    engines: HashMap<String, TranscribeEngine>,
    ledger: Arc<FailureLedger>,
    resolver: BackendResolver,
}

fn failure(
    request_id: Option<u64>,
    code: &str,
    message: String,
    retry_on_cpu: bool,
) -> WorkerResponse {
    WorkerResponse::Error {
        request_id,
        code: code.to_owned(),
        message,
        retry_on_cpu,
    }
}

impl Default for EngineWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineWorker {
    pub fn new() -> Self {
        let ledger = Arc::new(FailureLedger::new());
        Self {
            engines: HashMap::new(),
            resolver: BackendResolver::new(Arc::clone(&ledger)),
            ledger,
        }
    }

    pub fn handle(&mut self, request: WorkerRequest) -> WorkerResponse {
        match request {
            WorkerRequest::Ping => WorkerResponse::Pong {
                // `fs-engine` does not re-export the linked engine's commit.
                engine_commit: "unknown".to_owned(),
                protocol_version: WORKER_PROTOCOL_VERSION,
            },
            WorkerRequest::ListDevices => match init_transcribe_backend() {
                Ok(()) => WorkerResponse::Devices {
                    devices: list_compute_devices(),
                },
                Err(error) => failure(None, error.code(), error.to_string(), false),
            },
            WorkerRequest::LoadModel {
                model_id,
                model_path,
                backend,
                n_threads,
            } => self.load(model_id, model_path, backend, n_threads),
            WorkerRequest::UnloadModel { model_id } => {
                match model_id {
                    Some(id) => drop(self.engines.remove(&id)),
                    None => self.engines.clear(),
                }
                WorkerResponse::ModelUnloaded
            }
            WorkerRequest::Transcribe {
                request_id,
                model_id,
                samples_16khz,
                options,
            } => {
                let Some(engine) = self.engines.get(&model_id) else {
                    return failure(
                        Some(request_id),
                        "engine.not_loaded",
                        format!("model {model_id} is not loaded"),
                        false,
                    );
                };
                match engine.transcribe(&samples_16khz, &options) {
                    Ok(output) => WorkerResponse::Transcribed {
                        request_id,
                        output,
                        backend_used: engine.backend_used(),
                    },
                    Err(error) => {
                        // Only request a CPU fallback when the engine actually lost its backend.
                        let lost_backend = engine.backend_used().is_empty();
                        failure(
                            Some(request_id),
                            error.code(),
                            error.to_string(),
                            lost_backend,
                        )
                    }
                }
            }
            WorkerRequest::Shutdown => {
                self.engines.clear();
                WorkerResponse::ModelUnloaded
            }
        }
    }

    fn load(
        &mut self,
        model_id: String,
        model_path: PathBuf,
        backend: BackendPreference,
        n_threads: Option<usize>,
    ) -> WorkerResponse {
        // Free the old weights first, so a reload never holds two copies.
        self.engines.remove(&model_id);
        let budget = n_threads.map_or_else(ComputeBudgetManager::default, |cap| {
            ComputeBudgetManager::default().with_single_model_cap(cap)
        });
        let config = TranscribeEngineConfig {
            global_backend: backend,
            ..TranscribeEngineConfig::new(model_id.clone(), model_path)
        };
        let loaded = init_transcribe_backend()
            .and_then(|()| TranscribeEngine::load(config, self.resolver.clone(), budget));
        match loaded {
            Ok(engine) => {
                let response = WorkerResponse::ModelLoaded {
                    model_id: model_id.clone(),
                    backend_used: engine.backend_used(),
                    arch: engine.arch(),
                };
                self.engines.insert(model_id, engine);
                response
            }
            Err(error) => {
                self.ledger.record("worker.load", &error);
                failure(
                    None,
                    error.code(),
                    error.to_string(),
                    backend != BackendPreference::Cpu,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recall_export::testing::TempDir;

    #[test]
    fn accelerators_map_one_to_one() {
        for (accelerator, backend) in [
            (Accelerator::Auto, BackendPreference::Auto),
            (Accelerator::Cuda, BackendPreference::Cuda),
            (Accelerator::Vulkan, BackendPreference::Vulkan),
            (Accelerator::Metal, BackendPreference::Metal),
            (Accelerator::Cpu, BackendPreference::Cpu),
        ] {
            assert_eq!(backend_preference(accelerator), backend);
        }
    }

    #[test]
    fn engine_config_follows_the_settings() {
        let mut settings = Settings::default();
        settings.recognition.accelerator = Accelerator::Cpu;
        settings.recognition.gpu_device = Some("vulkan:1".to_owned());
        settings.recognition.spoken_languages = vec!["fr".to_owned(), "en".to_owned()];
        let model = ResolvedModel {
            id: "a/b/c.gguf".to_owned(),
            path: PathBuf::from("c.gguf"),
        };
        let config = engine_config(&settings, &model);
        assert_eq!(config.model_id, model.id);
        assert_eq!(config.model_path, model.path);
        assert_eq!(config.global_backend, BackendPreference::Cpu);
        assert_eq!(config.per_model_backend, None);
        assert_eq!(config.preferred_gpu_key.as_deref(), Some("vulkan:1"));
        assert_eq!(config.spoken_languages, ["fr", "en"]);
        assert!(!config.tts_active);
    }

    #[test]
    fn a_language_override_replaces_the_setting_only_when_given() {
        let mut settings = Settings::default();
        settings.recognition.selected_language = "de".to_owned();
        let kept = with_language(settings.clone(), None);
        assert_eq!(kept.recognition.selected_language, "de");
        let replaced = with_language(settings.clone(), Some(" fr "));
        assert_eq!(replaced.recognition.selected_language, "fr");
        let auto = with_language(settings, Some(""));
        assert_eq!(auto.recognition.selected_language, "auto");
    }

    #[test]
    fn models_resolve_from_catalog_files_and_paths() {
        let dir = TempDir::new("resolve");
        let settings = Settings::default();
        assert!(resolve_model(None, &settings, dir.path()).is_err());

        let descriptor = &catalog()[0];
        let file = descriptor
            .default_file()
            .expect("catalog entries have files");
        let info = descriptor.to_model_info_for_file(file, &DiskStatus::default());
        let missing = resolve_model(Some(&info.id), &settings, dir.path()).unwrap_err();
        assert!(missing.to_string().contains("not installed"), "{missing}");

        let installed = local_model_path(dir.path(), &info.id).expect("a nested id");
        std::fs::create_dir_all(installed.parent().expect("has a parent")).unwrap();
        std::fs::write(&installed, b"GGUF").unwrap();
        let mut selected = Settings::default();
        selected.recognition.model = info.id.clone();
        assert_eq!(
            resolve_model(None, &selected, dir.path()).unwrap(),
            ResolvedModel {
                id: info.id,
                path: installed
            }
        );

        let custom = dir.path().join("custom.gguf");
        std::fs::write(&custom, b"GGUF").unwrap();
        let named = custom.to_str().expect("a Unicode temp path");
        assert_eq!(
            resolve_model(Some(named), &settings, dir.path())
                .unwrap()
                .path,
            custom
        );
        assert!(resolve_model(Some("no/such/model.gguf"), &settings, dir.path()).is_err());
    }

    #[test]
    fn the_worker_answers_control_requests_without_a_model() {
        let mut worker = EngineWorker::new();
        assert!(matches!(
            worker.handle(WorkerRequest::Ping),
            WorkerResponse::Pong {
                protocol_version: WORKER_PROTOCOL_VERSION,
                ..
            }
        ));
        let refused = worker.handle(WorkerRequest::Transcribe {
            request_id: 4,
            model_id: "nothing".to_owned(),
            samples_16khz: vec![0.0; 16],
            options: fs_core::SttOptions::default(),
        });
        assert!(matches!(
            refused,
            WorkerResponse::Error {
                request_id: Some(4),
                retry_on_cpu: false,
                ..
            }
        ));
        assert_eq!(
            worker.handle(WorkerRequest::UnloadModel { model_id: None }),
            WorkerResponse::ModelUnloaded
        );
        assert_eq!(
            worker.handle(WorkerRequest::Shutdown),
            WorkerResponse::ModelUnloaded
        );
    }
}
