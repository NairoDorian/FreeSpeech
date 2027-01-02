//! The one-shot commands: `devices`, `models`, `transcribe`, `version`, and the
//! two protocol servers `mcp` and `engine-worker`.

use std::io::{self, BufReader, BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail};
use fs_app::session::pipeline::{Engines, transcribe_all};
use fs_build_info::BuildInfo;
use fs_core::{FailureLedger, LatencyReceipt, identity};
use fs_engine::{
    ComputeDevice, TranscribeEngine, init_transcribe_backend, list_compute_devices,
    serve_worker_loop,
};
use fs_settings::Settings;
use fs_store::{DiskStatus, catalog, local_hf_copy, rank_of, runs_on_cpu_only};
use serde::Serialize;
use serde_json::{Value, json};

use crate::engine_adapter::{EngineWorker, Profile, load_engine, resolve_model, with_language};

/// Writes one line of output. A closed pipe is not an error.
pub fn print_line(line: impl std::fmt::Display) {
    let _ = writeln!(io::stdout().lock(), "{line}");
}

/// Writes `value` as indented JSON.
pub fn print_json(value: &impl Serialize) -> Result<()> {
    print_line(serde_json::to_string_pretty(value)?);
    Ok(())
}

/// This binary's provenance, carrying the app's own version.
pub fn build_info() -> BuildInfo {
    BuildInfo::current().with_version(env!("CARGO_PKG_VERSION"))
}

// ---------------------------------------------------------------------------
// version
// ---------------------------------------------------------------------------

pub fn build_info_json(info: &BuildInfo) -> Value {
    json!({
        "name": identity::NAME,
        "version": info.version,
        "commit": info.commit,
        "commit_time": info.commit_time,
        "dirty": info.dirty,
        "channel": info.channel,
        "build_unix": info.build_unix,
        "build_timestamp": info.build_timestamp,
        "profile": info.profile,
        "target": info.target,
        "gpu_backend": info.gpu_backend,
        "rustc": info.rustc,
        "debug_assertions": info.debug_assertions,
    })
}

pub fn version(as_json: bool) -> Result<()> {
    let info = build_info();
    if as_json {
        print_json(&build_info_json(&info))
    } else {
        print_line(info.diagnostics());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// devices
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct InputDeviceRow {
    pub index: String,
    pub id: Option<String>,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Default, Serialize)]
pub struct DeviceReport {
    pub compute_devices: Vec<ComputeDevice>,
    pub input_devices: Vec<InputDeviceRow>,
    /// Why a list is empty, when enumerating it failed.
    pub errors: Vec<String>,
}

fn mebibytes(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

pub fn device_table(report: &DeviceReport) -> String {
    let mut lines = vec!["Compute devices:".to_owned()];
    for device in &report.compute_devices {
        let index = device
            .index
            .map_or_else(|| "-".to_owned(), |i| i.to_string());
        let memory = if device.memory_total == 0 {
            String::new()
        } else {
            format!(
                "  {} MiB free of {} MiB",
                mebibytes(device.memory_free),
                mebibytes(device.memory_total)
            )
        };
        lines.push(format!(
            "  [{index}] {} ({}){memory}",
            device.description, device.kind
        ));
    }
    lines.push("Microphones:".to_owned());
    for device in &report.input_devices {
        let marker = if device.is_default { "  (default)" } else { "" };
        lines.push(format!("  [{}] {}{marker}", device.index, device.name));
    }
    lines.extend(report.errors.iter().map(|e| format!("Warning: {e}")));
    lines.join("\n")
}

pub fn devices(as_json: bool) -> Result<()> {
    let mut report = DeviceReport::default();
    let compute_failed = match init_transcribe_backend() {
        Ok(()) => {
            report.compute_devices = list_compute_devices();
            false
        }
        Err(error) => {
            report.errors.push(format!("compute devices: {error}"));
            true
        }
    };
    let inputs_failed = match fs_audio::list_input_devices() {
        Ok(found) => {
            report.input_devices = found
                .into_iter()
                .map(|d| InputDeviceRow {
                    index: d.index,
                    id: d.id,
                    name: d.name,
                    is_default: d.is_default,
                })
                .collect();
            false
        }
        Err(error) => {
            report.errors.push(format!("microphones: {error}"));
            true
        }
    };
    if as_json {
        print_json(&report)?;
    } else {
        print_line(device_table(&report));
    }
    if compute_failed && inputs_failed {
        bail!("no devices could be listed");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// models
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ModelRow {
    pub id: String,
    pub name: String,
    pub quant: String,
    /// The catalog's default quantization of this model.
    pub default: bool,
    pub size_mb: u32,
    pub installed: bool,
    pub path: Option<PathBuf>,
    pub languages: Vec<String>,
    pub streaming: bool,
    pub translate: bool,
    pub cpu_only: bool,
    pub recommended: bool,
}

/// One row per model for its default quantization, plus one for every other
/// quantization that is installed. Only reads the disk.
pub fn model_rows(models_dir: &Path, installed_only: bool) -> Vec<ModelRow> {
    let mut descriptors: Vec<_> = catalog().iter().collect();
    descriptors.sort_by(|a, b| {
        rank_of(&a.id)
            .cmp(&rank_of(&b.id))
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut rows = Vec::new();
    for descriptor in descriptors {
        let default_name = descriptor.default_file().map(|f| f.filename.as_str());
        for file in &descriptor.files {
            let is_default = default_name == Some(file.filename.as_str());
            let info = descriptor.to_model_info_for_file(file, &DiskStatus::default());
            let path = local_hf_copy(models_dir, &info.id, &info.filename);
            let listed = match (installed_only, path.is_some()) {
                (_, true) => true,
                (false, false) => is_default,
                (true, false) => false,
            };
            if !listed {
                continue;
            }
            rows.push(ModelRow {
                cpu_only: runs_on_cpu_only(&info.id),
                id: info.id,
                name: info.name,
                quant: file.quant.clone(),
                default: is_default,
                size_mb: info.size_mb,
                installed: path.is_some(),
                path,
                languages: info.supported_languages,
                streaming: info.supports_streaming,
                translate: info.supports_translation,
                recommended: info.is_recommended,
            });
        }
    }
    rows
}

pub fn model_table(rows: &[ModelRow]) -> String {
    let mut lines = Vec::new();
    for row in rows {
        let state = if row.installed { "installed" } else { "-" };
        lines.push(format!(
            "{state:<9}  {:>6} MB  {}  [{}]",
            row.size_mb, row.name, row.id
        ));
        if let Some(path) = &row.path {
            lines.push(format!("{:20}{}", "", path.display()));
        }
    }
    lines.join("\n")
}

pub fn models(installed_only: bool, as_json: bool) -> Result<()> {
    let profile = Profile::load()?;
    let rows = model_rows(&profile.paths.models(), installed_only);
    if as_json {
        print_json(&rows)
    } else {
        if rows.is_empty() {
            print_line("No models are installed.");
        } else {
            print_line(model_table(&rows));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// transcribe
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub struct TranscribeRequest {
    pub path: PathBuf,
    pub model: Option<String>,
    pub language: Option<String>,
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct TranscribeOutput {
    pub file: PathBuf,
    pub model: String,
    pub backend: String,
    pub arch: String,
    pub text: String,
    /// What the model heard, when it reports it.
    pub detected_language: Option<String>,
    pub audio_ms: u64,
    pub load_ms: u64,
    pub receipt: LatencyReceipt,
}

/// A WAV file as 16 kHz mono samples.
pub fn read_audio(path: &Path) -> Result<Vec<f32>> {
    let is_wav = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"));
    if !is_wav {
        bail!(
            "{}: only WAV audio files are currently supported by the CLI",
            path.display()
        );
    }
    let samples = fs_audio::read_wav_samples(path)
        .map_err(|error| anyhow!("{error:#}"))
        .with_context(|| format!("cannot read {}", path.display()))?;
    if samples.is_empty() {
        bail!("{} holds no audio", path.display());
    }
    Ok(samples)
}

pub fn audio_ms(samples: &[f32]) -> u64 {
    samples.len() as u64 * 1000 / u64::from(fs_audio::WHISPER_SAMPLE_RATE)
}

pub fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// A loaded model and the settings it runs with.
pub struct Session {
    pub settings: Settings,
    pub engines: Engines,
    primary_engine: Arc<TranscribeEngine>,
    pub model: String,
    pub arch: String,
    pub load_ms: u64,
    ledger: Arc<FailureLedger>,
}

impl Session {
    pub fn open(model: Option<&str>, language: Option<&str>) -> Result<Self> {
        let profile = Profile::load()?;
        let resolved = resolve_model(model, &profile.settings, &profile.paths.models())?;
        let settings = with_language(profile.settings, language);
        let ledger = Arc::new(FailureLedger::new());
        let started = Instant::now();
        let engine = Arc::new(load_engine(&settings, &resolved, &ledger)?);
        let load_ms = millis(started);
        Ok(Self {
            model: resolved.id,
            arch: engine.arch(),
            load_ms,
            engines: Engines {
                primary: Arc::clone(&engine) as Arc<dyn fs_core::SttEngine>,
                extras: Vec::new(),
            },
            primary_engine: engine,
            settings,
            ledger,
        })
    }

    /// Current compute backend (may change to `"cpu"` after a runtime fallback).
    pub fn backend_used(&self) -> String {
        self.primary_engine.backend_used()
    }

    /// Runs the model and the same text filters dictation uses. Returns the
    /// text, the detected language and the time taken.
    pub fn transcribe(&self, samples: &[f32]) -> Result<(String, Option<String>, u64)> {
        let started = Instant::now();
        let transcripts = transcribe_all(
            &self.settings,
            &self.engines,
            false,
            samples,
            self.settings.text.remove_fillers,
            &self.ledger,
        )?;
        let elapsed = millis(started);
        Ok((
            transcripts.primary().to_owned(),
            transcripts.detected_language,
            elapsed,
        ))
    }
}

pub fn transcribe(request: &TranscribeRequest) -> Result<()> {
    // Read first: a bad path should fail before a model is loaded.
    let samples = read_audio(&request.path)?;
    let session = Session::open(request.model.as_deref(), request.language.as_deref())?;
    let (text, detected_language, transcribe_ms) = session.transcribe(&samples)?;
    if !request.json {
        print_line(text);
        return Ok(());
    }
    let audio = audio_ms(&samples);
    let words = text.split_whitespace().count();
    print_json(&TranscribeOutput {
        file: request.path.clone(),
        model: session.model.clone(),
        backend: session.backend_used(),
        arch: session.arch.clone(),
        receipt: LatencyReceipt::from_timings(0, audio, transcribe_ms, 0, words),
        text,
        detected_language,
        audio_ms: audio,
        load_ms: session.load_ms,
    })
}

// ---------------------------------------------------------------------------
// protocol servers
// ---------------------------------------------------------------------------

/// Serves inference requests until the host closes stdin or asks to stop.
pub fn engine_worker() -> Result<()> {
    let mut worker = EngineWorker::new();
    let mut reader = BufReader::new(io::stdin().lock());
    let mut writer = BufWriter::new(io::stdout().lock());
    serve_worker_loop(&mut reader, &mut writer, |request| worker.handle(request))?;
    Ok(())
}

/// Bridges MCP on stdin/stdout to the running application's door.
pub fn mcp() -> Result<()> {
    let discovery = fs_platform::paths::door_discovery_path()?;
    fs_app::mcp::serve_stdio(Arc::new(fs_app::mcp::DiscoveryCaller(discovery)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recall_export::testing::TempDir;
    use fs_engine::ComputeDeviceType;
    use fs_store::local_model_path;

    #[test]
    fn version_json_carries_the_identity() {
        let value = build_info_json(&build_info());
        assert_eq!(value["name"], identity::NAME);
        assert_eq!(value["version"], env!("CARGO_PKG_VERSION"));
        assert!(value["commit"].is_string());
        assert!(value.get("dirty").is_some());
    }

    #[test]
    fn device_reports_format_as_table_and_json() {
        let report = DeviceReport {
            compute_devices: vec![ComputeDevice {
                index: Some(0),
                name: "CUDA0".to_owned(),
                description: "Test GPU".to_owned(),
                kind: "cuda".to_owned(),
                device_type: ComputeDeviceType::Gpu,
                device_id: None,
                device_uuid: None,
                memory_total: 8 * 1024 * 1024 * 1024,
                memory_free: 4 * 1024 * 1024 * 1024,
                stable_key: "cuda:test".to_owned(),
            }],
            input_devices: vec![InputDeviceRow {
                index: "0".to_owned(),
                id: None,
                name: "Test Mic".to_owned(),
                is_default: true,
            }],
            errors: Vec::new(),
        };
        let table = device_table(&report);
        assert!(table.contains("[0] Test GPU (cuda)  4096 MiB free of 8192 MiB"));
        assert!(table.contains("[0] Test Mic  (default)"));
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["compute_devices"][0]["device_type"], "gpu");
        assert_eq!(value["input_devices"][0]["is_default"], true);
        assert_eq!(value["errors"], json!([]));
    }

    #[test]
    fn model_rows_report_what_is_on_disk() {
        let dir = TempDir::new("rows");
        let all = model_rows(dir.path(), false);
        assert!(!all.is_empty());
        assert!(all.iter().all(|row| row.default && !row.installed));
        assert!(
            all.iter()
                .any(|row| row.id.contains("tinyasr") && row.cpu_only)
        );
        assert!(model_rows(dir.path(), true).is_empty());

        let id = all[0].id.clone();
        let path = local_model_path(dir.path(), &id).expect("a nested id");
        std::fs::create_dir_all(path.parent().expect("has a parent")).unwrap();
        std::fs::write(&path, b"GGUF").unwrap();
        let installed = model_rows(dir.path(), true);
        assert!(installed.iter().any(|row| row.id == id));
        let row = &installed[0];
        assert!(row.installed && row.path.is_some());
        let value = serde_json::to_value(&installed).unwrap();
        assert_eq!(value[0]["installed"], true);
        assert!(model_table(&installed).contains(&row.id));
    }

    #[test]
    fn transcription_json_nests_the_latency_receipt() {
        let output = TranscribeOutput {
            file: "a.wav".into(),
            model: "m".to_owned(),
            backend: "cpu".to_owned(),
            arch: "whisper".to_owned(),
            text: "hello world".to_owned(),
            detected_language: Some("en".to_owned()),
            audio_ms: 1_000,
            load_ms: 5,
            receipt: LatencyReceipt::from_timings(0, 1_000, 40, 0, 2),
        };
        let value = serde_json::to_value(&output).unwrap();
        assert_eq!(value["text"], "hello world");
        assert_eq!(value["receipt"]["transcribe_ms"], 40);
        assert_eq!(value["receipt"]["speech_ms"], 1_000);
        assert_eq!(audio_ms(&[0.0; 8_000]), 500);
    }
}
