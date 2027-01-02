//! Compute backend discovery, resolution, CPU-fallback tracking, and explicit
//! CPU/VRAM compute-budget partitioning for STT + TTS coexistence.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use fs_core::{FailureLedger, FsError, Result};
use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use transcribe_cpp::{Backend, BackendMask, Device, DeviceType};

/// Maximum thread count accepted by `transcribe.cpp` sessions (enforced by
/// engine commit `2da3b7b` and newer).
pub const MAX_ENGINE_THREADS: usize = 512;

/// Single-model CPU thread cap matching `audiocpp` / ggml contention guidance:
/// more than 8 threads on one speech model rarely speeds up inference and
/// starves capture/UI/concurrent models.
pub const DEFAULT_SINGLE_MODEL_THREAD_CAP: usize = 8;

/// User- or slot-level accelerator preference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPreference {
    /// Let the engine pick the best registered accelerator (with CPU fallback).
    #[default]
    Auto,
    /// Require NVIDIA CUDA.
    Cuda,
    /// Require Vulkan (automatic Vulkan device selection).
    Vulkan,
    /// Prefer a discrete NVIDIA Vulkan device.
    VulkanNvidia,
    /// Prefer an integrated Intel Vulkan device.
    VulkanIntel,
    /// Require Apple Metal.
    Metal,
    /// Require AMD ROCm / HIP.
    Rocm,
    /// Strict CPU execution.
    Cpu,
}

/// Serializable device classification mirroring `transcribe_cpp::DeviceType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDeviceType {
    Cpu,
    Gpu,
    Igpu,
    Accel,
    Unknown,
}

impl From<DeviceType> for ComputeDeviceType {
    fn from(value: DeviceType) -> Self {
        match value {
            DeviceType::Cpu => Self::Cpu,
            DeviceType::Gpu => Self::Gpu,
            DeviceType::Igpu => Self::Igpu,
            DeviceType::Accel => Self::Accel,
            DeviceType::Unknown => Self::Unknown,
        }
    }
}

/// Serializable snapshot of one registered compute device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeDevice {
    pub index: Option<usize>,
    pub name: String,
    pub description: String,
    pub kind: String,
    pub device_type: ComputeDeviceType,
    pub device_id: Option<String>,
    pub device_uuid: Option<String>,
    pub memory_total: u64,
    pub memory_free: u64,
    /// Stable persisted key across restarts (`kind:device_id` or `kind:name`).
    pub stable_key: String,
}

impl ComputeDevice {
    /// Builds a [`ComputeDevice`] DTO from a live `transcribe_cpp::Device`.
    #[must_use]
    pub fn from_engine(device: &Device) -> Self {
        let stable_key = stable_device_key(device);
        Self {
            index: device.index,
            name: device.name.clone(),
            description: device.description.clone(),
            kind: device.kind.clone(),
            device_type: device.device_type.into(),
            device_id: device.device_id.clone(),
            device_uuid: device.device_uuid.clone(),
            memory_total: device.memory_total,
            memory_free: device.memory_free,
            stable_key,
        }
    }

    /// Whether this device represents a GPU (discrete or integrated).
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        matches!(
            self.device_type,
            ComputeDeviceType::Gpu | ComputeDeviceType::Igpu
        )
    }
}

/// Builds a stable cross-process key for a `transcribe_cpp::Device`.
#[must_use]
pub fn stable_device_key(device: &Device) -> String {
    let id = device
        .device_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| device.device_uuid.as_deref().filter(|s| !s.is_empty()))
        .unwrap_or(&device.name);
    format!("{}:{id}", device.kind.to_ascii_lowercase())
}

static BACKEND_INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Initializes `transcribe-cpp` logging and dynamic backend modules once per
/// process. Safe to call multiple times; subsequent calls are no-ops.
pub fn init_transcribe_backend() -> Result<()> {
    let outcome = BACKEND_INIT.get_or_init(|| {
        transcribe_cpp::init_logging();
        match transcribe_cpp::init_backends_default() {
            Ok(()) => {
                info!(
                    "transcribe-cpp initialized (version={}, commit={})",
                    transcribe_cpp::version(),
                    transcribe_cpp::version_commit()
                );
                Ok(())
            }
            Err(err) => {
                warn!("transcribe-cpp backend init failed: {err}");
                Err(err.to_string())
            }
        }
    });
    match outcome {
        Ok(()) => Ok(()),
        Err(msg) => Err(FsError::new("engine.backend_init", msg.clone())
            .with_remedy("Ensure ggml backend modules are installed beside the executable")),
    }
}

/// Initializes `transcribe-cpp` with an explicit backend mask (e.g.
/// `BackendMask::for_backend(Backend::Cpu)` in a CPU-only fallback worker).
pub fn init_transcribe_backend_with(dir: Option<&Path>, allowed: BackendMask) -> Result<()> {
    transcribe_cpp::init_logging();
    transcribe_cpp::init_backends_with(dir, allowed).map_err(|err| {
        FsError::new(
            "engine.backend_init_masked",
            format!("failed to initialize transcribe-cpp backends with mask: {err}"),
        )
    })
}

/// Lists all registered compute devices as serializable DTOs.
#[must_use]
pub fn list_compute_devices() -> Vec<ComputeDevice> {
    transcribe_cpp::devices()
        .iter()
        .map(ComputeDevice::from_engine)
        .collect()
}

/// Human-readable one-line descriptions of all registered compute devices
/// (for CLI `--list-devices` and diagnostics).
#[must_use]
pub fn describe_compute_devices() -> Vec<String> {
    list_compute_devices()
        .into_iter()
        .map(|d| {
            let idx = d
                .index
                .map(|i| i.to_string())
                .unwrap_or_else(|| "-".to_owned());
            let name = if d.description.is_empty() {
                d.name
            } else {
                d.description
            };
            let vram_mb = d.memory_total / (1024 * 1024);
            format!("index={idx} kind={} name={name} vram={vram_mb}MB", d.kind)
        })
        .collect()
}

/// Returns whether a model family is strictly CPU-only (TinyASR packs refuse
/// GPU loads in `transcribe.cpp`).
#[must_use]
pub fn runs_on_cpu_only(model_id: &str) -> bool {
    model_id.to_ascii_lowercase().contains("tinyasr")
}

/// Detects whether an x86_64 Windows binary is running under emulation on an
/// ARM64 host using `IsWow64Process2` (fail-open on older Windows or errors).
#[must_use]
pub fn is_windows_x64_emulated_on_arm64() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| native_windows_machine() == Some(0xAA64))
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        false
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn native_windows_machine() -> Option<u16> {
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows::Win32::System::Threading::GetCurrentProcess;
    use windows::core::{BOOL, s, w};

    type IsWow64Process2Fn = unsafe extern "system" fn(HANDLE, *mut u16, *mut u16) -> BOOL;

    // SAFETY: `GetModuleHandleW("kernel32.dll")` returns a module loaded in
    // every Windows process; `GetProcAddress` looks up the documented
    // `IsWow64Process2` export dynamically so older Windows stays supported.
    let address = unsafe {
        let kernel32 = GetModuleHandleW(w!("kernel32.dll")).ok()?;
        GetProcAddress(kernel32, s!("IsWow64Process2"))?
    };
    // SAFETY: `address` is the documented `IsWow64Process2` symbol matching
    // `IsWow64Process2Fn`.
    let is_wow64_process2: IsWow64Process2Fn = unsafe { std::mem::transmute(address) };
    let mut process_machine = 0u16;
    let mut native_machine = 0u16;
    // SAFETY: `GetCurrentProcess()` returns the current process pseudo-handle;
    // both output pointers refer to live initialized stack `u16`s.
    unsafe {
        is_wow64_process2(
            GetCurrentProcess(),
            &mut process_machine,
            &mut native_machine,
        )
    }
    .as_bool()
    .then_some(native_machine)
}

/// Result of resolving a backend + optional exact device handle for a model.
#[derive(Debug, Clone)]
pub struct ResolvedBackend {
    pub backend: Backend,
    pub device: Option<Device>,
    /// True when the model was routed to CPU due to a fallback or CPU-only rule.
    pub forced_cpu: bool,
    /// Diagnostic explanation when resolution deviated from the requested preference.
    pub note: Option<String>,
}

/// Preferred vendor slice when targeting Vulkan explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VulkanVendor {
    Nvidia,
    Intel,
}

fn find_vulkan_device(vendor: VulkanVendor) -> Option<Device> {
    let vulkan_devices: Vec<Device> = transcribe_cpp::devices()
        .into_iter()
        .filter(|d| d.kind.eq_ignore_ascii_case("vulkan"))
        .collect();
    match vendor {
        VulkanVendor::Nvidia => vulkan_devices
            .iter()
            .find(|d| {
                let desc = d.description.to_ascii_lowercase();
                let name = d.name.to_ascii_lowercase();
                desc.contains("nvidia")
                    || name.contains("nvidia")
                    || desc.contains("geforce")
                    || desc.contains("quadro")
                    || desc.contains("rtx")
            })
            .cloned()
            .or_else(|| {
                vulkan_devices
                    .iter()
                    .find(|d| d.device_type == DeviceType::Gpu)
                    .cloned()
            }),
        VulkanVendor::Intel => vulkan_devices
            .iter()
            .find(|d| {
                let desc = d.description.to_ascii_lowercase();
                let name = d.name.to_ascii_lowercase();
                desc.contains("intel")
                    || name.contains("intel")
                    || desc.contains("iris")
                    || desc.contains("arc")
            })
            .cloned()
            .or_else(|| {
                vulkan_devices
                    .iter()
                    .find(|d| d.device_type == DeviceType::Igpu)
                    .cloned()
            }),
    }
}

/// Tracks per-model GPU backend failures and CPU fallbacks while recording
/// every degraded rung into the shared [`FailureLedger`].
#[derive(Debug, Clone)]
pub struct BackendResolver {
    ledger: Arc<FailureLedger>,
    cpu_fallback_models: Arc<Mutex<HashSet<String>>>,
    consecutive_gpu_failures: Arc<Mutex<HashMap<String, u32>>>,
}

impl Default for BackendResolver {
    fn default() -> Self {
        Self::new(Arc::new(FailureLedger::new()))
    }
}

impl BackendResolver {
    /// Creates a resolver reporting all fallback rungs into `ledger`.
    #[must_use]
    pub fn new(ledger: Arc<FailureLedger>) -> Self {
        Self {
            ledger,
            cpu_fallback_models: Arc::new(Mutex::new(HashSet::new())),
            consecutive_gpu_failures: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Accesses the shared [`FailureLedger`].
    #[must_use]
    pub fn ledger(&self) -> &Arc<FailureLedger> {
        &self.ledger
    }

    /// Whether `model_id` has been pinned to CPU fallback for the current session.
    #[must_use]
    pub fn is_cpu_fallback(&self, model_id: &str) -> bool {
        self.cpu_fallback_models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(model_id)
    }

    /// Immediately pins `model_id` to CPU fallback and records the rung into
    /// the [`FailureLedger`].
    pub fn mark_cpu_fallback(&self, model_id: &str, backend: &str, reason: &str) {
        let newly = self
            .cpu_fallback_models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(model_id.to_owned());
        self.ledger.record(
            format!("backend.{backend}"),
            format!("model={model_id} -> cpu fallback: {reason}"),
        );
        if newly {
            error!(
                "Model '{model_id}' moved to CPU fallback after backend '{backend}' failed: {reason}"
            );
        }
    }

    /// Records a GPU backend failure for `model_id`. Returns `true` when this
    /// failure reaches the fallback threshold (2 consecutive failures) and
    /// transitions `model_id` to CPU fallback.
    pub fn record_gpu_failure(&self, model_id: &str, backend: &str, reason: &str) -> bool {
        let count = {
            let mut map = self
                .consecutive_gpu_failures
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let entry = map.entry(model_id.to_owned()).or_insert(0);
            *entry = entry.saturating_add(1);
            *entry
        };
        if count >= 2 {
            self.mark_cpu_fallback(model_id, backend, reason);
            true
        } else {
            self.ledger.record(
                format!("backend.{backend}.retry"),
                format!("model={model_id} attempt {count}: {reason}"),
            );
            warn!(
                "Model '{model_id}' hit backend failure #{count} on '{backend}': {reason}; will retry before CPU fallback"
            );
            false
        }
    }

    /// Clears the consecutive GPU failure counter after a healthy run.
    pub fn record_gpu_success(&self, model_id: &str) {
        self.consecutive_gpu_failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(model_id);
    }

    /// Sorted list of model IDs currently running on CPU fallback.
    #[must_use]
    pub fn cpu_fallback_models(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .cpu_fallback_models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .cloned()
            .collect();
        ids.sort();
        ids
    }

    /// Clears all session CPU fallbacks (e.g. when the user changes backend
    /// settings). Returns `true` if any model had been in CPU fallback.
    pub fn clear_cpu_fallbacks(&self) -> bool {
        let mut models = self
            .cpu_fallback_models
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let had = !models.is_empty();
        models.clear();
        self.consecutive_gpu_failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        if had {
            info!("Cleared session CPU fallbacks after backend setting change");
        }
        had
    }

    /// Resolves the concrete `transcribe_cpp::Backend` and optional exact
    /// `Device` for `model_id`, applying host constraints, TinyASR CPU-only
    /// rules, per-model overrides, and session CPU fallbacks.
    #[must_use]
    pub fn resolve(
        &self,
        model_id: &str,
        global: BackendPreference,
        per_model: Option<BackendPreference>,
        preferred_gpu_key: Option<&str>,
    ) -> ResolvedBackend {
        if runs_on_cpu_only(model_id) {
            return ResolvedBackend {
                backend: Backend::Cpu,
                device: None,
                forced_cpu: true,
                note: Some("model family runs on CPU only".to_owned()),
            };
        }
        if is_windows_x64_emulated_on_arm64() {
            self.ledger.record(
                "backend.host",
                "x64 emulated on Windows ARM64; GPU backends disabled",
            );
            return ResolvedBackend {
                backend: Backend::Cpu,
                device: None,
                forced_cpu: true,
                note: Some("Windows x64 emulation on ARM64 uses CPU".to_owned()),
            };
        }
        if self.is_cpu_fallback(model_id) {
            return ResolvedBackend {
                backend: Backend::Cpu,
                device: None,
                forced_cpu: true,
                note: Some("session CPU fallback active after prior GPU failure".to_owned()),
            };
        }

        let effective = match per_model {
            Some(BackendPreference::Auto) | None => global,
            Some(explicit) => explicit,
        };

        self.resolve_preference(model_id, effective, preferred_gpu_key)
    }

    fn resolve_preference(
        &self,
        model_id: &str,
        pref: BackendPreference,
        preferred_gpu_key: Option<&str>,
    ) -> ResolvedBackend {
        match pref {
            BackendPreference::Cpu => ResolvedBackend {
                backend: Backend::Cpu,
                device: None,
                forced_cpu: false,
                note: None,
            },
            BackendPreference::Auto => {
                if let Some(key) = preferred_gpu_key
                    && let Some(device) = transcribe_cpp::devices().into_iter().find(|d| {
                        matches!(d.device_type, DeviceType::Gpu | DeviceType::Igpu)
                            && stable_device_key(d) == key
                    })
                {
                    return ResolvedBackend {
                        backend: Backend::Auto,
                        device: Some(device),
                        forced_cpu: false,
                        note: None,
                    };
                }
                ResolvedBackend {
                    backend: Backend::Auto,
                    device: None,
                    forced_cpu: false,
                    note: None,
                }
            }
            BackendPreference::Cuda => self.require_or_fallback(model_id, Backend::Cuda, "cuda"),
            BackendPreference::Vulkan => {
                self.require_or_fallback(model_id, Backend::Vulkan, "vulkan")
            }
            BackendPreference::VulkanNvidia => {
                if transcribe_cpp::backend_available(Backend::Vulkan) {
                    if let Some(dev) = find_vulkan_device(VulkanVendor::Nvidia) {
                        ResolvedBackend {
                            backend: Backend::Vulkan,
                            device: Some(dev),
                            forced_cpu: false,
                            note: None,
                        }
                    } else {
                        self.ledger.record(
                            "backend.vulkan_nvidia",
                            format!(
                                "model={model_id}: no NVIDIA Vulkan device; using default Vulkan"
                            ),
                        );
                        ResolvedBackend {
                            backend: Backend::Vulkan,
                            device: None,
                            forced_cpu: false,
                            note: Some(
                                "no NVIDIA Vulkan device found; using default Vulkan".to_owned(),
                            ),
                        }
                    }
                } else {
                    self.require_or_fallback(model_id, Backend::Vulkan, "vulkan_nvidia")
                }
            }
            BackendPreference::VulkanIntel => {
                if transcribe_cpp::backend_available(Backend::Vulkan) {
                    if let Some(dev) = find_vulkan_device(VulkanVendor::Intel) {
                        ResolvedBackend {
                            backend: Backend::Vulkan,
                            device: Some(dev),
                            forced_cpu: false,
                            note: None,
                        }
                    } else {
                        self.ledger.record(
                            "backend.vulkan_intel",
                            format!(
                                "model={model_id}: no Intel Vulkan device; using default Vulkan"
                            ),
                        );
                        ResolvedBackend {
                            backend: Backend::Vulkan,
                            device: None,
                            forced_cpu: false,
                            note: Some(
                                "no Intel Vulkan device found; using default Vulkan".to_owned(),
                            ),
                        }
                    }
                } else {
                    self.require_or_fallback(model_id, Backend::Vulkan, "vulkan_intel")
                }
            }
            BackendPreference::Metal => self.require_or_fallback(model_id, Backend::Metal, "metal"),
            BackendPreference::Rocm => self.require_or_fallback(model_id, Backend::Rocm, "rocm"),
        }
    }

    fn require_or_fallback(
        &self,
        model_id: &str,
        backend: Backend,
        label: &str,
    ) -> ResolvedBackend {
        if transcribe_cpp::backend_available(backend) {
            ResolvedBackend {
                backend,
                device: None,
                forced_cpu: false,
                note: None,
            }
        } else {
            let msg = format!("{label} backend unavailable for '{model_id}'; falling back to Auto");
            warn!("{msg}");
            self.ledger.record(format!("backend.{label}"), &msg);
            ResolvedBackend {
                backend: Backend::Auto,
                device: None,
                forced_cpu: false,
                note: Some(msg),
            }
        }
    }
}

/// Snapshot of free and total VRAM on a compute device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramSnapshot {
    pub device_name: String,
    pub device_id: Option<String>,
    pub kind: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Seam for querying live free VRAM (e.g. NVML on NVIDIA drivers or
/// `transcribe-cpp`'s device registry) without coupling `fs-engine` to an
/// optional driver crate.
pub trait VramProbe: Send + Sync {
    /// Returns live VRAM snapshots for every GPU device the probe can inspect.
    fn query_vram(&self) -> Vec<VramSnapshot>;
}

/// Default [`VramProbe`] backed by `transcribe_cpp::devices()`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TranscribeVramProbe;

impl VramProbe for TranscribeVramProbe {
    fn query_vram(&self) -> Vec<VramSnapshot> {
        transcribe_cpp::devices()
            .into_iter()
            .filter(|d| {
                matches!(d.device_type, DeviceType::Gpu | DeviceType::Igpu) && d.memory_total > 0
            })
            .map(|d| VramSnapshot {
                device_name: if d.description.is_empty() {
                    d.name
                } else {
                    d.description
                },
                device_id: d.device_id,
                kind: d.kind,
                total_bytes: d.memory_total,
                free_bytes: d.memory_free,
            })
            .collect()
    }
}

/// Explicit CPU thread allocation across STT, TTS, and UI/capture headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadBudget {
    /// Total CPU threads assigned to primary + extra STT sessions.
    pub stt_total_threads: usize,
    /// Threads per active STT slot (always `>= 1` and `<= MAX_ENGINE_THREADS`).
    pub stt_threads_per_slot: usize,
    /// Threads assigned to the concurrent TTS session (`0` when TTS is inactive).
    pub tts_threads: usize,
    /// Cores kept free for UI rendering and real-time audio capture.
    pub reserved_ui_audio_threads: usize,
}

/// Manages CPU thread partitioning (for STT + TTS overlap and Multi-STT) and
/// VRAM headroom checks.
///
/// Mirrors `audiocpp-rs/docs/coexistence.md`: never let both STT and TTS
/// default to all logical cores simultaneously, because OpenMP preemption stalls
/// small neural audio models by an order of magnitude.
#[derive(Clone, Debug)]
pub struct ComputeBudgetManager {
    total_cores: usize,
    single_model_cap: usize,
}

impl Default for ComputeBudgetManager {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self::new(cores)
    }
}

impl ComputeBudgetManager {
    /// Creates a budget manager for a host with `total_cores` logical CPUs.
    #[must_use]
    pub fn new(total_cores: usize) -> Self {
        Self {
            total_cores: total_cores.max(1),
            single_model_cap: DEFAULT_SINGLE_MODEL_THREAD_CAP,
        }
    }

    /// Overrides the per-model thread cap (clamped to `1..=MAX_ENGINE_THREADS`).
    #[must_use]
    pub fn with_single_model_cap(mut self, cap: usize) -> Self {
        self.single_model_cap = cap.clamp(1, MAX_ENGINE_THREADS);
        self
    }

    /// Logical CPU count configured on this manager.
    #[must_use]
    pub fn total_cores(&self) -> usize {
        self.total_cores
    }

    /// Computes an explicit thread split for `active_stt_slots` (`>= 1`) and
    /// whether TTS (`audiocpp`) is concurrently active.
    #[must_use]
    pub fn split_threads(&self, active_stt_slots: usize, tts_active: bool) -> ThreadBudget {
        let slots = active_stt_slots.max(1);
        let reserved = if self.total_cores >= 8 {
            2
        } else if self.total_cores >= 4 {
            1
        } else {
            0
        };
        let compute_pool = self.total_cores.saturating_sub(reserved).max(1);

        let (stt_total, tts_threads) = if !tts_active {
            (compute_pool, 0)
        } else if compute_pool == 1 {
            // Single-core floor: both engines still need at least 1 thread.
            (1, 1)
        } else {
            // ~60% STT / ~40% TTS, both >= 1, with TTS capped at single_model_cap.
            let raw_tts = ((compute_pool * 2) / 5).max(1).min(self.single_model_cap);
            let stt = compute_pool.saturating_sub(raw_tts).max(1);
            let tts = compute_pool
                .saturating_sub(stt)
                .max(1)
                .min(self.single_model_cap);
            (stt, tts)
        };

        let per_slot = (stt_total / slots)
            .max(1)
            .min(self.single_model_cap)
            .min(MAX_ENGINE_THREADS);

        ThreadBudget {
            stt_total_threads: stt_total.min(MAX_ENGINE_THREADS),
            stt_threads_per_slot: per_slot,
            tts_threads: tts_threads.min(MAX_ENGINE_THREADS),
            reserved_ui_audio_threads: reserved,
        }
    }

    /// Queries the best matching VRAM snapshot from `probe`.
    #[must_use]
    pub fn query_free_vram(
        &self,
        probe: &dyn VramProbe,
        preferred_device_id: Option<&str>,
    ) -> Option<VramSnapshot> {
        let snapshots = probe.query_vram();
        if let Some(pref) = preferred_device_id
            && let Some(found) = snapshots
                .iter()
                .find(|s| s.device_id.as_deref() == Some(pref))
        {
            return Some(found.clone());
        }
        snapshots.into_iter().max_by_key(|s| s.free_bytes)
    }

    /// Returns whether the probed GPU has at least `required_bytes + safety_margin_bytes`
    /// of free VRAM. Returns `false` when no GPU VRAM snapshot is available.
    #[must_use]
    pub fn has_vram_headroom(
        &self,
        probe: &dyn VramProbe,
        preferred_device_id: Option<&str>,
        required_bytes: u64,
        safety_margin_bytes: u64,
    ) -> bool {
        let needed = required_bytes.saturating_add(safety_margin_bytes);
        self.query_free_vram(probe, preferred_device_id)
            .is_some_and(|snap| snap.free_bytes >= needed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockVramProbe {
        snapshots: Vec<VramSnapshot>,
    }

    impl VramProbe for MockVramProbe {
        fn query_vram(&self) -> Vec<VramSnapshot> {
            self.snapshots.clone()
        }
    }

    #[test]
    fn compute_budget_splits_threads_cleanly_with_and_without_tts() {
        // 16-core machine: 2 reserved for UI/capture, 14 compute pool.
        let mgr = ComputeBudgetManager::new(16);
        let stt_only = mgr.split_threads(1, false);
        assert_eq!(stt_only.reserved_ui_audio_threads, 2);
        assert_eq!(stt_only.tts_threads, 0);
        assert_eq!(
            stt_only.stt_threads_per_slot,
            DEFAULT_SINGLE_MODEL_THREAD_CAP
        );

        let overlap = mgr.split_threads(1, true);
        assert_eq!(overlap.reserved_ui_audio_threads, 2);
        assert!(overlap.stt_total_threads >= 1);
        assert!(overlap.tts_threads >= 1);
        assert!(
            overlap.stt_total_threads + overlap.tts_threads + overlap.reserved_ui_audio_threads
                <= 16
        );
        assert!(overlap.stt_total_threads > overlap.tts_threads);

        // Multi-STT (4 slots) + TTS active on 16 cores.
        let multi = mgr.split_threads(4, true);
        assert_eq!(
            multi.stt_threads_per_slot,
            (multi.stt_total_threads / 4).max(1)
        );
        assert!(multi.tts_threads >= 1);

        // 2-core machine: 0 reserved, 1 STT + 1 TTS on overlap.
        let small = ComputeBudgetManager::new(2);
        let small_overlap = small.split_threads(1, true);
        assert_eq!(small_overlap.stt_total_threads, 1);
        assert_eq!(small_overlap.tts_threads, 1);
        assert_eq!(small_overlap.stt_threads_per_slot, 1);

        // 1-core machine: never returns 0 threads for active engines.
        let tiny = ComputeBudgetManager::new(1);
        let tiny_overlap = tiny.split_threads(2, true);
        assert_eq!(tiny_overlap.stt_threads_per_slot, 1);
        assert_eq!(tiny_overlap.tts_threads, 1);
    }

    #[test]
    fn compute_budget_queries_vram_headroom_through_probe_seam() {
        let mgr = ComputeBudgetManager::new(8);
        let probe = MockVramProbe {
            snapshots: vec![
                VramSnapshot {
                    device_name: "Intel Iris".to_owned(),
                    device_id: Some("pci:0".to_owned()),
                    kind: "vulkan".to_owned(),
                    total_bytes: 2 * 1024 * 1024 * 1024,
                    free_bytes: 512 * 1024 * 1024,
                },
                VramSnapshot {
                    device_name: "RTX 4070".to_owned(),
                    device_id: Some("pci:1".to_owned()),
                    kind: "cuda".to_owned(),
                    total_bytes: 8 * 1024 * 1024 * 1024,
                    free_bytes: 6 * 1024 * 1024 * 1024,
                },
            ],
        };

        let best = mgr.query_free_vram(&probe, None).expect("best gpu");
        assert_eq!(best.device_name, "RTX 4070");
        assert!(mgr.has_vram_headroom(&probe, None, 4 * 1024 * 1024 * 1024, 512 * 1024 * 1024));
        assert!(!mgr.has_vram_headroom(
            &probe,
            Some("pci:0"),
            1024 * 1024 * 1024,
            256 * 1024 * 1024
        ));
    }

    #[test]
    fn backend_resolver_tracks_tinyasr_cpu_only_and_failure_ledger() {
        let ledger = Arc::new(FailureLedger::new());
        let resolver = BackendResolver::new(Arc::clone(&ledger));

        let tiny = resolver.resolve(
            "NairoDorian/tinyasr-en-es-it-pt/tinyasr-q8_0.gguf",
            BackendPreference::Cuda,
            Some(BackendPreference::Cuda),
            None,
        );
        assert_eq!(tiny.backend, Backend::Cpu);
        assert!(tiny.forced_cpu);

        assert!(!resolver.record_gpu_failure("whisper-v3", "vulkan", "device lost"));
        assert!(!resolver.is_cpu_fallback("whisper-v3"));
        assert!(resolver.record_gpu_failure("whisper-v3", "vulkan", "device lost again"));
        assert!(resolver.is_cpu_fallback("whisper-v3"));
        assert_eq!(
            resolver.cpu_fallback_models(),
            vec!["whisper-v3".to_owned()]
        );
        assert_eq!(ledger.len(), 2);

        let fallback = resolver.resolve("whisper-v3", BackendPreference::Cuda, None, None);
        assert_eq!(fallback.backend, Backend::Cpu);
        assert!(fallback.forced_cpu);

        assert!(resolver.clear_cpu_fallbacks());
        assert!(!resolver.is_cpu_fallback("whisper-v3"));
    }
}
