//! CUDA 13 per-SM (`sm_75`/`sm_86`/`sm_89`/`sm_120`) add-on discovery,
//! SHA-256 verified install, engine-commit check, and Windows `LoadLibraryExW`
//! runtime preload helper.
//!
//! Pure Rust and Tauri-free: callers supply `app_data_dir`, optional detected
//! NVIDIA GPU metadata, and a progress callback. See `docs/GPU_BACKENDS.md`.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use fs_core::identity::{NAME, REPO_URL, user_agent};
use fs_core::{FailureLedger, FsError, Result};
use log::{info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::backend::is_windows_x64_emulated_on_arm64;

/// CUDA 13 target compute capabilities published by `.github/workflows/gpu-backends.yml`.
pub const SUPPORTED_CUDA_ARCHES: &[u32] = &[75, 86, 89, 120];

/// CUDA toolkit major version targeted by published add-ons.
pub const CUDA_ADDON_MAJOR: u32 = 13;

const ROOT_DIR: &str = "gpu-backends";
const MANIFEST: &str = "manifest.json";
const REMOVE_MARKER: &str = ".remove";
const PARTIAL: &str = ".partial";
const INDEX_TTL: Duration = Duration::from_secs(600);
const BACKEND_MODULE: &str = "cuda";
const BACKEND_RUNTIME: &str = "cuda-runtime";

/// Platform slug for published add-on archives (`None` where none exist).
pub const PLATFORM: Option<&str> = if cfg!(all(windows, target_arch = "x86_64")) {
    Some("windows-x64")
} else {
    None
};

/// One archive entry in the release add-on index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexAsset {
    pub asset: String,
    pub size: u64,
    pub sha256: String,
}

/// One per-SM CUDA module entry in the release add-on index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexModule {
    pub compute_capability: String,
    pub asset: String,
    pub size: u64,
    pub sha256: String,
}

/// `<Name>-<version>-cuda-addons-<platform>.json` published beside releases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AddonIndex {
    pub engine_commit: String,
    pub cuda_version: String,
    #[serde(default)]
    pub runtime: Option<IndexAsset>,
    #[serde(default)]
    pub modules: Vec<IndexModule>,
}

/// `manifest.json` packaged inside every CUDA module or runtime zip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackageManifest {
    pub backend: String,
    #[serde(default)]
    pub compute_capability: Option<String>,
    pub cuda_version: String,
    #[serde(default)]
    pub engine_commit: Option<String>,
    pub files: BTreeMap<String, String>,
}

impl PackageManifest {
    /// Whether this package is a CUDA backend module built from `engine_commit`.
    #[must_use]
    pub fn is_module_for(&self, engine_commit: &str) -> bool {
        self.backend == BACKEND_MODULE
            && self
                .engine_commit
                .as_deref()
                .is_some_and(|commit| same_commit(commit, engine_commit))
    }
}

#[derive(Clone, Debug)]
struct InstalledPackage {
    dir: PathBuf,
    manifest: PackageManifest,
}

/// NVIDIA GPU metadata supplied by an NVML or platform probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvidiaGpu {
    pub name: String,
    /// Compute capability string, e.g. `"8.9"`.
    pub compute_capability: String,
    /// Compute capability encoded as `major * 10 + minor` (e.g. `89`).
    pub sm: u32,
}

/// Origin of the active CUDA backend in the running process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaSource {
    Build,
    Addon,
}

/// Reason why no CUDA add-on is offered on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaAddonUnavailable {
    Platform,
    NoNvidiaGpu,
    NotPublished,
    OtherBuild,
    NoPackageForGpu,
    DriverTooOld,
    LookupFailed,
}

/// Download offer computed for the host's best matching NVIDIA GPU.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAddonOffer {
    pub arch: String,
    pub gpu: String,
    pub module_mb: u32,
    pub runtime_mb: u32,
    pub toolkit_runtime: Option<String>,
    pub cuda_version: String,
}

/// Full UI status snapshot for CUDA add-on management.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaAddonStatus {
    pub supported: bool,
    pub gpus: Vec<NvidiaGpu>,
    pub driver_cuda: Option<String>,
    pub active: Option<CudaSource>,
    pub installed_arch: Option<String>,
    pub restart_required: bool,
    pub load_failed: bool,
    pub removal_pending: bool,
    pub offer: Option<CudaAddonOffer>,
    pub unavailable: Option<CudaAddonUnavailable>,
    pub installing: bool,
}

/// Progress update emitted during [`install_cuda_addon`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaAddonProgress {
    pub phase: String,
    pub part: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub message: Option<String>,
}

/// Record of what [`register_installed`] loaded into the current process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegisteredAddon {
    pub source: Option<CudaSource>,
    pub module_dir: Option<PathBuf>,
    pub runtime_dir: Option<PathBuf>,
    pub failed_dir: Option<PathBuf>,
}

static REGISTERED: OnceLock<RegisteredAddon> = OnceLock::new();
static INSTALLING: AtomicBool = AtomicBool::new(false);
static INDEX_CACHE: Mutex<Option<(Instant, Option<AddonIndex>)>> = Mutex::new(None);

/// Canonical add-on storage directory under `app_data_dir`.
#[must_use]
pub fn addons_root(app_data_dir: &Path) -> PathBuf {
    app_data_dir.join(ROOT_DIR)
}

/// Registers an installed CUDA add-on matching the running engine commit.
///
/// Must be called once right after `init_transcribe_backend()` and before the
/// first model load or device enumeration.
pub fn register_installed(app_data_dir: &Path) -> RegisteredAddon {
    let fallback_ledger = FailureLedger::new();
    register_installed_with_ledger(app_data_dir, &fallback_ledger)
}

/// Registers an installed CUDA add-on, recording any load failure into `ledger`.
pub fn register_installed_with_ledger(
    app_data_dir: &Path,
    ledger: &FailureLedger,
) -> RegisteredAddon {
    REGISTERED
        .get_or_init(|| register_inner(app_data_dir, ledger))
        .clone()
}

fn register_inner(app_data_dir: &Path, ledger: &FailureLedger) -> RegisteredAddon {
    let mut out = RegisteredAddon::default();
    if transcribe_cpp::backend_available(transcribe_cpp::Backend::Cuda) {
        out.source = Some(CudaSource::Build);
        return out;
    }
    let root = addons_root(app_data_dir);
    if !root.is_dir() {
        return out;
    }
    remove_marked(&root);
    if PLATFORM.is_none() || is_windows_x64_emulated_on_arm64() {
        return out;
    }
    if !transcribe_cpp::allowed_backends().contains(transcribe_cpp::BackendMask::CUDA) {
        info!("CUDA add-on not registered: TRANSCRIBE_BACKENDS excludes CUDA");
        return out;
    }

    let engine = transcribe_cpp::version_commit();
    let Some(module) = installed_packages(&root)
        .into_iter()
        .find(|pkg| pkg.manifest.is_module_for(&engine))
    else {
        return out;
    };

    let runtime = runtime_for(&root, &module.manifest.cuda_version);
    if let Some((dir, major)) = &runtime {
        preload_runtime(dir, *major);
    } else {
        warn!(
            "CUDA add-on: no CUDA {} runtime found; module will only load if CUDA runtime is on PATH",
            module.manifest.cuda_version
        );
    }

    match transcribe_cpp::init_backends(&module.dir) {
        Ok(()) if transcribe_cpp::backend_available(transcribe_cpp::Backend::Cuda) => {
            info!(
                "CUDA add-on registered from {} (sm_{})",
                module.dir.display(),
                module.manifest.compute_capability.as_deref().unwrap_or("?")
            );
            out.source = Some(CudaSource::Addon);
            out.module_dir = Some(module.dir);
            out.runtime_dir = runtime.map(|(dir, _)| dir);
        }
        Ok(()) => {
            let msg = format!(
                "CUDA add-on in {} registered no CUDA device (driver older than CUDA {} or missing runtime)",
                module.dir.display(),
                module.manifest.cuda_version
            );
            warn!("{msg}");
            ledger.record("gpu_addon.load", &msg);
            out.failed_dir = Some(module.dir);
        }
        Err(err) => {
            let msg = format!(
                "CUDA add-on in {} failed to load: {err}",
                module.dir.display()
            );
            warn!("{msg}");
            ledger.record("gpu_addon.load", &msg);
            out.failed_dir = Some(module.dir);
        }
    }
    out
}

/// Preloads CUDA runtime libraries by absolute path on Windows using
/// `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` so `ggml-cuda.dll`
/// resolves `cudart` / `cublasLt` / `cublas` from the add-on folder.
#[cfg(windows)]
pub fn preload_runtime(dir: &Path, major: u32) {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    use windows::core::PCWSTR;

    for name in runtime_dlls(major) {
        let path = dir.join(&name);
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 buffer that outlives
        // the FFI call. The loaded module handle is intentionally retained for
        // the process lifetime so `ggml-cuda.dll` resolves its DLL imports to
        // these preloaded libraries; `LOAD_WITH_ALTERED_SEARCH_PATH` lets
        // `cublas64_<major>.dll` locate `cublasLt64_<major>.dll` in `dir`.
        let loaded =
            unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) };
        if let Err(err) = loaded {
            warn!("CUDA add-on: cannot preload {}: {err}", path.display());
        }
    }
}

/// No-op on non-Windows platforms until Linux add-on packages are published.
#[cfg(not(windows))]
pub fn preload_runtime(_dir: &Path, _major: u32) {}

/// Runtime library filenames in dependency load order for CUDA `major`.
#[must_use]
pub fn runtime_dlls(major: u32) -> [String; 3] {
    if cfg!(windows) {
        [
            format!("cudart64_{major}.dll"),
            format!("cublasLt64_{major}.dll"),
            format!("cublas64_{major}.dll"),
        ]
    } else {
        [
            format!("libcudart.so.{major}"),
            format!("libcublasLt.so.{major}"),
            format!("libcublas.so.{major}"),
        ]
    }
}

/// Compares two git commit SHAs (allowing short-prefix vs full 40-char match;
/// both must be at least 7 ASCII hex characters).
#[must_use]
pub fn same_commit(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    let is_sha = |s: &str| s.len() >= 7 && s.chars().all(|c| c.is_ascii_hexdigit());
    is_sha(&a) && is_sha(&b) && (a.starts_with(&b) || b.starts_with(&a))
}

/// Parses a dotted numeric version (`"13.3.1"` -> `[13, 3, 1]`).
#[must_use]
pub fn version_key(version: &str) -> Option<Vec<u32>> {
    version
        .trim()
        .split('.')
        .map(|part| part.parse().ok())
        .collect::<Option<Vec<u32>>>()
        .filter(|parts| !parts.is_empty())
}

/// Picks the best published SM architecture for a GPU with compute capability
/// `gpu` (`major * 10 + minor`): exact match, else highest same-major `<= gpu`
/// (native SASS), else highest `< gpu` (PTX JIT).
#[must_use]
pub fn pick_arch(available: &[u32], gpu: u32) -> Option<u32> {
    if available.contains(&gpu) {
        return Some(gpu);
    }
    let below = || available.iter().copied().filter(move |&arch| arch <= gpu);
    below()
        .filter(|&arch| arch / 10 == gpu / 10)
        .max()
        .or_else(|| below().max())
}

/// Rejects path separators and traversal segments in manifest or index asset names.
#[must_use]
pub fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn megabytes(bytes: u64) -> u32 {
    u32::try_from(bytes.div_ceil(1024 * 1024)).unwrap_or(u32::MAX)
}

fn installed_packages(root: &Path) -> Vec<InstalledPackage> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let is_staging = |dir: &Path| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(PARTIAL))
    };
    let mut out: Vec<InstalledPackage> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|dir| dir.is_dir() && !is_staging(dir) && !dir.join(REMOVE_MARKER).exists())
        .filter_map(|dir| {
            let text = std::fs::read_to_string(dir.join(MANIFEST)).ok()?;
            let manifest = serde_json::from_str(&text).ok()?;
            Some(InstalledPackage { dir, manifest })
        })
        .collect();
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    out
}

/// Deletes folders marked `.remove` and leftover `.partial` staging directories.
pub fn remove_marked(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for path in entries.flatten().map(|e| e.path()) {
        let partial = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(PARTIAL));
        let res = if partial && path.is_file() {
            std::fs::remove_file(&path)
        } else if partial || path.join(REMOVE_MARKER).exists() {
            std::fs::remove_dir_all(&path)
        } else {
            continue;
        };
        if let Err(err) = res {
            warn!("CUDA add-on: cannot clean {}: {err}", path.display());
        }
    }
}

fn has_marked(root: &Path) -> bool {
    std::fs::read_dir(root).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.path().join(REMOVE_MARKER).exists())
    })
}

/// Finds an installed CUDA runtime package (or `CUDA_PATH` toolkit bin folder)
/// supplying all three runtime DLLs for `cuda_version`.
#[must_use]
pub fn runtime_for(root: &Path, cuda_version: &str) -> Option<(PathBuf, u32)> {
    let want = version_key(cuda_version)?;
    let major = *want.first()?;
    let names = runtime_dlls(major);
    let complete = |dir: &Path| names.iter().all(|name| dir.join(name).is_file());

    let mut packages: Vec<(Vec<u32>, PathBuf)> = installed_packages(root)
        .into_iter()
        .filter(|pkg| pkg.manifest.backend == BACKEND_RUNTIME)
        .filter_map(|pkg| Some((version_key(&pkg.manifest.cuda_version)?, pkg.dir)))
        .filter(|(ver, dir)| ver.first() == Some(&major) && *ver >= want && complete(dir))
        .collect();
    packages.sort_by(|a, b| b.0.cmp(&a.0));
    if let Some((_, dir)) = packages.into_iter().next() {
        return Some((dir, major));
    }

    detect_cuda_toolkit_dir(major).map(|(dir, _)| (dir, major))
}

fn detect_cuda_toolkit_dir(major: u32) -> Option<(PathBuf, Option<String>)> {
    let names = runtime_dlls(major);
    let complete = |dir: &Path| names.iter().all(|n| dir.join(n).is_file());

    let mut roots: Vec<(PathBuf, Option<String>)> = Vec::new();
    if let Some(p) = std::env::var_os("CUDA_PATH") {
        roots.push((PathBuf::from(p), None));
    }
    let mut versioned: Vec<(Vec<u32>, PathBuf, String)> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let key = k.to_string_lossy();
            let raw = key.strip_prefix("CUDA_PATH_V")?;
            let normalized = raw.replace('_', ".");
            let parsed = version_key(&normalized)?;
            Some((parsed, PathBuf::from(v), normalized))
        })
        .collect();
    versioned.sort_by(|a, b| b.0.cmp(&a.0));
    roots.extend(versioned.into_iter().map(|(_, p, ver)| (p, Some(ver))));

    #[cfg(windows)]
    {
        let base = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
            .join("NVIDIA GPU Computing Toolkit")
            .join("CUDA");
        let mut dirs: Vec<(Vec<u32>, PathBuf, String)> = std::fs::read_dir(&base)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if !p.is_dir() {
                    return None;
                }
                let raw = p.file_name()?.to_str()?.strip_prefix('v')?.to_owned();
                let parsed = version_key(&raw)?;
                Some((parsed, p, raw))
            })
            .collect();
        dirs.sort_by(|a, b| b.0.cmp(&a.0));
        roots.extend(dirs.into_iter().map(|(_, p, ver)| (p, Some(ver))));
    }
    #[cfg(not(windows))]
    roots.push((PathBuf::from("/usr/local/cuda"), None));

    for (root, ver) in roots {
        // CUDA 13 places runtime DLLs under `bin\x64`; CUDA <= 12 uses `bin`.
        for candidate in [
            root.join("bin").join("x64"),
            root.join("bin"),
            root.join("lib64"),
            root.join("lib"),
        ] {
            if complete(&candidate) {
                return Some((candidate, ver));
            }
        }
    }

    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            if complete(&dir) {
                return Some((dir, None));
            }
        }
    }
    None
}

fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

fn release_url(app_version: &str, file: &str) -> String {
    format!("{REPO_URL}/releases/download/v{app_version}/{file}")
}

fn index_filename(app_version: &str, platform: &str) -> String {
    format!("{NAME}-{app_version}-cuda-addons-{platform}.json")
}

/// Fetches the release add-on index (10-minute cache; 404 returns `Ok(None)`).
pub fn fetch_index(app_version: &str, force: bool) -> Result<Option<AddonIndex>> {
    let Some(platform) = PLATFORM else {
        return Ok(None);
    };
    if !force
        && let Some((at, cached)) = INDEX_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
        && at.elapsed() < INDEX_TTL
    {
        return Ok(cached.clone());
    }

    let url = release_url(app_version, &index_filename(app_version, platform));
    let ua = user_agent(app_version);
    let agent = http_agent();
    let index = match agent.get(&url).header("User-Agent", &ua).call() {
        Ok(mut resp) => {
            let parsed: AddonIndex = resp.body_mut().read_json().map_err(|err| {
                FsError::new(
                    "engine.cuda_addon_index_parse",
                    format!("unreadable CUDA add-on index: {err}"),
                )
            })?;
            Some(parsed)
        }
        Err(ureq::Error::StatusCode(404)) => None,
        Err(err) => {
            return Err(FsError::new(
                "engine.cuda_addon_index_fetch",
                format!("cannot reach CUDA add-on index: {err}"),
            ));
        }
    };
    *INDEX_CACHE.lock().unwrap_or_else(PoisonError::into_inner) =
        Some((Instant::now(), index.clone()));
    Ok(index)
}

/// Evaluates add-on availability, installed state, and download offer.
#[must_use]
pub fn get_cuda_addon_status(
    app_data_dir: &Path,
    app_version: &str,
    gpus: &[NvidiaGpu],
    driver_cuda: Option<(u32, u32)>,
    force_refresh: bool,
) -> CudaAddonStatus {
    let registered = REGISTERED.get().cloned().unwrap_or_default();
    let mut status = CudaAddonStatus {
        supported: PLATFORM.is_some(),
        gpus: gpus.to_vec(),
        driver_cuda: driver_cuda.map(|(maj, min)| format!("{maj}.{min}")),
        active: registered.source,
        installing: INSTALLING.load(Ordering::Acquire),
        ..Default::default()
    };
    if PLATFORM.is_none() {
        status.unavailable = Some(CudaAddonUnavailable::Platform);
        return status;
    }

    let root = addons_root(app_data_dir);
    let packages = installed_packages(&root);
    status.removal_pending = has_marked(&root);

    let engine = transcribe_cpp::version_commit();
    if let Some(module) = packages
        .iter()
        .find(|pkg| pkg.manifest.is_module_for(&engine))
    {
        status.installed_arch = module.manifest.compute_capability.clone();
        status.load_failed = registered.failed_dir.as_deref() == Some(module.dir.as_path());
        status.restart_required = !status.load_failed
            && registered.source != Some(CudaSource::Build)
            && registered.module_dir.as_deref() != Some(module.dir.as_path());
        return status;
    }
    if status.active.is_some() {
        return status;
    }
    if gpus.is_empty() {
        status.unavailable = Some(CudaAddonUnavailable::NoNvidiaGpu);
        return status;
    }

    let index = match fetch_index(app_version, force_refresh) {
        Ok(Some(idx)) => idx,
        Ok(None) => {
            status.unavailable = Some(CudaAddonUnavailable::NotPublished);
            return status;
        }
        Err(err) => {
            warn!("CUDA add-on lookup failed: {err}");
            status.unavailable = Some(CudaAddonUnavailable::LookupFailed);
            return status;
        }
    };
    if !same_commit(&index.engine_commit, &engine) {
        status.unavailable = Some(CudaAddonUnavailable::OtherBuild);
        return status;
    }
    let cuda_major = version_key(&index.cuda_version).and_then(|k| k.first().copied());
    if let (Some((driver_maj, _)), Some(needed_maj)) = (driver_cuda, cuda_major)
        && driver_maj < needed_maj
    {
        status.unavailable = Some(CudaAddonUnavailable::DriverTooOld);
        return status;
    }

    let available: Vec<u32> = index
        .modules
        .iter()
        .filter_map(|m| m.compute_capability.parse().ok())
        .collect();
    let mut sorted_gpus = gpus.to_vec();
    sorted_gpus.sort_by_key(|g| std::cmp::Reverse(g.sm));
    let Some((gpu_name, module)) = sorted_gpus.iter().find_map(|gpu| {
        let arch = pick_arch(&available, gpu.sm)?.to_string();
        let m = index
            .modules
            .iter()
            .find(|m| m.compute_capability == arch)?;
        Some((gpu.name.clone(), m.clone()))
    }) else {
        status.unavailable = Some(CudaAddonUnavailable::NoPackageForGpu);
        return status;
    };

    let has_runtime = runtime_for(&root, &index.cuda_version).is_some();
    let toolkit_runtime = cuda_major
        .and_then(detect_cuda_toolkit_dir)
        .and_then(|(_, ver)| ver);

    status.offer = Some(CudaAddonOffer {
        arch: module.compute_capability,
        gpu: gpu_name,
        module_mb: megabytes(module.size),
        runtime_mb: match (&index.runtime, has_runtime) {
            (Some(rt), false) => megabytes(rt.size),
            _ => 0,
        },
        toolkit_runtime,
        cuda_version: index.cuda_version,
    });
    status
}

/// Downloads, SHA-256 verifies, unpacks, and installs the CUDA module for
/// `arch` (plus runtime if missing) into `<app_data_dir>/gpu-backends/`.
pub fn install_cuda_addon(
    app_data_dir: &Path,
    app_version: &str,
    arch: &str,
    mut on_progress: impl FnMut(CudaAddonProgress),
) -> Result<()> {
    if INSTALLING.swap(true, Ordering::AcqRel) {
        return Err(FsError::new(
            "engine.cuda_addon_busy",
            "a CUDA add-on installation is already in progress",
        ));
    }
    struct SlotGuard;
    impl Drop for SlotGuard {
        fn drop(&mut self) {
            INSTALLING.store(false, Ordering::Release);
        }
    }
    let _guard = SlotGuard;

    let result = install_inner(app_data_dir, app_version, arch, &mut on_progress);
    match &result {
        Ok(()) => on_progress(CudaAddonProgress {
            phase: "done".to_owned(),
            part: "module".to_owned(),
            downloaded_bytes: 1,
            total_bytes: 1,
            message: None,
        }),
        Err(err) => on_progress(CudaAddonProgress {
            phase: "error".to_owned(),
            part: "module".to_owned(),
            downloaded_bytes: 0,
            total_bytes: 0,
            message: Some(err.to_string()),
        }),
    }
    result
}

fn install_inner(
    app_data_dir: &Path,
    app_version: &str,
    arch: &str,
    on_progress: &mut dyn FnMut(CudaAddonProgress),
) -> Result<()> {
    if PLATFORM.is_none() {
        return Err(FsError::new(
            "engine.cuda_addon_platform",
            "CUDA add-ons are not published for this platform",
        ));
    }
    let index = fetch_index(app_version, false)?.ok_or_else(|| {
        FsError::new(
            "engine.cuda_addon_not_published",
            "no CUDA add-on index is published for this version",
        )
    })?;
    let engine = transcribe_cpp::version_commit();
    if !same_commit(&index.engine_commit, &engine) {
        return Err(FsError::new(
            "engine.cuda_addon_commit_mismatch",
            format!(
                "published add-ons target engine {}, but this build runs {engine}",
                index.engine_commit
            ),
        ));
    }
    let module = index
        .modules
        .iter()
        .find(|m| m.compute_capability == arch)
        .cloned()
        .ok_or_else(|| {
            FsError::new(
                "engine.cuda_addon_missing_arch",
                format!("no CUDA add-on for sm_{arch} in this release"),
            )
        })?;

    let root = addons_root(app_data_dir);
    if runtime_for(&root, &index.cuda_version).is_none() {
        let runtime = index.runtime.clone().ok_or_else(|| {
            FsError::new(
                "engine.cuda_addon_no_runtime",
                "release index does not include a CUDA runtime package",
            )
        })?;
        let expect_ver = index.cuda_version.clone();
        install_package(
            &root,
            app_version,
            "runtime",
            &runtime,
            &format!("cuda-runtime-{}", index.cuda_version),
            |manifest| manifest.backend == BACKEND_RUNTIME && manifest.cuda_version == expect_ver,
            on_progress,
        )?;
    }

    let short = index.engine_commit.get(..8).unwrap_or(&index.engine_commit);
    let folder = format!("cuda-sm{arch}-{short}");
    install_package(
        &root,
        app_version,
        "module",
        &IndexAsset {
            asset: module.asset,
            size: module.size,
            sha256: module.sha256,
        },
        &folder,
        |manifest| {
            manifest.is_module_for(&engine) && manifest.compute_capability.as_deref() == Some(arch)
        },
        on_progress,
    )?;

    // Prune superseded unloaded modules.
    let keep = root.join(&folder);
    let loaded = REGISTERED.get().and_then(|r| r.module_dir.clone());
    for pkg in installed_packages(&root) {
        if pkg.manifest.backend == BACKEND_MODULE
            && pkg.dir != keep
            && Some(&pkg.dir) != loaded.as_ref()
        {
            let _ = std::fs::remove_dir_all(&pkg.dir);
        }
    }
    Ok(())
}

fn install_package(
    root: &Path,
    app_version: &str,
    part: &str,
    asset: &IndexAsset,
    folder: &str,
    accept: impl Fn(&PackageManifest) -> bool,
    on_progress: &mut dyn FnMut(CudaAddonProgress),
) -> Result<()> {
    if !is_plain_name(&asset.asset) {
        return Err(FsError::new(
            "engine.cuda_addon_bad_name",
            format!("refusing unsafe asset name {:?}", asset.asset),
        ));
    }
    let dest = root.join(folder);
    if dest.join(MANIFEST).is_file() {
        let marker = dest.join(REMOVE_MARKER);
        if marker.exists() {
            std::fs::remove_file(&marker).map_err(|err| {
                FsError::from_io(
                    "engine.cuda_addon_restore",
                    format!("cannot restore {}", dest.display()),
                    err,
                )
            })?;
        }
        return Ok(());
    }
    std::fs::create_dir_all(root).map_err(|err| {
        FsError::from_io(
            "engine.cuda_addon_mkdir",
            format!("cannot create {}", root.display()),
            err,
        )
    })?;

    let archive = root.join(format!("{folder}.zip{PARTIAL}"));
    let url = release_url(app_version, &asset.asset);
    let download_res =
        download_and_hash(&url, app_version, &archive, asset.size, part, on_progress);
    let actual_sha = match download_res {
        Ok(sha) => sha,
        Err(err) => {
            let _ = std::fs::remove_file(&archive);
            return Err(err);
        }
    };

    on_progress(CudaAddonProgress {
        phase: "verifying".to_owned(),
        part: part.to_owned(),
        downloaded_bytes: asset.size,
        total_bytes: asset.size,
        message: None,
    });

    let staging = root.join(format!("{folder}{PARTIAL}"));
    let verify_and_place = (|| -> Result<()> {
        if !actual_sha.eq_ignore_ascii_case(asset.sha256.trim()) {
            return Err(FsError::new(
                "engine.cuda_addon_checksum",
                format!(
                    "SHA-256 mismatch for {} (expected {}, got {actual_sha})",
                    asset.asset, asset.sha256
                ),
            ));
        }
        if staging.exists() {
            std::fs::remove_dir_all(&staging).map_err(|err| {
                FsError::from_io("engine.cuda_addon_clean", "cannot clear staging dir", err)
            })?;
        }
        unzip_flat(&archive, &staging)?;
        let manifest_text = std::fs::read_to_string(staging.join(MANIFEST)).map_err(|err| {
            FsError::from_io(
                "engine.cuda_addon_manifest",
                "package missing manifest.json",
                err,
            )
        })?;
        let manifest: PackageManifest = serde_json::from_str(&manifest_text).map_err(|err| {
            FsError::new(
                "engine.cuda_addon_manifest_parse",
                format!("unreadable package manifest: {err}"),
            )
        })?;
        if !accept(&manifest) {
            return Err(FsError::new(
                "engine.cuda_addon_mismatch",
                "downloaded package does not match this build's engine commit or architecture",
            ));
        }
        for (name, expected_sha) in &manifest.files {
            if !is_plain_name(name) {
                return Err(FsError::new(
                    "engine.cuda_addon_bad_name",
                    format!("refusing unsafe manifest file name {name:?}"),
                ));
            }
            let file_sha = sha256_file(&staging.join(name))?;
            if !file_sha.eq_ignore_ascii_case(expected_sha.trim()) {
                return Err(FsError::new(
                    "engine.cuda_addon_checksum",
                    format!("SHA-256 mismatch for extracted file {name}"),
                ));
            }
        }
        if dest.exists() {
            std::fs::remove_dir_all(&dest).map_err(|err| {
                FsError::from_io(
                    "engine.cuda_addon_replace",
                    format!("cannot replace {} (restart and retry)", dest.display()),
                    err,
                )
            })?;
        }
        std::fs::rename(&staging, &dest).map_err(|err| {
            FsError::from_io(
                "engine.cuda_addon_install",
                format!("cannot move package into {}", dest.display()),
                err,
            )
        })?;
        Ok(())
    })();

    let _ = std::fs::remove_file(&archive);
    if verify_and_place.is_err() && staging.exists() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    verify_and_place
}

fn download_and_hash(
    url: &str,
    app_version: &str,
    dest: &Path,
    expected_size: u64,
    part: &str,
    on_progress: &mut dyn FnMut(CudaAddonProgress),
) -> Result<String> {
    let agent = http_agent();
    let ua = user_agent(app_version);
    let mut resp = agent
        .get(url)
        .header("User-Agent", &ua)
        .call()
        .map_err(|err| {
            FsError::new(
                "engine.cuda_addon_download",
                format!("failed to download {url}: {err}"),
            )
        })?;
    let mut file = std::fs::File::create(dest).map_err(|err| {
        FsError::from_io(
            "engine.cuda_addon_file",
            format!("cannot create {}", dest.display()),
            err,
        )
    })?;
    let mut reader = resp.body_mut().as_reader();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now();
    loop {
        let n = reader.read(&mut buf).map_err(|err| {
            FsError::from_io(
                "engine.cuda_addon_stream",
                "error reading download stream",
                err,
            )
        })?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|err| {
            FsError::from_io(
                "engine.cuda_addon_write",
                "error writing download file",
                err,
            )
        })?;
        hasher.update(&buf[..n]);
        downloaded = downloaded.saturating_add(n as u64);
        if last_emit.elapsed() >= Duration::from_millis(150) {
            on_progress(CudaAddonProgress {
                phase: "downloading".to_owned(),
                part: part.to_owned(),
                downloaded_bytes: downloaded,
                total_bytes: expected_size.max(downloaded),
                message: None,
            });
            last_emit = Instant::now();
        }
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Computes lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).map_err(|err| {
        FsError::from_io(
            "engine.sha256_open",
            format!("cannot open {}", path.display()),
            err,
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let read = file.read(&mut buf).map_err(|err| {
            FsError::from_io(
                "engine.sha256_read",
                format!("cannot read {}", path.display()),
                err,
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Unpacks a zip archive into `dest`, stripping a single common top-level
/// directory and silently skipping any path-traversal entry (`..` or rooted).
pub fn unzip_flat(zip_path: &Path, dest: &Path) -> Result<()> {
    let file = std::fs::File::open(zip_path).map_err(|err| {
        FsError::from_io(
            "engine.unzip_open",
            format!("cannot open {}", zip_path.display()),
            err,
        )
    })?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|err| FsError::new("engine.unzip_archive", format!("bad zip archive: {err}")))?;

    let mut prefixes: HashMap<String, usize> = HashMap::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|err| {
            FsError::new(
                "engine.unzip_entry",
                format!("cannot read zip entry: {err}"),
            )
        })?;
        // zip 9.x: `name()` is fallible.
        let name = entry
            .name()
            .map_err(|err| {
                FsError::new(
                    "engine.unzip_name",
                    format!("undecodable zip entry name: {err}"),
                )
            })?
            .replace('\\', "/");
        if name.contains('/') {
            let first = name.split('/').next().unwrap_or("").to_owned();
            *prefixes.entry(first).or_default() += 1;
        } else {
            *prefixes.entry(String::new()).or_default() += 1;
        }
    }
    let strip = (prefixes.len() == 1)
        .then(|| prefixes.keys().next().cloned())
        .flatten()
        .filter(|p| !p.is_empty());

    std::fs::create_dir_all(dest).map_err(|err| {
        FsError::from_io(
            "engine.unzip_mkdir",
            format!("cannot create {}", dest.display()),
            err,
        )
    })?;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|err| {
            FsError::new(
                "engine.unzip_entry",
                format!("cannot read zip entry: {err}"),
            )
        })?;
        let raw = entry
            .name()
            .map_err(|err| {
                FsError::new(
                    "engine.unzip_name",
                    format!("undecodable zip entry name: {err}"),
                )
            })?
            .replace('\\', "/");
        let rel = match &strip {
            Some(prefix) => raw
                .strip_prefix(&format!("{prefix}/"))
                .unwrap_or(&raw)
                .to_owned(),
            None => raw,
        };
        if rel.is_empty() || rel.ends_with('/') {
            continue;
        }
        let rel_path = Path::new(&rel);
        let safe = rel_path
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
        if !safe {
            warn!("Skipping unsafe zip entry {rel:?}");
            continue;
        }
        let out_path = dest.join(rel_path);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                FsError::from_io("engine.unzip_mkdir", "cannot create parent directory", err)
            })?;
        }
        let mut out_file = std::fs::File::create(&out_path).map_err(|err| {
            FsError::from_io(
                "engine.unzip_create",
                format!("cannot create {}", out_path.display()),
                err,
            )
        })?;
        std::io::copy(&mut entry, &mut out_file).map_err(|err| {
            FsError::from_io(
                "engine.unzip_copy",
                format!("cannot extract {}", out_path.display()),
                err,
            )
        })?;
    }
    Ok(())
}

/// Removes all installed add-ons. Directories currently loaded in this process
/// are marked with `.remove` for cleanup on the next start; returns `true` when
/// any removal is deferred until restart.
pub fn remove_cuda_addons(app_data_dir: &Path) -> Result<bool> {
    if INSTALLING.load(Ordering::Acquire) {
        return Err(FsError::new(
            "engine.cuda_addon_busy",
            "cannot remove add-ons while an install is running",
        ));
    }
    let root = addons_root(app_data_dir);
    if !root.is_dir() {
        return Ok(false);
    }
    let registered = REGISTERED.get().cloned().unwrap_or_default();
    let loaded = [registered.module_dir, registered.runtime_dir];
    let mut pending = false;
    let entries = std::fs::read_dir(&root).map_err(|err| {
        FsError::from_io("engine.cuda_addon_readdir", "cannot scan gpu-backends", err)
    })?;
    for dir in entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
        let in_use = loaded.iter().flatten().any(|p| *p == dir);
        if !in_use && std::fs::remove_dir_all(&dir).is_ok() {
            continue;
        }
        std::fs::write(dir.join(REMOVE_MARKER), b"").map_err(|err| {
            FsError::from_io(
                "engine.cuda_addon_mark",
                format!("cannot mark {} for removal", dir.display()),
                err,
            )
        })?;
        pending = true;
    }
    Ok(pending)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_arch_selects_exact_then_same_major_then_ptx() {
        assert_eq!(pick_arch(SUPPORTED_CUDA_ARCHES, 86), Some(86));
        assert_eq!(pick_arch(SUPPORTED_CUDA_ARCHES, 120), Some(120));
        assert_eq!(pick_arch(&[75, 86, 120], 89), Some(86));
        assert_eq!(pick_arch(&[75, 86, 89], 120), Some(89));
        assert_eq!(pick_arch(SUPPORTED_CUDA_ARCHES, 61), None);
    }

    #[test]
    fn same_commit_and_version_key_work() {
        let full = "3cac337ff0b8920628d44733d11ad71cd08e7384";
        assert!(same_commit(full, "3cac337f"));
        assert!(same_commit("3CAC337F", full));
        assert!(!same_commit(full, "deadbeef"));
        assert!(!same_commit(full, "3cac"));

        assert!(version_key("13.10").unwrap() > version_key("13.3.1").unwrap());
        assert_eq!(version_key("13.3.1"), Some(vec![13, 3, 1]));
        assert_eq!(version_key("13.x"), None);
    }

    #[test]
    fn is_plain_name_rejects_traversal() {
        assert!(is_plain_name("cublasLt64_13.dll"));
        assert!(!is_plain_name("../evil.dll"));
        assert!(!is_plain_name("sub/dir.dll"));
        assert!(!is_plain_name(".."));
        assert!(!is_plain_name(""));
    }

    #[test]
    fn unzip_flat_strips_top_dir_and_blocks_traversal() {
        let tmp = std::env::temp_dir().join(format!("fs-engine-unzip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let archive = tmp.join("pkg.zip");
        {
            let file = std::fs::File::create(&archive).unwrap();
            let mut w = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            w.start_file("pkg/manifest.json", opts).unwrap();
            w.write_all(br#"{"backend":"cuda"}"#).unwrap();
            w.start_file("pkg/../escape.txt", opts).unwrap();
            w.write_all(b"bad").unwrap();
            w.finish().unwrap();
        }
        let dest = tmp.join("out");
        unzip_flat(&archive, &dest).unwrap();
        assert_eq!(
            std::fs::read_to_string(dest.join("manifest.json")).unwrap(),
            r#"{"backend":"cuda"}"#
        );
        assert!(!tmp.join("escape.txt").exists());
        assert!(!dest.join("escape.txt").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
