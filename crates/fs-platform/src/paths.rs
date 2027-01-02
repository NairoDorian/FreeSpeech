//! Where FreeSpeech keeps its files, resolved the way the Tauri 3 releases resolved them, so an
//! existing profile is found without a migration.
//!
//! | Directory   | Windows                       | macOS                                | Linux                  |
//! | ----------- | ----------------------------- | ------------------------------------ | ---------------------- |
//! | data        | `%APPDATA%\<id>` (Roaming)    | `~/Library/Application Support/<id>` | `$XDG_DATA_HOME/<id>`  |
//! | config      | `%APPDATA%\<id>` (Roaming)    | `~/Library/Application Support/<id>` | `$XDG_CONFIG_HOME/<id>`|
//! | local data  | `%LOCALAPPDATA%\<id>`         | `~/Library/Application Support/<id>` | `$XDG_DATA_HOME/<id>`  |
//! | logs        | `%LOCALAPPDATA%\<id>\logs`    | `~/Library/Logs/<id>`                | `$XDG_DATA_HOME/<id>/logs` |
//! | cache       | `%LOCALAPPDATA%\<id>\cache`   | `~/Library/Caches/<id>`              | `$XDG_CACHE_HOME/<id>` |
//!
//! The Windows cache directory is the one deliberate difference: Tauri's `app_cache_dir()` is
//! `%LOCALAPPDATA%\<id>` itself, which also holds `logs`. The app never stored anything of its own
//! there, and a `cache` subfolder can be emptied without deleting the logs.
//!
//! Portable installs (a `portable` marker beside the executable) keep everything in `Data/` next to
//! it, as before. Nothing here creates a directory or changes the process environment.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context as _, Result};
use fs_core::identity::{IDENTIFIER, LEGACY_PORTABLE_MARKERS, PORTABLE_MARKER};

/// Operating system family whose directory conventions apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
enum Os {
    Windows,
    MacOs,
    Linux,
}

impl Os {
    const CURRENT: Self = if cfg!(windows) {
        Self::Windows
    } else if cfg!(target_os = "macos") {
        Self::MacOs
    } else {
        Self::Linux
    };
}

/// The per-user base directories everything else derives from.
#[derive(Clone, Debug)]
struct BaseDirs {
    home: PathBuf,
    data: PathBuf,
    data_local: PathBuf,
    config: PathBuf,
    cache: PathBuf,
}

impl BaseDirs {
    fn from_system() -> Result<Self> {
        Ok(Self {
            home: dirs::home_dir().context("no home directory for this user")?,
            data: dirs::data_dir().context("no data directory for this user")?,
            data_local: dirs::data_local_dir().context("no local data directory for this user")?,
            config: dirs::config_dir().context("no config directory for this user")?,
            cache: dirs::cache_dir().context("no cache directory for this user")?,
        })
    }
}

/// Every directory and file location the application uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppPaths {
    /// Settings, history, models and recordings.
    pub data: PathBuf,
    /// Machine-local data that must not follow a roaming profile.
    pub local_data: PathBuf,
    pub config: PathBuf,
    pub cache: PathBuf,
    pub logs: PathBuf,
}

impl AppPaths {
    /// Resolves the paths of this process: the portable `Data/` folder when there is one, the
    /// per-user directories otherwise.
    pub fn resolve() -> Result<Self> {
        match portable_data_dir() {
            Some(data_dir) => Ok(Self::portable(data_dir)),
            None => Ok(Self::installed(Os::CURRENT, &BaseDirs::from_system()?)),
        }
    }

    fn installed(os: Os, base: &BaseDirs) -> Self {
        let local_data = base.data_local.join(IDENTIFIER);
        let (cache, logs) = match os {
            Os::Windows => (local_data.join("cache"), local_data.join("logs")),
            Os::MacOs => (
                base.cache.join(IDENTIFIER),
                base.home.join("Library").join("Logs").join(IDENTIFIER),
            ),
            Os::Linux => (base.cache.join(IDENTIFIER), local_data.join("logs")),
        };
        Self {
            data: base.data.join(IDENTIFIER),
            local_data,
            config: base.config.join(IDENTIFIER),
            cache,
            logs,
        }
    }

    /// Everything inside the portable `Data/` folder.
    #[must_use]
    pub fn portable(data_dir: &Path) -> Self {
        Self {
            data: data_dir.to_path_buf(),
            local_data: data_dir.to_path_buf(),
            config: data_dir.to_path_buf(),
            cache: data_dir.join("cache"),
            logs: data_dir.join("logs"),
        }
    }

    /// Hand-editable settings file.
    #[must_use]
    pub fn settings_toml(&self) -> PathBuf {
        self.config.join("settings.toml")
    }

    /// Settings store of the Tauri releases, read once by the importer.
    #[must_use]
    pub fn legacy_settings_json(&self) -> PathBuf {
        self.data.join("settings_store.json")
    }

    #[must_use]
    pub fn history_db(&self) -> PathBuf {
        self.data.join("history.db")
    }

    #[must_use]
    pub fn models(&self) -> PathBuf {
        self.data.join("models")
    }

    #[must_use]
    pub fn recordings(&self) -> PathBuf {
        self.data.join("recordings")
    }

    /// Default Recall vault; the user can point the vault elsewhere.
    #[must_use]
    pub fn recall(&self) -> PathBuf {
        self.data.join("recall")
    }

    #[must_use]
    pub fn hooks(&self) -> PathBuf {
        self.data.join("hooks")
    }

    /// File announcing the `fs-door` loopback endpoint to local clients. It names a port of this
    /// machine, so it lives in the local directory and never in a roaming profile.
    #[must_use]
    pub fn door_discovery(&self) -> PathBuf {
        self.local_data.join("door.json")
    }
}

/// The portable `Data/` directory, or `None` for a normal install. Looked up once per process.
#[must_use]
pub fn portable_data_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let exe = std::env::current_exe().ok()?;
        find_portable_data_dir(exe.parent()?)
    })
    .as_deref()
}

/// A marker naming this app (or a former name of it) makes the install portable. So does any other
/// marker beside an existing `Data/` folder: v0.8.0 wrote an empty one.
fn find_portable_data_dir(exe_dir: &Path) -> Option<PathBuf> {
    let marker = exe_dir.join("portable");
    let data_dir = exe_dir.join("Data");
    let contents = std::fs::read_to_string(&marker).ok()?;
    let named = std::iter::once(PORTABLE_MARKER)
        .chain(LEGACY_PORTABLE_MARKERS.iter().copied())
        .any(|name| contents.trim().starts_with(name));
    (named || data_dir.is_dir()).then_some(data_dir)
}

pub fn app_data_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.data)
}

pub fn app_local_data_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.local_data)
}

pub fn app_config_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.config)
}

pub fn app_cache_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.cache)
}

pub fn app_log_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.logs)
}

pub fn settings_toml_path() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.settings_toml())
}

pub fn legacy_settings_json_path() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.legacy_settings_json())
}

pub fn history_db_path() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.history_db())
}

pub fn models_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.models())
}

pub fn recordings_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.recordings())
}

pub fn recall_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.recall())
}

pub fn hooks_dir() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.hooks())
}

pub fn door_discovery_path() -> Result<PathBuf> {
    Ok(AppPaths::resolve()?.door_discovery())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn windows_base() -> BaseDirs {
        let home = PathBuf::from("C:/Users/someone");
        let local = home.join("AppData/Local");
        BaseDirs {
            data: home.join("AppData/Roaming"),
            config: home.join("AppData/Roaming"),
            cache: local.clone(),
            data_local: local,
            home,
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fs-paths-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch directory");
        dir
    }

    #[test]
    fn windows_keeps_data_roaming_and_logs_local() {
        let base = windows_base();
        let paths = AppPaths::installed(Os::Windows, &base);
        let roaming = base.data.join(IDENTIFIER);
        let local = base.data_local.join(IDENTIFIER);

        assert_eq!(paths.data, roaming);
        assert_eq!(paths.config, roaming);
        assert_eq!(paths.local_data, local);
        assert_eq!(paths.logs, local.join("logs"));
        assert_eq!(paths.cache, local.join("cache"));
        assert_ne!(paths.data, paths.local_data);
    }

    #[test]
    fn macos_uses_the_library_folders() {
        let home = PathBuf::from("/Users/someone");
        let support = home.join("Library/Application Support");
        let base = BaseDirs {
            data: support.clone(),
            data_local: support.clone(),
            config: support.clone(),
            cache: home.join("Library/Caches"),
            home: home.clone(),
        };
        let paths = AppPaths::installed(Os::MacOs, &base);

        assert_eq!(paths.data, support.join(IDENTIFIER));
        assert_eq!(paths.config, paths.data);
        assert_eq!(paths.logs, home.join("Library/Logs").join(IDENTIFIER));
        assert_eq!(paths.cache, home.join("Library/Caches").join(IDENTIFIER));
    }

    #[test]
    fn linux_follows_the_xdg_directories() {
        let home = PathBuf::from("/home/someone");
        let share = home.join(".local/share");
        let base = BaseDirs {
            data: share.clone(),
            data_local: share.clone(),
            config: home.join(".config"),
            cache: home.join(".cache"),
            home: home.clone(),
        };
        let paths = AppPaths::installed(Os::Linux, &base);

        assert_eq!(paths.data, share.join(IDENTIFIER));
        assert_eq!(paths.config, home.join(".config").join(IDENTIFIER));
        assert_eq!(paths.cache, home.join(".cache").join(IDENTIFIER));
        assert_eq!(paths.logs, share.join(IDENTIFIER).join("logs"));
    }

    #[test]
    fn files_sit_where_the_tauri_releases_left_them() {
        let paths = AppPaths::installed(Os::Windows, &windows_base());
        assert_eq!(
            paths.legacy_settings_json(),
            paths.data.join("settings_store.json")
        );
        assert_eq!(paths.history_db(), paths.data.join("history.db"));
        assert_eq!(paths.models(), paths.data.join("models"));
        assert_eq!(paths.recordings(), paths.data.join("recordings"));
        assert_eq!(paths.recall(), paths.data.join("recall"));
        assert_eq!(paths.hooks(), paths.data.join("hooks"));
        assert_eq!(paths.settings_toml(), paths.config.join("settings.toml"));
        assert!(paths.door_discovery().starts_with(&paths.local_data));
    }

    #[test]
    fn a_portable_install_stays_inside_its_data_folder() {
        let data = PathBuf::from("D:/FreeSpeech/Data");
        let paths = AppPaths::portable(&data);
        for path in [
            &paths.data,
            &paths.local_data,
            &paths.config,
            &paths.cache,
            &paths.logs,
        ] {
            assert!(path.starts_with(&data), "{}", path.display());
        }
        assert_eq!(paths.logs, data.join("logs"));
    }

    #[test]
    fn portable_markers_are_recognised() {
        let dir = scratch("marker");
        assert_eq!(find_portable_data_dir(&dir), None, "no marker");

        std::fs::write(dir.join("portable"), "some other content").expect("write marker");
        assert_eq!(find_portable_data_dir(&dir), None, "unrelated marker");

        for marker in std::iter::once(&PORTABLE_MARKER).chain(LEGACY_PORTABLE_MARKERS) {
            std::fs::write(dir.join("portable"), format!("{marker}\n")).expect("write marker");
            assert_eq!(find_portable_data_dir(&dir), Some(dir.join("Data")));
        }

        std::fs::write(dir.join("portable"), "").expect("write marker");
        assert_eq!(find_portable_data_dir(&dir), None, "empty marker alone");
        std::fs::create_dir(dir.join("Data")).expect("create Data");
        assert_eq!(find_portable_data_dir(&dir), Some(dir.join("Data")));

        std::fs::remove_dir_all(dir).expect("remove scratch directory");
    }

    #[cfg(windows)]
    #[test]
    fn the_real_windows_profile_matches_the_environment() {
        let base = BaseDirs::from_system().expect("known folders");
        let paths = AppPaths::installed(Os::CURRENT, &base);
        let roaming = std::env::var_os("APPDATA").expect("APPDATA");
        let local = std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA");
        assert_eq!(paths.data, Path::new(&roaming).join(IDENTIFIER));
        assert_eq!(paths.logs, Path::new(&local).join(IDENTIFIER).join("logs"));
    }
}
