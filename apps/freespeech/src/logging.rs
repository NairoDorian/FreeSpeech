//! Where log lines go: stderr, a durable log file under `paths.logs`, and an
//! in-memory ring feeding both the F12 Log Console and crash dumps.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use fs_core::{FlightRecorder, redact_secrets};
use log::{LevelFilter, Log, Metadata, Record};

struct Logger {
    ring: Arc<FlightRecorder>,
}

/// Other crates are only heard when something is wrong; the graphics stack
/// alone writes hundreds of lines at startup.
fn is_ours(target: &str) -> bool {
    target.starts_with("fs_") || target.starts_with(fs_core::identity::SLUG)
}

static CRASH_LOG: OnceLock<PathBuf> = OnceLock::new();
static FLIGHT_RING: OnceLock<Arc<FlightRecorder>> = OnceLock::new();
static LOG_FILE: OnceLock<Mutex<File>> = OnceLock::new();

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        is_ours(metadata.target()) || metadata.level() <= LevelFilter::Warn
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let raw = format!(
            "{:<5} {}: {}",
            record.level(),
            record.target(),
            record.args()
        );
        let line = redact_secrets(&raw);
        self.ring.push(record.level(), &line);
        if let Some(file) = LOG_FILE.get()
            && let Ok(mut guard) = file.lock()
        {
            let _ = writeln!(guard, "{line}");
        }
        // Not `eprintln!`, which panics when the reader of a pipe went away.
        let _ = writeln!(std::io::stderr(), "{line}");
    }

    fn flush(&self) {
        if let Some(file) = LOG_FILE.get()
            && let Ok(mut guard) = file.lock()
        {
            let _ = guard.flush();
        }
    }
}

/// Installs the logger and the panic hook. Call once.
pub fn init(debug: bool) {
    let ring = Arc::new(FlightRecorder::new());
    let _ = FLIGHT_RING.set(Arc::clone(&ring));
    let logger = Logger {
        ring: Arc::clone(&ring),
    };
    if log::set_boxed_logger(Box::new(logger)).is_ok() {
        log::set_max_level(if debug {
            LevelFilter::Debug
        } else {
            LevelFilter::Info
        });
    }
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        log::error!("{panic}");
        if let Some(path) = CRASH_LOG.get() {
            let _ = std::fs::write(path, ring.snapshot());
        }
        previous(panic);
    }));
}

/// Opens the durable log file under `paths.logs` (append mode).
pub fn set_log_file(path: PathBuf) {
    if let Some(folder) = path.parent()
        && let Err(e) = std::fs::create_dir_all(folder)
    {
        log::warn!("No folder for the log file: {e}");
        return;
    }
    match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(file) => {
            let _ = LOG_FILE.set(Mutex::new(file));
        }
        Err(e) => log::warn!("Could not open log file {}: {e}", path.display()),
    }
}

/// Where a panic leaves the last log lines.
pub fn set_crash_log(path: PathBuf) {
    if let Some(folder) = path.parent()
        && let Err(e) = std::fs::create_dir_all(folder)
    {
        log::warn!("No folder for the crash log: {e}");
    }
    let _ = CRASH_LOG.set(path);
}

/// Returns recent redacted log lines from the in-memory flight recorder for the F12 Log Console.
pub fn flight_snapshot() -> String {
    FLIGHT_RING
        .get()
        .map(|ring| ring.snapshot())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use log::Level;

    use super::*;

    #[test]
    fn our_lines_pass_and_foreign_ones_only_as_warnings() {
        let logger = Logger {
            ring: Arc::new(FlightRecorder::new()),
        };
        let enabled = |target: &str, level: Level| {
            logger.enabled(&Metadata::builder().target(target).level(level).build())
        };
        assert!(enabled("fs_audio::recorder", Level::Debug));
        assert!(enabled("wgpu_core", Level::Warn));
        assert!(!enabled("wgpu_core", Level::Info));
    }

    #[test]
    fn a_logged_line_reaches_the_ring() {
        let ring = Arc::new(FlightRecorder::new());
        let logger = Logger {
            ring: Arc::clone(&ring),
        };
        logger.log(
            &Record::builder()
                .target("fs_test")
                .level(Level::Info)
                .args(format_args!("hello"))
                .build(),
        );
        assert!(ring.snapshot().contains("fs_test: hello"));
    }
}
