//! Headless command-line front end. No window and no GPUI: device and model
//! listing, file transcription, the dictation daemon, the crash-isolated engine
//! worker, the MCP bridge, benchmarks and Recall export.
//!
//! Standard output carries results only (`mcp` and `engine-worker` speak a
//! protocol on it); logs and prompts go to standard error.

#![forbid(unsafe_code)]

mod bench;
mod commands;
mod daemon;
mod engine_adapter;
mod recall_export;

use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{ArgAction, CommandFactory as _, Parser, Subcommand};
use fs_core::{FsError, identity, redact_secrets, sanitize_control_bytes};
use log::LevelFilter;

use crate::bench::BenchRequest;
use crate::commands::TranscribeRequest;
use crate::recall_export::ExportRequest;

#[derive(Parser, Debug)]
#[command(
    about = "Headless dictation, transcription and model tools.",
    long_about = None,
    disable_version_flag = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Same as `devices`.
    #[arg(long)]
    list_devices: bool,
    /// Same as `models`.
    #[arg(long)]
    list_models: bool,
    /// Same as `transcribe <PATH>`.
    #[arg(short = 'f', long, value_name = "PATH")]
    transcribe_file: Option<PathBuf>,
    /// Same as `daemon`.
    #[arg(long)]
    daemon: bool,
    /// Same as `engine-worker`.
    #[arg(long)]
    engine_worker: bool,
    /// Same as `version`.
    #[arg(short = 'V', long)]
    version: bool,

    /// Print JSON (devices, models, transcribe, bench, recall-export, version).
    #[arg(long, global = true)]
    json: bool,
    /// Model to use instead of the selected one (transcribe, bench, daemon).
    #[arg(long, global = true, value_name = "ID")]
    model: Option<String>,
    /// Spoken language code, or `auto` (transcribe, bench, daemon).
    #[arg(long, global = true, value_name = "CODE")]
    language: Option<String>,
    /// Only list installed models (models).
    #[arg(long, global = true)]
    installed: bool,
    /// More log output on standard error; repeat for trace.
    #[arg(short, long, global = true, action = ArgAction::Count)]
    verbose: u8,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List compute devices and microphones.
    Devices,
    /// List catalog models and where they are installed.
    Models,
    /// Transcribe a WAV file.
    Transcribe { path: PathBuf },
    /// Run headless dictation with global hotkeys until interrupted.
    Daemon,
    /// Serve inference over binary frames on stdin/stdout (spawned by a host).
    EngineWorker,
    /// Serve the Model Context Protocol on stdin/stdout.
    Mcp,
    /// Measure transcription latency on a WAV file.
    Bench {
        path: PathBuf,
        /// Measured runs, after one discarded warm-up run.
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..=1000))]
        runs: u32,
    },
    /// Export the Recall vault as plain Markdown.
    RecallExport {
        /// Folder to write into.
        #[arg(long, value_name = "DIR")]
        output: PathBuf,
        /// Decrypt an encrypted vault. The passphrase is read from the
        /// environment or asked for on the terminal.
        #[arg(long)]
        decrypt: bool,
        /// Vault folder instead of the configured one.
        #[arg(long, value_name = "DIR")]
        vault: Option<PathBuf>,
    },
    /// Print build information.
    Version,
}

/// A validated invocation.
#[derive(Debug, PartialEq, Eq)]
enum Action {
    Devices {
        json: bool,
    },
    Models {
        installed: bool,
        json: bool,
    },
    Transcribe(TranscribeRequest),
    Daemon {
        model: Option<String>,
        language: Option<String>,
    },
    EngineWorker,
    Mcp,
    Bench(BenchRequest),
    RecallExport(ExportRequest),
    Version {
        json: bool,
    },
}

impl Cli {
    /// Folds the flag shortcuts into subcommands and refuses options that the
    /// chosen command would silently ignore.
    fn into_action(self) -> Result<Action, String> {
        let mut shortcuts: Vec<(&str, Command)> = Vec::new();
        if self.list_devices {
            shortcuts.push(("--list-devices", Command::Devices));
        }
        if self.list_models {
            shortcuts.push(("--list-models", Command::Models));
        }
        if let Some(path) = self.transcribe_file {
            shortcuts.push(("--transcribe-file", Command::Transcribe { path }));
        }
        if self.daemon {
            shortcuts.push(("--daemon", Command::Daemon));
        }
        if self.engine_worker {
            shortcuts.push(("--engine-worker", Command::EngineWorker));
        }
        if self.version {
            shortcuts.push(("--version", Command::Version));
        }

        let flags: Vec<&str> = shortcuts.iter().map(|(flag, _)| *flag).collect();
        if flags.len() > 1 {
            return Err(format!("{} cannot be combined", flags.join(" and ")));
        }
        let command = match (self.command, shortcuts.pop()) {
            (Some(command), None) => command,
            (None, Some((_, command))) => command,
            (Some(_), Some((flag, _))) => {
                return Err(format!("{flag} cannot be combined with a subcommand"));
            }
            (None, None) => return Err("no command given; see --help".to_owned()),
        };

        let prints_json = matches!(
            command,
            Command::Devices
                | Command::Models
                | Command::Transcribe { .. }
                | Command::Bench { .. }
                | Command::RecallExport { .. }
                | Command::Version
        );
        let loads_model = matches!(
            command,
            Command::Transcribe { .. } | Command::Bench { .. } | Command::Daemon
        );
        let lists_models = matches!(command, Command::Models);
        for (given, allowed, option) in [
            (self.json, prints_json, "--json"),
            (self.model.is_some(), loads_model, "--model"),
            (self.language.is_some(), loads_model, "--language"),
            (self.installed, lists_models, "--installed"),
        ] {
            if given && !allowed {
                return Err(format!("{option} does not apply to this command"));
            }
        }

        let (json, model, language) = (self.json, self.model, self.language);
        Ok(match command {
            Command::Devices => Action::Devices { json },
            Command::Models => Action::Models {
                installed: self.installed,
                json,
            },
            Command::Transcribe { path } => Action::Transcribe(TranscribeRequest {
                path,
                model,
                language,
                json,
            }),
            Command::Daemon => Action::Daemon { model, language },
            Command::EngineWorker => Action::EngineWorker,
            Command::Mcp => Action::Mcp,
            Command::Bench { path, runs } => Action::Bench(BenchRequest {
                path,
                model,
                language,
                runs,
                json,
            }),
            Command::RecallExport {
                output,
                decrypt,
                vault,
            } => Action::RecallExport(ExportRequest {
                output,
                decrypt,
                vault,
                json,
            }),
            Command::Version => Action::Version { json },
        })
    }
}

struct StderrLogger;

static LOGGER: StderrLogger = StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        let redacted = redact_secrets(&message);
        let _ = writeln!(
            io::stderr().lock(),
            "[{}] {}: {}",
            record.level(),
            record.target(),
            sanitize_control_bytes(&redacted)
        );
    }

    fn flush(&self) {}
}

/// `-v` wins over the `LOG` environment variable, which wins over the default.
fn log_level(verbose: u8, env: Option<&str>, daemon: bool) -> LevelFilter {
    match verbose {
        0 => env
            .and_then(|value| value.parse().ok())
            .unwrap_or(if daemon {
                LevelFilter::Info
            } else {
                LevelFilter::Warn
            }),
        1 => LevelFilter::Debug,
        _ => LevelFilter::Trace,
    }
}

fn init_logger(verbose: u8, daemon: bool) {
    let env = std::env::var(identity::env_var("LOG")).ok();
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log_level(verbose, env.as_deref(), daemon));
    }
}

fn run(action: Action) -> anyhow::Result<()> {
    match action {
        Action::Devices { json } => commands::devices(json),
        Action::Models { installed, json } => commands::models(installed, json),
        Action::Transcribe(request) => commands::transcribe(&request),
        Action::Daemon { model, language } => daemon::run(daemon::Options { model, language }),
        Action::EngineWorker => commands::engine_worker(),
        Action::Mcp => commands::mcp(),
        Action::Bench(request) => bench::run(&request),
        Action::RecallExport(request) => recall_export::run(&request),
        Action::Version { json } => commands::version(json),
    }
}

fn report(error: &anyhow::Error) {
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "error: {error:#}");
    let remedy = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<FsError>().and_then(FsError::remedy));
    if let Some(remedy) = remedy {
        let _ = writeln!(stderr, "hint: {remedy}");
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let verbose = cli.verbose;
    let action = match cli.into_action() {
        Ok(action) => action,
        Err(message) => Cli::command()
            .error(ErrorKind::ArgumentConflict, message)
            .exit(),
    };
    init_logger(verbose, matches!(action, Action::Daemon { .. }));
    let qos = fs_platform::cpu_qos::prefer_p_cores_for_current_process();
    log::debug!("CPU QoS: {qos:?}");
    match run(action) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            report(&error);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Action, String> {
        Cli::try_parse_from(std::iter::once("cli").chain(args.iter().copied()))
            .map_err(|error| error.to_string())?
            .into_action()
    }

    fn action(args: &[&str]) -> Action {
        parse(args).unwrap_or_else(|error| panic!("{args:?}: {error}"))
    }

    #[test]
    fn the_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn every_shortcut_equals_its_subcommand() {
        let pairs: [(&[&str], &[&str]); 7] = [
            (&["--list-devices"], &["devices"]),
            (&["--list-models"], &["models"]),
            (&["--transcribe-file", "a.wav"], &["transcribe", "a.wav"]),
            (&["-f", "a.wav"], &["transcribe", "a.wav"]),
            (&["--daemon"], &["daemon"]),
            (&["--engine-worker"], &["engine-worker"]),
            (&["--version"], &["version"]),
        ];
        for (flag, subcommand) in pairs {
            assert_eq!(action(flag), action(subcommand), "{flag:?}");
        }
        assert_eq!(action(&["-V"]), Action::Version { json: false });
        assert_eq!(action(&["mcp"]), Action::Mcp);
    }

    #[test]
    fn options_reach_their_command_in_either_position() {
        assert_eq!(
            action(&["--json", "devices"]),
            Action::Devices { json: true }
        );
        assert_eq!(
            action(&["devices", "--json"]),
            Action::Devices { json: true }
        );
        assert_eq!(
            action(&["models", "--installed", "--json"]),
            Action::Models {
                installed: true,
                json: true
            }
        );
        assert_eq!(
            action(&["--list-models", "--installed"]),
            Action::Models {
                installed: true,
                json: false
            }
        );
        assert_eq!(
            action(&[
                "transcribe",
                "a.wav",
                "--model",
                "m",
                "--language",
                "fr",
                "--json"
            ]),
            Action::Transcribe(TranscribeRequest {
                path: "a.wav".into(),
                model: Some("m".to_owned()),
                language: Some("fr".to_owned()),
                json: true,
            })
        );
        assert_eq!(
            action(&["--model", "m", "-f", "a.wav"]),
            Action::Transcribe(TranscribeRequest {
                path: "a.wav".into(),
                model: Some("m".to_owned()),
                language: None,
                json: false,
            })
        );
        assert_eq!(
            action(&["daemon", "--model", "m", "--language", "de"]),
            Action::Daemon {
                model: Some("m".to_owned()),
                language: Some("de".to_owned()),
            }
        );
        assert_eq!(
            action(&["version", "--json"]),
            Action::Version { json: true }
        );
    }

    #[test]
    fn bench_and_export_have_their_own_options() {
        assert_eq!(
            action(&["bench", "a.wav"]),
            Action::Bench(BenchRequest {
                path: "a.wav".into(),
                model: None,
                language: None,
                runs: 3,
                json: false,
            })
        );
        assert_eq!(
            action(&["bench", "a.wav", "--runs", "7", "--model", "m", "--json"]),
            Action::Bench(BenchRequest {
                path: "a.wav".into(),
                model: Some("m".to_owned()),
                language: None,
                runs: 7,
                json: true,
            })
        );
        assert!(parse(&["bench", "a.wav", "--runs", "0"]).is_err());
        assert_eq!(
            action(&["recall-export", "--output", "out"]),
            Action::RecallExport(ExportRequest {
                output: "out".into(),
                decrypt: false,
                vault: None,
                json: false,
            })
        );
        assert_eq!(
            action(&[
                "recall-export",
                "--output",
                "out",
                "--decrypt",
                "--vault",
                "v",
                "--json"
            ]),
            Action::RecallExport(ExportRequest {
                output: "out".into(),
                decrypt: true,
                vault: Some("v".into()),
                json: true,
            })
        );
        assert!(parse(&["recall-export"]).is_err());
    }

    #[test]
    fn conflicts_and_ignored_options_are_refused() {
        for args in [
            &[][..],
            &["--list-devices", "--list-models"],
            &["--daemon", "devices"],
            &["devices", "--model", "m"],
            &["models", "--language", "fr"],
            &["devices", "--installed"],
            &["mcp", "--json"],
            &["--engine-worker", "--json"],
            &["--json"],
        ] {
            assert!(parse(args).is_err(), "{args:?} should be refused");
        }
    }

    #[test]
    fn verbosity_beats_the_environment_which_beats_the_default() {
        assert_eq!(log_level(0, None, false), LevelFilter::Warn);
        assert_eq!(log_level(0, None, true), LevelFilter::Info);
        assert_eq!(log_level(0, Some("debug"), false), LevelFilter::Debug);
        assert_eq!(log_level(0, Some("nonsense"), true), LevelFilter::Info);
        assert_eq!(log_level(1, Some("error"), false), LevelFilter::Debug);
        assert_eq!(log_level(2, None, false), LevelFilter::Trace);
    }
}
