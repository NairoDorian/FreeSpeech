//! `cargo xtask` — pure-Rust repository automation for FreeSpeech.

#![forbid(unsafe_code)]

mod brief;
mod build;
mod gate;
mod layers;
mod package;
mod prune;
mod upstream;

use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask", about = "FreeSpeech repository automation")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Enforce the 7-layer workspace DAG, app-only leaves, headless isolation, engine isolation, and OS homes.
    Layers,
    /// Check upstream Handy and AIVORelay commits plus tracked GitHub watch items.
    Upstream(UpstreamArgs),
    /// Run the repository gate (`fmt --check`, `layers`, `clippy`, `test`).
    Gate(GateArgs),
    /// Run a package in dev mode with the requested transcribe.cpp build posture.
    Dev(BuildLaneArgs),
    /// Build a package with the requested transcribe.cpp build posture.
    Build(BuildArgs),
    /// Print a compact session brief (branch, dirty state, transcribe-fork, HANDOFF top section).
    Brief(BriefArgs),
    /// Remove stale artifacts from `target/`.
    Prune(PruneArgs),
    /// Stage Windows NSIS & portable payloads (`packaging/windows/installer.nsi`).
    Package(package::PackageArgs),
    /// Build 18-key `latest.json` updater manifest and `SHA256SUMS.txt`.
    Release(package::ReleaseArgs),
}

#[derive(Args)]
struct UpstreamArgs {
    /// Format output as Markdown (for the weekly upstream-watch issue).
    #[arg(long)]
    markdown: bool,
    /// Record the current tip of a watched remote as reviewed (currently `aivorelay`).
    #[arg(long)]
    reviewed: Option<String>,
}

#[derive(Args)]
struct GateArgs {
    /// Run only non-compiling checks (`fmt --check` and `layers`).
    #[arg(long)]
    quick: bool,
    /// Fail if any GPUI unit was rebuilt during `clippy`/`test` (`--message-format=json`).
    #[arg(long)]
    check_fresh: bool,
}

#[derive(Args, Clone, Default)]
struct PostureArgs {
    /// CPU-only build (`TRANSCRIBE_CMAKE_ARGS=-DTRANSCRIBE_CUDA=OFF` + isolated cache dir).
    #[arg(long, conflicts_with_all = ["fast", "full"])]
    cpu: bool,
    /// Local CUDA architecture (`TRANSCRIBE_CUDA_ARCHITECTURES=auto`).
    #[arg(long, conflicts_with_all = ["cpu", "full"])]
    fast: bool,
    /// Full CUDA architecture matrix (`TRANSCRIBE_CUDA_ARCHITECTURES=default`).
    #[arg(long, conflicts_with_all = ["cpu", "fast"])]
    full: bool,
}

impl PostureArgs {
    fn posture(&self) -> build::Posture {
        if self.fast {
            build::Posture::Fast
        } else if self.full {
            build::Posture::Full
        } else {
            build::Posture::Cpu
        }
    }
}

#[derive(Args)]
struct BuildLaneArgs {
    #[command(flatten)]
    posture: PostureArgs,
    /// Workspace package to run (defaults to `freespeech-spike` until `freespeech` app lands).
    #[arg(long, default_value = "freespeech-spike")]
    pkg: String,
}

#[derive(Args)]
struct BuildArgs {
    #[command(flatten)]
    posture: PostureArgs,
    /// Build in release mode (omits `ui-test` feature).
    #[arg(long)]
    release: bool,
    /// Workspace package to build (omit for `--workspace`).
    #[arg(long)]
    pkg: Option<String>,
}

#[derive(Args)]
struct BriefArgs {
    /// Skip git history and ahead/behind lookup.
    #[arg(long)]
    quick: bool,
}

#[derive(Args)]
struct PruneArgs {
    /// Report what would be removed without deleting anything.
    #[arg(long)]
    dry_run: bool,
}

fn enter_workspace_root() -> Result<()> {
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .context("run via `cargo xtask ...` so CARGO_MANIFEST_DIR is set")?;
    let root = Path::new(&manifest_dir).join("..");
    std::env::set_current_dir(&root)
        .with_context(|| format!("cannot enter workspace root {}", root.display()))?;
    Ok(())
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Layers => {
            let report = layers::check_workspace()?;
            eprintln!(
                "layers: {} crates ok, {} files scanned, {} os-cfg warning(s)",
                report.crates,
                report.files,
                report.warnings.len()
            );
            for warning in &report.warnings {
                eprintln!("  warning: {warning}");
            }
            Ok(())
        }
        Command::Upstream(args) => upstream::run(args.markdown, args.reviewed.as_deref()),
        Command::Gate(args) => gate::run(args.quick, args.check_fresh),
        Command::Dev(args) => build::dev(args.posture.posture(), &args.pkg),
        Command::Build(args) => {
            build::build(args.posture.posture(), args.release, args.pkg.as_deref())
        }
        Command::Brief(args) => brief::run(args.quick),
        Command::Prune(args) => prune::run(args.dry_run),
        Command::Package(args) => package::run_package(&args),
        Command::Release(args) => package::run_release(&args),
    }
}

fn main() -> ExitCode {
    if let Err(err) = enter_workspace_root().and_then(|()| run(Cli::parse())) {
        eprintln!("xtask: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
