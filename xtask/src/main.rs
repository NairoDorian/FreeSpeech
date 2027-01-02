//! `cargo xtask` — pure-Rust repository automation for FreeSpeech.

#![forbid(unsafe_code)]

mod brief;
mod build;
mod edit_loop;
mod gate;
mod icons;
mod identity;
mod layers;
mod package;
mod prune;
mod select;
mod upstream;

use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};

use crate::select::CrateGroup;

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
    /// Reject stale former product names and check the workspace version and `identity::NAME`.
    Identity,
    /// Check upstream Handy and AIVORelay commits plus tracked GitHub watch items.
    Upstream(UpstreamArgs),
    /// Run the repository gate (`fmt --check`, `layers`, `identity`, `clippy`, `test`).
    Gate(GateArgs),
    /// Run targeted tests (`--changed`, `-p`, `--group`, `--clippy`, nextest by default).
    Test(TestArgs),
    /// Run a package in dev mode with the requested transcribe.cpp build posture.
    Dev(BuildLaneArgs),
    /// Build (or `--check`) selected packages or the workspace with the requested posture.
    Build(BuildArgs),
    /// Measure real edit -> rebuild/test loop medians across key crates.
    EditLoop(EditLoopArgs),
    /// Print a compact session brief (branch, dirty state, transcribe-fork, HANDOFF top section).
    Brief(BriefArgs),
    /// Remove stale artifacts from `target/`.
    Prune(PruneArgs),
    /// Stage Windows NSIS & portable payloads (`packaging/windows/installer.nsi`).
    Package(package::PackageArgs),
    /// Build 18-key `latest.json` updater manifest and `SHA256SUMS.txt`.
    Release(package::ReleaseArgs),
    /// Regenerate the Resonant Acoustic Frame app icon, tray icons, and packaging PNGs.
    Icons,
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
    /// Run only non-compiling checks (`fmt --check`, `layers` and `identity`).
    #[arg(long)]
    quick: bool,
    /// Fail if any GPUI unit was rebuilt during `test` (`--message-format=json`).
    #[arg(long)]
    check_fresh: bool,
    /// Restrict clippy + tests to packages affected by current git changes (plus reverse dependents).
    #[arg(long)]
    changed: bool,
    /// Optional git base ref for `--changed` (e.g. `origin/main` or `HEAD~1`).
    #[arg(long)]
    base: Option<String>,
    /// Specific package(s) to gate (repeatable).
    #[arg(short = 'p', long = "pkg")]
    pkgs: Vec<String>,
    /// Curated crate group (`core`, `headless`, `ui`, `apps`, `all`).
    #[arg(long, value_enum)]
    group: Option<CrateGroup>,
    /// Alias for `--group headless` (skip GPUI crates).
    #[arg(long)]
    headless: bool,
    /// Also compile and run rustdoc doc-tests (skipped by default for speed).
    #[arg(long)]
    doc: bool,
    /// Force `cargo test` instead of `cargo-nextest`.
    #[arg(long)]
    no_nextest: bool,
}

#[derive(Args)]
struct TestArgs {
    #[command(flatten)]
    posture: PostureArgs,
    /// Test only packages affected by current git changes (plus reverse dependents).
    #[arg(long)]
    changed: bool,
    /// Optional git base ref for `--changed` (e.g. `origin/main`).
    #[arg(long)]
    base: Option<String>,
    /// Specific package(s) to test (repeatable).
    #[arg(short = 'p', long = "pkg")]
    pkgs: Vec<String>,
    /// Curated crate group (`core`, `headless`, `ui`, `apps`, `all`).
    #[arg(long, value_enum)]
    group: Option<CrateGroup>,
    /// Run `clippy --all-targets -- -D warnings` on the selected packages first.
    #[arg(long)]
    clippy: bool,
    /// Also compile and run rustdoc doc-tests.
    #[arg(long)]
    doc: bool,
    /// Force `cargo test` instead of `cargo-nextest`.
    #[arg(long)]
    no_nextest: bool,
    /// Fail if any GPUI unit was rebuilt during `test`.
    #[arg(long)]
    check_fresh: bool,
    /// Extra arguments forwarded after `--` (e.g. test name filter).
    #[arg(last = true)]
    extra_args: Vec<String>,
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
    /// Workspace package to run (defaults to `freespeech`).
    #[arg(long, default_value = "freespeech")]
    pkg: String,
}

#[derive(Args)]
struct BuildArgs {
    #[command(flatten)]
    posture: PostureArgs,
    /// Build in release mode (omits `ui-test` feature).
    #[arg(long)]
    release: bool,
    /// Run `cargo check` instead of linking executables.
    #[arg(long)]
    check: bool,
    /// Build only packages affected by current git changes (plus reverse dependents).
    #[arg(long)]
    changed: bool,
    /// Optional git base ref for `--changed`.
    #[arg(long)]
    base: Option<String>,
    /// Curated crate group (`core`, `headless`, `ui`, `apps`, `all`).
    #[arg(long, value_enum)]
    group: Option<CrateGroup>,
    /// Workspace package(s) to build (repeatable; omit for `--workspace`).
    #[arg(short = 'p', long = "pkg")]
    pkgs: Vec<String>,
}

#[derive(Args)]
struct EditLoopArgs {
    /// Number of timed runs per scenario (defaults to 3).
    #[arg(long)]
    runs: Option<usize>,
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
        Command::Identity => {
            let identity::IdentityReport { version, files } = identity::check_workspace()?;
            eprintln!("identity: v{version} ok, {files} files scanned");
            Ok(())
        }
        Command::Upstream(args) => upstream::run(args.markdown, args.reviewed.as_deref()),
        Command::Gate(args) => {
            let group = if args.headless {
                Some(CrateGroup::Headless)
            } else {
                args.group
            };
            gate::run(&gate::GateOptions {
                quick: args.quick,
                check_fresh: args.check_fresh,
                pkgs: &args.pkgs,
                group,
                changed: args.changed,
                base_ref: args.base.as_deref(),
                doc: args.doc,
                no_nextest: args.no_nextest,
            })
        }
        Command::Test(args) => build::test(&build::TestRequest {
            posture: args.posture.posture(),
            pkgs: &args.pkgs,
            group: args.group,
            changed: args.changed,
            base_ref: args.base.as_deref(),
            clippy: args.clippy,
            doc: args.doc,
            no_nextest: args.no_nextest,
            check_fresh: args.check_fresh,
            extra_args: &args.extra_args,
        }),
        Command::Dev(args) => build::dev(args.posture.posture(), &args.pkg),
        Command::Build(args) => build::build(&build::BuildRequest {
            posture: args.posture.posture(),
            release: args.release,
            check_only: args.check,
            pkgs: &args.pkgs,
            group: args.group,
            changed: args.changed,
            base_ref: args.base.as_deref(),
        }),
        Command::EditLoop(args) => edit_loop::run(args.runs),
        Command::Brief(args) => brief::run(args.quick),
        Command::Prune(args) => prune::run(args.dry_run),
        Command::Package(args) => package::run_package(&args),
        Command::Release(args) => package::run_release(&args),
        Command::Icons => icons::run(),
    }
}

fn main() -> ExitCode {
    if let Err(err) = enter_workspace_root().and_then(|()| run(Cli::parse())) {
        eprintln!("xtask: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
