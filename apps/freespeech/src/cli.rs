//! Command line. Flags that drive a running instance become [`LaunchCommand`]s;
//! the rest only shape this process and are never written to the settings.

use std::path::{Path, PathBuf};

use clap::Parser;
use fs_build_info::BuildInfo;
use fs_platform::single_instance::LaunchCommand;

/// Local speech to text, in any application.
#[derive(Clone, Debug, Default, PartialEq, Eq, Parser)]
#[command(name = fs_core::identity::SLUG)]
pub struct Cli {
    /// Print the version and build details, then exit.
    #[arg(long, short = 'V')]
    pub version: bool,

    /// Time cold and warm overlay reveals, print the results as JSON and exit.
    #[arg(long)]
    pub smoke_test: bool,

    /// Open the main window, in the running instance if there is one.
    #[arg(long)]
    pub open_settings: bool,

    /// Start or stop a dictation.
    #[arg(long, alias = "toggle-transcription")]
    pub toggle: bool,

    /// Start or stop a dictation with post-processing.
    #[arg(long)]
    pub toggle_post_process: bool,

    /// Cancel the current dictation.
    #[arg(long)]
    pub cancel: bool,

    /// Transcribe an audio file.
    #[arg(long, short = 'f', value_name = "PATH")]
    pub transcribe_file: Option<PathBuf>,

    /// Keep no window at all between dictations.
    #[arg(long)]
    pub headless: bool,

    /// Start without showing the main window.
    #[arg(long)]
    pub start_hidden: bool,

    /// Start without a tray icon; closing the main window then quits.
    #[arg(long)]
    pub no_tray: bool,

    /// Log debug messages too.
    #[arg(long)]
    pub debug: bool,
}

impl Cli {
    /// The commands for the running instance, in the order they apply.
    ///
    /// A file path is made absolute against `cwd`, because the instance that
    /// reads it has its own working directory.
    pub fn launch_commands(&self, cwd: &Path) -> Vec<LaunchCommand> {
        let mut commands = Vec::new();
        if self.cancel {
            commands.push(LaunchCommand::Cancel);
        }
        if self.open_settings {
            commands.push(LaunchCommand::OpenSettings);
        }
        if self.toggle {
            commands.push(LaunchCommand::Toggle);
        }
        if self.toggle_post_process {
            commands.push(LaunchCommand::TogglePostProcess);
        }
        if let Some(path) = &self.transcribe_file {
            commands.push(LaunchCommand::TranscribeFile(cwd.join(path)));
        }
        commands
    }

    /// Whether this launch opens the main window.
    ///
    /// A launch that only asks for an action (a toggle from a window manager's
    /// keybinding) must not put a window in front of the user's text field.
    pub fn opens_main_window(&self, settings_start_hidden: bool) -> bool {
        if self.open_settings {
            return true;
        }
        let action_only = self.toggle
            || self.toggle_post_process
            || self.cancel
            || self.transcribe_file.is_some();
        !(self.headless || self.start_hidden || settings_start_hidden || action_only)
    }
}

/// What `--version` prints: the slug, then the build details.
pub fn version_text() -> String {
    format!("{}\n{}", fs_core::identity::SLUG, build_info())
}

/// This binary's build details.
pub fn build_info() -> BuildInfo {
    BuildInfo::current().with_version(env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory as _;

    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(std::iter::once("app").chain(args.iter().copied()))
            .expect("arguments parse")
    }

    #[test]
    fn the_command_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn every_flag_parses() {
        assert_eq!(parse(&[]), Cli::default());
        assert!(parse(&["--version"]).version);
        assert!(parse(&["-V"]).version);
        assert!(parse(&["--smoke-test"]).smoke_test);
        assert!(parse(&["--open-settings"]).open_settings);
        assert!(parse(&["--toggle"]).toggle);
        assert!(parse(&["--headless"]).headless);
        assert!(parse(&["--start-hidden"]).start_hidden);
        assert!(parse(&["--no-tray", "--debug"]).no_tray);
    }

    #[test]
    fn the_old_toggle_spelling_still_works() {
        assert!(parse(&["--toggle-transcription"]).toggle);
        assert!(parse(&["--toggle-post-process"]).toggle_post_process);
    }

    #[test]
    fn an_unknown_flag_is_refused() {
        assert!(Cli::try_parse_from(["app", "--nope"]).is_err());
    }

    #[test]
    fn launch_commands_follow_the_flags() {
        let cwd = Path::new("work");
        assert!(parse(&[]).launch_commands(cwd).is_empty());
        assert_eq!(
            parse(&["--toggle"]).launch_commands(cwd),
            vec![LaunchCommand::Toggle]
        );
        assert_eq!(
            parse(&["--open-settings", "--cancel"]).launch_commands(cwd),
            vec![LaunchCommand::Cancel, LaunchCommand::OpenSettings]
        );
        assert_eq!(
            parse(&["-f", "talk.wav"]).launch_commands(cwd),
            vec![LaunchCommand::TranscribeFile(cwd.join("talk.wav"))]
        );
    }

    #[test]
    fn an_action_or_a_hidden_start_opens_no_window() {
        assert!(parse(&[]).opens_main_window(false));
        assert!(!parse(&[]).opens_main_window(true));
        assert!(!parse(&["--toggle"]).opens_main_window(false));
        assert!(!parse(&["--headless"]).opens_main_window(false));
        assert!(!parse(&["--start-hidden"]).opens_main_window(false));
        assert!(parse(&["--open-settings", "--headless"]).opens_main_window(true));
    }

    #[test]
    fn the_version_text_names_this_package_version() {
        let text = version_text();
        assert!(text.starts_with(fs_core::identity::SLUG));
        assert!(text.contains(env!("CARGO_PKG_VERSION")));
    }
}
