//! Starts the application when the user signs in.
//!
//! - Windows: a value under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, with the name
//!   the Tauri releases gave it, so that an update keeps the user's choice. Task Manager's
//!   "Startup apps" switch is a second value, which is read and written too.
//! - macOS: a launch agent in `~/Library/LaunchAgents`.
//! - Linux: a desktop entry in `$XDG_CONFIG_HOME/autostart`.

use std::path::PathBuf;

use anyhow::{Context as _, Result};

/// Registers the running executable to start at sign-in with `args`, replacing an earlier
/// registration.
pub fn enable(args: &[&str]) -> Result<()> {
    let program = program()?;
    let program = program
        .to_str()
        .with_context(|| format!("{} is not a Unicode path", program.display()))?;
    os::enable(program, args)
}

/// Removes the registration, if there is one.
pub fn disable() -> Result<()> {
    os::disable()
}

/// Whether the application starts at sign-in, as far as its own registration tells.
pub fn is_enabled() -> Result<bool> {
    os::is_enabled()
}

fn program() -> Result<PathBuf> {
    // An AppImage runs from a mount point that changes with every start.
    #[cfg(target_os = "linux")]
    if let Some(image) = std::env::var_os("APPIMAGE").filter(|image| !image.is_empty()) {
        return Ok(image.into());
    }
    std::env::current_exe().context("the path of this program is unknown")
}

/// The command line that a Windows program splits back into `program` and `args`.
#[cfg(any(test, windows))]
fn windows_command_line(program: &str, args: &[&str]) -> String {
    // Quoted even without a space. A path cannot contain a quote.
    let mut line = format!("\"{program}\"");
    for arg in args {
        line.push(' ');
        push_windows_argument(&mut line, arg);
    }
    line
}

/// The rules of `CommandLineToArgvW`: backslashes are literal, except in front of a quote.
#[cfg(any(test, windows))]
fn push_windows_argument(line: &mut String, arg: &str) {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        line.push_str(arg);
        return;
    }
    line.push('"');
    let mut backslashes = 0;
    for c in arg.chars() {
        if c == '\\' {
            backslashes += 1;
        } else {
            if c == '"' {
                line.extend(std::iter::repeat_n('\\', backslashes + 1));
            }
            backslashes = 0;
        }
        line.push(c);
    }
    line.extend(std::iter::repeat_n('\\', backslashes));
    line.push('"');
}

/// A launch agent that runs the program once per sign-in.
#[cfg(any(test, target_os = "macos"))]
fn launch_agent(label: &str, program: &str, args: &[&str]) -> String {
    let label = xml_escaped(label);
    let arguments: String = std::iter::once(&program)
        .chain(args)
        .map(|arg| format!("        <string>{}</string>\n", xml_escaped(arg)))
        .collect();
    // `AssociatedBundleIdentifiers` shows the application's name and icon in the system's list of
    // login items, instead of the developer's.
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>AssociatedBundleIdentifiers</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
{arguments}    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
"#
    )
}

#[cfg(any(test, target_os = "macos"))]
fn xml_escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// A desktop entry for the autostart folder.
#[cfg(any(test, target_os = "linux"))]
fn desktop_entry(name: &str, program: &str, args: &[&str]) -> String {
    let exec: Vec<String> = std::iter::once(&program)
        .chain(args)
        .map(|arg| desktop_argument(arg))
        .collect();
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name={name}\n\
         Exec={}\n\
         Terminal=false\n\
         X-GNOME-Autostart-enabled=true\n",
        exec.join(" ")
    )
}

/// One argument of an `Exec` key. The desktop entry specification escapes twice: first the
/// argument within its quotes, then, as in every value, each backslash. `%` starts a field code.
#[cfg(any(test, target_os = "linux"))]
fn desktop_argument(arg: &str) -> String {
    let mut quoted = String::from("\"");
    for c in arg.chars() {
        match c {
            '"' | '`' | '$' => {
                quoted.push_str("\\\\");
                quoted.push(c);
            }
            '\\' => quoted.push_str("\\\\\\\\"),
            '%' => quoted.push_str("%%"),
            '\n' => quoted.push_str("\\n"),
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

/// Whether the desktop runs this entry: a user can switch it off without removing it.
#[cfg(any(test, target_os = "linux"))]
fn desktop_entry_is_active(entry: &str) -> bool {
    !entry.lines().any(|line| {
        line.split_once('=').is_some_and(|(key, value)| {
            matches!(
                (key.trim(), value.trim()),
                ("Hidden", "true") | ("X-GNOME-Autostart-enabled", "false")
            )
        })
    })
}

#[cfg(windows)]
mod os {
    use std::io;

    use anyhow::{Context as _, Result};
    use fs_core::identity::NAME;
    use winreg::enums::{HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE, REG_BINARY};
    use winreg::{RegKey, RegValue};

    const CURRENT_VERSION: &str = r"Software\Microsoft\Windows\CurrentVersion";

    pub(super) fn enable(program: &str, args: &[&str]) -> Result<()> {
        let command = super::windows_command_line(program, args);
        enable_in(CURRENT_VERSION, NAME, &command)
    }

    pub(super) fn disable() -> Result<()> {
        disable_in(CURRENT_VERSION, NAME)
    }

    pub(super) fn is_enabled() -> Result<bool> {
        is_enabled_in(CURRENT_VERSION, NAME)
    }

    fn run_key(root: &str) -> String {
        format!(r"{root}\Run")
    }

    /// Where Task Manager keeps its switch.
    fn approved_key(root: &str) -> String {
        format!(r"{root}\Explorer\StartupApproved\Run")
    }

    pub(super) fn enable_in(root: &str, name: &str, command: &str) -> Result<()> {
        let user = RegKey::predef(HKEY_CURRENT_USER);
        let (run, _) = user
            .create_subkey_with_flags(run_key(root), KEY_SET_VALUE)
            .context("open the Run key")?;
        run.set_value(name, &command).context("write the Run key")?;

        let approved = found(user.open_subkey_with_flags(approved_key(root), KEY_SET_VALUE))?;
        if let Some(approved) = approved {
            let mut enabled = vec![0u8; 12];
            enabled[0] = 2;
            let enabled = RegValue {
                bytes: enabled.into(),
                vtype: REG_BINARY,
            };
            approved
                .set_raw_value(name, &enabled)
                .context("write the StartupApproved key")?;
        }
        Ok(())
    }

    pub(super) fn disable_in(root: &str, name: &str) -> Result<()> {
        let user = RegKey::predef(HKEY_CURRENT_USER);
        for path in [run_key(root), approved_key(root)] {
            if let Some(key) = found(user.open_subkey_with_flags(&path, KEY_SET_VALUE))? {
                found(key.delete_value(name)).with_context(|| format!("change {path}"))?;
            }
        }
        Ok(())
    }

    pub(super) fn is_enabled_in(root: &str, name: &str) -> Result<bool> {
        let user = RegKey::predef(HKEY_CURRENT_USER);
        let value = |path: String| -> io::Result<Option<RegValue<'static>>> {
            match found(user.open_subkey_with_flags(path, KEY_QUERY_VALUE))? {
                Some(key) => found(key.get_raw_value(name)),
                None => Ok(None),
            }
        };
        if value(run_key(root))?.is_none() {
            return Ok(false);
        }
        // The lowest bit of the first byte says "switched off by the user".
        Ok(value(approved_key(root))?
            .and_then(|state| state.bytes.first().copied())
            .is_none_or(|first| first & 1 == 0))
    }

    fn found<T>(result: io::Result<T>) -> io::Result<Option<T>> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }
}

#[cfg(unix)]
fn remove_if_present(path: &std::path::Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
            Err(err).with_context(|| format!("remove {}", path.display()))
        }
        _ => Ok(()),
    }
}

#[cfg(unix)]
fn write_entry(path: &std::path::Path, contents: &str) -> Result<()> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).with_context(|| format!("create {}", folder.display()))?;
    }
    std::fs::write(path, contents).with_context(|| format!("write {}", path.display()))
}

#[cfg(target_os = "macos")]
mod os {
    use std::path::PathBuf;

    use anyhow::{Context as _, Result};
    use fs_core::identity::{IDENTIFIER, NAME};

    fn agent(name: &str) -> Result<PathBuf> {
        let home = dirs::home_dir().context("this user has no home directory")?;
        Ok(home.join(format!("Library/LaunchAgents/{name}.plist")))
    }

    pub(super) fn enable(program: &str, args: &[&str]) -> Result<()> {
        // Named after the product by early releases; both would start the application.
        super::remove_if_present(&agent(NAME)?)?;
        let contents = super::launch_agent(IDENTIFIER, program, args);
        super::write_entry(&agent(IDENTIFIER)?, &contents)
    }

    pub(super) fn disable() -> Result<()> {
        super::remove_if_present(&agent(NAME)?)?;
        super::remove_if_present(&agent(IDENTIFIER)?)
    }

    pub(super) fn is_enabled() -> Result<bool> {
        Ok(agent(IDENTIFIER)?.exists() || agent(NAME)?.exists())
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod os {
    use std::path::PathBuf;

    use anyhow::{Context as _, Result};
    use fs_core::identity::{IDENTIFIER, NAME};

    fn entry(name: &str) -> Result<PathBuf> {
        let config = dirs::config_dir().context("this user has no config directory")?;
        Ok(config.join(format!("autostart/{name}.desktop")))
    }

    pub(super) fn enable(program: &str, args: &[&str]) -> Result<()> {
        // Named after the product by the Tauri releases; both would start the application.
        super::remove_if_present(&entry(NAME)?)?;
        let contents = super::desktop_entry(NAME, program, args);
        super::write_entry(&entry(IDENTIFIER)?, &contents)
    }

    pub(super) fn disable() -> Result<()> {
        super::remove_if_present(&entry(NAME)?)?;
        super::remove_if_present(&entry(IDENTIFIER)?)
    }

    pub(super) fn is_enabled() -> Result<bool> {
        for name in [IDENTIFIER, NAME] {
            if let Ok(contents) = std::fs::read_to_string(entry(name)?) {
                return Ok(super::desktop_entry_is_active(&contents));
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_arguments_survive_splitting() {
        assert_eq!(
            windows_command_line(r"C:\Program Files\App\app.exe", &["--start-hidden"]),
            r#""C:\Program Files\App\app.exe" --start-hidden"#
        );
        // Checked against the examples in the documentation of `CommandLineToArgvW`.
        for (arg, quoted) in [
            ("", r#""""#),
            ("two words", r#""two words""#),
            (r"C:\plain\", r"C:\plain\"),
            (r"C:\with space\", r#""C:\with space\\""#),
            (r#"say "hi""#, r#""say \"hi\"""#),
            (r#"a\"b"#, r#""a\\\"b""#),
        ] {
            let mut line = String::new();
            push_windows_argument(&mut line, arg);
            assert_eq!(line, quoted, "{arg}");
        }
    }

    #[test]
    fn launch_agent_lists_escaped_arguments() {
        let agent = launch_agent(
            "com.example.app",
            "/Applications/A & B.app/app",
            &["--x=<1>"],
        );
        assert!(agent.starts_with("<?xml"));
        assert!(agent.contains("<key>Label</key>\n    <string>com.example.app</string>"));
        assert!(agent.contains(
            "<array>\n        <string>/Applications/A &amp; B.app/app</string>\n        \
             <string>--x=&lt;1&gt;</string>\n    </array>"
        ));
        assert!(agent.contains("<key>RunAtLoad</key>\n    <true/>"));
    }

    #[test]
    fn desktop_entry_quotes_its_arguments() {
        let entry = desktop_entry("App", "/opt/my app/app", &["--start-hidden"]);
        assert!(entry.starts_with("[Desktop Entry]\nType=Application\nName=App\n"));
        assert!(entry.contains("\nExec=\"/opt/my app/app\" \"--start-hidden\"\n"));
        assert!(desktop_entry_is_active(&entry));

        assert_eq!(desktop_argument("100%"), r#""100%%""#);
        assert_eq!(desktop_argument("$HOME"), r#""\\$HOME""#);
        assert_eq!(desktop_argument(r#"a"b"#), r#""a\\"b""#);
        assert_eq!(desktop_argument(r"a\b"), r#""a\\\\b""#);
    }

    #[test]
    fn a_desktop_entry_can_be_switched_off() {
        assert!(!desktop_entry_is_active("[Desktop Entry]\nHidden=true\n"));
        assert!(!desktop_entry_is_active(
            "[Desktop Entry]\nX-GNOME-Autostart-enabled = false\n"
        ));
        assert!(desktop_entry_is_active("[Desktop Entry]\nHidden=false\n"));
    }

    /// Runs under a key of its own, so it never changes what starts on the computer.
    #[cfg(windows)]
    #[test]
    fn registration_round_trip() {
        use winreg::enums::{HKEY_CURRENT_USER, REG_BINARY};
        use winreg::{RegKey, RegValue};

        let root = format!(r"Software\fs-platform-test-{}", std::process::id());
        let user = RegKey::predef(HKEY_CURRENT_USER);
        let check = || -> Result<()> {
            assert!(!os::is_enabled_in(&root, "App")?);
            os::disable_in(&root, "App")?;

            os::enable_in(&root, "App", "\"app.exe\"")?;
            assert!(os::is_enabled_in(&root, "App")?);
            let run = user.open_subkey(format!(r"{root}\Run"))?;
            assert_eq!(run.get_value::<String, _>("App")?, "\"app.exe\"");

            // Switched off in Task Manager, then on again in the application.
            let (approved, _) =
                user.create_subkey(format!(r"{root}\Explorer\StartupApproved\Run"))?;
            let off = RegValue {
                bytes: vec![3u8, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8].into(),
                vtype: REG_BINARY,
            };
            approved.set_raw_value("App", &off)?;
            assert!(!os::is_enabled_in(&root, "App")?);
            os::enable_in(&root, "App", "\"app.exe\"")?;
            assert!(os::is_enabled_in(&root, "App")?);

            os::disable_in(&root, "App")?;
            assert!(!os::is_enabled_in(&root, "App")?);
            Ok(())
        };
        let result = check();
        user.delete_subkey_all(&root).expect("remove the test key");
        result.expect("registry access");
    }
}
