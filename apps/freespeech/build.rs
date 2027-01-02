//! Gives the Windows executable its icon and version information.
//!
//! Resource id 1 is the one the window class and Explorer look for. A machine
//! without a resource compiler still builds the app, with a warning and the
//! system's default icon.

// The identity module is dependency-free constants, so it is compiled straight
// into the build script instead of building all of fs-core for the host.
#[cfg(windows)]
#[allow(dead_code)]
#[path = "../../crates/fs-core/src/identity.rs"]
mod identity;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=../../crates/fs-core/src/identity.rs");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    #[cfg(windows)]
    if let Err(why) = windows_resource::embed() {
        println!("cargo:warning=The executable has no icon or version information: {why}");
    }
    #[cfg(not(windows))]
    println!("cargo:warning=The executable's icon is embedded only when building on Windows");
}

#[cfg(windows)]
mod windows_resource {
    use std::path::PathBuf;

    use embed_resource::CompilationResult;

    use crate::identity;

    const SCRIPT: &str = "app.rc";
    const ICON: &str = "icon.ico";

    pub fn embed() -> Result<(), String> {
        let out = PathBuf::from(std::env::var_os("OUT_DIR").ok_or("OUT_DIR is not set")?);
        let manifest = PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is not set")?,
        );
        // Beside the script, so the script names it without a path: the resource
        // compiler reads the script in the system code page, not in UTF-8.
        std::fs::copy(manifest.join("assets").join(ICON), out.join(ICON))
            .map_err(|e| format!("the icon could not be read: {e}"))?;
        let script = out.join(SCRIPT);
        std::fs::write(&script, resource_script())
            .map_err(|e| format!("the resource script could not be written: {e}"))?;

        match embed_resource::compile(&script, embed_resource::NONE) {
            CompilationResult::NotWindows | CompilationResult::Ok => Ok(()),
            CompilationResult::NotAttempted(why) => {
                Err(format!("no resource compiler was found ({why})"))
            }
            CompilationResult::Failed(why) => Err(format!("the resource compiler failed ({why})")),
        }
    }

    fn version_part(name: &str) -> u16 {
        std::env::var(name)
            .ok()
            .and_then(|part| part.parse().ok())
            .unwrap_or(0)
    }

    /// The numbers stand for `winver.h` names, so no SDK header is needed:
    /// `0x40004` is `VOS_NT_WINDOWS32`, `1` is `VFT_APP`, and `040904B0` is US
    /// English in Unicode.
    fn resource_script() -> String {
        let name = identity::NAME;
        let file = format!("{}.exe", identity::SLUG);
        let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_owned());
        let numbers = format!(
            "{},{},{},0",
            version_part("CARGO_PKG_VERSION_MAJOR"),
            version_part("CARGO_PKG_VERSION_MINOR"),
            version_part("CARGO_PKG_VERSION_PATCH"),
        );
        format!(
            r#"1 ICON "{ICON}"

1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "FileDescription", "{name}"
            VALUE "FileVersion", "{version}"
            VALUE "InternalName", "{file}"
            VALUE "OriginalFilename", "{file}"
            VALUE "ProductName", "{name}"
            VALUE "ProductVersion", "{version}"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#
        )
    }
}
