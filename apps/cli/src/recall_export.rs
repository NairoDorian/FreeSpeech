//! `recall-export`: the Recall vault as plain Markdown in another folder. The
//! vault itself is only read.

use std::io::{self, BufRead as _, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, anyhow, bail};
use fs_core::identity;
use fs_store::{VaultExportReport, export_decrypted_vault, is_encrypted};
use serde_json::json;
use zeroize::Zeroizing;

use crate::commands::{print_json, print_line};
use crate::engine_adapter::Profile;

#[derive(Debug, PartialEq, Eq)]
pub struct ExportRequest {
    pub output: PathBuf,
    pub decrypt: bool,
    pub vault: Option<PathBuf>,
    pub json: bool,
}

/// `path` made absolute with its existing part resolved, for containment tests.
fn resolved(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut existing = absolute.as_path();
    let mut missing = Vec::new();
    loop {
        if let Ok(mut real) = existing.canonicalize() {
            real.extend(missing.iter().rev());
            return real;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name.to_owned());
                existing = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Exports `vault` into `output`. `passphrase` is only asked for when the vault
/// is encrypted and `decrypt` was requested.
pub fn export(
    vault: &Path,
    output: &Path,
    decrypt: bool,
    passphrase: impl FnOnce() -> Result<Zeroizing<String>>,
) -> Result<VaultExportReport> {
    if !vault.is_dir() {
        bail!("there is no Recall vault at {}", vault.display());
    }
    // Plain copies inside the vault would sit beside the encrypted notes.
    if resolved(output).starts_with(resolved(vault)) {
        bail!("the output folder must be outside the vault");
    }
    let secret = if is_encrypted(vault) {
        if !decrypt {
            bail!("the vault is encrypted; pass --decrypt to export it as plain text");
        }
        passphrase()?
    } else {
        Zeroizing::new(String::new())
    };
    export_decrypted_vault(vault, &secret, output).map_err(|error| anyhow!(error))
}

fn read_passphrase() -> Result<Zeroizing<String>> {
    if let Ok(passphrase) = std::env::var(identity::env_var("RECALL_PASSPHRASE")) {
        return Ok(Zeroizing::new(passphrase));
    }
    let mut stderr = io::stderr().lock();
    write!(stderr, "Recall passphrase (shown as you type): ")?;
    stderr.flush()?;
    let mut line = Zeroizing::new(String::new());
    io::stdin()
        .lock()
        .read_line(&mut line)
        .context("cannot read the passphrase")?;
    let trimmed_len = line.trim_end_matches(['\r', '\n']).len();
    line.truncate(trimmed_len);
    if line.is_empty() {
        bail!("no passphrase was given");
    }
    Ok(line)
}

pub fn run(request: &ExportRequest) -> Result<()> {
    let vault = match &request.vault {
        Some(vault) => vault.clone(),
        None => {
            let profile = Profile::load()?;
            match &profile.settings.recall.output_dir {
                Some(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
                _ => profile.paths.recall(),
            }
        }
    };
    let report = export(&vault, &request.output, request.decrypt, read_passphrase)?;
    if request.json {
        print_json(&json!({
            "vault": vault,
            "output": report.out_dir,
            "notes_exported": report.notes_exported,
            "audio_exported": report.audio_exported,
        }))
    } else {
        print_line(format!(
            "Exported {} notes and {} recordings to {}",
            report.notes_exported,
            report.audio_exported,
            request.output.display()
        ));
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A fresh folder removed on drop.
    pub(crate) struct TempDir(PathBuf);

    impl TempDir {
        pub(crate) fn new(label: &str) -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let path = std::env::temp_dir().join(format!(
                "fs-cli-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        pub(crate) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::TempDir;
    use super::*;

    /// A vault with one note holding `body`; returns the note's file name.
    fn vault_with_note(root: &Path, body: &str) -> String {
        let notes = root.join(fs_store::NOTES_SUBDIR);
        std::fs::create_dir_all(&notes).unwrap();
        let name = "2027-01-02-groceries.md";
        std::fs::write(
            notes.join(name),
            format!("---\ntitle: Groceries\n---\n\n{body}\n"),
        )
        .unwrap();
        name.to_owned()
    }

    fn exported(out: &Path, name: &str) -> String {
        std::fs::read_to_string(out.join(fs_store::NOTES_SUBDIR).join(name)).unwrap()
    }

    fn never() -> Result<Zeroizing<String>> {
        panic!("a plain vault needs no passphrase")
    }

    #[test]
    fn a_plain_vault_round_trips() {
        let dir = TempDir::new("plain");
        let vault = dir.path().join("vault");
        let out = dir.path().join("out");
        let name = vault_with_note(&vault, "eggs and milk");
        let report = export(&vault, &out, false, never).unwrap();
        assert_eq!(report.notes_exported, 1);
        assert_eq!(
            exported(&out, &name),
            exported(&vault, &name),
            "byte for byte"
        );
    }

    #[test]
    fn an_encrypted_vault_round_trips_only_with_decrypt() {
        let dir = TempDir::new("sealed");
        let vault = dir.path().join("vault");
        let out = dir.path().join("out");
        let name = vault_with_note(&vault, "the secret plan");
        let original = exported(&vault, &name);
        let passphrase = "correct horse battery";
        fs_store::enable(&vault, passphrase).unwrap();
        fs_store::session_lock();
        assert!(!vault.join(fs_store::NOTES_SUBDIR).join(&name).exists());

        let refused = export(&vault, &out, false, never).unwrap_err();
        assert!(refused.to_string().contains("--decrypt"), "{refused}");
        assert!(
            export(&vault, &out, true, || Ok(Zeroizing::new(
                "wrong passphrase".to_owned()
            )))
            .is_err()
        );

        let report = export(&vault, &out, true, || {
            Ok(Zeroizing::new(passphrase.to_owned()))
        })
        .unwrap();
        assert_eq!(report.notes_exported, 1);
        assert_eq!(exported(&out, &name), original);
    }

    #[test]
    fn the_output_may_not_be_inside_the_vault() {
        let dir = TempDir::new("nested");
        let vault = dir.path().join("vault");
        vault_with_note(&vault, "note");
        assert!(export(&vault, &vault, false, never).is_err());
        assert!(export(&vault, &vault.join("export"), false, never).is_err());
        assert!(
            export(
                &dir.path().join("absent"),
                &dir.path().join("o"),
                false,
                never
            )
            .is_err()
        );
    }
}
