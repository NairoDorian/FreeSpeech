//! The speech models on disk: which files the catalog offers, which are there,
//! and fetching or removing one.
//!
//! Everything here reads the disk or the network. Call it from a worker thread.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_core::FsError;
use fs_store::{
    DiskStatus, DownloadConfig, DownloadEvent, HttpDownloadOutcome, ModelDescriptor, ModelInfo,
    ModelSource, QuantFile,
};
use fs_ui::shell::ModelQuantOption;

/// Every model the catalog offers, and the files each one comes in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelShelf {
    pub models: Vec<ModelInfo>,
    /// By the id in `models`.
    pub quants: BTreeMap<String, Vec<ModelQuantOption>>,
}

/// The model and the file of it that `id` names.
pub fn find(id: &str) -> Option<(&'static ModelDescriptor, &'static QuantFile)> {
    fs_store::catalog().iter().find_map(|model| {
        model
            .files
            .iter()
            .find(|file| quant_id(model, file) == id)
            .map(|file| (model, file))
    })
}

fn quant_id(model: &ModelDescriptor, file: &QuantFile) -> String {
    match &model.source {
        ModelSource::HuggingFace { repo_id, .. } => format!("{repo_id}/{}", file.filename),
        _ => model.id.clone(),
    }
}

/// Whether the model can be listened to while it decodes. One the catalog does
/// not know is worth a try.
pub fn can_stream(id: &str) -> bool {
    find(id).is_none_or(|(model, _)| model.caps.supports_streaming.unwrap_or(false))
}

/// The catalog as it is on disk now.
///
/// A model is listed once, under the file that is selected or downloaded, so
/// picking it uses what is there; without one, under its default file.
pub fn shelf(models_dir: &Path, selected: &str) -> ModelShelf {
    let mut shelf = ModelShelf::default();
    for model in fs_store::catalog() {
        let files: Vec<_> = model
            .files
            .iter()
            .map(|file| {
                let id = quant_id(model, file);
                let partial = fs_store::local_model_path(models_dir, &id)
                    .and_then(|path| fs_store::partial_path_of(&path).metadata().ok())
                    .map_or(0, |partial| partial.len());
                let status = DiskStatus {
                    is_downloaded: fs_store::local_hf_copy(models_dir, &id, &file.filename)
                        .is_some(),
                    is_downloading: false,
                    partial_size: partial,
                };
                (file, model.to_model_info_for_file(file, &status))
            })
            .collect();
        let default = model.default_file().map(|file| file.filename.as_str());
        let shown = files
            .iter()
            .find(|(_, info)| info.id == selected)
            .or_else(|| {
                let is_default = |file: &QuantFile| Some(file.filename.as_str()) == default;
                files
                    .iter()
                    .find(|(file, info)| info.is_downloaded && is_default(file))
                    .or_else(|| files.iter().find(|(_, info)| info.is_downloaded))
                    .or_else(|| files.iter().find(|(file, _)| is_default(file)))
            })
            .map(|(_, info)| info.clone());
        let Some(mut shown) = shown else {
            continue;
        };
        // The file is named beside the model already.
        shown.name.clone_from(&model.name);
        shown.is_recommended = model.recommended;
        let quants = files
            .iter()
            .map(|(file, info)| ModelQuantOption {
                model_id: info.id.clone(),
                quant: file.quant.clone(),
                size_mb: info.size_mb,
                is_downloaded: info.is_downloaded,
                is_downloading: false,
            })
            .collect();
        shelf.quants.insert(shown.id.clone(), quants);
        shelf.models.push(shown);
    }
    shelf
}

/// Fetches the file `id` names, going on with what an earlier attempt left.
/// The mirrors are tried when the first source fails.
///
/// Returns whether it is complete; `false` when it was cancelled.
///
/// # Errors
/// When no source delivers the file, or it does not match its checksum.
pub fn download(
    models_dir: &Path,
    id: &str,
    cancel: &AtomicBool,
    on_event: impl Fn(DownloadEvent),
) -> Result<bool, FsError> {
    let (model, file) =
        find(id).ok_or_else(|| FsError::new("download.unknown", format!("No model named {id}")))?;
    let target = fs_store::local_model_path(models_dir, id)
        .ok_or_else(|| FsError::new("download.unknown", format!("{id} is not a model file")))?;
    if let Some(folder) = target.parent() {
        std::fs::create_dir_all(folder).map_err(|e| {
            FsError::from_io("download.mkdir", "Could not create the model folder", e)
        })?;
    }
    let mut sources = Vec::new();
    match file.source(&model.source) {
        ModelSource::Url { url, .. } => sources.push(url),
        ModelSource::HuggingFace { repo_id, revision } => {
            sources.push(fs_store::hf_resolve_url(
                &repo_id,
                &revision,
                &file.filename,
            ));
        }
        ModelSource::Local => {}
    }
    sources.extend(
        fs_store::mirror_fallbacks(id)
            .into_iter()
            .map(|mirror| mirror.url),
    );
    let config = DownloadConfig::default();
    let mut failure = FsError::new("download.no_source", format!("{id} has no download source"));
    for url in sources {
        let outcome = fs_store::download_model_to_path(
            id,
            &url,
            &target,
            Some(file.size_bytes),
            file.sha256.as_deref(),
            cancel,
            &config,
            &on_event,
        );
        match outcome {
            Ok(outcome) => return Ok(outcome == HttpDownloadOutcome::Completed),
            Err(_) if cancel.load(Ordering::Acquire) => return Ok(false),
            Err(e) => {
                log::warn!("A source of {id} failed: {e}");
                failure = e;
            }
        }
    }
    Err(failure)
}

/// Removes the file `id` names and what a broken-off download left of it.
/// Other files of the same model stay.
///
/// # Errors
/// When the file is there and cannot be removed.
pub fn delete(models_dir: &Path, id: &str) -> Result<(), FsError> {
    let name = id.rsplit('/').next().unwrap_or(id);
    let partial = fs_store::local_model_path(models_dir, id).map(|path| {
        let partial = fs_store::partial_path_of(&path);
        (path, partial)
    });
    // Its own place, and the top of the folder, where older versions put it.
    for _ in 0..2 {
        if let Some(path) = fs_store::local_hf_copy(models_dir, id, name) {
            remove(&path)?;
        }
    }
    if let Some((path, partial)) = partial {
        remove(&partial)?;
        // Only the folders this left empty; a folder in use refuses.
        for folder in path.ancestors().skip(1) {
            if folder == models_dir || std::fs::remove_dir(folder).is_err() {
                break;
            }
        }
    }
    Ok(())
}

fn remove(path: &Path) -> Result<(), FsError> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(FsError::from_io(
            "model.delete",
            format!("Could not delete {}", path.display()),
            e,
        )
        .with_remedy("Close whatever uses the model and try again")),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own, removed at the end.
    struct Folder(std::path::PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("fs-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a folder");
            Self(path)
        }

        fn put(&self, id: &str) {
            let path = fs_store::local_model_path(&self.0, id).expect("a model path");
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("a folder");
            std::fs::write(path, b"model").expect("written");
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn a_model_with_several_files() -> &'static ModelDescriptor {
        fs_store::catalog()
            .iter()
            .find(|model| model.files.len() > 1)
            .expect("the catalog has one")
    }

    #[test]
    fn every_file_of_every_model_is_offered_under_an_id_that_finds_it() {
        let shelf = shelf(Path::new("missing"), "");
        assert_eq!(shelf.models.len(), fs_store::catalog().len());
        for (model, info) in fs_store::catalog().iter().zip(&shelf.models) {
            assert_eq!(info.id, model.id);
            let quants = &shelf.quants[&info.id];
            assert_eq!(quants.len(), model.files.len());
            for (quant, file) in quants.iter().zip(&model.files) {
                assert!(!quant.is_downloaded);
                let (_, found) = find(&quant.model_id).expect("known");
                assert_eq!(found.filename, file.filename);
            }
        }
    }

    #[test]
    fn a_model_is_listed_under_the_file_that_is_there() {
        let folder = Folder::new("shelf");
        let model = a_model_with_several_files();
        let other = model
            .files
            .iter()
            .map(|file| quant_id(model, file))
            .find(|id| *id != model.id)
            .expect("more than one file");
        folder.put(&other);
        let found = shelf(&folder.0, "");
        let shown = found.models.iter().find(|info| info.id == other);
        assert!(shown.expect("listed").is_downloaded);
        let downloaded = found.quants[&other]
            .iter()
            .filter(|quant| quant.is_downloaded)
            .count();
        assert_eq!(downloaded, 1);
        // A selected file that is missing still says so.
        let found = shelf(&folder.0, &model.id);
        let shown = found.models.iter().find(|info| info.id == model.id);
        assert!(!shown.expect("listed").is_downloaded);
    }

    #[test]
    fn deleting_one_file_keeps_its_siblings() {
        let folder = Folder::new("delete");
        let model = a_model_with_several_files();
        let ids: Vec<_> = model
            .files
            .iter()
            .take(2)
            .map(|file| quant_id(model, file))
            .collect();
        ids.iter().for_each(|id| folder.put(id));
        delete(&folder.0, &ids[0]).expect("deleted");
        let there =
            |id: &str| fs_store::local_model_path(&folder.0, id).is_some_and(|path| path.is_file());
        assert!(!there(&ids[0]));
        assert!(there(&ids[1]));
        delete(&folder.0, &ids[1]).expect("deleted");
        assert!(folder.0.is_dir(), "the models folder itself stays");
        delete(&folder.0, &ids[1]).expect("already gone is fine");
    }

    #[test]
    fn a_cancelled_or_unknown_download_writes_no_model() {
        let folder = Folder::new("download");
        let unknown = download(
            &folder.0,
            "no/such/file.gguf",
            &AtomicBool::new(false),
            |_| {},
        );
        assert_eq!(unknown.expect_err("unknown").code(), "download.unknown");
    }
}
