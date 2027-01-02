//! Layer 3 pure-Rust storage, model catalog, downloader, and Recall vault crate.
//!
//! Zero GUI dependencies, zero native C++ transcription bindings, and
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod catalog;
pub mod download;
pub mod gguf;
pub mod history;
pub mod recall;
pub mod recall_crypto;

pub use catalog::{
    DiskStatus, MirrorFile, ModelDescriptor, ModelInfo, ModelSource, NativeStreamingLatencyKind,
    QuantFile, adopt_hf_cache_models_from, catalog, default_id_for_repo, effective_language,
    file_in_catalog, hf_cache_dir, hf_cached_path_in, hf_repo_folder, hf_resolve_url,
    hf_snapshots_newest_first, local_hf_copy, local_model_path, mirror_fallbacks,
    native_streaming_latency_kind, partial_path_of, rank_of, runs_on_cpu_only,
    tidy_top_level_catalog_files,
};
pub use download::{
    DOWNLOAD_STALL_TIMEOUT, DownloadConfig, DownloadEvent, DownloadProgress, HTTP_CONNECT_TIMEOUT,
    HttpDownloadOutcome, compute_sha256, download_http_resumable, download_model_to_path,
    verify_sha256,
};
pub use gguf::{
    CapabilityProbe, CapabilityProber, Compatibility, GgufError, GgufHeaderProber, GgufMetadata,
    GgufValue, KNOWN_ARCHES, parse_header,
};
pub use history::{
    DEFAULT_RETENTION_DAYS, DEFAULT_WRITER_QUEUE_CAPACITY, DailyStatsRow, DurationMetricSummary,
    HistoryEntry, HistorySearchHit, HistoryStore, HistoryWriter, LanguageSource, ModelBackendStats,
    MultiSttCandidate, NewHistoryEntry, NewStatisticsRun, PaginatedHistory,
    RecordingRetentionPeriod, StatisticsRange, StatisticsRunOrigin, StatisticsRunStatus,
    StatisticsSummary, StoredStatisticsRun, apply_migrations, build_fts_query, counted_word_count,
};
pub use recall::{
    AUDIO_SUBDIR, INDEX_FILE, NOTES_SUBDIR, RecallIndex, RecallNoteContent, RecallNoteMeta,
    RecallTagCount, RecallVaultInfo, VaultExportReport, append_to_markdown_file,
    append_to_note_any, attach_audio_file, create_note_any, delete_note, delete_note_any,
    export_decrypted_vault, list_notes, list_notes_any, lock_vault, read_note, read_note_any,
    rebuild_index, save_transcription_any, vault_info, write_note_any,
};
pub use recall_crypto::{
    DEFAULT_M_COST_KIB, DEFAULT_P_COST, DEFAULT_T_COST, EnableReport, KdfParams,
    MIN_PASSPHRASE_LEN, MasterKey, RecallEncryptionStatus, VaultKeyFile, disable, enable,
    is_encrypted, is_unlocked, key_file, read_encrypted_file, read_note_encrypted, session_lock,
    unlock, write_encrypted_file, write_note_encrypted,
};
