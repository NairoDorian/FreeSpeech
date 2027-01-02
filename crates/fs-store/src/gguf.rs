//! Minimal, dependency-free GGUF metadata reader and capability probe.
//!
//! Parses ONLY the GGUF key/value header section — magic, version, counts, and
//! the `metadata_kv_count` key/value pairs before any tensor info or data. The
//! same parser handles both full files on disk and leading byte prefixes from
//! HTTP Range requests: a too-short buffer surfaces cleanly as
//! [`GgufError::Truncated`] instead of panicking.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// GGUF magic: ASCII bytes `"GGUF"` read as a little-endian `u32`.
const GGUF_MAGIC: u32 = 0x4655_4747;

// GGUF metadata value-type tags.
const T_UINT8: u32 = 0;
const T_INT8: u32 = 1;
const T_UINT16: u32 = 2;
const T_INT16: u32 = 3;
const T_UINT32: u32 = 4;
const T_INT32: u32 = 5;
const T_FLOAT32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_UINT64: u32 = 10;
const T_INT64: u32 = 11;
const T_FLOAT64: u32 = 12;

/// Sanity caps so malformed/garbage bytes cannot cause huge allocations or
/// unbounded "need more bytes" hints.
const MAX_STRING_LEN: usize = 64 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 16 * 1024 * 1024;
const MAX_STORED_ARRAY_LEN: u64 = 4096;
const MAX_KV_COUNT: u64 = 1_000_000;

/// Architecture strings `transcribe-cpp` can load (`general.architecture`).
/// Unknown architectures still parse and surface as
/// [`Compatibility::MaybeIncompatible`].
pub const KNOWN_ARCHES: &[&str] = &[
    "whisper",
    "parakeet",
    "qwen3_asr",
    "voxtral",
    "voxtral_realtime",
    "cohere",
    "cohere_asr",
    "cohere_v2",
    "canary",
    "canary_qwen",
    "moonshine",
    "moonshine_streaming",
    "sensevoice",
    "gigaam",
    "granite",
    "granite_speech",
    "granite_nar",
    "granite_speech_nar",
    "granite_speech5_ctc",
    "funasr_nano",
    "medasr",
    "moss",
    "tinyasr",
    "sortformer",
    "nemotron3_diar",
    "ecapa_tdnn",
    "sava",
    "silero_vad",
    "smart_turn",
];

// GGUF metadata keys written for ASR models.
const KEY_ARCH: &str = "general.architecture";
const KEY_AUDIOCPP_FAMILY: &str = "audiocpp.model_spec.family";
const KEY_NAME: &str = "general.name";
const KEY_VARIANT: &str = "stt.variant";
const KEY_LANGUAGES: &str = "general.languages";
const KEY_CAP_STREAMING: &str = "stt.capability.streaming";
const KEY_CAP_TRANSLATE: &str = "stt.capability.translate";
const KEY_CAP_LANG_DETECT: &str = "stt.capability.lang_detect";
const PROBE_KEYS: &[&str] = &[
    KEY_ARCH,
    KEY_AUDIOCPP_FAMILY,
    KEY_NAME,
    KEY_VARIANT,
    KEY_LANGUAGES,
    KEY_CAP_STREAMING,
    KEY_CAP_TRANSLATE,
    KEY_CAP_LANG_DETECT,
];

/// A parsed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// Interpret the value as a string slice, if it is one.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Interpret the value as a boolean, accepting small integer encodings.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::U8(v) => Some(*v != 0),
            Self::I8(v) => Some(*v != 0),
            Self::U32(v) => Some(*v != 0),
            Self::I32(v) => Some(*v != 0),
            _ => None,
        }
    }

    /// Interpret the value as an array of strings (e.g. `general.languages`).
    #[must_use]
    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(items) => items
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => None,
        }
    }
}

/// Parsed front-of-file metadata of a GGUF model.
#[derive(Debug, Clone)]
pub struct GgufMetadata {
    /// Requested key/value metadata pairs, keyed by their GGUF key.
    pub kv: HashMap<String, GgufValue>,
}

impl GgufMetadata {
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(GgufValue::as_str)
    }

    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(GgufValue::as_bool)
    }

    #[must_use]
    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        self.kv.get(key).and_then(GgufValue::as_string_array)
    }
}

/// Why a GGUF header parse did not produce metadata.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    /// Not a GGUF file (bad magic).
    #[error("not a GGUF file")]
    NotGguf,
    /// Unsupported GGUF version (only v2 and v3 are supported).
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    /// Buffer ended before the metadata section finished.
    #[error("buffer truncated, need at least {needed} bytes")]
    Truncated { needed: usize },
    /// Header contents were malformed beyond simple truncation.
    #[error("malformed GGUF: {0}")]
    Malformed(&'static str),
}

/// Forward-only cursor reporting EOF as [`GgufError::Truncated`].
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn truncated(&self, more: usize) -> GgufError {
        GgufError::Truncated {
            needed: self.pos.saturating_add(more),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::Malformed("length overflow"))?;
        if end > self.buf.len() {
            return Err(self.truncated(n));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string_len(&mut self) -> Result<usize, GgufError> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| GgufError::Malformed("string length too large"))?;
        if len > MAX_STRING_LEN {
            return Err(GgufError::Malformed("string length too large"));
        }
        Ok(len)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.string_len()?;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let len = self.string_len()?;
        self.take(len)?;
        Ok(())
    }
}

fn read_value(cur: &mut ByteCursor<'_>, value_type: u32) -> Result<GgufValue, GgufError> {
    Ok(match value_type {
        T_UINT8 => GgufValue::U8(cur.take(1)?[0]),
        T_INT8 => GgufValue::I8(cur.take(1)?[0] as i8),
        T_UINT16 => {
            let b = cur.take(2)?;
            GgufValue::U16(u16::from_le_bytes([b[0], b[1]]))
        }
        T_INT16 => {
            let b = cur.take(2)?;
            GgufValue::I16(i16::from_le_bytes([b[0], b[1]]))
        }
        T_UINT32 => GgufValue::U32(cur.u32()?),
        T_INT32 => GgufValue::I32(cur.u32()? as i32),
        T_FLOAT32 => GgufValue::F32(f32::from_bits(cur.u32()?)),
        T_BOOL => GgufValue::Bool(cur.take(1)?[0] != 0),
        T_STRING => GgufValue::String(cur.string()?),
        T_UINT64 => GgufValue::U64(cur.u64()?),
        T_INT64 => GgufValue::I64(cur.u64()? as i64),
        T_FLOAT64 => GgufValue::F64(f64::from_bits(cur.u64()?)),
        T_ARRAY => {
            let elem_type = cur.u32()?;
            if elem_type == T_ARRAY {
                return Err(GgufError::Malformed("nested arrays are not allowed"));
            }
            let len = cur.u64()?;
            if len > MAX_ARRAY_LEN {
                return Err(GgufError::Malformed("array length too large"));
            }
            if len > MAX_STORED_ARRAY_LEN {
                return Err(GgufError::Malformed("stored array length too large"));
            }
            let mut items = Vec::with_capacity(len.min(1024) as usize);
            for _ in 0..len {
                items.push(read_value(cur, elem_type)?);
            }
            GgufValue::Array(items)
        }
        _ => return Err(GgufError::Malformed("unknown value type")),
    })
}

fn scalar_size(value_type: u32) -> Option<usize> {
    match value_type {
        T_UINT8 | T_INT8 | T_BOOL => Some(1),
        T_UINT16 | T_INT16 => Some(2),
        T_UINT32 | T_INT32 | T_FLOAT32 => Some(4),
        T_UINT64 | T_INT64 | T_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_value(cur: &mut ByteCursor<'_>, value_type: u32) -> Result<(), GgufError> {
    if let Some(size) = scalar_size(value_type) {
        cur.take(size)?;
        return Ok(());
    }

    match value_type {
        T_STRING => cur.skip_string(),
        T_ARRAY => {
            let elem_type = cur.u32()?;
            if elem_type == T_ARRAY {
                return Err(GgufError::Malformed("nested arrays are not allowed"));
            }
            let len = cur.u64()?;
            if len > MAX_ARRAY_LEN {
                return Err(GgufError::Malformed("array length too large"));
            }

            if let Some(size) = scalar_size(elem_type) {
                let bytes = usize::try_from(len)
                    .ok()
                    .and_then(|n| n.checked_mul(size))
                    .ok_or(GgufError::Malformed("length overflow"))?;
                cur.take(bytes)?;
            } else if elem_type == T_STRING {
                for _ in 0..len {
                    cur.skip_string()?;
                }
            } else {
                return Err(GgufError::Malformed("unknown array element type"));
            }
            Ok(())
        }
        _ => Err(GgufError::Malformed("unknown value type")),
    }
}

/// Parse the GGUF metadata header from `bytes`, retaining only `wanted_keys`.
/// Stops early once every requested key has been read.
pub fn parse_header(bytes: &[u8], wanted_keys: &[&str]) -> Result<GgufMetadata, GgufError> {
    let mut cur = ByteCursor::new(bytes);

    let magic = cur.u32()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::NotGguf);
    }
    let version = cur.u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    // Skip tensor count.
    cur.u64()?;
    let kv_count = cur.u64()?;
    if kv_count > MAX_KV_COUNT {
        return Err(GgufError::Malformed("absurd metadata kv count"));
    }

    let mut kv = HashMap::with_capacity(wanted_keys.len());
    for _ in 0..kv_count {
        let key = cur.string()?;
        let value_type = cur.u32()?;
        if wanted_keys.contains(&key.as_str()) {
            let value = read_value(&mut cur, value_type)?;
            kv.insert(key, value);
            if kv.len() == wanted_keys.len() {
                break;
            }
        } else {
            skip_value(&mut cur, value_type)?;
        }
    }

    Ok(GgufMetadata { kv })
}

/// Compatibility verdict judged from a GGUF header before loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Compatibility {
    /// Parsed as GGUF and architecture is listed in [`KNOWN_ARCHES`].
    Compatible,
    /// Parsed as GGUF, but architecture is unknown to us.
    MaybeIncompatible,
    /// Not a usable GGUF file (bad magic, unsupported version, malformed).
    Unsupported,
    /// Not probed yet.
    #[default]
    Unknown,
}

/// Capabilities surfaced in model UIs. `None` means unknown until loaded.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CapabilityProbe {
    pub verdict: Compatibility,
    pub display_name: Option<String>,
    pub architecture: Option<String>,
    pub variant: Option<String>,
    pub languages: Option<Vec<String>>,
    pub supports_streaming: Option<bool>,
    pub supports_translation: Option<bool>,
    pub supports_language_detect: Option<bool>,
}

impl CapabilityProbe {
    /// A probe for a file that could not be parsed as a usable GGUF.
    #[must_use]
    pub fn unsupported() -> Self {
        Self {
            verdict: Compatibility::Unsupported,
            ..Default::default()
        }
    }

    /// Build a probe from parsed GGUF header metadata.
    #[must_use]
    pub fn from_metadata(meta: &GgufMetadata) -> Self {
        let raw_arch = meta.get_str(KEY_ARCH);
        let is_r2t2_pkg = raw_arch == Some("audiocpp")
            && meta.get_str(KEY_AUDIOCPP_FAMILY) == Some("confucius4_r2t2");
        let architecture = if is_r2t2_pkg {
            Some("qwen3_asr".to_owned())
        } else {
            raw_arch.map(str::to_owned)
        };
        let verdict = match architecture.as_deref() {
            Some(arch) if KNOWN_ARCHES.contains(&arch) => Compatibility::Compatible,
            _ => Compatibility::MaybeIncompatible,
        };
        Self {
            verdict,
            display_name: meta.get_str(KEY_NAME).map(str::to_owned),
            architecture,
            variant: meta.get_str(KEY_VARIANT).map(str::to_owned),
            languages: meta.get_string_array(KEY_LANGUAGES),
            supports_streaming: meta
                .get_bool(KEY_CAP_STREAMING)
                .or(is_r2t2_pkg.then_some(true)),
            supports_translation: meta
                .get_bool(KEY_CAP_TRANSLATE)
                .or(is_r2t2_pkg.then_some(false)),
            supports_language_detect: meta
                .get_bool(KEY_CAP_LANG_DETECT)
                .or(is_r2t2_pkg.then_some(true)),
        }
    }
}

/// Reads model capabilities from a local GGUF file's header.
pub trait CapabilityProber: Send + Sync {
    fn probe_file(&self, path: &Path) -> CapabilityProbe;
}

/// Pure-Rust capability prober backed by [`parse_header`].
pub struct GgufHeaderProber;

impl CapabilityProber for GgufHeaderProber {
    fn probe_file(&self, path: &Path) -> CapabilityProbe {
        match read_header_metadata(path) {
            Ok(meta) => CapabilityProbe::from_metadata(&meta),
            Err(_) => CapabilityProbe::unsupported(),
        }
    }
}

/// Read just enough of `path` to parse its GGUF metadata header without
/// loading tensor data, growing the read prefix geometrically when needed.
pub fn read_header_metadata(path: &Path) -> Result<GgufMetadata, GgufError> {
    const INITIAL_PREFIX: usize = 64 << 10; // 64 KiB
    const MAX_PREFIX: usize = 24 << 20; // 24 MiB

    fn read_prefix(path: &Path, size: usize) -> std::io::Result<Vec<u8>> {
        let mut file = std::fs::File::open(path)?;
        let mut buf = vec![0u8; size];
        let mut filled = 0;
        while filled < buf.len() {
            match file.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        buf.truncate(filled);
        Ok(buf)
    }

    let mut size = INITIAL_PREFIX;
    loop {
        let buf = read_prefix(path, size).map_err(|_| GgufError::Malformed("cannot read file"))?;
        let read_len = buf.len();
        match parse_header(&buf, PROBE_KEYS) {
            Ok(meta) => return Ok(meta),
            Err(GgufError::Truncated { needed }) => {
                if read_len < size {
                    return Err(GgufError::Malformed("file shorter than its header"));
                }
                let next = needed.max(size.saturating_mul(2)).min(MAX_PREFIX);
                if next <= size {
                    return Err(GgufError::Truncated { needed });
                }
                size = next;
            }
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_value(out: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::Bool(b) => {
                out.extend_from_slice(&T_BOOL.to_le_bytes());
                out.push(u8::from(*b));
            }
            GgufValue::String(s) => {
                out.extend_from_slice(&T_STRING.to_le_bytes());
                push_str(out, s);
            }
            GgufValue::Array(items) => {
                out.extend_from_slice(&T_ARRAY.to_le_bytes());
                out.extend_from_slice(&T_STRING.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for it in items {
                    if let GgufValue::String(s) = it {
                        push_str(out, s);
                    }
                }
            }
            _ => unimplemented!("test builder only supports Bool, String, and string Array"),
        }
    }

    pub(crate) fn build_gguf(kvs: &[(&str, GgufValue)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            push_str(&mut out, k);
            write_value(&mut out, v);
        }
        out
    }

    #[test]
    fn parses_basic_kv() {
        let data = build_gguf(&[
            ("general.architecture", GgufValue::String("whisper".into())),
            ("stt.capability.translate", GgufValue::Bool(true)),
            (
                "general.languages",
                GgufValue::Array(vec![
                    GgufValue::String("en".into()),
                    GgufValue::String("de".into()),
                ]),
            ),
        ]);
        let meta = parse_header(
            &data,
            &[
                "general.architecture",
                "stt.capability.translate",
                "general.languages",
            ],
        )
        .unwrap();
        assert_eq!(meta.get_str("general.architecture"), Some("whisper"));
        assert_eq!(meta.get_bool("stt.capability.translate"), Some(true));
        assert_eq!(
            meta.get_string_array("general.languages"),
            Some(vec!["en".to_owned(), "de".to_owned()])
        );
        assert_eq!(meta.get_str("missing.key"), None);
    }

    #[test]
    fn rejects_non_gguf_and_reports_truncation() {
        assert!(matches!(
            parse_header(b"not a gguf file", &["general.architecture"]),
            Err(GgufError::NotGguf)
        ));
        assert!(matches!(
            parse_header(&[], &["general.architecture"]),
            Err(GgufError::Truncated { .. })
        ));
        let data = build_gguf(&[("general.architecture", GgufValue::String("whisper".into()))]);
        let err = parse_header(&data[..data.len() - 3], &["general.architecture"]).unwrap_err();
        assert!(matches!(err, GgufError::Truncated { needed } if needed >= data.len() - 3));
    }

    #[test]
    fn stops_after_wanted_keys_and_skips_unwanted_arrays() {
        let mut data = build_gguf(&[("general.architecture", GgufValue::String("whisper".into()))]);
        data[16..24].copy_from_slice(&2u64.to_le_bytes());
        push_str(&mut data, "tokenizer.ggml.tokens");
        data.extend_from_slice(&T_ARRAY.to_le_bytes());
        data.extend_from_slice(&T_STRING.to_le_bytes());
        data.extend_from_slice(&MAX_ARRAY_LEN.to_le_bytes());
        let meta = parse_header(&data, &["general.architecture"]).unwrap();
        assert_eq!(meta.get_str("general.architecture"), Some("whisper"));

        let mut skipped = Vec::new();
        skipped.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        skipped.extend_from_slice(&3u32.to_le_bytes());
        skipped.extend_from_slice(&0u64.to_le_bytes());
        skipped.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut skipped, "unwanted.bytes");
        skipped.extend_from_slice(&T_ARRAY.to_le_bytes());
        skipped.extend_from_slice(&T_UINT8.to_le_bytes());
        skipped.extend_from_slice(&(MAX_STORED_ARRAY_LEN + 1).to_le_bytes());
        skipped.extend(std::iter::repeat_n(
            0u8,
            (MAX_STORED_ARRAY_LEN + 1) as usize,
        ));
        push_str(&mut skipped, "general.architecture");
        skipped.extend_from_slice(&T_STRING.to_le_bytes());
        push_str(&mut skipped, "tinyasr");
        let meta = parse_header(&skipped, &["general.architecture"]).unwrap();
        assert_eq!(meta.get_str("general.architecture"), Some("tinyasr"));
        assert_eq!(meta.kv.len(), 1);
    }

    #[test]
    fn probe_handles_known_unknown_and_r2t2() {
        let mut kv = HashMap::new();
        kv.insert(
            "general.architecture".to_owned(),
            GgufValue::String("parakeet".into()),
        );
        kv.insert(
            "general.name".to_owned(),
            GgufValue::String("Parakeet Unified EN 0.6B".into()),
        );
        kv.insert("stt.capability.streaming".to_owned(), GgufValue::Bool(true));
        let probe = CapabilityProbe::from_metadata(&GgufMetadata { kv });
        assert_eq!(probe.verdict, Compatibility::Compatible);
        assert_eq!(probe.supports_streaming, Some(true));
        assert_eq!(probe.supports_translation, None);

        let mut unknown = HashMap::new();
        unknown.insert(
            "general.architecture".to_owned(),
            GgufValue::String("llama".into()),
        );
        assert_eq!(
            CapabilityProbe::from_metadata(&GgufMetadata { kv: unknown }).verdict,
            Compatibility::MaybeIncompatible
        );

        let mut r2t2 = HashMap::new();
        r2t2.insert(
            "general.architecture".to_owned(),
            GgufValue::String("audiocpp".into()),
        );
        r2t2.insert(
            "audiocpp.model_spec.family".to_owned(),
            GgufValue::String("confucius4_r2t2".into()),
        );
        let probe = CapabilityProbe::from_metadata(&GgufMetadata { kv: r2t2 });
        assert_eq!(probe.verdict, Compatibility::Compatible);
        assert_eq!(probe.architecture.as_deref(), Some("qwen3_asr"));
        assert_eq!(probe.supports_streaming, Some(true));
        assert_eq!(probe.supports_language_detect, Some(true));
        assert_eq!(probe.supports_translation, Some(false));
    }

    #[test]
    fn probe_file_reads_tinyasr_header_from_disk() {
        let dir = std::env::temp_dir().join(format!("fs-store-gguf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tinyasr-fr-de-Q8_0.gguf");
        let bytes = build_gguf(&[
            ("general.architecture", GgufValue::String("tinyasr".into())),
            ("stt.capability.streaming", GgufValue::Bool(true)),
            ("stt.capability.lang_detect", GgufValue::Bool(false)),
            (
                "general.languages",
                GgufValue::Array(vec![
                    GgufValue::String("fr".into()),
                    GgufValue::String("de".into()),
                ]),
            ),
        ]);
        std::fs::write(&file, &bytes).unwrap();
        let probe = GgufHeaderProber.probe_file(&file);
        assert_eq!(probe.verdict, Compatibility::Compatible);
        assert_eq!(probe.architecture.as_deref(), Some("tinyasr"));
        assert_eq!(probe.supports_streaming, Some(true));
        assert_eq!(probe.supports_language_detect, Some(false));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
