//! `bench`: latency and real-time factor of one model on one recording. One
//! warm-up run is discarded, as in the `bench:stt` workflow.

use std::path::PathBuf;

use anyhow::Result;
use serde::Serialize;

use crate::commands::{Session, audio_ms, print_json, print_line, read_audio};

#[derive(Debug, PartialEq, Eq)]
pub struct BenchRequest {
    pub path: PathBuf,
    pub model: Option<String>,
    pub language: Option<String>,
    pub runs: u32,
    pub json: bool,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Timings {
    pub runs_ms: Vec<u64>,
    pub mean_ms: f64,
    pub min_ms: u64,
    pub max_ms: u64,
    /// Mean processing time over audio duration; below 1 is faster than real time.
    pub rtf: f64,
}

#[derive(Debug, Serialize)]
pub struct BenchSummary {
    pub file: PathBuf,
    pub model: String,
    pub backend: String,
    pub arch: String,
    pub audio_ms: u64,
    pub load_ms: u64,
    pub warmup_ms: u64,
    #[serde(flatten)]
    pub timings: Timings,
    /// The last run's text, to spot accuracy changes between engines.
    pub text: String,
}

pub fn timings(runs_ms: Vec<u64>, audio_ms: u64) -> Timings {
    let count = runs_ms.len().max(1) as f64;
    let mean_ms = runs_ms.iter().sum::<u64>() as f64 / count;
    Timings {
        min_ms: runs_ms.iter().copied().min().unwrap_or(0),
        max_ms: runs_ms.iter().copied().max().unwrap_or(0),
        rtf: mean_ms / audio_ms.max(1) as f64,
        mean_ms,
        runs_ms,
    }
}

pub fn summary_text(summary: &BenchSummary) -> String {
    let t = &summary.timings;
    format!(
        "{} on {} ({})\naudio {} ms, load {} ms, warm-up {} ms\n\
         {} runs: mean {:.1} ms, min {} ms, max {} ms, RTF {:.3}",
        summary.model,
        summary.backend,
        summary.arch,
        summary.audio_ms,
        summary.load_ms,
        summary.warmup_ms,
        t.runs_ms.len(),
        t.mean_ms,
        t.min_ms,
        t.max_ms,
        t.rtf
    )
}

pub fn run(request: &BenchRequest) -> Result<()> {
    let samples = read_audio(&request.path)?;
    let session = Session::open(request.model.as_deref(), request.language.as_deref())?;
    let (_, _, warmup_ms) = session.transcribe(&samples)?;
    let mut runs_ms = Vec::new();
    let mut text = String::new();
    for _ in 0..request.runs {
        let (heard, _, elapsed) = session.transcribe(&samples)?;
        runs_ms.push(elapsed);
        text = heard;
    }
    let audio = audio_ms(&samples);
    let summary = BenchSummary {
        file: request.path.clone(),
        model: session.model.clone(),
        backend: session.backend_used(),
        arch: session.arch.clone(),
        audio_ms: audio,
        load_ms: session.load_ms,
        warmup_ms,
        timings: timings(runs_ms, audio),
        text,
    };
    if request.json {
        print_json(&summary)
    } else {
        print_line(summary_text(&summary));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timings_summarise_the_measured_runs() {
        let t = timings(vec![100, 300, 200], 2_000);
        assert_eq!((t.min_ms, t.max_ms), (100, 300));
        assert!((t.mean_ms - 200.0).abs() < 1e-9);
        assert!((t.rtf - 0.1).abs() < 1e-9);
        let empty = timings(Vec::new(), 0);
        assert_eq!((empty.min_ms, empty.max_ms), (0, 0));
        assert!(empty.rtf.abs() < 1e-9);
    }

    #[test]
    fn the_summary_is_flat_json_and_readable_text() {
        let summary = BenchSummary {
            file: "a.wav".into(),
            model: "m".to_owned(),
            backend: "cpu".to_owned(),
            arch: "whisper".to_owned(),
            audio_ms: 1_000,
            load_ms: 10,
            warmup_ms: 60,
            timings: timings(vec![50], 1_000),
            text: "hello".to_owned(),
        };
        let value = serde_json::to_value(&summary).unwrap();
        assert_eq!(value["runs_ms"], serde_json::json!([50]));
        assert_eq!(value["rtf"], 0.05);
        assert!(value.get("timings").is_none());
        assert!(summary_text(&summary).contains("1 runs: mean 50.0 ms"));
    }
}
