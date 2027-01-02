//! Real-time zero-allocation contract verification using a custom thread-local counting global
//! allocator.
//!
//! Proves that in steady state:
//! 1. `SpectrumAnalyzer::analyze` / `analyze_advanced` / parallel `LayerRunner` / live setters
//!    perform **0 heap allocations** across all presets, level modes, and Multi-FFT configurations.
//! 2. `TripleBuffer` publish/read (both raw values and full `ScopeFrame` + `FftFrame` driven by
//!    `ScopeEngine::ingest` + `ScopeEngine::publish`) perform **0 heap allocations**.
//! 3. The six real-time capture primitives perform **0 heap allocations**: `FrameResampler::push`
//!    (48 kHz -> 16 kHz), `StreamRouter::feed`, `ChunkTap::push`, `ConsumerVadGate::process_frame`,
//!    `PreRollRing` and `SpeechClock`.
//! 4. The capture consumer's `LiveMeterAtomics` update, and the UI's snapshot of it, perform
//!    **0 heap allocations**.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use fs_audio::biquad::ShelfEqParams;
use fs_audio::meter::LiveMeterAtomics;
use fs_audio::recorder::{
    ChunkTap, ConsumerVadGate, MAX_STREAM_SLOTS, PreRollRing, SpeechClock, StreamRouter,
    VadControls, VadPolicy,
};
use fs_audio::resampler::FrameResampler;
use fs_audio::scope::{ScopeConfig, ScopeEngine};
use fs_audio::spectrum::{
    Ballistics, DbReference, Level, MultiFft, OutputBins, Preset, SpectrumAnalyzer, SpectrumConfig,
    Weighting,
};
use fs_audio::triple_buffer::TripleBuffer;
use fs_core::traits::{FrameVad, VadDecision};

/// Counts heap allocations only on threads that explicitly opt in, keeping test harness threads
/// isolated from the measurement.
struct CountingAllocator;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Every call forwards directly to `std::alloc::System` with identical layout/pointer
// invariants; the counters are const-initialized thread-local `Cell`s that never allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ENABLED.with(Cell::get) {
            COUNT.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` contract for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` contract for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ENABLED.with(Cell::get) {
            COUNT.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: Caller upholds `GlobalAlloc::realloc` contract for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static COUNTED_ON_LENT_THREADS: AtomicUsize = AtomicUsize::new(0);

fn allocations_of(work: impl FnOnce()) -> usize {
    COUNT.with(|c| c.set(0));
    ENABLED.with(|e| e.set(true));
    work();
    ENABLED.with(|e| e.set(false));
    COUNT.with(Cell::get)
}

fn a_thread_for_each_task(task_count: usize, task: &(dyn Fn(usize) + Sync)) {
    let counting = ENABLED.with(Cell::get);
    ENABLED.with(|e| e.set(false));
    std::thread::scope(|scope| {
        for index in 0..task_count {
            scope.spawn(move || {
                COUNT.with(|c| c.set(0));
                ENABLED.with(|e| e.set(counting));
                task(index);
                ENABLED.with(|e| e.set(false));
                COUNTED_ON_LENT_THREADS.fetch_add(COUNT.with(Cell::get), Ordering::Relaxed);
            });
        }
    });
    ENABLED.with(|e| e.set(counting));
}

fn spectrum_configs() -> Vec<SpectrumConfig> {
    let db = Level::Db {
        reference: DbReference::FullScale,
        range_db: 80.0,
    };
    let hop_scaled = MultiFft {
        hop_scaled: true,
        ..MultiFft::all()
    };
    vec![
        SpectrumConfig::default(),
        SpectrumConfig {
            level: db,
            ..SpectrumConfig::default()
        },
        SpectrumConfig::default().with_preset(Preset::Visual60),
        SpectrumConfig::default().with_preset(Preset::Analysis),
        SpectrumConfig {
            multi_fft: Some(MultiFft::all()),
            ..SpectrumConfig::default()
        },
        SpectrumConfig {
            level: db,
            weighting: Weighting::A,
            ballistics: Some(Ballistics {
                attack_milliseconds: 10.0,
                release_milliseconds: 200.0,
            }),
            features: true,
            ..SpectrumConfig::default()
        },
        SpectrumConfig {
            multi_fft: Some(hop_scaled),
            features: true,
            ..SpectrumConfig::default()
        },
        SpectrumConfig {
            multi_fft: Some(MultiFft::all()),
            ..SpectrumConfig::default()
        }
        .with_preset(Preset::Analysis),
        SpectrumConfig {
            multi_fft: Some(hop_scaled),
            ..SpectrumConfig::default()
        }
        .with_preset(Preset::Visual120),
    ]
}

#[test]
fn spectrum_analyze_allocates_nothing_after_planning() {
    let input: Vec<f32> = (0..4096).map(|n| (n as f32 * 0.05).sin() * 0.5).collect();
    for config in spectrum_configs() {
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        analyzer.analyze(&input);
        let count = allocations_of(|| {
            for _ in 0..256 {
                analyzer.analyze_advanced(&input, Some(512));
            }
        });
        assert_eq!(count, 0, "{config:?}: {count} allocations in 256 frames");
    }
}

#[test]
fn spectrum_parallel_runner_allocates_nothing_on_any_thread() {
    let input: Vec<f32> = (0..4096).map(|n| (n as f32 * 0.05).sin() * 0.5).collect();
    for config in spectrum_configs() {
        let mut analyzer = SpectrumAnalyzer::new(config).expect("plan");
        analyzer.analyze_advanced_with_layer_runner(&input, None, &a_thread_for_each_task);
        COUNTED_ON_LENT_THREADS.store(0, Ordering::Relaxed);
        let here = allocations_of(|| {
            for _ in 0..32 {
                analyzer.analyze_advanced_with_layer_runner(
                    &input,
                    Some(512),
                    &a_thread_for_each_task,
                );
            }
        });
        let lent = COUNTED_ON_LENT_THREADS.load(Ordering::Relaxed);
        assert_eq!(
            (here, lent),
            (0, 0),
            "{config:?}: allocations on caller/lent threads"
        );
    }
}

#[test]
fn spectrum_live_setters_and_reset_allocate_nothing() {
    let input: Vec<f32> = (0..4096).map(|n| (n as f32 * 0.05).sin() * 0.5).collect();
    let mut analyzer = SpectrumAnalyzer::new(SpectrumConfig {
        features: true,
        ..SpectrumConfig::default()
    })
    .expect("plan");
    analyzer.analyze(&input);
    let levels = [
        Level::Db {
            reference: DbReference::FramePeak,
            range_db: 60.0,
        },
        Level::DbNormalized {
            reference: DbReference::FullScale,
            range_db: 90.0,
        },
        Level::Linear,
    ];
    let count = allocations_of(|| {
        for round in 0..32_u16 {
            for weighting in [Weighting::A, Weighting::Itu468, Weighting::Off] {
                analyzer.set_weighting(weighting);
                analyzer.analyze_advanced(&input, Some(512));
            }
            for level in levels {
                assert!(analyzer.set_level(level).is_ok());
                analyzer.analyze_advanced(&input, Some(512));
            }
            for ballistics in [
                Some(Ballistics {
                    attack_milliseconds: 10.0 + f32::from(round),
                    release_milliseconds: 200.0,
                }),
                None,
            ] {
                analyzer.set_ballistics(ballistics);
                analyzer.analyze_advanced(&input, Some(512));
            }
            analyzer.set_feature_band_edges_hertz([200.0 + f32::from(round), 5000.0]);
            analyzer.analyze_advanced(&input, Some(512));
            analyzer.reset();
            analyzer.analyze_advanced(&input, Some(512));
        }
    });
    assert_eq!(count, 0, "{count} allocations during live setter changes");
}

#[test]
fn triple_buffer_and_scope_engine_publish_read_allocate_nothing() {
    let spec_cfg = SpectrumConfig {
        sample_rate: 48_000.0,
        window_sample_count: 3175,
        fft_size: 4096,
        output_bins: OutputBins::Fixed(256),
        level: Level::Db {
            reference: DbReference::FullScale,
            range_db: 90.0,
        },
        ballistics: Some(Ballistics {
            attack_milliseconds: 10.0,
            release_milliseconds: 150.0,
        }),
        features: true,
        ..SpectrumConfig::default()
    };
    let scope_cfg = ScopeConfig {
        peak_hold: true,
        circular_bins: 48,
        eq: ShelfEqParams {
            enabled: true,
            high_gain_db: 4.0,
            low_gain_db: -2.0,
            ..ShelfEqParams::default()
        },
        ..ScopeConfig::default()
    };

    let mut engine = ScopeEngine::new(spec_cfg, scope_cfg).expect("plan");
    let (mut scope_tx, mut scope_rx) = TripleBuffer::new(|| engine.make_scope_frame());
    let (mut fft_tx, mut fft_rx) = TripleBuffer::new(|| engine.make_fft_frame());

    let chunk: Vec<f32> = (0..480)
        .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin() * 0.4)
        .collect();

    // Warm up all three triple-buffer slots so every slot is already populated.
    for t in 0..4_u64 {
        engine.ingest(&chunk, 48_000);
        engine.publish(t * 16, Some(&mut scope_tx), Some(&mut fft_tx));
        let _ = scope_rx.read();
        let _ = fft_rx.read();
    }

    let count = allocations_of(|| {
        for frame in 4..204_u64 {
            engine.ingest(&chunk, 48_000);
            engine.publish(frame * 16, Some(&mut scope_tx), Some(&mut fft_tx));
            let s = scope_rx.read();
            let f = fft_rx.read();
            std::hint::black_box((s.seq, s.bins.len(), f.seq, f.waterfall_row.len()));
        }
    });
    assert_eq!(
        count, 0,
        "ScopeEngine + TripleBuffer publish/read allocated {count} times in 200 frames"
    );
}

#[test]
fn frame_resampler_push_allocates_nothing_in_steady_state() {
    let mut resampler = FrameResampler::new(48_000, 16_000, Duration::from_millis(16));
    let chunk: Vec<f32> = (0..480)
        .map(|i| (std::f32::consts::TAU * 880.0 * i as f32 / 48_000.0).sin() * 0.3)
        .collect();

    // Warm up.
    for _ in 0..4 {
        resampler.push(&chunk, |frame| {
            std::hint::black_box(frame);
        });
    }

    let mut emitted_frames = 0_usize;
    let count = allocations_of(|| {
        for _ in 0..200 {
            resampler.push(&chunk, |frame| {
                emitted_frames += 1;
                std::hint::black_box(frame);
            });
        }
    });
    assert!(emitted_frames > 0);
    assert_eq!(
        count, 0,
        "FrameResampler::push allocated {count} times across 200 chunks"
    );
}

#[test]
fn stream_router_feed_allocates_nothing_in_steady_state() {
    // A small ring keeps the test light and reaches the overflow path quickly.
    let router = StreamRouter::new(1024);
    let mut receivers: Vec<_> = (0..MAX_STREAM_SLOTS)
        .map(|slot| router.open(slot as u8).expect("slot"))
        .collect();
    let frame = [0.25_f32; 256];
    let mut drained = Vec::with_capacity(1024);

    // Warm up: the first lock of a `std` mutex may allocate on some platforms.
    router.feed(&frame);
    for receiver in &mut receivers {
        receiver.drain_into(&mut drained, 1024);
        drained.clear();
    }

    let mut received = 0_usize;
    let count = allocations_of(|| {
        for round in 0..200 {
            router.feed(&frame);
            // Draining every eighth frame also overflows the four-frame rings.
            if round % 8 == 7 {
                for receiver in &mut receivers {
                    drained.clear();
                    received += receiver.drain_into(&mut drained, 1024);
                }
            }
        }
    });
    assert!(received > 0);
    assert!(receivers.iter().all(|receiver| receiver.overflowed()));
    assert_eq!(count, 0, "StreamRouter::feed allocated {count} times");
}

#[test]
fn chunk_tap_push_allocates_nothing_in_steady_state() {
    let tap = ChunkTap::with_capacity(1024);
    let token = tap.begin();
    let frame = [0.25_f32; 256];
    let mut out = Vec::with_capacity(1024);

    tap.push(&frame);
    tap.take_into(token, &mut out);

    let mut taken = 0_usize;
    let count = allocations_of(|| {
        for round in 0..200 {
            tap.push(&frame);
            if round % 8 == 7 {
                out.clear();
                taken += tap.take_into(token, &mut out);
            }
        }
    });
    assert!(taken > 0);
    assert!(tap.dropped_samples() > 0);
    assert_eq!(count, 0, "ChunkTap::push allocated {count} times");
}

struct PeakVad;

impl FrameVad for PeakVad {
    fn sample_rate(&self) -> u32 {
        16_000
    }

    fn frame_samples(&self) -> usize {
        256
    }

    fn process_frame(&mut self, frame: &[f32]) -> fs_core::Result<VadDecision> {
        let probability = frame.iter().fold(0.0_f32, |peak, &x| peak.max(x.abs()));
        Ok(VadDecision {
            is_speech: probability >= 0.5,
            probability,
        })
    }

    fn reset(&mut self) {}
}

#[test]
fn consumer_vad_gate_allocates_nothing_in_steady_state() {
    let controls = VadControls::new(0.5);
    controls.set_hangover_ms(64, 128);
    let mut gate = ConsumerVadGate::new(Box::new(PeakVad));
    let quiet = [0.1_f32; 256];
    let speech = [0.8_f32; 256];

    let mut onsets = 0_usize;
    let mut dropped = 0_usize;
    let count = allocations_of(|| {
        for round in 0..2000 {
            // 100 frames of silence fill the pre-roll ring, then 50 of speech flush it.
            let frame = if round % 150 < 100 { &quiet } else { &speech };
            if round % 600 == 599 {
                controls.set_enabled(false);
                controls.set_enabled(true);
            }
            match gate.process_frame(frame, &controls, VadPolicy::Streaming) {
                Ok(Some(kept)) => onsets += usize::from(kept.len() > frame.len()),
                Ok(None) => dropped += 1,
                Err(_) => unreachable!("PeakVad never fails"),
            }
        }
    });
    assert!(onsets > 1 && dropped > 0);
    assert_eq!(count, 0, "ConsumerVadGate allocated {count} times");
}

#[test]
fn pre_roll_ring_allocates_nothing_after_construction() {
    let mut ring = PreRollRing::new(48_000, Duration::from_secs(2));
    let chunk = [0.25_f32; 480];
    let mut out = Vec::with_capacity(ring.capacity());

    let mut drained = 0_usize;
    let count = allocations_of(|| {
        for round in 0..1000 {
            ring.push(&chunk);
            // Every 300 chunks the ring has wrapped.
            if round % 300 == 299 {
                out.clear();
                drained += ring.drain_into(&mut out);
            }
        }
        ring.clear();
    });
    assert_eq!(drained, 3 * ring.capacity());
    assert_eq!(count, 0, "PreRollRing allocated {count} times");
}

#[test]
fn live_meter_update_and_snapshot_allocate_nothing() {
    let meter = LiveMeterAtomics::new();
    let frame = [0.25_f32; 256];
    let count = allocations_of(|| {
        for round in 0..200 {
            meter.record_frame(&frame, if round % 2 == 0 { 0 } else { 512 }, 0.5, true);
            std::hint::black_box(meter.snapshot());
        }
    });
    assert!(meter.snapshot().kept_ms > 0);
    assert_eq!(count, 0, "LiveMeterAtomics allocated {count} times");
}

#[test]
fn speech_clock_allocates_nothing_after_construction() {
    let published = Arc::new(AtomicU64::new(0));
    let mut clock = SpeechClock::new(4, 500, 16, Arc::clone(&published));

    let mut reports = 0_usize;
    let count = allocations_of(|| {
        for _ in 0..4 {
            clock.reset(500);
            for round in 0..500 {
                reports += usize::from(clock.tick(round % 100 < 50).is_some());
            }
        }
    });
    assert!(reports > 0 && published.load(Ordering::Relaxed) > 0);
    assert_eq!(count, 0, "SpeechClock allocated {count} times");
}
