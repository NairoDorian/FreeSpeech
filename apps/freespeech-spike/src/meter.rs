//! Lock-free 48-band meter triple buffer (pure safe Rust, zero mutexes, zero steady-state alloc).
//!
//! Producer writes exclusively into `write_idx`, then atomically swaps it into the middle slot
//! with `NEW_DATA` set (`Ordering::AcqRel`). Consumer checks `NEW_DATA` with `Ordering::Acquire`
//! and atomically swaps its `read_idx` with the middle slot (`Ordering::AcqRel`). Because each
//! slot is represented by atomic scalars and ownership passes exclusively through `state.swap`,
//! the protocol is formally race-free and tear-free with zero `unsafe` code.

use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

/// Fixed number of frequency bands painted by the native overlay meter.
pub const BAND_COUNT: usize = 48;

/// Bit mask for the middle slot index (0, 1, or 2) inside [`TripleBuffer`]'s atomic state byte.
const SLOT_MASK: u8 = 0b11;
/// Flag set when the middle slot holds a frame not yet claimed by the consumer.
const NEW_DATA: u8 = 0b100;

/// Single snapshot of the 48-band live audio meter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScopeFrame {
    /// Normalized band magnitudes in `[0.0, 1.0]`.
    pub bands: [f32; BAND_COUNT],
    /// Normalized peak level in `[0.0, 1.0]`.
    pub peak: f32,
    /// Whether voice activity detection is currently open.
    pub vad_active: bool,
    /// Strictly monotonically increasing producer sequence number.
    pub seq: u64,
}

impl Default for ScopeFrame {
    fn default() -> Self {
        Self {
            bands: [0.0; BAND_COUNT],
            peak: 0.0,
            vad_active: false,
            seq: 0,
        }
    }
}

/// Safe atomic storage slot backing a [`TripleBuffer`] without `UnsafeCell`.
pub trait AtomicSlot: Copy + Default + Send + Sync + 'static {
    /// Internal slot representation using exclusively atomic primitives.
    type Storage: Send + Sync;

    /// Allocate a zero-initialized atomic storage slot.
    fn new_storage() -> Self::Storage;

    /// Write `value` into a slot exclusively owned by the producer.
    fn store_slot(storage: &Self::Storage, value: &Self);

    /// Read a value from a slot exclusively owned by the consumer.
    fn load_slot(storage: &Self::Storage) -> Self;

    /// Extract the monotonic sequence number used to suppress spurious UI refreshes.
    fn seq(value: &Self) -> u64;
}

/// Atomic scalar backing for one [`ScopeFrame`] slot.
pub struct ScopeFrameStorage {
    bands: [AtomicU32; BAND_COUNT],
    peak: AtomicU32,
    vad_active: AtomicBool,
    seq: AtomicU64,
}

impl AtomicSlot for ScopeFrame {
    type Storage = ScopeFrameStorage;

    fn new_storage() -> Self::Storage {
        ScopeFrameStorage {
            bands: std::array::from_fn(|_| AtomicU32::new(0)),
            peak: AtomicU32::new(0),
            vad_active: AtomicBool::new(false),
            seq: AtomicU64::new(0),
        }
    }

    fn store_slot(storage: &Self::Storage, value: &Self) {
        for (dst, &src) in storage.bands.iter().zip(value.bands.iter()) {
            dst.store(src.to_bits(), Ordering::Relaxed);
        }
        storage.peak.store(value.peak.to_bits(), Ordering::Relaxed);
        storage
            .vad_active
            .store(value.vad_active, Ordering::Relaxed);
        storage.seq.store(value.seq, Ordering::Relaxed);
    }

    fn load_slot(storage: &Self::Storage) -> Self {
        let bands =
            std::array::from_fn(|i| f32::from_bits(storage.bands[i].load(Ordering::Relaxed)));
        Self {
            bands,
            peak: f32::from_bits(storage.peak.load(Ordering::Relaxed)),
            vad_active: storage.vad_active.load(Ordering::Relaxed),
            seq: storage.seq.load(Ordering::Relaxed),
        }
    }

    fn seq(value: &Self) -> u64 {
        value.seq
    }
}

/// Shared lock-free 3-slot single-producer / single-consumer triple buffer.
pub struct TripleBuffer<T: AtomicSlot> {
    slots: [T::Storage; 3],
    /// Low 2 bits = index of the middle slot; bit 2 = [`NEW_DATA`].
    state: AtomicU8,
    _marker: PhantomData<fn() -> T>,
}

impl<T: AtomicSlot> TripleBuffer<T> {
    /// Allocate a triple buffer and split it into its exclusive writer and reader handles.
    pub fn split() -> (BufferWriter<T>, BufferReader<T>) {
        let shared = Arc::new(Self {
            slots: [T::new_storage(), T::new_storage(), T::new_storage()],
            // Middle slot starts at 0 with NEW_DATA clear; writer owns 1, reader owns 2.
            state: AtomicU8::new(0),
            _marker: PhantomData,
        });
        let writer = BufferWriter {
            shared: Arc::clone(&shared),
            write_idx: 1,
        };
        let reader = BufferReader {
            shared,
            read_idx: 2,
            current: T::default(),
            last_seq: 0,
        };
        (writer, reader)
    }
}

/// Exclusive producer end of a [`TripleBuffer`].
pub struct BufferWriter<T: AtomicSlot> {
    shared: Arc<TripleBuffer<T>>,
    write_idx: u8,
}

impl<T: AtomicSlot> BufferWriter<T> {
    /// Publish `frame` as the newest snapshot.
    ///
    /// Never blocks and never allocates; if the consumer has not yet read the previous snapshot,
    /// the middle slot is overwritten (latest-wins semantics).
    pub fn publish(&mut self, frame: &T) {
        T::store_slot(&self.shared.slots[usize::from(self.write_idx)], frame);
        let prev = self
            .shared
            .state
            .swap(self.write_idx | NEW_DATA, Ordering::AcqRel);
        self.write_idx = prev & SLOT_MASK;
    }
}

/// Exclusive consumer end of a [`TripleBuffer`].
pub struct BufferReader<T: AtomicSlot> {
    shared: Arc<TripleBuffer<T>>,
    read_idx: u8,
    current: T,
    last_seq: u64,
}

impl<T: AtomicSlot> BufferReader<T> {
    /// Pull the newest published frame if available.
    ///
    /// Returns `true` **only** when a new frame was published **and** its `seq` strictly advanced
    /// beyond the last observed sequence number.
    pub fn refresh(&mut self) -> bool {
        if (self.shared.state.load(Ordering::Acquire) & NEW_DATA) == 0 {
            return false;
        }
        // SPSC invariant: only this reader ever clears NEW_DATA, so `swap` observes NEW_DATA == 1.
        let prev = self.shared.state.swap(self.read_idx, Ordering::AcqRel);
        self.read_idx = prev & SLOT_MASK;
        let next = T::load_slot(&self.shared.slots[usize::from(self.read_idx)]);
        let seq = T::seq(&next);
        if seq > self.last_seq {
            self.current = next;
            self.last_seq = seq;
            true
        } else {
            false
        }
    }

    /// Borrow the latest frame accepted by [`Self::refresh`].
    pub fn current(&self) -> &T {
        &self.current
    }

    /// Last accepted sequence number (`0` before the first frame with `seq > 0`).
    #[allow(dead_code)]
    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }
}

/// Producer handle specialized for [`ScopeFrame`].
pub type MeterWriter = BufferWriter<ScopeFrame>;

/// Consumer handle specialized for [`ScopeFrame`].
pub type MeterReader = BufferReader<ScopeFrame>;

/// Construct a lock-free `(MeterWriter, MeterReader)` pair for the 48-band overlay meter.
pub fn meter_channel() -> (MeterWriter, MeterReader) {
    TripleBuffer::<ScopeFrame>::split()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with(seq: u64, fill: f32, vad_active: bool) -> ScopeFrame {
        ScopeFrame {
            bands: [fill; BAND_COUNT],
            peak: fill,
            vad_active,
            seq,
        }
    }

    #[test]
    fn initial_refresh_is_false_and_zeroed() {
        let (_writer, mut reader) = meter_channel();
        assert!(!reader.refresh());
        assert_eq!(reader.last_seq(), 0);
        assert_eq!(reader.current(), &ScopeFrame::default());
    }

    #[test]
    fn publish_then_refresh_advances_once_with_no_spurious_refreshes() {
        let (mut writer, mut reader) = meter_channel();
        let f1 = frame_with(1, 0.42, true);
        writer.publish(&f1);

        assert!(reader.refresh());
        assert_eq!(reader.current(), &f1);
        assert_eq!(reader.last_seq(), 1);

        // Repeated refreshes without a new publish must return false.
        assert!(!reader.refresh());
        assert!(!reader.refresh());
        assert_eq!(reader.current(), &f1);
    }

    #[test]
    fn stale_or_duplicate_seq_does_not_refresh() {
        let (mut writer, mut reader) = meter_channel();
        writer.publish(&frame_with(5, 0.5, true));
        assert!(reader.refresh());

        // Same sequence number: suppressed.
        writer.publish(&frame_with(5, 0.9, false));
        assert!(!reader.refresh());
        assert_eq!(reader.last_seq(), 5);
        assert!((reader.current().peak - 0.5).abs() < f32::EPSILON);

        // Older sequence number: suppressed.
        writer.publish(&frame_with(3, 0.1, false));
        assert!(!reader.refresh());
        assert_eq!(reader.last_seq(), 5);

        // Strictly newer sequence number: accepted.
        let newer = frame_with(6, 0.75, true);
        writer.publish(&newer);
        assert!(reader.refresh());
        assert_eq!(reader.current(), &newer);
    }

    #[test]
    fn latest_wins_when_producer_laps_consumer() {
        let (mut writer, mut reader) = meter_channel();
        for seq in 1..=25u64 {
            writer.publish(&frame_with(seq, (seq as f32) / 25.0, seq.is_multiple_of(2)));
        }

        assert!(reader.refresh());
        assert_eq!(reader.last_seq(), 25);
        assert!((reader.current().peak - 1.0).abs() < f32::EPSILON);
        assert!(!reader.current().vad_active);
        assert!(!reader.refresh());
    }

    #[test]
    fn multithreaded_publish_read_is_ordered_and_tear_free() {
        const TOTAL: u64 = 50_000;
        let (mut writer, mut reader) = meter_channel();

        let producer = std::thread::spawn(move || {
            for seq in 1..=TOTAL {
                let val = (seq % 1000) as f32 / 1000.0;
                let mut bands = [0.0; BAND_COUNT];
                for (i, slot) in bands.iter_mut().enumerate() {
                    *slot = val + (i as f32) * 0.0001;
                }
                writer.publish(&ScopeFrame {
                    bands,
                    peak: seq as f32,
                    vad_active: seq.is_multiple_of(2),
                    seq,
                });
            }
        });

        let mut prev_seq = 0u64;
        let mut observed = 0usize;
        while prev_seq < TOTAL {
            if reader.refresh() {
                let frame = reader.current();
                assert!(
                    frame.seq > prev_seq,
                    "sequence moved backwards: {prev_seq} -> {}",
                    frame.seq
                );
                let expected_base = (frame.seq % 1000) as f32 / 1000.0;
                for (i, &band) in frame.bands.iter().enumerate() {
                    let expected = expected_base + (i as f32) * 0.0001;
                    assert!(
                        (band - expected).abs() < 1e-6,
                        "torn band {i} at seq {}: got {band}, expected {expected}",
                        frame.seq
                    );
                }
                assert!(
                    (frame.peak - frame.seq as f32).abs() < f32::EPSILON,
                    "torn peak at seq {}: got {}",
                    frame.seq,
                    frame.peak
                );
                assert_eq!(frame.vad_active, frame.seq.is_multiple_of(2));
                prev_seq = frame.seq;
                observed += 1;
            } else {
                std::hint::spin_loop();
            }
        }

        producer.join().expect("producer thread panicked");
        assert!(observed >= 1);
    }
}
