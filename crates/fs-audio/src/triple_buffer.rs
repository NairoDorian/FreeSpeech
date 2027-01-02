//! Wait-free single-producer / single-consumer triple buffer.
//!
//! Three pre-allocated slots rotate between three disjoint owners:
//! - **back**: exclusively owned by [`TripleBufferWriter`] (`input_mut`);
//! - **staging**: owned by the atomic state word (latest completed frame);
//! - **front**: exclusively owned by [`TripleBufferReader`] (`read` / `peek`).
//!
//! Zero mutexes and zero steady-state heap allocations: publishing is a single
//! `AtomicU8::swap(AcqRel)` and reading swaps only when the writer marked the
//! staging slot dirty. Latest always wins — a slow reader never stalls the
//! producer, and a fast producer never allocates.

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const INDEX_MASK: u8 = 0b11;
const DIRTY_BIT: u8 = 0b100;

#[repr(align(64))]
struct CachePadded<T>(T);

struct TripleBufferInner<T> {
    slots: [CachePadded<UnsafeCell<T>>; 3],
    /// Low 2 bits hold the staging slot index (`0`, `1`, or `2`); bit 2 (`DIRTY_BIT`) is set when
    /// the staging slot holds a frame the reader has not yet swapped into `front`.
    state: AtomicU8,
}

// SAFETY: `TripleBufferInner` enforces a strict invariant that at every instant the three slot
// indices `{back, staging, front}` form a permutation of `{0, 1, 2}`:
// - Only the unique `TripleBufferWriter` dereferences `slots[back]`, and only between `AcqRel`
//   swaps of `state`.
// - Only the unique `TripleBufferReader` dereferences `slots[front]`, and only between `AcqRel`
//   swaps of `state`.
// - Therefore no slot is ever accessed concurrently by two threads, and ownership transfer across
//   threads happens with `AcqRel` synchronization, which requires only `T: Send`.
unsafe impl<T: Send> Sync for TripleBufferInner<T> {}

/// Constructor namespace for creating a paired [`TripleBufferWriter`] and [`TripleBufferReader`].
pub struct TripleBuffer<T>(PhantomData<T>);

impl<T: Send> TripleBuffer<T> {
    /// Creates a triple buffer whose three slots are initialized by calling `init` three times.
    #[must_use]
    #[allow(clippy::new_ret_no_self)]
    pub fn new(mut init: impl FnMut() -> T) -> (TripleBufferWriter<T>, TripleBufferReader<T>) {
        let shared = Arc::new(TripleBufferInner {
            slots: [
                CachePadded(UnsafeCell::new(init())),
                CachePadded(UnsafeCell::new(init())),
                CachePadded(UnsafeCell::new(init())),
            ],
            // Initial permutation: writer owns 0, staging holds 1 (clean), reader owns 2.
            state: AtomicU8::new(1),
        });
        let writer = TripleBufferWriter {
            shared: Arc::clone(&shared),
            back: 0,
            _not_sync: PhantomData,
        };
        let reader = TripleBufferReader {
            shared,
            front: 2,
            _not_sync: PhantomData,
        };
        (writer, reader)
    }
}

impl<T: Default + Send> TripleBuffer<T> {
    /// Creates a triple buffer with three [`Default`] slots.
    #[must_use]
    pub fn with_default() -> (TripleBufferWriter<T>, TripleBufferReader<T>) {
        Self::new(T::default)
    }
}

/// Producer half of a [`TripleBuffer`]. Exclusively owns one slot at all times.
pub struct TripleBufferWriter<T> {
    shared: Arc<TripleBufferInner<T>>,
    back: u8,
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> TripleBufferWriter<T> {
    /// Mutable reference to the writer's private back buffer.
    ///
    /// Mutate this in place (reusing internal `Vec` capacities) and call [`Self::publish`] when
    /// the frame is complete.
    #[inline]
    pub fn input_mut(&mut self) -> &mut T {
        let idx = usize::from(self.back);
        // SAFETY: `self.back` is exclusively owned by this writer (disjoint from `staging` and
        // `front`), and `&mut self` guarantees unique access on this thread.
        unsafe { &mut *self.shared.slots[idx].0.get() }
    }

    /// Publishes the current back buffer into the staging slot and claims the previous staging
    /// slot as the new back buffer. Wait-free and allocation-free.
    #[inline]
    pub fn publish(&mut self) {
        let prev = self
            .shared
            .state
            .swap(self.back | DIRTY_BIT, Ordering::AcqRel);
        self.back = prev & INDEX_MASK;
    }

    /// Convenience helper: runs `fill` on [`Self::input_mut`] and immediately calls
    /// [`Self::publish`].
    #[inline]
    pub fn write(&mut self, fill: impl FnOnce(&mut T)) {
        fill(self.input_mut());
        self.publish();
    }
}

/// Consumer half of a [`TripleBuffer`]. Exclusively owns one slot at all times.
pub struct TripleBufferReader<T> {
    shared: Arc<TripleBufferInner<T>>,
    front: u8,
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> TripleBufferReader<T> {
    /// Returns `true` if the writer has published at least one frame not yet pulled into `front`.
    #[inline]
    #[must_use]
    pub fn has_update(&self) -> bool {
        (self.shared.state.load(Ordering::Acquire) & DIRTY_BIT) != 0
    }

    /// Swaps the latest published staging slot into `front` if dirty. Returns `true` if `front`
    /// was updated to a newer frame.
    #[inline]
    pub fn update(&mut self) -> bool {
        if (self.shared.state.load(Ordering::Relaxed) & DIRTY_BIT) == 0 {
            return false;
        }
        let prev = self.shared.state.swap(self.front, Ordering::AcqRel);
        self.front = prev & INDEX_MASK;
        debug_assert!((prev & DIRTY_BIT) != 0);
        true
    }

    /// Pulls the latest published frame (if any) into `front` and returns a shared reference to
    /// it. Wait-free and allocation-free.
    #[inline]
    pub fn read(&mut self) -> &T {
        let _ = self.update();
        self.peek()
    }

    /// Returns a reference to the current `front` slot without checking for newer frames.
    #[inline]
    #[must_use]
    pub fn peek(&self) -> &T {
        let idx = usize::from(self.front);
        // SAFETY: `self.front` is exclusively owned by this reader (disjoint from `staging` and
        // `back`), and `&self` does not mutate `self.front`.
        unsafe { &*self.shared.slots[idx].0.get() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_wins_and_reuses_slots_without_losing_updates() {
        let (mut tx, mut rx) = TripleBuffer::with_default();
        assert!(!rx.has_update());
        assert_eq!(*rx.peek(), 0_u64);

        // Writer publishes 5 frames before the reader ever reads.
        for v in 1..=5_u64 {
            tx.write(|slot| *slot = v);
        }
        assert!(rx.has_update());
        assert!(rx.update());
        assert_eq!(*rx.peek(), 5);
        assert!(!rx.has_update());
        assert!(!rx.update());

        // Single publish after a read.
        tx.write(|slot| *slot = 42);
        assert_eq!(*rx.read(), 42);
    }

    #[test]
    fn concurrent_stress_preserves_monotonicity_and_frame_integrity() {
        #[derive(Clone)]
        struct Frame {
            seq: u64,
            payload: Vec<u64>,
        }

        let (mut tx, mut rx) = TripleBuffer::new(|| Frame {
            seq: 0,
            payload: vec![0; 64],
        });

        let producer = std::thread::spawn(move || {
            for seq in 1..=20_000_u64 {
                tx.write(|frame| {
                    frame.seq = seq;
                    frame.payload.fill(seq ^ 0xA5A5_5A5A);
                });
            }
        });

        let mut last_seq = 0_u64;
        while last_seq < 20_000 {
            let frame = rx.read();
            assert!(
                frame.seq >= last_seq,
                "sequence went backwards: {} < {last_seq}",
                frame.seq
            );
            if frame.seq > 0 {
                let expected = frame.seq ^ 0xA5A5_5A5A;
                assert!(
                    frame.payload.iter().all(|&x| x == expected),
                    "torn frame observed at seq {}",
                    frame.seq
                );
            }
            last_seq = frame.seq;
        }
        producer.join().expect("producer finished");
        assert_eq!(rx.read().seq, 20_000);
    }
}
