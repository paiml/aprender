//! Lock-free single-producer single-consumer (SPSC) telemetry ring buffer.

use core::cell::UnsafeCell;
use core::fmt;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::{CachePadded, SequencedTrainEvent};

/// Fixed slot capacity of the telemetry SPSC ring (4,096 × 128 B = 512 KiB).
pub const RING_CAPACITY: usize = 4096;
const RING_MASK: usize = RING_CAPACITY - 1;
const _: () = assert!(RING_CAPACITY.is_power_of_two());

/// Returned by [`SpscProducer::try_push`] when the ring is full.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RingFull<T>(pub T);

impl<T> RingFull<T> {
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> fmt::Display for RingFull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("telemetry SPSC ring buffer is full")
    }
}

impl<T: fmt::Debug> std::error::Error for RingFull<T> {}

struct RingInner<T> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    dropped: CachePadded<AtomicU64>,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: `RingInner<T>` owns heap-allocated `T` values moved across threads via `Arc`,
// so transferring ownership of `RingInner<T>` across threads requires only `T: Send`.
#[allow(unsafe_code)]
unsafe impl<T: Send> Send for RingInner<T> {}
// SAFETY: Single producer writes each slot then publishes `tail` (`Release`), single consumer
// reads `tail` (`Acquire`) before reading the slot and publishes `head` (`Release`), so slots
// are never aliased concurrently and `&T` is never shared across threads (`T: Send` suffices).
#[allow(unsafe_code)]
unsafe impl<T: Send> Sync for RingInner<T> {}

impl<T> Drop for RingInner<T> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let mut head = *self.head.get_mut();
        let tail = *self.tail.get_mut();
        while head != tail {
            // SAFETY: `Drop` runs with `&mut self` after both producer and consumer have
            // dropped, and every slot in wrapping range `[head..tail)` is initialized.
            unsafe { (*self.slots[head & RING_MASK].get()).assume_init_drop() };
            head = head.wrapping_add(1);
        }
    }
}

/// Non-blocking single producer for the telemetry SPSC ring.
pub struct SpscProducer<T = SequencedTrainEvent> {
    inner: Arc<RingInner<T>>,
    local_tail: usize,
    cached_head: usize,
}

/// Non-blocking single consumer for the telemetry SPSC ring.
pub struct SpscConsumer<T = SequencedTrainEvent> {
    inner: Arc<RingInner<T>>,
    local_head: usize,
    cached_tail: usize,
}

/// Allocates a heap-backed 4,096-slot SPSC ring for [`SequencedTrainEvent`].
#[must_use]
pub fn spsc_ring() -> (SpscProducer, SpscConsumer) {
    spsc_ring_typed()
}

/// Allocates a heap-backed 4,096-slot SPSC ring for any element type `T`.
#[must_use]
pub fn spsc_ring_typed<T>() -> (SpscProducer<T>, SpscConsumer<T>) {
    let mut slots = Vec::with_capacity(RING_CAPACITY);
    slots.resize_with(RING_CAPACITY, || UnsafeCell::new(MaybeUninit::uninit()));
    let inner = Arc::new(RingInner {
        head: CachePadded::new(AtomicUsize::new(0)),
        tail: CachePadded::new(AtomicUsize::new(0)),
        dropped: CachePadded::new(AtomicU64::new(0)),
        slots: slots.into_boxed_slice(),
    });
    let producer = SpscProducer {
        inner: Arc::clone(&inner),
        local_tail: 0,
        cached_head: 0,
    };
    let consumer = SpscConsumer {
        inner,
        local_head: 0,
        cached_tail: 0,
    };
    (producer, consumer)
}

impl<T> SpscProducer<T> {
    #[must_use]
    pub const fn capacity(&self) -> usize {
        RING_CAPACITY
    }

    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.inner.dropped.load(Ordering::Acquire)
    }

    /// Attempts to enqueue `value` without blocking; increments `dropped` on full ring.
    #[allow(unsafe_code)]
    pub fn try_push(&mut self, value: T) -> Result<(), RingFull<T>> {
        if self.local_tail.wrapping_sub(self.cached_head) == RING_CAPACITY {
            self.cached_head = self.inner.head.load(Ordering::Acquire);
            if self.local_tail.wrapping_sub(self.cached_head) == RING_CAPACITY {
                self.inner.dropped.fetch_add(1, Ordering::Relaxed);
                return Err(RingFull(value));
            }
        }
        let slot = &self.inner.slots[self.local_tail & RING_MASK];
        // SAFETY: `local_tail - cached_head < RING_CAPACITY` with `Acquire` load of `head`,
        // so the consumer has finished reading this slot and cannot access it until `tail` advances.
        unsafe { (*slot.get()).write(value) };
        self.local_tail = self.local_tail.wrapping_add(1);
        self.inner.tail.store(self.local_tail, Ordering::Release);
        Ok(())
    }
}

impl<T> SpscConsumer<T> {
    #[must_use]
    pub const fn capacity(&self) -> usize {
        RING_CAPACITY
    }

    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.inner.dropped.load(Ordering::Acquire)
    }

    /// Atomically returns and clears the cumulative dropped-event count (`swap(0, AcqRel)`).
    #[must_use]
    pub fn take_dropped(&self) -> u64 {
        self.inner.dropped.swap(0, Ordering::AcqRel)
    }

    /// Attempts to dequeue the oldest event without blocking.
    #[allow(unsafe_code)]
    #[must_use]
    pub fn try_pop(&mut self) -> Option<T> {
        if self.local_head == self.cached_tail {
            self.cached_tail = self.inner.tail.load(Ordering::Acquire);
            if self.local_head == self.cached_tail {
                return None;
            }
        }
        let slot = &self.inner.slots[self.local_head & RING_MASK];
        // SAFETY: `local_head != cached_tail` after `Acquire` load of `tail`, so the producer
        // has initialized this slot and will not overwrite it until `head` advances past it.
        let value = unsafe { (*slot.get()).assume_init_read() };
        self.local_head = self.local_head.wrapping_add(1);
        self.inner.head.store(self.local_head, Ordering::Release);
        Some(value)
    }
}
