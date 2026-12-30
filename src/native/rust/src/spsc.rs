//! Wait-free single-producer single-consumer ring buffers.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Cache-line padded wrapper.
#[repr(align(64))]
struct CachePadded<T> {
    value: T,
}

impl<T> CachePadded<T> {
    fn new(value: T) -> Self {
        Self { value }
    }
}

/// Lock-free bounded single-producer single-consumer queue.
#[repr(align(64))]
pub struct Spsc<T> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
}

// SAFETY: the ring transfers ownership of T between threads through atomics;
// T must be Send to move across threads.
unsafe impl<T: Send> Send for Spsc<T> {}
// SAFETY: push and pop synchronize through Acquire/Release head and tail
// indices, so each slot has one logical owner at a time.
unsafe impl<T: Send> Sync for Spsc<T> {}

impl<T> Spsc<T> {
    /// Allocate a queue with at least `min_capacity` slots (rounded to a power of two).
    pub fn new(min_capacity: usize) -> Self {
        let capacity = min_capacity.max(1).next_power_of_two();
        let mut buffer = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            buffer.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CachePadded::new(AtomicUsize::new(0)),
            tail: CachePadded::new(AtomicUsize::new(0)),
            buffer: buffer.into_boxed_slice(),
            mask: capacity - 1,
        }
    }


    /// Return the current number of queued elements.
    pub fn len(&self) -> usize {
        let head = self.head.value.load(Ordering::Acquire);
        let tail = self.tail.value.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Return whether the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Push one element, returning it back when the queue is full.
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let head = self.head.value.load(Ordering::Relaxed);
        let tail = self.tail.value.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.buffer.len() {
            return Err(value);
        }
        let index = head & self.mask;
        let slot = &self.buffer[index];
        // SAFETY: the single producer owns this slot between tail and head and
        // has exclusive access until the Release store publishes it.
        unsafe {
            slot.get().write(MaybeUninit::new(value));
        }
        self.head.value.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop one element when available.
    pub fn try_pop(&self) -> Option<T> {
        let tail = self.tail.value.load(Ordering::Relaxed);
        let head = self.head.value.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let index = tail & self.mask;
        let slot = &self.buffer[index];
        // SAFETY: the Acquire load observed the producer's Release store, so
        // this slot is initialized and now owned by the single consumer.
        let value = unsafe { slot.get().read().assume_init() };
        self.tail.value.store(tail.wrapping_add(1), Ordering::Release);
        Some(value)
    }
}

impl<T> Drop for Spsc<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}
