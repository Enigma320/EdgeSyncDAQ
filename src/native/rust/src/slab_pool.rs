//! Page-aligned, pre-faulted slab pool with RAII slot ownership.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::error::{DaqError, Result};

const PAGE_SIZE: usize = 4096;

struct PoolInner {
    base: NonNull<u8>,
    slot_size: usize,
    slot_count: usize,
    free: Mutex<Vec<usize>>,
}

// SAFETY: the allocation is owned exclusively by PoolInner; shared access only
// exposes disjoint slots handed out under the free-list mutex.
unsafe impl Send for PoolInner {}
// SAFETY: access to slots is synchronized by the free-list mutex and Slot
// ownership, and Slot mutable access requires &mut self.
unsafe impl Sync for PoolInner {}

impl Drop for PoolInner {
    fn drop(&mut self) {
        let Some(total) = self.slot_size.checked_mul(self.slot_count) else {
            return;
        };
        if let Ok(layout) = Layout::from_size_align(total, PAGE_SIZE) {
            // SAFETY: the pointer came from alloc_zeroed with the same layout.
            unsafe {
                dealloc(self.base.as_ptr(), layout);
            }
        }
    }
}

/// Cloneable pool of fixed-size page-aligned slots.
#[derive(Clone)]
pub struct SlabPool {
    inner: Arc<PoolInner>,
}

impl SlabPool {
    /// Allocate `slot_count` zeroed page-aligned slots of `slot_size` bytes.
    pub fn new(slot_size: usize, slot_count: usize) -> Result<Self> {
        if slot_count == 0 {
            return Err(DaqError::Config("slab slot count must be positive".into()));
        }
        let rounded = slot_size
            .max(1)
            .checked_add(PAGE_SIZE - 1)
            .map(|value| value / PAGE_SIZE * PAGE_SIZE)
            .ok_or_else(|| DaqError::Config("slab slot size overflow".into()))?;
        let total = rounded
            .checked_mul(slot_count)
            .ok_or_else(|| DaqError::Config("slab pool size overflow".into()))?;
        let layout = Layout::from_size_align(total, PAGE_SIZE)
            .map_err(|_| DaqError::Config("invalid slab layout".into()))?;
        // SAFETY: layout has non-zero size and valid alignment; alloc_zeroed
        // pre-faults and zeroes every page of the pool.
        let raw = unsafe { alloc_zeroed(layout) };
        let base = NonNull::new(raw)
            .ok_or_else(|| DaqError::Config("slab pool allocation failed".into()))?;
        let free: Vec<usize> = (0..slot_count).rev().collect();
        Ok(Self {
            inner: Arc::new(PoolInner {
                base,
                slot_size: rounded,
                slot_count,
                free: Mutex::new(free),
            }),
        })
    }

    /// Return the rounded slot size in bytes.
    pub fn slot_size(&self) -> usize {
        self.inner.slot_size
    }

    /// Return the total pool bytes.
    pub fn total_bytes(&self) -> usize {
        self.inner.slot_size * self.inner.slot_count
    }

    /// Return the number of currently free slots.
    pub fn free_count(&self) -> usize {
        self.inner.free.lock().map(|list| list.len()).unwrap_or(0)
    }

    /// Acquire one slot, or `None` when the pool is exhausted.
    pub fn acquire(&self) -> Option<Slot> {
        let index = {
            let mut free = self.inner.free.lock().ok()?;
            free.pop()?
        };
        Some(Slot {
            inner: Arc::clone(&self.inner),
            index,
        })
    }
}

/// RAII ownership handle for one pool slot.
pub struct Slot {
    inner: Arc<PoolInner>,
    index: usize,
}

impl Slot {
    /// Return the slot base pointer.
    pub fn as_ptr(&self) -> *const u8 {
        // SAFETY: index is within the allocated pool and owned by this slot.
        unsafe { self.inner.base.as_ptr().add(self.index * self.inner.slot_size) }
    }

    /// Return the slot base pointer for writes.
    pub fn as_mut_ptr(&self) -> *mut u8 {
        // SAFETY: index is within the allocated pool and owned by this slot.
        unsafe { self.inner.base.as_ptr().add(self.index * self.inner.slot_size) }
    }

    /// Return the slot size in bytes.
    pub fn len(&self) -> usize {
        self.inner.slot_size
    }

    /// Return whether the slot has zero capacity (always false for valid pools).
    pub fn is_empty(&self) -> bool {
        self.inner.slot_size == 0
    }

    /// Borrow the initialized slot bytes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: allocation is valid for slot_size bytes for the slot lifetime.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.inner.slot_size) }
    }

    /// Mutably borrow the slot bytes.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: &mut self guarantees unique access to this slot's bytes.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.inner.slot_size) }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Ok(mut free) = self.inner.free.lock() {
            free.push(self.index);
        }
    }
}
