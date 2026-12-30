//! Basler acA1920-155um capture with Pylon C-ABI shim and HIL fallback.

use crate::error::{DaqError, Result};
use crate::frame::FramePacket;
use crate::slab_pool::SlabPool;

const BASLER_WIDTH: u32 = 1920;
const BASLER_HEIGHT: u32 = 1200;

/// Minimum-observed-offset clock estimator for camera timestamps.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClockOffsetEstimator {
    min_offset_ns: Option<i64>,
    observations: u64,
}

impl ClockOffsetEstimator {
    /// Create an empty estimator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe one offset between host and device timestamps.
    pub fn observe(&mut self, offset_ns: i64) -> i64 {
        self.observations = self.observations.saturating_add(1);
        let estimate = match self.min_offset_ns {
            Some(current) if current <= offset_ns => current,
            _ => offset_ns,
        };
        self.min_offset_ns = Some(estimate);
        estimate
    }

    /// Return the current minimum offset estimate.
    pub fn estimate_ns(&self) -> Option<i64> {
        self.min_offset_ns
    }

    /// Return the number of observations.
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Forget previous observations.
    pub fn reset(&mut self) {
        self.min_offset_ns = None;
        self.observations = 0;
    }
}

/// Basler camera handler with hardware and deterministic HIL paths.
#[cfg_attr(not(have_pylon), allow(dead_code))]
pub struct BaslerHandler {
    opened: bool,
    width: u32,
    height: u32,
}

impl BaslerHandler {
    /// Open the first Basler camera in Mono8 free-run mode.
    pub fn open() -> Result<Self> {
        #[cfg(have_pylon)]
        {
            // SAFETY: the shim owns its Pylon runtime state and takes no pointers.
            if unsafe { pylon::edgesync_pylon_init() } != 0 {
                return Err(DaqError::Camera("Pylon runtime init failed".into()));
            }
            // SAFETY: all arguments are plain scalar values.
            if unsafe { pylon::edgesync_pylon_open(BASLER_WIDTH as i32, BASLER_HEIGHT as i32, 0.0) }
                != 0
            {
                return Err(DaqError::Camera("Pylon camera open failed".into()));
            }
            Ok(Self {
                opened: true,
                width: BASLER_WIDTH,
                height: BASLER_HEIGHT,
            })
        }
        #[cfg(not(have_pylon))]
        {
            Err(DaqError::Camera(format!(
                "Basler Pylon SDK not available for {BASLER_WIDTH}x{BASLER_HEIGHT}; use --hil or build with --features pylon"
            )))
        }
    }

    /// Grab one Mono8 frame into a slab slot.
    pub fn grab(&mut self, pool: &SlabPool, ts_ns: i64) -> Result<FramePacket> {
        if !self.opened {
            return Err(DaqError::Camera("Basler camera is not open".into()));
        }
        #[cfg(have_pylon)]
        {
            let slot = pool
                .acquire()
                .ok_or_else(|| DaqError::Camera("basler slab pool exhausted".into()))?;
            let mut packet = FramePacket::new(0, self.width, self.height, ts_ns, slot);
            let slot_ref = packet
                .slot
                .as_mut()
                .ok_or_else(|| DaqError::Camera("missing basler slot".into()))?;
            let mut size: u64 = 0;
            let mut camera_timestamp: u64 = 0;
            // SAFETY: the slot pointer is valid for slot.len() bytes and the
            // scalar out-pointers are valid for the duration of the call.
            let rc = unsafe {
                pylon::edgesync_pylon_grab(
                    slot_ref.as_mut_ptr(),
                    slot_ref.len() as u64,
                    &mut size,
                    &mut camera_timestamp,
                )
            };
            if rc != 0 || size == 0 || size as usize > slot_ref.len() {
                return Err(DaqError::Camera("Pylon grab failed".into()));
            }
            packet.payload_size = size as usize;
            let _ = camera_timestamp;
            Ok(packet)
        }
        #[cfg(not(have_pylon))]
        {
            let _ = (pool, ts_ns);
            Err(DaqError::Camera("Pylon backend is not compiled in".into()))
        }
    }

    /// Close the camera and Pylon runtime.
    pub fn close(&mut self) {
        if self.opened {
            #[cfg(have_pylon)]
            {
                // SAFETY: the shim is initialized and takes no pointers.
                let _ = unsafe { pylon::edgesync_pylon_close() };
            }
            self.opened = false;
        }
    }

    /// Build one deterministic 8-bit Mono HIL frame.
    pub fn make_hil_frame(
        index: u64,
        width: u32,
        height: u32,
        seed: i64,
        ts_ns: i64,
        pool: &SlabPool,
    ) -> Option<FramePacket> {
        let bytes = (width as usize).checked_mul(height as usize)?;
        let mut slot = pool.acquire()?;
        if bytes > slot.len() {
            return None;
        }
        let seed_byte = (seed as u64 & 0xFF) as u32;
        let pixels = &mut slot.as_mut_slice()[..bytes];
        let mut offset = 0usize;
        for y in 0..height {
            for x in 0..width {
                pixels[offset] = ((index as u32 * 3 + x * 5 + y * 7 + seed_byte) & 0xFF) as u8;
                offset += 1;
            }
        }
        let mut packet = FramePacket::new(0, width, height, ts_ns, slot);
        packet.payload_size = bytes;
        Some(packet)
    }
}

impl Drop for BaslerHandler {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(have_pylon)]
mod pylon {
    use std::ffi::c_void;

    extern "C" {
        pub fn edgesync_pylon_init() -> i32;
        pub fn edgesync_pylon_open(width: i32, height: i32, fps: f64) -> i32;
        pub fn edgesync_pylon_grab(
            out: *mut u8,
            capacity: u64,
            size: *mut u64,
            timestamp_ns: *mut u64,
        ) -> i32;
        pub fn edgesync_pylon_close() -> i32;
        pub fn edgesync_pylon_shutdown() -> i32;
    }

    #[allow(dead_code)]
    fn _touch_shutdown() {
        // SAFETY: shutdown takes no arguments and is idempotent in the shim.
        let _ = unsafe { edgesync_pylon_shutdown() };
        let _ = std::mem::size_of::<*mut c_void>();
    }
}
