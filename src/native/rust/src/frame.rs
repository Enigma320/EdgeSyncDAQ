//! Owned frame packet passed between capture, encoding, and persistence.

use crate::slab_pool::Slot;

/// Owned frame payload living in a slab-pool slot.
pub struct FramePacket {
    /// Camera identifier: 0 for Basler, 1 for LWIR.
    pub cam_id: i32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Ideal capture timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// Delta to the previous frame in nanoseconds.
    pub delta_ns: i64,
    /// Delivery latency in nanoseconds.
    pub delivery_ns: i64,
    /// Whether the frame is flagged as a timestamp outlier.
    pub is_outlier: bool,
    /// Whether the payload is 16-bit monochrome for PNG encoding.
    pub mono16: bool,
    /// Whether the payload is already MJPG for pass-through.
    pub mjpeg: bool,
    /// Whether the payload is 3-channel BGR for JPEG encoding.
    pub bgr: bool,
    /// Valid payload length in bytes.
    pub payload_size: usize,
    /// Owning slab slot.
    pub slot: Option<Slot>,
}

impl FramePacket {
    /// Create an empty packet bound to one slot.
    pub fn new(cam_id: i32, width: u32, height: u32, ts_ns: i64, slot: Slot) -> Self {
        Self {
            cam_id,
            width,
            height,
            ts_ns,
            delta_ns: 0,
            delivery_ns: 0,
            is_outlier: false,
            mono16: false,
            mjpeg: false,
            bgr: false,
            payload_size: 0,
            slot: Some(slot),
        }
    }

    /// Return whether this packet owns a non-empty payload.
    pub fn valid(&self) -> bool {
        self.slot.is_some() && self.payload_size > 0
    }

    /// Return the valid payload bytes.
    pub fn data_slice(&self) -> &[u8] {
        match self.slot.as_ref() {
            Some(slot) if self.payload_size <= slot.len() => &slot.as_slice()[..self.payload_size],
            _ => &[],
        }
    }

    /// Return the payload pointer for FFI calls.
    pub fn data_ptr(&self) -> *const u8 {
        match self.slot.as_ref() {
            Some(slot) => slot.as_ptr(),
            None => std::ptr::null(),
        }
    }

}
