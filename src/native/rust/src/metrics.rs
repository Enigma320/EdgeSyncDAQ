//! Runtime counters shared by daemon threads.

use std::sync::atomic::{AtomicU64, Ordering};

/// Counters for sensor samples, written frames, and frame drops.
#[derive(Default)]
pub struct Metrics {
    /// IMU rows written.
    pub imu: AtomicU64,
    /// Magnetometer rows written.
    pub mag: AtomicU64,
    /// Barometer rows written.
    pub bmp: AtomicU64,
    /// GNSS rows written.
    pub gps: AtomicU64,
    /// Board rows written.
    pub board: AtomicU64,
    /// Basler frames written.
    pub frames_m: AtomicU64,
    /// Thermal frames written.
    pub frames_t: AtomicU64,
    /// All frame drops (queue, encode, and write failures).
    pub frames_dropped: AtomicU64,
    /// Frame drops caused by a full queue.
    pub queue_drops: AtomicU64,
    /// Frame drops per camera (0=Basler, 1=LWIR).
    pub camera_drops: [AtomicU64; 2],
    /// Sensor samples dropped before the writer queue.
    pub sensors_dropped: AtomicU64,
}

/// Record one frame dropped after a grab or encode failure.
pub fn note_frame_drop(metrics: &Metrics) {
    metrics.frames_dropped.fetch_add(1, Ordering::Relaxed);
}

/// Record one frame dropped because a queue was full.
pub fn note_queue_drop(metrics: &Metrics) {
    note_frame_drop(metrics);
    metrics.queue_drops.fetch_add(1, Ordering::Relaxed);
}

fn note_camera_drop(metrics: &Metrics, cam_id: i32) {
    if let Some(slot) = metrics.camera_drops.get(cam_id as usize) {
        if cam_id == 0 || cam_id == 1 {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Record one frame drop and attribute it to a camera.
pub fn note_frame_drop_cam(metrics: &Metrics, cam_id: i32) {
    note_frame_drop(metrics);
    note_camera_drop(metrics, cam_id);
}

/// Record one queue drop and attribute it to a camera.
pub fn note_queue_drop_cam(metrics: &Metrics, cam_id: i32) {
    note_queue_drop(metrics);
    note_camera_drop(metrics, cam_id);
}
