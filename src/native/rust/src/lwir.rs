//! DatumVision Ivaster LWIR capture using Linux V4L2 MMAP and deterministic HIL.

use std::fs::OpenOptions;
use std::io;
use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::ptr;

use crate::error::{DaqError, Result};
use crate::frame::FramePacket;
use crate::slab_pool::SlabPool;

const O_RDWR: i32 = 0x2;
const O_NONBLOCK: i32 = 0x800;
const VIDIOC_S_FMT: usize = 0xC0D0_5605;
const VIDIOC_REQBUFS: usize = 0xC014_5608;
const VIDIOC_QUERYBUF: usize = 0xC058_5609;
const VIDIOC_QBUF: usize = 0xC058_560F;
const VIDIOC_DQBUF: usize = 0xC058_5611;
const VIDIOC_STREAMON: usize = 0x4004_5612;
const VIDIOC_STREAMOFF: usize = 0x4004_5613;
const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_MEMORY_MMAP: u32 = 1;
const V4L2_FIELD_ANY: u32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

const FOURCC_MJPG: u32 = 0x4750_4A4D;
const FOURCC_Y16: u32 = 0x2036_3159;
const FOURCC_YUYV: u32 = 0x5659_5559;
const FOURCC_GREY: u32 = 0x5945_5247;
const BUFFER_COUNT: u32 = 4;
const DEFAULT_WIDTH: u32 = 640;
const DEFAULT_HEIGHT: u32 = 480;
const LWIR_FORMAT_BUFFER_SIZE: usize = 208;
const LWIR_REQUEST_BUFFERS_SIZE: usize = 20;
const LWIR_BUFFER_SIZE: usize = 88;

extern "C" {
    fn ioctl(fd: RawFd, request: usize, ...) -> i32;
    fn close(fd: RawFd) -> i32;
    fn mmap(
        address: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: RawFd,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(address: *mut std::ffi::c_void, length: usize) -> i32;
}

fn write_u32(buffer: &mut [u8], offset: usize, value: u32) {
    if let Some(slice) = buffer.get_mut(offset..offset + 4) {
        slice.copy_from_slice(&value.to_le_bytes());
    }
}

fn read_u32(buffer: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    if let Some(slice) = buffer.get(offset..offset + 4) {
        bytes.copy_from_slice(slice);
    }
    u32::from_le_bytes(bytes)
}

struct MmapBuffer {
    pointer: *mut u8,
    length: usize,
}

impl Drop for MmapBuffer {
    fn drop(&mut self) {
        if !self.pointer.is_null() && self.length > 0 {
            // SAFETY: pointer and length came from a successful mmap call.
            unsafe {
                munmap(self.pointer.cast(), self.length);
            }
        }
    }
}

/// V4L2 MMAP camera handler for the LWIR thermal camera.
pub struct LwirHandler {
    fd: RawFd,
    buffers: Vec<MmapBuffer>,
    width: u32,
    height: u32,
    pixel_format: u32,
}

impl LwirHandler {
    /// Open `/dev/video0`, configure Y16/MJPG/YUYV/GREY, and start streaming.
    pub fn open(device: &str) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_RDWR | O_NONBLOCK)
            .open(device)
            .map_err(|error| DaqError::Camera(format!("cannot open {device}: {error}")))?;
        let fd = file.into_raw_fd();
        let formats = [FOURCC_Y16, FOURCC_MJPG, FOURCC_YUYV, FOURCC_GREY];
        let mut selected_width = DEFAULT_WIDTH;
        let mut selected_height = DEFAULT_HEIGHT;
        let mut selected_format = FOURCC_Y16;
        let mut configured = false;
        for format in formats {
            let mut fmt = [0u8; LWIR_FORMAT_BUFFER_SIZE];
            write_u32(&mut fmt, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE);
            write_u32(&mut fmt, 8, DEFAULT_WIDTH);
            write_u32(&mut fmt, 12, DEFAULT_HEIGHT);
            write_u32(&mut fmt, 16, format);
            write_u32(&mut fmt, 20, V4L2_FIELD_ANY);
            // SAFETY: fd is valid and fmt is a 208-byte v4l2_format buffer.
            let rc = unsafe { ioctl(fd, VIDIOC_S_FMT, fmt.as_mut_ptr()) };
            if rc == 0 {
                selected_width = read_u32(&fmt, 8).max(1);
                selected_height = read_u32(&fmt, 12).max(1);
                selected_format = read_u32(&fmt, 16);
                configured = true;
                break;
            }
        }
        if !configured {
            // SAFETY: fd was returned by into_raw_fd and is owned here.
            unsafe {
                close(fd);
            }
            return Err(DaqError::Camera("V4L2 VIDIOC_S_FMT failed".into()));
        }
        let mut request = [0u8; LWIR_REQUEST_BUFFERS_SIZE];
        write_u32(&mut request, 0, BUFFER_COUNT);
        write_u32(&mut request, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE);
        write_u32(&mut request, 8, V4L2_MEMORY_MMAP);
        // SAFETY: fd is valid and request is a v4l2_requestbuffers buffer.
        if unsafe { ioctl(fd, VIDIOC_REQBUFS, request.as_mut_ptr()) } != 0 {
            // SAFETY: fd is owned and open.
            unsafe {
                close(fd);
            }
            return Err(DaqError::Camera("V4L2 VIDIOC_REQBUFS failed".into()));
        }
        let count = read_u32(&request, 0).clamp(1, BUFFER_COUNT);
        let mut buffers = Vec::new();
        for index in 0..count {
            let mut query = [0u8; LWIR_BUFFER_SIZE];
            write_u32(&mut query, 0, index);
            write_u32(&mut query, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE);
            write_u32(&mut query, 60, V4L2_MEMORY_MMAP);
            // SAFETY: fd is valid and query is a v4l2_buffer buffer.
            if unsafe { ioctl(fd, VIDIOC_QUERYBUF, query.as_mut_ptr()) } != 0 {
                drop(buffers);
                // SAFETY: fd is owned and open.
                unsafe {
                    close(fd);
                }
                return Err(DaqError::Camera("V4L2 VIDIOC_QUERYBUF failed".into()));
            }
            let length = read_u32(&query, 72) as usize;
            let offset = read_u32(&query, 64) as i64;
            // SAFETY: mmap with a valid fd, length and offset returns a mapping.
            let pointer = unsafe {
                mmap(ptr::null_mut(), length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset)
            };
            if pointer.is_null() || pointer as isize == -1 {
                drop(buffers);
                // SAFETY: fd is owned and open.
                unsafe {
                    close(fd);
                }
                return Err(DaqError::Camera("V4L2 mmap failed".into()));
            }
            buffers.push(MmapBuffer {
                pointer: pointer.cast::<u8>(),
                length,
            });
            let mut queue_buffer = [0u8; LWIR_BUFFER_SIZE];
            write_u32(&mut queue_buffer, 0, index);
            write_u32(&mut queue_buffer, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE);
            write_u32(&mut queue_buffer, 60, V4L2_MEMORY_MMAP);
            // SAFETY: fd is valid and queue_buffer is a v4l2_buffer buffer.
            let rc = unsafe { ioctl(fd, VIDIOC_QBUF, queue_buffer.as_mut_ptr()) };
            if rc != 0 {
                drop(buffers);
                // SAFETY: fd is owned and open.
                unsafe {
                    close(fd);
                }
                return Err(DaqError::Camera("V4L2 VIDIOC_QBUF failed".into()));
            }
        }
        let stream_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        // SAFETY: fd is valid and stream_type points to the buffer type.
        if unsafe { ioctl(fd, VIDIOC_STREAMON, &stream_type) } != 0 {
            drop(buffers);
            // SAFETY: fd is owned and open.
            unsafe {
                close(fd);
            }
            return Err(DaqError::Camera("V4L2 VIDIOC_STREAMON failed".into()));
        }
        Ok(Self {
            fd,
            buffers,
            width: selected_width,
            height: selected_height,
            pixel_format: selected_format,
        })
    }

    /// Dequeue one frame, copy it into a slab slot, and requeue the buffer.
    pub fn grab(&mut self, pool: &SlabPool, ts_ns: i64) -> Result<FramePacket> {
        let mut buffer = [0u8; LWIR_BUFFER_SIZE];
        write_u32(&mut buffer, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE);
        write_u32(&mut buffer, 60, V4L2_MEMORY_MMAP);
        // SAFETY: fd is valid and buffer is a v4l2_buffer buffer for DQBUF.
        if unsafe { ioctl(self.fd, VIDIOC_DQBUF, buffer.as_mut_ptr()) } != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(11) {
                return Err(DaqError::Camera("V4L2 would block".into()));
            }
            return Err(DaqError::Camera(format!("V4L2 DQBUF failed: {error}")));
        }
        let index = read_u32(&buffer, 0) as usize;
        let bytesused = read_u32(&buffer, 8) as usize;
        let length = read_u32(&buffer, 72) as usize;
        let Some(mapping) = self.buffers.get(index) else {
            return Err(DaqError::Camera("V4L2 buffer index out of range".into()));
        };
        let copy_length = bytesused.min(length).min(mapping.length);
        let slot = pool
            .acquire()
            .ok_or_else(|| DaqError::Camera("lwir slab pool exhausted".into()))?;
        let mut packet = FramePacket::new(1, self.width, self.height, ts_ns, slot);
        let slot_ref = packet
            .slot
            .as_mut()
            .ok_or_else(|| DaqError::Camera("missing lwir slot".into()))?;
        if copy_length == 0 || copy_length > slot_ref.len() {
            return Err(DaqError::Camera("V4L2 frame exceeds slab slot".into()));
        }
        // SAFETY: mapping.pointer is valid for copy_length bytes and the slot
        // destination is valid for copy_length bytes.
        unsafe {
            ptr::copy_nonoverlapping(mapping.pointer, slot_ref.as_mut_ptr(), copy_length);
        }
        packet.payload_size = copy_length;
        packet.mjpeg = self.pixel_format == FOURCC_MJPG;
        packet.mono16 = self.pixel_format == FOURCC_Y16;
        let mut requeue = [0u8; LWIR_BUFFER_SIZE];
        write_u32(&mut requeue, 0, index as u32);
        write_u32(&mut requeue, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE);
        write_u32(&mut requeue, 60, V4L2_MEMORY_MMAP);
        // SAFETY: fd is valid and requeue is a v4l2_buffer buffer for QBUF.
        let _ = unsafe { ioctl(self.fd, VIDIOC_QBUF, requeue.as_mut_ptr()) };
        Ok(packet)
    }

    /// Stop streaming and release V4L2 and mmap resources.
    pub fn close(&mut self) {
        if self.fd >= 0 {
            let stream_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            // SAFETY: fd is valid and stream_type is a valid buffer type pointer.
            let _ = unsafe { ioctl(self.fd, VIDIOC_STREAMOFF, &stream_type) };
            self.buffers.clear();
            // SAFETY: fd is owned by this handler and closed exactly once.
            unsafe {
                close(self.fd);
            }
            self.fd = -1;
        }
    }

    /// Build one deterministic 16-bit LWIR HIL frame.
    pub fn make_hil_frame(
        index: u64,
        width: u32,
        height: u32,
        seed: i64,
        ts_ns: i64,
        pool: &SlabPool,
    ) -> Option<FramePacket> {
        let bytes = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(2)?;
        let mut slot = pool.acquire()?;
        if bytes > slot.len() {
            return None;
        }
        let base = (seed as u64 & 0x3F) as u32 + (index as u32).wrapping_mul(17);
        let data = &mut slot.as_mut_slice()[..bytes];
        let mut offset = 0usize;
        for y in 0..height {
            for x in 0..width {
                let value = ((base + x * 7 + y * 13) & 0x0FFF) as u16;
                let encoded = value.to_le_bytes();
                data[offset] = encoded[0];
                data[offset + 1] = encoded[1];
                offset += 2;
            }
        }
        let mut packet = FramePacket::new(1, width, height, ts_ns, slot);
        packet.payload_size = bytes;
        packet.mono16 = true;
        Some(packet)
    }
}

impl Drop for LwirHandler {
    fn drop(&mut self) {
        self.close();
    }
}
