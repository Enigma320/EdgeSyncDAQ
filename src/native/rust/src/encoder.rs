//! libjpeg-turbo, 16-bit libpng, and zero-copy MJPG pass-through encoding.

use std::ffi::{c_char, c_int, c_ulong, c_void, CString};
use std::ptr;

use crate::error::{DaqError, Result};
use crate::frame::FramePacket;
use crate::slab_pool::SlabPool;

const TJPF_BGR: c_int = 1;
const TJPF_GRAY: c_int = 6;
const TJSAMP_420: c_int = 2;
const TJSAMP_GRAY: c_int = 3;
const TJFLAG_FASTDCT: c_int = 2048;
const PNG_COLOR_TYPE_GRAY: c_int = 0;
const PNG_INTERLACE_NONE: c_int = 0;
const PNG_COMPRESSION_DEFAULT: c_int = 0;
const PNG_FILTER_DEFAULT: c_int = 0;

extern "C" {
    fn tjInitCompress() -> *mut c_void;
    fn tjDestroy(handle: *mut c_void) -> c_int;
    fn tjCompress2(
        handle: *mut c_void,
        src_buf: *mut u8,
        width: c_int,
        pitch: c_int,
        height: c_int,
        pixel_format: c_int,
        jpeg_buf: *mut *mut u8,
        jpeg_size: *mut c_ulong,
        jpeg_subsamp: c_int,
        jpeg_qual: c_int,
        flags: c_int,
    ) -> c_int;
    fn tjFree(buffer: *mut u8);
    fn png_access_version_number() -> u32;
    fn png_create_write_struct(
        version: *const c_char,
        error_ptr: *mut c_void,
        error_fn: Option<extern "C" fn(*mut c_void, *const c_char)>,
        warn_fn: Option<extern "C" fn(*mut c_void, *const c_char)>,
    ) -> *mut c_void;
    fn png_create_info_struct(png_ptr: *mut c_void) -> *mut c_void;
    fn png_destroy_write_struct(png_ptr: *mut *mut c_void, info_ptr: *mut *mut c_void);
    fn png_set_write_fn(
        png_ptr: *mut c_void,
        io_ptr: *mut c_void,
        write_fn: Option<extern "C" fn(*mut c_void, *mut u8, usize)>,
        flush_fn: Option<extern "C" fn(*mut c_void)>,
    );
    fn png_get_io_ptr(png_ptr: *mut c_void) -> *mut c_void;
    fn png_set_compression_level(png_ptr: *mut c_void, level: c_int);
    fn png_set_IHDR(
        png_ptr: *mut c_void,
        info_ptr: *mut c_void,
        width: u32,
        height: u32,
        bit_depth: c_int,
        color_type: c_int,
        interlace: c_int,
        compression: c_int,
        filter: c_int,
    );
    fn png_write_info(png_ptr: *mut c_void, info_ptr: *const c_void);
    fn png_write_row(png_ptr: *mut c_void, row: *const u8);
    fn png_write_end(png_ptr: *mut c_void, info_ptr: *mut c_void);
}

struct PngWriteState {
    data: *mut u8,
    capacity: usize,
    used: usize,
    overflow: bool,
}

extern "C" fn png_write_callback(png_ptr: *mut c_void, data: *mut u8, length: usize) {
    if png_ptr.is_null() || data.is_null() {
        return;
    }
    // SAFETY: libpng returns the io_ptr registered through png_set_write_fn.
    let state_ptr = unsafe { png_get_io_ptr(png_ptr) } as *mut PngWriteState;
    if state_ptr.is_null() {
        return;
    }
    // SAFETY: state_ptr points to PngWriteState kept alive on the caller stack
    // for the entire png_write_* sequence.
    let state = unsafe { &mut *state_ptr };
    let Some(end) = state.used.checked_add(length) else {
        state.overflow = true;
        return;
    };
    if state.overflow || state.data.is_null() || end > state.capacity {
        state.overflow = true;
        return;
    }
    // SAFETY: destination has capacity bytes and source has length bytes.
    unsafe {
        ptr::copy_nonoverlapping(data, state.data.add(state.used), length);
    }
    state.used = end;
}

extern "C" fn png_flush_callback(_png_ptr: *mut c_void) {}

/// Software frame encoder using libjpeg-turbo and libpng.
pub struct FrameEncoder {
    handle: *mut c_void,
    quality: c_int,
    png_row: Vec<u8>,
}

impl FrameEncoder {
    /// Create an encoder with JPEG quality clamped to 0..=100.
    pub fn new(quality: i32) -> Result<Self> {
        let clamped = quality.clamp(0, 100);
        // SAFETY: tjInitCompress takes no arguments and returns a handle or null.
        let handle = unsafe { tjInitCompress() };
        if handle.is_null() {
            return Err(DaqError::Encoder(
                "libjpeg-turbo compressor is unavailable".into(),
            ));
        }
        Ok(Self {
            handle,
            quality: clamped,
            png_row: Vec::new(),
        })
    }

    /// Encode one raw frame into a new slab slot.
    pub fn encode(&mut self, input: &FramePacket, pool: &SlabPool) -> Result<FramePacket> {
        if !input.valid() {
            return Err(DaqError::Encoder("empty frame packet".into()));
        }
        if input.mjpeg {
            return self.copy_pass_through(input, pool);
        }
        if input.mono16 {
            return self.encode_png16(input, pool);
        }
        self.encode_jpeg(input, pool)
    }

    fn copy_pass_through(&self, input: &FramePacket, pool: &SlabPool) -> Result<FramePacket> {
        let slot = pool
            .acquire()
            .ok_or_else(|| DaqError::Encoder("encoder slab pool exhausted".into()))?;
        if input.payload_size > slot.len() {
            return Err(DaqError::Encoder("MJPG frame exceeds slab slot".into()));
        }
        // SAFETY: input payload is valid for payload_size bytes and the output
        // slot is at least payload_size bytes.
        unsafe {
            ptr::copy_nonoverlapping(input.data_ptr(), slot.as_mut_ptr(), input.payload_size);
        }
        let mut output = FramePacket::new(
            input.cam_id,
            input.width,
            input.height,
            input.ts_ns,
            slot,
        );
        output.delta_ns = input.delta_ns;
        output.delivery_ns = input.delivery_ns;
        output.is_outlier = input.is_outlier;
        output.payload_size = input.payload_size;
        output.mjpeg = true;
        output.mono16 = false;
        output.bgr = input.bgr;
        Ok(output)
    }

    fn encode_jpeg(&mut self, input: &FramePacket, pool: &SlabPool) -> Result<FramePacket> {
        if self.handle.is_null() {
            return Err(DaqError::Encoder(
                "libjpeg-turbo compressor is unavailable".into(),
            ));
        }
        if input.width == 0 || input.height == 0 {
            return Err(DaqError::Encoder("invalid JPEG frame dimensions".into()));
        }
        let components: usize = if input.bgr { 3 } else { 1 };
        let expected = (input.width as usize)
            .checked_mul(input.height as usize)
            .and_then(|value| value.checked_mul(components))
            .ok_or_else(|| DaqError::Encoder("JPEG dimensions overflow".into()))?;
        if input.payload_size < expected {
            return Err(DaqError::Encoder(
                "JPEG input payload is shorter than width*height".into(),
            ));
        }
        let pixel_format = if input.bgr { TJPF_BGR } else { TJPF_GRAY };
        let subsampling = if input.bgr { TJSAMP_420 } else { TJSAMP_GRAY };
        let pitch = input
            .width
            .checked_mul(components as u32)
            .ok_or_else(|| DaqError::Encoder("JPEG pitch overflow".into()))? as c_int;
        let mut jpeg_buffer: *mut u8 = ptr::null_mut();
        let mut jpeg_size: c_ulong = 0;
        // SAFETY: handle is initialized, source buffer is valid for the
        // declared dimensions and pixel format, and output pointers are valid.
        let rc = unsafe {
            tjCompress2(
                self.handle,
                input.data_ptr() as *mut u8,
                input.width as c_int,
                pitch,
                input.height as c_int,
                pixel_format,
                &mut jpeg_buffer,
                &mut jpeg_size,
                subsampling,
                self.quality,
                TJFLAG_FASTDCT,
            )
        };
        if rc != 0 || jpeg_buffer.is_null() || jpeg_size == 0 {
            if !jpeg_buffer.is_null() {
                // SAFETY: jpeg_buffer was allocated by tjCompress2.
                unsafe {
                    tjFree(jpeg_buffer);
                }
            }
            return Err(DaqError::Encoder(
                "libjpeg-turbo compression failed".into(),
            ));
        }
        let size = jpeg_size as usize;
        let slot = match pool.acquire() {
            Some(slot) => slot,
            None => {
                // SAFETY: jpeg_buffer was allocated by tjCompress2.
                unsafe {
                    tjFree(jpeg_buffer);
                }
                return Err(DaqError::Encoder("encoder slab pool exhausted".into()));
            }
        };
        if size > slot.len() {
            // SAFETY: jpeg_buffer was allocated by tjCompress2.
            unsafe {
                tjFree(jpeg_buffer);
            }
            return Err(DaqError::Encoder("JPEG payload exceeds slab slot".into()));
        }
        // SAFETY: both buffers are valid for `size` bytes and do not overlap.
        unsafe {
            ptr::copy_nonoverlapping(jpeg_buffer, slot.as_mut_ptr(), size);
            tjFree(jpeg_buffer);
        }
        let mut output = FramePacket::new(
            input.cam_id,
            input.width,
            input.height,
            input.ts_ns,
            slot,
        );
        output.delta_ns = input.delta_ns;
        output.delivery_ns = input.delivery_ns;
        output.is_outlier = input.is_outlier;
        output.payload_size = size;
        output.mono16 = false;
        output.mjpeg = false;
        output.bgr = input.bgr;
        Ok(output)
    }

    fn encode_png16(&mut self, input: &FramePacket, pool: &SlabPool) -> Result<FramePacket> {
        if input.width == 0 || input.height == 0 {
            return Err(DaqError::Encoder("invalid PNG frame dimensions".into()));
        }
        let expected = (input.width as usize)
            .checked_mul(input.height as usize)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| DaqError::Encoder("PNG dimensions overflow".into()))?;
        if input.payload_size < expected {
            return Err(DaqError::Encoder(
                "PNG input payload is shorter than width*height*2".into(),
            ));
        }
        let slot = pool
            .acquire()
            .ok_or_else(|| DaqError::Encoder("encoder slab pool exhausted".into()))?;
        let row_bytes = (input.width as usize)
            .checked_mul(2)
            .ok_or_else(|| DaqError::Encoder("PNG row size overflow".into()))?;
        if self.png_row.len() < row_bytes {
            self.png_row.resize(row_bytes, 0);
        }
        // SAFETY: png_access_version_number takes no arguments and has no
        // preconditions.
        let version_number = unsafe { png_access_version_number() };
        let version = format!(
            "1.{}.{}",
            (version_number / 100) % 100,
            version_number % 100
        );
        let c_version = CString::new(version)
            .map_err(|_| DaqError::Encoder("invalid libpng version string".into()))?;
        // SAFETY: c_version is a valid NUL-terminated string alive until after
        // png_destroy_write_struct; null callbacks request libpng defaults.
        let png_ptr =
            unsafe { png_create_write_struct(c_version.as_ptr(), ptr::null_mut(), None, None) };
        if png_ptr.is_null() {
            return Err(DaqError::Encoder(
                "libpng write struct allocation failed".into(),
            ));
        }
        // SAFETY: png_ptr is a valid write structure.
        let info_ptr = unsafe { png_create_info_struct(png_ptr) };
        if info_ptr.is_null() {
            // SAFETY: png_ptr is valid and destroyed exactly once.
            unsafe {
                png_destroy_write_struct(&mut { png_ptr }, ptr::null_mut());
            }
            return Err(DaqError::Encoder(
                "libpng info struct allocation failed".into(),
            ));
        }
        let mut state = PngWriteState {
            data: slot.as_mut_ptr(),
            capacity: slot.len(),
            used: 0,
            overflow: false,
        };
        // SAFETY: png_ptr and info_ptr are valid; state stays at a stable stack
        // address for the whole encoding sequence.
        unsafe {
            png_set_write_fn(
                png_ptr,
                &mut state as *mut PngWriteState as *mut c_void,
                Some(png_write_callback),
                Some(png_flush_callback),
            );
            png_set_compression_level(png_ptr, 1);
            png_set_IHDR(
                png_ptr,
                info_ptr,
                input.width,
                input.height,
                16,
                PNG_COLOR_TYPE_GRAY,
                PNG_INTERLACE_NONE,
                PNG_COMPRESSION_DEFAULT,
                PNG_FILTER_DEFAULT,
            );
            png_write_info(png_ptr, info_ptr);
        }
        let input_bytes = input.data_slice();
        let mut failed = false;
        for row in 0..input.height as usize {
            let source_start = row * row_bytes;
            let source_end = source_start + row_bytes;
            if source_end > input_bytes.len() {
                failed = true;
                break;
            }
            let source = &input_bytes[source_start..source_end];
            for column in 0..input.width as usize {
                let index = column * 2;
                let value = u16::from(source[index]) | (u16::from(source[index + 1]) << 8);
                let encoded = value.to_be_bytes();
                self.png_row[index] = encoded[0];
                self.png_row[index + 1] = encoded[1];
            }
            // SAFETY: png_ptr is valid and png_row has row_bytes readable bytes.
            unsafe {
                png_write_row(png_ptr, self.png_row.as_ptr());
            }
            if state.overflow {
                failed = true;
                break;
            }
        }
        if !failed {
            // SAFETY: png_ptr and info_ptr are valid write structures.
            unsafe {
                png_write_end(png_ptr, ptr::null_mut());
            }
        }
        // SAFETY: png_ptr and info_ptr are valid and destroyed exactly once.
        unsafe {
            png_destroy_write_struct(&mut { png_ptr }, &mut { info_ptr });
        }
        if failed || state.overflow {
            return Err(DaqError::Encoder(
                "PNG encoding failed or payload exceeded slab slot".into(),
            ));
        }
        let mut output = FramePacket::new(
            input.cam_id,
            input.width,
            input.height,
            input.ts_ns,
            slot,
        );
        output.delta_ns = input.delta_ns;
        output.delivery_ns = input.delivery_ns;
        output.is_outlier = input.is_outlier;
        output.payload_size = state.used;
        output.mono16 = true;
        output.mjpeg = false;
        Ok(output)
    }
}

impl Drop for FrameEncoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by tjInitCompress and destroyed once.
            unsafe {
                tjDestroy(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}
