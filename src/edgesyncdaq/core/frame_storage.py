r"""Frame storage backends, encoders, and shared-memory frame pipeline.

The image encoder is independent from the container store. Encoded bytes are
written to a directory, append-only blob, POSIX tar, or MCAP container.
"""
from __future__ import annotations

import io
import logging
import multiprocessing as mp
import os
import queue
import tarfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None

try:
    from multiprocessing import shared_memory
except Exception:  # pragma: no cover
    shared_memory = None

logger = logging.getLogger(__name__)

FRAME_TYPES = ("frame_m", "frame_t")
FRAME_FILES = {
    "frame_m": "basler_frames",
    "frame_t": "lwir_frames",
}


def _to_encoded_bytes(buf) -> bytes:
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return bytes(buf)
    return buf.tobytes()


class FrameEncoder:
    r"""Encode one frame with OpenCV, TurboJPEG, or raw NumPy.

    Args:
        compress_frames (bool, optional): Encode JPEG/PNG when ``True``;
            raw ``.npy`` when ``False``. Default: ``True``.
        compression_quality (int, optional): JPEG quality (0 to 100).
            Default: ``70``.
        jpeg_encoder (str, optional): ``"opencv"``, ``"turbojpeg"``, or
            ``"raw_npy"``. Default: ``"opencv"``.
    """

    def __init__(
        self,
        compress_frames: bool = True,
        compression_quality: int = 70,
        jpeg_encoder: str = "opencv",
    ) -> None:
        self.compress_frames = bool(compress_frames)
        self.compression_quality = int(min(100, max(0, compression_quality)))
        self.jpeg_encoder = str(jpeg_encoder or "opencv").lower()
        self._turbo = None

    def _turbojpeg(self):
        if self._turbo is not None:
            return self._turbo
        try:
            from turbojpeg import TJPF_BGR, TJPF_GRAY, TurboJPEG  # type: ignore
            self._turbo = (TurboJPEG(), TJPF_GRAY, TJPF_BGR)
        except Exception:
            self._turbo = False
        return self._turbo

    def encode(self, data, typ: str = "frame_m") -> Tuple[bytes, str]:
        r"""Encode one frame array and return ``(payload, extension)``.

        Args:
            data: Frame pixel array.
            typ: Frame type key, kept for API compatibility.

        Returns:
            tuple[bytes, str]: Encoded bytes and file extension (``.npy``,
            ``.png``, or ``.jpg``).

        Raises:
            ImportError: If a needed encoder is missing.
            OSError: If encoding fails.
        """
        arr = np.asarray(data)
        if not self.compress_frames or self.jpeg_encoder == "raw_npy":
            stream = io.BytesIO()
            np.save(stream, arr)
            return stream.getvalue(), ".npy"
        if arr.dtype == np.uint16:
            if cv2 is None:
                raise ImportError("cv2 is required for PNG encoding")
            ok, buf = cv2.imencode(
                ".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
            )
            if not ok:
                raise OSError("PNG encoding failed")
            return _to_encoded_bytes(buf), ".png"
        if self.jpeg_encoder == "turbojpeg":
            turbo = self._turbojpeg()
            if turbo:
                tj, gray, bgr = turbo
                if arr.ndim == 3 and arr.shape[2] == 4:
                    arr = arr[..., :3]
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                arr = np.ascontiguousarray(arr)
                try:
                    if arr.ndim == 2:
                        payload = tj.encode(
                            arr,
                            quality=self.compression_quality,
                            pixel_format=gray,
                        )
                    else:
                        payload = tj.encode(
                            arr,
                            quality=self.compression_quality,
                            pixel_format=bgr,
                        )
                    return bytes(payload), ".jpg"
                except Exception as exc:
                    logger.debug("TurboJPEG failed, using OpenCV: %s", exc)
        if cv2 is None:
            pil_result = self._encode_jpeg_pil(arr)
            if pil_result is not None:
                return pil_result
            raise ImportError("cv2 is required for frame encoding")
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        arr = np.ascontiguousarray(arr)
        try:
            ok, buf = cv2.imencode(
                ".jpg",
                arr,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.compression_quality],
            )
        except Exception:
            ok, buf = False, None
        if not ok:
            pil_result = self._encode_jpeg_pil(arr)
            if pil_result is not None:
                return pil_result
            raise OSError("JPEG encoding failed")
        return _to_encoded_bytes(buf), ".jpg"

    def _encode_jpeg_pil(self, arr):
        r"""Encode one 8-bit frame with Pillow when OpenCV is unavailable."""
        try:
            from PIL import Image
        except Exception:
            return None
        if arr.dtype != np.uint8:
            return None
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        try:
            if arr.ndim == 3:
                img = Image.fromarray(
                    np.ascontiguousarray(arr[:, :, ::-1]), mode="RGB"
                )
            elif arr.ndim == 2:
                img = Image.fromarray(np.ascontiguousarray(arr), mode="L")
            else:
                return None
            stream = io.BytesIO()
            img.save(
                stream,
                format="JPEG",
                quality=self.compression_quality,
            )
            return stream.getvalue(), ".jpg"
        except Exception:
            return None


class FrameStore:
    r"""Strategy interface for frame byte storage."""

    mode = "directory"
    has_offsets = False

    def append(self, typ: str, ts: int, payload: bytes, ext: str) -> Tuple[int, int]:
        r"""Store one frame payload and return ``(offset, length)``."""
        raise NotImplementedError

    def close(self) -> None:
        r"""Flush and release all open frame files."""
        pass

    def ensure_dir(self, path: Path) -> None:
        r"""Create ``path`` and its parents when missing."""
        path.mkdir(parents=True, exist_ok=True)

    def read_bytes(self, typ: str, offset: int, length: int) -> bytes:
        r"""Read ``length`` bytes at ``offset`` for frame type ``typ``."""
        raise NotImplementedError


class DirectoryFrameStore(FrameStore):
    r"""One image file per frame in ``frame_m/`` and ``frame_t/``.

    Args:
        data_dir (pathlib.Path): Session folder.
    """

    mode = "directory"
    has_offsets = False

    def __init__(self, data_dir: Path, **_kwargs) -> None:
        self.data_dir = Path(data_dir)

    def append(self, typ: str, ts: int, payload: bytes, ext: str) -> Tuple[int, int]:
        r"""Write one file named by timestamp; offsets are unused (``0``)."""
        folder = self.data_dir / typ
        self.ensure_dir(folder)
        path = folder / f"{int(ts)}{ext}"
        with open(path, "wb") as handle:
            handle.write(payload)
        return 0, len(payload)

    def read_bytes(self, typ: str, offset: int, length: int) -> bytes:
        r"""Raise ``OSError`` because this store uses file-name lookup."""
        # Directory reads use filename lookup, not offsets.
        raise OSError("directory store uses file names")


class _SequentialStore(FrameStore):
    has_offsets = True

    def __init__(
        self,
        data_dir: Path,
        buffer_bytes: int = 4 * 1024 * 1024,
        fsync_mode: str = "end",
        suffix: str = ".bin",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.buffer_bytes = int(buffer_bytes)
        self.fsync_mode = str(fsync_mode or "end").lower()
        self.suffix = suffix
        self._handles: Dict[str, Any] = {}
        self._locks = {typ: threading.Lock() for typ in FRAME_TYPES}
        self._last_fsync = {typ: time.monotonic() for typ in FRAME_TYPES}

    def _path(self, typ: str) -> Path:
        return self.data_dir / f"{FRAME_FILES[typ]}{self.suffix}"

    def _handle(self, typ: str):
        handle = self._handles.get(typ)
        if handle is None:
            self.ensure_dir(self.data_dir)
            handle = open(self._path(typ), "ab", buffering=self.buffer_bytes)
            try:
                self._on_open(typ, handle)
            except Exception:
                handle.close()
                raise
            self._handles[typ] = handle
        return handle

    def _on_open(self, typ: str, handle) -> None:
        pass

    def _on_close(self, typ: str, handle) -> None:
        pass

    def _write_payload(
        self, typ: str, handle, ts: int, payload: bytes, ext: str = ".jpg"
    ) -> Tuple[int, int]:
        offset = handle.tell()
        handle.write(payload)
        return offset, len(payload)

    def append(self, typ: str, ts: int, payload: bytes, ext: str) -> Tuple[int, int]:
        r"""Append bytes to the type stream; return byte ``(offset, length)``."""
        with self._locks[typ]:
            handle = self._handle(typ)
            offset = handle.tell()
            try:
                offset, length = self._write_payload(
                    typ, handle, int(ts), payload, ext
                )
            except Exception:
                # A partial write corrupts the next offset. Cut the stream
                # back to the last good boundary before re-raising.
                try:
                    handle.seek(offset)
                    handle.truncate(offset)
                    handle.flush()
                except Exception:
                    logger.warning(
                        "Could not roll back partial frame write for %s",
                        typ, exc_info=True,
                    )
                raise
            if self.fsync_mode == "periodic":
                now = time.monotonic()
                if now - self._last_fsync[typ] >= 1.0:
                    try:
                        handle.flush()
                        os.fsync(handle.fileno())
                    except OSError:
                        pass
                    self._last_fsync[typ] = now
            return offset, length

    def read_bytes(self, typ: str, offset: int, length: int) -> bytes:
        r"""Read ``length`` bytes at ``offset`` from the type stream."""
        path = self._path(typ)
        with open(path, "rb") as handle:
            handle.seek(int(offset))
            return handle.read(int(length))

    def close(self) -> None:
        r"""Flush, fsync, and close all open type streams.

        A failure on one stream is logged, but the remaining streams are
        still closed so no file handle leaks.
        """
        for typ, handle in list(self._handles.items()):
            with self._locks[typ]:
                try:
                    self._on_close(typ, handle)
                    handle.flush()
                    if self.fsync_mode in ("end", "periodic"):
                        try:
                            os.fsync(handle.fileno())
                        except OSError:
                            logger.debug(
                                "fsync failed for %s", typ, exc_info=True
                            )
                except Exception as exc:
                    logger.warning(
                        "Could not finalize frame stream %s: %s", typ, exc
                    )
                finally:
                    try:
                        handle.close()
                    except OSError as exc:
                        logger.warning(
                            "Could not close frame stream %s: %s", typ, exc
                        )
                    self._handles.pop(typ, None)


class BlobFrameStore(_SequentialStore):
    r"""Append-only binary blob per camera.

    Args:
        data_dir (pathlib.Path): Session folder.
        buffer_bytes (int, optional): File buffer size in bytes.
            Default: 4 MiB.
        fsync_mode (str, optional): ``"none"``, ``"end"``, or ``"periodic"``.
            Default: ``"end"``.
    """

    mode = "blob"

    def __init__(self, data_dir, buffer_bytes=4 * 1024 * 1024, fsync_mode="end", **_kw):
        super().__init__(data_dir, buffer_bytes, fsync_mode, ".bin")


class TarFrameStore(_SequentialStore):
    r"""Append-only POSIX tar per camera.

    Args:
        data_dir (pathlib.Path): Session folder.
        buffer_bytes (int, optional): File buffer size in bytes.
            Default: 4 MiB.
        fsync_mode (str, optional): ``"none"``, ``"end"``, or ``"periodic"``.
            Default: ``"end"``.
    """

    mode = "tar"

    def __init__(self, data_dir, buffer_bytes=4 * 1024 * 1024, fsync_mode="end", **_kw):
        super().__init__(data_dir, buffer_bytes, fsync_mode, ".tar")
        self._counts = {typ: 0 for typ in FRAME_TYPES}

    def _on_open(self, typ, handle) -> None:
        handle.seek(0, 2)

    def _write_payload(self, typ, handle, ts, payload, ext: str = ".jpg"):
        self._counts[typ] += 1
        info = tarfile.TarInfo(name=f"{typ}/{ts}_{self._counts[typ]}{ext}")
        info.size = len(payload)
        info.mtime = int(ts / 1_000_000_000) if ts > 10**12 else int(ts)
        info.mode = 0o644
        header = info.tobuf(format=tarfile.USTAR_FORMAT)
        handle.write(header)
        offset = handle.tell()
        handle.write(payload)
        pad = (-len(payload)) % 512
        if pad:
            handle.write(b"\x00" * pad)
        return offset, len(payload)

    def _on_close(self, typ, handle) -> None:
        try:
            handle.write(b"\x00" * 1024)
        except Exception:
            pass


class McapFrameStore(_SequentialStore):
    r"""Minimal append-only MCAP container per camera.

    Each frame is one MCAP Message record. The CSV offset/length points at
    the exact encoded image bytes inside the container. The file is a
    reduced subset of MCAP: summary indexes are omitted, so read it with
    the EdgeSyncDAQ dataset reader rather than with general MCAP tools.

    Args:
        data_dir (pathlib.Path): Session folder.
        buffer_bytes (int, optional): File buffer size in bytes.
            Default: 4 MiB.
        fsync_mode (str, optional): ``"none"``, ``"end"``, or ``"periodic"``.
            Default: ``"end"``.
    """

    mode = "mcap"
    MAGIC = b"\x89MCAP0\r\n"

    def __init__(self, data_dir, buffer_bytes=4 * 1024 * 1024, fsync_mode="end", **_kw):
        super().__init__(data_dir, buffer_bytes, fsync_mode, ".mcap")
        self._seq = {typ: 0 for typ in FRAME_TYPES}
        self._opened = {typ: False for typ in FRAME_TYPES}

    def _on_open(self, typ, handle) -> None:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(self.MAGIC)
            self._write_record(handle, 0x01, _mcap_strings("edgesyncdaq", "edgesyncdaq-v3"))
            # Minimal Schema (0x03) and Channel (0x04) records.
            schema_payload = (
                (1).to_bytes(2, "little")
                + _out_str("frame")
                + _out_str("binary")
                + (0).to_bytes(4, "little")
            )
            self._write_record(handle, 0x03, schema_payload)
            channel_payload = (
                (1).to_bytes(2, "little")
                + (1).to_bytes(2, "little")
                + _out_str("/frame")
                + _out_str("application/octet-stream")
                + (0).to_bytes(4, "little")
            )
            self._write_record(handle, 0x04, channel_payload)
        self._opened[typ] = True

    @staticmethod
    def _write_record(handle, opcode: int, payload: bytes) -> None:
        handle.write(bytes((opcode,)))
        handle.write(len(payload).to_bytes(8, "little"))
        handle.write(payload)

    def _write_payload(self, typ, handle, ts, payload, ext: str = ".jpg"):
        seq = self._seq[typ]
        self._seq[typ] += 1
        body = bytearray()
        body += (1).to_bytes(2, "little")  # channel_id
        body += seq.to_bytes(4, "little")
        body += int(ts).to_bytes(8, "little", signed=False)
        body += int(ts).to_bytes(8, "little", signed=False)
        body += payload
        # data offset relative to start of record
        data_rel = 1 + 8 + 2 + 4 + 8 + 8
        record_start = handle.tell()
        self._write_record(handle, 0x05, bytes(body))
        return record_start + data_rel, len(payload)

    def _on_close(self, typ, handle) -> None:
        try:
            self._write_record(handle, 0x0F, b"\x00" * 4)
            self._write_record(handle, 0x02, b"\x00" * 20)
            handle.write(self.MAGIC)
        except Exception:
            pass


def _out_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return len(raw).to_bytes(4, "little") + raw


def _mcap_strings(profile: str, library: str) -> bytes:
    return _out_str(profile) + _out_str(library)


def open_frame_store(
    mode: str,
    data_dir,
    storage_buffer_bytes: int = 4 * 1024 * 1024,
    fsync_mode: str = "end",
) -> FrameStore:
    r"""Create the frame store for ``mode``.

    Args:
        mode (str): ``directory``, ``blob``, ``tar``, or ``mcap``.
        data_dir (str | os.PathLike): Session folder.
        storage_buffer_bytes (int, optional): Buffer size in bytes.
            Default: 4 MiB.
        fsync_mode (str, optional): ``none``, ``end``, or ``periodic``.
            Default: ``end``.

    Returns:
        FrameStore: Store object with the selected mode.

    Raises:
        ValueError: If ``mode`` is unknown.
    """
    mode = str(mode or "directory").lower()
    kwargs = dict(
        buffer_bytes=storage_buffer_bytes,
        fsync_mode=fsync_mode,
    )
    if mode == "directory":
        return DirectoryFrameStore(data_dir)
    if mode == "blob":
        return BlobFrameStore(data_dir, **kwargs)
    if mode == "tar":
        return TarFrameStore(data_dir, **kwargs)
    if mode == "mcap":
        return McapFrameStore(data_dir, **kwargs)
    raise ValueError(f"Unknown frame_storage: {mode}")


# ------------------------------------------------ shared-memory pipeline

def _shm_worker_loop(
    work_q,
    result_q,
    stop_event,
    jpeg_encoder: str,
    compress_frames: bool,
    quality: int,
    worker_cores: Optional[Tuple[int, ...]],
):
    # NOTE: In ``raw_npy`` mode the encoder emits an uncompressed NumPy
    # payload (``.npy`` bytes). Those bytes are returned through ``result_q``,
    # which pickles them across the process boundary; this is the dominant
    # IPC cost for the shared-memory pipeline in that mode. The pipeline
    # still avoids one extra ``np.ascontiguousarray`` copy on submit, but
    # callers that need low IPC overhead should prefer a compressed encoder
    # (jpeg/opencv/turbojpeg) or accept the documented raw-payload cost.
    if worker_cores and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(int(c) for c in worker_cores))
        except Exception:
            pass
    encoder = FrameEncoder(compress_frames, quality, jpeg_encoder)
    attached: Dict[str, Any] = {}
    while not stop_event.is_set():
        try:
            item = work_q.get(timeout=0.1)
        except queue.Empty:
            continue
        if item is None:
            break
        cam_key = slot_idx = typ = ts = camera_row = None
        try:
            (
                cam_key, slot_idx, shm_name, slot_bytes, shape, dtype,
                typ, ts, camera_row, extension,
            ) = item
            entry = attached.get(cam_key)
            if entry is not None and entry[0] != shm_name:
                # The parent resized the ring and created a new name. Close
                # the old mapping before attaching the new ring.
                try:
                    entry[1].close()
                except Exception:
                    pass
                attached.pop(cam_key, None)
                entry = None
            if entry is None:
                shm = shared_memory.SharedMemory(name=shm_name)
                attached[cam_key] = (shm_name, shm)
            else:
                shm = entry[1]
            arr = np.ndarray(
                shape=shape,
                dtype=np.dtype(dtype),
                buffer=shm.buf,
                offset=slot_idx * slot_bytes,
            )
            payload, ext = encoder.encode(arr, typ)
            result_q.put((
                cam_key, slot_idx, typ, int(ts), camera_row, payload, ext,
            ))
        except Exception as exc:
            result_q.put((
                cam_key, slot_idx, typ, ts, camera_row,
                f"{type(exc).__name__}: {exc}", None,
            ))
    for _name, shm in attached.values():
        try:
            shm.close()
        except Exception:
            pass


class ShmFramePipeline:
    r"""Fixed-slot shared-memory ring with spawn-started encoder workers.

    Args:
        data_dir (str | os.PathLike): Session folder.
        slots (int, optional): Ring slots per camera. Default: ``32``.
        workers (int, optional): Encoder worker processes. Default: ``2``.
        jpeg_encoder (str, optional): ``opencv``, ``turbojpeg``, or
            ``raw_npy``. Default: ``"opencv"``.
        compress_frames (bool, optional): Encode frames when ``True``.
            Default: ``True``.
        compression_quality (int, optional): JPEG quality (0 to 100).
            Default: ``70``.
        worker_cores (tuple[int, ...] | None, optional): CPU affinity for
            workers. Default: ``(2, 3)``.
    """

    PARTIAL_CRASH_GRACE_S = 1.5

    def __init__(
        self,
        data_dir,
        slots: int = 32,
        workers: int = 2,
        jpeg_encoder: str = "opencv",
        compress_frames: bool = True,
        compression_quality: int = 70,
        worker_cores: Optional[Tuple[int, ...]] = (2, 3),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.slots = max(1, int(slots))
        self.workers = max(1, int(workers))
        self.jpeg_encoder = jpeg_encoder
        self.compress_frames = bool(compress_frames)
        self.compression_quality = int(compression_quality)
        self.worker_cores = tuple(worker_cores or ())
        self._ctx = mp.get_context("spawn")
        self.work_q = self._ctx.Queue()
        self.result_q = self._ctx.Queue()
        self.stop_event = self._ctx.Event()
        self._rings: Dict[str, Dict[str, Any]] = {}
        self._ring_lock = threading.Lock()
        self.processes: List[Any] = []
        self._started = False
        self._closed = False
        self._result_lock = threading.Lock()
        self.pending = 0
        self._pending_lock = threading.Lock()
        self.failed = 0
        self._partial_crash_since: Optional[float] = None
        self._last_result_time = 0.0

    def start(self) -> None:
        r"""Start the shared-memory encoder worker processes once.

        Does nothing after :meth:`close` has run.
        """
        if self._started or self._closed:
            return
        try:
            for _ in range(self.workers):
                proc = self._ctx.Process(
                    target=_shm_worker_loop,
                    args=(
                        self.work_q, self.result_q, self.stop_event,
                        self.jpeg_encoder, self.compress_frames,
                        self.compression_quality, self.worker_cores,
                    ),
                    daemon=True,
                )
                proc.start()
                self.processes.append(proc)
        except Exception:
            try:
                self.stop_event.set()
            except Exception:
                pass
            for proc in self.processes:
                try:
                    proc.terminate()
                    proc.join(timeout=1.0)
                except Exception:
                    pass
            self.processes.clear()
            try:
                self.stop_event.clear()
            except Exception:
                pass
            raise
        self._started = True

    def _release_ring(self, ring: Dict[str, Any]) -> None:
        r"""Close and unlink one shared-memory ring."""
        try:
            ring["shm"].close()
        except Exception:
            pass
        try:
            ring["shm"].unlink()
        except Exception:
            pass

    def _ensure_ring(self, cam_key: str, nbytes: int) -> Optional[Dict[str, Any]]:
        with self._ring_lock:
            ring = self._rings.get(cam_key)
            if ring is not None:
                if nbytes <= ring["slot_bytes"]:
                    return ring
                with ring["lock"]:
                    free_slot_count = len(ring["free_slots"])
                if free_slot_count < self.slots:
                    logger.error(
                        "[ShmPipeline] Frame size grew for %s while slots "
                        "are in flight: %s > %s",
                        cam_key, nbytes, ring["slot_bytes"],
                    )
                    return None
                # No slot is in use: replace the ring with a larger one.
                # Workers attach the ring by its new name on the next item.
                logger.warning(
                    "[ShmPipeline] Resizing ring for %s: %s -> %s bytes",
                    cam_key, ring["slot_bytes"], nbytes,
                )
                self._rings.pop(cam_key, None)
                self._release_ring(ring)
                ring = None
            if shared_memory is None:
                return None
            name = f"esdq_{os.getpid()}_{uuid.uuid4().hex[:12]}_{cam_key}"
            slot_bytes = max(1, int(nbytes))
            shm = shared_memory.SharedMemory(
                name=name, create=True, size=slot_bytes * self.slots
            )
            ring = {
                "shm": shm,
                "name": name,
                "slot_bytes": slot_bytes,
                "free_slots": deque(range(self.slots)),
                "lock": threading.Lock(),
            }
            self._rings[cam_key] = ring
            return ring

    def submit(self, typ: str, data, ts: int, camera_row=None) -> bool:
        r"""Copy one frame into shared memory and queue it for encoding.

        Args:
            typ (str): Ring key, ``"frame_m"`` or ``"frame_t"``.
            data (numpy.ndarray): Frame pixel or array data.
            ts (int): Frame timestamp in nanoseconds.
            camera_row (tuple | None, optional): CSV row for the frame.

        Returns:
            bool: ``True`` when a free slot accepted the frame, else
            ``False``.

        Side effects: increments ``pending`` on success and returns the slot
        when the copy or queue operation fails. Returns ``False`` after
        :meth:`close`.
        """
        if self._closed:
            return False
        if not self._started:
            self.start()
        if self._closed:
            return False
        arr = np.asarray(data)
        ring = self._ensure_ring(typ, arr.nbytes)
        if ring is None:
            return False
        with ring["lock"]:
            if not ring["free_slots"]:
                return False
            slot_idx = ring["free_slots"].popleft()
        counted = False
        try:
            slot = np.ndarray(
                shape=arr.shape,
                dtype=arr.dtype,
                buffer=ring["shm"].buf,
                offset=slot_idx * ring["slot_bytes"],
            )
            np.copyto(slot, arr)
            with self._pending_lock:
                self.pending += 1
            counted = True
            self.work_q.put((
                typ, slot_idx, ring["name"], ring["slot_bytes"],
                arr.shape, arr.dtype.str, typ, int(ts), camera_row, "",
            ))
            return True
        except Exception as exc:
            logger.error("[ShmPipeline] submit failed: %s", exc)
            with ring["lock"]:
                if slot_idx not in ring["free_slots"]:
                    ring["free_slots"].append(slot_idx)
            if counted:
                with self._pending_lock:
                    self.pending = max(0, self.pending - 1)
            return False

    def get_result(self, timeout: float = 0.05):
        r"""Return one worker result, or ``None`` after ``timeout`` seconds.

        Side effects: frees the ring slot and updates pending/failed counts.
        """
        try:
            item = self.result_q.get(timeout=timeout)
        except Exception:
            return None
        cam_key = item[0]
        slot_idx = item[1] if len(item) > 1 else None
        payload = item[5] if len(item) > 5 else None
        if cam_key is not None:
            ring = self._rings.get(cam_key)
            if ring is not None and slot_idx is not None:
                with ring["lock"]:
                    if slot_idx not in ring["free_slots"]:
                        ring["free_slots"].append(slot_idx)
        with self._pending_lock:
            if isinstance(payload, str):
                self.failed += 1
            self.pending = max(0, self.pending - 1)
            self._last_result_time = time.monotonic()
        return item

    def close(self) -> None:
        r"""Stop workers and release all shared-memory rings; safe to repeat.

        Side effects: terminates live workers, unlinks rings, and clears the
        pending count because queued results can no longer complete.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self.stop_event.set()
        except Exception:
            pass
        for _ in self.processes:
            try:
                self.work_q.put(None, timeout=0.2)
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=2.0)
            if proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=1.0)
                except Exception:
                    pass
        self.processes.clear()
        for ring in self._rings.values():
            self._release_ring(ring)
        self._rings.clear()
        with self._pending_lock:
            self.pending = 0
            self._partial_crash_since = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def has_pending(self) -> bool:
        r"""Return ``True`` while submitted frames wait for live workers.

        When only some workers are alive, keep returning ``True`` until no
        result arrives for ``PARTIAL_CRASH_GRACE_S`` seconds, so surviving
        workers can finish their in-flight frames before shutdown.
        """
        with self._pending_lock:
            if self.pending <= 0:
                self._partial_crash_since = None
                return False
            last_result_time = self._last_result_time
            if self.processes:
                alive = [proc.is_alive() for proc in self.processes]
                if not any(alive):
                    # Every worker crashed; no result can return a slot.
                    self._partial_crash_since = None
                    return False
                if not all(alive):
                    now = time.monotonic()
                    if not self.result_q.empty():
                        self._partial_crash_since = now
                        return True
                    if self._partial_crash_since is None:
                        self._partial_crash_since = now
                        return True
                    last_activity = max(
                        self._partial_crash_since, last_result_time
                    )
                    if now - last_activity >= self.PARTIAL_CRASH_GRACE_S:
                        # No worker result arrived during the grace window.
                        return False
                    return True
                self._partial_crash_since = None
            return True
