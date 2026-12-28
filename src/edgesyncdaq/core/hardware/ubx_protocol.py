r"""Small pure-Python u-blox UBX protocol helper.

This module has no hardware dependency. It builds UBX frames, checks the
Fletcher-8 checksum, and parses ``UBX-NAV-PVT`` navigation messages. The
:class:`~edgesyncdaq.core.hardware.gps_handler.GPSHandler` uses it to
configure a NEO-M8N receiver and read binary fixes.
"""
from __future__ import annotations

import calendar
import datetime
import struct
from typing import Any, Dict, List, Optional, Tuple

SYNC1 = 0xB5
SYNC2 = 0x62

# Message classes and IDs
CLASS_NAV = 0x01
CLASS_RXM = 0x02
CLASS_INF = 0x04
CLASS_ACK = 0x05
CLASS_CFG = 0x06
CLASS_MON = 0x0A

NAV_PVT = 0x07
ACK_ACK = 0x01
ACK_NAK = 0x00
MON_VER = 0x04

CFG_PRT = 0x00
CFG_MSG = 0x01
CFG_RATE = 0x08
CFG_NAV5 = 0x24
CFG_GNSS = 0x3E

UBX_NAV_PVT_LENGTH = 92
# Upper bound for a plausible UBX payload during stream resync. A false
# sync header with a random 16-bit length must not stall the parser while
# it waits for up to 64 KiB of data.
UBX_MAX_PAYLOAD = 8192

# Navigation dynamic models (CFG-NAV5 dynModel)
DYNAMIC_MODELS = {
    "portable": 0,
    "stationary": 2,
    "pedestrian": 3,
    "automotive": 4,
    "sea": 5,
    "airborne_1g": 6,
    "airborne_2g": 7,
    "airborne_4g": 8,
    "wrist": 9,
}


def checksum(data: bytes) -> Tuple[int, int]:
    r"""Return the two UBX Fletcher-8 checksum bytes for ``data``.

    Args:
        data (bytes): Message class, id, length, and payload bytes.

    Returns:
        tuple[int, int]: Check bytes ``(ck_a, ck_b)``.
    """
    ck_a = 0
    ck_b = 0
    for value in data:
        ck_a = (ck_a + value) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    return ck_a, ck_b


def build_frame(msg_class: int, msg_id: int, payload: bytes = b"") -> bytes:
    r"""Build one complete UBX frame.

    Args:
        msg_class (int): UBX message class.
        msg_id (int): UBX message id.
        payload (bytes, optional): Message payload. Default: empty.

    Returns:
        bytes: Sync bytes, header, payload, and checksum.
    """
    payload = bytes(payload)
    body = struct.pack("<BBH", msg_class & 0xFF, msg_id & 0xFF, len(payload)) + payload
    ck_a, ck_b = checksum(body)
    return bytes((SYNC1, SYNC2)) + body + bytes((ck_a, ck_b))


def parse_frame(frame: bytes) -> Tuple[int, int, bytes]:
    r"""Validate and unpack one UBX frame.

    Args:
        frame (bytes): Complete UBX frame with sync bytes and checksum.

    Returns:
        tuple[int, int, bytes]: ``(msg_class, msg_id, payload)``.

    Raises:
        ValueError: If the sync bytes, length, or checksum are invalid.
    """
    if len(frame) < 8 or frame[0] != SYNC1 or frame[1] != SYNC2:
        raise ValueError("invalid UBX sync header")
    msg_class, msg_id, length = struct.unpack_from("<BBH", frame, 2)
    if len(frame) < 8 + length:
        raise ValueError("short UBX frame")
    payload = frame[6:6 + length]
    ck_a, ck_b = checksum(frame[2:6 + length])
    if frame[6 + length] != ck_a or frame[7 + length] != ck_b:
        raise ValueError("invalid UBX checksum")
    return msg_class, msg_id, payload


def cfg_prt_payload(
    baudrate: int,
    in_proto_mask: int = 0x03,
    out_proto_mask: int = 0x01,
) -> bytes:
    r"""Build a UART1 ``UBX-CFG-PRT`` payload (20 bytes).

    Args:
        baudrate (int): UART1 baud rate in bit/s.
        in_proto_mask (int, optional): Input protocol mask. Default: ``0x03``.
        out_proto_mask (int, optional): Output protocol mask: bit 0 UBX, bit 1
            NMEA. Default: ``0x01``.

    ``out_proto_mask`` bit 0 is UBX and bit 1 is NMEA. Set it to ``0x01``
    to send binary UBX only, or ``0x02`` for NMEA text only. The mode value
    ``0x000008D0`` is 8 data bits, no parity, 1 stop bit.

    Returns:
        bytes: 20-byte CFG-PRT payload.
    """
    return struct.pack(
        "<BBHIIHHHH",
        1,  # portID: UART1
        0,
        0,
        0x000008D0,
        int(baudrate),
        int(in_proto_mask),
        int(out_proto_mask),
        0,
        0,
    )


def cfg_rate_payload(rate_hz: int) -> bytes:
    r"""Build ``UBX-CFG-RATE`` for a measurement rate with UTC time reference.

    Args:
        rate_hz (int): Measurement rate in hertz (minimum 1 Hz).

    Returns:
        bytes: 6-byte CFG-RATE payload.
    """
    rate_hz = max(1, int(rate_hz))
    meas_rate_ms = max(1, int(round(1000.0 / rate_hz)))
    return struct.pack("<HHH", meas_rate_ms, 1, 0)  # timeRef=0 UTC


def cfg_msg_payload(msg_class: int, msg_id: int, uart1_rate: int = 1) -> bytes:
    r"""Build ``UBX-CFG-MSG`` for one message on UART1.

    Args:
        msg_class (int): UBX message class.
        msg_id (int): UBX message id.
        uart1_rate (int, optional): UART1 output rate (0 or 1). Default: ``1``.

    The six rate bytes are I2C, UART1, UART2, USB, SPI, reserved.

    Returns:
        bytes: 8-byte CFG-MSG payload.
    """
    return struct.pack(
        "<BBBBBBBB",
        msg_class & 0xFF,
        msg_id & 0xFF,
        0,
        1 if uart1_rate else 0,
        0,
        0,
        0,
        0,
    )


def cfg_nav5_payload(dynamic_model: str = "portable") -> bytes:
    r"""Build a minimal ``UBX-CFG-NAV5`` payload for the dynamic model.

    Args:
        dynamic_model (str, optional): A name from :data:`DYNAMIC_MODELS`.
            Default: ``"portable"``.

    Returns:
        bytes: 36-byte ``UBX-CFG-NAV5`` payload.
    """
    model = DYNAMIC_MODELS.get(str(dynamic_model).lower(), 0)
    payload = bytearray(36)
    struct.pack_into("<H", payload, 0, 0x0001)  # apply dynModel
    payload[2] = model
    return bytes(payload)


def _gnss_block(
    gnss_id: int,
    enable: bool,
    max_track: int,
    sig_cfg_mask: int = 0x0001,
) -> bytes:
    flags = (0x00000001 if enable else 0) | ((sig_cfg_mask & 0xFF) << 16)
    res_trk = 8 if gnss_id in (0, 6) else 0
    return struct.pack(
        "<BBBBI", gnss_id, res_trk, max_track, 0, flags
    )


def cfg_gnss_payload(profile: str = "default") -> Optional[bytes]:
    r"""Build ``UBX-CFG-GNSS`` payload for common throughput profiles.

    Args:
        profile (str, optional): ``"default"``, ``"gps_glonass"``, or
            ``"gps_only"``. Default: ``"default"``.

    Returns:
        bytes | None: ``None`` for ``"default"`` (no receiver change), else
        the CFG-GNSS payload.

    Raises:
        ValueError: If ``profile`` is unknown.

    Note:
        ``default`` leaves the receiver's current GNSS selection unchanged.
        ``gps_glonass`` enables GPS + GLONASS for 10 Hz operation.
    """
    profile = str(profile).lower().strip()
    if profile in ("", "default"):
        return None
    if profile == "gps_glonass":
        enabled = {0, 6}
    elif profile == "gps_only":
        enabled = {0}
    else:
        raise ValueError(f"Unknown GNSS profile: {profile}")
    # GNSS IDs: 0 GPS, 1 SBAS, 2 Galileo, 3 BeiDou, 4 IMES, 5 QZSS, 6 GLONASS
    blocks = b"".join(
        _gnss_block(gid, gid in enabled, 16 if gid in enabled else 0)
        for gid in range(7)
    )
    header = struct.pack("<BBBB", 0, 0, 0, 7)
    return header + blocks


def nav_pvt_fix_to_dict(
    payload: bytes,
    rx_ts_ns: int,
    nmea_latency_offset_s: float = 0.0,
    max_clock_skew_s: float = 5.0,
) -> Dict[str, Any]:
    r"""Parse a ``UBX-NAV-PVT`` payload into a GPS fix dictionary.

    Args:
        payload (bytes): UBX-NAV-PVT payload (at least 92 bytes).
        rx_ts_ns (int): Session receive time in epoch nanoseconds.
        nmea_latency_offset_s (float, optional): Extra latency in seconds.
            Default: ``0.0``.
        max_clock_skew_s (float | None, optional): Maximum UTC-receive skew
            in seconds; larger values clear UTC fields. Default: ``5.0``.

    Returns:
        dict: Position, velocity, accuracy, and time fields.

    Raises:
        ValueError: If the payload is shorter than 92 bytes.

    UTC time is converted to exact integer nanoseconds:

    ``utc_ns = unix_seconds(valid_date_time) * 1_000_000_000 + nano``

    The signed ``nano`` field carries the sub-second part, so no floating
    point rounding occurs at epoch scale.
    """
    if len(payload) < UBX_NAV_PVT_LENGTH:
        raise ValueError("short UBX-NAV-PVT payload")
    (
        i_tow,
        year,
        month,
        day,
        hour,
        minute,
        second,
        valid,
        t_acc,
        nano,
        fix_type,
        flags,
        flags2,
        num_sv,
        lon,
        lat,
        height_mm,
        hmsl_mm,
        h_acc_mm,
        v_acc_mm,
        vel_n,
        vel_e,
        vel_d,
        g_speed,
        head_mot,
        s_acc,
        head_acc,
        p_dop,
    ) = struct.unpack_from("<IHBBBBBBIiBBBBiiiiIIiiiiiIIH", payload, 0)

    date_valid = bool(valid & 0x01)
    time_valid = bool(valid & 0x02)
    fully_resolved = bool(valid & 0x04)
    utc_ns: Optional[int] = None
    if (date_valid or fully_resolved) and (time_valid or fully_resolved):
        try:
            dt = datetime.datetime(
                year, month, day, hour, minute, second,
                tzinfo=datetime.timezone.utc,
            )
            unix_s = calendar.timegm(dt.utctimetuple())
            utc_ns = int(unix_s) * 1_000_000_000 + int(nano)
        except (ValueError, OverflowError):
            utc_ns = None
    # A UBX fix can be valid even when the calendar date is not resolved yet:
    # use the receiver's iTOW only as a fallback? Keep utc_ns None then.
    utc_timestamp = None
    if utc_ns is not None:
        utc_ns += int(round(float(nmea_latency_offset_s) * 1_000_000_000))
        utc_timestamp = utc_ns / 1e9
        if max_clock_skew_s is not None:
            diff = utc_timestamp - (rx_ts_ns / 1e9)
            if abs(diff) > max_clock_skew_s:
                utc_ns = None
                utc_timestamp = None

    return {
        "latitude": lat * 1e-7,
        "longitude": lon * 1e-7,
        "altitude": hmsl_mm / 1000.0,
        "altitude_units": "M",
        "num_sats": int(num_sv),
        "gps_qual": int(fix_type),
        "horizontal_dil": p_dop / 100.0 if p_dop != 0xFFFF else None,
        "sys_timestamp": rx_ts_ns / 1e9,
        "rx_ts_ns": int(rx_ts_ns),
        "utc_timestamp": utc_timestamp,
        "utc_ns": utc_ns,
        "i_tow_ms": int(i_tow),
        "t_acc_ns": int(t_acc),
        "h_acc_mm": int(h_acc_mm),
        "v_acc_mm": int(v_acc_mm),
        "pdop": p_dop / 100.0 if p_dop != 0xFFFF else None,
        "vel_n_mps": vel_n / 1000.0,
        "vel_e_mps": vel_e / 1000.0,
        "vel_d_mps": vel_d / 1000.0,
        "g_speed_mps": g_speed / 1000.0,
        "head_mot_deg": head_mot * 1e-5,
        "s_acc_mps": s_acc / 1000.0,
        "head_acc_deg": head_acc * 1e-5,
        "valid": int(valid),
        "flags": int(flags),
        "flags2": int(flags2),
        "nano": int(nano),
        "fix_type": int(fix_type),
        "protocol": "ubx",
        "nmea_latency_offset_s": float(nmea_latency_offset_s),
    }


def find_frames(buffer: bytes) -> Tuple[List[Tuple[int, int, bytes, int, int]], bytes]:
    r"""Extract valid frames from a byte stream.

    Args:
        buffer (bytes): Received bytes that may contain UBX frames.

    Returns ``(frames, remainder)``. Each frame is
    ``(class, id, payload, start_offset, end_offset)``. The remainder is
    the incomplete tail starting at the last sync byte, so the caller can
    keep it for the next read.

    Args:
        buffer (bytes): Received bytes that may hold UBX frames.

    Returns:
        tuple[list[tuple], bytes]: Complete frames and incomplete tail.
    """
    frames: List[Tuple[int, int, bytes, int, int]] = []
    i = 0
    n = len(buffer)
    while i < n:
        if buffer[i] != SYNC1:
            i += 1
            continue
        if i + 1 >= n:
            break
        if buffer[i + 1] != SYNC2:
            i += 1
            continue
        if i + 6 > n:
            break
        length = struct.unpack_from("<H", buffer, i + 4)[0]
        if length > UBX_MAX_PAYLOAD:
            # Implausible length from a false sync: resync at the next byte.
            i += 1
            continue
        end = i + 8 + length
        if end > n:
            break
        try:
            msg_class, msg_id, payload = parse_frame(buffer[i:end])
        except ValueError:
            i += 1
            continue
        frames.append((msg_class, msg_id, payload, i, end))
        i = end
    remainder = buffer[i:] if i < n else b""
    # Keep a partial header starting with SYNC1.
    if remainder and remainder[0] != SYNC1:
        pos = remainder.rfind(bytes((SYNC1,)))
        remainder = remainder[pos:] if pos >= 0 else b""
    return frames, remainder
