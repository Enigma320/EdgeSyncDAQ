r"""Serial UART NMEA and UBX reader for the U-blox NEO-M8N GPS receiver.

Both protocols return the receive time (``rx_ts_ns``) and the UTC fix time
(``utc_ns``). Each fix adds ``rx_ts_ns - utc_ns`` to the delivery-latency
buffer, so :meth:`GPSHandler.get_stats` reports latency statistics in NMEA
and UBX modes.
"""
from __future__ import annotations

# ---------------------------
try:
    import serial
except Exception:  # pragma: no cover - hardware dependency
    serial = None
try:
    import pynmea2
except Exception:  # pragma: no cover - hardware dependency
    pynmea2 = None
import calendar
import datetime
import logging
import statistics
import struct
import time
from collections import deque

from ...utils.common import TimeKeeper
from . import ubx_protocol as ubx

logger = logging.getLogger(__name__)

# --- GPS Config ---
GPS_SERIAL_PORT = '/dev/ttyAMA0'  # Adjust if using a different UART or USB-Serial adapter
GPS_BAUDRATE = 9600             # Standard default for NEO-M8N; can be increased (e.g., 115200) if configured
GPS_TIMEOUT = 1.0               # Timeout for serial read (seconds)
GPS_POLL_INTERVAL = 0.01        # Polling sleep interval if no data (seconds) - adjust for desired responsiveness vs CPU usage
# Fixed latency added to the NMEA UTC fix time (seconds).
GPS_NMEA_LATENCY_OFFSET_S = 0.0
# If the NMEA UTC time and the Pi clock differ by more than this, the cached
# NMEA date is treated as stale and the receive time is used instead.
GPS_MAX_CLOCK_SKEW_S = 5.0
# Max time to wait for the RMC sentence that carries the UTC date of a GGA epoch.
# At 9600 baud a full NMEA sentence burst takes 400-600 ms.
GPS_RMC_WAIT_S = 0.55


# ---------------------------
# GPS Handler
# ---------------------------
class GPSHandler:
    r"""Read GPS fixes from a serial u-blox receiver in NMEA or UBX mode.

    In NMEA mode the handler reads GGA/RMC sentences from the UART. In UBX
    mode it configures the receiver in RAM and reads ``UBX-NAV-PVT`` frames.
    Each fix returns the position data, the receive time on the session
    clock, and the UTC fix time. The UTC fix time is used only when it
    agrees with the Pi clock within :data:`GPS_MAX_CLOCK_SKEW_S`.

    Args:
        port (str, optional): Serial device path. Default:
            ``"/dev/ttyAMA0"``.
        baudrate (int, optional): Serial baud rate. Default: ``9600``.
        timeout (float, optional): Serial read timeout in seconds.
            Default: ``1.0``.
        nmea_latency_offset_s (float, optional): Fixed latency added to the
            NMEA UTC fix time in seconds. Default: ``0.0``.
        gps_protocol (str, optional): ``"nmea"`` or ``"ubx"``.
            Default: ``"nmea"``.
        gps_rate_hz (int, optional): UBX measurement rate in hertz.
            Default: ``1``.
        gps_gnss_profile (str, optional): ``"default"``, ``"gps_glonass"``,
            or ``"gps_only"``. Default: ``"default"``.
        gps_dynamic_model (str, optional): UBX dynamic model name.
            Default: ``"portable"``.

    Attributes:
        serial_conn: Open ``pyserial`` connection, or ``None``.
        _pending_data (dict | None): Parsed fix kept for the next read.

    Example:
        >>> gps = GPSHandler(port="/dev/ttyAMA0")
        >>> data = gps.read_gps_data()
        >>> gps.close()
    """
    def __init__(self, port=GPS_SERIAL_PORT, baudrate=GPS_BAUDRATE, timeout=GPS_TIMEOUT,
                 nmea_latency_offset_s=GPS_NMEA_LATENCY_OFFSET_S,
                 gps_protocol="nmea", gps_rate_hz=1,
                 gps_gnss_profile="default",
                 gps_dynamic_model="portable"):
        r"""Initialize GPS settings (see class docstring for parameters)."""
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = timeout
        self.nmea_latency_offset_s = float(nmea_latency_offset_s)
        self.gps_protocol = str(gps_protocol or "nmea").lower()
        if self.gps_protocol not in {"nmea", "ubx"}:
            raise ValueError("gps_protocol must be 'nmea' or 'ubx'")
        self.gps_rate_hz = max(1, int(gps_rate_hz or 1))
        self.gps_gnss_profile = str(gps_gnss_profile or "default").lower()
        self.gps_dynamic_model = str(gps_dynamic_model or "portable").lower()
        if self.gps_gnss_profile not in {
            "default", "gps_glonass", "gps_only"
        }:
            raise ValueError(
                "gps_gnss_profile must be default, gps_glonass, or gps_only"
            )
        if self.gps_dynamic_model not in ubx.DYNAMIC_MODELS:
            raise ValueError(
                "Unknown gps_dynamic_model; expected one of: "
                + ", ".join(sorted(ubx.DYNAMIC_MODELS))
            )
        if serial is None or pynmea2 is None:
            raise ImportError("serial and pynmea2 are required for GPS support")
        self.serial_conn = None
        self._last_utc_date = None
        self._skew_warned = False
        # Fix that has_lock() read but the caller has not saved yet.
        self._pending_data = None
        # Runtime counters and recent measurements for QA and ablation runs.
        self.checksum_errors = 0
        self.ubx_frame_count = 0
        self.fixes_parsed = 0
        self._latency_samples_ns = deque(maxlen=7200)
        self._rx_ts_samples_ns = deque(maxlen=300)
        self._rx_buffer = b""
        self._configured_baudrate = None
        self._init_serial()

    def hardware_info(self):
        r"""Return GPS receiver connection information for the run manifest."""
        return {
            "model": "u-blox NEO-M8N",
            "port": getattr(self, "port", None),
            "baudrate": getattr(self, "baudrate", None),
            "gps_protocol": getattr(self, "gps_protocol", None),
            "gps_rate_hz": getattr(self, "gps_rate_hz", None),
            "gps_gnss_profile": getattr(self, "gps_gnss_profile", None),
            "gps_dynamic_model": getattr(self, "gps_dynamic_model", None),
            "nmea_latency_offset_s": getattr(
                self, "nmea_latency_offset_s", None
            ),
            "serial_open": bool(
                getattr(
                    getattr(self, "serial_conn", None), "is_open", False
                )
            ),
            "firmware_version": None,
            "stats": self.get_stats(),
        }

    def _close_serial(self):
        conn = getattr(self, "serial_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self.serial_conn = None

    def _open_serial(self, baudrate):
        self._close_serial()
        self.serial_conn = serial.Serial(
            port=self.port,
            baudrate=int(baudrate),
            timeout=self.timeout,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
        )
        self.baudrate = int(baudrate)

    def _write_ubx_frame(self, msg_class, msg_id, payload=b""):
        frame = ubx.build_frame(msg_class, msg_id, payload)
        self.serial_conn.write(frame)
        try:
            self.serial_conn.flush()
        except Exception:
            pass

    def _read_ubx_stream(self, timeout_s, stop_event=None):
        """Collect complete UBX frames for up to ``timeout_s`` seconds."""
        frames = []
        deadline = time.monotonic() + max(0.01, timeout_s)
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                break
            conn = self.serial_conn
            if conn is None or not getattr(conn, "is_open", True):
                break
            prev_timeout = getattr(conn, "timeout", self.timeout)
            try:
                conn.timeout = max(0.005, min(0.05, deadline - time.monotonic()))
                chunk = conn.read(1)
            except Exception:
                break
            finally:
                try:
                    conn.timeout = prev_timeout
                except Exception:
                    pass
            if not chunk:
                continue
            self._rx_buffer += bytes(chunk)
            parsed, rest = ubx.find_frames(self._rx_buffer)
            self._rx_buffer = rest
            # Count corrupted frames when a full-looking frame is rejected.
            frames.extend(parsed)
            if parsed:
                for msg_class, _msg_id, _payload, _, _ in parsed:
                    if msg_class == ubx.CLASS_ACK:
                        continue
                # Return on the first batch that has an ACK or poll reply.
                return frames
        parsed, rest = ubx.find_frames(self._rx_buffer)
        self._rx_buffer = rest
        frames.extend(parsed)
        return frames

    def _wait_for_ack(self, msg_class, msg_id, timeout_s=0.6):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            frames = self._read_ubx_stream(
                max(0.02, deadline - time.monotonic())
            )
            for cls, mid, payload, _, _ in frames:
                if cls == ubx.CLASS_ACK and len(payload) >= 2:
                    acked_class, acked_id = payload[0], payload[1]
                    if acked_class == msg_class and acked_id == msg_id:
                        if mid == ubx.ACK_ACK:
                            return True
                        if mid == ubx.ACK_NAK:
                            return False
        return False

    def _configure_ubx(self, msg_class, msg_id, payload, retries=3):
        for _attempt in range(max(1, int(retries))):
            try:
                self._write_ubx_frame(msg_class, msg_id, payload)
            except Exception as exc:
                logger.warning("[GPSHandler] UBX write failed: %s", exc)
                time.sleep(0.1)
                continue
            if self._wait_for_ack(msg_class, msg_id):
                return True
            time.sleep(0.05)
        logger.warning(
            "[GPSHandler] UBX config class=0x%02X id=0x%02X got no ACK",
            msg_class, msg_id,
        )
        return False

    def _probe_ubx(self, baudrate, timeout_s=0.8):
        """Open one baud rate and ask for UBX-MON-VER."""
        try:
            self._open_serial(baudrate)
            self._rx_buffer = b""
            try:
                self.serial_conn.reset_input_buffer()
            except Exception:
                pass
            self._write_ubx_frame(ubx.CLASS_MON, ubx.MON_VER)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                frames = self._read_ubx_stream(
                    max(0.02, deadline - time.monotonic())
                )
                for cls, mid, _, _, _ in frames:
                    if cls == ubx.CLASS_MON and mid == ubx.MON_VER:
                        return True
            return False
        except Exception as exc:
            logger.debug(
                "[GPSHandler] UBX probe at %s baud failed: %s",
                baudrate, exc,
            )
            return False

    def _init_ubx(self):
        """Auto-probe the receiver and apply RAM-only UBX settings."""
        target_baud = int(self.baudrate)
        found = None
        probe_bauds = []
        for value in (115200, 38400, 9600, target_baud):
            if value not in probe_bauds:
                probe_bauds.append(value)
        for baud in probe_bauds:
            if self._probe_ubx(baud):
                found = baud
                break
        if found is None:
            logger.warning(
                "[GPSHandler] No UBX response on %s; opening at %s baud",
                self.port, target_baud,
            )
            self._open_serial(target_baud)
            return
        # CFG-PRT switches the UART immediately, so send it once and reopen
        # at the target baud instead of waiting for an ACK at the old rate.
        self._open_serial(found)
        self._rx_buffer = b""
        try:
            self._write_ubx_frame(
                ubx.CLASS_CFG,
                ubx.CFG_PRT,
                ubx.cfg_prt_payload(target_baud, 0x03, 0x01),
            )
        except Exception as exc:
            logger.warning("[GPSHandler] CFG-PRT write failed: %s", exc)
        time.sleep(0.075)
        if not self._probe_ubx(target_baud):
            logger.warning(
                "[GPSHandler] UBX probe failed at %s baud after CFG-PRT",
                target_baud,
            )
        self._rx_buffer = b""
        # Measurement rate (UTC reference).
        self._configure_ubx(
            ubx.CLASS_CFG, ubx.CFG_RATE,
            ubx.cfg_rate_payload(self.gps_rate_hz),
        )
        # Enable UBX-NAV-PVT on UART1.
        self._configure_ubx(
            ubx.CLASS_CFG, ubx.CFG_MSG,
            ubx.cfg_msg_payload(ubx.CLASS_NAV, ubx.NAV_PVT, 1),
        )
        # Silence common NMEA chatter on UART1 when binary mode is active.
        for cls, mid in (
            (0xF0, 0x00),  # GGA
            (0xF0, 0x04),  # RMC
            (0xF0, 0x02),  # GSA
            (0xF0, 0x03),  # GSV
            (0xF0, 0x05),  # VTG
        ):
            self._configure_ubx(
                ubx.CLASS_CFG, ubx.CFG_MSG,
                ubx.cfg_msg_payload(cls, mid, 0), retries=1,
            )
        gnss_payload = ubx.cfg_gnss_payload(self.gps_gnss_profile)
        if gnss_payload is not None:
            self._configure_ubx(
                ubx.CLASS_CFG, ubx.CFG_GNSS, gnss_payload
            )
        self._configure_ubx(
            ubx.CLASS_CFG, ubx.CFG_NAV5,
            ubx.cfg_nav5_payload(self.gps_dynamic_model),
        )
        self._configured_baudrate = target_baud
        try:
            self.serial_conn.reset_input_buffer()
        except Exception:
            pass
        self._rx_buffer = b""
        logger.info(
            "[GPSHandler] UBX configured on %s at %s baud, %s Hz, profile=%s, model=%s",
            self.port, target_baud, self.gps_rate_hz,
            self.gps_gnss_profile, self.gps_dynamic_model,
        )

    def _downgrade_to_nmea(self):
        """Return a previously configured receiver to NMEA mode."""
        target_baud = int(self.baudrate)
        found = None
        probe_bauds = []
        for value in (115200, 38400, 9600, target_baud):
            if value not in probe_bauds:
                probe_bauds.append(value)
        for baud in probe_bauds:
            if self._probe_ubx(baud, timeout_s=0.4):
                found = baud
                break
        if found is not None:
            # Move to the target baud while keeping UBX output enabled.
            # CFG-RATE and CFG-MSG need UBX ACK replies at this stage.
            self._open_serial(found)
            self._rx_buffer = b""
            try:
                self._write_ubx_frame(
                    ubx.CLASS_CFG, ubx.CFG_PRT,
                    ubx.cfg_prt_payload(target_baud, 0x03, 0x03),
                )
            except Exception as exc:
                logger.warning("[GPSHandler] CFG-PRT write failed: %s", exc)
            time.sleep(0.075)
            if not self._probe_ubx(target_baud):
                logger.warning(
                    "[GPSHandler] UBX probe failed at %s baud after "
                    "CFG-PRT",
                    target_baud,
                )
            self._rx_buffer = b""
            self._configure_ubx(
                ubx.CLASS_CFG, ubx.CFG_RATE,
                ubx.cfg_rate_payload(max(1, int(self.gps_rate_hz))),
            )
            # Re-enable the NMEA sentences that UBX mode silenced.
            for cls, mid in ((0xF0, 0x00), (0xF0, 0x04)):
                self._configure_ubx(
                    ubx.CLASS_CFG, ubx.CFG_MSG,
                    ubx.cfg_msg_payload(cls, mid, 1), retries=1,
                )
            # Final step: select NMEA-only output on UART1. After this write
            # the receiver stops sending UBX ACKs, so do not probe it again.
            try:
                self._write_ubx_frame(
                    ubx.CLASS_CFG, ubx.CFG_PRT,
                    ubx.cfg_prt_payload(target_baud, 0x03, 0x02),
                )
            except Exception as exc:
                logger.warning("[GPSHandler] CFG-PRT NMEA write failed: %s", exc)
            time.sleep(0.075)
            self._open_serial(target_baud)
            self._rx_buffer = b""
            logger.info(
                "[GPSHandler] Receiver downgraded to NMEA at %s baud",
                target_baud,
            )
        self._open_serial(target_baud)
        self._configured_baudrate = target_baud
        self._rx_buffer = b""

    def _init_serial(self):
        r"""Open serial and configure the chosen protocol without flash saves.

        UBX configuration packets stay in receiver RAM only, so a power
        cycle restores factory defaults. NMEA mode also probes for a UBX
        receiver and can switch it back to 9600/NMEA.
        """
        try:
            if self.gps_protocol == "ubx":
                self._init_ubx()
            else:
                self._downgrade_to_nmea()
            logger.info(
                "[GPSHandler] GPS Serial initialized on %s at %s baud (%s).",
                self.port, self.baudrate, self.gps_protocol,
            )
        except Exception as e:
            logger.exception(
                f"[GPSHandler] Failed to initialize GPS serial port {self.port}: {e}"
            )
            self._close_serial()

    def get_stats(self):
        """Return counters and delivery-latency statistics for this session.

        Latency samples come from both NMEA fixes (``rx_ts_ns - utc_ns``
        from the GGA UTC time) and UBX fixes (``rx_ts_ns - utc_ns`` from
        UBX-NAV-PVT). When samples exist, the result includes
        ``latency_samples``, ``latency_median_ns``, ``latency_p99_ns``,
        and ``latency_jitter_ns``. ``effective_hz`` uses the receive-time
        samples.
        """
        latency = sorted(self._latency_samples_ns)
        result = {
            "protocol": self.gps_protocol,
            "baudrate": self.baudrate,
            "configured_baudrate": self._configured_baudrate,
            "rate_hz_config": self.gps_rate_hz,
            "gnss_profile": self.gps_gnss_profile,
            "dynamic_model": self.gps_dynamic_model,
            "checksum_errors": int(self.checksum_errors),
            "ubx_frames": int(self.ubx_frame_count),
            "fixes_parsed": int(self.fixes_parsed),
        }
        if latency:
            def _pct(values, pct):
                if not values:
                    return None
                rank = (pct / 100.0) * (len(values) - 1)
                lo = int(rank)
                hi = min(len(values) - 1, lo + 1)
                return float(values[lo] + (values[hi] - values[lo]) * (rank - lo))
            med = statistics.median(latency)
            result.update({
                "latency_samples": len(latency),
                "latency_median_ns": med,
                "latency_p99_ns": _pct(latency, 99),
                "latency_jitter_ns": statistics.pstdev(latency) if len(latency) > 1 else 0.0,
            })
        if len(self._rx_ts_samples_ns) >= 2:
            span_s = (
                self._rx_ts_samples_ns[-1] - self._rx_ts_samples_ns[0]
            ) / 1e9
            if span_s > 0:
                result["effective_hz"] = (
                    (len(self._rx_ts_samples_ns) - 1) / span_s
                )
        return result

    @staticmethod
    def _parse_line(line_bytes):
        r"""Parse one NMEA line.

        Args:
            line_bytes (bytes): One line from the serial port.

        Returns:
            pynmea2.NMEASentence | None: Parsed sentence, or ``None`` when
            the line is not valid NMEA.
        """
        line_str = line_bytes.decode('ascii', errors='replace').strip()
        if not line_str.startswith('$'):
            return None
        try:
            return pynmea2.parse(line_str)
        except pynmea2.ParseError:
            return None

    def _fix_utc_timestamp(self, gga, rx_timestamp):
        r"""Convert a GGA time and the last RMC date to Unix time.

        The method adds :attr:`nmea_latency_offset_s` to the fix time. It
        returns ``None`` when the date is unknown or when the fix time
        differs from the Pi receive time by more than
        :data:`GPS_MAX_CLOCK_SKEW_S`.

        Args:
            gga (pynmea2.GGA): GGA sentence with a UTC time.
            rx_timestamp (float): Receive time on the session clock in
                seconds.

        Returns:
            float | None: Unix fix time in seconds, or ``None``.
        """
        utc_time = getattr(gga, 'timestamp', None)
        if utc_time is None or self._last_utc_date is None:
            return None
        try:
            utc_dt = datetime.datetime.combine(self._last_utc_date, utc_time)
            utc_ts = calendar.timegm(utc_dt.utctimetuple()) + utc_dt.microsecond / 1e6
        except (TypeError, ValueError):
            return None
        utc_ts += self.nmea_latency_offset_s
        diff = utc_ts - rx_timestamp
        if abs(diff) > GPS_MAX_CLOCK_SKEW_S:
            # Midnight rollover: the cached RMC date can be one day off.
            # Shift the date by one day before the skew check.
            day_s = 86400.0
            if abs(diff + day_s) <= GPS_MAX_CLOCK_SKEW_S:
                utc_ts += day_s
                diff = utc_ts - rx_timestamp
            elif abs(diff - day_s) <= GPS_MAX_CLOCK_SKEW_S:
                utc_ts -= day_s
                diff = utc_ts - rx_timestamp
        if abs(diff) > GPS_MAX_CLOCK_SKEW_S:
            if not self._skew_warned:
                logger.warning(
                    "[GPSHandler] NMEA UTC time differs from the Pi clock by %.3f s; "
                    "using receive time until clocks agree",
                    diff,
                )
                self._skew_warned = True
            return None
        self._skew_warned = False
        return utc_ts

    def _fix_utc_ns(self, gga, rx_ts_ns):
        r"""Convert a GGA time and the last RMC date to integer nanoseconds.

        This is the exact-integer form of :meth:`_fix_utc_timestamp`.
        It applies :attr:`nmea_latency_offset_s` and applies the same
        clock-skew check and midnight rollover handling.

        Args:
            gga (pynmea2.GGA): GGA sentence with a UTC time.
            rx_ts_ns (int): Receive time on the session clock in ns.

        Returns:
            int | None: Unix fix time in nanoseconds, or ``None``.
        """
        utc_time = getattr(gga, 'timestamp', None)
        if utc_time is None or self._last_utc_date is None:
            return None
        try:
            utc_dt = datetime.datetime.combine(self._last_utc_date, utc_time)
            utc_s = calendar.timegm(utc_dt.utctimetuple())
        except (TypeError, ValueError):
            return None
        utc_ns = int(utc_s) * 1_000_000_000 + int(utc_time.microsecond) * 1000
        utc_ns += int(round(self.nmea_latency_offset_s * 1_000_000_000))
        rx_ns = int(rx_ts_ns)
        max_skew_ns = int(round(GPS_MAX_CLOCK_SKEW_S * 1_000_000_000))
        day_ns = 86_400 * 1_000_000_000
        diff = utc_ns - rx_ns
        if abs(diff) > max_skew_ns:
            # Midnight rollover: the cached RMC date can be one day off.
            if abs(diff + day_ns) <= max_skew_ns:
                utc_ns += day_ns
                diff = utc_ns - rx_ns
            elif abs(diff - day_ns) <= max_skew_ns:
                utc_ns -= day_ns
                diff = utc_ns - rx_ns
        if abs(diff) > max_skew_ns:
            if not self._skew_warned:
                logger.warning(
                    "[GPSHandler] NMEA UTC time differs from the Pi clock by "
                    "%.3f s; using receive time until clocks agree",
                    diff / 1e9,
                )
                self._skew_warned = True
            return None
        self._skew_warned = False
        return int(utc_ns)

    def _read_exact(self, length, deadline, stop_event=None):
        chunks = bytearray()
        conn = self.serial_conn
        if conn is None:
            return None
        while len(chunks) < length:
            if time.monotonic() >= deadline:
                return None
            if stop_event is not None and stop_event.is_set():
                return None
            prev_timeout = getattr(conn, "timeout", self.timeout)
            try:
                conn.timeout = max(
                    0.005, min(0.05, deadline - time.monotonic())
                )
                part = conn.read(length - len(chunks))
            except Exception as exc:
                logger.warning("[GPSHandler] UBX read error: %s", exc)
                return None
            finally:
                try:
                    conn.timeout = prev_timeout
                except Exception:
                    logger.debug(
                        "Could not restore serial timeout", exc_info=True
                    )
            if part:
                chunks.extend(part)
        return bytes(chunks)

    def _read_ubx_fix(self, stop_event=None):
        """Read one binary UBX-NAV-PVT fix.

        ``rx_ts_ns`` is stamped immediately after the ``0xB5 0x62`` sync
        bytes arrive, before the remaining 98 bytes are read.
        """
        conn = self.serial_conn
        if conn is None or not getattr(conn, "is_open", True):
            return None
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return None
            prev_timeout = getattr(conn, "timeout", self.timeout)
            try:
                conn.timeout = max(
                    0.005, min(0.1, deadline - time.monotonic())
                )
                first = conn.read(1)
            except Exception as exc:
                logger.warning("[GPSHandler] UBX read error: %s", exc)
                return None
            finally:
                try:
                    conn.timeout = prev_timeout
                except Exception:
                    pass
            if not first or first[0] != ubx.SYNC1:
                continue
            # Wait for the second sync byte, then stamp the arrival time.
            # A repeated SYNC1 means the first one was not a sync (for
            # example 0xB5 0xB5 0x62), so keep reading instead of dropping.
            second = None
            while True:
                candidate = self._read_exact(1, deadline, stop_event)
                if candidate is None:
                    break
                if candidate[0] == ubx.SYNC2:
                    second = candidate
                    break
                if candidate[0] == ubx.SYNC1:
                    continue
                break
            if second is None:
                continue
            rx_ts_ns = int(TimeKeeper.get_time_ns())
            header = self._read_exact(4, deadline, stop_event)
            if header is None:
                continue
            msg_class, msg_id, length = struct.unpack("<BBH", header)
            # Only a valid NAV-PVT frame is read in full. A spurious sync
            # with a random length could otherwise swallow real fixes.
            if (
                msg_class != ubx.CLASS_NAV
                or msg_id != ubx.NAV_PVT
                or length != ubx.UBX_NAV_PVT_LENGTH
            ):
                # False sync or a non-NAV stream byte. Do not skip a fixed
                # number of bytes: the next sync may be right after this
                # header.
                continue
            tail = self._read_exact(length + 2, deadline, stop_event)
            if tail is None:
                continue
            raw = bytes((ubx.SYNC1, ubx.SYNC2)) + header + tail
            try:
                msg_class, msg_id, payload = ubx.parse_frame(raw)
            except ValueError:
                self.checksum_errors += 1
                continue
            self.ubx_frame_count += 1
            if msg_class != ubx.CLASS_NAV or msg_id != ubx.NAV_PVT:
                continue
            try:
                data = ubx.nav_pvt_fix_to_dict(
                    payload,
                    rx_ts_ns,
                    nmea_latency_offset_s=self.nmea_latency_offset_s,
                    max_clock_skew_s=GPS_MAX_CLOCK_SKEW_S,
                )
            except (ValueError, struct.error):
                continue
            self.fixes_parsed += 1
            self._rx_ts_samples_ns.append(rx_ts_ns)
            utc_ns = data.get("utc_ns")
            if utc_ns is not None:
                self._latency_samples_ns.append(rx_ts_ns - utc_ns)
            return data
        return None

    def read_gps_data(self, stop_event=None):
        r"""Read and parse NMEA sentences until one GGA fix is found.

        Non-GGA sentences do not leave stale data in the UART buffer. The
        method waits briefly for the RMC sentence that carries the UTC date
        after it sees a GGA sentence. Each serial wait is capped at 0.1 s
        and ``stop_event`` is checked in the loop, so shutdown stays fast.

        Args:
            stop_event (threading.Event | None, optional): When set, the
                read ends early and returns ``None``. Default: ``None``.

        Returns:
            dict | None: Fix data. Common keys are ``latitude``, ``longitude``,
            ``altitude``, ``altitude_units``, ``num_sats``, ``gps_qual``,
            ``horizontal_dil``, ``sys_timestamp`` (receive time in seconds),
            ``rx_ts_ns`` (receive time in epoch ns), ``utc_timestamp`` (UTC fix
            time in seconds or ``None``), ``utc_ns`` (UTC fix time in epoch ns
            or ``None``), ``protocol`` (``"nmea"`` or ``"ubx"``), and
            ``nmea_latency_offset_s``. UBX fixes also include accuracy,
            velocity, dilution, and ``i_tow_ms`` fields. Returns ``None`` when
            no valid fix is parsed.
        """
        if self._pending_data is not None:
            data = self._pending_data
            self._pending_data = None
            return data

        if not self.serial_conn or not self.serial_conn.is_open:
            logger.error("[GPSHandler] GPS serial connection not available.")
            return None
        if self.gps_protocol == "ubx":
            return self._read_ubx_fix(stop_event=stop_event)

        try:
            # Drain lines until a GGA sentence is found or the serial timeout
            # expires, so non-GGA sentences (RMC/VTG/GSA/GSV) do not leave
            # stale data in the UART buffer.
            deadline = time.monotonic() + self.timeout
            gga = None
            rx_timestamp = None
            rx_timestamp_ns = None
            rmc_seen = False
            rmc_deadline = None
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None
                now = time.monotonic()
                wait_until = rmc_deadline if rmc_deadline is not None else deadline
                if now >= wait_until:
                    break
                # Use a bounded blocking readline() instead of polling
                # in_waiting, so the RMC wait does not spin the CPU.
                # Bound readline() to the remaining deadline and to 0.1 s,
                # so shutdown and RMC waits cannot block for the full timeout.
                prev_timeout = self.serial_conn.timeout
                try:
                    self.serial_conn.timeout = max(
                        0.01, min(wait_until - now, 0.1)
                    )
                    line_bytes = self.serial_conn.readline()
                finally:
                    self.serial_conn.timeout = prev_timeout
                if not line_bytes:
                    # Serial idle for this short slice. Re-check the deadline
                    # and stop_event instead of leaving the NMEA wait loop.
                    continue

                msg = self._parse_line(line_bytes)
                if msg is None:
                    continue

                if isinstance(msg, pynmea2.RMC):
                    # RMC carries the UTC date. Remember it for the GGA fix time.
                    if getattr(msg, 'datestamp', None) is not None:
                        self._last_utc_date = msg.datestamp
                    rmc_seen = True
                    if gga is not None:
                        break
                    continue

                if isinstance(msg, pynmea2.GGA) and gga is None:
                    gga = msg
                    # Stamp integer nanoseconds directly. Float seconds at
                    # epoch scale quantize to about 200 ns.
                    rx_timestamp_ns = int(TimeKeeper.get_time_ns())
                    rx_timestamp = rx_timestamp_ns / 1e9
                    if rmc_seen:
                        break
                    # Wait briefly for the RMC date of this epoch without
                    # blocking on the serial timeout. Keep this wait separate
                    # from the GGA deadline so a late GGA does not cut the
                    # RMC date wait to zero.
                    rmc_deadline = time.monotonic() + GPS_RMC_WAIT_S

            if gga is None:
                return None

            utc_ns = self._fix_utc_ns(gga, rx_timestamp_ns)
            utc_timestamp = (utc_ns / 1e9) if utc_ns is not None else None
            self.fixes_parsed += 1
            rx_ts_ns = int(rx_timestamp_ns)
            self._rx_ts_samples_ns.append(rx_ts_ns)
            if utc_ns is not None:
                self._latency_samples_ns.append(rx_ts_ns - utc_ns)
            return {
                'latitude': gga.latitude,
                'longitude': gga.longitude,
                'altitude': gga.altitude, # Meters above sea level
                'altitude_units': gga.altitude_units,
                'num_sats': gga.num_sats,
                'gps_qual': gga.gps_qual, # 0 = Invalid, 1 = GPS Fix, 2 = DGPS fix
                'horizontal_dil': gga.horizontal_dil, # Horizontal Dilution of Precision
                'sys_timestamp': rx_timestamp, # Pi receive time (TimeKeeper session clock)
                'utc_timestamp': utc_timestamp, # NMEA UTC fix time + latency offset
                'utc_ns': utc_ns,
                'rx_ts_ns': rx_ts_ns,
                'protocol': 'nmea',
                # Fixed latency added to the NMEA fix time (seconds). UART
                # transmission delay is part of the receive skew measured
                # against the Pi clock, not part of this configured offset.
                'nmea_latency_offset_s': self.nmea_latency_offset_s,
            }

        except serial.SerialException as e:
            logger.exception(f"[GPSHandler] Serial Error reading GPS: {e}")
        except Exception as e:
            logger.exception(f"[GPSHandler] Unexpected error reading GPS: {e}")

        return None # Return None if no valid data was parsed

    def has_lock(self, max_wait=5.0, stop_event=None):
        r"""Check for a valid GPS fix.

        The method reads sentences until it parses a GGA fix or the timeout
        expires. The parsed fix is kept for the next
        :meth:`read_gps_data` call.

        Args:
            max_wait (float, optional): Maximum wait in seconds.
                Default: ``5.0``.
            stop_event (threading.Event, optional): When set, the wait ends
                early and the method returns ``False``. Default: ``None``.

        Returns:
            bool: ``True`` when a fix with ``gps_qual > 0`` is found.
        """
        if not self.serial_conn or not self.serial_conn.is_open:
            logger.error(
                "[GPSHandler] GPS serial connection not available; no lock"
            )
            return False
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False
            data = self.read_gps_data(stop_event=stop_event)
            if data is not None:
                gps_qual = int(data.get('gps_qual') or 0)
                if self.gps_protocol == "ubx":
                    # UBX NAV-PVT fixType 1 (dead reckoning) and 5 (time
                    # only) are not 2D/3D position fixes.
                    valid_fix = gps_qual in (2, 3, 4)
                else:
                    valid_fix = gps_qual > 0
                if valid_fix:
                    self._pending_data = data
                    return True
                # Invalid fix: discard it and keep reading.
            if stop_event is not None and stop_event.is_set():
                return False
            time.sleep(GPS_POLL_INTERVAL)  # Small sleep if no data
        return False

    def flush_buffer(self):
        r"""Drop the cached fix, partial UBX bytes, and UART input data.

        Call this right before a recording starts, so pre-session fixes and
        sentences buffered during a start delay cannot enter the session.
        """
        self._pending_data = None
        self._rx_buffer = b""
        if not self.serial_conn or not self.serial_conn.is_open:
            return
        try:
            self.serial_conn.reset_input_buffer()
        except Exception as e:
            logger.warning(f"[GPSHandler] Could not flush serial input: {e}")

    def close(self):
        r"""Close the serial connection when it is open."""
        conn = getattr(self, "serial_conn", None)
        was_open = bool(
            conn is not None and getattr(conn, "is_open", False)
        )
        self._close_serial()
        if was_open:
            logger.info("[GPSHandler] GPS serial connection closed.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
