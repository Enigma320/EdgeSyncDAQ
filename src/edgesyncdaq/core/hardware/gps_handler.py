r"""Serial UART NMEA reader for the U-blox NEO-M8N GPS receiver."""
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
import datetime
import calendar
import time
import logging
from ...utils.common import TimeKeeper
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
    r"""Read and parse NMEA GGA fixes from a serial GPS receiver.

    The handler reads NMEA sentences from the UART. For each GGA sentence it
    returns the position data, the receive time on the session clock, and
    the NMEA UTC fix time. The fix time is used only when it agrees with
    the Pi clock within :data:`GPS_MAX_CLOCK_SKEW_S`.

    Args:
        port (str, optional): Serial device path. Default:
            ``"/dev/ttyAMA0"``.
        baudrate (int, optional): Serial baud rate. Default: ``9600``.
        timeout (float, optional): Serial read timeout in seconds.
            Default: ``1.0``.
        nmea_latency_offset_s (float, optional): Fixed latency added to the
            NMEA UTC fix time in seconds. Default: ``0.0``.

    Attributes:
        serial_conn: Open ``pyserial`` connection, or ``None``.
        _pending_data (dict | None): Parsed fix kept for the next read.

    Example:
        >>> gps = GPSHandler(port="/dev/ttyAMA0")
        >>> data = gps.read_gps_data()
        >>> gps.close()
    """
    def __init__(self, port=GPS_SERIAL_PORT, baudrate=GPS_BAUDRATE, timeout=GPS_TIMEOUT,
                 nmea_latency_offset_s=GPS_NMEA_LATENCY_OFFSET_S):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.nmea_latency_offset_s = float(nmea_latency_offset_s)
        if serial is None or pynmea2 is None:
            raise ImportError("serial and pynmea2 are required for GPS support")
        self.serial_conn = None
        self._last_utc_date = None
        self._skew_warned = False
        # Fix that has_lock() read but the caller has not saved yet.
        self._pending_data = None
        self._init_serial()

    def _init_serial(self):
        r"""Open the serial connection to the GPS module.

        If the port cannot be opened, ``self.serial_conn`` is set to
        ``None`` and the error is logged.
        """
        try:
            # Open serial port
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout, # Non-blocking read with timeout
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS
            )
            logger.info(f"[GPSHandler] GPS Serial initialized on {self.port} at {self.baudrate} baud.")
            # Note: For higher UBX rates, you'd send UBX configuration commands here.
            # For now, assuming standard NMEA output rate (e.g., 1Hz).
        except Exception as e:
            logger.exception(f"[GPSHandler] Failed to initialize GPS serial port {self.port}: {e}")
            self.serial_conn = None # Indicate failure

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
            dict | None: Fix data with keys ``latitude``, ``longitude``,
            ``altitude``, ``altitude_units``, ``num_sats``, ``gps_qual``,
            ``horizontal_dil``, ``sys_timestamp`` (receive time in seconds)
            and ``utc_timestamp`` (NMEA UTC fix time in seconds or ``None``).
            Returns ``None`` when no valid fix is parsed.
        """
        if self._pending_data is not None:
            data = self._pending_data
            self._pending_data = None
            return data

        if not self.serial_conn or not self.serial_conn.is_open:
            logger.error("[GPSHandler] GPS serial connection not available.")
            return None

        try:
            # Drain lines until a GGA sentence is found or the serial timeout
            # expires, so non-GGA sentences (RMC/VTG/GSA/GSV) do not leave
            # stale data in the UART buffer.
            deadline = time.monotonic() + self.timeout
            gga = None
            rx_timestamp = None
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
                    rx_timestamp = TimeKeeper.get_time()
                    if rmc_seen:
                        break
                    # Wait briefly for the RMC date of this epoch without
                    # blocking on the serial timeout.
                    rmc_deadline = min(deadline, time.monotonic() + GPS_RMC_WAIT_S)

            if gga is None:
                return None

            return {
                'latitude': gga.latitude,
                'longitude': gga.longitude,
                'altitude': gga.altitude, # Meters above sea level
                'altitude_units': gga.altitude_units,
                'num_sats': gga.num_sats,
                'gps_qual': gga.gps_qual, # 0 = Invalid, 1 = GPS Fix, 2 = DGPS fix
                'horizontal_dil': gga.horizontal_dil, # Horizontal Dilution of Precision
                'sys_timestamp': rx_timestamp, # Pi receive time (TimeKeeper session clock)
                'utc_timestamp': self._fix_utc_timestamp(gga, rx_timestamp), # NMEA UTC fix time + latency offset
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
                if int(data.get('gps_qual') or 0) > 0:
                    self._pending_data = data
                    return True
                # Invalid fix: discard it and keep reading.
            if stop_event is not None and stop_event.is_set():
                return False
            time.sleep(GPS_POLL_INTERVAL)  # Small sleep if no data
        return False

    def flush_buffer(self):
        r"""Drop the cached fix and all NMEA data waiting in the UART.

        Call this right before a recording starts, so pre-session fixes and
        sentences buffered during a start delay cannot enter the session.
        """
        self._pending_data = None
        if not self.serial_conn or not self.serial_conn.is_open:
            return
        try:
            self.serial_conn.reset_input_buffer()
        except Exception as e:
            logger.warning(f"[GPSHandler] Could not flush serial input: {e}")

    def close(self):
        r"""Close the serial connection when it is open."""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            logger.info("[GPSHandler] GPS serial connection closed.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
