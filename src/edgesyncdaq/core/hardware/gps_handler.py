r"""Serial UART NMEA reader for the U-blox NEO-M8N GPS receiver."""

# ---------------------------
import serial
import pynmea2 # Library for parsing NMEA sentences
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
GPS_RMC_WAIT_S = 0.15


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
        if abs(utc_ts - rx_timestamp) > GPS_MAX_CLOCK_SKEW_S:
            if not self._skew_warned:
                logger.warning(
                    "[GPSHandler] NMEA UTC time differs from the Pi clock by %.3f s; "
                    "using receive time until clocks agree",
                    utc_ts - rx_timestamp,
                )
                self._skew_warned = True
            return None
        self._skew_warned = False
        return utc_ts

    def read_gps_data(self):
        r"""Read and parse NMEA sentences until one GGA fix is found.

        Non-GGA sentences do not leave stale data in the UART buffer. The
        method waits briefly for the RMC sentence that carries the UTC date
        after it sees a GGA sentence.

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
                now = time.monotonic()
                wait_until = rmc_deadline if rmc_deadline is not None else deadline
                if now >= wait_until:
                    break
                if gga is not None and not self.serial_conn.in_waiting:
                    time.sleep(0.005)
                    continue
                line_bytes = self.serial_conn.readline()
                if not line_bytes:
                    break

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
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False
            data = self.read_gps_data()
            if data is not None:
                self._pending_data = data
                return data['gps_qual'] > 0
            if stop_event is not None and stop_event.is_set():
                return False
            time.sleep(GPS_POLL_INTERVAL)  # Small sleep if no data
        return False

    def close(self):
        r"""Close the serial connection when it is open."""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            logger.info("[GPSHandler] GPS serial connection closed.")
