# ---------------------------
import serial
import pynmea2 # Library for parsing NMEA sentences
import datetime
import calendar
import time
import logging
logger = logging.getLogger(__name__)

# --- GPS Config ---
GPS_SERIAL_PORT = '/dev/ttyAMA0'  # Adjust if using a different UART or USB-Serial adapter
GPS_BAUDRATE = 9600             # Standard default for NEO-M8N; can be increased (e.g., 115200) if configured
GPS_TIMEOUT = 1.0               # Timeout for serial read (seconds)
GPS_POLL_INTERVAL = 0.01        # Polling sleep interval if no data (seconds) - adjust for desired responsiveness vs CPU usage
# ---------------------------
# GPS Handler
class GPSHandler:
    def __init__(self, port=GPS_SERIAL_PORT, baudrate=GPS_BAUDRATE, timeout=GPS_TIMEOUT):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_conn = None
        self._init_serial()

    def _init_serial(self):
        """Initialize the serial connection to the GPS module."""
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

    def read_gps_data(self):
        """
        Reads and parses NMEA sentences from the serial port.
        Returns a dictionary with parsed data and a timestamp, or None if no valid data.
        Timestamps when the full sentence is received.
        """
        if not self.serial_conn or not self.serial_conn.is_open:
            logger.error("[GPSHandler] GPS serial connection not available.")
            return None

        try:
            # Read a line (sentence) from the serial port
            # readline() waits up to self.timeout seconds
            line_bytes = self.serial_conn.readline()

            if line_bytes:
                # Decode bytes to string
                line_str = line_bytes.decode('ascii', errors='replace').strip()
                # print(f"Raw GPS line: {line_str}") # Debug: see raw NMEA

                if line_str.startswith('$'): # Basic NMEA sentence check
                    # Parse the NMEA sentence
                    msg = pynmea2.parse(line_str)
                    # print(f"Parsed NMEA type: {type(msg)}") # Debug

                    # Example: Focus on GGA (Global Positioning System Fix Data)
                    # You can add checks for other types like RMC if needed
                    if isinstance(msg, pynmea2.GGA):
                        # Get system timestamp when sentence was received
                        sys_timestamp = time.time()

                        # Optional: Parse UTC time from the sentence and convert to system time
                        # This attempts to use the GPS time stamp, but still relies on system time for the date initially
                        # gps_utc_timestamp = None
                        # if msg.timestamp: # msg.timestamp is a datetime.time object
                        #     # This is tricky because NMEA only gives time, not date.
                        #     # We can use system date and GPS time.
                        #     # For true precision, PPS + msg timestamp correlation is needed.
                        #     today = datetime.date.today() # Or use a more robust date source if available
                        #     try:
                        #         gps_datetime = datetime.datetime.combine(today, msg.timestamp)
                        #         # Convert to UTC timestamp (assuming system time is roughly UTC or you know the offset)
                        #         # This is still subject to serial latency.
                        #         gps_utc_timestamp = calendar.timegm(gps_datetime.timetuple()) + msg.timestamp.microsecond / 1e6
                        #     except Exception as e:
                        #         print(f"Error converting GPS time: {e}")

                        # Extract relevant data
                        data = {
                            'latitude': msg.latitude,
                            'longitude': msg.longitude,
                            'altitude': msg.altitude, # Meters above sea level
                            'altitude_units': msg.altitude_units,
                            'num_sats': msg.num_sats,
                            'gps_qual': msg.gps_qual, # 0 = Invalid, 1 = GPS Fix, 2 = DGPS fix
                            'horizontal_dil': msg.horizontal_dil, # Horizontal Dilution of Precision
                            # 'gps_utc_time': gps_utc_timestamp, # Optional GPS-derived timestamp
                            'sys_timestamp': sys_timestamp # Timestamp when sentence was received by Pi
                        }
                        #print(f"Valid GPS GGA Data: {data}") # Debug
                        return data

        except pynmea2.ParseError as e:
            # Common for partially received or checksum errors, especially at startup
            # print(f"NMEA Parse Error: {e}") # Can be noisy
            pass
        except serial.SerialException as e:
            logger.exception(f"[GPSHandler] Serial Error reading GPS: {e}")
        except Exception as e:
            logger.exception(f"[GPSHandler] Unexpected error reading GPS: {e}")

        return None # Return None if no valid data was parsed

    def has_lock(self, max_wait=5.0):
        """Check if GPS has a valid fix by reading until a GGA sentence is parsed or timeout."""
        start_time = time.time()
        while time.time() - start_time < max_wait:
            data = self.read_gps_data()
            if data is not None:
                return data['gps_qual'] > 0
            time.sleep(GPS_POLL_INTERVAL)  # Small sleep if no data
        return False

    def close(self):
        """Close the serial connection."""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            logger.info("[GPSHandler] GPS serial connection closed.")