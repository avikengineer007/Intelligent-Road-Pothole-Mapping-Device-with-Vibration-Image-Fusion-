"""NEO-6M GPS sensor thread over UART NMEA (hardware) or synthetic 1 Hz trajectory (simulate)."""

import logging
import math
import threading
import time
from typing import Any, Dict, Optional

from .base import GPSData, SensorStatus
from .ring_buffer import RingBuffer

logger = logging.getLogger(__name__)


class GPSSensor:
    """NEO-6M GPS receiver acquisition thread (1 Hz)."""

    def __init__(self, cfg: Dict[str, Any], simulate: bool = False) -> None:
        self.port = str(cfg.get("port", "/dev/serial0"))
        self.baudrate = int(cfg.get("baudrate", 9600))
        self.sample_rate_hz = float(cfg.get("sample_rate_hz", 1.0))
        self.min_satellites = int(cfg.get("min_satellites", 4))
        self.max_hdop = float(cfg.get("max_hdop", 3.0))
        self.buffer = RingBuffer[GPSData](int(cfg.get("buffer_size", 120)))
        self.simulate = simulate
        self.status = SensorStatus(name="gps")
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._serial = None
        self._lat = 12.9716
        self._lon = 77.5946
        self._speed_mps = 8.5
        self._bearing_deg = 45.0
        self._hdop = 1.1
        self._satellites = 8

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="GPSThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
        self.status.running = False

    def _init_hardware(self) -> None:
        import serial  # type: ignore

        self._serial = serial.Serial(self.port, self.baudrate, timeout=1.0)

    def _read_simulated(self, dt: float) -> GPSData:
        # Advance position along bearing at _speed_mps
        earth_r = 6371000.0
        dist = self._speed_mps * dt
        rad_b = math.radians(self._bearing_deg)
        d_lat = (dist * math.cos(rad_b)) / earth_r
        d_lon = (dist * math.sin(rad_b)) / (earth_r * math.cos(math.radians(self._lat)))
        self._lat += math.degrees(d_lat)
        self._lon += math.degrees(d_lon)
        return GPSData(
            timestamp=time.monotonic(),
            latitude=self._lat,
            longitude=self._lon,
            speed_mps=self._speed_mps,
            bearing_deg=self._bearing_deg,
            satellites=self._satellites,
            hdop=self._hdop,
            fix_valid=True,
        )

    def _run(self) -> None:
        self.status.running = True
        period = 1.0 / max(self.sample_rate_hz, 0.2)

        if not self.simulate:
            try:
                self._init_hardware()
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"GPS init failed: {exc}"
                self.status.running = False
                logger.error(self.status.last_error)
                return

        last_t = time.monotonic()
        last_hdop = 99.9
        last_sats = 0

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                if self.simulate:
                    dt = max(0.0, t0 - last_t)
                    last_t = t0
                    sample = self._read_simulated(dt)
                    self.buffer.append(sample)
                    self.status.healthy = True
                    self.status.last_timestamp = sample.timestamp
                    self.status.sample_count += 1
                    self._stop_event.wait(period)
                else:
                    import pynmea2  # type: ignore

                    line = self._serial.readline().decode("ascii", errors="replace").strip()
                    if not line.startswith("$"):
                        continue
                    msg = pynmea2.parse(line)
                    if msg.sentence_type == "GGA":
                        last_sats = int(msg.num_sats or 0)
                        last_hdop = float(msg.horizontal_dil or 99.9)
                    elif msg.sentence_type == "RMC" and msg.status == "A":
                        speed_knots = float(msg.spd_over_grnd or 0.0)
                        speed_mps = speed_knots * 0.514444
                        bearing = float(msg.true_course or 0.0)
                        fix_ok = (last_sats >= self.min_satellites) and (last_hdop <= self.max_hdop)
                        ts = time.monotonic()
                        sample = GPSData(
                            timestamp=ts,
                            latitude=float(msg.latitude),
                            longitude=float(msg.longitude),
                            speed_mps=speed_mps,
                            bearing_deg=bearing,
                            satellites=last_sats,
                            hdop=last_hdop,
                            fix_valid=fix_ok,
                        )
                        self.buffer.append(sample)
                        self.status.healthy = True
                        self.status.last_timestamp = ts
                        self.status.sample_count += 1
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"GPS read error: {exc}"
                logger.error(self.status.last_error)
                time.sleep(0.2)

        self.status.running = False
