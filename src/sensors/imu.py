"""MPU6050 IMU sensor thread over I2C (hardware) or synthetic 150 Hz stream (simulate)."""

import logging
import math
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from .base import IMUData, SensorStatus
from .ring_buffer import RingBuffer

logger = logging.getLogger(__name__)

GRAVITY_MPS2 = 9.80665


class IMUSensor:
    """MPU6050 6-axis accelerometer + gyroscope acquisition thread."""

    PWR_MGMT_1 = 0x6B
    ACCEL_CONFIG = 0x1C
    GYRO_CONFIG = 0x1B
    ACCEL_XOUT_H = 0x3B

    def __init__(self, cfg: Dict[str, Any], simulate: bool = False) -> None:
        self.i2c_bus = int(cfg.get("i2c_bus", 1))
        self.i2c_address = int(cfg.get("i2c_address", 0x68))
        self.sample_rate_hz = float(cfg.get("sample_rate_hz", 150))
        self.accel_range_g = int(cfg.get("accel_range_g", 4))
        self.gyro_range_dps = int(cfg.get("gyro_range_dps", 500))
        self.buffer = RingBuffer[IMUData](int(cfg.get("buffer_size", 1500)))
        self.simulate = simulate
        self.status = SensorStatus(name="imu")
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._bus = None
        self._rng = np.random.default_rng(42)

        self._accel_scale = {2: 16384.0, 4: 8192.0, 8: 4096.0, 16: 2048.0}.get(
            self.accel_range_g, 8192.0
        )
        self._gyro_scale = {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}.get(
            self.gyro_range_dps, 65.5
        )

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="IMUThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
        self.status.running = False

    def _init_hardware(self) -> None:
        import smbus2  # type: ignore

        bus = smbus2.SMBus(self.i2c_bus)
        bus.write_byte_data(self.i2c_address, self.PWR_MGMT_1, 0x00)
        accel_cfg = {2: 0x00, 4: 0x08, 8: 0x10, 16: 0x18}.get(self.accel_range_g, 0x08)
        gyro_cfg = {250: 0x00, 500: 0x08, 1000: 0x10, 2000: 0x18}.get(
            self.gyro_range_dps, 0x08
        )
        bus.write_byte_data(self.i2c_address, self.ACCEL_CONFIG, accel_cfg)
        bus.write_byte_data(self.i2c_address, self.GYRO_CONFIG, gyro_cfg)
        self._bus = bus

    @staticmethod
    def _to_signed_16(high: int, low: int) -> int:
        val = (high << 8) | low
        return val - 65536 if val >= 32768 else val

    def _read_hardware(self) -> IMUData:
        raw = self._bus.read_i2c_block_data(self.i2c_address, self.ACCEL_XOUT_H, 14)
        ax = (self._to_signed_16(raw[0], raw[1]) / self._accel_scale) * GRAVITY_MPS2
        ay = (self._to_signed_16(raw[2], raw[3]) / self._accel_scale) * GRAVITY_MPS2
        az = (self._to_signed_16(raw[4], raw[5]) / self._accel_scale) * GRAVITY_MPS2
        gx = self._to_signed_16(raw[8], raw[9]) / self._gyro_scale
        gy = self._to_signed_16(raw[10], raw[11]) / self._gyro_scale
        gz = self._to_signed_16(raw[12], raw[13]) / self._gyro_scale
        return IMUData(timestamp=time.monotonic(), ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz)

    def _read_simulated(self, t: float) -> IMUData:
        noise = self._rng.normal(0.0, 0.08, size=6)
        # Slight mounting tilt (~5 deg pitch) + road micro-texture
        ax = 0.85 + float(noise[0])
        ay = float(noise[1])
        az = GRAVITY_MPS2 * math.cos(math.radians(5.0)) + 0.15 * math.sin(2 * math.pi * 8.0 * t) + float(noise[2])
        return IMUData(
            timestamp=time.monotonic(),
            ax=ax,
            ay=ay,
            az=az,
            gx=float(noise[3]),
            gy=float(noise[4]),
            gz=float(noise[5]),
        )

    def _run(self) -> None:
        self.status.running = True
        period = 1.0 / max(self.sample_rate_hz, 1.0)
        t_start = time.monotonic()

        if not self.simulate:
            try:
                self._init_hardware()
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"IMU init failed: {exc}"
                self.status.running = False
                logger.error(self.status.last_error)
                return

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                sample = (
                    self._read_simulated(t0 - t_start) if self.simulate else self._read_hardware()
                )
                self.buffer.append(sample)
                self.status.healthy = True
                self.status.last_timestamp = sample.timestamp
                self.status.sample_count += 1
            except Exception as exc:
                self.status.healthy = False
                self.status.last_error = f"IMU read error: {exc}"
                logger.error(self.status.last_error)
                time.sleep(0.1)
                continue

            elapsed = time.monotonic() - t0
            sleep_time = period - elapsed
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)

        self.status.running = False
