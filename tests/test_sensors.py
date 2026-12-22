"""Unit tests for Module 1: Sensors and RingBuffer."""

import time
import pytest

from src.config import load_config
from src.sensors import CameraSensor, GPSData, GPSSensor, IMUData, IMUSensor, RingBuffer


def test_ring_buffer_capacity_and_range():
    buf = RingBuffer[IMUData](maxlen=5)
    for i in range(8):
        buf.append(IMUData(timestamp=float(i), ax=0, ay=0, az=9.8, gx=0, gy=0, gz=0))
    assert len(buf) == 5
    latest = buf.get_latest(2)
    assert [x.timestamp for x in latest] == [6.0, 7.0]
    in_range = buf.get_range(4.0, 6.0)
    assert [x.timestamp for x in in_range] == [4.0, 5.0, 6.0]


def test_simulated_sensors_run_and_populate_buffers():
    cfg = load_config("config.yaml")
    cam = CameraSensor(cfg["sensors"]["camera"], simulate=True)
    imu = IMUSensor(cfg["sensors"]["imu"], simulate=True)
    gps = GPSSensor(cfg["sensors"]["gps"], simulate=True)

    cam.start()
    imu.start()
    gps.start()
    time.sleep(0.35)
    cam.stop()
    imu.stop()
    gps.stop()

    assert len(cam.buffer) >= 2
    assert len(imu.buffer) >= 10
    assert len(gps.buffer) >= 1
    assert cam.status.healthy
    assert imu.status.healthy
    assert gps.status.healthy


def test_hardware_sensor_failure_is_logged_and_non_fatal():
    cfg = load_config("config.yaml")
    # Force hardware mode on laptop where picamera2 / smbus2 / serial port are absent
    cam = CameraSensor(cfg["sensors"]["camera"], simulate=False)
    cam.start()
    time.sleep(0.15)
    cam.stop()
    assert not cam.status.healthy
    assert cam.status.last_error is not None
