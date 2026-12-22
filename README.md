# Intelligent Road Pothole Mapping Device with Vibration-Image Fusion

A complete, modular Python 3.11+ system for **Raspberry Pi 4 (4 GB, 64-bit Raspberry Pi OS Bookworm)** that fuses forward-facing **Pi Camera (YOLOv8n NCNN)** detections with **MPU6050 IMU** vibration impacts and **NEO-6M GPS** localization to map potholes, score severity, and visualize road condition on a **Flask + Leaflet** dashboard.

---

## Hardware & Wiring Table

| Component | Interface | Raspberry Pi 4 Pin | Notes |
|---|---|---|---|
| **Pi Camera Module** | CSI | CSI-2 Ribbon Port | Forward-facing, tilted down (~18°) |
| **MPU6050** | I2C1 | SDA → GPIO2 (Pin 3), SCL → GPIO3 (Pin 5), VCC → 3.3V (Pin 1), GND → Pin 6 | Rigidly mounted to vehicle chassis; address `0x68` |
| **NEO-6M GPS** | UART0 | TX → GPIO15 RXD (Pin 10), RX → GPIO14 TXD (Pin 8), VCC → 3.3V/5V, GND → Pin 9 | `/dev/serial0` at `9600` baud |

---

## Setup

### 1. Laptop / Development (Simulation Mode)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -v
python scripts/run_device.py --simulate --duration 5
```

### 2. Raspberry Pi 4 (Bookworm 64-bit)
Enable I2C, UART (disable serial console, enable serial port), and Camera in `sudo raspi-config`.
```bash
sudo apt update && sudo apt install -y python3-picamera2 python3-smbus i2c-tools
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Training & Exporting YOLOv8n (RDD2022 D40)
1. Convert RDD2022 XML annotations (class `D40` = pothole):
   ```bash
   python scripts/rdd2022_to_yolo.py --rdd-dir /path/to/RDD2022/India/train --out-dir data/rdd_yolo
   ```
2. Train YOLOv8n:
   ```bash
   python scripts/train_yolo.py --data data/rdd_yolo/data.yaml --epochs 50
   ```
3. Export to NCNN for Raspberry Pi 4:
   ```bash
   python scripts/export_ncnn.py --weights runs/pothole/yolov8n_d40/weights/best.pt
   ```
   Copy the exported `*_ncnn_model` directory to `models/pothole_yolov8n_ncnn_model`.

---

## Calibration & Field-Test Procedure
1. **Startup Tilt Calibration**: Park the vehicle on level ground for ~2 seconds at startup; `compute_tilt_rotation_matrix()` aligns the resting gravity vector to `+Z`.
2. **Camera Look-Ahead**: Measure `mount_height_m`, `pitch_deg`, and `vfov_deg` in `config.yaml`.
3. **Field Test**:
   - Run `python scripts/run_device.py --config config.yaml`
   - Drive over marked test potholes at steady speeds (20–40 km/h).
   - Launch dashboard: `python -c "from src.config import load_config; from src.dashboard import create_app; cfg=load_config(); create_app(cfg).run(host='0.0.0.0', port=5000)"`
   - Evaluate against ground truth: `python scripts/evaluate.py --gt gt.json --pred preds.json`

---

## Autostart via systemd
```bash
sudo cp systemd/pothole-mapper.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pothole-mapper.service
```
