# 🏭 Steel Mill Dimensional Measurement System

A mini project simulating a real-time dimensional measurement pipeline in a steel mill environment — covering RS485 sensor communication, C++ real-time data processing, and Python-based ML anomaly detection with image processing.

---

## 📐 Project Overview

In steel mills, dimensional accuracy (e.g. bar/rod diameter, thickness) is critical. This project simulates the full pipeline:

```
[RS485 Sensor Simulator] → [C++ Real-Time Processor] → [Python ML Anomaly Detector]
                                                       → [Python Image Processing (edge detection)]
```

---

## 🗂️ Project Structure

```
steel-mill-sensor-system/
├── src/
│   ├── cpp/
│   │   ├── rs485_simulator.cpp      # Simulates RS485 sensor read/write via serial protocol
│   │   ├── rs485_simulator.h
│   │   ├── realtime_processor.cpp   # Real-time data buffer + threshold alerting
│   │   ├── realtime_processor.h
│   │   └── main.cpp                 # Entry point: runs sensor loop + processor
│   └── python/
│       ├── sensor_reader.py         # Reads C++ output / simulates ETN-IP TCP stream
│       ├── anomaly_detector.py      # ML-based anomaly detection (Isolation Forest)
│       ├── image_processor.py       # Simulated vision inspection (edge + defect detection)
│       └── dashboard.py             # CLI dashboard: live sensor stats + alerts
├── data/
│   ├── sample_sensor_log.csv        # Sample sensor readings for ML training
│   └── sample_defect_image.png      # Synthetic steel surface image for CV demo
├── tests/
│   ├── test_anomaly_detector.py
│   └── test_image_processor.py
├── docs/
│   └── architecture.md
├── CMakeLists.txt
├── requirements.txt
└── README.md
```

---

## ⚙️ C++ Component — RS485 Simulator & Real-Time Processor

### What it does
- Simulates RS485 frame encoding/decoding (Modbus RTU-style)
- Generates dimensional measurements (diameter in mm) with noise + occasional fault injection
- Runs a ring buffer for real-time smoothing
- Triggers alerts when readings exceed tolerance bands

### Build & Run

```bash
mkdir build && cd build
cmake ..
make
./steel_mill_sensor
```

**Sample output:**
```
[RS485] Frame TX: 01 03 00 00 00 01 84 0A
[RS485] Frame RX: 01 03 02 13 88 B8 4A
[PROCESSOR] Measurement: 50.00 mm | Smoothed: 49.98 mm | Status: OK
[PROCESSOR] Measurement: 51.43 mm | Smoothed: 50.21 mm | Status: WARNING - upper tolerance exceeded
```

---

## 🐍 Python Component — ML Anomaly Detection

### What it does
- Reads sensor CSV log (or live TCP stream simulating ETN/IP)
- Trains an **Isolation Forest** model on normal dimensional readings
- Flags anomalies in real-time with confidence scores
- Saves model for deployment

### Run

```bash
pip install -r requirements.txt
python src/python/anomaly_detector.py --input data/sample_sensor_log.csv
```

**Sample output:**
```
[ML] Training Isolation Forest on 500 samples...
[ML] Model trained. Contamination=0.05
[ML] Sample 487: diameter=50.01mm → NORMAL  (score: 0.312)
[ML] Sample 488: diameter=54.87mm → ANOMALY (score: -0.423) ⚠️
```

---

## 👁️ Python Component — Vision Inspection (Image Processing)

### What it does
- Simulates a camera-based surface inspection module
- Applies **Canny edge detection** + **contour analysis** to detect surface defects
- Outputs annotated images with defect bounding boxes + severity score

### Run

```bash
python src/python/image_processor.py --image data/sample_defect_image.png
```

**Sample output:**
```
[VISION] Image loaded: 512x512
[VISION] Edge detection: Canny (low=50, high=150)
[VISION] Contours found: 7
[VISION] Defect regions: 2  |  Severity score: 0.34 (MEDIUM)
[VISION] Annotated image saved → data/output_annotated.png
```

---

## 📊 Live CLI Dashboard

```bash
python src/python/dashboard.py
```

Displays a live terminal dashboard showing rolling sensor readings, anomaly count, and alert history.

---

## 🧪 Tests

```bash
# Python tests
pytest tests/

# C++ (after build)
cd build && ctest
```

---

## 🔧 Requirements

**C++**
- C++17
- CMake ≥ 3.15

**Python**
- Python ≥ 3.9
- See `requirements.txt`

---

## 🏗️ Architecture Notes

See [docs/architecture.md](docs/architecture.md) for a full description of the data flow, protocol framing, and ML pipeline design.

---

## 💡 Relevance to Industrial Applications

| Feature | JD Relevance |
|---|---|
| RS485 frame encode/decode | Sensor readout via RS485 |
| ETN/IP TCP stream simulation | Sensor readout via ETN/IP |
| C++ ring buffer + alerting | Real-time embedded systems |
| Isolation Forest anomaly detection | ML for precision instrument inspection |
| Canny edge + contour detection | Machine vision module for defect detection |
| CSV logging + model persistence | Production documentation & data management |
