# Architecture & Design Notes

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Steel Mill Sensor Network                     │
│                                                                  │
│  ┌──────────┐  RS485/Modbus   ┌──────────────────────────────┐  │
│  │ Sensor   │────────────────▶│  C++ Real-Time Processor     │  │
│  │ (RS485)  │◀────────────────│  - Ring buffer smoothing     │  │
│  └──────────┘  Framed request │  - Tolerance alerting        │  │
│                               │  - CSV logging               │  │
│  ┌──────────┐  ETN/IP (TCP)   └──────────────┬───────────────┘  │
│  │ Sensor   │────────────────────────────────│                  │
│  │ (ETN/IP) │                                │ sensor_log.csv   │
│  └──────────┘                                ▼                  │
│                               ┌──────────────────────────────┐  │
│                               │  Python ML Pipeline          │  │
│                               │  - Isolation Forest          │  │
│                               │  - Feature engineering       │  │
│                               │  - Anomaly flagging          │  │
│                               └──────────────┬───────────────┘  │
│                                              │                  │
│  ┌───────────────────────────────────────────▼───────────────┐  │
│  │  Python Vision Module                                     │  │
│  │  - Canny edge detection                                   │  │
│  │  - Contour analysis                                       │  │
│  │  - Defect bounding boxes + severity score                 │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## RS485 / Modbus RTU Protocol

The sensor is addressed using **Modbus RTU** framing over RS485:

| Byte offset | Field | Value |
|---|---|---|
| 0 | Device ID | `0x01` |
| 1 | Function code | `0x03` (Read Holding Registers) |
| 2–3 | Register address | `0x0000` |
| 4–5 | Register count | `0x0001` |
| 6–7 | CRC16 (Modbus) | computed |

Response register value is encoded as `uint16` in units of **0.01 mm** (e.g. `0x1388` = 5000 = 50.00 mm).

## EtherNet/IP (ETN/IP) Protocol

Uses the **CIP (Common Industrial Protocol)** encapsulated over TCP:
- Port: `44818`
- Session established via `RegisterSession` command (`0x0065`)
- Tag read via `SendRRData` with CIP Read Tag service
- Value returned as `REAL` (IEEE 754 float32)

See `src/python/sensor_reader.py` for simulated session flow.

## C++ Real-Time Processor

- **Ring buffer** (default window = 8 samples) for sliding-window smoothing
- **Alert thresholds** (configurable):
  - `WARNING`: |smoothed − nominal| > 0.5 mm
  - `FAULT`:   |smoothed − nominal| > 1.5 mm
- **Alert callback** allows plugging in PLC/SCADA notification handlers
- Thread-safe by design (single-producer pattern at 10 Hz)

## Python ML Pipeline

### Feature Engineering (per sample)
| Feature | Description |
|---|---|
| `value` | Raw diameter reading (mm) |
| `dev_nom` | Absolute deviation from nominal |
| `roll_std` | Rolling standard deviation (window=8) |
| `roc` | Rate of change (|Δ| between consecutive samples) |

### Model: Isolation Forest
- **Why Isolation Forest?** Unsupervised; ideal for manufacturing where labelled fault data is scarce. Fast O(n log n) training.
- `contamination=0.05` → expects ~5% anomaly rate in training data
- `n_estimators=200` for stable scoring

### Decision boundary
A sample is flagged **ANOMALY** when `score_sample < 0` (Isolation Forest convention). The raw score is exported alongside the binary flag for downstream thresholding.

## Vision Module

Pipeline: `Load → Grayscale → Gaussian Blur → Canny → Dilate → Find Contours → Filter → Score → Annotate`

### Severity Scoring
```
severity = min(1.0, Σ(defect_area_px) / total_image_px × 50)
```
| Range | Level |
|---|---|
| 0.00 – 0.30 | LOW |
| 0.30 – 0.60 | MEDIUM |
| 0.60 – 1.00 | HIGH |
