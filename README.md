# AI Traffic Speed Radar CV 🚗📡

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV Homography](https://img.shields.io/badge/OpenCV-Bird's--Eye%20Homography-0f766e.svg)](src/speed_radar.py)
[![YOLOv8 + ByteTrack](https://img.shields.io/badge/YOLOv8-ByteTrack%20Ready-2563eb.svg)](src/speed_radar.py)
[![Zero-Build Web Simulator](https://img.shields.io/badge/Web-HTML5%20Canvas%20Simulator-0891b2.svg)](web/index.html)

**Production-grade OpenCV + YOLOv8/ByteTrack Vehicle Speed Radar** using **Bird's-Eye Perspective Homography (`cv2.getPerspectiveTransform`)**, multi-lane metric calibration, smoothed km/h velocity tracking, overspeed violation alerts, CSV/JSON telemetry export, a synthetic ground-truth highway video generator, and an interactive **HTML5 Canvas Web Simulator**.

> **نظام رادار سرعة المرور بالرؤية الحاسوبية (Computer Vision)** — يحوّل إحداثيات كاميرا الطريق المائلة إلى إحداثيات مترية علوية (Bird's-Eye Homography)، يقيس سرعات المركبات بدقة بالكيلومتر/ساعة مع تحديد الحارة المرورية، يرصد مخالفات السرعة تلقائياً، ويصدّر تقارير CSV وفيديو معالج بالكامل، بالإضافة إلى **محاكي ويب تفاعلي** يعمل مباشرة داخل المتصفح بدون أي تثبيت.

---

## 🏗️ Architecture / معمارية النظام

```mermaid
flowchart LR
    VID["Highway Video / Synthetic Clip\n(src/generate_demo_traffic.py)"] --> DET["Dual Vehicle Detector\n(YOLOv8 + ByteTrack | OpenCV Static/MOG2)"]
    DET --> ANCHOR["Ground-Plane Tire Anchor\n(cx, y2)"]
    ANCHOR --> HOM["HomographyCalibrator\ncv2.getPerspectiveTransform (Pixel -> Meters)"]
    HOM --> TRK["MetricMultiObjectTracker\nLane Assignment + Windowed Velocity (km/h)"]
    TRK --> HUD["Annotated HUD Video + Mini Bird's-Eye Map"]
    TRK --> CSV["CSV & JSON Speed Telemetry\n+ Overspeed Violation Flags"]
```

---

## ✨ Key Features / المميزات الرئيسية

| Component | Description |
|---|---|
| **`src/speed_radar.py`** | Core `HomographyCalibrator` (`cv2.getPerspectiveTransform`), 4-lane metric assignment, dual-mode `VehicleDetector` (`ultralytics` YOLOv8 + ByteTrack when installed, automatic OpenCV static-median/MOG2 fallback), `MetricMultiObjectTracker` with velocity prediction & robust trimmed-mean speed estimation, HUD overlay renderer (with Bird's-Eye mini radar), and CSV/JSON export. |
| **`src/generate_demo_traffic.py`** | Generates a physically calibrated perspective highway `.mp4` clip where vehicles move at exact metric speeds (`62–118 km/h`) projected through inverse homography + `ground_truth.json` for zero-dependency local benchmarking. |
| **`web/index.html`** | Interactive single-file **HTML5 Canvas Traffic CV + Homography Simulator** featuring live 8-DOF homography matrix solver, draggable cyan ROI calibration corners, Bird's-Eye radar view, live speed-limit slider, Arabic/English toggle, and one-click CSV telemetry export. |
| **`tests/test_radar.py`** | End-to-end automated verification validating homography round-trip error `< 0.05m`, synthetic video generation, multi-lane speed estimation accuracy vs ground truth, CSV export schema, and web JS syntax. |

---

## 🚀 Quickstart / التشغيل السريع

### 1. Clone & Run Automated Tests (Works Out-of-the-Box!)

```bash
git clone https://github.com/madonamero8-ship-it/ai-traffic-speed-radar-cv.git
cd ai-traffic-speed-radar-cv
pip install -r requirements.txt

# Run automated unit + end-to-end synthetic radar accuracy tests
python3 -m unittest discover -s tests -v
```

### 2. Generate Synthetic Traffic Video & Run the Speed Radar CLI

```bash
# Step A: Generate calibrated perspective demo traffic clip + ground truth
python3 -m src.generate_demo_traffic \
  --out output/demo_traffic.avi \
  --truth output/ground_truth.json

# Step B: Analyze vehicle speeds, export CSV telemetry, and render HUD video
python3 -m src.speed_radar \
  --video output/demo_traffic.avi \
  --csv output/telemetry.csv \
  --out output/annotated_radar.avi \
  --json output/summary.json \
  --speed-limit 90 \
  --detector auto
```

### 3. Enable YOLOv8 + ByteTrack on Real Highway Footage

```bash
pip install ultralytics
python3 -m src.speed_radar \
  --video path/to/highway.mp4 \
  --detector yolo \
  --weights yolov8n.pt \
  --speed-limit 100 \
  --csv output/highway_telemetry.csv \
  --out output/highway_radar.mp4
```

### 4. Launch the Interactive Web Simulator (Zero Build Step)

Open [`web/index.html`](web/index.html) directly in Chrome, Safari, Brave, or Edge to drag the homography calibration corners in real time, inject overspeeding vehicles, inspect the live `3x3` projective homography matrix `H`, toggle Arabic/English, and export CSV telemetry.

---

## 📁 Project Structure

```text
ai-traffic-speed-radar-cv/
├── src/
│   ├── __init__.py
│   ├── speed_radar.py           # Homography calibrator, detector, tracker, HUD & CSV CLI
│   └── generate_demo_traffic.py # Physically accurate synthetic perspective traffic generator
├── web/
│   └── index.html               # Interactive HTML5 Canvas Homography & Speed Radar Simulator
├── tests/
│   └── test_radar.py            # Automated accuracy & integration test suite
├── AGENTS.md                    # Machine-readable instructions for AI coding agents
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 👨‍🏫 Author & Maintainer / المطور والجهة الداعمة

**Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي)**  
**AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy**

- 🌐 **Official Website:** [https://tantajobs.com](https://tantajobs.com)
- 🧩 **Projects Portfolio:** [https://tantajobs.com/projects](https://tantajobs.com/projects)
- 💬 **WhatsApp:** [+20 109 803 0332](https://wa.me/201098030332)

Licensed under the [MIT License](LICENSE).
