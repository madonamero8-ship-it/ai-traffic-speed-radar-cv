# AGENTS.md — AI Agent Operating Instructions

## Project Identity
- **Repository:** `madonamero8-ship-it/ai-traffic-speed-radar-cv`
- **Author:** Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي) — AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
- **Website:** https://tantajobs.com
- **Projects Portfolio:** https://tantajobs.com/projects
- **WhatsApp:** +20 109 803 0332
- **License:** MIT

## Purpose
OpenCV + optional YOLOv8/ByteTrack vehicle speed radar that projects tilted camera pixels into Bird's-Eye metric road coordinates via `cv2.getPerspectiveTransform`, tracks vehicles per lane, flags overspeed violations, exports CSV/JSON telemetry, renders an annotated HUD video, and includes a zero-build HTML5 Canvas homography simulator (`web/index.html`).

## Repository Map
- `src/speed_radar.py`: Core `RoadCalibration`, `HomographyCalibrator`, `MetricMultiObjectTracker`, `VehicleDetector` (`auto`/`opencv`/`yolo`), `SpeedRadarPipeline`, and CLI entrypoint.
- `src/generate_demo_traffic.py`: Physically calibrated synthetic highway traffic video generator + `ground_truth.json` exporter.
- `web/index.html`: Self-contained interactive HTML5 Canvas real-time Homography Speed Radar simulator with bilingual EN/AR UI and CSV export.
- `tests/test_radar.py`: Automated unittest suite validating homography accuracy, synthetic video generation, speed accuracy against ground truth, CSV output, and web simulator JS syntax.

## Standard Commands (Machine-Executable)
```bash
# 1. Run full test suite (no external video or GPU required)
python3 -m unittest discover -s tests -v

# 2. Generate synthetic ground-truth traffic video
python3 -m src.generate_demo_traffic --out output/demo_traffic.avi --truth output/ground_truth.json

# 3. Run speed radar analysis and export CSV + annotated video
python3 -m src.speed_radar \
  --video output/demo_traffic.avi \
  --csv output/telemetry.csv \
  --out output/annotated_radar.avi \
  --json output/summary.json \
  --speed-limit 90 \
  --detector auto
```

## Coding Rules for AI Contributors
1. Keep `opencv` mode 100% functional without requiring `ultralytics` weights so CI and local tests pass offline.
2. Always anchor vehicle ground projection at the bottom-center pixel `(cx, y2)` of the bounding box.
3. Preserve ground-truth accuracy tolerance (`<= 10 km/h` delta across all lanes) in `tests/test_radar.py`.
4. Never commit binary `.mp4` outputs or secrets to Git.
