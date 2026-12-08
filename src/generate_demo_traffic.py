#!/usr/bin/env python3
"""
Synthetic Perspective Highway Traffic Generator (Ground-Truth Speed Benchmarker)
================================================================================
Author:  Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي)
Role:    AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
Web:     https://tantajobs.com | https://tantajobs.com/projects

Generates a physically accurate perspective traffic MP4 clip where vehicles move
at exact metric speeds (km/h) mapped through inverse Bird's-Eye homography, plus
a matching `ground_truth.json` manifest for deterministic radar accuracy testing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.speed_radar import HomographyCalibrator, RoadCalibration, open_video_writer


@dataclass(frozen=True)
class SyntheticVehicle:
    """Ground-truth simulated vehicle traveling down a calibrated lane."""

    name: str
    lane: int  # 1..4
    speed_kmh: float
    start_time_s: float
    length_m: float = 4.6
    width_m: float = 1.9
    height_ratio: float = 0.55
    color_bgr: Tuple[int, int, int] = (230, 140, 40)


DEFAULT_SCENARIO: Tuple[SyntheticVehicle, ...] = (
    SyntheticVehicle("sedan_lane1", lane=1, speed_kmh=68.0, start_time_s=0.35, color_bgr=(240, 160, 40)),
    SyntheticVehicle("fast_coupe_lane2", lane=2, speed_kmh=118.0, start_time_s=0.65, color_bgr=(55, 65, 245)),
    SyntheticVehicle("suv_lane3", lane=3, speed_kmh=84.0, start_time_s=1.20, length_m=5.0, width_m=2.1, color_bgr=(90, 220, 150)),
    SyntheticVehicle("truck_lane4", lane=4, speed_kmh=62.0, start_time_s=1.85, length_m=7.8, width_m=2.4, height_ratio=0.85, color_bgr=(220, 220, 235)),
)


def render_road_background(
    width: int,
    height: int,
    calibrator: HomographyCalibrator,
) -> np.ndarray:
    """Render static perspective asphalt highway with shoulders, guardrails, and dashed lanes."""
    cal = calibrator.calibration
    bg = np.full((height, width, 3), (38, 48, 36), dtype=np.uint8)

    # Sky / horizon gradient above road
    for y in range(0, 150):
        t = y / 150.0
        bg[y, :] = (
            int(58 + 30 * t),
            int(42 + 28 * t),
            int(28 + 20 * t),
        )

    # Extended road shoulders
    shoulder_m = [
        (-2.5, 0.0),
        (cal.road_width_m + 2.5, 0.0),
        (cal.road_width_m + 2.5, cal.road_length_m),
        (-2.5, cal.road_length_m),
    ]
    shoulder_px = np.array([calibrator.meters_to_pixel(x, y) for x, y in shoulder_m], dtype=np.int32)
    cv2.fillPoly(bg, [shoulder_px], (70, 74, 78))

    # Main asphalt deck
    asphalt_px = np.array(cal.src_quad, dtype=np.int32)
    cv2.fillPoly(bg, [asphalt_px], (48, 50, 54))

    # Solid white edge lines
    for edge_x in (0.15, cal.road_width_m - 0.15):
        p1 = calibrator.meters_to_pixel(edge_x, 0.0)
        p2 = calibrator.meters_to_pixel(edge_x, cal.road_length_m)
        cv2.line(bg, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (230, 235, 240), 2, cv2.LINE_AA)

    # Dashed metric lane dividers every 4m with 3m gap
    lane_w = cal.road_width_m / cal.num_lanes
    for lane_i in range(1, cal.num_lanes):
        x_m = lane_i * lane_w
        y_m = 2.0
        while y_m < cal.road_length_m - 2.0:
            p1 = calibrator.meters_to_pixel(x_m, y_m)
            p2 = calibrator.meters_to_pixel(x_m, min(cal.road_length_m, y_m + 3.5))
            cv2.line(bg, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (215, 215, 195), 2, cv2.LINE_AA)
            y_m += 7.5

    return bg


def draw_perspective_vehicle(
    frame: np.ndarray,
    calibrator: HomographyCalibrator,
    vehicle: SyntheticVehicle,
    front_y_m: float,
) -> None:
    """Project a 3D-extruded vehicle onto the perspective frame with ground-aligned bottom edge."""
    cal = calibrator.calibration
    lane_w = cal.road_width_m / cal.num_lanes
    center_x_m = (vehicle.lane - 0.5) * lane_w
    half_w = vehicle.width_m * 0.5
    rear_y_m = max(0.0, front_y_m - vehicle.length_m)

    # Footprint corners on the asphalt plane
    fl = calibrator.meters_to_pixel(center_x_m - half_w, front_y_m)
    fr = calibrator.meters_to_pixel(center_x_m + half_w, front_y_m)
    rr = calibrator.meters_to_pixel(center_x_m + half_w, rear_y_m)
    rl = calibrator.meters_to_pixel(center_x_m - half_w, rear_y_m)

    px_width = max(12.0, abs(fr[0] - fl[0]))
    body_h = px_width * vehicle.height_ratio

    # Shadow / lower chassis polygon strictly bounded at bottom by front_y_m
    base_poly = np.array([rl, rr, fr, fl], dtype=np.int32)
    shadow_color = tuple(max(15, int(c * 0.45)) for c in vehicle.color_bgr)
    cv2.fillPoly(frame, [base_poly], shadow_color)

    # Raised roof / cabin polygon shifted upward in image y
    roof_poly = np.array(
        [
            (rl[0], rl[1] - body_h * 0.72),
            (rr[0], rr[1] - body_h * 0.72),
            (fr[0], fr[1] - body_h),
            (fl[0], fl[1] - body_h),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [roof_poly], vehicle.color_bgr)

    # Front bumper face (aligns bottom-center of bounding box cleanly with front_y_m!)
    front_face = np.array(
        [
            (fl[0], fl[1] - body_h),
            (fr[0], fr[1] - body_h),
            fr,
            fl,
        ],
        dtype=np.int32,
    )
    bumper_color = tuple(max(20, int(c * 0.78)) for c in vehicle.color_bgr)
    cv2.fillPoly(frame, [front_face], bumper_color)

    # Windshield stripe for visual realism
    ws_y1 = int(fl[1] - body_h * 0.92)
    ws_y2 = int(fl[1] - body_h * 0.42)
    ws_x1 = int(fl[0] + px_width * 0.14)
    ws_x2 = int(fr[0] - px_width * 0.14)
    if ws_x2 > ws_x1 and ws_y2 > ws_y1:
        cv2.rectangle(frame, (ws_x1, ws_y1), (ws_x2, ws_y2), (45, 52, 68), -1)

    # Headlights
    hl_y = int(fl[1] - max(2.0, body_h * 0.18))
    hl_r = max(2, int(px_width * 0.08))
    cv2.circle(frame, (int(fl[0] + px_width * 0.16), hl_y), hl_r, (210, 250, 255), -1)
    cv2.circle(frame, (int(fr[0] - px_width * 0.16), hl_y), hl_r, (210, 250, 255), -1)


def generate_demo_video(
    output_video: Path,
    ground_truth_json: Optional[Path] = None,
    duration_s: float = 6.5,
    fps: float = 30.0,
    width: int = 960,
    height: int = 540,
    vehicles: Sequence[SyntheticVehicle] = DEFAULT_SCENARIO,
    calibration: Optional[RoadCalibration] = None,
) -> Dict[str, object]:
    """Generate a synthetic perspective highway video with exact metric ground-truth speeds."""
    cal = calibration or RoadCalibration()
    calibrator = HomographyCalibrator(cal)
    bg = render_road_background(width, height, calibrator)

    output_video = Path(output_video)
    writer = open_video_writer(output_video, fps, (width, height))

    total_frames = int(round(duration_s * fps))
    for frame_idx in range(total_frames):
        t = frame_idx / fps
        frame = bg.copy()

        # Paint farther vehicles before nearer vehicles (painter's algorithm)
        visible: List[Tuple[float, SyntheticVehicle]] = []
        for v in vehicles:
            if t < v.start_time_s:
                continue
            elapsed = t - v.start_time_s
            speed_ms = v.speed_kmh / 3.6
            front_y_m = 3.0 + elapsed * speed_ms
            if 3.0 <= front_y_m <= cal.road_length_m - 1.5:
                visible.append((front_y_m, v))

        visible.sort(key=lambda item: item[0])
        for front_y_m, v in visible:
            draw_perspective_vehicle(frame, calibrator, v, front_y_m)

        writer.write(frame)

    writer.release()

    manifest: Dict[str, object] = {
        "video": str(output_video),
        "width": width,
        "height": height,
        "fps": fps,
        "frames": total_frames,
        "road_width_m": cal.road_width_m,
        "road_length_m": cal.road_length_m,
        "vehicles": [
            {
                "name": v.name,
                "lane": f"Lane {v.lane}",
                "ground_truth_speed_kmh": v.speed_kmh,
                "start_time_s": v.start_time_s,
                "overspeed_at_90": v.speed_kmh > cal.speed_limit_kmh,
            }
            for v in vehicles
        ],
    }

    if ground_truth_json is not None:
        ground_truth_json = Path(ground_truth_json)
        ground_truth_json.parent.mkdir(parents=True, exist_ok=True)
        ground_truth_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic perspective highway traffic video")
    parser.add_argument("--out", type=Path, default=Path("output/demo_traffic.avi"))
    parser.add_argument("--truth", type=Path, default=Path("output/ground_truth.json"))
    parser.add_argument("--duration", type=float, default=6.5)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args(argv)
    manifest = generate_demo_video(
        output_video=args.out,
        ground_truth_json=args.truth,
        duration_s=args.duration,
        fps=args.fps,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
