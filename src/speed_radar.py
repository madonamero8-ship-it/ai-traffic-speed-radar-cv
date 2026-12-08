#!/usr/bin/env python3
"""
AI Traffic Speed Radar CV — Core Homography & Multi-Object Speed Estimator
==========================================================================
Author:  Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي)
Role:    AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
Web:     https://tantajobs.com | https://tantajobs.com/projects
Contact: WhatsApp +20 109 803 0332
License: MIT

Combines Bird's-Eye perspective homography (`cv2.getPerspectiveTransform`),
lane calibration, YOLOv8/ByteTrack (optional) or OpenCV calibrated motion
detection, velocity smoothing, HUD annotation rendering, and CSV/JSON
telemetry export.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# COCO vehicle class IDs for YOLOv8
YOLO_VEHICLE_CLASSES: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class RoadCalibration:
    """Camera-to-road Bird's-Eye perspective calibration parameters."""

    # 4 image-space polygon corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    src_quad: Tuple[Tuple[float, float], ...] = (
        (350.0, 150.0),
        (610.0, 150.0),
        (890.0, 520.0),
        (70.0, 520.0),
    )
    road_width_m: float = 16.0
    road_length_m: float = 80.0
    num_lanes: int = 4
    speed_limit_kmh: float = 90.0

    def dst_quad(self) -> np.ndarray:
        """Metric ground-plane rectangle (meters) matching `src_quad`."""
        return np.array(
            [
                [0.0, 0.0],
                [self.road_width_m, 0.0],
                [self.road_width_m, self.road_length_m],
                [0.0, self.road_length_m],
            ],
            dtype=np.float32,
        )


class HomographyCalibrator:
    """Projects 2D camera pixels into Bird's-Eye metric ground coordinates (meters)."""

    def __init__(self, calibration: RoadCalibration) -> None:
        self.calibration = calibration
        self.src_pts = np.array(calibration.src_quad, dtype=np.float32)
        self.dst_pts = calibration.dst_quad()
        self.matrix: np.ndarray = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        self.inv_matrix: np.ndarray = cv2.getPerspectiveTransform(self.dst_pts, self.src_pts)

    def pixel_to_meters(self, x: float, y: float) -> Tuple[float, float]:
        """Map a ground-contact pixel coordinate (x, y) to road meters (X_m, Y_m)."""
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, self.matrix)[0, 0]
        return float(projected[0]), float(projected[1])

    def meters_to_pixel(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Map road meters (X_m, Y_m) back into camera image pixel space."""
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, self.inv_matrix)[0, 0]
        return float(projected[0]), float(projected[1])

    def is_inside_roi(self, x: float, y: float, margin_m: float = 1.5) -> bool:
        """Check whether pixel (x, y) projects inside the calibrated road zone."""
        x_m, y_m = self.pixel_to_meters(x, y)
        return (
            -margin_m <= x_m <= self.calibration.road_width_m + margin_m
            and -margin_m <= y_m <= self.calibration.road_length_m + margin_m
        )

    def assign_lane(self, x_m: float) -> str:
        """Assign a Bird's-Eye lateral coordinate X_m to a calibrated lane label."""
        lane_width = self.calibration.road_width_m / max(self.calibration.num_lanes, 1)
        idx = int(math.floor(x_m / lane_width)) + 1
        idx = max(1, min(self.calibration.num_lanes, idx))
        return f"Lane {idx}"


@dataclass
class Detection:
    """Single-frame vehicle detection bounding box."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    vehicle_class: str = "car"
    external_track_id: Optional[int] = None

    @property
    def ground_anchor(self) -> Tuple[float, float]:
        """Bottom-center pixel where vehicle tires contact the road plane."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, float(y2))


@dataclass
class TrackState:
    """Persistent multi-frame vehicle track with metric telemetry."""

    track_id: int
    vehicle_class: str
    bbox: Tuple[int, int, int, int]
    first_frame: int
    last_frame: int
    missed_frames: int = 0
    history_m: Deque[Tuple[int, float, float]] = field(default_factory=lambda: deque(maxlen=90))
    speed_samples_kmh: List[float] = field(default_factory=list)
    current_speed_kmh: float = 0.0
    max_speed_kmh: float = 0.0
    lane: str = "Lane 1"
    total_distance_m: float = 0.0

    def update(
        self,
        frame_idx: int,
        bbox: Tuple[int, int, int, int],
        x_m: float,
        y_m: float,
        lane: str,
        fps: float,
        window_frames: int = 12,
    ) -> None:
        if self.history_m:
            _, prev_x, prev_y = self.history_m[-1]
            step_d = math.hypot(x_m - prev_x, y_m - prev_y)
            if step_d < 8.0:  # reject sudden tracker jumps
                self.total_distance_m += step_d

        self.bbox = bbox
        self.last_frame = frame_idx
        self.missed_frames = 0
        self.lane = lane
        self.history_m.append((frame_idx, x_m, y_m))

        # Estimate instantaneous smoothed speed over a temporal window
        if len(self.history_m) >= 5:
            ref_idx = max(0, len(self.history_m) - window_frames)
            f0, x0, y0 = self.history_m[ref_idx]
            dt = (frame_idx - f0) / max(fps, 1e-6)
            if dt >= 0.15:
                dist_m = math.hypot(x_m - x0, y_m - y0)
                speed_kmh = (dist_m / dt) * 3.6
                if 2.0 <= speed_kmh <= 260.0:
                    self.speed_samples_kmh.append(speed_kmh)
                    recent = self.speed_samples_kmh[-7:]
                    self.current_speed_kmh = float(np.median(recent))
                    if self.current_speed_kmh > self.max_speed_kmh:
                        self.max_speed_kmh = self.current_speed_kmh

    @property
    def avg_speed_kmh(self) -> float:
        if not self.speed_samples_kmh:
            return 0.0
        # Trimmed robust median eliminates entry/exit edge distortion
        arr = np.array(self.speed_samples_kmh, dtype=np.float64)
        q25, q75 = np.percentile(arr, [20, 80])
        inliers = arr[(arr >= q25) & (arr <= q75)]
        return float(np.mean(inliers)) if len(inliers) else float(np.median(arr))


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) between two xyxy bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter_area / float(area_a + area_b - inter_area)


class MetricMultiObjectTracker:
    """ByteTrack-inspired metric + IoU tracker with Bird's-Eye speed telemetry."""

    def __init__(
        self,
        calibrator: HomographyCalibrator,
        fps: float,
        max_missed_frames: int = 12,
        max_match_dist_m: float = 5.5,
    ) -> None:
        self.calibrator = calibrator
        self.fps = fps
        self.max_missed_frames = max_missed_frames
        self.max_match_dist_m = max_match_dist_m
        self.next_id = 1
        self.active_tracks: Dict[int, TrackState] = {}
        self.completed_tracks: Dict[int, TrackState] = {}

    def step(self, frame_idx: int, detections: Sequence[Detection]) -> List[TrackState]:
        """Associate current frame detections with active tracks."""
        det_proj: List[Tuple[Detection, float, float, str]] = []
        for det in detections:
            gx, gy = det.ground_anchor
            if not self.calibrator.is_inside_roi(gx, gy, margin_m=2.0):
                continue
            x_m, y_m = self.calibrator.pixel_to_meters(gx, gy)
            lane = self.calibrator.assign_lane(x_m)
            det_proj.append((det, x_m, y_m, lane))

        matched_track_ids = set()
        matched_det_indices = set()

        # Priority 1: Use ByteTrack external IDs if provided by Ultralytics
        for d_idx, (det, x_m, y_m, lane) in enumerate(det_proj):
            if det.external_track_id is not None:
                tid = det.external_track_id
                if tid not in self.active_tracks:
                    self.active_tracks[tid] = TrackState(
                        track_id=tid,
                        vehicle_class=det.vehicle_class,
                        bbox=det.bbox,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                    )
                self.active_tracks[tid].update(frame_idx, det.bbox, x_m, y_m, lane, self.fps)
                matched_track_ids.add(tid)
                matched_det_indices.add(d_idx)

        # Priority 2: Combined Bird's-Eye metric distance + IoU greedy association
        unmatched_tracks = [
            t for tid, t in self.active_tracks.items() if tid not in matched_track_ids
        ]
        candidate_pairs: List[Tuple[float, int, int]] = []
        for track in unmatched_tracks:
            if not track.history_m:
                continue
            _, tx_m, ty_m = track.history_m[-1]
            # Constant-velocity forward prediction in Bird's-Eye meters
            if len(track.history_m) >= 2:
                f_prev, px_m, py_m = track.history_m[-2]
                df = max(1, track.history_m[-1][0] - f_prev)
                vx = (tx_m - px_m) / df
                vy = (ty_m - py_m) / df
                gap = max(1, frame_idx - track.last_frame)
                pred_x = tx_m + vx * gap
                pred_y = ty_m + vy * gap
            else:
                pred_x, pred_y = tx_m, ty_m

            for d_idx, (det, x_m, y_m, _) in enumerate(det_proj):
                if d_idx in matched_det_indices:
                    continue
                dist_m = math.hypot(x_m - pred_x, y_m - pred_y)
                iou = compute_iou(track.bbox, det.bbox)
                if dist_m <= self.max_match_dist_m or iou >= 0.25:
                    cost = dist_m - (iou * 2.5)
                    candidate_pairs.append((cost, track.track_id, d_idx))

        candidate_pairs.sort(key=lambda item: item[0])
        for _, tid, d_idx in candidate_pairs:
            if tid in matched_track_ids or d_idx in matched_det_indices:
                continue
            det, x_m, y_m, lane = det_proj[d_idx]
            self.active_tracks[tid].update(frame_idx, det.bbox, x_m, y_m, lane, self.fps)
            matched_track_ids.add(tid)
            matched_det_indices.add(d_idx)

        # Spawn new tracks for unmatched detections
        for d_idx, (det, x_m, y_m, lane) in enumerate(det_proj):
            if d_idx in matched_det_indices:
                continue
            tid = self.next_id
            self.next_id += 1
            track = TrackState(
                track_id=tid,
                vehicle_class=det.vehicle_class,
                bbox=det.bbox,
                first_frame=frame_idx,
                last_frame=frame_idx,
            )
            track.update(frame_idx, det.bbox, x_m, y_m, lane, self.fps)
            self.active_tracks[tid] = track
            matched_track_ids.add(tid)

        # Age and retire lost tracks
        retired_ids = []
        for tid, track in self.active_tracks.items():
            if tid not in matched_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    retired_ids.append(tid)

        for tid in retired_ids:
            self.completed_tracks[tid] = self.active_tracks.pop(tid)

        return list(self.active_tracks.values())

    def all_tracks(self) -> List[TrackState]:
        """Return all active and retired tracks sorted by track ID."""
        merged = dict(self.completed_tracks)
        merged.update(self.active_tracks)
        return [merged[k] for k in sorted(merged.keys())]


class VehicleDetector:
    """Dual-mode detector: YOLOv8 + ByteTrack (optional) or OpenCV Background Subtraction."""

    def __init__(
        self,
        mode: str = "auto",
        yolo_weights: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        background_frame: Optional[np.ndarray] = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.yolo_model = None
        self.active_mode = "opencv"
        self.background_gray: Optional[np.ndarray] = None
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=32, detectShadows=True
        )

        if mode in ("yolo", "auto"):
            try:
                from ultralytics import YOLO  # type: ignore

                if mode == "yolo" or Path(yolo_weights).exists():
                    self.yolo_model = YOLO(yolo_weights)
                    self.active_mode = "yolo"
            except Exception:
                if mode == "yolo":
                    raise RuntimeError(
                        "YOLOv8 requested (--detector yolo) but `ultralytics` is not installed. "
                        "Install via `pip install ultralytics` or use `--detector opencv`."
                    )

        if background_frame is not None:
            self.set_background_reference(background_frame)

    def set_background_reference(self, frame: np.ndarray) -> None:
        """Prime OpenCV detector with a clean static median road background."""
        self.background_gray = cv2.GaussianBlur(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0
        )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if self.active_mode == "yolo" and self.yolo_model is not None:
            return self._detect_yolo(frame)
        return self._detect_opencv(frame)

    def _detect_yolo(self, frame: np.ndarray) -> List[Detection]:
        results = self.yolo_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            classes=list(YOLO_VEHICLE_CLASSES.keys()),
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            tid = int(box.id[0].item()) if box.id is not None else None
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    vehicle_class=YOLO_VEHICLE_CLASSES.get(cls_id, "car"),
                    external_track_id=tid,
                )
            )
        return detections

    def _detect_opencv(self, frame: np.ndarray) -> List[Detection]:
        if self.background_gray is not None:
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            diff = cv2.absdiff(gray, self.background_gray)
            _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        else:
            raw_mask = self.mog2.apply(frame)
            _, mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 320:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 16 or h < 12:
                continue
            aspect = h / max(float(w), 1.0)
            # Heuristic class estimation based on bounding box aspect/size
            if area > 9500 or (aspect > 1.15 and area > 5000):
                v_class = "truck"
            elif area < 1400 and w < 38:
                v_class = "motorcycle"
            else:
                v_class = "car"
            detections.append(
                Detection(
                    bbox=(x, y, x + w, y + h),
                    confidence=0.92,
                    vehicle_class=v_class,
                )
            )
        return detections


def open_video_writer(
    output_path: Path, fps: float, frame_size: Tuple[int, int]
) -> cv2.VideoWriter:
    """Create a cross-platform OpenCV VideoWriter trying available codecs in order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    codecs = ("MJPG", "XVID") if suffix == ".avi" else ("mp4v", "avc1", "H264", "MJPG")
    for codec in codecs:
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            frame_size,
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(
        f"Failed to initialize OpenCV VideoWriter at {output_path} with codecs {codecs}"
    )


def estimate_static_background(video_path: Path, sample_count: int = 24) -> Optional[np.ndarray]:
    """Compute a clean per-pixel temporal median background image from a fixed traffic camera."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    indices = np.linspace(0, max(0, total - 1), num=min(sample_count, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    if not frames:
        return None
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


class SpeedRadarPipeline:
    """End-to-end traffic video speed radar analyzer with HUD rendering & CSV export."""

    def __init__(
        self,
        calibration: Optional[RoadCalibration] = None,
        detector_mode: str = "auto",
        yolo_weights: str = "yolov8n.pt",
    ) -> None:
        self.calibration = calibration or RoadCalibration()
        self.calibrator = HomographyCalibrator(self.calibration)
        self.detector_mode = detector_mode
        self.yolo_weights = yolo_weights

    def _draw_hud(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackState],
        frame_idx: int,
        fps: float,
    ) -> np.ndarray:
        canvas = frame.copy()
        h_img, w_img = canvas.shape[:2]

        # 1. Draw calibrated homography ROI polygon and metric lane boundaries
        quad_pts = np.array(self.calibration.src_quad, dtype=np.int32)
        cv2.polylines(canvas, [quad_pts], isClosed=True, color=(0, 220, 255), thickness=2)

        lane_w = self.calibration.road_width_m / self.calibration.num_lanes
        for lane_i in range(1, self.calibration.num_lanes):
            x_m = lane_i * lane_w
            p_top = self.calibrator.meters_to_pixel(x_m, 0.0)
            p_bot = self.calibrator.meters_to_pixel(x_m, self.calibration.road_length_m)
            cv2.line(
                canvas,
                (int(p_top[0]), int(p_top[1])),
                (int(p_bot[0]), int(p_bot[1])),
                (80, 180, 220),
                1,
                cv2.LINE_AA,
            )

        # 2. Draw tracked vehicles + speed badges + trajectory trails
        limit = self.calibration.speed_limit_kmh
        for track in tracks:
            if track.missed_frames > 2:
                continue
            x1, y1, x2, y2 = track.bbox
            spd = track.current_speed_kmh
            if spd > limit:
                color = (40, 50, 255)  # Red (BGR) overspeed alert
            elif spd > limit * 0.85:
                color = (0, 190, 255)  # Amber caution
            else:
                color = (80, 235, 110)  # Green normal

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"#{track.track_id} {track.vehicle_class} | {spd:.1f} km/h"
            if spd > limit:
                label += " [ALERT]"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            badge_y = max(th + 8, y1 - 6)
            cv2.rectangle(canvas, (x1, badge_y - th - 6), (x1 + tw + 10, badge_y + 2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, badge_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 15, 20),
                1,
                cv2.LINE_AA,
            )

            # Trail projected back from Bird's-Eye history
            pts = [
                tuple(int(v) for v in self.calibrator.meters_to_pixel(xm, ym))
                for _, xm, ym in list(track.history_m)[-18:]
            ]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        # 3. Draw Top-Right Bird's-Eye Mini Radar Map
        map_w, map_h = 130, 220
        ox, oy = w_img - map_w - 16, 16
        overlay = canvas.copy()
        cv2.rectangle(overlay, (ox, oy), (ox + map_w, oy + map_h), (18, 24, 38), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        cv2.rectangle(canvas, (ox, oy), (ox + map_w, oy + map_h), (0, 220, 255), 1)
        cv2.putText(
            canvas,
            "BIRD'S-EYE (m)",
            (ox + 10, oy + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
        for track in tracks:
            if not track.history_m or track.missed_frames > 2:
                continue
            _, xm, ym = track.history_m[-1]
            rx = int(ox + 10 + (xm / self.calibration.road_width_m) * (map_w - 20))
            ry = int(oy + 24 + (ym / self.calibration.road_length_m) * (map_h - 32))
            rx = max(ox + 4, min(ox + map_w - 4, rx))
            ry = max(oy + 22, min(oy + map_h - 4, ry))
            dot_c = (40, 50, 255) if track.current_speed_kmh > limit else (80, 235, 110)
            cv2.circle(canvas, (rx, ry), 4, dot_c, -1)

        # 4. Top-Left HUD telemetry header
        cv2.rectangle(canvas, (12, 12), (370, 64), (18, 24, 38), -1)
        cv2.rectangle(canvas, (12, 12), (370, 64), (0, 220, 255), 1)
        cv2.putText(
            canvas,
            f"AI TRAFFIC SPEED RADAR CV | LIMIT: {limit:.0f} km/h",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Frame {frame_idx:04d} | t={frame_idx / max(fps, 1.0):.2f}s | Active: {len(tracks)}",
            (22, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 240, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def process_video(
        self,
        video_path: Path,
        csv_out: Optional[Path] = None,
        video_out: Optional[Path] = None,
        json_out: Optional[Path] = None,
    ) -> Dict[str, object]:
        """Run detection, homography speed estimation, and export telemetry."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        bg_frame = estimate_static_background(video_path) if self.detector_mode != "yolo" else None
        detector = VehicleDetector(
            mode=self.detector_mode,
            yolo_weights=self.yolo_weights,
            background_frame=bg_frame,
        )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video stream: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if video_out is not None:
            video_out = Path(video_out)
            writer = open_video_writer(video_out, fps, (width, height))

        tracker = MetricMultiObjectTracker(self.calibrator, fps=fps)
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            detections = detector.detect(frame)
            active = tracker.step(frame_idx, detections)
            if writer is not None:
                annotated = self._draw_hud(frame, active, frame_idx, fps)
                writer.write(annotated)
            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()

        # Filter out short noise tracks (< 8 frames or < 8m traveled)
        valid_tracks = [
            t
            for t in tracker.all_tracks()
            if len(t.speed_samples_kmh) >= 4 and t.total_distance_m >= 8.0
        ]

        rows = []
        overspeed_count = 0
        for track in valid_tracks:
            avg_spd = round(track.avg_speed_kmh, 2)
            max_spd = round(track.max_speed_kmh, 2)
            overspeed = avg_spd > self.calibration.speed_limit_kmh
            if overspeed:
                overspeed_count += 1
            rows.append(
                {
                    "track_id": track.track_id,
                    "vehicle_class": track.vehicle_class,
                    "lane": track.lane,
                    "frame_first": track.first_frame,
                    "frame_last": track.last_frame,
                    "avg_speed_kmh": avg_spd,
                    "max_speed_kmh": max_spd,
                    "overspeed_flag": overspeed,
                    "distance_m": round(track.total_distance_m, 2),
                    "timestamp_s": round(track.first_frame / max(fps, 1.0), 2),
                }
            )

        if csv_out is not None:
            csv_out = Path(csv_out)
            csv_out.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "track_id",
                "vehicle_class",
                "lane",
                "frame_first",
                "frame_last",
                "avg_speed_kmh",
                "max_speed_kmh",
                "overspeed_flag",
                "distance_m",
                "timestamp_s",
            ]
            with csv_out.open("w", newline="", encoding="utf-8") as fh:
                csv_writer = csv.DictWriter(fh, fieldnames=fieldnames)
                csv_writer.writeheader()
                csv_writer.writerows(rows)

        summary: Dict[str, object] = {
            "video": str(video_path),
            "detector_mode": detector.active_mode,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "speed_limit_kmh": self.calibration.speed_limit_kmh,
            "vehicles_tracked": len(rows),
            "overspeed_violations": overspeed_count,
            "mean_speed_kmh": round(
                float(np.mean([r["avg_speed_kmh"] for r in rows])) if rows else 0.0, 2
            ),
            "telemetry": rows,
        }

        if json_out is not None:
            json_out = Path(json_out)
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Traffic Speed Radar CV — Bird's-Eye Homography Vehicle Speed Estimator"
    )
    parser.add_argument("--video", required=True, type=Path, help="Input highway video (.mp4)")
    parser.add_argument("--csv", type=Path, default=Path("output/telemetry.csv"), help="CSV export path")
    parser.add_argument("--out", type=Path, default=None, help="Optional annotated MP4 video output")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON summary output")
    parser.add_argument("--speed-limit", type=float, default=90.0, help="Speed limit in km/h")
    parser.add_argument(
        "--detector",
        choices=("auto", "opencv", "yolo"),
        default="auto",
        help="Detection backend (`auto` uses YOLOv8 if weights+ultralytics available, else OpenCV)",
    )
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLOv8 model weights path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_cli().parse_args(argv)
    cal = RoadCalibration(speed_limit_kmh=args.speed_limit)
    pipeline = SpeedRadarPipeline(
        calibration=cal,
        detector_mode=args.detector,
        yolo_weights=args.weights,
    )
    summary = pipeline.process_video(
        video_path=args.video,
        csv_out=args.csv,
        video_out=args.out,
        json_out=args.json,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
