"""Automated unit & integration tests for AI Traffic Speed Radar CV."""

from __future__ import annotations

import csv
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.generate_demo_traffic import DEFAULT_SCENARIO, generate_demo_video
from src.speed_radar import HomographyCalibrator, RoadCalibration, SpeedRadarPipeline


class TestTrafficSpeedRadar(unittest.TestCase):
    def test_homography_roundtrip_and_lane_calibration(self) -> None:
        cal = RoadCalibration()
        hom = HomographyCalibrator(cal)

        # Round-trip meters -> pixels -> meters across all 4 lanes
        for lane_idx, x_m in enumerate((2.0, 6.0, 10.0, 14.0), start=1):
            for y_m in (10.0, 40.0, 70.0):
                px, py = hom.meters_to_pixel(x_m, y_m)
                rx_m, ry_m = hom.pixel_to_meters(px, py)
                self.assertAlmostEqual(rx_m, x_m, delta=0.05)
                self.assertAlmostEqual(ry_m, y_m, delta=0.05)
                self.assertEqual(hom.assign_lane(rx_m), f"Lane {lane_idx}")
                self.assertTrue(hom.is_inside_roi(px, py))

    def test_end_to_end_synthetic_traffic_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video_path = root / "demo_traffic.avi"
            truth_path = root / "ground_truth.json"
            csv_path = root / "telemetry.csv"
            out_video = root / "annotated.avi"
            json_out = root / "summary.json"

            manifest = generate_demo_video(
                output_video=video_path,
                ground_truth_json=truth_path,
                duration_s=6.5,
                fps=30.0,
            )
            self.assertTrue(video_path.exists())
            self.assertTrue(truth_path.exists())
            self.assertEqual(manifest["frames"], 195)

            pipeline = SpeedRadarPipeline(
                calibration=RoadCalibration(speed_limit_kmh=90.0),
                detector_mode="opencv",
            )
            summary = pipeline.process_video(
                video_path=video_path,
                csv_out=csv_path,
                video_out=out_video,
                json_out=json_out,
            )

            self.assertTrue(csv_path.exists())
            self.assertTrue(out_video.exists())
            self.assertTrue(json_out.exists())
            self.assertEqual(summary["frames_processed"], 195)
            self.assertGreaterEqual(summary["vehicles_tracked"], len(DEFAULT_SCENARIO))
            self.assertGreaterEqual(summary["overspeed_violations"], 1)

            # Verify measured speeds per lane against ground-truth vehicle speeds
            by_lane = {row["lane"]: row["avg_speed_kmh"] for row in summary["telemetry"]}
            for vehicle in DEFAULT_SCENARIO:
                lane_key = f"Lane {vehicle.lane}"
                self.assertIn(lane_key, by_lane, f"Missing telemetry track for {lane_key}")
                measured = by_lane[lane_key]
                self.assertAlmostEqual(
                    measured,
                    vehicle.speed_kmh,
                    delta=10.0,
                    msg=f"{lane_key} measured={measured} km/h vs ground_truth={vehicle.speed_kmh} km/h",
                )

            # Verify CSV schema
            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), summary["vehicles_tracked"])
            self.assertIn("avg_speed_kmh", rows[0])
            self.assertIn("overspeed_flag", rows[0])

    def test_web_simulator_js_syntax(self) -> None:
        html_path = Path(__file__).resolve().parent.parent / "web" / "index.html"
        content = html_path.read_text(encoding="utf-8")
        match = re.search(r"<script>([\s\S]*?)</script>", content)
        self.assertIsNotNone(match, "Inline script missing from web/index.html")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(match.group(1))
            js_file = tf.name
        try:
            proc = subprocess.run(["node", "--check", js_file], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"JS syntax error: {proc.stderr}")
        finally:
            Path(js_file).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
