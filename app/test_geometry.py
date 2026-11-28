"""Analytic fixtures test implementation, not model or competition accuracy."""
import json
from pathlib import Path
import unittest
import numpy as np

from geometry import analyze, line_fit, line_y, measure_fascicle, measure_thickness

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/geometry_v1.json").read_text())


def line(point, direction, interval=(-1000, 1000)):
    direction = np.array(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    return {"point": list(point), "direction": direction.tolist(), "visible_interval": list(interval)}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.upper = line([0, 0], [1, 0])
        self.lower = line([0, 100], [1, 0])
        self.fasc = line([0, 0], [np.sqrt(3), 1])

    def test_known_angle_length_and_thickness(self):
        measured = measure_fascicle(self.fasc, self.upper, self.lower, CFG)
        self.assertEqual(measured["status"], "ok")
        self.assertAlmostEqual(measured["pa_deg"], 30)
        self.assertAlmostEqual(measured["fl_px"], 200)
        self.assertEqual([m["mt_px"] for m in measure_thickness(self.upper, self.lower, [25, 50, 75])], [100, 100, 100])

    def test_rotation_and_mirror_preserve_angle_length(self):
        for matrix in [np.array([[0.8, -0.6], [0.6, 0.8]]), np.array([[-1, 0], [0, 1]])]:
            transformed = [line(matrix @ x["point"], matrix @ x["direction"]) for x in [self.fasc, self.upper, self.lower]]
            measured = measure_fascicle(*transformed, CFG)
            self.assertAlmostEqual(measured["pa_deg"], 30)
            self.assertAlmostEqual(measured["fl_px"], 200)

    def test_pixel_scaling_and_physical_scale(self):
        scale = 2.5
        transformed = [line(scale * np.array(x["point"]), x["direction"], (-2500, 2500)) for x in [self.fasc, self.upper, self.lower]]
        measured = measure_fascicle(*transformed, CFG)
        self.assertAlmostEqual(measured["fl_px"], 200 * scale)
        self.assertAlmostEqual(measured["fl_px"] * (0.1 / scale), 200 * 0.1)
        self.assertAlmostEqual(measure_thickness(transformed[1], transformed[2], [125])[0]["mt_px"], 250)

    def test_near_parallel_safely_fails(self):
        self.assertEqual(measure_fascicle(line([0, 40], [1, 0.001]), self.upper, self.lower, CFG), {"status": "near_parallel"})

    def test_tilted_thickness_is_normal_not_y_difference(self):
        tangent = [0.8, 0.6]
        upper = line([0, 0], tangent)
        lower = line([-60, 80], tangent)
        thickness = measure_thickness(upper, lower, [100, 200, 300])
        for measure in thickness:
            self.assertAlmostEqual(measure["mt_px"], 100)

    def test_multilayer_selects_superficial_inner_edges(self):
        apo = np.zeros((300, 400), dtype=np.float32)
        for top in [40, 140, 250]:
            apo[top:top + 5, 20:381] = 1
        fasc = np.zeros_like(apo)
        for offset in [20, 80, 140, 200]:
            for y in range(45, 140):
                x = int(offset + (y - 45) * 1.6)
                fasc[y, x:x + 2] = 1
        row, evidence = analyze(apo, fasc, CFG)
        self.assertEqual(evidence["selected_pair"]["upper_component"], 1)
        self.assertEqual(evidence["selected_pair"]["lower_component"], 2)
        self.assertAlmostEqual(row["mt_px"], 96)
        self.assertEqual(row["status"], "candidate_complete")

    def test_no_candidates_and_missing_fascicles_remain_failed(self):
        zero = np.zeros((200, 400), dtype=np.float32)
        row, _ = analyze(zero, zero, CFG)
        self.assertEqual(row["status"], "no_admissible_pair")
        self.assertIsNone(row["fl_px"])
        self.assertIsNone(row["fl_mm"])

    def test_robust_fit_rejects_isolated_outliers(self):
        points = np.column_stack([np.arange(100), 0.3 * np.arange(100) + 20])
        points = np.vstack([points, [[5, 40], [95, 30]]])
        fitted = line_fit(points, CFG)
        self.assertAlmostEqual(fitted["direction"][1] / fitted["direction"][0], 0.3, places=6)

    def test_vertical_and_nonfinite_y_lines_fail_explicitly(self):
        for invalid in [line([0, 0], [0, 1]), {"point": [0, float("nan")], "direction": [1, 0]}]:
            with self.assertRaises(ValueError):
                line_y(invalid, 0)

    def test_normal_endpoint_can_leave_observed_horizontal_span(self):
        upper = line([0, 0], [0.8, 0.6])
        lower = line([-60, 80], [0.8, 0.6])
        result = measure_thickness(upper, lower, [25])[0]
        self.assertLess(result["lower"][0], 0)
        self.assertAlmostEqual(result["mt_px"], 100)

    def test_outside_observed_mt_is_flagged_and_not_averaged(self):
        apo = np.zeros((600, 400), dtype=np.float32)
        fasc = np.zeros_like(apo)
        for x in range(20, 301):
            y = int(30 + 0.8 * x)
            apo[y:y + 5, x] = 1
            apo[y + 160:y + 165, x] = 1
            fasc[y + 6:y + 159, x] = 1
        row, evidence = analyze(apo, fasc, CFG)
        self.assertEqual(row["status"], "mt_extrapolation")
        self.assertIsNone(row["mt_px"])
        self.assertIn("mt_endpoint_outside_observed_lower_edge", evidence["flags"])


if __name__ == "__main__":
    unittest.main()
