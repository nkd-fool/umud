import csv
import json
from pathlib import Path
import tempfile
import unittest

from replay import final_fl, replay
from test_inner_border import synthetic_trace


class ReplayTests(unittest.TestCase):
    def test_synthetic_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = synthetic_trace()
            (root / "0000_geometry.json").write_text(json.dumps(trace))
            (root / "RAW.json").write_text(json.dumps([dict(image_id=trace["image_id"], fl_mm=150.)]))
            baseline = root / "baseline.csv"
            baseline.write_bytes(b"image_id,pa_deg,fl_mm,mt_mm\r\nsynthetic.tif,15.00,135,20.00\r\n")
            output = root / "final.csv"
            replay(root, baseline, output)
            self.assertEqual(output.read_bytes(),
                             b"image_id,pa_deg,fl_mm,mt_mm\nsynthetic.tif,15.00,141.667,20.00\n")

    def test_rejects_new_clip(self):
        trace = synthetic_trace()
        trace["source_events"][0]["values"]["sup"][3] = 150.
        with self.assertRaisesRegex(ValueError, "newly clipped"):
            final_fl(trace, 150., 135.)
