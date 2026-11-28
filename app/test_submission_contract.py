"""Synthetic format tests only; no GPU, images, expert targets, or real submission."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from submission_contract import COLUMNS, ROOT, expected_ids, validate_submission


class SubmissionContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="submission_contract_", dir=ROOT / "work")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.audit = self.root / "audit.json"
        self.csv = self.root / "synthetic.csv"
        self.ids = ["IMG_00001.tif", "IMG_00002.png", "IMG_00003.tif"]
        self.write_csv(self.manifest, ["path", "task", "role"],
                       [["test/" + name, "test", "image"] for name in self.ids]
                       + [["train/ignore.png", "fasc", "image"], ["test/mask.png", "test", "mask"]])
        self.bind_audit()
        self.rows = [[name, 20, 70, 25] for name in self.ids]

    def bind_audit(self, status="ok"):
        self.audit.write_text(json.dumps({"status": status,
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "counts": {"images_by_task": {"test": 3}}}), encoding="utf-8")

    def write_csv(self, path, header, rows, delimiter=","):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=delimiter)
            writer.writerow(header)
            writer.writerows(rows)

    def validate(self, rows=None, header=None, delimiter=","):
        self.write_csv(self.csv, COLUMNS if header is None else header,
                       self.rows if rows is None else rows, delimiter)
        return validate_submission(self.csv, self.manifest, self.audit)

    def codes(self, report):
        self.assertEqual(report["status"], "format_invalid")
        return {error["code"] for error in report["errors"]}

    def test_valid_comma_and_semicolon_preserve_inputs(self):
        for delimiter in (",", ";"):
            with self.subTest(delimiter=delimiter):
                report = self.validate(rows=self.rows[::-1], delimiter=delimiter)
                before = self.csv.read_bytes()
                self.assertEqual(report["status"], "format_valid")
                self.assertEqual(report["delimiter"], delimiter)
                self.assertEqual(report["expected_rows"], 3)
                self.assertEqual(report["actual_rows"], 3)
                self.assertIn("no accuracy", report["scope"])
                validate_submission(self.csv, self.manifest, self.audit)
                self.assertEqual(before, self.csv.read_bytes())

    def test_exact_extensions_case_and_no_trimming(self):
        for wrong in ("IMG_00002.tif", "img_00002.png", "IMG_00002", " IMG_00002.png"):
            with self.subTest(wrong=wrong):
                rows = [row[:] for row in self.rows]
                rows[1][0] = wrong
                self.assertEqual(self.codes(self.validate(rows)), {"missing_ids", "extra_ids"})

    def test_missing_duplicate_and_extra_ids(self):
        rows = [self.rows[0], self.rows[0], ["OTHER.png", 20, 70, 25]]
        self.assertEqual(self.codes(self.validate(rows)), {"missing_ids", "duplicate_ids", "extra_ids"})
        self.assertEqual(self.codes(self.validate(self.rows[:2])), {"missing_ids"})

    def test_strict_columns(self):
        for header in (COLUMNS[:-1], COLUMNS + ["extra"],
                       ["image_id", "fl_mm", "pa_deg", "mt_mm"],
                       ["image_id", "pa_deg", "fl_mm", "fl_mm"]):
            with self.subTest(header=header):
                self.assertEqual(self.codes(self.validate(header=header)), {"columns"})

    def test_non_numeric_and_non_finite(self):
        for raw, code in (("", "non_numeric"), ("bad", "non_numeric"),
                          ("NaN", "non_finite"), ("inf", "non_finite"),
                          ("-inf", "non_finite"), ("1e309", "non_finite")):
            for column in range(1, 4):
                with self.subTest(raw=raw, column=column):
                    rows = [row[:] for row in self.rows]
                    rows[0][column] = raw
                    self.assertIn(code, self.codes(self.validate(rows)))

    def test_project_physical_guards_and_endpoints(self):
        for column, value in ((1, -0.1), (1, 90.1), (2, 0), (2, -1), (3, 0), (3, -1)):
            with self.subTest(column=column, value=value):
                rows = [row[:] for row in self.rows]
                rows[0][column] = value
                self.assertIn("physical_guard", self.codes(self.validate(rows)))
        rows = [row[:] for row in self.rows]
        rows[0][1], rows[1][1] = 0, 90
        self.assertEqual(self.validate(rows)["status"], "format_valid")

    def test_bad_record_width_and_quoting(self):
        for bad in (self.rows[0][:-1], self.rows[0] + ["extra"], []):
            self.assertIn("row_width", self.codes(self.validate([bad] + self.rows[1:])))
        self.csv.write_text(','.join(COLUMNS) + '\n"unclosed,20,70,25\n', encoding="utf-8")
        self.assertIn("malformed_csv", self.codes(validate_submission(self.csv, self.manifest, self.audit)))
        self.assertIn("delimiter", self.codes(self.validate(header=["image_id"])))

    def test_manifest_hash_drift_and_failed_audit_raise(self):
        self.validate()
        original = self.manifest.read_bytes()
        self.manifest.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_submission(self.csv, self.manifest, self.audit)
        self.manifest.write_bytes(original)
        self.bind_audit(status="error")
        with self.assertRaisesRegex(ValueError, "status"):
            expected_ids(self.manifest, self.audit)

    def test_manifest_id_count_and_uniqueness(self):
        for names in (self.ids[:2], [self.ids[0]] * 3, []):
            with self.subTest(names=names):
                self.write_csv(self.manifest, ["path", "task", "role"],
                               [["test/" + name, "test", "image"] for name in names])
                self.bind_audit()
                with self.assertRaisesRegex(ValueError, "test IDs"):
                    expected_ids(self.manifest, self.audit)

    def test_cli_json_and_exit_status(self):
        self.validate()
        output = self.root / "result.json"
        command = [sys.executable, str(ROOT / "app/submission_contract.py"), str(self.csv),
                   "--manifest", str(self.manifest), "--audit", str(self.audit), "--output", str(output)]
        completed = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "format_valid")
        protected = subprocess.run(command[:-1] + [str(self.audit)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(protected.returncode, 2)
        self.validate(rows=self.rows[:2])
        invalid = subprocess.run(command[:-2], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(json.loads(invalid.stdout)["status"], "format_invalid")


if __name__ == "__main__":
    unittest.main()
