"""Synthetic software tests only: no competition data or benchmark metrics."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from audit_data import DIRECTORIES, audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        for name in DIRECTORIES:
            (self.data / name).mkdir(parents=True)
        for task in ("apo", "fasc"):
            for index in range(5):
                pixels = np.random.default_rng(index + (0 if task == "apo" else 10)).integers(0, 256, (12, 16), dtype=np.uint8)
                self.save(f"{task}_imgs_v1/{task}{index}.png", pixels)
                self.save(f"{task}_masks_v1/{task}{index}.png", (pixels > 128).astype(np.uint8) * 255)
        self.save("test_images_v2/test.png", np.full((12, 16), 42, dtype=np.uint8))

    def save(self, path, pixels):
        path = self.data / path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)

    def run_audit(self, **kwargs):
        output = self.root / "audit"
        report = audit(self.data, output, **kwargs)
        with (output / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            rows = {r["path"]: r for r in csv.DictReader(stream)}
        return report, rows

    def test_deterministic_split_and_mask_pairing(self):
        report, rows = self.run_audit(seed=17)
        self.assertEqual(report["status"], "ok")
        manifest = (self.root / "audit" / "manifest.csv").read_bytes()
        second, _ = self.run_audit(seed=17)
        self.assertEqual(manifest, (self.root / "audit" / "manifest.csv").read_bytes())
        self.assertEqual(report, second)
        for row in rows.values():
            if row["role"] == "image" and row["task"] != "test":
                self.assertEqual(rows[row["pair_path"]]["split"], row["split"])
                self.assertIn(row["split"], {"train", "val"})

    def test_pixel_duplicates_cross_tasks_and_encodings_stay_together(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        (self.data / "fasc_imgs_v1/fasc0.png").unlink()
        self.save("fasc_imgs_v1/fasc0.tiff", pixels)
        report, rows = self.run_audit()
        left, right = rows["apo_imgs_v1/apo0.png"], rows["fasc_imgs_v1/fasc0.tiff"]
        self.assertEqual(report["status"], "ok")
        self.assertNotEqual(rows[left["pair_path"]]["pixel_sha256"], rows[right["pair_path"]]["pixel_sha256"])
        self.assertNotEqual(left["file_sha256"], right["file_sha256"])
        self.assertEqual(left["pixel_sha256"], right["pixel_sha256"])
        self.assertEqual(left["group_id"], right["group_id"])
        self.assertEqual(left["split"], right["split"])
        self.assertEqual(len(report["exact_duplicate_groups"]), 1)

    def test_test_overlap_excluded(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        self.save("test_images_v2/overlap.png", pixels)
        report, rows = self.run_audit()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(rows["apo_imgs_v1/apo0.png"]["split"], "exclude_test_overlap")
        self.assertEqual(rows["apo_masks_v1/apo0.png"]["split"], "exclude_test_overlap")
        self.assertEqual(rows["test_images_v2/overlap.png"]["split"], "test")
        self.assertTrue(report["exact_duplicate_groups"][0]["train_test_overlap"])

    def test_same_task_duplicates_keep_only_stable_representative(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        mask = np.asarray(Image.open(self.data / "apo_masks_v1/apo0.png"))
        self.save("apo_imgs_v1/duplicate.tiff", pixels)
        self.save("apo_masks_v1/duplicate.png", mask)
        report, rows = self.run_audit()
        self.assertEqual(report["status"], "ok")
        canonical = rows["apo_imgs_v1/apo0.png"]
        duplicate = rows["apo_imgs_v1/duplicate.tiff"]
        self.assertIn(canonical["split"], {"train", "val"})
        self.assertEqual(duplicate["split"], "duplicate_excluded")
        self.assertEqual(duplicate["canonical_path"], canonical["path"])
        self.assertEqual(duplicate["group_id"], canonical["group_id"])
        self.assertEqual(rows["apo_masks_v1/duplicate.png"]["split"], "duplicate_excluded")
        self.assertEqual(rows["apo_masks_v1/duplicate.png"]["canonical_path"], "apo_masks_v1/apo0.png")
        active = [r for r in rows.values() if r["role"] == "image" and r["task"] == "apo"
                  and r["pixel_sha256"] == canonical["pixel_sha256"] and r["split"] in {"train", "val"}]
        self.assertEqual(len(active), 1)
        self.assertEqual(len(report["duplicate_exclusions"]), 1)

    def test_same_task_label_conflict_is_error(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        self.save("apo_imgs_v1/conflict.png", pixels)
        self.save("apo_masks_v1/conflict.png", np.zeros_like(pixels))
        report, rows = self.run_audit()
        self.assertEqual(report["status"], "error")
        conflicts = [e for e in report["errors"] if e["kind"] == "label_conflict"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["task"], "apo")
        self.assertEqual(len({m["pixel_sha256"] for m in conflicts[0]["masks"]}), 2)
        self.assertEqual(rows["apo_imgs_v1/conflict.png"]["canonical_path"], "apo_imgs_v1/conflict.png")
        self.assertEqual(report["duplicate_exclusions"], [])

    def test_test_overlap_precedes_dedup_and_test_rows_all_remain(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        mask = np.asarray(Image.open(self.data / "apo_masks_v1/apo0.png"))
        self.save("apo_imgs_v1/duplicate.png", pixels)
        self.save("apo_masks_v1/duplicate.png", mask)
        self.save("test_images_v2/overlap1.png", pixels)
        self.save("test_images_v2/overlap2.png", pixels)
        report, rows = self.run_audit()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(rows["apo_imgs_v1/apo0.png"]["split"], "exclude_test_overlap")
        self.assertEqual(rows["apo_imgs_v1/duplicate.png"]["split"], "exclude_test_overlap")
        self.assertEqual(rows["apo_masks_v1/duplicate.png"]["split"], "exclude_test_overlap")
        for index in (1, 2):
            path = f"test_images_v2/overlap{index}.png"
            self.assertEqual(rows[path]["split"], "test")
            self.assertEqual(rows[path]["canonical_path"], path)
        self.assertEqual(report["duplicate_exclusions"], [])

    def test_ambiguous_stem_reports_and_cli_fails(self):
        self.save("apo_imgs_v1/nested/apo0.tiff", np.zeros((12, 16), dtype=np.uint8))
        report, rows = self.run_audit()
        self.assertEqual(report["status"], "error")
        self.assertTrue(any(e["kind"] == "pairing_ambiguity_or_missing" for e in report["errors"]))
        self.assertEqual(rows["apo_imgs_v1/apo0.png"]["pair_path"], "")
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("audit_data.py")),
                                 "--data", str(self.data), "--output", str(self.root / "cli")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads((self.root / "cli/audit.json").read_text())["status"], "error")

    def test_empty_size_mismatch_unreadable_and_missing(self):
        self.save("apo_masks_v1/apo0.png", np.zeros((8, 8), dtype=np.uint8))
        (self.data / "apo_imgs_v1/apo1.png").write_bytes(b"not an image")
        (self.data / "fasc_masks_v1/fasc0.png").unlink()
        report, _ = self.run_audit()
        errors = {e["kind"] for e in report["errors"]}
        self.assertTrue({"pair_size_mismatch", "unreadable_file", "pairing_ambiguity_or_missing"} <= errors)
        self.assertTrue(any(w["kind"] == "all_zero_mask" for w in report["warnings"]))

    def test_manual_groups_and_invalid_override(self):
        overrides = self.root / "groups.csv"
        overrides.write_text("path,group\napo_imgs_v1/apo0.png,confirmed-subject\nfasc_imgs_v1/fasc0.png,confirmed-subject\n", encoding="utf-8")
        report, rows = self.run_audit(group_overrides=overrides)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(rows["apo_imgs_v1/apo0.png"]["group_id"], rows["fasc_imgs_v1/fasc0.png"]["group_id"])
        self.assertIsNotNone(report["config"]["group_overrides_sha256"])
        overrides.write_text("path,group\nmissing.png,phantom-subject\n", encoding="utf-8")
        report, _ = self.run_audit(group_overrides=overrides)
        self.assertEqual(report["status"], "error")
        self.assertTrue(any(e["kind"] == "invalid_group_override" for e in report["errors"]))

    def test_palette_colours_affect_pixel_hash(self):
        for index in range(2):
            palette_image = Image.new("P", (12, 16), 0)
            palette_image.putpalette([index * 255, 0, 0] + [0] * 765)
            palette_image.save(self.data / f"test_images_v2/palette{index}.png")
        _, rows = self.run_audit()
        self.assertNotEqual(rows["test_images_v2/palette0.png"]["pixel_sha256"],
                            rows["test_images_v2/palette1.png"]["pixel_sha256"])

    def test_colour_modes_are_not_false_exact_duplicates(self):
        for mode in ("CMYK", "RGBA"):
            image = Image.new(mode, (12, 16), (20, 30, 40, 50))
            image.save(self.data / f"test_images_v2/{mode}.tiff")
        _, rows = self.run_audit()
        self.assertNotEqual(rows["test_images_v2/CMYK.tiff"]["pixel_sha256"],
                            rows["test_images_v2/RGBA.tiff"]["pixel_sha256"])

    def test_duplicate_test_stem_is_error(self):
        self.save("test_images_v2/nested/test.tiff", np.zeros((12, 16), dtype=np.uint8))
        report, _ = self.run_audit()
        self.assertEqual(report["status"], "error")
        self.assertTrue(any(e["kind"] == "test_stem_ambiguity" for e in report["errors"]))

    def test_near_duplicates_are_only_candidates_and_limit_reported(self):
        for index in range(4):
            self.save(f"test_images_v2/flat{index}.png", np.full((12, 16), index, dtype=np.uint8))
        report, rows = self.run_audit(max_near_pairs=2)
        self.assertTrue(report["near_candidates_truncated"])
        self.assertEqual(len(report["near_duplicate_candidates"]), 2)
        self.assertNotEqual(rows["test_images_v2/flat0.png"]["group_id"], rows["test_images_v2/flat1.png"]["group_id"])

    def test_alignment_requires_reviewed_exact_shapes_and_unchanged_evidence(self):
        self.save("apo_masks_v1/apo0.png", np.ones((8, 8), dtype=np.uint8) * 255)
        evidence = self.root / "review.txt"
        evidence.write_text("Synthetic known full-frame mapping", encoding="utf-8")
        policy = self.root / "alignment.json"
        content = {"schema_version": 1, "verified": True, "kind": "resize_mask_to_image_nearest",
                   "evidence": [{"path": str(evidence), "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}],
                   "tasks": {"apo": {"allowed_pairs": [{"image": [16, 12], "mask": [8, 8]}]}}}
        policy.write_text(json.dumps(content), encoding="utf-8")
        report, _ = self.run_audit(alignment_policy=policy)
        self.assertEqual(report["status"], "ok")
        self.assertTrue(any(w["kind"] == "reviewed_pair_size_mismatch" for w in report["warnings"]))
        self.save("apo_masks_v1/apo1.png", np.ones((7, 8), dtype=np.uint8) * 255)
        report, _ = self.run_audit(alignment_policy=policy)
        self.assertTrue(any(e["kind"] == "pair_size_mismatch" for e in report["errors"]))
        evidence.write_text("Changed evidence", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
            self.run_audit(alignment_policy=policy)

    def test_conflicting_labels_only_resolve_if_every_copy_excluded(self):
        pixels = np.asarray(Image.open(self.data / "apo_imgs_v1/apo0.png"))
        self.save("apo_imgs_v1/copy.png", pixels)
        self.save("apo_masks_v1/copy.png", np.ones((12, 16), dtype=np.uint8) * 255)
        exclusions = self.root / "excluded.csv"
        exclusions.write_text("path,reason\napo_imgs_v1/apo0.png,conflicting_annotations\n", encoding="utf-8")
        report, _ = self.run_audit(exclusions=exclusions)
        self.assertTrue(any(e["kind"] == "label_conflict" for e in report["errors"]))
        with exclusions.open("a", encoding="utf-8") as stream:
            stream.write("apo_imgs_v1/copy.png,conflicting_annotations\n")
        report, rows = self.run_audit(exclusions=exclusions)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(len(report["resolved_conflicts"]), 1)
        for path in ("apo_imgs_v1/apo0.png", "apo_imgs_v1/copy.png"):
            self.assertEqual(rows[path]["split"], "excluded_quality")
            self.assertEqual(rows[rows[path]["pair_path"]]["split"], "excluded_quality")
        self.assertEqual(report["counts"]["eligible_groups"], 9)

    def test_exclusions_reject_unknown_and_test_paths(self):
        exclusions = self.root / "excluded.csv"
        exclusions.write_text("path,reason\nmissing.png,unknown\ntest_images_v2/test.png,unknown\n", encoding="utf-8")
        report, _ = self.run_audit(exclusions=exclusions)
        self.assertEqual(sum(e["kind"] == "invalid_exclusion" for e in report["errors"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
