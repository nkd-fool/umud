"""CPU regressions for invalid validation values and skipped training updates."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import segmentation as seg
import smoke_segmentation


class ValidationIntegrityTests(unittest.TestCase):
    def test_known_dice_and_iou(self):
        dice, iou = seg.mask_metrics(np.array([[0.6, 0.4], [0.8, 0.3]]), np.array([[1, 1], [0, 0]]))
        self.assertEqual(dice, 0.5)
        self.assertAlmostEqual(iou, 1 / 3)

    def test_invalid_probabilities_rejected(self):
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid validation probabilities"):
                seg.mask_metrics(np.array([[value]]), np.zeros((1, 1)))

    def test_broadcastable_shape_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            seg.mask_metrics(np.ones((2, 2)), np.ones((1, 2)))

    def make_loader(self, value=0):
        class Loader(list):
            pass
        loader = Loader([{"x": torch.full((1, 1, 8, 8), float(value)),
                          "y": torch.zeros(1, 1, 8, 8), "valid": torch.ones(1, 1, 8, 8),
                          "index": torch.tensor([0]), "geometry": torch.tensor([[8, 8, 8, 8, 0, 0]])}])
        loader.dataset = SimpleNamespace(rows=[{"pair_path": "synthetic-mask.png", "task": "apo"}],
                                         root=Path("."), semantics={}, alignment_policy=None)
        return loader

    def test_nonfinite_logits_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Nonfinite validation"):
            seg.validate(torch.nn.Identity(), self.make_loader(float("nan")), torch.device("cpu"), False, 0)

    def test_nonfinite_loss_rejected(self):
        with patch.object(seg, "objective", return_value=torch.tensor(float("nan"))):
            with self.assertRaisesRegex(RuntimeError, "Nonfinite validation"):
                seg.validate(torch.nn.Identity(), self.make_loader(), torch.device("cpu"), False, 0)

    def test_nonfinite_restored_probabilities_rejected(self):
        with patch.object(seg, "restore", return_value=np.full((8, 8), np.nan)):
            with patch.object(seg, "load_mask", return_value=np.zeros((8, 8))):
                with self.assertRaisesRegex(ValueError, "Invalid validation probabilities"):
                    seg.validate(torch.nn.Identity(), self.make_loader(), torch.device("cpu"), False, 0)

    def test_epoch_with_all_optimizer_updates_skipped_rejected(self):
        with tempfile.TemporaryDirectory(prefix="training_integrity_", dir=Path(__file__).resolve().parents[1] / "work") as temp:
            with patch.object(sys, "argv", ["smoke_segmentation.py", "--out", str(Path(temp) / "fixture")]):
                with patch.object(torch.optim.AdamW, "step", return_value=None):
                    with self.assertRaisesRegex(RuntimeError, "No applied optimizer update"):
                        smoke_segmentation.main()

    def test_checkpoint_reload_metric_comparison(self):
        saved = [{"path": "synthetic.png", "dice": 0.5, "iou": 1 / 3}]
        self.assertEqual(seg.compare_reloaded_metrics(saved, saved), 0)
        with self.assertRaisesRegex(RuntimeError, "coverage differs"):
            seg.compare_reloaded_metrics(saved, [])
        with self.assertRaisesRegex(RuntimeError, "metrics differ"):
            seg.compare_reloaded_metrics(saved, [dict(saved[0], dice=0.6)])

    def test_unapproved_alignment_rejected(self):
        with patch.object(seg, "load_mask", return_value=np.zeros((2, 2), dtype=np.uint8)):
            with self.assertRaisesRegex(ValueError, "without verified alignment"):
                seg.load_aligned_mask("synthetic.png", {}, (4, 4), "apo")
            policy = {"verified": True, "kind": "resize_mask_to_image_nearest",
                      "tasks": {"apo": {"allowed_pairs": [{"image": [5, 5], "mask": [2, 2]}]}}}
            with self.assertRaisesRegex(ValueError, "not authorized"):
                seg.load_aligned_mask("synthetic.png", {}, (4, 4), "apo", policy)

    def test_alignment_consistent_in_dataset_validation_and_overlay(self):
        class KnownSegmentation(torch.nn.Module):
            def forward(self, x):
                return x * 20 - 10
        with tempfile.TemporaryDirectory(prefix="alignment_integrity_", dir=Path(__file__).resolve().parents[1] / "work") as temp:
            root = Path(temp)
            raw_mask = np.array([[255, 0], [255, 0]], dtype=np.uint8)
            Image.fromarray(raw_mask).save(root / "mask.png")
            Image.fromarray(raw_mask.repeat(2, 0).repeat(2, 1)).save(root / "image.png")
            mask_hash = seg.sha256(root / "mask.png")
            policy = {"verified": True, "kind": "resize_mask_to_image_nearest",
                      "tasks": {"apo": {"allowed_pairs": [{"image": [4, 4], "mask": [2, 2]}]}}}
            semantics = {"L": {"verified": True, "foreground_values": [255], "background_values": [0],
                                "evidence": "synthetic regression fixture"}}
            rows = [{"path": "image.png", "pair_path": "mask.png", "task": "apo", "stem": "synthetic",
                     "group_id": "synthetic"}]
            dataset = seg.MaskDataset(rows, root, 8, semantics, alignment_policy=policy)
            expected = (raw_mask > 0).repeat(4, 0).repeat(4, 1)
            np.testing.assert_array_equal(dataset[0]["y"].numpy()[0], expected)
            model = KnownSegmentation()
            _, metrics = seg.validate(model, torch.utils.data.DataLoader(dataset), torch.device("cpu"), False, 0)
            self.assertEqual((metrics[0]["dice"], metrics[0]["iou"]), (1, 1))
            seg.make_overlays(model, metrics, root, 8, torch.device("cpu"), root / "overlays", False,
                              semantics, "apo", policy)
            with Image.open(root / "overlays" / "00_synthetic.png") as image:
                self.assertEqual(image.size, (4, 4))
            self.assertEqual(seg.sha256(root / "mask.png"), mask_hash)

    def test_changed_alignment_policy_or_evidence_rejected(self):
        with tempfile.TemporaryDirectory(prefix="alignment_hash_", dir=Path(__file__).resolve().parents[1] / "work") as temp:
            root = Path(temp)
            manifest = root / "manifest.csv"
            manifest.write_text("path\n", encoding="utf-8")
            evidence = root / "synthetic-evidence.txt"
            evidence.write_text("synthetic alignment evidence", encoding="utf-8")
            policy = {"schema_version": 1, "verified": True, "kind": "resize_mask_to_image_nearest",
                      "evidence": [{"path": str(evidence), "sha256": seg.sha256(evidence)}], "tasks": {}}
            policy_path = root / "policy.json"
            seg.save_json(policy_path, policy)
            audit_path = root / "audit.json"
            seg.save_json(audit_path, {"schema_version": 2, "status": "ok", "manifest_sha256": seg.sha256(manifest),
                          "alignment_policy": policy, "alignment_policy_path": str(policy_path),
                          "alignment_policy_sha256": seg.sha256(policy_path)})
            seg.read_audit(audit_path)
            evidence.write_text("changed evidence", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Alignment evidence changed"):
                seg.read_audit(audit_path)
            with policy_path.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Alignment policy changed"):
                seg.read_audit(audit_path)


if __name__ == "__main__":
    unittest.main()
