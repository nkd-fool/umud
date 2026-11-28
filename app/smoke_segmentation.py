"""Synthetic software checks only. No competition result is produced."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import segmentation as seg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="A new folder dedicated to software fixtures")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = out / "synthetic_data"
    data.mkdir()
    rows = []
    for i, (width, height, split) in enumerate([(91, 73, "train"), (73, 91, "train"),
                                              (85, 61, "val"), (93, 67, "test")]):
        yy, xx = np.mgrid[:height, :width]
        mask = (abs(yy - height * 0.45 - 0.15 * xx) < 5).astype(np.uint8) * 255
        image = np.clip(25 + mask * 0.65 + ((xx * 11 + yy * 7) % 29), 0, 255).astype(np.uint8)
        image_name, mask_name = f"image_{i}.png", f"mask_{i}.png"
        Image.fromarray(image).save(data / image_name)
        if split != "test":
            Image.fromarray(mask).save(data / mask_name)
        task = "test" if split == "test" else "apo"
        row = {"path": image_name, "task": task, "role": "image", "stem": f"image_{i}",
               "file_sha256": seg.sha256(data / image_name), "pair_path": "" if split == "test" else mask_name,
               "group_id": f"software_group_{i}", "split": split}
        rows.append(row)
        if split != "test":
            rows.append(dict(row, path=mask_name, role="mask", stem=f"mask_{i}", pair_path=image_name,
                             file_sha256=seg.sha256(data / mask_name)))
    manifest = out / "manifest.csv"
    seg.write_metrics(manifest, rows)
    audit = {"schema_version": 2, "status": "ok", "data_root": str(data), "manifest_sha256": seg.sha256(manifest),
             "software_fixture": True, "warning": "Generated software fixture, never competition data"}
    audit_path = out / "audit.json"
    seg.save_json(audit_path, audit)
    semantics_path = out / "software_mask_semantics.json"
    seg.save_json(semantics_path, {"schema_version": 1, "software_fixture": True,
                  "tasks": {"apo": {"L": {"verified": True, "foreground_values": [255],
                  "background_values": [0], "evidence": "Synthetic fixture creation in this script"}}}})
    config = {"run_kind": "software_smoke", "size": 64, "width": 8, "batch_size": 2, "epochs": 1,
              "seed": 20261018, "learning_rate": 0.001, "weight_decay": 0.0001,
              "amp": False, "flip": 0.0, "brightness": 0.0, "max_train_batches": 1,
              "max_val_batches": 1, "cpu_threads": 2}
    config_path = out / "software_smoke.json"
    seg.save_json(config_path, config)
    seg.seed_all(config["seed"])
    initial = seg.SmallUNet(config["width"]).state_dict()["head.weight"].clone()
    train_args = SimpleNamespace(config=str(config_path), audit=str(audit_path), task="apo",
                                 mask_semantics=str(semantics_path),
                                 device="cpu", out=str(out / "run"))
    summary = seg.train(train_args)
    epoch = json.loads((out / "run" / "epochs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert epoch["optimizer_steps"] == 1 and epoch["amp_skipped_steps"] == 0 and epoch["parameters_changed"]
    checkpoint = torch.load(out / "run" / "best.pt", map_location="cpu", weights_only=True)
    assert not torch.equal(initial, checkpoint["model"]["head.weight"]), "Backward/update did not change parameters"
    assert checkpoint["config"]["source_sha256"] == seg.sha256(seg.__file__)
    assert checkpoint["config"]["manifest_sha256"] == seg.sha256(manifest)
    assert checkpoint["config"]["mask_semantics_sha256"] == seg.sha256(semantics_path)
    assert summary["software_fixture"] and summary["run_kind"] == "software_smoke"
    infer_args = SimpleNamespace(checkpoint=str(out / "run" / "best.pt"), audit=str(audit_path),
                                 task="apo", device="cpu", out=str(out / "predictions"))
    seg.infer(infer_args)
    prediction = np.load(out / "predictions" / "image_3.npy")
    assert prediction.shape == (67, 93), "Original aspect/size not restored"
    assert np.isfinite(prediction).all() and 0 <= prediction.min() <= prediction.max() <= 1
    assert len(list((out / "run" / "worst_overlays").glob("*.png"))) == 1
    logits, target, valid = torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)
    valid[:, :, 2:6, :] = 1
    loss = seg.objective(logits, target, valid)
    logits[:, :, :2] = 100
    assert torch.equal(loss, seg.objective(logits, target, valid)), "Padding changes loss"
    palette_path = out / "palette_encoding_software_fixture.png"
    palette_mask = Image.new("P", (2, 2))
    palette_mask.putdata([0, 1, 1, 0])
    palette_mask.putpalette([255, 255, 255, 0, 0, 0] + [0] * (768 - 6))
    palette_mask.save(palette_path)
    try:
        seg.load_mask(palette_path, {})
        raise AssertionError("Unknown palette semantics accepted")
    except ValueError as error:
        assert "Unverified" in str(error)
    decoded = seg.load_mask(palette_path, {"P": {"verified": True, "foreground_values": [0],
                            "background_values": [1], "evidence": "Synthetic palette fixture"}})
    assert np.array_equal(decoded, [[1, 0], [0, 1]]), "Explicit zero foreground not respected"
    infer_args.task = "fasc"
    try:
        seg.infer(infer_args)
        raise AssertionError("Cross-task checkpoint accepted")
    except ValueError as error:
        assert "task mismatch" in str(error)
    # Existing output must fail before a second training run can overwrite evidence.
    try:
        seg.train(train_args)
        raise AssertionError("Existing run overwritten")
    except FileExistsError:
        pass
    original_manifest = manifest.read_bytes()
    original_audit = audit_path.read_bytes()
    for row in rows:
        if row["split"] == "val":
            row["group_id"] = "software_group_0"
    seg.write_metrics(manifest, rows)
    seg.save_json(audit_path, dict(audit, manifest_sha256=seg.sha256(manifest)))
    try:
        seg.train(train_args)
        raise AssertionError("Group leakage accepted")
    except ValueError as error:
        assert "groups overlap" in str(error)
    finally:
        manifest.write_bytes(original_manifest)
        audit_path.write_bytes(original_audit)
    # A modified raw file must be caught even if the manifest itself is unchanged.
    mutated_path = data / "image_0.png"
    original_image = mutated_path.read_bytes()
    with mutated_path.open("ab") as f:
        f.write(b"changed-after-audit")
    try:
        seg.train(train_args)
        raise AssertionError("Changed raw input accepted")
    except ValueError as error:
        assert "Input changed since audit" in str(error)
    finally:
        mutated_path.write_bytes(original_image)
    report = {"status": "passed", "evidence_kind": "synthetic software checks only",
              "checks": ["forward/backward parameter update", "checkpoint reload and provenance hashes",
                         "original-resolution inference and finite probabilities", "worst overlay generation",
                         "padding excluded from loss", "task mismatch rejected", "existing run overwrite rejected",
                         "unknown palette semantics rejected", "explicit zero-foreground palette decoded",
                         "group leakage rejected", "raw input mutation rejected"],
              "torch_version": str(torch.__version__), "device": "cpu"}
    seg.save_json(out / "software_checks.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
