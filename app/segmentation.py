"""UMUD binary segmentation. Metrics are mask metrics, never PA/FL/MT scores."""
import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_audit(audit_path):
    audit_path = Path(audit_path).resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    if audit.get("schema_version", 0) < 2:
        raise ValueError("Audit schema 2 or newer is required for duplicate exclusion and label conflicts")
    manifest = audit_path.parent / "manifest.csv"
    if audit["status"] != "ok" or sha256(manifest) != audit["manifest_sha256"]:
        raise ValueError("Data audit must pass and its manifest SHA256 must match.")
    if audit.get("alignment_policy") is not None:
        policy_path = Path(audit["alignment_policy_path"])
        if sha256(policy_path) != audit["alignment_policy_sha256"]:
            raise ValueError("Alignment policy changed since audit")
        policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
        if policy != audit["alignment_policy"] or policy.get("schema_version") != 1 or policy.get("verified") is not True:
            raise ValueError("Alignment policy content or verification mismatch")
        if policy.get("kind") != "resize_mask_to_image_nearest" or not policy.get("evidence"):
            raise ValueError("Unverified alignment operation or missing evidence")
        for evidence in policy["evidence"]:
            if sha256(evidence["path"]) != evidence["sha256"]:
                raise ValueError(f"Alignment evidence changed since audit: {evidence['path']}")
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return audit, manifest, rows


def verify_files(root, rows, all_rows):
    index = {r["path"]: r for r in all_rows}
    paths = {r["path"] for r in rows} | {r["pair_path"] for r in rows if r["pair_path"]}
    for rel in sorted(paths):
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Manifest path escapes data root: {rel}")
        if sha256(path) != index[rel]["file_sha256"]:
            raise ValueError(f"Input changed since audit: {rel}")


def load_mask(path, semantics):
    with Image.open(path) as im:
        mode = im.mode
        mask = np.asarray(im)
    rule = semantics.get(mode)
    if not rule or rule.get("verified") is not True or not rule.get("evidence", "").strip():
        raise ValueError(f"Unverified foreground/background semantics for mode {mode}: {path}")
    foreground, background = set(rule["foreground_values"]), set(rule["background_values"])
    if not foreground or not background or foreground & background:
        raise ValueError(f"Invalid foreground/background semantics: {path}")
    if mask.ndim == 3 and mask.shape[2] in (3, 4):
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError(f"Mask has non-gray colors: {path}")
        mask = mask[..., 0]
    if mask.ndim != 2 or not set(np.unique(mask)).issubset(foreground | background):
        raise ValueError(f"Mask contains values not covered by verified semantics: {path}")
    return np.isin(mask, list(foreground)).astype(np.uint8)


def load_aligned_mask(path, semantics, image_size, task, policy=None):
    mask = load_mask(path, semantics)
    pair = {"image": list(image_size), "mask": [mask.shape[1], mask.shape[0]]}
    if pair["image"] == pair["mask"]:
        return mask
    if not policy or policy.get("verified") is not True or policy.get("kind") != "resize_mask_to_image_nearest":
        raise ValueError(f"Image/mask shape mismatch without verified alignment: {path}")
    if pair not in policy.get("tasks", {}).get(task, {}).get("allowed_pairs", []):
        raise ValueError(f"Image/mask dimensions not authorized by alignment policy: {path}")
    return np.asarray(Image.fromarray(mask).resize(tuple(image_size), Image.Resampling.NEAREST), dtype=np.uint8)


def letterbox(image, size, mask=None):
    width, height = image.size
    scale = min(size / width, size / height)
    nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    x = np.zeros((size, size), dtype=np.float32)
    x[top:top + nh, left:left + nw] = np.asarray(
        image.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    valid = np.zeros_like(x)
    valid[top:top + nh, left:left + nw] = 1
    y = np.zeros_like(x)
    if mask is not None:
        y[top:top + nh, left:left + nw] = np.asarray(
            Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST))
    return x, y, valid, (width, height, nw, nh, left, top)


def restore(probability, geometry):
    width, height, nw, nh, left, top = [int(v) for v in geometry]
    crop = probability[top:top + nh, left:left + nw].astype(np.float32)
    return np.asarray(Image.fromarray(crop).resize((width, height), Image.Resampling.BILINEAR))


class MaskDataset(Dataset):
    def __init__(self, rows, root, size, semantics, flip=0.0, brightness=0.0, alignment_policy=None):
        self.rows, self.root, self.size = rows, Path(root), size
        self.semantics = semantics
        self.flip, self.brightness = flip, brightness
        self.alignment_policy = alignment_policy

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row["path"]) as im:
            im = im.convert("L")
            mask = load_aligned_mask(self.root / row["pair_path"], self.semantics, im.size,
                                     row["task"], self.alignment_policy)
            x, y, valid, geometry = letterbox(im, self.size, mask)
        if random.random() < self.flip:
            x, y, valid = np.fliplr(x), np.fliplr(y), np.fliplr(valid)
        if self.brightness:
            x = np.clip(x * random.uniform(1 - self.brightness, 1 + self.brightness), 0, 1)
        return {"x": torch.from_numpy(x.copy())[None], "y": torch.from_numpy(y.copy())[None],
                "valid": torch.from_numpy(valid.copy())[None], "index": i,
                "geometry": torch.tensor(geometry)}


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout),
                         nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.ReLU())


class SmallUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.down = nn.ModuleList([block(1, width), block(width, width * 2),
                                   block(width * 2, width * 4), block(width * 4, width * 8)])
        self.up = nn.ModuleList([block(width * 12, width * 4), block(width * 6, width * 2),
                                 block(width * 3, width)])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for stage in self.down[:-1]:
            x = stage(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.down[-1](x)
        for stage, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = stage(torch.cat((x, skip), dim=1))
        return self.head(x)


def objective(logits, target, valid):
    logits = logits.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum()
    p = logits.sigmoid() * valid
    y = target * valid
    dims = (1, 2, 3)
    dice = (2 * (p * y).sum(dims) + 1) / (p.sum(dims) + y.sum(dims) + 1)
    return bce + 1 - dice.mean()


def mask_metrics(probability, target):
    if probability.shape != target.shape:
        raise ValueError("Prediction/target shape mismatch")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError("Invalid validation probabilities")
    pred, target = probability >= 0.5, target > 0
    intersection = np.logical_and(pred, target).sum()
    total, union = pred.sum() + target.sum(), np.logical_or(pred, target).sum()
    return (float(2 * intersection / total) if total else 1.0,
            float(intersection / union) if union else 1.0)


@torch.inference_mode()
def validate(model, loader, device, amp, limit):
    model.eval()
    results, losses = [], []
    for batch_no, batch in enumerate(loader):
        if limit and batch_no >= limit:
            break
        x, y, valid = [batch[k].to(device) for k in ("x", "y", "valid")]
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = objective(logits, y, valid)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError("Nonfinite validation logits or loss")
        losses.extend([float(loss)] * len(x))
        for index, p, geometry in zip(batch["index"], logits.float().sigmoid().cpu().numpy()[:, 0], batch["geometry"]):
            row = loader.dataset.rows[int(index)]
            original = restore(p, geometry)
            target = load_aligned_mask(loader.dataset.root / row["pair_path"], loader.dataset.semantics,
                                       (original.shape[1], original.shape[0]), row["task"], loader.dataset.alignment_policy)
            dice, iou = mask_metrics(original, target)
            results.append({"image_stem": row["stem"], "path": row["path"], "mask_path": row["pair_path"],
                            "group_id": row["group_id"], "dice": dice, "iou": iou})
    return float(np.mean(losses)), results


def write_metrics(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_reloaded_metrics(saved, reloaded, tolerance=1e-7):
    if [r["path"] for r in saved] != [r["path"] for r in reloaded]:
        raise RuntimeError("Reloaded checkpoint validation image coverage differs")
    max_difference = max(abs(a[key] - b[key]) for a, b in zip(saved, reloaded) for key in ("dice", "iou"))
    if not np.isfinite(max_difference) or max_difference > tolerance:
        raise RuntimeError(f"Reloaded checkpoint validation metrics differ: {max_difference}")
    return max_difference


@torch.inference_mode()
def predict_one(model, path, size, device, amp=False):
    with Image.open(path) as im:
        x, _, _, geometry = letterbox(im.convert("L"), size)
    with torch.autocast(device_type=device.type, enabled=amp):
        logits = model(torch.from_numpy(x)[None, None].to(device))
    p = logits.float().sigmoid().cpu().numpy()[0, 0]
    return restore(p, geometry)


def make_overlays(model, results, root, size, device, out, amp, semantics, task, alignment_policy=None):
    out.mkdir()
    for rank, row in enumerate(sorted(results, key=lambda r: r["dice"])[:6]):
        path = root / row["path"]
        prob = predict_one(model, path, size, device, amp)
        with Image.open(path) as im:
            overlay = np.asarray(im.convert("RGB")).copy().astype(np.float32)
            target = load_aligned_mask(root / row["mask_path"], semantics, im.size, task, alignment_policy) > 0
        # Red: false positive; blue: false negative; green: correct positive.
        pred = prob >= 0.5
        for selection, color in ((pred & ~target, (255, 0, 0)), (~pred & target, (0, 100, 255)),
                                 (pred & target, (0, 255, 0))):
            overlay[selection] = 0.45 * overlay[selection] + 0.55 * np.array(color)
        Image.fromarray(overlay.astype(np.uint8)).save(out / f"{rank:02d}_{row['image_stem']}.png")


def train(args):
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["max_train_batches"] < 0 or config["max_val_batches"] < 0:
        raise ValueError("Invalid epoch, batch size, or batch limit")
    if config["size"] % 8 or config["width"] % 4:
        raise ValueError("size must divide by 8 and width by 4")
    if config["run_kind"] not in ("sanity", "baseline", "ablation", "software_smoke"):
        raise ValueError("Unrecognized run_kind")
    if not (0 <= config["flip"] <= 1 and 0 <= config["brightness"] < 1):
        raise ValueError("Invalid augmentation parameters")
    audit, manifest, all_rows = read_audit(args.audit)
    if audit.get("software_fixture", False) and config["run_kind"] != "software_smoke":
        raise ValueError("Synthetic fixtures are only allowed for software_smoke")
    semantics_path = Path(args.mask_semantics)
    semantics_doc = json.loads(semantics_path.read_text(encoding="utf-8-sig"))
    if semantics_doc["schema_version"] != 1 or bool(semantics_doc.get("software_fixture", False)) != bool(audit.get("software_fixture", False)):
        raise ValueError("Mask semantics schema or data kind mismatch")
    semantics = semantics_doc["tasks"][args.task]
    alignment_policy = audit.get("alignment_policy")
    root = Path(audit["data_root"])
    rows = [r for r in all_rows if r["task"] == args.task and r["role"] == "image" and r["split"] in ("train", "val")]
    train_rows, val_rows = [[r for r in rows if r["split"] == s] for s in ("train", "val")]
    if not train_rows or not val_rows or any(not r["group_id"] for r in rows):
        raise ValueError("Need nonempty train/val splits and explicit groups")
    if {r["group_id"] for r in train_rows} & {r["group_id"] for r in val_rows}:
        raise ValueError("Train/val groups overlap")
    verify_files(root, rows, all_rows)
    for row in rows:
        with Image.open(root / row["path"]) as im:
            load_aligned_mask(root / row["pair_path"], semantics, im.size, args.task, alignment_policy)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only validated CPU/CUDA execution is supported")
    amp = bool(config["amp"] and device.type == "cuda")
    seed_all(config["seed"])
    torch.set_num_threads(config.get("cpu_threads", 8))
    datasets = [MaskDataset(train_rows, root, config["size"], semantics, config["flip"], config["brightness"], alignment_policy),
                MaskDataset(val_rows, root, config["size"], semantics, alignment_policy=alignment_policy)]
    loaders = [DataLoader(ds, batch_size=config["batch_size"], shuffle=(i == 0), num_workers=0,
                          generator=torch.Generator().manual_seed(config["seed"]), pin_memory=(device.type == "cuda"))
               for i, ds in enumerate(datasets)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    resolved = dict(config, task=args.task, device=str(device), amp_enabled=amp, num_workers=0,
                    cpu_threads=torch.get_num_threads(),
                    audit_path=str(Path(args.audit).resolve()), manifest_sha256=sha256(manifest),
                    audit_sha256=sha256(args.audit), alignment_policy_sha256=audit.get("alignment_policy_sha256"),
                    mask_semantics_sha256=sha256(semantics_path), mask_semantics_path=str(semantics_path.resolve()),
                    source_sha256=sha256(__file__), torch_version=str(torch.__version__), numpy_version=np.__version__,
                    train_images=len(train_rows), val_images=len(val_rows),
                    software_fixture=bool(audit.get("software_fixture", False)), threshold=0.5,
                    validation_coordinates="original image pixels", metrics_scope="segmentation only; not competition PA/FL/MT")
    resolved["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    save_json(out / "config.json", resolved)
    (out / "manifest.csv").write_bytes(manifest.read_bytes())
    (out / "mask_semantics.json").write_bytes(semantics_path.read_bytes())
    if alignment_policy:
        (out / "alignment_policy.json").write_bytes(Path(audit["alignment_policy_path"]).read_bytes())
    (out / "source.py").write_bytes(Path(__file__).read_bytes())
    model = SmallUNet(config["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_epoch = -1.0, 0
    started = time.time()
    with (out / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            losses = []
            attempted_steps = 0
            steps_before = int(optimizer.state.get(model.head.weight, {}).get("step", 0))
            parameters_before = [p.detach().clone() for p in model.parameters()]
            epoch_start = time.time()
            for batch_no, batch in enumerate(loaders[0]):
                if config["max_train_batches"] and batch_no >= config["max_train_batches"]:
                    break
                x, y, valid = [batch[k].to(device) for k in ("x", "y", "valid")]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    loss = objective(model(x), y, valid)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                attempted_steps += 1
                losses.extend([float(loss.detach())] * len(x))
            optimizer_steps = int(optimizer.state.get(model.head.weight, {}).get("step", 0)) - steps_before
            parameters_changed = any(not torch.equal(p, before)
                                     for p, before in zip(model.parameters(), parameters_before))
            del parameters_before
            if optimizer_steps == 0 or not parameters_changed:
                raise RuntimeError("No applied optimizer update or parameter change in training epoch")
            val_loss, metrics = validate(model, loaders[1], device, amp, config["max_val_batches"])
            mean_dice = float(np.mean([r["dice"] for r in metrics]))
            report = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                      "val_dice": mean_dice, "val_iou": float(np.mean([r["iou"] for r in metrics])),
                      "train_images_seen": len(losses), "val_images_seen": len(metrics),
                      "optimizer_steps": optimizer_steps, "amp_skipped_steps": attempted_steps - optimizer_steps,
                      "parameters_changed": parameters_changed,
                      "seconds": time.time() - epoch_start}
            if device.type == "cuda":
                report["peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            log.write(json.dumps(report) + "\n")
            log.flush()
            print(json.dumps(report), flush=True)
            if mean_dice > best:
                best, best_epoch = mean_dice, epoch
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                            "config": resolved, "epoch": epoch, "val_dice": best}, out / "best.pt")
                write_metrics(out / "val_per_image.csv", metrics)
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with (out / "val_per_image.csv").open(newline="", encoding="utf-8") as f:
        best_metrics = [{**r, "dice": float(r["dice"]), "iou": float(r["iou"])} for r in csv.DictReader(f)]
    reloaded_loss, reloaded_metrics = validate(model, loaders[1], device, amp, config["max_val_batches"])
    if not config["max_val_batches"] and len(reloaded_metrics) != len(val_rows):
        raise RuntimeError("Reloaded checkpoint did not cover the full validation set")
    max_difference = compare_reloaded_metrics(best_metrics, reloaded_metrics)
    write_metrics(out / "reloaded_val_per_image.csv", reloaded_metrics)
    make_overlays(model, best_metrics, root, config["size"], device, out / "worst_overlays", amp, semantics,
                  args.task, alignment_policy)
    summary = {"status": "completed", "best_epoch": best_epoch, "best_val_dice": best,
               "seconds": time.time() - started, "run_kind": config["run_kind"], "task": args.task,
               "partial_validation": bool(config["max_val_batches"]),
               "checkpoint_sha256": sha256(out / "best.pt"), "metrics_scope": resolved["metrics_scope"],
               "checkpoint_revalidation": {"status": "matched", "images_seen": len(reloaded_metrics),
                                           "max_abs_metric_difference": max_difference, "tolerance": 1e-7,
                                           "val_loss": reloaded_loss},
               "software_fixture": resolved["software_fixture"]}
    save_json(out / "summary.json", summary)
    return summary


@torch.inference_mode()
def infer(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    if config["task"] != args.task:
        raise ValueError("Checkpoint task mismatch")
    seed_all(config["seed"])
    amp = bool(config["amp"] and device.type == "cuda")
    audit, manifest, all_rows = read_audit(args.audit)
    root = Path(audit["data_root"])
    if bool(audit.get("software_fixture", False)) != bool(config["software_fixture"]):
        raise ValueError("Checkpoint and inference data kind mismatch")
    rows = [r for r in all_rows if r["role"] == "image" and r["task"] == "test"]
    if not rows or len({r["stem"] for r in rows}) != len(rows):
        raise ValueError("Need test images with unique IDs")
    verify_files(root, rows, all_rows)
    model = SmallUNet(config["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for row in rows:
        p = predict_one(model, root / row["path"], config["size"], device, amp)
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError(f"Invalid probabilities: {row['stem']}")
        np.save(out / f"{row['stem']}.npy", p)
        Image.fromarray((p >= 0.5).astype(np.uint8) * 255).save(out / f"{row['stem']}.png")
        records.append({"image_stem": row["stem"], "path": row["path"], "width": p.shape[1], "height": p.shape[0],
                        "probability_sha256": sha256(out / f"{row['stem']}.npy")})
    write_metrics(out / "predictions.csv", records)
    save_json(out / "provenance.json", {"checkpoint_sha256": sha256(args.checkpoint),
              "manifest_sha256": sha256(manifest), "source_sha256": sha256(__file__), "task": args.task,
              "device": str(device), "amp_enabled": amp,
              "count": len(rows), "software_fixture": config["software_fixture"],
              "output": "probability maps in original image pixel coordinates; not scalar submission"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "infer"):
        p = commands.add_parser(name)
        p.add_argument("--audit", required=True)
        p.add_argument("--task", choices=("apo", "fasc"), required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        p.add_argument("--config" if name == "train" else "--checkpoint", required=True)
        if name == "train":
            p.add_argument("--mask-semantics", required=True)
    args = parser.parse_args()
    train(args) if args.command == "train" else infer(args)


if __name__ == "__main__":
    main()
