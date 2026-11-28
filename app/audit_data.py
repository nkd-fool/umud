"""Inventory UMUD files, pair masks, and freeze conservative duplicate-aware splits.

No scalar labels, pixel/mm calibration, subject IDs, or sequence IDs are inferred.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


DIRECTORIES = {
    "apo_imgs_v1": ("apo", "image"),
    "apo_masks_v1": ("apo", "mask"),
    "fasc_imgs_v1": ("fasc", "image"),
    "fasc_masks_v1": ("fasc", "mask"),
    "test_images_v2": ("test", "image"),
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
FIELDS = ["path", "task", "role", "stem", "bytes", "file_sha256", "readable",
          "width", "height", "mode", "dtype", "frames", "pixel_sha256", "dhash64",
          "mask_values", "mask_empty", "pair_path", "canonical_path", "group_id", "split", "exclusion_reason", "error"]


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_image(path, row):
    with Image.open(path) as image:
        row.update(width=image.width, height=image.height, mode=image.mode,
                   frames=getattr(image, "n_frames", 1))
        if row["frames"] != 1:
            raise ValueError("Multi-frame image requires an explicit frame policy")
        image.load()
        native = np.asarray(image)
        # Palette indices alone are not pixels: different palettes can display
        # different images with the same indices. Preserve all other bit depths.
        decoded = np.asarray(image.convert("RGBA")) if image.mode == "P" else native
        decoded_mode = "RGBA" if image.mode == "P" else image.mode
        header = json.dumps([decoded_mode, str(decoded.dtype), list(decoded.shape)], separators=(",", ":"))
        row["dtype"] = str(native.dtype)
        row["pixel_sha256"] = hashlib.sha256(header.encode() + b"\0" + decoded.tobytes()).hexdigest()
        thumbnail = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
        row["dhash64"] = f"{int(''.join('1' if x else '0' for x in (thumbnail[:, 1:] > thumbnail[:, :-1]).flat), 2):016x}"
        if row["role"] == "mask":
            values = np.unique(native)
            row["mask_values"] = json.dumps(values.tolist())
            row["mask_empty"] = not bool(np.any(native))
        row["readable"] = True


def audit(data_root, output, seed=2026, val_fraction=0.2, group_overrides=None,
          near_hamming=2, max_near_pairs=500, alignment_policy=None, exclusions=None):
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    if not data_root.is_dir():
        raise ValueError(f"Data directory does not exist: {data_root}")
    if data_root == output:
        raise ValueError("Output directory must differ from the data root")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    if not 0 <= near_hamming <= 64 or max_near_pairs < 1:
        raise ValueError("near_hamming must be 0..64 and max_near_pairs positive")
    errors, warnings, locations = [], [], {}
    policy, policy_hash, policy_path = None, None, None
    if alignment_policy is not None:
        policy_path = str(Path(alignment_policy).resolve())
        policy_hash = digest_file(Path(policy_path))
        policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        if (policy.get("schema_version") != 1 or policy.get("verified") is not True
                or policy.get("kind") != "resize_mask_to_image_nearest"
                or not policy.get("evidence")):
            raise ValueError("Alignment policy must be explicitly verified and evidence-bound")
        for evidence in policy["evidence"]:
            if digest_file(Path(evidence["path"])) != evidence["sha256"]:
                raise ValueError(f"Alignment evidence hash mismatch: {evidence['path']}")
    for name, category in DIRECTORIES.items():
        found = sorted(p for p in data_root.rglob(name) if p.is_dir() and not p.is_relative_to(output))
        if len(found) != 1:
            errors.append({"kind": "directory_count", "directory": name, "count": len(found),
                           "paths": [p.relative_to(data_root).as_posix() for p in found]})
        else:
            locations[found[0]] = category
    rows = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.is_relative_to(output):
            continue
        categories = [category for directory, category in locations.items() if path.is_relative_to(directory)]
        task, role = categories[0] if len(categories) == 1 else ("unknown", "other")
        row = dict.fromkeys(FIELDS, "")
        row.update(path=path.relative_to(data_root).as_posix(), task=task, role=role,
                   stem=path.stem, bytes=path.stat().st_size, readable=False)
        try:
            row["file_sha256"] = digest_file(path)
            if path.suffix.lower() in IMAGE_SUFFIXES:
                inspect_image(path, row)
                if role == "other":
                    warnings.append({"kind": "unassigned_image", "path": row["path"]})
            elif role != "other":
                row["role"] = "other"
                warnings.append({"kind": "non_image_in_image_directory", "path": row["path"]})
        except (OSError, ValueError, SyntaxError) as exc:
            row["error"] = str(exc)
            errors.append({"kind": "unreadable_file", "path": row["path"], "error": str(exc)})
        rows.append(row)

    for task in ("apo", "fasc"):
        indexes = {role: defaultdict(list) for role in ("image", "mask")}
        for row in rows:
            if row["task"] == task and row["role"] in indexes:
                indexes[row["role"]][row["stem"].casefold()].append(row)
        for stem in sorted(set(indexes["image"]) | set(indexes["mask"])):
            images, masks = indexes["image"][stem], indexes["mask"][stem]
            if len(images) != 1 or len(masks) != 1:
                errors.append({"kind": "pairing_ambiguity_or_missing", "task": task, "stem": stem,
                               "images": [r["path"] for r in images], "masks": [r["path"] for r in masks]})
                continue
            image, mask = images[0], masks[0]
            image["pair_path"], mask["pair_path"] = mask["path"], image["path"]
            if image["readable"] and mask["readable"]:
                if (image["width"], image["height"]) != (mask["width"], mask["height"]):
                    allowed = (policy or {}).get("tasks", {}).get(task, {}).get("allowed_pairs", [])
                    pair = {"image": [image["width"], image["height"]],
                            "mask": [mask["width"], mask["height"]]}
                    finding = {"kind": "pair_size_mismatch", "image": image["path"], "mask": mask["path"]}
                    if pair in allowed:
                        warnings.append({**finding, "kind": "reviewed_pair_size_mismatch",
                                         "dimensions": pair, "policy_sha256": policy_hash})
                    else:
                        errors.append(finding)
                if mask["mask_empty"]:
                    warnings.append({"kind": "all_zero_mask", "path": mask["path"]})
                if mask["mode"] not in {"1", "L", "P", "I", "I;16", "I;16B", "I;16L"}:
                    warnings.append({"kind": "non_single_channel_mask", "path": mask["path"], "mode": mask["mode"]})

    images = [r for r in rows if r["role"] == "image" and r["readable"] and r["task"] != "unknown"]
    test_stems = defaultdict(list)
    for row in images:
        if row["task"] == "test":
            test_stems[row["stem"].casefold()].append(row["path"])
    for stem, paths in test_stems.items():
        if len(paths) > 1:
            errors.append({"kind": "test_stem_ambiguity", "stem": stem, "paths": paths})
    by_path = {r["path"]: r for r in images}
    exclusions_hash, excluded_paths = None, {}
    if exclusions is not None:
        exclusions = Path(exclusions)
        exclusions_hash = digest_file(exclusions)
        with exclusions.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"path", "reason"}.issubset(reader.fieldnames or []):
                errors.append({"kind": "exclusion_columns", "required": ["path", "reason"]})
            else:
                for item in reader:
                    path, reason = item["path"].replace("\\", "/").strip(), item["reason"].strip()
                    if path not in by_path or by_path[path]["task"] == "test" or not reason:
                        errors.append({"kind": "invalid_exclusion", "path": path, "reason": reason})
                    elif path in excluded_paths and excluded_paths[path] != reason:
                        errors.append({"kind": "conflicting_exclusion_reason", "path": path})
                    else:
                        excluded_paths[path] = reason
    parent = {path: path for path in by_path}

    def find(path):
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(paths):
        first = find(paths[0])
        for path in paths[1:]:
            parent[find(path)] = first

    pixel_groups = defaultdict(list)
    for row in images:
        pixel_groups[row["pixel_sha256"]].append(row["path"])
    duplicates = []
    for pixel_hash, paths in sorted(pixel_groups.items()):
        union(paths)
        if len(paths) > 1:
            tasks = sorted({by_path[p]["task"] for p in paths})
            duplicates.append({"pixel_sha256": pixel_hash, "paths": paths, "tasks": tasks,
                               "train_test_overlap": "test" in tasks and len(tasks) > 1})

    override_hash = None
    if group_overrides is not None:
        group_overrides = Path(group_overrides)
        override_hash = digest_file(group_overrides)
        manual_groups, seen = defaultdict(list), {}
        with group_overrides.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"path", "group"}.issubset(reader.fieldnames or []):
                errors.append({"kind": "override_columns", "required": ["path", "group"]})
            else:
                for item in reader:
                    path, group = item["path"].replace("\\", "/").strip(), item["group"].strip()
                    if path not in by_path or not group or (path in seen and seen[path] != group):
                        errors.append({"kind": "invalid_group_override", "path": path, "group": group})
                    else:
                        seen[path] = group
                        manual_groups[group].append(path)
                for paths in manual_groups.values():
                    union(paths)

    components = defaultdict(list)
    for path in by_path:
        components[find(path)].append(path)
    groups = []
    for paths in components.values():
        paths.sort()
        group_id = hashlib.sha256("\n".join(paths).encode()).hexdigest()[:20]
        contains_test = any(by_path[p]["task"] == "test" for p in paths)
        groups.append({"group_id": group_id, "paths": paths, "contains_test": contains_test})
    train_groups = [g for g in groups if not g["contains_test"]
                    and any(p not in excluded_paths for p in g["paths"])]
    train_groups.sort(key=lambda g: hashlib.sha256(f"{seed}|{g['group_id']}".encode()).hexdigest())
    n_val = min(len(train_groups) - 1, max(1, round(len(train_groups) * val_fraction))) if len(train_groups) > 1 else 0
    val_groups = {g["group_id"] for g in train_groups[:n_val]}
    if len(train_groups) < 2:
        errors.append({"kind": "insufficient_independent_groups", "count": len(train_groups)})
    for group in groups:
        for path in group["paths"]:
            row = by_path[path]
            row["canonical_path"] = path
            row["group_id"] = group["group_id"]
            row["split"] = ("test" if row["task"] == "test" else "exclude_test_overlap") if group["contains_test"] else ("val" if group["group_id"] in val_groups else "train")
    all_paths = {r["path"]: r for r in rows}
    task_pixel_groups = defaultdict(list)
    for row in images:
        if row["task"] in {"apo", "fasc"}:
            task_pixel_groups[(row["task"], row["pixel_sha256"])].append(row)
    duplicate_exclusions, resolved_conflicts = [], []
    for (task, pixel_hash), matches in sorted(task_pixel_groups.items()):
        if len(matches) < 2:
            continue
        masks = [all_paths[r["pair_path"]] for r in matches if r["pair_path"]]
        mask_hashes = {r["pixel_sha256"] for r in masks if r["pixel_sha256"]}
        if len(mask_hashes) > 1:
            conflict = {"kind": "label_conflict", "task": task, "image_pixel_sha256": pixel_hash,
                        "images": [r["path"] for r in matches],
                        "masks": [{"path": r["path"], "pixel_sha256": r["pixel_sha256"]} for r in masks]}
            if all(r["path"] in excluded_paths for r in matches):
                resolved_conflicts.append({**conflict, "resolution": "all_conflicting_images_excluded"})
            else:
                errors.append(conflict)
            continue
        if len(masks) != len(matches) or any(not r["readable"] for r in masks):
            continue  # Existing pairing/read errors must be resolved before deduplication.
        canonical_path = min(r["path"] for r in matches)
        for row in matches:
            row["canonical_path"] = canonical_path
            if (row["path"] != canonical_path and row["split"] in {"train", "val"}
                    and row["path"] not in excluded_paths):
                duplicate_exclusions.append({"path": row["path"], "canonical_path": canonical_path,
                                             "original_split": row["split"]})
                row["split"] = "duplicate_excluded"
    for row in images:
        if row["path"] in excluded_paths:
            row["split"] = "excluded_quality"
            row["exclusion_reason"] = excluded_paths[row["path"]]
        if row["pair_path"]:
            mask = all_paths[row["pair_path"]]
            mask.update(group_id=row["group_id"], split=row["split"],
                        exclusion_reason=row["exclusion_reason"],
                        canonical_path=all_paths[row["canonical_path"]]["pair_path"])
    for task in ("apo", "fasc"):
        counts = Counter(r["split"] for r in images if r["task"] == task)
        if not counts["train"] or not counts["val"]:
            warnings.append({"kind": "task_split_empty", "task": task, "counts": dict(counts)})

    near_pairs, truncated = [], False
    hashes = [int(r["dhash64"], 16) for r in images]
    for i, left in enumerate(images):
        for j in range(i + 1, len(images)):
            right = images[j]
            if left["pixel_sha256"] == right["pixel_sha256"]:
                continue
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= near_hamming:
                if len(near_pairs) == max_near_pairs:
                    truncated = True
                    break
                near_pairs.append({"left": left["path"], "right": right["path"], "hamming": distance,
                                   "left_split": left["split"], "right_split": right["split"]})
        if truncated:
            break

    report = {
        "schema_version": 3, "status": "error" if errors else "ok", "data_root": str(data_root),
        "software_fixture": False,
        "config": {"seed": seed, "val_fraction_groups": val_fraction, "near_hamming": near_hamming,
                   "max_near_pairs": max_near_pairs, "group_overrides_sha256": override_hash,
                   "exclusions_sha256": exclusions_hash},
        "alignment_policy": policy, "alignment_policy_path": policy_path,
        "alignment_policy_sha256": policy_hash,
        "hash_definition": "SHA256(mode + dtype + shape + decoded array bytes); palette images expanded to RGBA; other modes/bit depths preserved. Equal visible pixels in different modes may remain undetected.",
        "split_policy": "Global connected components of exact pixel hashes and explicit reviewed group overrides; overrides may conservatively group similarity candidates without asserting subject identity. Any component with test images is excluded from training and validation. Seeded hash ranking selects validation groups among groups with nonexcluded training images. Within each task, identical images with identical masks retain the lexicographically first path; other copies become duplicate_excluded. Conflicting masks are errors unless every affected image is explicitly excluded. Test rows are never deduplicated. Masks inherit image splits and exclusion reasons.",
        "counts": {"files": len(rows), "images_by_task": dict(Counter(r["task"] for r in images)),
                   "image_splits": dict(Counter(f"{r['task']}:{r['split']}" for r in images)),
                   "eligible_groups": len(train_groups), "validation_groups": n_val},
        "errors": errors, "warnings": warnings, "exact_duplicate_groups": duplicates,
        "duplicate_exclusions": duplicate_exclusions,
        "resolved_conflicts": resolved_conflicts,
        "explicit_exclusions": [{"path": p, "reason": excluded_paths[p]} for p in sorted(excluded_paths)],
        "groups": sorted(groups, key=lambda g: g["group_id"]),
        "near_duplicate_candidates": near_pairs, "near_candidates_truncated": truncated,
        "limitations": ["Near duplicates are visual-hash candidates only, not subject/sequence identities. They merge splits only when explicitly included in the reviewed group override file; false positives can overgroup unrelated images.",
                        "No scalar targets or physical scale are inferred. Review actual metadata before geometry or millimetre outputs.",
                        "Split independence beyond exact pixel duplicates requires manually verified grouping metadata.",
                        "all_zero_mask means every native channel/index is zero; palette semantics and background encoding require review.",
                        "Do not train from this manifest while status is error. The manifest records proposed splits for diagnosis only."],
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report["manifest_sha256"] = digest_file(output / "manifest.csv")
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--group-overrides", type=Path, help="CSV with path,group; paths relative to --data, image rows only")
    parser.add_argument("--near-hamming", type=int, default=2)
    parser.add_argument("--max-near-pairs", type=int, default=500)
    parser.add_argument("--alignment-policy", type=Path, help="Verified full-frame nearest-neighbor mask alignment policy")
    parser.add_argument("--exclusions", type=Path, help="CSV with path,reason; image paths relative to --data")
    args = parser.parse_args()
    try:
        report = audit(args.data, args.output, args.seed, args.val_fraction, args.group_overrides,
                       args.near_hamming, args.max_near_pairs, args.alignment_policy, args.exclusions)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Audit could not complete: {exc}\n")
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "errors": len(report["errors"]), "warnings": len(report["warnings"])}, indent=2))
    raise SystemExit(0 if report["status"] == "ok" else 2)


if __name__ == "__main__":
    main()
