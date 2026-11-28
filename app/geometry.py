"""Deterministic CPU geometry candidates; no learned scalar or physical calibration."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def line_fit(points, cfg):
    points = np.asarray(points, dtype=float)
    keep = np.ones(len(points), dtype=bool)
    for iteration in range(cfg["fit_iterations"] + 1):
        subset = points[keep]
        center = subset.mean(axis=0)
        covariance = (subset - center).T @ (subset - center) / len(subset)
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, -1]
        if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
            direction = -direction
        residual = (points - center) @ np.array([-direction[1], direction[0]])
        if iteration == cfg["fit_iterations"]:
            break
        median = np.median(residual[keep])
        mad = 1.4826 * np.median(np.abs(residual[keep] - median))
        proposed = np.abs(residual - median) <= max(cfg["fit_residual_floor_px"], cfg["fit_mad_multiplier"] * mad)
        if proposed.sum() < 3 or np.array_equal(keep, proposed):
            break
        keep = proposed
    projected = (points[keep] - center) @ direction
    return {"point": center.tolist(), "direction": direction.tolist(),
            "axis_ratio": float(values[-1] / max(values[0], 1e-12)),
            "retained_points": int(keep.sum()), "total_points": len(points),
            "residual_rms_px": float(np.sqrt(np.mean(residual[keep] ** 2))),
            "visible_interval": [float(projected.min()), float(projected.max())]}


def line_y(line, x):
    p, v = np.array(line["point"]), np.array(line["direction"])
    if not np.isfinite(p).all() or not np.isfinite(v).all() or abs(v[0]) <= 1e-8:
        raise ValueError("Line cannot be represented as finite y(x)")
    return p[1] + (np.asarray(x) - p[0]) * v[1] / v[0]


def intersection(first, second, min_angle_deg=2.0):
    p, v = np.array(first["point"]), np.array(first["direction"])
    q, u = np.array(second["point"]), np.array(second["direction"])
    denominator = cross(v, u)
    if abs(denominator) < math.sin(math.radians(min_angle_deg)):
        return None
    along = cross(q - p, u) / denominator
    return p + along * v, along


def measure_fascicle(fascicle, upper, lower, cfg):
    first = intersection(fascicle, upper, cfg["minimum_intersection_angle_deg"])
    second = intersection(fascicle, lower, cfg["minimum_intersection_angle_deg"])
    if first is None or second is None:
        return {"status": "near_parallel"}
    a, b = sorted([first[1], second[1]])
    length = b - a
    if length <= 1e-8:
        return {"status": "degenerate_intersections"}
    v, t = np.array(fascicle["direction"]), np.array(lower["direction"])
    pa = math.degrees(math.atan2(abs(cross(v, t)), abs(float(v @ t))))
    lo, hi = fascicle["visible_interval"]
    overlap = max(0.0, min(b, hi) - max(a, lo))
    extrapolation = 1.0 - overlap / length
    return {"status": "ok" if extrapolation <= cfg["maximum_extrapolated_fraction"] else "excessive_extrapolation",
            "pa_deg": pa, "fl_px": length, "visible_length_px": hi - lo,
            "visible_within_muscle_px": overlap, "extrapolated_fraction": extrapolation,
            "upper_intersection": first[0].tolist(), "lower_intersection": second[0].tolist()}


def measure_thickness(upper, lower, x_positions):
    tangent = np.array(lower["direction"])
    normal = np.array([-tangent[1], tangent[0]])
    if normal[1] < 0:
        normal = -normal
    measurements = []
    for x in x_positions:
        start = np.array([x, float(line_y(upper, x))])
        hit = intersection({"point": start.tolist(), "direction": normal.tolist()}, lower, 0.01)
        if hit is None or hit[1] <= 0:
            return []
        measurements.append({"upper": start.tolist(), "lower": hit[0].tolist(), "mt_px": float(hit[1])})
    return measurements


def components(mask):
    labeled, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    for index, region in enumerate(ndimage.find_objects(labeled), start=1):
        if region is None:
            continue
        yy, xx = np.nonzero(labeled[region] == index)
        yield index, np.column_stack([xx + region[1].start, yy + region[0].start])


def aponeuroses(mask, cfg):
    height, width = mask.shape
    candidates = []
    for index, points in components(mask):
        span = int(np.ptp(points[:, 0]))
        candidate = {"component_id": index, "area": len(points), "x_span": span,
                     "x_min": int(points[:, 0].min()), "x_max": int(points[:, 0].max()),
                     "median_y": float(np.median(points[:, 1]))}
        if len(points) < cfg["apo_min_area_fraction"] * height * width or span < cfg["apo_min_x_span_fraction"] * width:
            candidate["status"] = "small_or_short"
        else:
            candidate["center_line"] = line_fit(points, cfg)
            angle = math.degrees(math.atan2(*reversed(candidate["center_line"]["direction"])))
            candidate["angle_deg"] = angle
            if abs(angle) > cfg["apo_max_abs_angle_deg"]:
                candidate["status"] = "steep_component"
            else:
                x = np.unique(points[:, 0])
                top = np.full(width, height, dtype=float)
                bottom = np.full(width, -1, dtype=float)
                np.minimum.at(top, points[:, 0], points[:, 1])
                np.maximum.at(bottom, points[:, 0], points[:, 1])
                candidate["upper_edge"] = line_fit(np.column_stack([x, top[x]]), cfg)
                candidate["lower_edge"] = line_fit(np.column_stack([x, bottom[x]]), cfg)
                edges = [candidate["upper_edge"], candidate["lower_edge"]]
                candidate["status"] = "eligible" if all(np.isfinite(e["point"] + e["direction"]).all() and abs(e["direction"][0]) > 1e-8 for e in edges) else "degenerate_edge_x"
        candidates.append(candidate)
    return candidates


def select_pair(candidates, fasc_mask, cfg):
    height, width = fasc_mask.shape
    ordered = sorted((c for c in candidates if c["status"] == "eligible"), key=lambda c: (c["median_y"], c["component_id"]))
    pairs = []
    for order, (top, bottom) in enumerate(zip(ordered, ordered[1:])):
        lo, hi = max(top["x_min"], bottom["x_min"]), min(top["x_max"], bottom["x_max"])
        pair = {"upper_component": top["component_id"], "lower_component": bottom["component_id"],
                "order": order, "x_overlap": [lo, hi],
                "upper_observed_x": [top["x_min"], top["x_max"]],
                "lower_observed_x": [bottom["x_min"], bottom["x_max"]]}
        if hi - lo < width * cfg["pair_min_overlap_width_fraction"]:
            pair["status"] = "insufficient_overlap"
        else:
            upper, lower = top["lower_edge"], bottom["upper_edge"]
            xs = np.linspace(lo, hi, 5)
            gaps = line_y(lower, xs) - line_y(upper, xs)
            pair["gap_samples_px"] = gaps.tolist()
            if gaps.min() < cfg["pair_min_gap_height_fraction"] * height or gaps.max() > cfg["pair_max_gap_height_fraction"] * height:
                pair["status"] = "invalid_gap_or_crossing"
            else:
                ys, xs = np.ogrid[:height, :width]
                band = (xs >= lo) & (xs <= hi) & (ys > line_y(upper, xs)) & (ys < line_y(lower, xs))
                support = int(np.count_nonzero(fasc_mask & band))
                density = support / max(int(band.sum()), 1)
                pair.update(upper=upper, lower=lower, support_pixels=support, fasc_density=density,
                            status="eligible" if support >= cfg["pair_min_fasc_foreground_pixels"] and density >= cfg["pair_min_fasc_density"] else "low_fasc_support")
        pairs.append(pair)
    selected = next((p for p in pairs if p["status"] == "eligible"), None)
    return selected, pairs


def analyze(apo, fasc, cfg):
    height, width = apo.shape
    fasc_mask = fasc >= cfg["threshold"]
    apos = aponeuroses(apo >= cfg["threshold"], cfg)
    pair, pairs = select_pair(apos, fasc_mask, cfg)
    evidence = {"aponeurosis_candidates": apos, "pair_candidates": pairs, "selected_pair": pair,
                "fascicle_candidates": [], "selected_fascicle_ids": [], "mt_measurements": [], "flags": []}
    row = {"status": "no_admissible_pair", "apo_eligible": sum(c["status"] == "eligible" for c in apos),
           "fasc_eligible": 0, "pa_deg_candidate": None, "fl_px": None, "mt_px": None,
           "mean_extrapolated_fraction": None, "scale_status": "unknown", "fl_mm": None, "mt_mm": None}
    if pair is None:
        evidence["flags"].append("fewer_than_two_apo_candidates" if row["apo_eligible"] < 2 else "pair_constraints_failed")
        return row, evidence
    if pair["order"] > 0:
        evidence["flags"].append("superficial_pair_uncertain_skipped_candidates")
    upper, lower = pair["upper"], pair["lower"]
    lo, hi = pair["x_overlap"]
    ys, xs = np.ogrid[:height, :width]
    band = (xs >= lo) & (xs <= hi) & (ys > line_y(upper, xs)) & (ys < line_y(lower, xs))
    anchors = [lo + fraction * (hi - lo) for fraction in cfg["mt_anchor_fractions"]]
    thickness = measure_thickness(upper, lower, anchors)
    for measure in thickness:
        x = measure["lower"][0]
        measure["lower_endpoint_within_observed_x"] = pair["lower_observed_x"][0] <= x <= pair["lower_observed_x"][1]
    evidence["mt_measurements"] = thickness
    mt_extrapolated = any(not m["lower_endpoint_within_observed_x"] for m in thickness)
    if mt_extrapolated:
        evidence["flags"].append("mt_endpoint_outside_observed_lower_edge")
    if len(thickness) == cfg["measurement_count"] and not mt_extrapolated:
        row["mt_px"] = float(np.mean([m["mt_px"] for m in thickness]))
    elif not thickness:
        evidence["flags"].append("invalid_thickness_projection")
    for index, points in components(fasc_mask & band):
        candidate = {"component_id": index, "area": len(points)}
        if len(points) < cfg["fasc_min_area_pixels"]:
            candidate["status"] = "small_component"
        else:
            fitted = line_fit(points, cfg)
            candidate["line"] = fitted
            length = fitted["visible_interval"][1] - fitted["visible_interval"][0]
            if fitted["axis_ratio"] < cfg["fasc_min_axis_ratio"]:
                candidate["status"] = "nonelongated_component"
            elif length < math.hypot(width, height) * cfg["fasc_min_length_diagonal_fraction"]:
                candidate["status"] = "short_component"
            else:
                candidate.update(measure_fascicle(fitted, upper, lower, cfg))
                candidate["centrality"] = abs(fitted["point"][0] - (lo + hi) / 2) / (hi - lo)
                if "upper_intersection" in candidate:
                    candidate["intersection_outside_image"] = any(not (0 <= pt[0] < width and 0 <= pt[1] < height) for pt in [candidate["upper_intersection"], candidate["lower_intersection"]])
                    candidate["apo_intersections_within_observed_x"] = all(pair[f"{side}_observed_x"][0] <= candidate[f"{side}_intersection"][0] <= pair[f"{side}_observed_x"][1] for side in ["upper", "lower"])
        evidence["fascicle_candidates"].append(candidate)
    eligible = [c for c in evidence["fascicle_candidates"] if c["status"] == "ok"]
    row["fasc_eligible"] = len(eligible)
    selected = sorted(eligible, key=lambda c: (c["extrapolated_fraction"], c["centrality"], -c["visible_length_px"], c["component_id"]))[:cfg["measurement_count"]]
    evidence["selected_fascicle_ids"] = [c["component_id"] for c in selected]
    if len(selected) < cfg["measurement_count"]:
        evidence["flags"].append("fewer_than_three_valid_fascicles")
        row["status"] = "insufficient_fascicles"
    else:
        row.update(pa_deg_candidate=float(np.mean([c["pa_deg"] for c in selected])),
                   fl_px=float(np.mean([c["fl_px"] for c in selected])),
                   mean_extrapolated_fraction=float(np.mean([c["extrapolated_fraction"] for c in selected])), status="candidate_complete")
        if any(not cfg["pa_reference_range_deg"][0] <= c["pa_deg"] <= cfg["pa_reference_range_deg"][1] for c in selected):
            evidence["flags"].append("selected_pa_outside_reference_range")
    if any(c["intersection_outside_image"] for c in selected):
        evidence["flags"].append("intersection_outside_image")
    if any(not c["apo_intersections_within_observed_x"] for c in selected):
        evidence["flags"].append("fl_intersection_outside_observed_apo")
    if pair["order"] > 0:
        row["status"] = "uncertain_pair"
    if not thickness:
        row["status"] = "invalid_thickness"
    if mt_extrapolated:
        row["status"] = "mt_extrapolation"
    return row, evidence


def overlay(image_path, evidence, destination, label):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = image.width
    for candidate in evidence["aponeurosis_candidates"]:
        if candidate["status"] == "eligible":
            line = candidate["center_line"]
            draw.line([(x, float(line_y(line, x))) for x in [candidate["x_min"], candidate["x_max"]]], fill=(255, 160, 0), width=2)
    pair = evidence["selected_pair"]
    if pair:
        for side, color in [("upper", (0, 220, 255)), ("lower", (255, 80, 220))]:
            draw.line([(x, float(line_y(pair[side], x))) for x in pair["x_overlap"]], fill=color, width=3)
    for candidate in evidence["fascicle_candidates"]:
        if candidate["component_id"] in evidence["selected_fascicle_ids"]:
            draw.line([tuple(candidate["upper_intersection"]), tuple(candidate["lower_intersection"])], fill=(40, 255, 80), width=3)
            line = candidate["line"]
            p, v = np.array(line["point"]), np.array(line["direction"])
            draw.line([tuple(p + t * v) for t in line["visible_interval"]], fill=(255, 255, 0), width=4)
    for measure in evidence["mt_measurements"]:
        draw.line([tuple(measure["upper"]), tuple(measure["lower"])], fill="white", width=3)
    image.thumbnail((1000, 1000))
    panel = Image.new("RGB", (image.width, image.height + 58), "black")
    panel.paste(image, (0, 58))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 4), label, fill="white")
    draw.text((6, 21), "cyan/magenta: inner apo | green: full FL | yellow: visible fitted extent | white: MT", fill="white")
    draw.text((6, 38), "Candidate geometry only; no scalar truth or verified scale", fill="white")
    panel.save(destination)


def inputs(cfg):
    raw = ROOT / "data/raw/competition"
    manifest = ROOT / "data/audit/manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        indexed = {r["path"]: r for r in csv.DictReader(stream)}
    tables = []
    provenance = {}
    for task in ["apo", "fasc"]:
        folder = ROOT / f"runs/{task}_test_01"
        source = json.loads((folder / "provenance.json").read_text())
        if source["manifest_sha256"] != sha(manifest) or source["task"] != task or source["count"] != 309:
            raise ValueError("Unexpected frozen inference provenance")
        with (folder / "predictions.csv").open(newline="", encoding="utf-8-sig") as stream:
            table = list(csv.DictReader(stream))
        if len(table) != 309 or len({r["path"] for r in table}) != 309:
            raise ValueError("Unexpected inference coverage")
        tables.append({r["path"]: r for r in table})
        provenance[task] = {"provenance_sha256": sha(folder / "provenance.json"), "predictions_csv_sha256": sha(folder / "predictions.csv"), **source}
    if set(tables[0]) != set(tables[1]):
        raise ValueError("Inference IDs differ")
    expected = {path for path, row in indexed.items() if row["role"] == "image" and row["split"] == "test"}
    if set(tables[0]) != expected:
        raise ValueError("Inference IDs differ from complete manifest test set")
    records = []
    for path in sorted(tables[0]):
        first, second, original = tables[0][path], tables[1][path], indexed[path]
        if any(first[k] != second[k] for k in ["image_stem", "path", "width", "height"]):
            raise ValueError("Inference geometry differs")
        records.append({**first, "image_sha256": original["file_sha256"], "mode": original["mode"],
                        "apo_probability_sha256": first["probability_sha256"], "fasc_probability_sha256": second["probability_sha256"]})
    strata = {}
    for record in records:
        key = f"{record['width']}x{record['height']}_{record['mode']}_{Path(record['path']).suffix}"
        strata.setdefault(key, record["image_stem"])
    selected = {r["image_stem"] for r in sorted(records, key=lambda r: (r["image_sha256"], r["path"]))[:cfg["diagnostic_sha_sample_count"]]} | set(strata.values())
    return records, provenance, {"selection_rule": cfg["rationale"]["sampling"], "stratum_first_images": strata, "selected_ids": sorted(selected)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["plan", "sample", "all"], required=True)
    args = parser.parse_args()
    config_path = ROOT / "configs/geometry_v1.json"
    cfg = json.loads(config_path.read_text())
    records, provenance, selection = inputs(cfg)
    base = ROOT / "work/geometry_v1"
    base.mkdir(exist_ok=True, parents=True)
    plan_path = base / "selection.json"
    selection["config_sha256"] = sha(config_path)
    if args.stage == "plan":
        if plan_path.exists():
            raise FileExistsError(plan_path)
        save_json(plan_path, selection)
        print(json.dumps(selection))
        return
    if json.loads(plan_path.read_text()) != selection:
        raise ValueError("Predeclared sample or config changed")
    if args.stage == "sample":
        records = [r for r in records if r["image_stem"] in selection["selected_ids"]]
    out = base / args.stage
    out.mkdir(exist_ok=False)
    rows = []
    for index, record in enumerate(records):
        stem = record["image_stem"]
        image_path = ROOT / "data/raw/competition" / record["path"]
        if sha(image_path) != record["image_sha256"]:
            raise ValueError("Original image hash changed")
        arrays = []
        for task in ["apo", "fasc"]:
            probability = ROOT / f"runs/{task}_test_01/{stem}.npy"
            if sha(probability) != record[f"{task}_probability_sha256"]:
                raise ValueError("Probability hash changed")
            array = np.load(probability, allow_pickle=False)
            if array.shape != (int(record["height"]), int(record["width"])) or array.dtype != np.float32 or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError("Invalid probability map")
            arrays.append(array)
        row, evidence = analyze(*arrays, cfg)
        row = {"image_stem": stem, "path": record["path"], "image_sha256": record["image_sha256"],
               "width": int(record["width"]), "height": int(record["height"]), **row, "flags": ";".join(evidence["flags"])}
        evidence["input"] = record
        overlay_path, evidence_path = out / f"{stem}_overlay.png", out / f"{stem}_evidence.json"
        overlay(image_path, evidence, overlay_path, f"{stem}: {row['status']}")
        save_json(evidence_path, evidence)
        row.update(evidence_path=str(evidence_path.relative_to(ROOT)), overlay_path=str(overlay_path.relative_to(ROOT)),
                   evidence_sha256=sha(evidence_path), overlay_sha256=sha(overlay_path))
        rows.append(row)
        if (index + 1) % 25 == 0:
            print(json.dumps({"completed": index + 1, "total": len(records)}), flush=True)
    with (out / "diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"stage": args.stage, "count": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
               "flag_counts": dict(Counter(flag for r in rows for flag in r["flags"].split(";") if flag)),
               "config_sha256": sha(config_path), "source_sha256": sha(__file__),
               "diagnostics_sha256": sha(out / "diagnostics.csv"), "selection_sha256": sha(plan_path),
               "inference_provenance": provenance, "physical_scale_verified": False,
               "scalar_ground_truth_evaluated": False, "coverage_is_not_accuracy": True}
    save_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
