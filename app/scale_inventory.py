"""CPU-only, evidence-preserving test ruler inventory; candidates are not calibration."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/scale_inventory_01"
RAW = ROOT / "data/raw/competition"
MANIFEST = ROOT / "data/audit/manifest.csv"
SOURCE = "https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/689019"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_band(array, axis, offset=(0, 0)):
    """Repeated short strokes only, with no interpretation of their physical units."""
    a = array if axis == "vertical" else array.T
    height, width = a.shape
    proposals = []
    for threshold in (64, 96, 128, 192):
        opened = ndimage.binary_opening(a > threshold, structure=np.ones((1, 3)))
        labels, _ = ndimage.label(opened)
        strokes = []
        for label_id, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            ys, xs = sl
            hh, ww = ys.stop - ys.start, xs.stop - xs.start
            if 1 <= hh <= 4 and 3 <= ww <= 35 and ww >= 1.5 * hh:
                # Tissue and text are candidates only if the stroke sits on a quiet background.
                # Bottom rulers are often partly covered by tissue, so retain their wider search.
                if axis == "vertical":
                    above = a[max(0, ys.start-5):max(0, ys.start-1), max(0, xs.start-2):min(width, xs.stop+2)]
                    below = a[min(height, ys.stop+1):min(height, ys.stop+5), max(0, xs.start-2):min(width, xs.stop+2)]
                    context = np.concatenate([above.ravel(), below.ravel()])
                    # A thin continuous ruler axis is allowed in this neighborhood.
                    background = float(np.median(context)) if len(context) else 0
                    if len(context) and (np.median(np.abs(context.astype(float)-background)) > 10 or background > 90):
                        continue
                strokes.append(((xs.start + xs.stop - 1) / 2,
                                (ys.start + ys.stop - 1) / 2, xs.start, xs.stop))
        for seed in sorted(set(round(s[0] / 3) * 3 for s in strokes)):
            group = [s for s in strokes if abs(s[0] - seed) <= 3]
            ticks = sorted(set(s[1] for s in group))
            if len(ticks) < 4 or ticks[-1] - ticks[0] < 0.25 * height:
                continue
            gaps = np.diff(ticks)
            period = float(np.median(gaps))
            if period < 5 or gaps.max() > 3 * period:
                continue
            regular = float(np.mean(np.abs(gaps - period) <= max(2, .06 * period)))
            if regular < .65:
                continue
            x0, x1 = min(s[2] for s in group), max(s[3] for s in group)
            if axis == "vertical":
                points = [[round(float(np.median([s[0] for s in group])) + offset[0], 2), y + offset[1]] for y in ticks]
                bbox = [x0 + offset[0], ticks[0] + offset[1], x1 + offset[0], ticks[-1] + offset[1] + 1]
            else:
                points = [[y + offset[0], round(float(np.median([s[0] for s in group])) + offset[1], 2)] for y in ticks]
                bbox = [ticks[0] + offset[0], x0 + offset[1], ticks[-1] + offset[0] + 1, x1 + offset[1]]
            proposals.append(dict(axis=axis, bbox=bbox, tick_points=points,
                                  tick_gap_median_px=period, gaps_px=gaps.tolist(),
                                  regular_gap_fraction=regular, threshold=threshold,
                                  score=len(ticks) * regular))
    selected = []
    for candidate in sorted(proposals, key=lambda x: -x["score"]):
        coord = 0 if axis == "vertical" else 1
        if any(abs(candidate["tick_points"][0][coord] - old["tick_points"][0][coord]) <= 7 for old in selected):
            continue
        selected.append(candidate)
        if len(selected) == 3:
            break
    return selected


def detect(image):
    a = np.array(image.convert("L"))
    h, w = a.shape
    left = detect_band(a[:, :round(w * .2)], "vertical")
    x = round(w * .8)
    right = detect_band(a[:, x:], "vertical", (x, 0))
    y = round(h * .94)
    bottom = detect_band(a[y:, :], "horizontal", (0, y))
    return dict(left=left, right=right, bottom=bottom)


def scale_from_review(review, image_sha):
    if not review or review.get("scale_status") != "certified":
        return ""
    assert review["image_sha256"] == image_sha
    assert review["unit"] in ("mm", "cm")
    assert review.get("review_evidence") and review.get("visible_text")
    anchors = review["anchors"]
    assert len(anchors) == 2
    delta_px = abs(anchors[1]["y_px"] - anchors[0]["y_px"])
    delta_unit = abs(anchors[1]["value"] - anchors[0]["value"])
    assert delta_px > 0 and delta_unit > 0
    return delta_unit * (10 if review["unit"] == "cm" else 1) / delta_px


def self_test():
    blank = np.zeros((300, 120), dtype=np.uint8)
    for y in range(20, 281, 20):
        blank[y:y+2, 5:14] = 180
    candidate = detect_band(blank, "vertical")[0]
    assert candidate["tick_gap_median_px"] == 20
    gain = np.zeros_like(blank)
    for y in range(20, 281, 8):
        gain[y:y+5, 80:82] = 200
    assert detect_band(gain, "vertical") == []
    continuous = np.zeros_like(blank)
    continuous[20:280, 80:90] = 200
    assert detect_band(continuous, "vertical") == []
    horizontal = detect_band(blank.T, "horizontal")[0]
    assert horizontal["tick_gap_median_px"] == 20
    assert horizontal["tick_points"][0] == list(reversed(candidate["tick_points"][0]))
    assert scale_from_review(None, "x") == ""
    assert scale_from_review({"scale_status": "candidate"}, "x") == ""
    valid = dict(scale_status="certified", image_sha256="x", unit="cm", review_evidence="fixture",
                 visible_text="0, 4cm", anchors=[dict(value=0, y_px=10), dict(value=4, y_px=410)])
    assert scale_from_review(valid, "x") == .1
    try:
        scale_from_review(valid, "different")
    except AssertionError:
        pass
    else:
        raise AssertionError("stale review hash was accepted")
    sides = np.zeros((300, 240), dtype=np.uint8)
    for y in range(20, 281, 20):
        sides[y:y+2, 5:14] = 180
        sides[y:y+2, 225:234] = 180
    both = detect(Image.fromarray(sides))
    assert both["left"][0]["tick_points"][0][0] < 20
    assert both["right"][0]["tick_points"][0][0] > 220
    return dict(passed=9, checks=["short horizontal ticks", "reject thin vertical gain dashes",
                "reject continuous vertical bar", "bottom tick coordinate transform",
                "unknown stays empty", "candidate stays empty", "anchor unit conversion", "review hash binding",
                "left/right search and native coordinate offsets"])


def evidence_strip(image, name, found):
    """Full native-height edge strips; no rescaling of tick coordinates."""
    w, h = image.size
    edge = round(w * .2)
    canvas = Image.new("RGB", (2 * edge + 12, h + 70), "#202020")
    canvas.paste(image.crop((0, 0, edge, h)), (0, 35))
    canvas.paste(image.crop((w-edge, 0, w, h)), (edge+12, 35))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 4), f"{name}  {w}x{h}   L | R", fill="white")
    for side, delta in (("left", 0), ("right", edge+12-(w-edge))):
        for rank, candidate in enumerate(found[side]):
            for x, y in candidate["tick_points"]:
                draw.ellipse((x+delta-2, y+33, x+delta+2, y+37), outline=("#00ff80" if rank == 0 else "#ffb000"))
    draw.text((5, h+40), "Green/orange = algorithm CANDIDATES, not scale approval", fill="white")
    return canvas


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("evidence", "overview", "rulers", "bottom"):
        (OUT / sub).mkdir(exist_ok=True)
    tests = self_test()
    audit = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig", newline="")))
    records = sorted([r for r in audit if r["task"] == "test" and r["role"] == "image"], key=lambda r: r["stem"])
    assert len(records) == 309 and len({r["stem"] for r in records}) == 309
    review_path = OUT / "manual_reviews.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    rows, groups, overview = [], defaultdict(list), []
    for item in records:
        path = RAW / item["path"]
        digest = sha(path)
        assert digest == item["file_sha256"], path
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            fmt, mode = opened.format, opened.mode
        assert image.size == (int(item["width"]), int(item["height"]))
        found = detect(image)
        stem, (w, h) = item["stem"], image.size
        review = reviews.get(stem, {})
        if review:
            assert review["image_sha256"] == digest
        nonempty = any(found.values())
        status = review.get("scale_status", "candidate" if nonempty else "unknown")
        factor = scale_from_review(review, digest)
        assert (factor != "") == (status == "certified")
        evidence = dict(image_stem=stem, path=str(path), image_sha256=digest, width=w, height=h,
                        candidates=found, manual_review=review, mm_per_px=factor,
                        candidate_warning="Repeated strokes may be text/tissue/gain artifacts; no unit inferred.")
        (OUT / "evidence" / f"{stem}.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
        strip_path = OUT / "rulers" / f"{stem}.png"
        evidence_strip(image, path.name, found).save(strip_path)
        bottom_path = OUT / "bottom" / f"{stem}.png"
        image.crop((0, round(h*.9), w, h)).save(bottom_path)
        row = dict(image_stem=stem, path=str(path), image_sha256=digest, width=w, height=h,
                   format=fmt, mode=mode, scale_status=status, mm_per_px=factor,
                   visual_review_status=review.get("visual_review_status", "not_reviewed"),
                   numeric_unit_evidence=review.get("visible_text", "not_reviewed"),
                   uncertainty_reason=review.get("uncertainty_reason", "automatic strokes only; units and anchors not visually verified"),
                   evidence_json=str(OUT / "evidence" / f"{stem}.json"), ruler_image=str(strip_path),
                   source=review.get("source", "original image pixels; detector candidate only"))
        for side in ("left", "right", "bottom"):
            row[side + "_candidates_json"] = json.dumps(found[side], separators=(",", ":"))
        rows.append(row)
        group = f"{fmt}_{mode}_{w}x{h}"
        groups[group].append((path, strip_path))
        thumb = image.copy()
        thumb.thumbnail((240, 165))
        tile = Image.new("RGB", (250, 190), "#202020")
        tile.paste(thumb, (5, 20))
        ImageDraw.Draw(tile).text((5, 3), path.name, fill="white")
        overview.append((group, tile))
    with (OUT / "scale_inventory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pages = []
    for group, paths in sorted(groups.items()):
        # Six native-height panels per sheet; preserve native pixels in saved evidence.
        for start in range(0, len(paths), 6):
            strips = [Image.open(p[1]) for p in paths[start:start+6]]
            maxw, maxh = max(x.width for x in strips), max(x.height for x in strips)
            sheet = Image.new("RGB", (maxw * 3, maxh * 2), "#303030")
            for i, strip in enumerate(strips):
                sheet.paste(strip, ((i % 3) * maxw, (i // 3) * maxh))
            filename = f"{group}_{start//6+1:02d}.png"
            sheet.save(OUT / "rulers" / filename)
            pages.append(dict(path=str(OUT / "rulers" / filename), group=group,
                              images=[p[0].stem for p in paths[start:start+6]]))
    overview.sort(key=lambda x: x[0])
    for start in range(0, len(overview), 30):
        sheet = Image.new("RGB", (1500, 950), "#303030")
        for i, (_, tile) in enumerate(overview[start:start+30]):
            sheet.paste(tile, ((i % 6)*250, (i//6)*190))
        sheet.save(OUT / "overview" / f"overview_{start//30+1:02d}.png")
    (OUT / "contact_sheets.json").write_text(json.dumps(pages, indent=2), encoding="utf-8")
    counts = dict(Counter(r["scale_status"] for r in rows))
    verification = dict(total=309, unique_stems=309, input_sha_matches=309, dimensions_match=309,
                        scale_status_counts=counts, visual_review_counts=dict(Counter(r["visual_review_status"] for r in rows)),
                        sides_with_candidates={s: sum(bool(json.loads(r[s+"_candidates_json"])) for r in rows) for s in ("left", "right", "bottom")},
                        self_tests=tests, source_sha256=sha(Path(__file__)), manifest_sha256=sha(MANIFEST),
                        inventory_sha256=sha(OUT/"scale_inventory.csv"),
                        manual_reviews_sha256=sha(review_path) if review_path.exists() else None)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))


def finalize():
    """Merge reviewed anchors without regenerating or silently promoting detector proposals."""
    review_files = [OUT / "tiff_reviews.json", OUT / "root_png_reviews.json"]
    reviews = {}
    for path in review_files:
        part = json.loads(path.read_text(encoding="utf-8"))
        assert not reviews.keys() & part.keys()
        reviews.update(part)
    rows = list(csv.DictReader((OUT / "scale_inventory.csv").open(encoding="utf-8-sig", newline="")))
    expected = {r["stem"]: r for r in csv.DictReader(MANIFEST.open(encoding="utf-8-sig", newline="")) if r["task"] == "test" and r["role"] == "image"}
    assert len(rows) == len(reviews) == len(expected) == 309
    assert {r["image_stem"] for r in rows} == set(reviews) == set(expected)
    previous = json.loads((OUT / "verification.json").read_text())
    payload_before, payload_after, gain_checks = [], [], []
    for row in rows:
        stem, review = row["image_stem"], reviews[row["image_stem"]]
        path = Path(row["path"])
        digest = sha(path)
        assert digest == row["image_sha256"] == review["image_sha256"] == expected[stem]["file_sha256"]
        with Image.open(path) as im:
            assert im.size == (int(row["width"]), int(row["height"]))
            # Exact right-edge gain regions of the visually inspected cropped families.
            if int(row["width"]) == 1088 or int(row["width"]) < 500:
                gray = np.array(im.convert("L"))
                x = round(im.width*.95)
                candidates = detect_band(gray[:, x:], "vertical", (x, 0))
                gain_checks.append(dict(image_stem=stem, roi=[x, 0, im.width, im.height], candidate_count=len(candidates)))
        factor = scale_from_review(review, digest)
        assert (factor != "") == (review["scale_status"] == "certified")
        if factor != "":
            assert np.isfinite(factor) and factor > 0
            assert all(np.isfinite(a["y_px"]) and 0 <= a["y_px"] < int(row["height"]) for a in review["anchors"])
            if "mm_per_px" in review:
                assert abs(factor-review["mm_per_px"]) < 1e-12
        evidence_path = Path(row["evidence_json"])
        e = json.loads(evidence_path.read_text())
        payload_before.append(e["candidates"])
        e.update(manual_review=review, mm_per_px=factor)
        evidence_path.write_text(json.dumps(e, indent=2, ensure_ascii=False), encoding="utf-8")
        payload_after.append(json.loads(evidence_path.read_text(encoding="utf-8"))["candidates"])
        row.update(scale_status=review["scale_status"], mm_per_px=factor,
                   visual_review_status=review["visual_review_status"], numeric_unit_evidence=review["visible_text"],
                   uncertainty_reason=review["uncertainty_reason"], source=review["source"],
                   ruler_side=review["ruler_side"], anchors_json=json.dumps(review.get("anchors", [])),
                   review_evidence=review["review_evidence"], rejected_sides_json=json.dumps(review.get("rejected_sides", [])))
    assert payload_before == payload_after
    with (OUT / "scale_inventory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "manual_reviews.json").write_text(json.dumps(reviews, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "real_gain_roi_checks.json").write_text(json.dumps(gain_checks, indent=2), encoding="utf-8")
    verification = dict(total=309, unique_stems=309, input_sha_matches=309, dimensions_match=309,
                        scale_status_counts=dict(Counter(r["scale_status"] for r in rows)),
                        visual_review_counts=dict(Counter(r["visual_review_status"] for r in rows)),
                        self_tests=self_test(), certified_values_finite=True, certified_anchor_bounds_valid=True,
                        detector_payload_unchanged=True,
                        detector_payload_sha256=hashlib.sha256(json.dumps(payload_before, sort_keys=True).encode()).hexdigest(),
                        detector_source_sha256_at_extraction=previous.get("detector_source_sha256_at_extraction", previous["source_sha256"]),
                        source_sha256=sha(Path(__file__)), manifest_sha256=sha(MANIFEST),
                        inventory_sha256=sha(OUT/"scale_inventory.csv"),
                        review_sources={str(p): sha(p) for p in review_files},
                        manual_reviews_sha256=sha(OUT/"manual_reviews.json"),
                        real_gain_roi_tests=len(gain_checks), real_gain_roi_with_proposals=sum(x["candidate_count"] > 0 for x in gain_checks),
                        detector_sides_with_candidates={s: sum(bool(json.loads(r[s+"_candidates_json"])) for r in rows) for s in ("left", "right", "bottom")})
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        print(json.dumps(self_test(), indent=2))
    elif "--finalize" in sys.argv:
        finalize()
    else:
        run()
