"""Read-only UMUD CSV preflight; format_valid does not mean submission-ready.

The four-column contract comes from COMPETITION_READINESS_REFRESH_20261019.md.
PA in [0, 90] and positive FL/MT are project physical-consistency guards,
not a claim about additional restrictions in Kaggle's deployed scorer.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["image_id", "pa_deg", "fl_mm", "mt_mm"]
SCOPE = "CSV format and project physical-consistency guards only; no accuracy, eligibility, or submission-readiness claim."


def expected_ids(manifest_path, audit_path):
    """Fail closed on an unapproved or changed manifest; read no image files."""
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    manifest = Path(manifest_path).read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if audit.get("status") != "ok":
        raise ValueError("Audit status is not ok")
    if digest != audit.get("manifest_sha256"):
        raise ValueError("Manifest SHA-256 differs from audit.json")
    reader = csv.DictReader(io.StringIO(manifest.decode("utf-8-sig")))
    if not {"path", "task", "role"}.issubset(reader.fieldnames or []):
        raise ValueError("Manifest lacks path/task/role columns")
    ids = [PurePosixPath(row["path"].replace("\\", "/")).name for row in reader
           if row["task"] == "test" and row["role"] == "image"]
    count = audit.get("counts", {}).get("images_by_task", {}).get("test")
    if not ids or len(ids) != count or len(set(ids)) != len(ids) or "" in ids:
        raise ValueError("Manifest test IDs are empty, duplicated, or inconsistent with audited count")
    return ids, digest


def validate_submission(csv_path, manifest_path, audit_path):
    ids, digest = expected_ids(manifest_path, audit_path)
    report = {"status": "format_invalid", "scope": SCOPE,
              "csv_path": str(Path(csv_path).resolve()), "manifest_sha256": digest,
              "expected_rows": len(ids), "actual_rows": 0, "delimiter": None, "errors": []}
    errors = report["errors"]
    content = Path(csv_path).read_text(encoding="utf-8-sig")
    candidates = []
    for delimiter in (",", ";"):
        try:
            header = next(csv.reader(io.StringIO(content), delimiter=delimiter, strict=True), [])
            if len(header) > 1:
                candidates.append((delimiter, header))
        except csv.Error:
            pass
    if len(candidates) != 1:
        errors.append({"code": "delimiter", "message": "Cannot identify one comma or semicolon header"})
        return report
    delimiter, header = candidates[0]
    report["delimiter"] = delimiter
    if header != COLUMNS:
        errors.append({"code": "columns", "expected": COLUMNS, "actual": header})
        return report
    try:
        rows = list(csv.reader(io.StringIO(content), delimiter=delimiter, strict=True))[1:]
    except csv.Error as error:
        errors.append({"code": "malformed_csv", "message": str(error)})
        return report
    report["actual_rows"] = len(rows)
    supplied_ids = []
    for record, row in enumerate(rows, 2):
        if row:
            supplied_ids.append(row[0])
        if len(row) != len(COLUMNS):
            errors.append({"code": "row_width", "record": record, "fields": len(row)})
            continue
        for column, raw in zip(COLUMNS[1:], row[1:]):
            try:
                value = float(raw)
            except ValueError:
                errors.append({"code": "non_numeric", "record": record, "column": column})
                continue
            if not math.isfinite(value):
                errors.append({"code": "non_finite", "record": record, "column": column})
            elif (column == "pa_deg" and not 0 <= value <= 90) or (column != "pa_deg" and value <= 0):
                errors.append({"code": "physical_guard", "record": record, "column": column})
    duplicates = sorted(key for key, count in Counter(supplied_ids).items() if count > 1)
    missing = sorted(set(ids) - set(supplied_ids))
    extra = sorted(set(supplied_ids) - set(ids))
    for code, values in (("duplicate_ids", duplicates), ("missing_ids", missing), ("extra_ids", extra)):
        if values:
            errors.append({"code": code, "ids": values})
    if not errors:
        report["status"] = "format_valid"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/audit/manifest.csv")
    parser.add_argument("--audit", type=Path, default=ROOT / "data/audit/audit.json")
    parser.add_argument("--output", type=Path, help="Optional new JSON report; existing files are not overwritten")
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".json" or args.output.resolve() in
                        {p.resolve() for p in (args.csv, args.manifest, args.audit)}):
        parser.error("--output must be a JSON report distinct from the inputs")
    try:
        report = validate_submission(args.csv, args.manifest, args.audit)
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        report = {"status": "format_invalid", "scope": SCOPE,
                  "errors": [{"code": "input_contract", "message": str(error)}]}
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        except OSError as error:
            parser.error(str(error))
    print(payload, end="")
    return 0 if report["status"] == "format_valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
