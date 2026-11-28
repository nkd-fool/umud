"""Predict PA, FL and MT from the UMUD test image directory."""
import argparse
import ast
import contextlib
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

from replay import COLUMNS, final_fl, write_csv

NOTEBOOK = "5d0415a962764cff0cc84a6b216f020bd70c22fc61bd424dfef2e6ecebe22e8e"
WEIGHTS = {
    "apo": "59bd01b25a3fcdfd160d82fc1532bbd59ca47a70b5b128cd2dde9dc0a1ee5a19",
    "fasc": "726aedc0914d15f9a60d2e2d319af8fa07cb857ecdeca0b2dcc3bc27d463b97c",
}


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def notebook_functions(path):
    verify(path, NOTEBOOK)
    cells = json.loads(path.read_bytes())["cells"]
    nodes = []
    constants = {"SIEMENS_ASPECT", "FALLBACK", "RANGES", "FL_FACTOR"}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        code = "\n".join(line for line in "".join(cell["source"]).splitlines()
                         if not line.lstrip().startswith(("!", "%")))
        for node in ast.parse(code).body:
            if isinstance(node, ast.FunctionDef) and node.name not in {"load", "find_dir"}:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in constants for target in node.targets
            ):
                nodes.append(node)
    measure = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "measure")
    # Capture exactly the original chord endpoints, curves and weights used by FL.
    for block in ast.walk(measure):
        for field, body in ast.iter_fields(block):
            if not isinstance(body, list):
                continue
            updated = []
            for stmt in body:
                if isinstance(stmt, ast.Return):
                    updated.extend(ast.parse("record('return', locals())").body)
                updated.append(stmt)
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) == "fls.append":
                    updated.extend(ast.parse("record('append_fls', locals())").body)
            setattr(block, field, updated)
    events = []

    def record(event, values):
        keys = ("sup", "deep", "fls", "ws", "good", "L", "p1", "p2")
        data = json.loads(json.dumps({k: values[k] for k in keys if k in values},
                                     default=lambda v: np.asarray(v).tolist()))
        if "fls" in data:
            data["fls"] = [v if np.isfinite(v) else None for v in data["fls"]]
        events.append(dict(function="measure", event=event, values=data))

    namespace = dict(np=np, pd=pd, cv2=cv2, torch=torch, re=re, record=record)
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, path.name, "exec"), namespace)
    return namespace, events


@contextlib.contextmanager
def ocr_worker(python):
    script = Path(__file__).with_name("ocr.py")
    with tempfile.TemporaryDirectory() as directory, subprocess.Popen(
        [str(python), "-u", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8",
    ) as proc:
        payload = Path(directory) / "ocr.npy"

        def recognize(array):
            np.save(payload, array, allow_pickle=False)
            proc.stdin.write(json.dumps(str(payload)) + "\n")
            proc.stdin.flush()
            reply = proc.stdout.readline()
            if not reply:
                raise RuntimeError("OCR worker exited before returning a result")
            return json.loads(reply), None

        try:
            yield recognize
        finally:
            proc.stdin.close()
            proc.wait()


def predict(args):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    source, events = notebook_functions(args.notebook)
    device = torch.device(args.device)
    source["DEV"] = device
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {}
    for task, sha in WEIGHTS.items():
        path = args.weights / f"{task}_resnet34_384x576_f0.pt"
        verify(path, sha)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=1, classes=1)
        model.load_state_dict(state["state"])
        models[task] = model.to(device).eval(), tuple(state["size"])

    paths = sorted(p for p in args.images.iterdir() if p.suffix in (".tif", ".png"))
    if not paths:
        raise ValueError("No .tif or .png test images")
    with ocr_worker(args.ocr_python) as recognize:
        source["_ocr"] = recognize
        scales = pd.DataFrame([source["measure_scale"](p) for p in paths])
    for name in ("fill_depth_rulers", "fill_crops", "snap_odd_ticks", "snap_device_aspect"):
        scales = source[name](scales)
    scales = scales.set_index("image_id")
    spacing = scales[["sx", "sy"]].to_numpy()
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Physical scale could not be determined for every image")

    rows, segments, hashes, lengths = [], [], [], []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        probs = [source["prob"](model, size, gray) for model, size in models.values()]
        height, width = gray.shape
        h, w = probs[0].shape
        events.clear()
        measurement = source["measure"](*probs, (width/w)/scales.sx[path.name], (height/h)/scales.sy[path.name])
        raw = measurement["fl_mm"]
        old = np.round(np.clip(raw * source["FL_FACTOR"], 30, 200), 3)
        lengths.append(final_fl(dict(image_id=path.name, source_events=events), raw, old))
        hashes.append(source["dhash"](gray))
        segments.append(measurement.pop("segs"))
        rows.append(dict(image_id=path.name, **measurement))
    frame = pd.DataFrame(rows)
    for _, indices in frame.groupby(source["groups_from_hashes"](hashes)).groups.items():
        pa = source["pa_depth_fit"](np.concatenate([segments[i] for i in indices]))
        if pa is not None:
            frame.loc[indices, "pa_deg"] = pa
    for key in ("pa_deg", "mt_mm"):
        frame[key] = frame[key].clip(*source["RANGES"][key]).round(3)
    frame["fl_mm"] = lengths
    if not np.isfinite(frame[COLUMNS[1:]].to_numpy()).all():
        raise ValueError("Non-finite final measurement")
    write_csv(frame[COLUMNS].to_dict("records"), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "weights", "notebook", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ocr-python", default=sys.executable)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    predict(parser.parse_args())
