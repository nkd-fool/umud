"""Persistent CPU OCR worker. One image array per request."""
import json
import sys

import numpy as np
from rapidocr_onnxruntime import RapidOCR


if __name__ == "__main__":
    engine = RapidOCR()
    for request in sys.stdin:
        result, _ = engine(np.load(json.loads(request), allow_pickle=False))
        print(json.dumps(result, default=lambda value: np.asarray(value).tolist()), flush=True)
