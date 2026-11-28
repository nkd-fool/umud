"""Seeded CUDA forward/backward witness; this is not a competition experiment."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import torch


def main():
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "configs/environment.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; environment is not ready for the planned GPU run")
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    model = torch.nn.Conv2d(1, 8, 3, padding=1).cuda()
    x = torch.randn(2, 1, 64, 64, device="cuda")
    y = model(x)
    loss = y.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert y.shape == (2, 8, 64, 64)
    assert torch.isfinite(y).all() and torch.isfinite(model.weight.grad).all()
    result = {
        "status": "CUDA_KERNEL_WITNESS_OK", "evaluation_type": "software_environment_test",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "spec_sha256": digest, "python": platform.python_version(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "numpy": np.__version__, "pillow": PIL.__version__,
        "gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
        "output_shape": list(y.shape), "finite_gradients": True,
        "loss_fixture_only": float(loss.detach().cpu()),
    }
    path = root / "logs/environment_witness.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
