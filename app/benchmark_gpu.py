"""Fixed synthetic CUDA capacity check; never a competition experiment."""
import json
import time
from pathlib import Path

import segmentation as seg
import torch


def main():
    root = Path(__file__).resolve().parent.parent
    config_path = root / "configs" / "seg_baseline.json"
    report_path = root / "logs" / "gpu_capacity.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    report = {
        "status": "not_started",
        "evidence_kind": "synthetic GPU software/capacity check; not competition data",
        "config": config,
        "config_sha256": seg.sha256(config_path),
        "benchmark_source_sha256": seg.sha256(__file__),
        "segmentation_source_sha256": seg.sha256(seg.__file__),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "warmup_steps": 2,
        "timed_steps": 6,
        "timing_scope": "Resident synthetic tensors: forward, loss, backward, finite-check kernels, AdamW and GradScaler; no disk IO or preprocessing",
        "limitation": "A passing result only shows this fixed synthetic workload fits. No real-data epoch time or competition performance is estimated.",
    }
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is not permitted")
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        report["device"] = properties.name
        report["total_device_memory_mib"] = properties.total_memory / 1024 ** 2
        report["amp_enabled"] = bool(config["amp"])
        seg.seed_all(config["seed"])
        torch.cuda.reset_peak_memory_stats(device)
        model = seg.SmallUNet(config["width"]).to(device).train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        scaler = torch.amp.GradScaler("cuda", enabled=bool(config["amp"]))
        shape = (config["batch_size"], 1, config["size"], config["size"])
        x = torch.rand(shape, device=device)
        target = (torch.rand(shape, device=device) > 0.9).float()
        valid = torch.ones(shape, device=device)
        loss_values, finite_losses, finite_gradients = [], [], []

        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=bool(config["amp"])):
                loss = seg.objective(model(x), target, valid)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Keep checks on the GPU; inspect after timing to avoid a CPU sync per parameter.
            finite_losses.append(torch.isfinite(loss.detach()))
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            if any(g is None for g in gradients):
                raise RuntimeError("A trainable parameter has no gradient")
            finite_gradients.append(torch.stack([torch.isfinite(g).all() for g in gradients]).all())
            scaler.step(optimizer)
            scaler.update()
            loss_values.append(loss.detach())

        for _ in range(2):
            step()
        initial_head = model.head.weight.detach().clone()
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(6):
            step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        all_loss_finite = bool(torch.stack(finite_losses).all().item())
        all_grad_finite = bool(torch.stack(finite_gradients).all().item())
        head_change = float((model.head.weight.detach() - initial_head).abs().max().item())
        report.update({
            "timed_seconds": elapsed,
            "timed_samples": 6 * config["batch_size"],
            "compute_only_samples_per_second": 6 * config["batch_size"] / elapsed,
            "loss_values_warmup_then_timed": [float(v) for v in torch.stack(loss_values).cpu().tolist()],
            "all_losses_finite": all_loss_finite,
            "all_unscaled_gradients_finite": all_grad_finite,
            "head_weight_max_abs_change_during_timing": head_change,
            "head_weights_changed": head_change > 0,
        })
        if not all_loss_finite or not all_grad_finite or not head_change > 0:
            raise RuntimeError("Finite-loss, finite-gradient, or timed parameter-update check failed")
        report["status"] = "passed"
    except torch.cuda.OutOfMemoryError as error:
        report.update(status="oom", error=str(error), exception_type=type(error).__name__)
    except Exception as error:
        report.update(status="failed", error=str(error), exception_type=type(error).__name__)
    finally:
        if torch.cuda.is_available():
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
            report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024 ** 2
        report_path.parent.mkdir(parents=True, exist_ok=True)
        seg.save_json(report_path, report)
        print(json.dumps(report, indent=2), flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()