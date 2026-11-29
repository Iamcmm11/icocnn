"""Measure frozen B0 node/PL latency and steady workload board energy.

Run on the actual GTX 1650; a missing sensor is reported, never replaced by TDP.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_gpu_nodes import (CHECKPOINT_SHA256, DEFAULT_DATA, ROOT, load_model,
                                 run_block, run_conv, run_temporal_norm, sha256,
                                 summarize_ms, valid_node)
from benchmark_gpu_b0 import forward_pl
from gpu_energy import NvmlMeter, TelemetryError, measure_energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require-gtx1650", action="store_true")
    parser.add_argument("--nodes", nargs="+", choices=["convico", "temporal_norm", "r1_block", "maba", "pl"],
                        default=["convico", "temporal_norm", "maba"])
    parser.add_argument("--boundary", choices=["device", "h2d_d2h"], default="h2d_d2h")
    parser.add_argument("--duration-s", type=float, default=10)
    parser.add_argument("--idle-s", type=float, default=2)
    parser.add_argument("--interval-s", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.duration_s < 5 or not 1 <= args.idle_s <= 30 or not 0.01 <= args.interval_s <= 1:
        parser.error("duration >= 5 s, idle 1..30 s, interval 0.01..1 s required")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup >= 0 and repeats >= 1 required")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device)
    if args.require_gtx1650 and name not in ("NVIDIA GeForce GTX 1650", "GeForce GTX 1650"):
        raise SystemExit(f"GTX 1650 required; found {name}")
    manifest_path = args.data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    workload = [(int(r["task"]), int(r["frames"]), r["valid_frames_by_window"]) for r in manifest["records"]]
    if (workload != [(1, 22, [6, 6, 6, 4]), (3, 103, [6] * 17 + [1]), (5, 102, [6] * 17)]
            or manifest["total_frames"] != 227 or manifest["total_windows"] != 39):
        raise SystemExit("Expected frozen task1/3/5: 227 frames, 39 windows")
    checkpoint = args.checkpoint or Path(manifest["checkpoint"])
    checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256 or manifest["checkpoint_sha256"] != checkpoint_hash:
        raise SystemExit("Frozen B0 checkpoint mismatch")
    model, _, _ = load_model(checkpoint, ROOT)
    model = model.to(device).eval()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    specs = {
        "convico": ("fusion0_input", "fusion0_conv", lambda x: run_conv(model, x)),
        "temporal_norm": ("fusion0_conv", "fusion0_output", lambda x: run_temporal_norm(model, x)),
        "r1_block": ("fusion0_input", "fusion0_output", lambda x: run_block(model, x)),
        "maba": ("maba_input", "maba_output", model.feature_refiner),
        "pl": ("pool_r1", "maba_output", lambda x: forward_pl(model, x)),
    }
    fixtures = []
    for task, _, counts in workload:
        fixture = args.data_root / "recordings" / f"task{task}_recording1_benchmark2.npz"
        fixtures.append({"task": task, "path": fixture, "sha256": sha256(fixture), "counts": counts})
    report = {"schema": 1, "device": name, "boundary": args.boundary,
              "usage": "GTX1650 candidate measurement" if args.require_gtx1650 else "device-labelled diagnostic; not the required GTX1650 baseline",
              "scope": "three independent full-recording forwards; FP32; 227 frames; not six-frame GPU streaming",
              "checkpoint_sha256": checkpoint_hash, "manifest_sha256": sha256(manifest_path),
              "frames": 227, "windows": 39,
              "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
              "fixtures": [{k: v for k, v in row.items() if k != "path"} for row in fixtures],
              "records": []}
    meter, telemetry_error = None, None
    try:
        meter = NvmlMeter(torch.cuda.current_device())
        if meter.foreign_compute_pids():
            raise SystemExit("Other compute processes are active; retry on an idle GPU")
        meter.power_w()
    except (OSError, TelemetryError) as exc:
        telemetry_error = str(exc)
    try:
        with torch.inference_mode():
            for node in args.nodes:
                input_key, output_key, operation = specs[node]
                cases, validation = [], []
                for fixture in fixtures:
                    with np.load(fixture["path"]) as data:
                        cpu = valid_node(data, input_key, fixture["counts"])
                        golden = valid_node(data, output_key, fixture["counts"])
                    gpu = cpu.to(device)
                    actual = operation(gpu).cpu()
                    error = float((actual.double() - golden.double()).abs().max())
                    tolerance = 5e-3 if node == "pl" else 1e-3
                    if actual.shape != golden.shape or not torch.isfinite(actual).all() or error > tolerance:
                        raise SystemExit(f"{node}/task{fixture['task']}: golden validation failed ({error})")
                    cases.append(cpu if args.boundary == "h2d_d2h" else gpu)
                    validation.append({"task": fixture["task"], "input_shape": list(cpu.shape),
                                       "input_bytes": cpu.numel() * cpu.element_size(),
                                       "output_bytes": actual.numel() * actual.element_size(), "max_abs_error": error})

                def workload_once():
                    for value in cases:
                        if args.boundary == "h2d_d2h":
                            operation(value.to(device)).cpu()
                        else:
                            operation(value)
                        torch.cuda.synchronize(device)

                for _ in range(args.warmup):
                    workload_once()
                samples = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    workload_once()
                    samples.append((time.perf_counter() - start) * 1000)
                energy = {"status": "not_supported", "reason": telemetry_error}
                if telemetry_error is None:
                    try:
                        energy = measure_energy(workload_once, lambda: torch.cuda.synchronize(device), meter,
                                                args.duration_s, args.idle_s, args.interval_s)
                    except (OSError, TelemetryError) as exc:
                        energy = {"status": "failed", "reason": str(exc)}
                report["records"].append({"node": node, "validation": validation,
                                          "latency_227_frames": summarize_ms(samples), "latency_samples_ms": samples,
                                          "warmup": args.warmup, "repeats": args.repeats, "energy": energy})
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(f"{node}: {report['records'][-1]['latency_227_frames']}; energy={energy['status']}", flush=True)
    finally:
        if meter is not None:
            meter.close()


if __name__ == "__main__":
    main()
