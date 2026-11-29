"""Benchmark frozen B0 nodes against same-fixture ZU7EV HLS cycle estimates."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "IFAN_Edge" / "scripts"))
from export_stage1_hls_golden import load_model  # noqa: E402

CHECKPOINT_SHA256 = "00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13"
DEFAULT_DATA = HERE / "artifacts/data_b0_full_chain/locata_task135_recording1_227"
TASKS = (1, 3, 5)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_info() -> list[dict[str, str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        return [{"query": row} for row in out.splitlines() if row.strip()]
    except (OSError, subprocess.CalledProcessError) as exc:
        return [{"error": str(exc)}]


def valid_node(data: np.lib.npyio.NpzFile, key: str, counts: list[int]) -> torch.Tensor:
    windows = data[key].astype(np.float32, copy=False)
    if windows.shape[0] != len(counts) or windows.shape[1] != 6:
        raise ValueError(f"{key}: unexpected window shape {windows.shape}")
    frames = np.concatenate([windows[i, :n] for i, n in enumerate(counts)], axis=0)
    return torch.from_numpy(np.ascontiguousarray(frames[None]))


def run_conv(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model.fusion_blocks[0].conv(x)


def run_temporal_norm(model: torch.nn.Module, conv: torch.Tensor) -> torch.Tensor:
    block = model.fusion_blocks[0]
    b, t, c, r, charts, h, w = conv.shape
    x = torch.relu(conv)
    x = x.permute(0, 3, 4, 5, 6, 2, 1).reshape(-1, c, t)
    x = block.temporal(x)
    x = x.reshape(b, r, charts, h, w, c, t).permute(0, 6, 5, 1, 2, 3, 4)
    x = block.norm(x)
    return torch.relu(x) if block.apply_relu else x


def run_block(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model.fusion_blocks[0](x)


def summarize_ms(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(samples)),
        "mean_ms": float(statistics.mean(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def fpga_time_ms(cycles_per_window: int, window_count: int, clock_hz: int) -> float:
    return cycles_per_window * window_count * 1000.0 / clock_hz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require-gtx1650", action="store_true")
    parser.add_argument("--max-gpu-util", type=int, default=10,
                        help="abort before timing if initial GPU utilization exceeds this percent")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    if args.warmup < 0 or args.repeats < 1:
        raise SystemExit("warmup must be >= 0 and repeats must be >= 1")

    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(device)
    if args.require_gtx1650 and gpu_name not in ("NVIDIA GeForce GTX 1650", "GeForce GTX 1650"):
        raise SystemExit(f"GTX 1650 required; found {gpu_name}.")
    gpu_before = gpu_info()
    before_query = gpu_before[0].get("query", "")
    before_fields = [part.strip() for part in before_query.split(",")]
    initial_util = int(before_fields[2]) if len(before_fields) >= 4 and before_fields[2].isdigit() else None
    if initial_util is not None and initial_util > args.max_gpu_util:
        raise SystemExit(
            f"GPU utilization is {initial_util}% (> {args.max_gpu_util}%); "
            "wait for an idle device before taking a comparison sample."
        )

    manifest_path = args.manifest or args.data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = [(1, 22, [6, 6, 6, 4]), (3, 103, [6] * 17 + [1]), (5, 102, [6] * 17)]
    actual = [(int(r["task"]), int(r["frames"]), [int(n) for n in r["valid_frames_by_window"]])
              for r in manifest["records"]]
    if actual != expected or manifest["total_frames"] != 227 or manifest["total_windows"] != 39:
        raise SystemExit("Expected the frozen LOCATA task1/3/5 227-frame, 39-window workload.")

    checkpoint = args.checkpoint or Path(manifest["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256 or checkpoint_hash != manifest["checkpoint_sha256"]:
        raise SystemExit("Checkpoint identity does not match frozen B0.")
    model, _, _ = load_model(checkpoint, ROOT)
    model = model.to(device).eval()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    tasks = []
    for record in manifest["records"]:
        task = int(record["task"])
        counts = [int(n) for n in record["valid_frames_by_window"]]
        fixture = args.data_root / "recordings" / f"task{task}_recording1_benchmark2.npz"
        with np.load(fixture) as data:
            x = valid_node(data, "fusion0_input", counts)
            conv_in = valid_node(data, "fusion0_conv", counts)
            block_expected = valid_node(data, "fusion0_output", counts)
            maba_in = valid_node(data, "maba_input", counts)
            maba_expected = valid_node(data, "maba_output", counts)
        tasks.append({
            "task": task, "frames": sum(counts), "counts": counts,
            "fixture": fixture, "fixture_sha256": sha256(fixture),
            "cases": [
                ("convico_fusion0", x, lambda value: run_conv(model, value), conv_in),
                ("temporal_norm_fusion0", conv_in, lambda value: run_temporal_norm(model, value), block_expected),
                ("r1_fusion0_block", x, lambda value: run_block(model, value), block_expected),
                ("maba", maba_in, lambda value: model.feature_refiner(value), maba_expected),
            ],
        })

    records = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for task in tasks:
        for name, input_cpu, operation, golden in task["cases"]:
            input_gpu = input_cpu.to(device)
            for _ in range(args.warmup):
                with torch.inference_mode():
                    operation(input_gpu)
            torch.cuda.synchronize(device)

            device_samples = []
            last_gpu = None
            with torch.inference_mode():
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    last_gpu = operation(input_gpu)
                    torch.cuda.synchronize(device)
                    device_samples.append((time.perf_counter() - start) * 1000.0)
            assert last_gpu is not None
            output_cpu = last_gpu.cpu()
            error = float((output_cpu.to(torch.float64) - golden.to(torch.float64)).abs().max().item())
            if not torch.isfinite(output_cpu).all() or error > 1e-3:
                raise SystemExit(f"{name}/task{task['task']}: bad output, max error={error:g}")

            transfer_samples = []
            with torch.inference_mode():
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    transferred = input_cpu.to(device)
                    output = operation(transferred)
                    result = output.cpu()
                    torch.cuda.synchronize(device)
                    transfer_samples.append((time.perf_counter() - start) * 1000.0)
            transfer_error = float((result.to(torch.float64) - golden.to(torch.float64)).abs().max().item())
            if transfer_error > 1e-3:
                raise SystemExit(f"{name}/task{task['task']}: transfer output mismatch {transfer_error:g}")
            records.append({
                "task": task["task"],
                "frames": task["frames"],
                "valid_frames_by_window": task["counts"],
                "node": name,
                "fixture_sha256": task["fixture_sha256"],
                "input_shape": list(input_cpu.shape),
                "output_shape": list(output_cpu.shape),
                "input_bytes": input_cpu.numel() * input_cpu.element_size(),
                "output_bytes": output_cpu.numel() * output_cpu.element_size(),
                "gpu_compute_only": summarize_ms(device_samples),
                "gpu_h2d_compute_d2h": summarize_ms(transfer_samples),
                "max_abs_error_vs_fp32_golden": error,
                "warmup": args.warmup,
                "repeats": args.repeats,
            })

    gpu_after = gpu_info()
    before_query = gpu_before[0].get("query", "")
    after_query = gpu_after[0].get("query", "")
    before_fields = [part.strip() for part in before_query.split(",")]
    after_fields = [part.strip() for part in after_query.split(",")]
    before_util = int(before_fields[2]) if len(before_fields) >= 4 and before_fields[2].isdigit() else None
    after_util = int(after_fields[2]) if len(after_fields) >= 4 and after_fields[2].isdigit() else None
    utilization_changed = (
        before_util is not None and after_util is not None and after_util - before_util >= 20
    )
    report = {
        "schema": 1,
        "status": (
            "diagnostic_gpu_node_baseline_contended"
            if utilization_changed else "gpu_node_sample_contention_not_detected"
        ),
        "device": gpu_name,
        "gpu_snapshot_before": gpu_before,
        "gpu_snapshot_after": gpu_after,
        "gpu_contention_signal": {
            "possible": utilization_changed,
            "utilization_before_pct": before_util,
            "utilization_after_pct": after_util,
            "reason": "GPU utilization rose by at least 20 percentage points during measurement." if utilization_changed else "No large before/after utilization rise detected; this does not prove the GPU was otherwise idle.",
        },
        "power_measurement": {
            "status": "not_measured",
            "fpga_board_power_w": None,
            "fpga_energy_per_227_frame_recording_j": None,
            "gpu_board_power_w": None,
            "gpu_energy_per_227_frame_recording_j": None,
            "note": "No board power monitor or GPU power sampling was active; do not infer energy or efficiency from this latency record.",
        },
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": sha256(manifest_path),
        "input_workload": "LOCATA task1/3/5 recording1 benchmark2; 227 valid frames in 39 six-frame windows",
        "clock_hz_fpga_estimate": 200_000_000,
        "fpga_hls_cycles_per_window": {
            "convico_unoptimized": 1_864_720,
            "convico_cached_p1": 812_193,
            "convico_cached_p2": 464_457,
            "temporal_norm_unfolded": 458_201,
            "temporal_norm_folded": 823_069,
            "maba_zu7ev_l2": 535_108,
            "maba_zu7ev_l4": 466_408,
        },
        "fpga_rtl_cycles_per_window": {
            "convico_unoptimized": 2_349_858,
            "convico_cached_p1": 805_620,
            "convico_cached_p2": 467_660,
            "temporal_norm_unfolded": None,
            "temporal_norm_folded": 824_345,
        },
        "fpga_candidate_resources": {
            "convico_unoptimized": {"lut": 81_403, "ff": 33_763, "dsp": 86, "bram18k": 84},
            "convico_cached_p1": {"lut": 80_124, "ff": 31_670, "dsp": 82, "bram18k": 89},
            "convico_cached_p2": {"lut": 98_826, "ff": 45_626, "dsp": 96, "bram18k": 114},
            "temporal_norm_unfolded": {"lut": 124_082, "ff": 43_177, "dsp": 151, "bram18k": 198},
            "temporal_norm_folded": {"lut": 25_439, "ff": 11_243, "dsp": 34, "bram18k": 133},
            "maba_zu7ev_l2": {"lut": 75_135, "ff": 42_937, "dsp": 116, "bram18k": 43},
            "maba_zu7ev_l4": {"lut": 97_372, "ff": 53_179, "dsp": 230, "bram18k": 43},
        },
        "timing_scope": "GPU per-node operation; compute-only and synchronous H2D+compute+D2H are separately recorded. FPGA estimates are independent HLS IP windows at 5 ns, not integrated transaction measurements.",
        "records": records,
    }
    cycle_models = {
        "convico_unoptimized": (1_864_720, 2_349_858),
        "convico_cached_p1": (812_193, 805_620),
        "convico_cached_p2": (464_457, 467_660),
        "temporal_norm_unfolded": (458_201, None),
        "temporal_norm_folded": (823_069, 828_228),
        "maba_zu7ev_l2": (535_108, None),
        "maba_zu7ev_l4": (466_408, None),
    }
    report["node_comparison"] = []
    for node in ("convico_fusion0", "temporal_norm_fusion0", "r1_fusion0_block", "maba"):
        rows = [row for row in records if row["node"] == node]
        gpu_compute = sum(row["gpu_compute_only"]["median_ms"] for row in rows)
        gpu_with_io = sum(row["gpu_h2d_compute_d2h"]["median_ms"] for row in rows)
        node_result = {
            "node": node,
            "frames": sum(row["frames"] for row in rows),
            "windows": sum(len(row["valid_frames_by_window"]) for row in rows),
            "gpu_compute_only_sum_recording_medians_ms": gpu_compute,
            "gpu_with_h2d_d2h_sum_recording_medians_ms": gpu_with_io,
            "max_abs_error_vs_fp32_golden": max(row["max_abs_error_vs_fp32_golden"] for row in rows),
            "fpga_estimates": [],
        }
        if node == "convico_fusion0":
            models = ("convico_unoptimized", "convico_cached_p1", "convico_cached_p2")
        elif node == "temporal_norm_fusion0":
            models = ("temporal_norm_unfolded", "temporal_norm_folded")
        elif node == "r1_fusion0_block":
            models = ("r1_block_p2_plus_temporal_norm",)
        else:
            models = ("maba_zu7ev_l2", "maba_zu7ev_l4")
        for model_name in models:
            if model_name == "r1_block_p2_plus_temporal_norm":
                hls_cycles = 464_457 + 823_069
                rtl_cycles = 467_660 + 828_228
            else:
                hls_cycles, rtl_cycles = cycle_models[model_name]
            hls_ms = fpga_time_ms(hls_cycles, node_result["windows"], 200_000_000)
            rtl_ms = None if rtl_cycles is None else fpga_time_ms(
                rtl_cycles, node_result["windows"], 200_000_000
            )
            speedup_valid = not utilization_changed
            node_result["fpga_estimates"].append({
                "candidate": model_name,
                "cycles_per_six_frame_window_hls": hls_cycles,
                "cycles_per_six_frame_window_rtl": rtl_cycles,
                "hls_cycle_estimate_ms_200mhz": hls_ms,
                "rtl_cycle_extrapolation_ms_200mhz": rtl_ms,
                "gpu_compute_over_fpga_hls_estimate": gpu_compute / hls_ms if speedup_valid else None,
                "gpu_with_io_over_fpga_hls_estimate": gpu_with_io / hls_ms if speedup_valid else None,
                "gpu_comparison_valid": speedup_valid,
                "caveat": "Independent module/window cycle extrapolation; excludes integration, control, DDR contention and board timing.",
            })
        report["node_comparison"].append(node_result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
