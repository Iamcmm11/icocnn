"""Synchronized GPU baseline for the frozen PHAT-only B0 input-to-DOA path."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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
BOUNDARIES = {
    "full": "precomputed PHAT/LMS feature maps to DOA",
    "pl": "PoolIco R1 feature maps to post-MABA features",
}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_snapshot() -> dict[str, str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        )
        return {"query": result.stdout.strip()}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"query_error": str(exc)}


def make_record_input(npz_path: Path, valid_frames: list[int]) -> tuple[torch.Tensor, np.ndarray]:
    with np.load(npz_path) as data:
        windows = data["input"].astype(np.float32, copy=False)
        coords_by_window = data["coords"].astype(np.float32, copy=False)
    if len(valid_frames) != windows.shape[0]:
        raise ValueError(f"valid-frame manifest/window count mismatch for {npz_path}")
    if coords_by_window.ndim != 3 or coords_by_window.shape[:2] != windows.shape[:2] or coords_by_window.shape[2] != 3:
        raise ValueError(f"unexpected coordinate golden shape: {coords_by_window.shape}")
    if any(count < 0 or count > windows.shape[1] for count in valid_frames):
        raise ValueError(f"invalid valid-frame count for {npz_path}")
    expected_coords = np.concatenate([coords_by_window[i, :count] for i, count in enumerate(valid_frames)], axis=0)
    if sum(valid_frames) != expected_coords.shape[0]:
        raise ValueError(f"valid-frame manifest/coordinate count mismatch for {npz_path}")
    frames = np.concatenate([windows[i, :count] for i, count in enumerate(valid_frames)], axis=0)
    if frames.ndim != 5 or frames.shape[1:] != (2, 5, 4, 8):
        raise ValueError(f"unexpected exported input shape: {frames.shape}")
    # B0 is frozen PHAT-only. Reassert the zero LMS plane at the benchmark edge.
    frames = frames.copy()
    frames[:, 1] = 0.0
    nchw = np.ascontiguousarray(frames.transpose(1, 0, 2, 3, 4)[None])
    return torch.from_numpy(nchw), expected_coords


def make_pl_input(npz_path: Path, valid_frames: list[int]) -> tuple[torch.Tensor, np.ndarray]:
    tensors = []
    with np.load(npz_path) as data:
        for key in ("pool_r1", "maba_output"):
            windows = data[key].astype(np.float32, copy=False)
            if windows.shape != (len(valid_frames), 6, 8, 6, 5, 2, 4):
                raise ValueError(f"unexpected {key} shape for {npz_path}: {windows.shape}")
            frames = np.concatenate([windows[i, :count] for i, count in enumerate(valid_frames)], axis=0)
            tensors.append(np.ascontiguousarray(frames[None]))
    return torch.from_numpy(tensors[0]), tensors[1][0]


def forward_pl(model, features):
    for block in model.fusion_blocks:
        features = block(features)
    return model.feature_refiner(model.final_block(features))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=HERE / "artifacts/data_b0_full_chain/locata_task135_recording1_227")
    parser.add_argument("--manifest", type=Path, help="defaults to the manifest under --data-root")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--boundary", choices=BOUNDARIES, default="full")
    parser.add_argument("--require-gtx1650", action="store_true",
                        help="reject other device names, including GTX 1650 Ti/SUPER")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this benchmark requires the GPU baseline.")
    if args.warmup < 0 or args.repeats < 1:
        raise SystemExit("warmup must be >= 0 and repeats must be >= 1")
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device)
    if args.require_gtx1650 and not re.fullmatch(r"(?:NVIDIA )?GeForce GTX 1650", device_name):
        raise SystemExit(f"GTX 1650 required; found {device_name}.")
    manifest_path = args.manifest or args.data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    workload = [(int(row["task"]), [int(n) for n in row["valid_frames_by_window"]])
                for row in manifest["records"]]
    expected_workload = [(1, [6] * 3 + [4]), (3, [6] * 17 + [1]), (5, [6] * 17)]
    if workload != expected_workload or manifest["total_frames"] != 227 or manifest["total_windows"] != 39:
        raise SystemExit("Expected the frozen LOCATA task 1/3/5 workload with 227 frames and 39 windows.")
    checkpoint_path = args.checkpoint or Path(manifest["checkpoint"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != manifest["checkpoint_sha256"] or checkpoint_hash != CHECKPOINT_SHA256:
        raise SystemExit("Checkpoint hash does not match the frozen input manifest.")

    model, _, _ = load_model(checkpoint_path, ROOT)
    model = model.to(device).eval()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    records = []
    cases = []
    for task, valid_frames in workload:
        name = f"task{task}_recording1"
        npz_path = args.data_root / "recordings" / f"{name}_benchmark2.npz"
        loader = make_pl_input if args.boundary == "pl" else make_record_input
        input_cpu, expected = loader(npz_path, valid_frames)

        @torch.inference_mode()
        def transfer_infer_transfer(input_cpu: torch.Tensor = input_cpu) -> np.ndarray:
            input_gpu = input_cpu.to(device, non_blocking=False)
            output_gpu = forward_pl(model, input_gpu) if args.boundary == "pl" else model(input_gpu)
            output_cpu = output_gpu.to("cpu")
            torch.cuda.synchronize(device)
            return output_cpu.numpy()[0]

        for _ in range(args.warmup):
            transfer_infer_transfer()
        cases.append(
            {
                "task": task,
                "recording": name,
                "valid_frames": valid_frames,
                "input_cpu": input_cpu,
                "expected": expected,
                "npz_path": npz_path,
                "infer": transfer_infer_transfer,
                "samples_ms": [],
                "output": None,
            }
        )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_before = gpu_snapshot()
    total_samples_ms = []
    for _ in range(args.repeats):
        whole_run_start = time.perf_counter()
        for case in cases:
            start = time.perf_counter()
            case["output"] = case["infer"]()
            case["samples_ms"].append((time.perf_counter() - start) * 1000.0)
        total_samples_ms.append((time.perf_counter() - whole_run_start) * 1000.0)

    for case in cases:
        output = case["output"]
        assert output is not None
        if output.shape != case["expected"].shape or not np.isfinite(output).all():
            raise SystemExit(f"{case['recording']}: invalid {args.boundary} output shape or non-finite values.")
        expected = case["expected"]
        difference = output.astype(np.float64) - expected.astype(np.float64)
        error = float(np.max(np.abs(difference)))
        tolerance = 5e-4 if args.boundary == "full" else 5e-3
        if error > tolerance:
            raise SystemExit(
                f"{case['recording']}: {args.boundary} error {error:.6g} exceeds {tolerance:g}."
            )
        records.append(
            {
                "recording": case["recording"],
                "frames": sum(case["valid_frames"]),
                "valid_frames_by_window": case["valid_frames"],
                "fixture_sha256": sha256(case["npz_path"]),
                "input_shape": list(case["input_cpu"].shape),
                "output_shape": list(output.shape),
                "input_bytes": case["input_cpu"].numel() * case["input_cpu"].element_size(),
                "output_bytes": output.nbytes,
                "repeats": args.repeats,
                "median_ms_including_h2d_inference_d2h": statistics.median(case["samples_ms"]),
                "mean_ms_including_h2d_inference_d2h": statistics.mean(case["samples_ms"]),
                "p95_ms_including_h2d_inference_d2h": float(np.percentile(case["samples_ms"], 95)),
                "samples_ms": case["samples_ms"],
                "max_abs_error_vs_golden": error,
            }
        )

    gpu_after = gpu_snapshot()
    total_medians = [row["median_ms_including_h2d_inference_d2h"] for row in records]
    report = {
        "schema": 2,
        "boundary": args.boundary,
        "manifest_sha256": sha256(manifest_path),
        "checkpoint_sha256": checkpoint_hash,
        "input_boundary": BOUNDARIES[args.boundary],
        "input_ablation_mode": manifest["input_ablation_mode"],
        "frames": manifest["total_frames"],
        "windows": manifest["total_windows"],
        "recordings": records,
        "sum_of_recording_medians_ms": float(sum(total_medians)),
        "median_full_227_frame_run_ms": statistics.median(total_samples_ms),
        "mean_full_227_frame_run_ms": statistics.mean(total_samples_ms),
        "p95_full_227_frame_run_ms": float(np.percentile(total_samples_ms, 95)),
        "full_227_frame_samples_ms": total_samples_ms,
        "device": device_name,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "timing_scope": "synchronous host-to-device input, continuous batch-1 recording forward, synchronous output to host",
        "warmup_per_recording": args.warmup,
        "gpu_snapshot_before": gpu_before,
        "gpu_snapshot_after": gpu_after,
        "note": "Run when the GPU is otherwise idle; snapshots help identify contention but do not correct for it.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
