#!/usr/bin/env python3
"""Export full B0 stage goldens for the frozen 3-recording, 227-frame LOCATA set."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
EDGE = ROOT / "IFAN_Edge"
SCRIPTS = EDGE / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(EDGE) not in sys.path:
    sys.path.insert(0, str(EDGE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_stage3_locata import build_locata_dataset, load_config_from_checkpoint  # noqa: E402
from ifan_edge.checkpoints import load_ifan_checkpoint  # noqa: E402
from ifan_edge.eval.stage3 import build_ifan_preprocessor_from_config, select_model_inputs  # noqa: E402
from ifan_edge.training import IFANTrainingPipeline  # noqa: E402
import export_stage1_hls_golden as stage_export  # noqa: E402


DEFAULT_CHECKPOINT = ROOT / (
    "IFAN_Edge/outputs/fusion_diagnosis_20261102_190000/train/"
    "ifan_stage3_v14_maba_pre_phat_only_s42_20261102_190133/checkpoints/best_rmsae.pt"
)
DEFAULT_OUTPUT = ROOT / (
    "hls_src/HLS/stage1_ifan_c8_r2/feature_maba/accelerator/artifacts/"
    "data_b0_full_chain/locata_task135_recording1_227"
)
TASKS = (1, 3, 5)
WINDOW = 6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_numpy(value: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(value.detach().cpu().numpy().astype(np.float32, copy=False))


def save_flat_text(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(array).reshape(-1), fmt="%d" if array.dtype.kind in "iu" else "%.9e")


def windowed(array: np.ndarray, *, frame_axis: int = 0) -> tuple[np.ndarray, list[int]]:
    array = np.asarray(array)
    moved = np.moveaxis(array, frame_axis, 0)
    frames = int(moved.shape[0])
    windows = (frames + WINDOW - 1) // WINDOW
    padded_frames = windows * WINDOW
    padded = np.zeros((padded_frames,) + moved.shape[1:], dtype=moved.dtype)
    padded[:frames] = moved
    shaped = padded.reshape((windows, WINDOW) + moved.shape[1:])
    valid = [min(WINDOW, max(0, frames - index * WINDOW)) for index in range(windows)]
    return np.ascontiguousarray(shaped), valid


def temporal_layout(value: torch.Tensor) -> np.ndarray:
    # CausalConv1d sees [position=(R,chart,H,W), C, T].
    array = as_numpy(value)
    if array.ndim != 3 or array.shape[0] != 240 or array.shape[1] != 8:
        raise RuntimeError(f"Unexpected temporal Conv1d layout {array.shape}")
    tlen = array.shape[2]
    return np.ascontiguousarray(array.reshape(6, 5, 2, 4, 8, tlen).transpose(5, 4, 0, 1, 2, 3))


def main() -> None:
    global captured
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--locata-root", type=Path, default=ROOT / "datasets/LOCATA/LOCATA")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--expected-frames", type=int, default=227)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    locata_root = args.locata_root.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, int(args.torch_threads)))

    checkpoint, config = load_config_from_checkpoint(checkpoint_path, None)
    if config.input_ablation_mode != "phat_only":
        raise RuntimeError(f"Expected PHAT-only B0 checkpoint, got {config.input_ablation_mode!r}")
    config.device = args.device
    pipeline = IFANTrainingPipeline(config)
    device = pipeline.resolve_device()
    model, compatibility = load_ifan_checkpoint(checkpoint, pipeline, device)
    preprocessor = build_ifan_preprocessor_from_config(config, device)
    stage_weights = stage_export.collect_weights(model)
    geometry = stage_export.collect_geometry(model)

    parameters_dir = output_dir / "parameters"
    parameters_dir.mkdir(parents=True, exist_ok=True)
    parameter_arrays: dict[str, np.ndarray] = {**stage_weights, **geometry}
    parameter_arrays["pool_r2_to_r1_neighbors"] = geometry["pool_r2_to_r1_neighbors"]
    parameter_arrays.update(stage_export.collect_feature_maba_weights(model.feature_refiner))
    parameter_arrays.update(stage_export.collect_readout_weights(model))
    parameter_arrays["clean_vertices_mask"] = as_numpy(model.clean_vertices.mask)
    parameter_arrays["softargmax_indexes"] = as_numpy(model.sam.indexes)
    np.savez_compressed(output_dir / "parameters.npz", **parameter_arrays)
    parameter_files: dict[str, Any] = {}
    for name, value in sorted(parameter_arrays.items()):
        array = np.asarray(value)
        dtype = "<i4" if array.dtype.kind in "iu" else "<f4"
        binary = np.ascontiguousarray(array.astype(dtype, copy=False))
        path = parameters_dir / f"{name}.bin"
        binary.tofile(path)
        parameter_files[name] = {
            "file": str(path.relative_to(output_dir)),
            "shape": list(array.shape),
            "dtype": dtype,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }

    dataset, subset_root = build_locata_dataset(
        root=locata_root,
        subset="eval",
        array="benchmark2",
        fs=config.fs,
        k=config.k,
        step=config.step,
        tasks=TASKS,
        recording_filter={"recording1"},
    )
    wanted = {1, 3, 5}
    selected: list[tuple[int, int, str]] = []
    for index, directory in enumerate(dataset.directories):
        path = Path(directory)
        task = int(path.parents[1].name.replace("task", ""))
        recording = path.parent.name
        array_name = path.name
        if task in wanted and recording == "recording1" and array_name == "benchmark2":
            selected.append((task, index, str(path)))
    selected.sort()
    if [row[0] for row in selected] != [1, 3, 5]:
        raise RuntimeError(f"Expected task1/3/5 recording1 benchmark2, found {selected}")

    handles = []
    for block_index, block in enumerate(model.fusion_blocks):
        handles.append(block.conv.register_forward_hook(
            lambda _module, _inputs, output, key=f"fusion{block_index}_conv": captured.__setitem__(key, output.detach().cpu().clone())
        ))
        handles.append(block.temporal.register_forward_hook(
            lambda _module, _inputs, output, key=f"fusion{block_index}_temporal": captured.__setitem__(key, output.detach().cpu().clone())
        ))
        handles.append(block.norm.register_forward_hook(
            lambda _module, _inputs, output, key=f"fusion{block_index}_norm": captured.__setitem__(key, output.detach().cpu().clone())
        ))
    for key, module in (
        ("final_conv", model.final_block.conv),
        ("final_temporal", model.final_block.temporal),
        ("final_norm", model.final_block.norm),
    ):
        handles.append(module.register_forward_hook(
            lambda _module, _inputs, output, name=key: captured.__setitem__(name, output.detach().cpu().clone())
        ))

    records: list[dict[str, Any]] = []
    total_frames = 0
    for task, index, directory in selected:
        mic_batch, scene_batch = dataset.get_batch(index, index + 1)
        with torch.inference_mode():
            maps, _ = preprocessor.data_transformation(mic_batch, scene_batch)
            inputs = select_model_inputs(maps, pipeline.model_config, config.input_ablation_mode)
            captured = {}
            coords, debug = model(inputs, return_debug=True)

        frames = int(inputs.shape[2])
        total_frames += frames
        if tuple(inputs.shape[1:]) != (2, frames, 5, 4, 8):
            raise RuntimeError(f"Unexpected model input shape {tuple(inputs.shape)}")
        if not isinstance(debug.get("fusion_head_blocks"), list) or len(debug["fusion_head_blocks"]) != 4:
            raise RuntimeError("B0 debug output does not contain all four fusion block outputs")

        nodes: dict[str, np.ndarray] = {
            "input": as_numpy(inputs[0].permute(1, 0, 2, 3, 4)),
            "frontend_r2": as_numpy(debug["post_second_fusion"][0]),
            "pool_r1": as_numpy(debug["fusion_feature"][0]),
            "maba_input": as_numpy(debug["final_head_logits"][0]),
            "maba_output": as_numpy(debug["pre_readout_refined_logits"][0]),
            "readout_logits": as_numpy(debug["channel_readout_logits"][0]),
            "region_max_logits": as_numpy(debug["channel_readout_logits"][0].squeeze(1).max(dim=1).values),
            "softargmax_input": as_numpy(debug["softargmax_input"][0]),
            "coords": as_numpy(coords[0]),
        }
        block_inputs = [debug["fusion_feature"][0]] + [value[0] for value in debug["fusion_head_blocks"]]
        for block_index in range(4):
            prefix = f"fusion{block_index}"
            nodes[f"{prefix}_input"] = as_numpy(block_inputs[block_index])
            nodes[f"{prefix}_conv"] = as_numpy(captured[f"{prefix}_conv"][0])
            nodes[f"{prefix}_temporal"] = temporal_layout(captured[f"{prefix}_temporal"])
            nodes[f"{prefix}_norm"] = as_numpy(captured[f"{prefix}_norm"][0])
            nodes[f"{prefix}_output"] = as_numpy(debug["fusion_head_blocks"][block_index][0])
        nodes["final_input"] = as_numpy(block_inputs[4])
        nodes["final_conv"] = as_numpy(captured["final_conv"][0])
        nodes["final_temporal"] = temporal_layout(captured["final_temporal"])
        nodes["final_norm"] = as_numpy(captured["final_norm"][0])
        nodes["final_output"] = as_numpy(debug["final_head_logits"][0])

        expected_layouts = {
            "input": (frames, 2, 5, 4, 8),
            "frontend_r2": (frames, 8, 6, 5, 4, 8),
            "pool_r1": (frames, 8, 6, 5, 2, 4),
            "maba_input": (frames, 8, 6, 5, 2, 4),
            "maba_output": (frames, 8, 6, 5, 2, 4),
            "coords": (frames, 3),
        }
        for name, shape in expected_layouts.items():
            if tuple(nodes[name].shape) != shape:
                raise RuntimeError(f"{name} shape mismatch: {nodes[name].shape} != {shape}")

        arrays: dict[str, np.ndarray] = {}
        node_stats: dict[str, Any] = {}
        valid_frames_by_window: list[int] | None = None
        for name, value in nodes.items():
            if not np.isfinite(value).all():
                raise RuntimeError(f"Non-finite value in task{task}/{name}")
            packed, valid = windowed(value)
            if valid_frames_by_window is None:
                valid_frames_by_window = valid
            elif valid != valid_frames_by_window:
                raise RuntimeError("Inconsistent valid-frame window packing")
            arrays[name] = packed
            node_stats[name] = {
                "shape": list(value.shape),
                "windowed_shape": list(packed.shape),
                "max_abs": float(np.max(np.abs(value))) if value.size else 0.0,
                "finite": True,
            }

        record_name = f"task{task}_recording1_benchmark2"
        record_dir = output_dir / "recordings"
        record_dir.mkdir(parents=True, exist_ok=True)
        record_file = record_dir / f"{record_name}.npz"
        np.savez_compressed(record_file, **arrays)
        if task == 1:
            smoke_dir = output_dir / "frontend_smoke_task1_window0"
            window_input = arrays["input"][0].transpose(1, 0, 2, 3, 4)
            save_flat_text(smoke_dir / "stage1_input.txt", window_input)
            save_flat_text(smoke_dir / "frontend_r2.txt", arrays["frontend_r2"][0])
            weights_dir = smoke_dir / "weights"
            geometry_dir = smoke_dir / "geometry"
            for name in (
                "phat_stem_w", "phat_stem_b", "lms_stem_w", "lms_stem_b",
                "phat_res_w", "phat_res_b", "lms_res_w", "lms_res_b",
                "attn_w", "attn_b", "norm_gamma", "norm_beta",
            ):
                save_flat_text(weights_dir / f"{name}.txt", stage_weights[name])
            for name in (
                "reorder_r2_stem", "reorder_r2_main", "kernel_idx_stem", "kernel_idx_main",
            ):
                save_flat_text(geometry_dir / f"{name}.txt", geometry[name].astype(np.int32))
            (smoke_dir / "README.txt").write_text(
                "Single-window C8 PHAT-only frontend native/HLS fixture. Input order is [C,T,charts,H,W]; "
                "reference output is [T,C,R,charts,H,W].\n",
                encoding="utf-8",
            )
            pool_dir = output_dir / "pool_smoke_task1_window0"
            pool_dir.mkdir(parents=True, exist_ok=True)
            np.ascontiguousarray(arrays["frontend_r2"][0].astype("<f4", copy=False)).tofile(pool_dir / "input.bin")
            np.ascontiguousarray(geometry["reorder_r2_main"].astype("<i4", copy=False)).tofile(pool_dir / "reorder.bin")
            np.ascontiguousarray(arrays["pool_r1"][0].astype("<f4", copy=False)).tofile(pool_dir / "expected.bin")
            r1_fixture_root = output_dir / "r1_blocks_task1"
            for block_index in range(5):
                block_name = f"fusion{block_index}" if block_index < 4 else "final"
                block_dir = r1_fixture_root / block_name
                block_dir.mkdir(parents=True, exist_ok=True)
                prefix = block_name
                fixture_nodes = {
                    "input": arrays[f"{prefix}_input"],
                    "conv": arrays[f"{prefix}_conv"],
                    "temporal": arrays[f"{prefix}_temporal"],
                    "norm": arrays[f"{prefix}_norm"],
                    "output": arrays[f"{prefix}_output"],
                }
                for node_name, value in fixture_nodes.items():
                    np.ascontiguousarray(value.astype("<f4", copy=False)).tofile(block_dir / f"{node_name}.bin")
                if block_index < 4:
                    block_parameters = {
                        "conv_weight": stage_weights["fusion_w"][block_index],
                        "conv_bias": stage_weights["fusion_b"][block_index],
                        "temporal_weight": stage_weights["fusion_temporal_w"][block_index],
                        "temporal_bias": stage_weights["fusion_temporal_b"][block_index],
                        "norm_gamma": stage_weights["norm_gamma"][3 + block_index],
                        "norm_beta": stage_weights["norm_beta"][3 + block_index],
                    }
                else:
                    block_parameters = {
                        "conv_weight": stage_weights["final_w"],
                        "conv_bias": stage_weights["final_b"],
                        "temporal_weight": stage_weights["final_temporal_w"],
                        "temporal_bias": stage_weights["final_temporal_b"],
                        "norm_gamma": stage_weights["norm_gamma"][7],
                        "norm_beta": stage_weights["norm_beta"][7],
                    }
                for parameter_name, value in block_parameters.items():
                    np.ascontiguousarray(np.asarray(value).astype("<f4", copy=False)).tofile(
                        block_dir / f"{parameter_name}.bin"
                    )
                np.ascontiguousarray(geometry["kernel_idx_main"].astype("<i4", copy=False)).tofile(
                    block_dir / "kernel_idx_main.bin"
                )
                np.ascontiguousarray(geometry["reorder_r1"].astype("<i4", copy=False)).tofile(
                    block_dir / "reorder_r1.bin"
                )
                np.asarray(valid_frames_by_window, dtype="<i4").tofile(block_dir / "valid_frames.bin")
                (block_dir / "README.txt").write_text(
                    f"Frozen B0 {block_name} shared-R1 IP fixture. Windows are continuous within task1 recording1; "
                    "history resets only for window 0. Temporal tensor layout is [window,T,C,R,charts,H,W].\n",
                    encoding="utf-8",
                )
        records.append({
            "task": task,
            "recording": "recording1",
            "array": "benchmark2",
            "dataset_directory": directory,
            "frames": frames,
            "window_frames": WINDOW,
            "windows": len(valid_frames_by_window or []),
            "valid_frames_by_window": valid_frames_by_window,
            "file": str(record_file.relative_to(output_dir)),
            "bytes": record_file.stat().st_size,
            "sha256": sha256(record_file),
            "nodes": node_stats,
        })
        print(f"EXPORTED task={task} frames={frames} windows={len(valid_frames_by_window or [])} file={record_file}", flush=True)

    for handle in handles:
        handle.remove()
    if total_frames != args.expected_frames:
        raise RuntimeError(f"Expected {args.expected_frames} total frames, got {total_frames}")

    manifest = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "PHAT-only B0 C8 R2 pre-readout FeatureMABA",
        "hardware_boundary": "precomputed PHAT/LMS feature maps to DOA",
        "input_ablation_mode": "phat_only; LMS plane explicitly zeroed",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "locata_root": str(locata_root),
        "subset": "eval",
        "array": "benchmark2",
        "tasks": list(TASKS),
        "recording": "recording1",
        "total_frames": total_frames,
        "window_frames": WINDOW,
        "total_windows": sum(int(row["windows"]) for row in records),
        "reset_policy": "reset at the start of each LOCATA recording; retain state across its 6-frame windows",
        "precision": "PyTorch FP32 golden; no quantization",
        "export_environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "strict_checkpoint_compatibility": compatibility,
        },
        "parameters": parameter_files,
        "frontend_smoke_fixture": "frontend_smoke_task1_window0",
        "pool_smoke_fixture": "pool_smoke_task1_window0",
        "r1_block_fixture_root": "r1_blocks_task1",
        "layouts": {
            "input": "[window, T=6, channel=2, charts=5, H=4, W=8]",
            "frontend_r2": "[window, T=6, C=8, R=6, charts=5, H=4, W=8]",
            "pool_r1_and_r1_nodes": "[window, T=6, C=8, R=6, charts=5, H=2, W=4]",
            "temporal_module_output_repacked": "[window, T=6, C=8, R=6, charts=5, H=2, W=4]",
            "coords": "[window, T=6, xyz=3]",
        },
        "records": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"GOLDEN_SUMMARY records={len(records)} frames={total_frames} windows={manifest['total_windows']} manifest={manifest_path}")


if __name__ == "__main__":
    # Hooks close over this name; each recording replaces the dictionary before
    # calling the model, so no previous recording's tensors can leak into a run.
    captured: dict[str, torch.Tensor] = {}
    main()
