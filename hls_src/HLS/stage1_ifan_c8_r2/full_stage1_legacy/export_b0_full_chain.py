"""Export a reproducible B0 two-window full-chain C/RTL smoke bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
EXPORTER = ROOT / "IFAN_Edge/scripts/export_stage1_hls_golden.py"
ACCELERATOR = ROOT / "hls_src/HLS/stage1_ifan_c8_r2/feature_maba/accelerator"
sys.path.insert(0, str(EXPORTER.parent))
sys.path.insert(0, str(ACCELERATOR))
import export_data
import export_stage1_hls_golden as stage_export

DEFAULT_CHECKPOINT = ROOT / (
    "IFAN_Edge/outputs/fusion_diagnosis_20261102_190000/train/"
    "ifan_stage3_v14_maba_pre_phat_only_s42_20261102_190133/checkpoints/best_rmsae.pt"
)
DEFAULT_INPUT = ROOT / "IFAN_Edge/outputs/stage1_features/scene_1/dual_maps.npy"
DEFAULT_STAGE_BUNDLE = ACCELERATOR / "artifacts/data_b0_full_chain/export6"
DEFAULT_OUTPUT = ACCELERATOR / "artifacts/data_b0_full_chain/integrated12"

STAGE_WEIGHT_KEYS = [
    "phat_stem_w", "phat_stem_b", "lms_stem_w", "lms_stem_b",
    "phat_res_w", "phat_res_b", "lms_res_w", "lms_res_b",
    "attn_w", "attn_b", "fusion_w", "fusion_b",
    "fusion_temporal_w", "fusion_temporal_b", "final_w", "final_b",
    "final_temporal_w", "final_temporal_b", "norm_gamma", "norm_beta",
]
GEOMETRY_KEYS = ["reorder_r2_stem", "reorder_r2_main", "reorder_r1", "kernel_idx_stem", "kernel_idx_main"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_array(path: Path, array: np.ndarray) -> None:
    np.asarray(array, dtype="<f4").tofile(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--stage-bundle", type=Path, default=DEFAULT_STAGE_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--valid-frames", type=int, default=None)
    args = parser.parse_args()
    if args.frames < 1:
        raise ValueError("frames must be positive")
    checkpoint_path = args.checkpoint.resolve()
    input_path = args.input.resolve()
    stage_bundle = args.stage_bundle.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    model, config, checkpoint = stage_export.load_model(checkpoint_path, ROOT)
    training = checkpoint.get("training_config", {})
    if training.get("input_ablation_mode") != "phat_only":
        raise RuntimeError("Expected a frozen PHAT-only B0 checkpoint")
    torch.set_num_threads(1)
    maps = np.load(input_path).copy()
    if maps.ndim != 6 or maps.shape[0:2] != (1, 2):
        raise RuntimeError(f"Expected scene feature shape [1,2,T,5,4,8], got {maps.shape}")
    valid_frames = args.frames if args.valid_frames is None else args.valid_frames
    if valid_frames < 0 or valid_frames > args.frames:
        raise ValueError("valid-frames must be between zero and frames")
    if valid_frames > maps.shape[2]:
        raise RuntimeError(f"Requested {valid_frames} valid frames from a {maps.shape[2]}-frame recording")
    maps[:, 1] = 0.0
    windowed = np.zeros((2, args.frames, 5, 4, 8), dtype=np.float32)
    windowed[:, :valid_frames] = maps[0, :, :valid_frames]
    with torch.inference_mode():
        coords, debug = model(torch.from_numpy(windowed[None]), return_debug=True)
    expected_coords = coords.detach().cpu().numpy()[0].astype(np.float32)
    expected_coords[valid_frames:] = 0.0
    write_array(output / "input.bin", windowed)
    write_array(output / "coords.bin", expected_coords)
    np.asarray([valid_frames], dtype="<i4").tofile(output / "valid_frames.bin")

    stage_weights = dict(np.load(stage_bundle / "stage1_weights.npz"))
    geometry = dict(np.load(stage_bundle / "stage1_geometry.npz"))
    maba_weights = dict(np.load(stage_bundle / "maba_weights.npz"))
    readout_weights = dict(np.load(stage_bundle / "readout_weights.npz"))
    post_tensors = dict(np.load(stage_bundle / "post_maba_tensors.npz"))
    for name in STAGE_WEIGHT_KEYS:
        if name not in stage_weights:
            raise RuntimeError(f"Missing stage weight {name}")
    for name in GEOMETRY_KEYS:
        if name not in geometry:
            raise RuntimeError(f"Missing geometry table {name}")
    if any(tuple(maps.shape[-3:]) != (5, 4, 8) for _ in [0]):
        raise RuntimeError("Unexpected PHAT feature geometry")

    np.concatenate([stage_weights[name].astype("<f4", copy=False).reshape(-1) for name in STAGE_WEIGHT_KEYS]).tofile(output / "stage1_weights.bin")
    np.concatenate([geometry[name].astype("<i4", copy=False).reshape(-1) for name in GEOMETRY_KEYS]).tofile(output / "geometry.bin")
    np.asarray(export_data.pack(maba_weights), dtype="<f4").tofile(output / "maba_weights.bin")
    post = np.concatenate([
        readout_weights["channel_readout_weight"].astype("<f4", copy=False).reshape(-1),
        readout_weights["channel_readout_bias"].astype("<f4", copy=False).reshape(-1),
        post_tensors["clean_vertices_mask"].astype("<f4", copy=False).reshape(-1),
        post_tensors["softargmax_indexes"].astype("<f4", copy=False).reshape(-1),
    ])
    post.tofile(output / "post_weights.bin")

    files = {}
    for path in sorted(output.glob("*.bin")):
        files[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    manifest = {
        "schema": 1,
        "model": "PHAT-only B0 C8 R2 pre-readout MABA",
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": digest(checkpoint_path),
        "input": str(input_path.relative_to(ROOT)),
        "input_sha256": digest(input_path),
        "frames": args.frames,
        "valid_frames": valid_frames,
        "window_frames": 6,
        "windows": (args.frames + 5) // 6,
        "input_ablation_mode": "phat_only; second feature plane explicitly zeroed",
        "precision": "FP32 backbone/readout, narrow fixed-point MABA",
        "model_config": checkpoint.get("model_config", {}),
        "stage_weight_order": STAGE_WEIGHT_KEYS,
        "geometry_order": GEOMETRY_KEYS,
        "maba_weight_order": export_data.KEYS + ["folded_weight", "folded_bias"],
        "files": files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported B0 full-chain smoke: valid_frames={valid_frames}/{args.frames}, checkpoint_sha256={manifest['checkpoint_sha256']}")
    print(f"Bundle: {output}")


if __name__ == "__main__":
    main()
