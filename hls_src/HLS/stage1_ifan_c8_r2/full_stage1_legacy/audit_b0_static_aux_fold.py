"""Prove the PHAT-only zero-input branch is a time-invariant fusion offset."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "IFAN_Edge/scripts"))
from export_stage1_hls_golden import load_model

DEFAULT_CHECKPOINT = ROOT / (
    "IFAN_Edge/outputs/fusion_diagnosis_20261102_190000/train/"
    "ifan_stage3_v14_maba_pre_phat_only_s42_20261102_190133/checkpoints/best_rmsae.pt"
)
DEFAULT_INPUT = ROOT / "IFAN_Edge/outputs/stage1_features/scene_1/dual_maps.npy"
DEFAULT_OUTPUT = ROOT / "hls_src/HLS/stage1_ifan_c8_r2/full_stage1_legacy/artifacts/b0_static_aux_offset"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    input_path = args.input.resolve()
    output = args.output.resolve()

    model, _, checkpoint = load_model(checkpoint_path, ROOT)
    if checkpoint.get("training_config", {}).get("input_ablation_mode") != "phat_only":
        raise RuntimeError("Static auxiliary folding requires the frozen PHAT-only B0 checkpoint")
    torch.set_num_threads(1)
    maps = np.load(input_path).copy()
    if maps.ndim != 6 or maps.shape[:2] != (1, 2) or maps.shape[2] < args.frames:
        raise RuntimeError(f"Unexpected feature shape or frame count: {maps.shape}")
    maps[:, 1] = 0.0
    x = torch.from_numpy(np.ascontiguousarray(maps[:, :, :args.frames], dtype=np.float32))

    with torch.inference_mode():
        _, debug = model(x, return_debug=True)
        phat = debug["phat_fused"]
        auxiliary = debug["lms_fused"]
        block0 = model.fusion_blocks[0]
        pooled_phat = model.pre_fusion_pool(phat)
        pooled_full = model.pre_fusion_pool(phat + auxiliary)

        # Difference of the affine ConvIco paths removes the shared bias and is
        # the fixed spatial contribution of the zero-input LMS branch.
        conv_phat = block0.conv(pooled_phat)
        conv_full = block0.conv(pooled_full)
        contribution = conv_full - conv_phat
        time_spread = float((contribution - contribution[:, :1]).abs().max())
        offset = contribution[:, :1].contiguous()
        conv_folded = conv_phat + offset

        z = torch.relu(conv_folded)
        b, t, c, r, charts, h, w = z.shape
        z = rearrange(z, "b t c r ch h w -> (b r ch h w) c t")
        z = block0.temporal(z)
        z = rearrange(z, "(b r ch h w) c t -> b t c r ch h w",
                      b=b, r=r, ch=charts, h=h, w=w)
        z = block0.norm(z)
        if block0.apply_relu:
            z = torch.relu(z)
        first_block_error = float((z - debug["fusion_head_blocks"][0]).abs().max())

        for block in model.fusion_blocks[1:]:
            z = block(z)
        folded_logits = model.final_block(z)
        final_error = folded_logits - debug["final_head_logits"]
        final_max = float(final_error.abs().max())
        final_rmse = float(torch.sqrt(torch.mean(final_error.square())))

    if time_spread != 0.0 or first_block_error > 1e-6 or final_max > 1e-6:
        raise RuntimeError(
            f"Static fold proof failed: temporal_spread={time_spread}, "
            f"block0_error={first_block_error}, final_error={final_max}"
        )

    output.mkdir(parents=True, exist_ok=True)
    array = offset.cpu().numpy()[0, 0].astype("<f4", copy=False)
    array.tofile(output / "fusion0_static_offset.bin")
    np.save(output / "fusion0_static_offset.npy", array)
    report = {
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha(checkpoint_path),
        "feature_input": str(input_path.relative_to(ROOT)),
        "feature_input_sha256": sha(input_path),
        "frames_checked": args.frames,
        "offset_shape": list(array.shape),
        "offset_layout": "[Cout=8,R=6,charts=5,H=2,W=4]",
        "auxiliary_temporal_spread_max": time_spread,
        "fusion0_output_max_abs_after_fold": first_block_error,
        "final_logits_max_abs_after_fold": final_max,
        "final_logits_rmse_after_fold": final_rmse,
        "proof_scope": "frozen PHAT-only B0; zero LMS plane; exact FP32 PyTorch graph",
        "interpretation": "The zero-input LMS branch is not zero: its complete contribution through PoolIco and the first affine ConvIco is a fixed spatial map. Add this map before fusion0 ReLU to remove the LMS frontend/attention branch without changing B0 outputs.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
