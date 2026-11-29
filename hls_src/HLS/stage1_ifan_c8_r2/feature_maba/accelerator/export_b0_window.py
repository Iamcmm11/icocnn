"""Export full-recording FeatureMABA references from the frozen PHAT-only B0 model."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CHECKPOINT = ROOT / (
    "IFAN_Edge/outputs/fusion_diagnosis_20261102_190000/train/"
    "ifan_stage3_v14_maba_pre_phat_only_s42_20261102_190133/"
    "checkpoints/best_rmsae.pt"
)
sys.path.insert(0, str(ROOT / "IFAN_Edge/scripts"))
sys.path.insert(0, str(HERE))
from export_stage1_hls_golden import dataclass_from_mapping, load_ifan_classes
from export_data import KEYS, pack


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts/data_b0_window")
    parser.add_argument("--scenes", default="1,2,3,4")
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("model_config", {})
    training = checkpoint.get("training_config", {})
    if (training.get("input_ablation_mode"), config.get("map_refiner"),
        config.get("map_refiner_position"), config.get("branch_channels")) != (
            "phat_only", "maba", "pre_readout", 8
        ):
        raise RuntimeError("Checkpoint is not the frozen PHAT-only C8 pre-readout B0")
    if config.get("map_maba", {}).get("state_dim") != 8 or config.get("map_maba", {}).get("d_model") != 16:
        raise RuntimeError("Unexpected FeatureMABA shape")
    IFANModel, IFANModelConfig, _ = load_ifan_classes(ROOT)
    resolved = dataclass_from_mapping(IFANModelConfig, config)
    model = IFANModel(resolved)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(1)
    weights = model.feature_refiner.state_dict()
    packed = pack({key: weights[key.replace("_weight", ".weight").replace("_bias", ".bias")]
                   .detach().cpu().numpy() for key in KEYS})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    packed.tofile(out / "weights.bin")
    files = {}
    cases = []
    for number in [int(part) for part in args.scenes.split(",")]:
        source = ROOT / f"IFAN_Edge/outputs/stage1_features/scene_{number}/dual_maps.npy"
        maps = np.load(source).copy()
        if maps.shape[:2] != (1, 2) or maps.shape[-3:] != (5, 4, 8):
            raise RuntimeError(f"Unexpected feature shape: {source}: {maps.shape}")
        maps[:, 1] = 0.0
        with torch.inference_mode():
            coords, debug = model(torch.from_numpy(maps), return_debug=True)
        name = f"scene{number}"
        tensors = {
            f"{name}.input.bin": debug["final_head_logits"].numpy()[0],
            f"{name}.output.bin": debug["pre_readout_refined_logits"].numpy()[0],
            f"{name}.coords.bin": coords.numpy()[0],
        }
        for filename, array in tensors.items():
            np.asarray(array, dtype="<f4").tofile(out / filename)
        frames = int(tensors[f"{name}.input.bin"].shape[0])
        cases.append(dict(name=name, frames=frames, feature_source=str(source.relative_to(ROOT)),
                          feature_sha256=digest(source)))
    for file in sorted(out.glob("*.bin")):
        files[file.name] = dict(bytes=file.stat().st_size, sha256=digest(file))
    manifest = dict(schema=1, model="PHAT-only B0 C8 pre-readout FeatureMABA",
                    checkpoint=str(checkpoint_path.relative_to(ROOT)), checkpoint_sha256=digest(checkpoint_path),
                    model_source_sha256=digest(ROOT / "IFAN_Edge/ifan_edge/models/map_maba.py"),
                    precision="FP32", layout="[T,C,R,chart,H,W]", positions=240,
                    reset_between_cases=True, weights_order=KEYS + ["folded_weight", "folded_bias"],
                    cases=cases, files=files)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(cases)} B0 scenes to {out}; checkpoint_sha256={manifest['checkpoint_sha256']}")


if __name__ == "__main__":
    main()
