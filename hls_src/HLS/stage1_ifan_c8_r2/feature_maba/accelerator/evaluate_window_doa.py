"""Compare window-IP output after the frozen B0 post-MABA readout."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "IFAN_Edge/scripts"))
from export_stage1_hls_golden import dataclass_from_mapping, load_ifan_classes


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "artifacts/data_b0_window")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    manifest = json.loads((data / "manifest.json").read_text())
    checkpoint_path = ROOT / manifest["checkpoint"]
    if digest(checkpoint_path) != manifest["checkpoint_sha256"]:
        raise RuntimeError("B0 checkpoint differs from export")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    IFANModel, IFANModelConfig, _ = load_ifan_classes(ROOT)
    config = dataclass_from_mapping(IFANModelConfig, checkpoint["model_config"])
    model = IFANModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(1)
    rows = []
    for case in manifest["cases"]:
        name, frames = case["name"], case["frames"]
        output_file = args.outputs / f"{name}.bin"
        feature = np.fromfile(output_file, "<f4").reshape(1, frames, 8, 6, 5, 2, 4)
        expected = np.fromfile(data / f"{name}.coords.bin", "<f4").reshape(frames, 3)
        with torch.inference_mode():
            logits = model.channel_readout(torch.from_numpy(feature))
            if model.final_pool is not None:
                logits = model.final_pool(logits)
            logits = logits.squeeze(2).max(dim=2).values
            logits = model.clean_vertices(logits)
            coords = model.sam(logits).numpy()[0]
        error = coords.astype(np.float64) - expected.astype(np.float64)
        actual64 = coords.astype(np.float64)
        expected64 = expected.astype(np.float64)
        numerator = np.sum(actual64 * expected64, axis=1)
        denominator = np.linalg.norm(actual64, axis=1) * np.linalg.norm(expected64, axis=1)
        defined = denominator > 1e-12
        angle = np.degrees(np.arccos(np.clip(numerator[defined] / denominator[defined], -1.0, 1.0)))
        row = dict(name=name, frames=frames, output_sha256=digest(output_file),
                   max_abs_coord=float(np.max(np.abs(error))),
                   coord_rmse=float(np.sqrt(np.mean(error * error))),
                   max_angle_deg=float(angle.max()) if len(angle) else None,
                   undefined_direction_frames=int((~defined).sum()))
        rows.append(row)
        print(f"{name}: coord max_abs={row['max_abs_coord']:.7g} "
              f"max_angle_deg={row['max_angle_deg']:.7g}")
    report = dict(checkpoint_sha256=manifest["checkpoint_sha256"],
                  scope="B0 MABA output -> original PyTorch readout -> DOA; scene features only", cases=rows)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
