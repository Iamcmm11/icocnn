"""Check shared R1 + fixed MABA window outputs with the frozen B0 readout."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "IFAN_Edge/scripts"))
from export_stage1_hls_golden import dataclass_from_mapping, load_ifan_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    feature_parts = []
    feature_rows = []
    for recording, valid_counts in (("task1_recording1", [6, 6, 6, 4]),
                                    ("task3_recording1", [6] * 17 + [1]),
                                    ("task5_recording1", [6] * 17)):
        task = int(recording[4])
        golden_path = args.fixtures / "recordings" / f"task{task}_recording1_benchmark2.npz"
        golden = np.load(golden_path)
        expected_feature = golden["maba_output"]
        feature_max = 0.0
        feature_squared = 0.0
        feature_count = 0
        for window, valid in enumerate(valid_counts):
            tensor = np.fromfile(args.outputs / f"{recording}_window{window}.bin", dtype="<f4")
            tensor = tensor.reshape(6, 8, 6, 5, 2, 4)
            expected_window = expected_feature[window]
            difference = tensor[:valid].astype(np.float64) - expected_window[:valid].astype(np.float64)
            feature_max = max(feature_max, float(np.max(np.abs(difference))))
            feature_squared += float(np.sum(difference * difference))
            feature_count += int(difference.size)
            if not np.isfinite(tensor).all():
                raise SystemExit(f"Non-finite MABA output in {recording} window {window}")
            feature_parts.append(tensor[:valid])
        feature_rows.append({"recording": recording, "frames": int(expected_feature.shape[0] * 6 - (6 - valid_counts[-1])),
                             "max_abs": feature_max,
                             "rmse": float(np.sqrt(feature_squared / feature_count))})
    feature = np.concatenate(feature_parts, axis=0)
    expected_parts = [np.fromfile(args.fixtures / f"task{task}_recording1_coords.bin", dtype="<f4").reshape(-1, 3)
                      for task in (1, 3, 5)]
    expected = np.concatenate(expected_parts, axis=0)

    manifest_path = HERE / "artifacts/data_b0_full_chain/locata_task135_recording1_227/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint_path = ROOT / manifest["checkpoint"]
    IFANModel, IFANModelConfig, _ = load_ifan_classes(ROOT)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dataclass_from_mapping(IFANModelConfig, checkpoint["model_config"])
    model = IFANModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(1)
    with torch.inference_mode():
        logits = model.channel_readout(torch.from_numpy(feature[None]))
        if model.final_pool is not None:
            logits = model.final_pool(logits)
        logits = logits.squeeze(2).max(dim=2).values
        logits = model.clean_vertices(logits)
        coords = model.sam(logits).numpy()[0]
    error = coords.astype(np.float64) - expected.astype(np.float64)
    dot = np.sum(coords.astype(np.float64) * expected.astype(np.float64), axis=1)
    denom = np.linalg.norm(coords, axis=1) * np.linalg.norm(expected, axis=1)
    defined = denom > 1e-12
    angles = np.degrees(np.arccos(np.clip(dot[defined] / denom[defined], -1.0, 1.0)))
    report = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "frames": int(feature.shape[0]),
        "windows": 39,
        "recordings": ["task1_recording1", "task3_recording1", "task5_recording1"],
        "maba_feature_finite": bool(np.isfinite(feature).all()),
        "maba_feature_error_by_recording": feature_rows,
        "max_abs_coord": float(np.max(np.abs(error))),
        "coord_rmse": float(np.sqrt(np.mean(error * error))),
        "max_angle_deg": float(angles.max()) if len(angles) else None,
        "undefined_direction_frames": int((~defined).sum()),
    }
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["maba_feature_finite"] or report["max_abs_coord"] > 5e-4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
