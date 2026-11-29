"""Export a small multi-window golden for the shared R1 + MABA top."""

from pathlib import Path
import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True,
                        help="locata_task135_recording1_227 export directory")
    parser.add_argument("--out", type=Path, required=True,
                        help="R1 block fixture root; Task 1 weights/layout live here")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    total_windows = 0
    for record in (1, 3, 5):
        path = args.data_root / "recordings" / f"task{record}_recording1_benchmark2.npz"
        data = np.load(path)
        pool = data["pool_r1"].astype("<f4", copy=False)
        output = data["maba_output"].astype("<f4", copy=False)
        coords = data["coords"].astype("<f4", copy=False)
        # The exported windows are padded to six frames; use the manifest's
        # recording-specific valid-frame counts for the final short window.
        manifest = json.loads((args.data_root / "manifest.json").read_text(encoding="utf-8"))
        record_meta = next(r for r in manifest["records"] if r["task"] == record)
        valid = record_meta["valid_frames_by_window"]
        stem = f"task{record}_recording1"
        pool.tofile(args.data_root / f"{stem}_input.bin")
        output.tofile(args.data_root / f"{stem}_maba_output.bin")
        valid_coords = np.concatenate([coords[w, :count] for w, count in enumerate(valid)], axis=0)
        valid_coords.astype("<f4", copy=False).tofile(args.data_root / f"{stem}_coords.bin")
        np.asarray(valid, dtype="<i4").tofile(args.data_root / f"{stem}_valid_frames.bin")
        rows.append({"task": record, "frames": int(coords.shape[0]), "windows": int(pool.shape[0]),
                     "valid_frames": valid, "stem": stem})
        total_windows += pool.shape[0]
    (args.out / "recordings.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"frames=227 windows={total_windows} recordings=3 output={args.out}")


if __name__ == "__main__":
    main()
