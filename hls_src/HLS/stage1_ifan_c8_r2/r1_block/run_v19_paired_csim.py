#!/usr/bin/env python3
"""Run paired LOCATA replay from pooled R1 features through fixed-point HLS CSim."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch

from run_thesis_supplement import MABA_FLAGS, R1_FLAGS, run_tool, sha256, snapshot

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE.parents[2]
ACCELERATOR = SOURCE / "feature_maba/accelerator"
sys.path[:0] = [str(ROOT), str(ROOT / "IFAN_Edge/scripts"), str(ACCELERATOR)]
from export_data import pack
from export_stage1_hls_golden import collect_feature_maba_weights, collect_geometry, collect_weights, load_model

CHECKPOINT = ROOT / "IFAN_Edge/model_registry/01_history/history_pre_dual_best.pt"
CHECKPOINT_SHA = "62e55c426f7139eeef96f0ae84f635d9a37cc3f05f528bb967bf73b81816a843"
INPUT_MANIFEST = ROOT / "IFAN_Edge/outputs/locata_author_protocol_20261203/input_manifest.json"
SETTINGS = Path("/mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh")
PRIMARY = ("task1_recording1_benchmark2", "task3_recording3_benchmark2", "task5_recording1_benchmark2")
SHAPE = (8, 6, 5, 2, 4)
WINDOW = 6
COORD_LIMIT = 5e-4
RMSAE_LIMIT = 0.1
ACC_LIMIT = 0.5


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def software_readout(model, features):
    logits = model.channel_readout(features)
    if model.final_pool is not None:
        logits = model.final_pool(logits)
    return model.sam(model.clean_vertices(logits.squeeze(2).max(dim=2).values))


def write_weights(model, fixtures):
    weights = collect_weights(model)
    geometry = collect_geometry(model)
    for index in range(5):
        final = index == 4
        prefix = "final" if final else "fusion"
        directory = fixtures / "r1_blocks_task1" / ("final" if final else f"fusion{index}")
        directory.mkdir(parents=True)
        params = {"conv_weight": "w", "conv_bias": "b",
                  "temporal_weight": "temporal_w", "temporal_bias": "temporal_b"}
        for name, key in params.items():
            values = weights[f"{prefix}_{key}"]
            np.asarray(values if final else values[index], dtype="<f4").tofile(directory / f"{name}.bin")
        for name in ("norm_gamma", "norm_beta"):
            np.asarray(weights[name][3 + index], dtype="<f4").tofile(directory / f"{name}.bin")
        if index == 0:
            np.asarray(geometry["reorder_r1"], dtype="<i4").tofile(directory / "reorder_r1.bin")
    packed = pack(collect_feature_maba_weights(model.feature_refiner))
    if packed.size != 864:
        raise ValueError("Unexpected MABA weight layout")
    packed.tofile(fixtures / "weights.bin")


def range_summary(array, low, high):
    return {"min": float(array.min()), "max": float(array.max()),
            "outside": int(np.count_nonzero((array < low) | (array > high)))}


def locata_errors(coords, truth):
    """Match the legacy FP32 cart2sph and double-precision LOCATA scoring."""
    xyz = np.asarray(coords, dtype=np.float32)
    radius = np.sqrt(np.sum(xyz * xyz, axis=-1))
    theta = np.arccos(np.clip(xyz[:, 2] / (radius + np.float32(1e-12)), -1, 1)).astype(np.float64)
    phi = np.arctan2(xyz[:, 1], xyz[:, 0]).astype(np.float64)
    truth_theta, truth_phi = np.asarray(truth, dtype=np.float64).reshape(-1, 2).T
    dot = np.cos(theta) * np.cos(truth_theta) + np.sin(theta) * np.sin(truth_theta) * np.cos(phi - truth_phi)
    return np.rad2deg(np.arccos(np.clip(dot, -0.99999, 0.99999)))


def export_record(model, entry, fixtures, smoke=False):
    path = Path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Input hash mismatch: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    raw_phat, raw_lms = data["raw_phat"], data["raw_lms"]
    fraction = data["fraction"].reshape(-1)
    inputs = torch.cat((raw_phat, raw_lms), dim=1)
    inputs = inputs * (fraction > 2 / 3).float()[None, None, :, None, None, None]
    frames = min(13, inputs.shape[2]) if smoke else inputs.shape[2]
    inputs = inputs[:, :, :frames]
    mask = inputs[0, 0].abs().reshape(frames, -1).amax(-1).numpy() > 0
    scoring_start = int(np.flatnonzero(mask)[0])
    with torch.inference_mode():
        direct, debug = model(inputs, return_debug=True)
        pooled = debug["fusion_feature"]
        value = pooled
        for block in model.fusion_blocks:
            value = block(value)
        maba_input = model.final_block(value)
        refined = model.feature_refiner(maba_input)
        direction = software_readout(model, refined)
        if not torch.equal(direct, direction):
            raise ValueError(f"Float split disagrees with full model: {entry['id']}")
    if pooled.shape != (1, frames, *SHAPE) or refined.shape != pooled.shape:
        raise ValueError(f"Unexpected R1/MABA layout: {entry['id']}")
    valid = [min(frames - start, WINDOW) for start in range(0, frames, WINDOW)]
    stem = entry["id"] + ("_smoke" if smoke else "")
    for name, tensor in (("input", pooled), ("maba_output", refined)):
        padded = np.zeros((len(valid) * WINDOW, *SHAPE), dtype="<f4")
        padded[:frames] = tensor[0].numpy()
        if not np.isfinite(padded).all():
            raise ValueError(f"Nonfinite reference: {stem}/{name}")
        padded.tofile(fixtures / f"{stem}_{name}.bin")
    np.asarray(valid, dtype="<i4").tofile(fixtures / f"{stem}_valid_frames.bin")
    np.savez(fixtures / f"{stem}_score.npz", coords=direct[0].numpy(),
             fraction=fraction[:frames].numpy(), truth=data["doa"].reshape(-1, 2)[:frames].numpy())
    conv_inputs = (pooled, *debug["fusion_head_blocks"])
    return dict(id=entry["id"], stem=stem, source_path=str(path), source_sha256=entry["sha256"],
                frames=frames, valid=valid, reset=[1] + [0] * (len(valid) - 1),
                scoring_start=scoring_start,
                float_conv_inputs=[range_summary(tensor.numpy(), -8, 8 - 2 ** -14)
                                   for tensor in conv_inputs],
                float_maba_input=range_summary(maba_input.numpy(), -64, 64 - 2 ** -13))


def read_fixed(model, record, fixtures, outputs):
    stem = record["stem"]
    actual = []
    reference = np.fromfile(fixtures / f"{stem}_maba_output.bin", dtype="<f4").reshape(-1, WINDOW, *SHAPE)
    differences = []
    output_hashes = {}
    for index, valid in enumerate(record["valid"]):
        path = outputs / f"{stem}_window{index}.bin"
        value = np.fromfile(path, dtype="<f4").reshape(WINDOW, *SHAPE)
        if not np.isfinite(value).all() or np.any(value[valid:]):
            raise ValueError(f"Nonfinite output or nonzero invalid tail: {path}")
        actual.append(value[:valid])
        differences.append(value[:valid] - reference[index, :valid])
        output_hashes[path.name] = sha256(path)
    with torch.inference_mode():
        fixed = software_readout(model, torch.from_numpy(np.concatenate(actual)[None]))[0].numpy()
    with np.load(fixtures / f"{stem}_score.npz") as scoring:
        golden = scoring["coords"]
        truth = scoring["truth"]
        fraction = scoring["fraction"]
    if not np.isfinite(fixed).all():
        raise ValueError(f"Nonfinite fixed-point readout: {stem}")
    error = fixed.astype(np.float64) - golden
    float64 = golden.astype(np.float64)
    fixed64 = fixed.astype(np.float64)
    norm = np.linalg.norm(float64, axis=1) * np.linalg.norm(fixed64, axis=1)
    defined = norm > 1e-12
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(float64[defined], fixed64[defined]), axis=1),
                                  (float64[defined] * fixed64[defined]).sum(axis=1)))
    target_errors = [locata_errors(prediction, truth) for prediction in (golden, fixed)]
    scored = np.arange(len(golden)) >= record["scoring_start"]
    active = fraction >= 2 / 3
    if active[~scored].any():
        raise ValueError(f"Scoring would exclude active input: {stem}")
    metrics = {}
    for mode, mask in (("with_silences", scored), ("without_silences", active)):
        if not mask.any():
            continue
        fp, quantized = (values[mask] for values in target_errors)
        metrics[mode] = dict(frames=int(mask.sum()),
                             fp32_rmsae_deg=float(np.sqrt(np.mean(fp ** 2))),
                             fixed_rmsae_deg=float(np.sqrt(np.mean(quantized ** 2))),
                             fp32_acc_pct=float(100 * np.mean(fp <= 10)),
                             fixed_acc_pct=float(100 * np.mean(quantized <= 10)),
                             crossed_score_frame_indices=np.flatnonzero(mask)[(fp <= 10) != (quantized <= 10)].tolist())
        metrics[mode]["delta_rmsae_deg"] = metrics[mode]["fixed_rmsae_deg"] - metrics[mode]["fp32_rmsae_deg"]
        metrics[mode]["delta_acc_pp"] = metrics[mode]["fixed_acc_pct"] - metrics[mode]["fp32_acc_pct"]
    maximum = np.unravel_index(np.abs(error).argmax(), error.shape)
    return dict(id=record["id"], stem=stem, frames=record["frames"], windows=len(actual),
                coord_max_abs=float(np.abs(error).max()), coord_max_frame=int(maximum[0]),
                coord_max_component=int(maximum[1]), coord_rmse=float(np.sqrt(np.mean(error ** 2))),
                angle_p95_deg=float(np.percentile(angles, 95)) if len(angles) else None,
                angle_max_deg=float(angles.max()) if len(angles) else None,
                undefined_angle_frames=np.flatnonzero(~defined).tolist(),
                maba_max_abs=float(np.abs(np.concatenate(differences)).max()),
                score=metrics, output_sha256=output_hashes)


def summarize(results):
    groups = {"overall": results}
    for task in (1, 3, 5):
        groups[f"task{task}"] = [row for row in results if row["id"].startswith(f"task{task}_")]
    summary = {}
    for label, rows in groups.items():
        summary[label] = {}
        for mode in ("with_silences", "without_silences"):
            scores = [row["score"][mode] for row in rows if mode in row["score"]]
            if not scores:
                continue
            keys = ("fp32_rmsae_deg", "fixed_rmsae_deg", "delta_rmsae_deg",
                    "fp32_acc_pct", "fixed_acc_pct", "delta_acc_pp")
            totals = {key: float(np.mean([score[key] for score in scores])) for key in keys}
            summary[label][mode] = dict(recordings=len(scores), frames=sum(s["frames"] for s in scores),
                                        crossings=sum(len(s["crossed_score_frame_indices"]) for s in scores),
                                        **totals)
    return summary


def run_record(binary, record, fixtures, outputs, logs):
    log_path = logs / f"{record['stem']}.log"
    with log_path.open("w") as log:
        code = subprocess.call([str(binary), str(fixtures), str(fixtures), str(outputs),
                                "--recording", record["stem"]], cwd=outputs,
                               stdout=log, stderr=subprocess.STDOUT)
    return record, code, log_path


def collect_ranges(log, expected_windows):
    sites = {}
    windows = set()
    for line in log.read_text().splitlines():
        if not line.startswith("V19_RANGE "):
            continue
        value = dict(token.split("=") for token in line.split()[1:])
        window = int(value["window"])
        windows.add(window)
        site = sites.setdefault(value["node"], dict(min=None, max=None, count=0, clipped=0,
                                                   nonfinite=0, first_clipped_window=None))
        count = int(value["count"])
        if count:
            low, high = float(value["min"]), float(value["max"])
            site["min"] = low if site["min"] is None else min(site["min"], low)
            site["max"] = high if site["max"] is None else max(site["max"], high)
        site["count"] += count
        site["clipped"] += int(value["clipped"])
        site["nonfinite"] += int(value["nonfinite"])
        if int(value["clipped"]) and site["first_clipped_window"] is None:
            site["first_clipped_window"] = window
    if windows != set(range(expected_windows)):
        raise RuntimeError(f"Incomplete range audit: {log}")
    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_SHA)
    parser.add_argument("--input-manifest", type=Path, default=INPUT_MANIFEST)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--range-audit", action="store_true",
                        help="instrument key CSim conversions on the three primary recordings")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = args.output.resolve()
    if any(ch.isspace() for ch in str(output)):
        parser.error("output path must be compatible with the HLS runner")
    output.mkdir(parents=True)
    status = {"stage": "prepare", "pid": os.getpid(), "started_unix": time.time(), "completed": []}
    status_path = output / "status.json"
    write_json(status_path, status)
    try:
        torch.set_num_threads(1)
        checkpoint_sha256 = sha256(args.checkpoint)
        if checkpoint_sha256 != args.checkpoint_sha256:
            raise ValueError("Checkpoint SHA-256 mismatch")
        model, config, loaded = load_model(args.checkpoint, ROOT, preserve_legacy_frontend=True)
        training = loaded.get("training_config", {})
        if (training.get("input_ablation_mode") != "none"
                or not config.pre_fusion_pooling or config.branch_channels != 8
                or model.config.map_refiner_position != "pre_readout" or len(model.fusion_blocks) != 4):
            raise ValueError("Expected the selected C8 dual-input pre-readout MABA checkpoint")
        checkpoint = dict(path=str(args.checkpoint.resolve()), sha256=checkpoint_sha256, epoch=loaded["epoch"],
                          compatibility=dict(strict=True, legacy_frontend_residual=config.legacy_frontend_residual,
                                             resolved_model_config=asdict(config),
                                             notes=loaded["_stage1_export_load_notes"]))
        entries = json.loads(args.input_manifest.read_text())
        by_id = {entry["id"]: entry for entry in entries}
        if len(entries) != 23 or len(by_id) != 23 or any(
                not re.fullmatch(r"task[135]_recording\d+_benchmark2", identifier) for identifier in by_id):
            raise ValueError("Unexpected LOCATA recording manifest")
        order = [*PRIMARY, *(entry["id"] for entry in entries if entry["id"] not in PRIMARY)]
        if args.range_audit:
            order = list(PRIMARY)
        fixtures, outputs, logs = (output / name for name in ("fixtures", "outputs", "logs"))
        for directory in (fixtures, outputs, logs):
            directory.mkdir()
        write_weights(model, fixtures)
        smoke = export_record(model, by_id[PRIMARY[0]], fixtures, smoke=True)
        records = [export_record(model, by_id[name], fixtures) for name in order]
        source_files = snapshot(output / "source")
        flags = R1_FLAGS + MABA_FLAGS + ["-DIFAN_SPLIT_PIPELINE=1", "-DIFAN_R1_CACHE_CONV_WEIGHT=1",
                                        "-DIFAN_TEMPORAL_OC_PAR_FACTOR=1"]
        if args.range_audit:
            flags.append("-DIFAN_V19_RANGE_AUDIT=1")
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("ICO_HLS_", "MABA_"))}
        env.update(ICO_HLS_SOURCE_DIR=str(output / "source"), ICO_HLS_PROJECT_ROOT=str(output),
                   ICO_HLS_PROJECT="v19_paired", ICO_HLS_PART="xczu7ev-ffvc1156-2-e", ICO_HLS_CLOCK="5.0",
                   ICO_HLS_MODULE="shared_split", ICO_HLS_MODE="csim",
                   ICO_HLS_TOP_OVERRIDE="ifan_shared_r1_maba_top", ICO_HLS_CPPFLAGS=" ".join(flags),
                   ICO_HLS_TEST_DATA=f"{fixtures} {fixtures} {outputs} --recording {smoke['stem']}")
        manifest = dict(checkpoint=checkpoint, input_manifest=str(args.input_manifest),
                        input_manifest_sha256=sha256(args.input_manifest),
                        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        runner_sha256=sha256(Path(__file__)), source_sha256=source_files,
                        fixture_sha256={str(path.relative_to(fixtures)): sha256(path)
                                        for path in sorted(fixtures.rglob("*")) if path.is_file()},
                        tool="Vitis HLS 2024.2", settings=str(args.settings), flags=flags,
                        environment={key: value for key, value in env.items() if key.startswith("ICO_HLS_")},
                        scoring="full inference; first nonzero gated PHAT starts scoring; activity >=2/3; recording-macro",
                        scope="HLS CSim pooled R1 to MABA feature; software frontend and readout",
                        thresholds=dict(coord_max_abs=COORD_LIMIT, overall_delta_rmsae_deg=RMSAE_LIMIT,
                                        overall_acc_drop_pp=ACC_LIMIT),
                        records=records, smoke=smoke)
        write_json(output / "manifest.json", manifest)
        status["stage"] = "smoke_csim"
        write_json(status_path, status)
        code = run_tool(args.settings, output / "source/run_hls.tcl", env, output, "smoke")
        if code:
            raise RuntimeError(f"Vitis CSim smoke gave exit code {code}")
        smoke_report = read_fixed(model, smoke, fixtures, outputs)
        if args.range_audit:
            smoke_report["range_audit"] = collect_ranges(output / "smoke.console.log", len(smoke["valid"]))
        write_json(output / "smoke.json", smoke_report)
        if smoke_report["coord_max_abs"] > COORD_LIMIT:
            raise RuntimeError("Smoke exceeded the inherited coordinate implementation check")
        binary = output / "v19_paired/sol1/csim/build/csim.exe"
        results = []
        for stage, batch in (("primary_csim", records[:3]), ("full_csim", records[3:])):
            if not batch:
                continue
            status["stage"] = stage
            write_json(status_path, status)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                handles = [pool.submit(run_record, binary, row, fixtures, outputs, logs) for row in batch]
                for handle in as_completed(handles):
                    record, code, log = handle.result()
                    if code:
                        raise RuntimeError(f"CSim failed with exit code {code}: {log}")
                    report = read_fixed(model, record, fixtures, outputs)
                    if args.range_audit:
                        report["range_audit"] = collect_ranges(log, len(record["valid"]))
                    results.append(report)
                    write_json(output / "results_partial.json", results)
                    status["completed"].append(record["id"])
                    write_json(status_path, status)
            if stage == "primary_csim":
                write_json(output / "primary.json", dict(recordings=results, macro=summarize(results)))
        results.sort(key=lambda row: order.index(row["id"]))
        macro = summarize(results)
        coord_max = max(row["coord_max_abs"] for row in results)
        accepted = coord_max <= COORD_LIMIT and all(
            scores["delta_rmsae_deg"] <= RMSAE_LIMIT and scores["delta_acc_pp"] >= -ACC_LIMIT
            for scores in macro["overall"].values())
        write_json(output / "results.json", dict(recordings=results, macro=macro, coord_max_abs=coord_max,
                                                acceptance_pass=accepted))
        status.update(stage="complete", acceptance_pass=accepted)
    except Exception as error:
        status.update(stage="failed", error=str(error))
        raise
    finally:
        status["updated_unix"] = time.time()
        write_json(status_path, status)


if __name__ == "__main__":
    main()
