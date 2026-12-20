"""Freeze and evaluate the V20 LOCATA input-gate and matched C8 controls."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from IFAN_Edge.scripts.run_locata_thesis_comparison import (
    DATA, FROZEN, HOP, MODELS, OUTPUTS, RATE, WINDOW,
    IfanRunner, digest, read_json, read_record, verify_external, write_json,
)
from IFAN_Edge.scripts.summarize_locata_thesis_comparison import angles, csv_out


ARCHIVE = OUTPUTS / "locata_thesis_comparison_20261219"
DESTINATION = OUTPUTS / "v20_locata_comparison_20261220"
C32, MABA, NEURAL = MODELS
LITE = "C8 without MABA"
NAMES = (C32, LITE, MABA, NEURAL)
GATES = ("array_webrtc", "pass")
BASELINE = ROOT / "IFAN_Edge/model_registry/01_history/history_c8_dual_best.pt"


def unit_vectors(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    length = np.linalg.norm(xyz, axis=-1)
    valid = np.isfinite(length) & (length > 1e-12)
    unit = np.full(xyz.shape, np.nan, dtype=np.float64)
    unit[valid] = xyz[valid] / length[valid, None]
    return unit, length


def model_state_hash(model):
    import hashlib

    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def load_ifan():
    from IFAN_Edge.scripts.run_v14_lms_fusion_fast_probe import load_model

    c32 = IfanRunner(C32)
    c8 = IfanRunner(MABA)
    lite, config, _ = load_model(BASELINE, "cpu")
    if lite.feature_refiner is not None or c8.model.feature_refiner is None:
        raise ValueError("Expected only the original pre-readout model to have MABA")
    front_fields = (
        "fs", "k", "step", "r", "apply_vad", "lms_order", "lms_step_size", "lms_map_normalize",
        "lms_map_mode", "lms_peak_sigma", "lms_update_mode", "lms_normalized",
        "lms_include_self_pairs", "lms_backend", "lms_block_size", "lms_fft_size",
        "srp_variant", "phat_sinc_half_width",
    )
    pretrained = torch.load(ROOT / "IFAN_Edge/model_registry/01_history/history_pre_dual_best.pt",
                            map_location="cpu", weights_only=False)
    base = torch.load(BASELINE, map_location="cpu", weights_only=False)
    if any(getattr(config, key) != pretrained["training_config"].get(key, getattr(config, key))
           for key in front_fields):
        raise ValueError("The two C8 model inputs are incompatible")
    from IFAN_Edge.ifan_edge.eval.stage3 import build_ifan_preprocessor_from_config

    lite_profile = build_ifan_preprocessor_from_config(config, torch.device("cpu")).frontend_profile()
    if lite_profile != c8.frontend_profile or c32.frontend_profile != c8.frontend_profile:
        raise ValueError("Expected the three IFAN frontends to have common settings")
    if (lite.config.branch_channels != 8 or c8.model.config.branch_channels != 8
            or len(lite.fusion_blocks) != len(c8.model.fusion_blocks)):
        raise ValueError("C8 backbone width or depth changed")
    models = {C32: c32.model, LITE: lite, MABA: c8.model}
    previous = read_json(ARCHIVE / "protocol.json")["checkpoints_sha256"]
    identities = {
        C32: {"checkpoint": previous[C32], "epoch": 80},
        LITE: {"checkpoint": digest(BASELINE), "epoch": base["epoch"]},
        MABA: {"checkpoint": previous[MABA], "epoch": pretrained["epoch"]},
    }
    for name, model in models.items():
        identities[name].update(parameters=sum(x.numel() for x in model.parameters()),
                                state_sha256=model_state_hash(model))
    if [identities[key]["parameters"] for key in models] != [500096, 31561, 32353]:
        raise ValueError("Unexpected model parameter counts")
    for name, checkpoint in ((LITE, base), (MABA, pretrained)):
        training = checkpoint["training_config"]
        identities[name]["training"] = {key: training.get(key) for key in (
            "seed", "epochs", "phase1_epochs", "ifan_init_checkpoint_path", "batch_size_phase1",
            "batch_size_phase2", "lr_phase1", "lr_phase2", "input_ablation_mode",
        )}
    return c8, models, identities


def window_rates(sample_mask):
    return np.lib.stride_tricks.sliding_window_view(sample_mask, WINDOW)[::HOP].mean(axis=-1)


def shared_features(runner, audio):
    windows, _ = runner.window(audio, None)
    vad, _ = runner.detect(audio, RATE)
    mic = torch.from_numpy(windows.astype(np.float32))[None, None]
    runner.frontend.apply_vad = False
    return runner.frontend.data_transformation(mic), window_rates(vad)


def gate_maps(maps, fractions):
    mask = torch.from_numpy((fractions > 2 / 3).astype(np.float32))
    return maps * mask[None, None, :, None, None, None]


def dev_recordings(runner):
    from acousticTrackingDataset import LocataDataset
    from IFAN_Edge.scripts.evaluate_v14_locata_predicted_vad import locata_reference_vad, original_sample_start

    dataset = LocataDataset(str(DATA.parent / "dev"), "benchmark2", RATE, tasks=(1, 3, 5), dev=True)
    dataset.directories.sort()
    for index, name in enumerate(dataset.directories):
        directory = Path(name)
        recording = "_".join(directory.parts[-3:])
        audio, scene = dataset[index]
        start, _ = original_sample_start(directory, RATE)
        _, scene = runner.window(audio, scene)
        theta, phi = np.asarray(scene.DOAw[0], dtype=np.float64).T
        target = np.column_stack((np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)))
        reference, _ = locata_reference_vad(directory, "benchmark2", RATE, start, len(audio))
        yield recording, int(directory.parts[-3][4:]), audio, target, window_rates(reference)


def measures(unit, target, mask):
    valid = mask & np.isfinite(unit).all(axis=-1)
    if not valid.any():
        return dict(frames=0, sphere_mae=None, sphere_rmsae=None, sphere_p90=None, acc10_pct=None,
                    az_mae=None, el_mae=None)
    err = angles(unit[valid], target[valid])
    sphere = err[:, 2]
    return dict(frames=len(sphere), sphere_mae=float(sphere.mean()),
                sphere_rmsae=float(np.sqrt(np.mean(sphere ** 2))), sphere_p90=float(np.quantile(sphere, .9)),
                acc10_pct=float(100 * np.mean(sphere <= 10)), az_mae=float(err[:, 0].mean()),
                el_mae=float(err[:, 1].mean()))


def choose_gate(runner, out):
    """Rank the two predeclared array-only rules before opening any eval audio."""
    rows = []
    for rec, task, audio, target, activity in dev_recordings(runner):
        maps, ratio = shared_features(runner, audio)
        outputs = [unit_vectors(runner.predict(x))[0] for x in (gate_maps(maps, ratio), maps)]
        mask = activity >= 2 / 3
        common = mask & np.logical_and.reduce([np.isfinite(x).all(-1) for x in outputs])
        for name, result in zip(GATES, outputs):
            rows.append(dict(recording=rec, task=task, gate=name, reference_active=int(mask.sum()),
                             valid_active=int((mask & np.isfinite(result).all(-1)).sum()),
                             **measures(result, target, common)))
    if Counter(row["task"] for row in rows if row["gate"] == GATES[0]) != {1: 3, 3: 3, 5: 3}:
        raise ValueError("Expected nine Benchmark2 development recordings")
    macro = {g: float(np.mean([r["sphere_mae"] for r in rows if r["gate"] == g and r["frames"]]))
             for g in GATES}
    selected = min(GATES, key=macro.get)
    choice = dict(split="dev", scope="Benchmark2 12ch Tasks 1,3,5", recordings=9,
                  model=MABA, criterion="minimum per-recording macro spherical MAE on common valid reference-active native windows",
                  tie_break=GATES[0], macro_sphere_mae_deg=macro, selected=selected)
    csv_out(out / "p1_dev_gate_selection.csv", rows)
    write_json(out / "gate_decision.json", choice)
    return choice


def load_eval(meta):
    item, identity, target, activity = read_record(meta)
    rec = meta["id"]
    info = read_json(ARCHIVE / "records" / f"{rec}.json")
    with np.load(ARCHIVE / "records" / f"{rec}.npz", allow_pickle=False) as stream:
        original = {key: stream[key] for key in stream.files}
    comparison = ("recording", "start_16k_sample", "duration_s", "wav_sha256", "target_sha256", "reference_vad")
    if any(identity[key] != info[key] for key in comparison):
        raise ValueError(f"Recording fingerprint mismatch: {rec}")
    if not np.array_equal(target, original["target"]) or not np.array_equal(activity, original["reference_activity"]):
        raise ValueError(f"Evaluation vectors or VAD drift: {rec}")
    expected = identity["start_16k_sample"] + original["anchors"] * HOP + WINDOW // 2
    if not np.array_equal(expected, original["target_samples_16k"]):
        raise ValueError(f"Published output centers differ: {rec}")
    return item["audio"], identity, original


def task1_diagnostic(rec, original, unit_by_gate, lengths, fractions, source, p0_rows, p0_frames):
    reference = original["reference_activity"]
    target = original["target"]
    active = reference >= 2 / 3
    anchors = np.zeros(len(active), dtype=bool)
    anchors[original["anchors"]] = True
    valid = {key: np.isfinite(unit).all(-1) for key, unit in unit_by_gate.items()}
    common = active & np.logical_and.reduce(list(valid.values()))
    input_fraction = {"array_webrtc": fractions, "pass": np.ones(len(active)), "source_oracle": source}
    for kind, unit in unit_by_gate.items():
        raw_angles = angles(unit, target)
        az = np.rad2deg(np.arctan2(unit[:, 1], unit[:, 0]))
        el = np.rad2deg(np.arcsin(np.clip(unit[:, 2], -1, 1)))
        prior_gate = False
        for j in range(len(active)):
            keep = bool(input_fraction[kind][j] > 2 / 3)
            p0_frames.append(dict(
                recording=rec, frame=j, center_s=(j*HOP+WINDOW/2)/RATE,
                gate=kind, gate_fraction=input_fraction[kind][j], input_zeroed=int(not keep),
                gate_transition=int(j > 0 and keep != prior_gate),
                reference_activity=reference[j], reference_active=int(active[j]),
                shared_time=int(anchors[j]), valid=int(valid[kind][j]), vector_norm=lengths[kind][j],
                x=unit[j, 0], y=unit[j, 1], z=unit[j, 2], az_deg=az[j], el_deg=el[j],
                sphere_error_deg=raw_angles[j, 2] if valid[kind][j] else "",
            ))
            prior_gate = keep
        p0_rows.append(dict(recording=rec, gate=kind,
                            reference_shared=int((active & anchors).sum()),
                            valid_shared=int((active & anchors & valid[kind]).sum()),
                            gate_zeroed_shared=int((active & anchors & (input_fraction[kind] <= 2/3)).sum()),
                            **measures(unit, target, common & anchors)))


def bootstrap_pair(p1_rows):
    rng = np.random.default_rng(20261220)
    table = {(row["model"], row["recording"]): row for row in p1_rows}
    output = {}
    for scope in ("overall", "Task 1", "Task 3", "Task 5"):
        groups = {}
        for task in (1, 3, 5):
            if scope not in ("overall", f"Task {task}"):
                continue
            d = [r["sphere_mae"] - table[LITE, r["recording"]]["sphere_mae"] for r in p1_rows
                 if r["model"] == MABA and r["task"] == task and r["frames"]]
            groups[task] = np.asarray(d, dtype=np.float64)
        differences = np.concatenate(list(groups.values()))
        count = len(differences)
        samples = sum(rng.choice(v, size=(20000, len(v)), replace=True).sum(axis=1) for v in groups.values()) / count
        output[scope] = dict(recordings=count, c8_maba_minus_lite_mae_deg=float(differences.mean()),
                             improved=int((differences < 0).sum()), worse=int((differences > 0).sum()),
                             paired_recording_ci95_deg=np.quantile(samples, [.025, .975]).tolist())
    return output


def evaluate_eval(runner, models, selected, manifest, out):
    p0_rows, p0_frames, p1_rows, gamf_rows, prediction_files = [], [], [], [], []
    replay_rows = []
    maximum_replay = 0.
    for meta in manifest:
        rec = meta["id"]
        task = int(rec.split("_")[0][4:])
        audio, identity, reference = load_eval(meta)
        raw, ratio = shared_features(runner, audio)
        web = gate_maps(raw, ratio)
        chosen = web if selected == "array_webrtc" else raw
        target, activity, anchors = (reference[k] for k in ("target", "reference_activity", "anchors"))
        if task == 1:
            a, a_len = unit_vectors(runner.predict(web))
            b, b_len = unit_vectors(runner.predict(raw))
            source = torch.load(meta["path"], map_location="cpu", weights_only=False)["fraction"].numpy()
            c, c_len = unit_vectors(runner.predict(gate_maps(raw, source)))
            delta = float(np.nanmax(np.abs(a - reference["c8"])))
            maximum_replay = max(maximum_replay, delta)
            # Normalizing near-zero readouts magnifies CPU rounding. Preserve
            # them in the score and audit the discrepancy separately.
            normal = a_len >= 1e-4
            if not np.allclose(a[normal], reference["c8"][normal], atol=1e-4, rtol=0, equal_nan=True):
                raise ValueError(f"Array-gated P0 diverged at a non-tiny readout: {rec}, delta={delta}")
            selected_points = anchors[activity[anchors] >= 2/3]
            replay_rows.append(dict(
                recording=rec, frames=len(a), max_unit_delta=delta,
                tiny_readouts=int((~normal).sum()), reference_tiny_shared=int((~normal[selected_points]).sum()),
                fresh_shared_mae=float(angles(a[selected_points], target[selected_points])[:,2].mean()),
                archived_shared_mae=float(angles(reference["c8"][selected_points], target[selected_points])[:,2].mean()),
            ))
            task1_diagnostic(rec, reference, {"array_webrtc": a, "pass": b, "source_oracle": c},
                             {"array_webrtc": a_len, "pass": b_len, "source_oracle": c_len},
                             ratio, source, p0_rows, p0_frames)
        xyz = {name: model(chosen).detach().numpy()[0] for name, model in models.items()}
        prediction = {name: unit_vectors(vec)[0] for name, vec in xyz.items()}
        prediction[NEURAL] = reference["neural"]
        # Within-model bypass, with the complete evaluation checkpoint frozen.
        hook = models[MABA].feature_refiner.register_forward_hook(lambda _m, inputs, _output: inputs[0])
        try:
            bypass = unit_vectors(models[MABA](chosen).detach().numpy()[0])[0]
        finally:
            hook.remove()
        ref_active = activity >= 2 / 3
        common_query = ref_active[anchors]
        views = {key: pred[anchors] if key != NEURAL else pred for key, pred in prediction.items()}
        valid = {key: np.isfinite(vec).all(-1) for key, vec in views.items()}
        joint = common_query & np.logical_and.reduce(list(valid.values()))
        for name, unit in views.items():
            p1_rows.append(dict(recording=rec, task=task, model=name,
                                native_output_count=len(prediction[name]),
                                native_valid_output_count=int(np.isfinite(prediction[name]).all(-1).sum()),
                                common_reference_active=int(common_query.sum()),
                                valid_on_reference_active=int((common_query & valid[name]).sum()),
                                **measures(unit, target[anchors], joint)))
        bypass_view = bypass[anchors]
        p1_rows.append(dict(recording=rec, task=task, model="C8 pre-MABA bypass",
                            native_output_count=len(bypass), native_valid_output_count=int(np.isfinite(bypass).all(-1).sum()),
                            common_reference_active=int(common_query.sum()),
                            valid_on_reference_active=int((common_query & np.isfinite(bypass_view).all(-1)).sum()),
                            **measures(bypass_view, target[anchors], joint)))
        if task == 1:
            for name in (C32, LITE, MABA):
                gamf_rows.append(dict(recording=rec, model=name, gate=selected,
                                      **measures(prediction[name], target, activity >= .5)))
            for name, pred in (("C8 pre-MABA historical source gate", c),
                               ("C8 pre-MABA array WebRTC", a), ("C8 pre-MABA no gate diagnostic", b)):
                gamf_rows.append(dict(recording=rec, model=name, gate="diagnostic",
                                      **measures(pred, target, activity >= .5)))
        path = out / "predictions" / f"{rec}.npz"
        np.savez_compressed(path, target=target, reference_activity=activity, anchors=anchors,
                            start_16k_sample=identity["start_16k_sample"], audio_samples=len(audio),
                            array_vad_fraction=ratio, **prediction, c8_bypass=bypass)
        prediction_files.append(dict(recording=rec, task=task, path=path.name, sha256=digest(path)))
        print(f"V20 eval {rec}: {int(joint.sum())} common active queries", flush=True)
    for name, rows in (("p0_gate_per_window", p0_frames), ("p0_per_recording", p0_rows), ("p0_array_replay", replay_rows),
                       ("p1_paired_per_recording", p1_rows), ("gamf_task1_per_recording", gamf_rows)):
        csv_out(out / f"{name}.csv", rows)
    write_json(out / "prediction_index.json", prediction_files)
    write_json(out / "p1_paired_bootstrap.json", bootstrap_pair(p1_rows))
    return maximum_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--cpu", type=int, default=6)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)
    manifest = read_json(FROZEN)
    if Counter(m["id"].split("_", 1)[0] for m in manifest) != {"task1": 13, "task3": 5, "task5": 5}:
        raise ValueError("Unexpected evaluation manifest")
    p0_first = ["task1_recording1_benchmark2", "task1_recording6_benchmark2"]
    manifest.sort(key=lambda m: p0_first.index(m["id"]) if m["id"] in p0_first else len(p0_first))
    neural = verify_external(ARCHIVE / "upstream_verified")
    if neural != read_json(ARCHIVE / "protocol.json")["checkpoints_sha256"][NEURAL]:
        raise ValueError("Changed Neural-SRP reference checkpoint")
    with torch.inference_mode():
        runner, models, profiles = load_ifan()
        protocol = dict(source_commit="0b66f885504053f97735c0b6a564365cb8d05587",
                        runner_sha256=digest(Path(__file__)), cpu=args.cpu, torch=torch.__version__,
                        window_samples=WINDOW, hop_samples=HOP, sample_rate=RATE, channels=12,
                        checkpoints={**profiles, NEURAL: {"checkpoint": neural, "parameters": 923792}},
                        input_manifest_sha256=digest(FROZEN), score_rule="reference activity >= 2/3",
                        eval_recordings=[m["id"] for m in manifest])
        write_json(out / "protocol.json", protocol)
        decision = choose_gate(runner, out)
        print("V20 gate decision:", decision, flush=True)
        replay = evaluate_eval(runner, models, decision["selected"], manifest, out)
        for name, model in models.items():
            if model_state_hash(model) != profiles[name]["state_sha256"]:
                raise ValueError(f"Evaluation modified the frozen state: {name}")
        write_json(out / "p0_p1_status.json", dict(state="verified", recordings=23,
                                                   task1_recordings=13, p0_array_replay_max_delta=replay))


if __name__ == "__main__":
    main()
