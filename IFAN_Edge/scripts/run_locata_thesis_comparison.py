"""Compare frozen IFAN and Neural-SRP models on the same LOCATA WAVs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUTS = ROOT / "IFAN_Edge/outputs"
DATA = ROOT / "datasets/LOCATA/LOCATA/eval"
FROZEN = OUTPUTS / "locata_task3_unified_retest_20261207/input_manifest.json"
MODELS = ("F1-C32", "C8 pre-MABA", "Neural-SRP omni")
MODES = ("network", "pipeline")
LOCAL_WEIGHTS = {
    MODELS[0]: (
        OUTPUTS / "f1_c32_reference_scratch80_20261218/models/F1_C32/epoch_080.pt",
        "1dd5f0b618901ed782b5a234d58a69be11fd8f75409ab57209e30a3e105c5078",
    ),
    MODELS[1]: (
        ROOT / "IFAN_Edge/model_registry/01_history/history_pre_dual_best.pt",
        "62e55c426f7139eeef96f0ae84f635d9a37cc3f05f528bb967bf73b81816a843",
    ),
}
NEURAL_COMMIT = "0ec639f028987ca3d9d3764331f6d65ff455f9a8"
NEURAL_WEIGHT = "checkpoints/neural-srp-omni.bin"
NEURAL_BLOB = "979b68b885123ba8f58d9ce767017149604537d8"
RATE = 16000
WINDOW = 4096
HOP = 3072


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def verify_external(upstream):
    provenance = read_json(upstream / "provenance.json")
    if provenance["commit"] != NEURAL_COMMIT:
        raise ValueError("Unexpected Neural-SRP source commit")
    files = {item["path"]: item for item in provenance["files"]}
    for name, item in files.items():
        if digest(upstream / name) != item["sha256"]:
            raise ValueError(f"Neural-SRP input changed: {name}")
    if files[NEURAL_WEIGHT]["blob"] != NEURAL_BLOB:
        raise ValueError("Expected the released omni checkpoint")
    return files[NEURAL_WEIGHT]["sha256"]


class IfanRunner:
    def __init__(self, name):
        import torch
        from acousticTrackingDataset import Windowing
        from IFAN_Edge.ifan_edge.eval.stage3 import build_ifan_preprocessor_from_config
        from IFAN_Edge.scripts.evaluate_ifan_paper_reproduction import frontend_config
        from IFAN_Edge.scripts.evaluate_v14_locata_predicted_vad import multichannel_webrtc_vad
        from IFAN_Edge.scripts.run_f1_c32_reference import load_checkpoint
        from IFAN_Edge.scripts.run_v14_lms_fusion_fast_probe import load_model

        path, expected = LOCAL_WEIGHTS[name]
        if digest(path) != expected:
            raise ValueError(f"Checkpoint changed: {path}")
        if name == MODELS[0]:
            self.model = load_checkpoint(path)
            config = frontend_config()
        else:
            self.model, config, _ = load_model(path, "cpu")
        if (config.fs, config.k, config.step, config.r, config.apply_vad,
                config.lms_normalized, config.lms_backend, config.lms_update_mode) != (
                RATE, WINDOW, HOP, 2, True, False, "frequency_block", "trajectory_tracking"):
            raise ValueError(f"Unexpected IFAN preprocessing configuration: {name}")
        self.frontend = build_ifan_preprocessor_from_config(config, torch.device("cpu"))
        self.window = Windowing(WINDOW, HOP, window=np.hanning)
        self.detect = multichannel_webrtc_vad
        self.pool = 1
        self.width = WINDOW
        self.hop = HOP
        self.frontend_profile = self.frontend.frontend_profile()

    def features(self, item):
        import torch

        waveform = item["audio"]
        windows, _ = self.window(waveform, None)
        vad, _ = self.detect(waveform, RATE)
        vad_windows = np.lib.stride_tricks.sliding_window_view(vad, WINDOW)[::HOP]
        mic = torch.from_numpy(windows.astype(np.float32))[None, None]
        return self.frontend.data_transformation(mic, vad_batch=vad_windows[None])

    def predict(self, features):
        return self.model(features).detach().numpy()[0]


class NeuralRunner:
    def __init__(self, upstream, dependencies):
        import torch

        sys.path[:0] = [str(upstream), str(dependencies)]
        from datasets.array_setup import ARRAY_SETUPS
        from models.neural_srp import NeuralSrp, NeuralSrpFeatureExtractor

        params = read_json(upstream / "params.json")
        params.update(win_size=WINDOW, hop_rate=HOP / WINDOW)
        self.width, self.hop = WINDOW, HOP
        # The released OneSourceTracker extracts array_setup.mic_pos, which is
        # in array coordinates. The other scene field, mic_pos, is room-relative.
        self.positions = torch.from_numpy(ARRAY_SETUPS["benchmark2"]["mic_pos"].astype(np.float32))[None]
        self.frontend = NeuralSrpFeatureExtractor(params).eval()
        self.model = NeuralSrp(params["nb_gcc_bins"], params["neural_srp"], n_max_dataset_sources=1)
        state = torch.load(upstream / NEURAL_WEIGHT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.pool = int(np.prod(params["neural_srp"]["t_pool_size"]))
        self.frontend_profile = {
            "method": "official GCC-PHAT",
            "pair_sampling": params["mic_pair_sampling_mode"],
            "metadata": params["neural_srp"]["metadata_type"],
            "metadata_coordinates": "array local, as in OneSourceTracker.extract_features",
            "time_pool": params["neural_srp"]["t_pool_size"],
        }
        if self.pool != 5:
            raise ValueError(f"Unexpected Neural-SRP temporal pool: {self.pool}")

    def features(self, item):
        import torch

        inputs = {
            "signal": torch.from_numpy(item["audio"].astype(np.float32))[None],
            "mic_pos": self.positions,
        }
        values = self.frontend(inputs)
        if values["signal"].shape[1] != 66:
            raise ValueError(f"Expected all 66 microphone pairs: {values['signal'].shape}")
        return values

    def predict(self, features):
        return self.model(features)["doa_cart"].detach().numpy()[0]


def peak_kib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def worker(pipe, name, mode, upstream, dependencies):
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        runner = NeuralRunner(upstream, dependencies) if name == MODELS[2] else IfanRunner(name)
        pipe.send({
            "parameters": sum(p.numel() for p in runner.model.parameters() if p.requires_grad),
            "window_samples": runner.width,
            "input_hop_samples": runner.hop,
            "temporal_stride": runner.pool,
            "frontend": runner.frontend_profile,
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "affinity": sorted(os.sched_getaffinity(0)),
        })
        item = features = None
        with torch.inference_mode():
            while True:
                command, argument = pipe.recv()
                if command == "close":
                    return
                if command == "prepare":
                    item = argument
                    features = None
                    if mode == "network":
                        features = runner.features(item)
                    pipe.send(None)
                    continue
                if command != "time":
                    raise ValueError(f"Unknown worker command {command}")
                start = time.perf_counter_ns()
                if mode == "pipeline":
                    features = runner.features(item)
                ready = time.perf_counter_ns()
                prediction = runner.predict(features)
                # Materialize unit directions inside the measured scope. Invalid
                # predictions are stored as NaN and counted in output coverage.
                norm = np.linalg.norm(prediction.astype(np.float64), axis=-1)
                valid = np.isfinite(norm) & (norm > 1e-12)
                xyz = np.full(prediction.shape, np.nan, dtype=np.float64)
                xyz[valid] = prediction[valid] / norm[valid, None]
                done = time.perf_counter_ns()
                if mode == "pipeline":
                    features = None
                pipe.send((ready - start, done - ready, done - start,
                           peak_kib(), xyz if argument else None))
    except (BrokenPipeError, EOFError):
        return
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        pipe.close()


def receive(pipe):
    if not pipe.poll(600):
        raise TimeoutError("CPU worker did not reply within 600 seconds")
    value = pipe.recv()
    if isinstance(value, dict) and "error" in value:
        raise RuntimeError(value["error"])
    return value


def read_record(meta):
    import scipy.signal
    import soundfile as sf
    import torch
    from IFAN_Edge.scripts.evaluate_v14_locata_predicted_vad import locata_reference_vad

    rec = meta["id"]
    task, recording, array = rec.split("_")
    directory = DATA / task / recording / array
    wav = directory / f"audio_array_{array}.wav"
    signal, fs = sf.read(wav, always_2d=True)
    if signal.shape[1] != 12 or fs != 48000:
        raise ValueError(f"Unexpected waveform geometry: {rec}, {signal.shape}, {fs}")
    waveform = scipy.signal.decimate(signal, fs // RATE, axis=0)
    start = int(np.argmax(waveform[:, 0] > waveform[:, 0].max() * .15))
    waveform = np.ascontiguousarray(waveform[start:])
    if digest(Path(meta["path"])) != meta["sha256"]:
        raise ValueError(f"Changed frozen target: {rec}")
    data = torch.load(meta["path"], map_location="cpu", weights_only=False)
    doa = data["doa"].numpy().reshape(-1, 2).astype(np.float64)
    starts = np.arange(len(doa)) * HOP
    expected = (len(waveform) - WINDOW) // HOP + 1
    if len(doa) != expected or not np.allclose(data["time"].numpy(), starts / RATE, atol=1e-6, rtol=0):
        raise ValueError(f"Crop/window mismatch against the frozen reference: {rec}")
    reference, reference_meta = locata_reference_vad(directory, array, RATE, start, len(waveform))
    activity = np.lib.stride_tricks.sliding_window_view(reference, WINDOW)[::HOP].mean(axis=-1)
    target = np.column_stack((np.sin(doa[:, 0]) * np.cos(doa[:, 1]),
                              np.sin(doa[:, 0]) * np.sin(doa[:, 1]),
                              np.cos(doa[:, 0])))
    return (
        dict(audio=waveform),
        dict(recording=rec, task=int(task[4:]), start_16k_sample=start,
             duration_s=len(waveform) / RATE, wav_sha256=digest(wav),
             target_sha256=meta["sha256"], reference_vad=reference_meta),
        target, activity,
    )


def reuse_results(previous, rec, identity, target, activity, repeats):
    stem = previous / "records" / rec
    if not (stem.with_suffix(".json").is_file() and stem.with_suffix(".npz").is_file()):
        return [], {}
    info = read_json(stem.with_suffix(".json"))
    if any(info[key] != identity[key] for key in identity):
        raise ValueError(f"Recovery input differs: {rec}")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as prior:
        if not np.array_equal(prior["target"], target) or not np.array_equal(prior["reference_activity"], activity):
            raise ValueError(f"Recovery targets differ: {rec}")
        predictions = {MODELS[0]: prior["c32"], MODELS[1]: prior["c8"]}
    samples = [dict(row, timing_phase="retained_ifan") for row in info["timings"] if row["model"] in predictions]
    if Counter((r["model"], r["mode"]) for r in samples) != {
        (name, mode): repeats for name in MODELS[:2] for mode in MODES
    }:
        raise ValueError(f"Incomplete retained measurements: {rec}")
    return samples, predictions


def run_record(workers, meta, ordinal, warmups, repeats, out, previous):
    rec = meta["id"]
    item, identity, target, activity = read_record(meta)
    timings, xyz = reuse_results(previous, rec, identity, target, activity, repeats) if previous else ([], {})
    run_names = tuple(name for name in MODELS if name not in xyz)
    phase = "neural_retest" if xyz else "three_model"
    predictions = {}
    for mode in MODES:
        pipes = {name: workers[name, mode][0] for name in run_names}
        for pipe in pipes.values():
            pipe.send(("prepare", item))
            receive(pipe)
        for repeat in range(warmups + repeats):
            first = (ordinal + repeat) % len(run_names)
            order = run_names[first:] + run_names[:first]
            for name in order:
                pipe = pipes[name]
                pipe.send(("time", repeat == warmups))
                frontend, network, total, rss, prediction = receive(pipe)
                if repeat >= warmups:
                    timings.append(dict(model=name, mode=mode, repeat=repeat - warmups + 1,
                                        order=order.index(name) + 1, frontend_ns=frontend,
                                        network_ns=network, total_ns=total, peak_rss_kib=rss,
                                        timing_phase=phase))
                if prediction is not None:
                    predictions[name, mode] = prediction
            if ordinal == 0:
                print(f"{rec} {mode} pass {repeat + 1}/{warmups + repeats}", flush=True)
    for name in run_names:
        network = predictions[name, "network"]
        pipeline = predictions[name, "pipeline"]
        if not np.allclose(network, pipeline, atol=1e-6, rtol=0, equal_nan=True):
            raise ValueError(f"Network and pipeline directions differ: {rec} {name}")
        xyz[name] = pipeline
    native_windows = (len(item["audio"]) - WINDOW) // HOP
    neural_length = native_windows // 5
    if any(xyz[name].shape != (len(target), 3) for name in MODELS[:2]):
        raise ValueError(f"IFAN frame counts changed: {rec}")
    if xyz[MODELS[2]].shape != (neural_length, 3):
        raise ValueError(f"Neural-SRP frame count differs from width/stride/pool at {rec}")
    anchors = np.arange(neural_length) * 5 + 2
    target_samples = identity["start_16k_sample"] + anchors * HOP + WINDOW // 2
    temp = out / "records" / f"{rec}.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, anchors=anchors, target_samples_16k=target_samples,
                            target=target, reference_activity=activity,
                            c32=xyz[MODELS[0]], c8=xyz[MODELS[1]], neural=xyz[MODELS[2]])
    temp.replace(temp.with_suffix(".npz"))
    write_json(temp.with_suffix(".json"), {
        **identity, "timings": timings, "reference_frames": len(target),
        "neural_native_frames": neural_length, "shared_active_queries": int((activity[anchors] >= 2 / 3).sum()),
        "output_frames": {name: len(directions) for name, directions in xyz.items()},
    })
    print(f"{ordinal + 1:02d} {rec}: raw={len(target)}, pooled={neural_length}, "
          f"active={int((activity[anchors] >= 2 / 3).sum())}, {phase}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse-ifan", type=Path, help="Keep completed IFAN pairs from the first timing pass")
    args = parser.parse_args()
    out, upstream, dependencies = (p.resolve() for p in (args.output, args.upstream, args.dependencies))
    (out / "records").mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {args.cpu})
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    neural_sha = verify_external(upstream)
    manifest = read_json(FROZEN)
    if Counter(row["id"].split("_")[0] for row in manifest) != {"task1": 13, "task3": 5, "task5": 5}:
        raise ValueError("Unexpected LOCATA manifest")
    if args.smoke:
        manifest = [row for row in manifest if row["id"] == "task3_recording1_benchmark2"]
    warmups, repeats = (0, 1) if args.smoke else (2, 5)
    previous = args.reuse_ifan.resolve() if args.reuse_ifan else None
    plan = {
        "runner_sha256": digest(Path(__file__)),
        "frozen_manifest_sha256": digest(FROZEN),
        "recordings": [row["id"] for row in manifest],
        "checkpoints_sha256": {**{name: value[1] for name, value in LOCAL_WEIGHTS.items()}, MODELS[2]: neural_sha},
        "neural_source_commit": NEURAL_COMMIT,
        "cpu": args.cpu,
        "cpu_name": subprocess.check_output(["lscpu"], text=True).split("Model name:")[1].splitlines()[0].strip(),
        "warmups_per_recording": warmups,
        "timed_repeats_per_recording": repeats,
        "input": "12ch LOCATA WAV, native decimation to 16kHz, common trim at first channel-1 sample above 15% of maximum",
        "time_alignment": "offline center of the middle IFAN window per published 5-window pooling group; common trim and exact hop grid",
        "reference_activity": "LOCATA array VAD, active sample fraction >= 2/3",
        "timer": "monotonic wall-clock; batch=1 whole recording; exclude file I/O, resampling, trim, model loading and evaluation",
        "retained_ifan_run": str(previous) if previous else None,
    }
    if previous:
        original = read_json(previous / "protocol.json")
        fields = ("recordings", "frozen_manifest_sha256", "checkpoints_sha256", "cpu", "cpu_name",
                  "warmups_per_recording", "timed_repeats_per_recording", "reference_activity", "timer")
        if any(plan[key] != original[key] for key in fields):
            raise ValueError("Recovery requires the original IFAN measurement conditions")
        plan["retained_ifan_protocol_sha256"] = digest(previous / "protocol.json")
    plan_path = out / "protocol.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError(f"Existing output uses a different protocol: {out}")
    write_json(plan_path, plan)
    context = mp.get_context("spawn")
    workers, identities = {}, {}
    try:
        for name in MODELS:
            for mode in MODES:
                parent, child = context.Pipe()
                process = context.Process(target=worker, args=(child, name, mode, upstream, dependencies))
                process.start()
                child.close()
                workers[name, mode] = parent, process
                details = receive(parent)
                if name in identities and identities[name] != details:
                    raise ValueError(f"Model setup differs between timing modes: {name}")
                identities[name] = details
        if previous:
            original = read_json(previous / "model_profiles.json")
            if any(identities[name] != original[name] for name in MODELS[:2]):
                raise ValueError("Recovery changed the IFAN model or CPU configuration")
        write_json(out / "model_profiles.json", identities)
        for ordinal, meta in enumerate(manifest):
            stem = out / "records" / meta["id"]
            if stem.with_suffix(".json").is_file() and stem.with_suffix(".npz").is_file():
                print(f"Using completed recording: {meta['id']}", flush=True)
                continue
            run_record(workers, meta, ordinal, warmups, repeats, out, previous)
        write_json(out / "status.json", dict(state="complete", recordings=len(manifest)))
    except Exception:
        write_json(out / "status.json", dict(state="failed", error=traceback.format_exc()))
        raise
    finally:
        for pipe, process in workers.values():
            if process.is_alive():
                try:
                    pipe.send(("close", None))
                except (BrokenPipeError, EOFError):
                    pass
            pipe.close()
        for _, process in workers.values():
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    main()
