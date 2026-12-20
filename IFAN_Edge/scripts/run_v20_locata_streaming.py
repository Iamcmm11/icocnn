"""Replay 16 kHz LOCATA as an audio stream with exact, stateful model updates."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from IFAN_Edge.scripts.run_locata_thesis_comparison import (
    FROZEN, HOP, RATE, WINDOW, NeuralRunner, digest, read_json, write_json,
)
from IFAN_Edge.scripts.run_v20_locata_comparison import (
    ARCHIVE, DESTINATION, NAMES, NEURAL, load_eval, load_ifan, unit_vectors,
)
from IFAN_Edge.scripts.summarize_locata_thesis_comparison import angles, csv_out


class CausalConv:
    """One output position from the left-context convolution used by IFAN."""

    def __init__(self, conv):
        self.conv = conv
        self.history = (conv.kernel_size[0] - 1) * conv.dilation[0]
        self.tail = None

    def __call__(self, x):
        if x.shape[-1] != 1:
            raise ValueError("Expected a single temporal position")
        if self.tail is None:
            self.tail = x.new_zeros((*x.shape[:-1], self.history))
        combined = torch.cat((self.tail, x), dim=-1)
        self.tail = combined[..., 1:]
        conv = self.conv
        return F.conv1d(combined, conv.weight, conv.bias, dilation=conv.dilation, groups=conv.groups)


class MabaStep:
    def __init__(self, module):
        if not (module.use_gate and module.use_state and module.use_residual):
            raise ValueError("Unexpected frozen MABA configuration")
        self.module = module
        self.depthwise = CausalConv(module.dw_conv)
        self.state = None

    def __call__(self, x):
        mod = self.module
        shape = x.shape
        channel_last = x.permute(0, 1, 3, 4, 5, 6, 2)
        z = mod.in_proj(channel_last.reshape(-1, shape[2]))
        mixed = mod.mix_norm(z + self.depthwise(z[..., None])[..., 0])
        q, g = mod.state_proj(mixed).chunk(2, dim=-1)
        alpha = torch.sigmoid(g)
        if self.state is None:
            self.state = torch.zeros_like(q)
        self.state = alpha * self.state + (1 - alpha) * q
        delta = mod.out_proj(mixed + mod.state_back(self.state)).reshape(channel_last.shape)
        return (channel_last + delta).permute(0, 1, 6, 2, 3, 4, 5).contiguous()


def normalize_one(x):
    return unit_vectors(x.detach().numpy().reshape(1, 3))[0][0]


def stream_ifan(frontend, model, audio):
    """The locked pass-through rule permits each closed input window to run immediately."""
    lms = frontend.lms
    if lms.update_mode != "trajectory_tracking" or lms.lms_backend != "frequency_block":
        raise ValueError("Expected the archived trajectory LMS front end")
    count = (len(audio) - WINDOW) // HOP + 1
    window = np.hanning(WINDOW)
    weights = torch.zeros(lms.pair_i.numel(), lms.filter_len)
    rows = []
    with ExitStack() as layers:
        for block in (*model.fusion_blocks, model.final_block):
            layers.enter_context(patch.object(block.temporal, "forward", CausalConv(block.temporal.conv)))
        if model.feature_refiner is not None:
            layers.enter_context(patch.object(model.feature_refiner, "forward", MabaStep(model.feature_refiner)))
        for index in range(count):
            end = index*HOP + WINDOW
            t0 = time.perf_counter_ns()
            x = torch.from_numpy((audio[end-WINDOW:end].T * window).astype(np.float32))
            phat = frontend.phat(x[None, None, None])
            left = x[lms.pair_i, None].contiguous()
            right = x[lms.pair_j, None].contiguous()
            weights = lms._estimate_pair_filters(left, right, initial_weights=weights).reshape_as(weights)
            aux = lms._project_filters_to_maps(weights[:, None])
            if lms.normalize:
                aux = lms._normalize_maps(aux)
            features = torch.cat((phat, aux.reshape(1, 1, 1, *lms.grid_shape)), dim=1)
            xyz = normalize_one(model(features))
            rows.append((end, end-WINDOW//2, time.perf_counter_ns()-t0, xyz))
    return rows


class CenteredConvPool:
    """Buffer the one future position of a released Neural-SRP convolution."""

    def __init__(self, module):
        if module.conv.kernel_size[0] != 3 or hasattr(module, "metadata_proj"):
            raise ValueError("Unsupported released temporal convolution")
        self.module = module
        self.pool_width = module.pool.kernel_size[0]
        self.left = self.center = None
        self.pending = []

    def push(self, frame):
        if self.center is None:
            self.left, self.center = torch.zeros_like(frame), frame
            return None
        result = self.emit(frame)
        self.left, self.center = self.center, frame
        return result

    def finish(self):
        if self.center is None:
            return None
        return self.emit(torch.zeros_like(self.center))

    def emit(self, right):
        conv = self.module.conv
        features = torch.cat((self.left, self.center, right), dim=2)
        x = F.conv2d(features, conv.weight, conv.bias, padding=(0, conv.padding[1]))
        self.pending.append(self.module.activation(self.module.bn(x)))
        if len(self.pending) < self.pool_width:
            return None
        result = self.module.pool(torch.cat(self.pending, dim=2))
        self.pending.clear()
        return result


class NeuralStep:
    def __init__(self, runner):
        from datasets.mic_pos_utils import get_all_pairs, prepare_mic_pos

        self.runner = runner
        self.model = runner.model
        if (self.model.use_batch_norm_input or self.model.use_batch_norm_hidden
                or self.model.bidirectional_rnn or self.model.conv_agg_mode != "flatten"
                or self.model.metadata_fusion_mode != "late_concat" or self.model.pair_agg_mode != "sum"):
            raise ValueError("Unexpected released Neural-SRP configuration")
        self.pairs = get_all_pairs(12)
        self.pos = prepare_mic_pos(runner.positions, self.pairs[None], mode="mic_positions")[0]
        self.blocks = [CenteredConvPool(mod) for mod in self.model.conv_block_list]
        if [b.pool_width for b in self.blocks] != [5, 1, 1]:
            raise ValueError("Unexpected time pooling")
        self.hidden = None
        self.window = torch.hann_window(WINDOW)

    def direction(self, x):
        if x is None:
            return None
        net = self.model
        x = x.transpose(1, 2).contiguous().flatten(start_dim=2)
        x, self.hidden = net.gru(x, self.hidden)
        joined = torch.cat((torch.tanh(x), self.pos[:, None]), dim=2)
        x = net.fnn_pairwise(joined).sum(dim=0, keepdim=True)
        direction = net.fnn_doa(x).view(1, 1, 3, net.n_max_sources)[0, 0, :, 0]
        if net.use_activity_out:
            net.fnn_activity(x)
        return normalize_one(direction)

    def push(self, segment):
        wave = torch.from_numpy(segment.astype(np.float32)).T * self.window
        gcc = self.runner.frontend.feature_extractor(wave[None, None])
        x = gcc[0, 0, self.pairs[:, 0], self.pairs[:, 1]][:, None, None, :]
        for block in self.blocks:
            x = block.push(x)
            if x is None:
                return None
        return self.direction(x)

    def finish_stage(self, index):
        x = self.blocks[index].finish()
        for block in self.blocks[index+1:]:
            if x is None:
                break
            x = block.push(x)
        return self.direction(x)


def stream_neural(runner, audio):
    step = NeuralStep(runner)
    # Preserve the published Window helper's count. Emit tail results which use
    # its right padding only when the end of the clip is available.
    windows = (len(audio) - WINDOW) // HOP
    rows = []
    emitted = 0

    def consume(need, ns, xyz):
        nonlocal emitted
        center = -1
        if xyz is not None:
            center = (5 * emitted + 2)*HOP + WINDOW//2
            emitted += 1
        rows.append((need, center, ns, xyz))

    for i in range(windows):
        end = i*HOP + WINDOW
        t0 = time.perf_counter_ns()
        xyz = step.push(audio[end-WINDOW:end])
        consume(end, time.perf_counter_ns()-t0, xyz)
    for i in range(len(step.blocks)):
        t0 = time.perf_counter_ns()
        xyz = step.finish_stage(i)
        consume(len(audio), time.perf_counter_ns()-t0, xyz)
    if emitted != windows//5:
        raise ValueError("Incremental Neural-SRP changed its native output count")
    return rows


def neural_worker(pipe):
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        runner = NeuralRunner((ARCHIVE / "upstream_verified").resolve(), (ARCHIVE / "deps").resolve())
        with torch.inference_mode():
            while True:
                audio = pipe.recv()
                if audio is None:
                    break
                pipe.send(stream_neural(runner, audio))
    finally:
        pipe.close()


def schedule(rows):
    """Map measured service times onto sample arrivals on one serial CPU."""
    ready = 0.
    predictions, clocks = [], []
    for need, center, work, xyz in rows:
        ready = max(ready, need/RATE) + work/1e9
        if xyz is not None:
            predictions.append(xyz)
            clocks.append((center/RATE, need/RATE, ready))
    return np.asarray(predictions), np.asarray(clocks)


def angular_replay(new, previous, name, rec):
    if new.shape != previous.shape or not np.array_equal(np.isfinite(new), np.isfinite(previous)):
        raise ValueError(f"Streaming output shape or validity changed: {rec}, {name}")
    good = np.isfinite(new).all(-1)
    error = angles(new[good], previous[good])[:, 2]
    highest = float(error.max())
    if highest > .03:
        raise ValueError(f"Streaming angular parity exceeded .03 degrees: {rec}, {name}, {highest}")
    return highest


def query_record(rec, target, activity, trajectories, out_rows):
    n = len(target)
    times = (np.arange(n)*HOP + WINDOW//2)/RATE
    speech = activity >= 2/3
    fast = np.r_[False, angles(target[1:], target[:-1])[:, 2] >= 30.*HOP/RATE] & speech
    recover = np.zeros(n, dtype=bool)
    for j in range(2, n):
        if speech[j] and not speech[j-2:j].any():
            recover[j:min(j+3, n)] = speech[j:min(j+3, n)]
    view = {}
    for name, (vectors, clocks) in trajectories.items():
        valid_output = np.isfinite(vectors).all(-1)
        vectors, clocks = vectors[valid_output], clocks[valid_output]
        for label, column in (("audio_requirement", 1), ("cpu_replay", 2)):
            ix = np.searchsorted(clocks[:, column], times, side="right") - 1
            ready = ix >= 0
            age = np.full(n, np.nan)
            error = np.full(n, np.nan)
            age[ready] = 1000*(times[ready]-clocks[ix[ready], 0])
            error[ready] = angles(vectors[ix[ready]], target[ready])[:, 2]
            if np.any(age[ready] < -1e-7):
                raise ValueError("Future estimate used for a query")
            view[name,label] = (error, ready, age, clocks[0,column])
    for label in ("audio_requirement", "cpu_replay"):
        shared = np.logical_and.reduce([view[name,label][1] for name in NAMES])
        for name in NAMES:
            errors, ready, age, first = view[name,label]
            for i in range(n):
                out_rows.append(dict(
                    recording=rec, task=int(rec.split("_")[0][4:]), model=name,
                    rule=label, query_index=i, query_s=times[i], active=int(speech[i]),
                    rapid_turn=int(fast[i]), speech_recovery=int(recover[i]),
                    available=int(ready[i]), all_models_available=int(shared[i]),
                    sphere_error_deg=errors[i] if ready[i] else "", estimate_age_ms=age[i] if ready[i] else "",
                    first_available_ms=1000*first,
                ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = args.output.resolve()
    selection = read_json(out / "gate_decision.json")
    if selection["selected"] != "pass":
        raise ValueError("This one-window streaming evaluator implements the locked no-input-gate rule")
    if not args.smoke and read_json(out / "p0_p1_status.json")["state"] != "verified":
        raise ValueError("Complete frozen model scoring first")
    args_out = out / "stream_smoke" if args.smoke else out / "stream"
    args_out.mkdir(parents=True, exist_ok=True)
    manifest = [row for row in read_json(FROZEN) if row["id"].startswith(("task3_", "task5_"))]
    if args.smoke:
        manifest = manifest[:1]
    pipe, child = mp.get_context("spawn").Pipe()
    process = mp.get_context("spawn").Process(target=neural_worker, args=(child,))
    process.start()
    child.close()
    queries, timings, parity = [], [], []
    try:
        with torch.inference_mode():
            runner, models, profiles = load_ifan()
            for meta in manifest:
                rec = meta["id"]
                audio, _, old = load_eval(meta)
                with np.load(out / "predictions" / f"{rec}.npz", allow_pickle=False) as saved:
                    staged = {key: saved[key] for key in NAMES}
                traces = {name: stream_ifan(runner.frontend, model, audio) for name, model in models.items()}
                pipe.send(audio)
                if not pipe.poll(300):
                    raise TimeoutError(f"Neural-SRP streaming stalled: {rec}")
                traces[NEURAL] = pipe.recv()
                streams = {}
                for name, rows in traces.items():
                    streams[name] = schedule(rows)
                    vectors, stamps = streams[name]
                    highest = angular_replay(vectors, staged[name], name, rec)
                    parity.append(dict(recording=rec, model=name, outputs=len(vectors),
                                       max_offline_difference_deg=highest))
                    cpu_ready = 0.
                    for i,(need,center,work,direction) in enumerate(rows):
                        cpu_ready = max(cpu_ready, need/RATE) + work/1e9
                        timings.append(dict(recording=rec, model=name, event=i,
                                            emitted=int(direction is not None), wave_ready_sample=need,
                                            estimate_center_sample=center if center >= 0 else "",
                                            cpu_service_ns=work, replay_available_s=cpu_ready))
                    if name == NEURAL:
                        expected = (len(audio)-WINDOW)//HOP
                        required = (5*np.arange(len(stamps)) + 15)
                        seconds = np.where(required < expected,
                                           (required*HOP+WINDOW)/RATE, len(audio)/RATE)
                        if not np.allclose(seconds, stamps[:,1], rtol=0, atol=1e-10):
                            raise ValueError(f"Neural-SRP temporal support does not match streaming: {rec}")
                query_record(rec, old["target"], old["reference_activity"], streams, queries)
                print(f"P2 {rec}: {len(audio)/RATE:.2f}s, four verified incremental streams", flush=True)
        csv_out(args_out / "query_results.csv", queries)
        csv_out(args_out / "incremental_timings.csv", timings)
        csv_out(args_out / "offline_parity.csv", parity)
        write_json(args_out / "status.json", dict(
            state="verified", recordings=len(manifest), cpu=args.cpu, torch=torch.__version__,
            input_boundary="first sample of the cropped, pre-resampled 16 kHz array waveform",
            algorithm_clock="window closure or confirmed recording end for right padding",
            cpu_clock="serial, per-record replay of observed incremental CPU service times on 16 kHz arrivals",
            query_time="every 192 ms at the center of the corresponding reference analysis window",
            rapid_turn_deg_per_s=30, recovery="first three active queries after at least two inactive queries",
            gate_decision_sha256=digest(out / "gate_decision.json"),
        ))
    finally:
        if process.is_alive():
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
        pipe.close()
        process.join(5)
        if process.is_alive():
            process.terminate()
            process.join()


if __name__ == "__main__":
    main()
