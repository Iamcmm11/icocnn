"""Audit the finite-window error bound of the fixed-point gated recurrence."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DEFAULT_DATA = HERE / "artifacts/data_b0_window"
STATE_STEP = 2.0 ** -12  # ap_fixed<18,6>
GATE_STEP = 2.0 ** -15  # ap_ufixed<16,1>
STATE_MIN = -32.0
STATE_MAX = 32.0 - STATE_STEP


def quantize(x, step, lower, upper):
    return np.clip(np.floor(x / step + 0.5) * step, lower, upper)


def checkpoint_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts/state_bound_b0.json")
    args = parser.parse_args()
    data = args.data.resolve()
    manifest = json.loads((data / "manifest.json").read_text())
    checkpoint = ROOT / manifest["checkpoint"]
    if checkpoint_hash(checkpoint) != manifest["checkpoint_sha256"]:
        raise RuntimeError("B0 checkpoint changed after fixture export")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    prefix = "feature_refiner."
    weight = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    torch.set_num_threads(1)
    rows = []
    for case in manifest["cases"]:
        name, frames = case["name"], case["frames"]
        x = np.fromfile(data / f"{name}.input.bin", "<f4").reshape(frames, 8, 240)
        with torch.inference_mode():
            x_t = torch.from_numpy(x).permute(2, 0, 1)
            projected = F.linear(x_t, weight["in_proj.weight"], weight["in_proj.bias"])
            convolved = F.conv1d(F.pad(projected.transpose(1, 2), (2, 0)),
                                 weight["dw_conv.weight"], weight["dw_conv.bias"],
                                 groups=16).transpose(1, 2)
            z = F.layer_norm(projected + convolved, (16,), weight["mix_norm.weight"],
                             weight["mix_norm.bias"], 1.0e-5)
            qg = F.linear(z, weight["state_proj.weight"], weight["state_proj.bias"])
        qg_np = qg.numpy().astype(np.float64)
        q, gate = qg_np[:, :, :8], qg_np[:, :, 8:]
        h_exact = np.zeros((240, 8), dtype=np.float64)
        h_fixed = np.zeros_like(h_exact)
        bound = np.zeros_like(h_exact)
        max_error = 0.0
        max_bound = 0.0
        max_candidate = float(np.max(np.abs(q)))
        max_state = 0.0
        saturation_count = 0
        for t in range(frames):
            beta = 1.0 / (1.0 + np.exp(gate[:, t]))
            beta_q = quantize(beta, GATE_STEP, 0.0, 2.0 - GATE_STEP)
            candidate_q = quantize(q[:, t], STATE_STEP, STATE_MIN, STATE_MAX)
            unrounded = h_fixed + beta_q * (candidate_q - h_fixed)
            next_fixed = quantize(unrounded, STATE_STEP, STATE_MIN, STATE_MAX)
            saturation_count += int(np.count_nonzero((q[:, t] < STATE_MIN) | (q[:, t] > STATE_MAX)))
            saturation_count += int(np.count_nonzero((unrounded < STATE_MIN) | (unrounded > STATE_MAX)))
            if saturation_count:
                raise RuntimeError(f"State or candidate saturated in {name}; the unsaturated bound does not apply")
            # Subtract the two recurrences, then apply the triangle inequality.
            bound = ((1.0 - beta) * bound + beta * np.abs(q[:, t] - candidate_q)
                     + np.abs(beta - beta_q) * np.abs(candidate_q - h_fixed)
                     + 0.5 * STATE_STEP)
            h_exact = (1.0 - beta) * h_exact + beta * q[:, t]
            h_fixed = next_fixed
            error = np.abs(h_exact - h_fixed)
            if np.any(error > bound + 1e-12):
                raise RuntimeError(f"Recurrence bound violated in {name} frame {t}")
            max_error = max(max_error, float(error.max()))
            max_bound = max(max_bound, float(bound.max()))
            max_state = max(max_state, float(np.max(np.abs(h_exact))))
        rows.append(dict(name=name, frames=frames, max_abs_state_error=max_error,
                         max_certified_bound=max_bound, max_abs_candidate=max_candidate,
                         max_abs_state=max_state, gate_logit_min=float(gate.min()),
                         gate_logit_max=float(gate.max()), saturation_count=saturation_count))
    result = dict(checkpoint_sha256=manifest["checkpoint_sha256"], state_format="ap_fixed<18,6,AP_RND,AP_SAT>",
                  gate_format="ap_ufixed<16,1,AP_RND,AP_SAT>", state_step=STATE_STEP,
                  gate_step=GATE_STEP, scope="isolated gated scan with exact FP32-produced q/g inputs",
                  recurrence="E_t <= (1-beta_t)E_(t-1) + beta_t|q_t-Q(q_t)| + "
                             "|beta_t-Q(beta_t)||Q(q_t)-hhat_(t-1)| + half_state_lsb",
                  cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(f"{row['name']}: state error {row['max_abs_state_error']:.7g} "
              f"<= bound {row['max_certified_bound']:.7g}; saturation={row['saturation_count']}")


if __name__ == "__main__":
    main()
