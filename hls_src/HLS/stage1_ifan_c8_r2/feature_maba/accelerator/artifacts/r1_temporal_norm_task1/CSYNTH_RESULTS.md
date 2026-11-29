# R1 Temporal+LayerNorm-only ZU7EV CSynth

- Part: `xczu7ev-ffvc1156-2-e`; 5 ns target; OC tile 1.
- IP: ReLU/mask, causal Temporal Conv1d, LayerNorm, optional post-LayerNorm ReLU; 5 independent fixed-point temporal-history banks indexed by block.
- CSynth completed; estimated period `3.650 ns`. Worst-case latency `458,201` cycles / `2.291 ms` per window.
- Resources: `124,082 LUT`, `43,177 FF`, `151 DSP`, `198 BRAM18K`, `0 URAM`. This standalone IP consumes approximately 53.9% LUT and 31.7% BRAM of the ZU7EV part, before platform/integration overhead.
- Numerical evidence is in sibling `hls_csim.log`: 20 Task 1 block/window calls, max node error `2.23875e-4`, invalid tail output exactly zero.
- This top excludes ConvIco, MABA, platform shell and interconnect. No RTL co-simulation or board measurement has been performed.
