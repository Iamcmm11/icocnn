# R1 folded Temporal+LayerNorm-only ZU7EV CSynth

- Part `xczu7ev-ffvc1156-2-e`, clock target 5 ns, OC tile 1.
- Datapath: ReLU/mask, causal temporal convolution with one folded MAC pipeline, LayerNorm, optional post-LayerNorm ReLU; five independent activation-format histories.
- HLS estimates: 25,439 LUT, 11,243 FF, 34 DSP, 133 BRAM18K; estimated period 3.650 ns; worst latency 823,069 cycles (4.115 ms/window).
- Task 1 CSim: 20 block/window comparisons pass; max output error `2.23875e-4`, invalid tail output exactly zero.
- Standalone estimate excludes ConvIco, MABA and platform infrastructure; no RTL co-sim or board measurement.
