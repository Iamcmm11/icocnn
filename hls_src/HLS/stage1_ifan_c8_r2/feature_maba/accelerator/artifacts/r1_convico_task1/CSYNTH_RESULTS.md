# R1 geometry ConvIco-only ZU7EV CSynth

- Part `xczu7ev-ffvc1156-2-e`, clock target 5 ns, OC tile 1.
- Standalone direct-geometry ConvIco top; includes local BRAM buffering for pole/vertex output smoothing so the AXI output is not read and rewritten in the same loop.
- HLS estimates: 81,405 LUT, 33,763 FF, 86 DSP, 84 BRAM18K; estimated period 3.650 ns; worst latency 1,864,720 cycles (9.324 ms/window).
- Task 1 CSim: 20 block/window comparisons pass, valid-frame max error `2.74226e-4`.
- These estimates omit Temporal/LayerNorm, MABA and system infrastructure. They are not placed-and-routed or board results.
