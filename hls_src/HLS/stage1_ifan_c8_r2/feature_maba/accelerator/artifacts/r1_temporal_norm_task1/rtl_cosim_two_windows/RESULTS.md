# Folded Temporal + LayerNorm IP Two-Window RTL Co-Simulation

- Tool: Vitis HLS/Vivado 2024.2, XSIM Verilog co-simulation.
- Part and clock: `xczu7ev-ffvc1156-2-e`, 5 ns.
- Scope: one `ifan_r1_temporal_norm_top` instance, fusion0 parameters, two consecutive full six-frame windows. The standalone test exercises the causal history bank across the second transaction and post-LayerNorm ReLU; it does not test the five-block scheduler, ConvIco, MABA, PS shell, or full chain.
- C testbench and C/RTL post-check passed. Window 0 max node error `9.00030e-5`; window 1 max node error `1.00136e-4`; invalid-frame outputs were zero.
- RTL co-sim report: Verilog Pass, transaction latency `820,462` and `828,228` cycles; total `1,648,690` cycles.
- Matching folded-MAC CSynth report: estimated period 3.650 ns; worst latency 823,069 cycles/window; resources 25,439 LUT, 11,243 FF, 34 DSP, 133 BRAM18K.

The HLS CSim testbench uses `IFAN_QUICK_COSIM=1` and `IFAN_TEMPORAL_FOLDED=1` to restrict the standalone unit run to one block and two windows. The original five-block/four-window unit CSim remains separately archived under `../RESULTS.md`. Complete synthesis report, XML, co-sim report, XSIM progress log, HLS log, and testbench are archived beside this file.
