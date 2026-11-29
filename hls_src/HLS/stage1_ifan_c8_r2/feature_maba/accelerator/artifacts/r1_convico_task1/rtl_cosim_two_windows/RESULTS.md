# ConvIco IP Two-Window RTL Co-Simulation

- Tool: Vitis HLS/Vivado 2024.2, XSIM Verilog co-simulation.
- Part and clock: `xczu7ev-ffvc1156-2-e`, 5 ns.
- Scope: one `ifan_r1_convico_top` instance, fusion0 weights, two consecutive full six-frame windows. This tests generated ConvIco RTL and back-to-back memory/control transactions; it does not test the five-block scheduler, Temporal/LN, MABA, PS shell, or full chain.
- C testbench and C/RTL post-check passed. Window 0 max node error `1.62601e-4`; window 1 max node error `1.48416e-4`; both below the test's `1e-3` threshold.
- RTL co-sim report: Verilog Pass, transaction latency `2,349,743` and `2,349,858` cycles; total `4,699,601` cycles.
- Matching CSynth report: 81,403 LUT, 33,763 FF, 86 DSP, 84 BRAM18K; estimated period 3.650 ns; worst latency 1,864,720 cycles/window.

The HLS CSim testbench uses `IFAN_QUICK_COSIM=1` to restrict the standalone unit run to one block and two windows. The original five-block/four-window unit CSim remains separately archived under `../RESULTS.md`. Complete synthesis report, XML, co-sim report, XSIM progress log, HLS log, and testbench are archived beside this file.
