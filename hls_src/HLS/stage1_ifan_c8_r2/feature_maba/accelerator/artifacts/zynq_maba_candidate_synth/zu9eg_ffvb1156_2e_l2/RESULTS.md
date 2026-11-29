# ZU9EG MABA-only 2-lane HLS candidate

- Part: `xczu9eg-ffvb1156-2-e`; target clock: 5 ns.
- MABA: 2 position lanes; fixed state/history/weights; activation 20/7, weights 16-bit, accumulator 40/14, variance accumulator 42/16, rsqrt input 36/12.
- HLS CSynth completed for standalone `maba_ps_pl_top`; no R1 or platform shell is included.
- CSynth resources are recorded in `maba_ps_pl_top_csynth.rpt`; candidate timing estimate 3.650 ns. This is HLS estimation, not placed/routed or board measurement.
