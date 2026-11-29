# Zynq MPSoC MABA-only HLS candidate

- Part: `xczu7ev-ffvc1156-2-e`; target clock: 5 ns.
- MABA: 2 position lanes, fixed state/history/weights, activation 20/7, weights 16-bit, accumulator 40/14, variance accumulator 42/16 and rsqrt input 36/12.
- Top: `maba_ps_pl_top` standalone wrapper. This is not integrated R1+MABA PL resource.
- HLS CSynth completed; 0/4 golden CSim scenes were run in this target-specific job (LayerNorm epsilon edge tests ran). Numeric validation evidence is the separate VC707 and shared-chain reports.
