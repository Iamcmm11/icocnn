# ZU7EV MABA 4-lane HLS CSim

- Target context: `xczu7ev-ffvc1156-2-e`, 5 ns.
- Configuration: MABA 4 lanes; fixed state/history/weights; ACT 20/7, W 16, ACC 40/14, variance accumulator 42/16, rsqrt input 36/12.
- Result: all four 103-frame golden scenes passed; constant, near-constant and high-variance LayerNorm edge cases passed with epsilon `1e-5` retained.
- Max feature errors by scene: `1.17707e-3`, `1.10793e-3`, `1.13189e-3`, `1.13261e-3`.
- RMSE by scene: `3.14991e-4`, `3.19229e-4`, `3.24937e-4`, `3.39233e-4`.
- Double-window RTL co-simulation also passed; see `cosim/RESULTS.md`.
