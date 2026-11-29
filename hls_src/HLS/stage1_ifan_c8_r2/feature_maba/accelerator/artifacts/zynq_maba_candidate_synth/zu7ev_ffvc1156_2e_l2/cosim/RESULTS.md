# ZU7EV MABA 2-lane RTL co-simulation

- Part: `xczu7ev-ffvc1156-2-e`, target clock 5 ns.
- MABA: 2 lanes, epsilon-preserving range-guarded fixed format (ACT 20/7, W 16, ACC 40/14, variance accumulator 42/16, rsqrt input 36/12).
- Workload: scene1, two consecutive 6-frame windows; `reset=1` only on first window, state/history retained across second window.
- Result: HLS CSim passed LayerNorm constant, near-constant and high-variance edge tests. RTL co-simulation passed both windows. C post-check max feature error `9.2626e-4`, RMSE `2.8153e-4` against the test fixture threshold (`5e-3` max, `1e-3` RMSE).
- This validates standalone MABA behavior on the candidate part. It does not validate R1+MABA integrated RTL or the full 227-frame RTL design.
