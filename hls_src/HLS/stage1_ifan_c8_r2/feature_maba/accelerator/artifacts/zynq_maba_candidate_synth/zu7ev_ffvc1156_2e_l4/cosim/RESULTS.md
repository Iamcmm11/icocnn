# ZU7EV MABA 4-lane RTL co-simulation

- Part: `xczu7ev-ffvc1156-2-e`, 5 ns.
- Workload: scene1, two consecutive 6-frame windows; reset asserted only on the first call.
- HLS CSim pre-check and Verilog RTL simulation passed. C post-check: max feature error `9.2626e-4`, RMSE `2.8153e-4` against the independent MABA fixture threshold (max `5e-3`, RMSE `1e-3`).
- This proves the standalone MABA state/history wrapper on the candidate part. It is not the R1+MABA integrated RTL or 227-frame RTL result.
