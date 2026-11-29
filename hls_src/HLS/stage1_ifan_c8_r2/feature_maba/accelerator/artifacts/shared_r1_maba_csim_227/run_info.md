# Shared R1 + MABA 227-frame HLS CSim

- Tool: Vitis HLS 2024.2.
- Part/clock context: VC707 `xc7vx485tffg1761-2`, 5 ns (simulation only; no synthesis result).
- Candidate: R1 input 18/4, weight 20/4, activation 24/8, accumulator 40/18, OC tile 2; MABA 2 lanes with epsilon-preserving variance accumulator 42/16 and rsqrt working input 36/12.
- Workload: frozen checkpoint SHA256 `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`; 3 recordings, 227 frames, 39 windows (`6/6/6/4`, `6×17/1`, `6×17`).
- Result: HLS CSim exited 0 with 0 errors. Every output finite; invalid frames are exactly zero. Maximum MABA feature error `2.6320517e-3`; frozen readout maximum DOA coordinate error `1.0243058e-4` (threshold `5e-4`), coordinate RMSE `2.02668e-5`, maximum angular error `0.03167°`.
- Runtime: 25 min 16 sec. This is a software C simulation of the HLS top, not RTL co-simulation or FPGA hardware.
- `hls_csim.log`, `hls_solution.log`, output windows, readout report and source hash manifest are archived beside this file.
