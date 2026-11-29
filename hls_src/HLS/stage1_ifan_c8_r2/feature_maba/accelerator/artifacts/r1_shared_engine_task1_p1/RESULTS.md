# Shared R1 engine OC tile 1 Task 1 HLS CSim

- Tool/context: Vitis HLS 2024.2, ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns target (CSim only).
- Candidate: R1 input 18/4, weight 20/4, activation 24/8, accumulator 40/18, OC tile 1.
- Workload: five block parameter/history banks × four contiguous Task 1 windows = 20 calls.
- Result: CSim exit 0; max node error `7.13944e-4`; invalid 4-frame tail output exactly zero; reset replay max error `3.23653e-4`.
- This confirms numerical equivalence to the OC tile 2 CSim candidate. No CSynth/RTL result is implied.
