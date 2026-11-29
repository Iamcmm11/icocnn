# Shared R1 engine Task 1 HLS CSim

- Tool: Vitis HLS 2024.2; VC707 context `xc7vx485tffg1761-2`, 5 ns.
- R1 fixed candidate: input 18/4, weight 20/4, activation 24/8, accumulator 40/18, OC tile 2.
- Workload: five block parameter/history banks, four contiguous Task 1 windows, 20 invocations.
- Result: CSim exit 0; max node error `7.13944e-4`; invalid tail outputs exactly zero; reset replay max error `3.23653e-4`.
- This is a single reusable IP CSim result, not CSynth or RTL co-simulation.
- Exact logs and source hash manifest are stored beside this file.
