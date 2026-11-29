# Split R1 + MABA CSim Confirmation

- Tool: Vitis HLS 2024.2 generated CSim executable, optimized native C++.
- Target context: `xczu9eg-ffvb1156-2-e`, 5 ns; CSim is software execution, not RTL or FPGA timing.
- Frozen checkpoint SHA256: `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.
- Workload: LOCATA tasks 1/3/5, recording 1; 227 valid frames in 39 six-frame windows. Each recording starts with reset; temporal/MABA state persists between that recording's windows.
- Split path: five sequential ConvIco + folded Temporal/LayerNorm block pairs, then epsilon-preserving 2-lane MABA.
- Result: 39/39 windows passed; all outputs finite; invalid frames in the 4-frame and 1-frame tail windows were exactly zero. `valid_frames=0` probes ran the split top with nonzero input and returned zero without changing subsequent state. Reset replay was bit-exact for all three recordings.
- MABA feature max errors: task1 `1.8817186e-3`, task3 `2.6320517e-3`, task5 `2.3550987e-3`.
- Frozen-readout DOA max coordinate error: `1.0243058e-4` (limit `5e-4`); coordinate RMSE `2.0266835e-5`; max angle `0.0316674 deg`; undefined directions 0.
- The complete CSim took about 45 minutes. It is not RTL co-simulation, a synthesis latency estimate, or hardware measurement.

`doa_report.json` contains the full metric record. All 39 per-window MABA outputs and `source_sha256.txt` are beside this file. The source hashes include the explicit split-top valid=0 probe and reset-replay testbench used for this confirmation.
