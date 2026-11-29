# Split R1 + Four-Lane MABA 227-Frame CSim

- Tool: Vitis HLS 2024.2 generated CSim executable, optimized native C++.
- Target context: ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns; this is software CSim, not RTL or FPGA timing.
- Frozen checkpoint SHA256: `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.
- Workload: LOCATA tasks 1/3/5, recording 1; 227 valid frames in 39 six-frame windows. Each recording resets state; temporal/MABA state persists across its windows.
- Split path: five sequential ConvIco + folded Temporal/LayerNorm block pairs, then epsilon-preserving 4-lane MABA, matching the ZU7EV hierarchical BD MABA lane count.
- Result: 39/39 windows passed; all outputs finite; invalid frames in the 4-frame and 1-frame tail windows were exactly zero. `valid_frames=0` probes passed with nonzero input and no state change; reset replay was bit-exact for all three recordings.
- MABA feature max errors: task1 `1.8817186e-3`, task3 `2.6320517e-3`, task5 `2.3550987e-3`.
- Frozen-readout DOA max coordinate error: `1.0243058e-4` (limit `5e-4`); coordinate RMSE `2.0266835e-5`; max angle `0.0316674 deg`; undefined directions 0.
- Runtime: about 45 minutes. This is not RTL co-simulation, a synthesis latency estimate, or hardware measurement.

`doa_report.json` contains the full metric record. Per-window outputs and source/output SHA256 manifests are archived here. The 2-lane reference CSim is archived separately under `../shared_split_csim_227_confirm/`.
