# Split R1 + MABA 227-frame HLS CSim

- Tool: Vitis HLS 2024.2 C simulation; candidate context ZU9EG `xczu9eg-ffvb1156-2-e`. This is not RTL co-simulation or physical hardware.
- Frozen checkpoint SHA256: `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.
- Workload: three LOCATA recordings, 227 valid frames, 39 six-frame windows; reset at each recording start and state/history carried across its windows.
- Datapath: five serialized direct-geometry ConvIco calls, five serialized folded Temporal+LayerNorm calls with independent block histories, then the 2-lane epsilon-preserving MABA PS/PL wrapper.
- HLS CSim passed all 39 windows with 0 errors. Outputs are finite; 4-frame and 1-frame tail padding is exactly zero. A valid=0 probe between accepted windows outputs zero and does not advance temporal/MABA state. Reset replay is bit-exact for all three recordings.
- MABA feature max error by recording: task1 `1.88172e-3`, task3 `2.63205e-3`, task5 `2.35510e-3`.
- Frozen-readout DOA: max coordinate error `1.0243058e-4` (acceptance `5e-4`), coordinate RMSE `2.0266835e-5`, max angular error `0.031667°`, undefined directions 0.
- This software CSim took about 34 minutes; it is not an FPGA latency estimate.
- Per-window outputs, readout JSON, HLS logs, manifests and source hashes are archived beside this file.
