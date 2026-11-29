# Corrected Folded O1 Split R1 + MABA — 227-frame CSim

- Frozen PHAT-only B0 checkpoint SHA-256: `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.
- Tool: Vitis HLS 2024.2 generated native HLS CSim executable; part context `xczu7ev-ffvc1156-2-e`, 5 ns. No RTL or FPGA timing is implied.
- Configuration: ConvIco input 18/4, weights 20/4, OC factor 2, no `IFAN_R1_CACHE_CONV_WEIGHT`; folded Temporal/LN output-channel factor 1 with per-frame accumulator reset; MABA four lanes, activation 20/7, weight 16, accumulator 40/14, variance 42/16, working/rsqrt input 36/12, inverse-standard-deviation storage 24/10.
- Workload: LOCATA task1/task3/task5 recording1; 227 valid frames across 39 windows. Five R1 blocks and four-lane MABA ran sequentially. Recording reset, cross-window histories, valid=0 probe, short tail windows and bit-exact replay passed.
- All 39 windows and outputs passed; invalid-tail outputs were zero and all values finite. MABA max feature differences by recording: task1 `1.8817186e-3`, task3 `2.6320517e-3`, task5 `2.3550987e-3`.
- Frozen-readout DOA maximum coordinate error: `1.0243058e-4` (limit `5e-4`); coordinate RMSE `2.0266835e-5`; max angular error `0.0316674°`; undefined directions 0.
- Runtime was about 50 minutes on the shared host while another CPU-intensive training job ran. This is functional software CSim, not an FPGA inference latency measurement.
- This is split-chain numerical CSim and does not invoke cached ConvIco P2 weight staging used by the current hierarchy. P2 cache behavior is separately checked by its own 20-call CSim and two-window fusion0 RTL report.
- Corrected Temporal source SHA-256: see `source_sha256.txt`; the previous implementation accumulated across valid frames and failed full-window T=6 golden checks. The corrected code resets its MAC sums for each valid frame.

`outputs/` contains the 39 per-window MABA features. `doa_report.json`, `run_manifest.json`, HLS log and source identities are archived beside this file.
