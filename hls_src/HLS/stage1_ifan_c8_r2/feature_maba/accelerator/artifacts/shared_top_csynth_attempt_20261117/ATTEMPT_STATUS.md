# Shared R1 + MABA CSynth attempt

- Target: VC707 `xc7vx485tffg1761-2`, 5 ns.
- Top: `ifan_shared_r1_maba_top`, 2-lane MABA final candidate.
- Outcome: stopped after more than four hours because no top-level `syn/report/csynth.xml` or complete synthesis report had been produced. No resource or latency result is valid for this attempt.
- Last observed phase: HLS was scheduling and binding generated `temporal_conv1d_r1_stateful_engine_impl` modules. This is recorded as a flow-complexity failure, not a synthesis failure of the design.
- Logs, partial design-size reports, process snapshot, exact source snapshot, and SHA256 manifest are stored beside this file. The full 959 MB temporary project remains in `/tmp` for forensic inspection and is not copied into the repository.
