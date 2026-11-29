# Standalone R1 shared-engine CSynth attempt

- Target: VC707 `xc7vx485tffg1761-2`, clock target 5 ns, OC tile 2.
- HLS top: `ifan_r1_shared_engine_top`.
- Outcome: stopped after about 45 minutes. `csynth.xml` / `csynth.rpt` were never created. This attempt provides no area, timing, or cycle result.
- Last flow stage: HLS `build-ssdm` / code transformations flattening ConvIco and temporal loops. CPU was active, but the flow log and bitcode had not changed for about seven minutes. This exceeded the bounded wait chosen for this standalone synthesis.
- Logs, design-size diagnostics, process snapshots, HLS app configuration, source snapshot, and SHA256 manifest are archived beside this file. The temporary 103 MB HLS workspace remains in `/tmp` for diagnosis and was not copied wholesale.
