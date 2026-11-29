# R1 shared-engine OC tile 1 ZU7EV CSynth attempt

- Target: ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns, OC tile 1.
- HLS top: `ifan_r1_shared_engine_top`.
- Numerical gate: Task 1 five-block/four-window CSim passed; max node error `7.13944e-4`, invalid tail zero, reset replay `3.23653e-4`.
- Outcome: HLS process exited with status 143 after about 20 minutes. The exact termination source is not recorded. At exit it had entered `Presyn 2` after earlier transforms; no `csynth.xml`, `csynth.rpt`, or scheduling report was generated.
- Design-size diagnostic peaked at 2,094,971 instructions in Performance step 3 and 499,753 after step 4. This is a failed/incomplete synthesis attempt, not a resource result.
- Logs, partial diagnostics, HLS app configuration, source snapshot and SHA256 manifest are archived beside this file. The temporary HLS project remains under `/tmp`.
