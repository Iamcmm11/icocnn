# ConvIco-only R1 CSynth attempt

- Target: ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns, OC tile 1.
- HLS top: `ifan_r1_convico_top`.
- CSim gate: 20 Task 1 block/window calls passed; valid-frame max error `2.74226e-4`.
- Outcome: stopped after about 22 minutes. HLS completed the ConvIco loop scheduling/binding stages but did not finish the overall top or produce `csynth.xml` / `csynth.rpt`.
- Last outstanding loop: `VITIS_LOOP_964_15` in `ico_conv_r1_main_engine_impl`, the region reduction/writeback loop. HLS had reported II=1/depth=6 for that loop, then the binding database and main logs did not change for over 20 minutes while one thread stayed CPU-bound.
- Partial reports, logs, process snapshot, HLS app, source snapshot and hashes are archived here. The temporary HLS project remains in `/tmp`.
