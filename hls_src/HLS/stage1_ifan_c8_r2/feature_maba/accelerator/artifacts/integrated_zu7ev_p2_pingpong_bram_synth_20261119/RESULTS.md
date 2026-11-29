# ZU7EV P2 ConvIco + feature BRAM hierarchy synthesis

- Tool: Vivado 2024.2, part xczu7ev-ffvc1156-2-e, 5 ns.
- Top: ConvIco P2 cached-weight IP, folded Temporal/LN IP, four-lane MABA IP,
  two-bank DDR SmartConnect aggregation, 256 KiB feature BRAM scratch,
  command FIFO/sequencer.
- Vivado synth_1 completed. Resources: 133,530 LUT (57.96%), 111,303 FF
  (24.15%), 366 DSP48E2 (21.18%), 175 BRAM tiles (56.09%).
- Timing estimate: setup WNS +1.309 ns, hold WHS -0.269 ns, 14,713 hold-failing
  endpoints. Timing constraints are not met.
- Exported wrapper has 530/360 bonded IOB (147.22%) because PS-facing DDR,
  feature and command interfaces are still external. This is not a board pinout
  or a PS-shell result.
- The report is synthesis-only: no placement/routing, no multi-IP RTL
  co-simulation, and no board measurement.
- The P2 ConvIco component has 464,457 HLS cycles/window, 467,660 RTL
  cycles/window and estimated 3.650 ns. Its fusion0 two-window RTL co-sim
  passes with max node error 1.62601e-4. Task 1 CSim covers all five blocks
  across four windows (20 calls), max node error 2.74226e-4.
- The 227-frame PL estimate of 1.346 s remains a sum of standalone HLS IP
  latencies across 39 windows. This hierarchy has not measured its end-to-end
  transaction cycles.

Build Tcl, block design, generated wrapper, exact IP archives, utilization and
timing reports, and checksums are stored beside this file. The external data
disk run directory was /mnt/disk2/cmm/IFAN_Edge_outputs/pl_accel_tG5DnS/bram_p2.
