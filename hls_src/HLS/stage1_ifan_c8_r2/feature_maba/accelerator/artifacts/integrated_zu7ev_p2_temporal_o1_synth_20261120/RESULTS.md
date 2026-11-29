# ZU7EV P2 + Corrected O1 Temporal/LN + MABA4 hierarchy

- Tool: Vivado 2024.2; part xczu7ev-ffvc1156-2-e; target clock 5 ns.
- HLS IPs: cached ConvIco P2, corrected folded Temporal/LN O1 (per-frame accumulator initialization; source SHA recorded in the associated standalone artifact), epsilon-preserving MABA four-lane; feature BRAM, command FIFO/sequencer and banked DDR SmartConnect.
- Hierarchy synthesis resources: 133,521 LUT (57.95%), 111,284 FF (24.15%), 366 DSP (21.18%), 175 BRAM tiles (56.09%).
- Timing: setup WNS +1.309 ns; hold WHS -0.269 ns, 14,713 hold failing endpoints. Timing is not closed.
- Exported IOB 530/360 (147.22%); this is a pre-PS-shell wrapper and is not a feasible board pinout.
- The design is hierarchy synthesis only: no placement/routing, PS/DDR board shell, integrated RTL co-simulation, workload activity trace or board measurement.
- Vectorless synthesis power at 6.25/12.5/25% external input toggle assumptions is 3.675/3.688/3.712 W. These are activity-assumption estimates for this same O1 hierarchy, not measured inference power/energy.
- The standalone cycle budget using corrected Temporal O1 is 1.381855 s/227 frames at the 5 ns target, excluding DMA/DDR and control overhead. It is not a hierarchy transaction measurement.
