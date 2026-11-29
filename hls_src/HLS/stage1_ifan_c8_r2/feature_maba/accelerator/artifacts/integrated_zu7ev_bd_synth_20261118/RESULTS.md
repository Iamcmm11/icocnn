# ZU7EV Hierarchical BD Synthesis

## Scope

- Vivado: 2024.2
- Part: `xczu7ev-ffvc1156-2-e`
- Clock constraint: 5.000 ns on `aclk`
- Top: generated wrapper `ifan_pl_wrapper`, `synth_1` completed
- Included: one ConvIco IP, one folded Temporal+LayerNorm IP, one four-lane MABA IP, AXI-Lite control SmartConnect, AXI command FIFO/sequencer, and shared compute-memory SmartConnect.
- Boundary: compute AXI masters are exported as `M_AXI_DDR`; an MPSoC PS/DDR shell is not included. Feature windows and parameter images use external addresses. This BD does not implement the planned on-chip ping-pong feature buffers or a complete PS command-generation runtime.

## Integrated Synthesis Result

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| CLB LUT | 104,072 | 230,400 | 45.17% |
| FF | 71,797 | 460,800 | 15.58% |
| DSP48E2 | 356 | 1,728 | 20.60% |
| BRAM tile | 106.5 (94 RAMB36 + 25 RAMB18) | 312 | 34.13% |
| Bonded IOB | 332 | 360 | 92.22% |

The IOB count reflects the exported DDR AXI and command interfaces at this synthesis wrapper. Those buses are intended to become internal PS/interconnect connections in a board system, so 92.22% is not a board pinout result. It does mean this exported wrapper, treated as a physical package-level top, does not meet an 80% IOB limit. LUT, FF, DSP and BRAM each remain under 80%. The actual PS shell must be integrated before applying a board-level IOB budget.

## Timing Status

The 5 ns synthesis timing report has setup WNS `+1.309 ns`, with no setup endpoints failing. It also has hold WHS `-0.269 ns`, 14,142 failing hold endpoints, and total hold violation `-2065.400 ns`; Vivado reports `Timing constraints are not met`. This is an unplaced synthesis estimate, not timing closure. The design has no input or output delay constraints for its external interfaces. Placement, routing, clock-tree implementation, and board-level timing remain outstanding.

## Interpretation

This is the first resource report for one hierarchical R1+MABA BD on a Zynq MPSoC candidate. It does not validate the five-block command schedule or full split-chain RTL behavior; those remain covered by the 227-frame HLS CSim and need integrated RTL co-simulation. It also does not show end-to-end cycles, PS/DDR bandwidth, board Fmax, power, or FPGA latency.

The component hierarchy is in `reports/utilization_hier.rpt`. Utilization and timing reports, synthesized checkpoint, BD, wrapper, XCI configuration, build Tcl, exact HLS IP export packages, and logs are archived here. `SHA256SUMS` records report and source-package identities. The same BD's ZU9EG synthesis was blocked by the unavailable device Synthesis license and is recorded in `../integrated_zu9eg_bd_license_blocked_20261118/`.

To rebuild the BD, unpack the three ZIP packages under `source/ip_packages/` into separate IP repository directories, source AMD Vivado 2024.2, then invoke `source/build_integrated.tcl` with the part, output directory and three unpacked IP repository paths. A PS shell, DDR interconnect, board constraints and implementation steps must be added separately.
