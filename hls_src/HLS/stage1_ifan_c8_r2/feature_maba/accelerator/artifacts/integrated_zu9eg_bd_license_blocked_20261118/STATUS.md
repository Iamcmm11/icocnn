# Hierarchical R1 + MABA ZU9EG implementation attempt

- BD validation and HDL generation completed for `xczu9eg-ffvb1156-2-e`, with ConvIco-only, folded Temporal+LayerNorm, 4-lane MABA, AXI command FIFO/sequencer, control SmartConnect and exported shared-DDR `M_AXI_DDR` interface.
- `synth_1` did not run: generated IP synthesis runs failed because this installation has no Vivado `Synthesis` license for `xczu9eg` (`[Common 17-345]`). No integrated utilization or timing report exists.
- The generated BD and HDL wrapper are preserved here to review the connected topology. The BD is not placed/routed and has no PS board platform attached.
