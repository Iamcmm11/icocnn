# R1 shared engine and PS/PL scheduler

`ifan_r1_shared_engine_top` is the single reusable R1 block IP candidate. The
host scheduler invokes it five times per 6-frame window with `block_index`
0–4, selecting fusion0–3 then final. The IP loads five frozen parameter banks
on the first reset transaction and retains five independent causal temporal
history banks. `valid_frames` and `reset` are passed to the selected block;
only fusion blocks enable the post-LayerNorm ReLU.

The standalone shared-engine HLS top uses AXI master pointers for the feature input,
feature output, five parameter banks and reorder map. The top has only one
R1 computation call; block selection changes the resident weights and history
bank. Its Task 1 HLS CSim ran 20 calls across five blocks and four windows,
including a four-frame tail and reset replay. Maximum output-node difference
was `7.14e-4`, with invalid tail values exactly zero. The VC707 standalone
CSynth attempt was stopped in `build-ssdm` loop transforms after about 45
minutes and produced no `csynth.xml`; RTL co-simulation has not completed.

`ifan_axi_sequencer.v` accepts 128-bit descriptors from an external PS-fed AXIS
command FIFO. It performs independent AXI-Lite AW/W handshakes, waits for B
responses, polls registers, reports bus errors and marks the final descriptor
with a one-cycle window-done pulse. Current XSim tests pass those transactions.
The BD connects this command path to the HLS control ports and exports the
compute SmartConnect as `M_AXI_DDR`; the PS/board DDR interconnect is attached
at system integration, not included in this BD.
The original hierarchy BD did not contain an on-chip feature buffer. A
separate newer BRAM candidate now connects the feature masters and an external
S_AXI_FEATURE port to a 256 KiB scratch aperture, but its PS descriptor runtime
and multi-IP RTL transaction have not been verified. The BRAM candidate's
resources are archived separately and do not include the cached ConvIco P1/P2
IP packages.

The previous `ifan_shared_r1_maba_top` remains the numerical reference. Its
full HLS CSim passed 227 frames and frozen-readout DOA validation, but its
combined CSynth was stopped after more than four hours without a top-level
resource report. See the artifact records linked in
[`../feature_maba/accelerator/README.md`](../feature_maba/accelerator/README.md)
and [`../HARDWARE_EVIDENCE.md`](../HARDWARE_EVIDENCE.md).

The current fallback decomposition exposes two synthesis boundaries:
`ifan_r1_convico_top` for direct-geometry ConvIco, and
`ifan_r1_temporal_norm_top` performs ReLU/masking, causal temporal convolution,
LayerNorm and optional post-norm ReLU. Each split IP has Task 1 CSim for five
block parameter/history sets × four windows. ConvIco valid-frame max error is
`2.74226e-4`; folded Temporal+LayerNorm max output error is `2.23875e-4`, and
invalid tail output is zero. The split pipeline's three-recording 227-frame
HLS CSim passes the frozen-readout DOA limit (`1.0243e-4` max coordinate
error), valid=0 probes, tail windows and bit-exact reset replay.

The standalone ZU7EV reports are:

| IP | LUT | FF | DSP | BRAM18K | Worst cycles/window | Period |
|---|---:|---:|---:|---:|---:|---:|
| ConvIco, local smoothing RAM | 81,405 | 33,763 | 86 | 84 | 1,864,720 | 3.650 ns |
| Temporal+LayerNorm, folded MAC | 25,439 | 11,243 | 34 | 133 | 823,069 | 3.650 ns |

Both standalone IPs also passed two-window fusion0 Verilog co-simulation on
ZU7EV. ConvIco max post-check errors were `1.62601e-4` and `1.48416e-4`;
folded Temporal+LayerNorm errors were `9.00030e-5` and `1.00136e-4`. These
unit co-sims validate back-to-back transactions, not the full R1+MABA BD.
Reports and testbench settings are archived under the two-window RTL co-sim
directories in `../feature_maba/accelerator/artifacts/`.

These are independent HLS IP estimates. The hierarchical BD containing one
ConvIco IP, one folded Temporal+LayerNorm IP, a four-lane MABA IP, AXI control,
command FIFO, and SmartConnect fabric has also completed Vivado synthesis for
`xczu7ev-ffvc1156-2-e`. The top report is 104,072 LUT, 71,797 FF, 356 DSP, and
106.5 BRAM tiles. At a 5 ns clock it has setup WNS `+1.309 ns`, but hold WHS
`-0.269 ns` with 14,142 failing endpoints. All four reported PL resource
categories are below 80%; exported wrapper IOB usage is 92.22% because the DDR
AXI and command ports are still external and must be reconsidered after PS-shell
integration. Timing is not closed. This BD exports its compute
AXI master as `M_AXI_DDR` and contains no PS/board DDR shell, physical feature
ping-pong buffers, placement/routing, or integrated RTL co-simulation. The
same BD cannot be synthesized for ZU9EG on this server because its Synthesis
license is unavailable. See the archived ZU7EV report in
`../feature_maba/accelerator/artifacts/integrated_zu7ev_bd_synth_20261118/`.

## Incremental ZU7EV acceleration candidate (2026-11-19)

A ConvIco window-weight preload specialization has passed fusion0 two-window
RTL co-simulation for OC parallelism 1 and 2. RTL latency is 805,620 and
467,660 cycles/window, respectively. It loads the quantized convolution weights
for each window; weights are not yet retained across windows.

A separate hierarchy build adds a 256 KiB AXI BRAM feature scratch aperture.
Vivado synthesis reports 112,010 LUT, 83,854 FF, 356 DSP, and 170.5 BRAM
tiles. Hold timing still fails (WHS -0.269 ns), and 530 external IOBs are
counted because the PS-facing AXI ports have not been embedded in a PS shell.
This BD used the original ConvIco package, not either cached variant, and has
no integrated multi-IP RTL test. See
[PL acceleration results](../PL_ACCELERATION_RESULTS.md) and the archived
[synthesis evidence](../feature_maba/accelerator/artifacts/integrated_zu7ev_pingpong_bram_synth_20261118/).
