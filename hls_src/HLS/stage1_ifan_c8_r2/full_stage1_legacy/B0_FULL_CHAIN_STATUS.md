# Frozen B0 full-chain integration status

## Current result

The hardware chain is now connected at a six-frame window boundary:

```text
precomputed PHAT/LMS features
  -> existing C8/R2 dual-branch and fusion backbone
  -> stateful 4x R1 causal-temporal history
  -> narrow fixed-point FeatureMABA
  -> channel readout, region max, clean vertices, SoftArgMax
  -> DOA
```

`ifan_b0_window_top` carries five independent four-sample backbone temporal histories, one for each fusion/final block. `reset` clears those histories and MABA state at a recording boundary. `valid_frames` prevents a partial last window from updating any history with padded samples.

The B0 PHAT-only checkpoint and same-source feature input have been exported as a reproducible bundle under `feature_maba/accelerator/artifacts/data_b0_full_chain/integrated12/`. The bundle contains twelve frames in two windows and is bound to checkpoint SHA256 `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.

## Functional verification

- Full 12-frame C simulation, two consecutive windows: pass; each window's DOA is below the `5e-4` coordinate-error gate against one continuous PyTorch forward.
- Partial final window with 8 valid frames in a 12-frame buffer: pass; valid outputs align and all four invalid tail frames are zero.
- A PHAT-only optimization was checked as a software hypothesis. With the LMS feature plane zero, the LMS branch still emits a learned constant. In PyTorch, its contribution through PoolIco and the first affine fusion ConvIco is invariant across time, and an offline fold reproduces the 12-frame final logits exactly. However, the first HLS CSim prototype of the folded branch disagreed strongly at the MABA input (`max abs` about 3.29) and DOA (`max abs coordinate` about 0.142). The folded HLS code was removed from the accepted top; the cause is not resolved, so this remains a software proof and an optimization candidate, not a validated hardware optimization. Evidence is in `audit_b0_static_aux_fold.py` and `artifacts/b0_static_aux_offset/report.json`.

## Synthesis status

The integrated monolithic top was submitted for VC707-class HLS synthesis at 5 ns. C simulation passed, but after 40 minutes Vitis was still in whole-top code transformation, before scheduling, binding, or a top-level resource/latency report. Its performance-optimization IR peaked at 4.30 million instructions. The process was stopped; this is not a synthesis pass and supplies no integrated resource estimate.

The finding matches the earlier complete-Stage1 synthesis history: a statically expanded network containing the R2 dual frontend, shared attention, five R1 ConvIco/temporal/norm blocks, MABA and readout is too expensive for the current monolithic HLS flow. Keep the C-simulation integration as functional evidence, and move the resource study to reusable scheduled stages rather than treating this top as an accepted hardware implementation.

## Recommended backbone optimization order

1. **Keep the PHAT-only branch fold as a method candidate.** Preserve the proven PyTorch equivalence, but do not adopt it in hardware until the ConvIco/Padding intermediate mismatch is localized and HLS CSim aligns at the first R1 tensor.
2. **Share the R1 ConvIco scheduler across four fusion blocks and final.** Keep block weights and norm coefficients as a descriptor table; execute one tile engine five times. Preserve each block's causal state in separate BRAM banks. The existing C8/T6 `layer2-5` ConvIco is a reusable primitive, but its old resource report targets Kintex-7 and cannot be merged into VC707 numbers.
3. **Fuse local pointwise work around the shared engine.** Stage each tile once, fold bias and ReLU into output staging, schedule temporal convolution with a four-sample history ring, and perform LayerNorm before releasing the tile. Retain per-stage golden checks so every fusion stage remains attributable.
4. **Keep post-MABA readout as a separate final stage until the backbone resource budget is known.** Integrate it after each scheduled engine has a real `csynth` report; a stage graph with explicit BRAM/stream boundaries is more useful than the current unbounded C++ top.

## Reproduction

```bash
source /mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh
/home/cmm/miniconda3/envs/icocnn/bin/python hls_src/HLS/stage1_ifan_c8_r2/full_stage1_legacy/export_b0_full_chain.py --frames 12 --valid-frames 12
export B0_CHAIN_MODE=csim
vitis_hls -nolog -f hls_src/HLS/stage1_ifan_c8_r2/full_stage1_legacy/run_b0_window.tcl
```

For the partial-tail test, re-export with `--valid-frames 8`. The HLS runner selects the bundle from `B0_CHAIN_DATA` and chooses `csim`, `synth`, or `cosim` through `B0_CHAIN_MODE`. The current monolithic top is useful for CSim and functional integration. Its synth attempt was stopped before scheduling or resource reporting; do not report its design-size data as hardware resources or use it as the final performance candidate.
