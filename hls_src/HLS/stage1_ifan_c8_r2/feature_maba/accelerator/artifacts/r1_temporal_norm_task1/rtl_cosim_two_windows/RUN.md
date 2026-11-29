# Run Configuration

- Vitis HLS module: `r1_temporal_norm`
- Top: `ifan_r1_temporal_norm_top`
- Mode: `cosim`
- Part/clock: `xczu7ev-ffvc1156-2-e` / 5 ns
- CSim fixture root: `artifacts/data_b0_full_chain/locata_task135_recording1_227`
- Compile flags: `-DIFAN_QUICK_COSIM=1 -DIFAN_TEMPORAL_FOLDED=1 -DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_STAGE1_ACT_W=24 -DIFAN_STAGE1_ACT_I=8 -DIFAN_STAGE1_ACC_W=40 -DIFAN_STAGE1_ACC_I=18 -DIFAN_OC_PAR_FACTOR=1 -DIFAN_R1_OC_PAR_FACTOR=1`

The quick flag selects fusion0 and the first two consecutive windows, with reset only on the first transaction. All other `r1_temporal_norm` testbench invocations keep the five-block/four-window behavior. Source identities are in `SHA256SUMS` (verify from the repository root).
