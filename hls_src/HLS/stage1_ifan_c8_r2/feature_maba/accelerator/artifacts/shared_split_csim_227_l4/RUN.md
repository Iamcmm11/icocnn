# Run Configuration

The CSim used `run_hls.tcl` with module `shared_split`, top override `ifan_shared_r1_maba_top`, mode `csim`, part `xczu7ev-ffvc1156-2-e` and a 5 ns clock. Compile flags were `-DIFAN_SPLIT_PIPELINE=1 -DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_STAGE1_ACT_W=24 -DIFAN_STAGE1_ACT_I=8 -DIFAN_STAGE1_ACC_W=40 -DIFAN_STAGE1_ACC_I=18 -DIFAN_OC_PAR_FACTOR=1 -DIFAN_R1_OC_PAR_FACTOR=1 -DIFAN_TEMPORAL_FOLDED=1 -DMABA_LANES=4 -DMABA_FULL_FIXED=1 -DMABA_ACT_WIDTH=20 -DMABA_ACT_INTEGER=7 -DMABA_WEIGHT_WIDTH=16 -DMABA_ACC_WIDTH=40 -DMABA_ACC_INTEGER=14 -DMABA_VAR_WIDTH=24 -DMABA_VAR_INTEGER=10 -DMABA_VAR_ACC_WIDTH_EXTRA=2 -DMABA_VAR_ACC_INTEGER_EXTRA=2 -DMABA_VAR_WORK_WIDTH_EXTRA=12 -DMABA_VAR_WORK_INTEGER_EXTRA=2 -DMABA_LINEAR_UNROLL=1`.

The testbench arguments were:

```text
<accelerator>/artifacts/data_b0_full_chain/locata_task135_recording1_227
<accelerator>/artifacts/data_b0_window
<accelerator>/artifacts/shared_split_csim_227_l4
```
