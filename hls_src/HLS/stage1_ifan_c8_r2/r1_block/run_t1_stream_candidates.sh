#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
accel_dir="$project_dir/feature_maba/accelerator"
fixture_dir="$accel_dir/artifacts/data_b0_full_chain/locata_task135_recording1_227"
maba_data="$accel_dir/artifacts/data_b0_window"
output_root=""
if [[ $# -ge 1 ]]; then
  output_root="$1"
fi
if [[ -z "$output_root" ]]; then
  output_root=/mnt/disk2/cmm/IFAN_Edge_outputs/ifan_t1_stream_20261120
fi
mkdir -p "$output_root"

if [[ -z "$(printenv XILINX_VITIS)" ]]; then
  echo "Source Vitis 2024.2 settings64.sh first." >&2
  exit 2
fi

common="-DIFAN_STAGE1_T=1 -DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_STAGE1_ACT_W=24 -DIFAN_STAGE1_ACT_I=8 -DIFAN_STAGE1_ACC_W=40 -DIFAN_STAGE1_ACC_I=18 -DIFAN_OC_PAR_FACTOR=2"
run_r1() {
  local project="$1" module="$2" top="$3" mode="$4" flags="$5"
  (
    cd "$output_root"
    ICO_HLS_SOURCE_DIR="$project_dir" ICO_HLS_MODULE="$module" \
    ICO_HLS_PROJECT_ROOT="$output_root" ICO_HLS_PROJECT="$project" \
    ICO_HLS_TOP_OVERRIDE="$top" ICO_HLS_PART=xczu7ev-ffvc1156-2-e \
    ICO_HLS_CLOCK=5.0 ICO_HLS_MODE="$mode" ICO_HLS_CPPFLAGS="$flags" \
    ICO_HLS_TEST_DATA="$fixture_dir" \
      vitis_hls -l "$project.log" -f "$project_dir/run_hls.tcl"
  ) > "$output_root/$project.console.log" 2>&1
}

run_r1 conv_p2_t1_csim r1_convico_t1 ifan_r1_convico_top csim \
  "$common -DIFAN_R1_CACHE_CONV_WEIGHT"
run_r1 conv_p2_t1_cosim r1_convico_t1 ifan_r1_convico_top cosim \
  "$common -DIFAN_QUICK_COSIM=1 -DIFAN_FRAME_STREAM_LIMIT=2 -DIFAN_R1_CACHE_CONV_WEIGHT"

temporal_flags="$common -DIFAN_TEMPORAL_FOLDED=1 -DIFAN_TEMPORAL_OC_PAR_FACTOR=2"
run_r1 temporal_o2_t1_csim r1_temporal_norm_t1 ifan_r1_temporal_norm_top csim "$temporal_flags"
run_r1 temporal_o2_t1_cosim r1_temporal_norm_t1 ifan_r1_temporal_norm_top cosim \
  "$temporal_flags -DIFAN_QUICK_COSIM=1 -DIFAN_FRAME_STREAM_LIMIT=2"

shared_flags="-DIFAN_STAGE1_T=1 -DIFAN_SPLIT_PIPELINE=1 -DIFAN_FRAME_STREAM_TEST=1 -DIFAN_R1_CACHE_CONV_WEIGHT -DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_STAGE1_ACT_W=24 -DIFAN_STAGE1_ACT_I=8 -DIFAN_STAGE1_ACC_W=40 -DIFAN_STAGE1_ACC_I=18 -DIFAN_OC_PAR_FACTOR=2 -DIFAN_TEMPORAL_FOLDED=1 -DIFAN_TEMPORAL_OC_PAR_FACTOR=2 -DMABA_T=1 -DMABA_LANES=4 -DMABA_FULL_FIXED=1 -DMABA_ACT_WIDTH=20 -DMABA_ACT_INTEGER=7 -DMABA_WEIGHT_WIDTH=16 -DMABA_ACC_WIDTH=40 -DMABA_ACC_INTEGER=14 -DMABA_VAR_WIDTH=24 -DMABA_VAR_INTEGER=10 -DMABA_VAR_ACC_WIDTH_EXTRA=2 -DMABA_VAR_WORK_WIDTH_EXTRA=12 -DMABA_VAR_WORK_INTEGER_EXTRA=2 -DMABA_LINEAR_UNROLL=1"
(
  cd "$output_root"
  ICO_HLS_SOURCE_DIR="$project_dir" ICO_HLS_MODULE=shared_split_t1 \
  ICO_HLS_PROJECT_ROOT="$output_root" ICO_HLS_PROJECT=shared_split_t1_task1_csim \
  ICO_HLS_TOP_OVERRIDE=ifan_shared_r1_maba_top ICO_HLS_PART=xczu7ev-ffvc1156-2-e \
  ICO_HLS_CLOCK=5.0 ICO_HLS_MODE=csim ICO_HLS_CPPFLAGS="$shared_flags" \
  ICO_HLS_TEST_DATA="$fixture_dir $maba_data $output_root/shared_split_t1_outputs" \
    vitis_hls -l shared_split_t1_task1_csim.log -f "$project_dir/run_hls.tcl"
) > "$output_root/shared_split_t1_task1_csim.console.log" 2>&1

(
  cd "$accel_dir"
  export MABA_T=1 MABA_PS_PL=1 MABA_FRAME_STREAM_TEST=1 MABA_LANES=4 MABA_FULL_FIXED=1
  export MABA_PART=xczu7ev-ffvc1156-2-e MABA_CLOCK_NS=5.0 MABA_WIN_MODE=cosim
  export MABA_WIN_CSIM_WINDOWS=2 MABA_WIN_CSIM_SCENES=1 MABA_DATA="$maba_data"
  export MABA_WIN_ROOT="$output_root/maba_l4_t1"
  vitis_hls -nolog -l "$output_root/maba_l4_t1.log" -f run_window.tcl
) > "$output_root/maba_l4_t1.console.log" 2>&1
