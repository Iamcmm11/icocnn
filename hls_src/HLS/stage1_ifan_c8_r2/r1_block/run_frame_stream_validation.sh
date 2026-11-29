#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
fixture_dir="$project_dir/feature_maba/accelerator/artifacts/data_b0_full_chain/locata_task135_recording1_227"
output_root="${1:-/mnt/disk2/cmm/IFAN_Edge_outputs/ifan_frame_stream_20261120}"

if [[ -z "${XILINX_VITIS:-}" ]]; then
  echo "Source Vitis 2024.2 settings64.sh first." >&2
  exit 2
fi
if [[ ! -f "$fixture_dir/r1_blocks_task1/fusion0/input.bin" ]]; then
  echo "Frozen B0 node fixtures are missing: $fixture_dir" >&2
  exit 2
fi
mkdir -p "$output_root"

common="-DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_STAGE1_ACT_W=24 -DIFAN_STAGE1_ACT_I=8 -DIFAN_STAGE1_ACC_W=40 -DIFAN_STAGE1_ACC_I=18 -DIFAN_OC_PAR_FACTOR=2"

run_hls() {
  local name="$1"
  local module="$2"
  local mode="$3"
  local flags="$4"
  (
    cd "$output_root"
    ICO_HLS_SOURCE_DIR="$project_dir" \
    ICO_HLS_MODULE="$module" \
    ICO_HLS_PROJECT_ROOT="$output_root" \
    ICO_HLS_PROJECT="$name" \
    ICO_HLS_TOP_OVERRIDE="$([[ "$module" == r1_convico ]] && echo ifan_r1_convico_top || echo ifan_r1_temporal_norm_top)" \
    ICO_HLS_PART=xczu7ev-ffvc1156-2-e \
    ICO_HLS_CLOCK=5.0 \
    ICO_HLS_MODE="$mode" \
    ICO_HLS_CPPFLAGS="$flags" \
    ICO_HLS_TEST_DATA="$fixture_dir" \
      vitis_hls -l "$name.log" -f "$project_dir/run_hls.tcl"
  ) > "$output_root/$name.console.log" 2>&1
}

run_hls conv_p2_frames_csim r1_convico csim \
  "$common -DIFAN_FRAME_STREAM_TEST=1 -DIFAN_R1_CACHE_CONV_WEIGHT"
for factor in 1 2; do
  run_hls "temporal_o${factor}_frames_csim" r1_temporal_norm csim \
    "$common -DIFAN_FRAME_STREAM_TEST=1 -DIFAN_TEMPORAL_FOLDED=1 -DIFAN_TEMPORAL_OC_PAR_FACTOR=$factor"
done

run_hls conv_p2_frames_cosim r1_convico cosim \
  "$common -DIFAN_QUICK_COSIM=1 -DIFAN_FRAME_STREAM_TEST=1 -DIFAN_FRAME_STREAM_LIMIT=2 -DIFAN_R1_CACHE_CONV_WEIGHT"
for factor in 1 2; do
  run_hls "temporal_o${factor}_frames_cosim" r1_temporal_norm cosim \
    "$common -DIFAN_QUICK_COSIM=1 -DIFAN_FRAME_STREAM_TEST=1 -DIFAN_FRAME_STREAM_LIMIT=2 -DIFAN_TEMPORAL_FOLDED=1 -DIFAN_TEMPORAL_OC_PAR_FACTOR=$factor"
done
