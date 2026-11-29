#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
fixture_dir="$project_dir/feature_maba/accelerator/artifacts/data_b0_full_chain/locata_task135_recording1_227"
output_root="${1:-/mnt/disk2/cmm/IFAN_Edge_outputs/ifan_conv_weight_cache_sweep}"
shift || true
parallelism_values=("$@")
if [[ ${#parallelism_values[@]} -eq 0 ]]; then
  parallelism_values=(1 2)
fi
mkdir -p "$output_root"

if [[ -z "${XILINX_VITIS:-}" ]]; then
  echo "Source Vitis 2024.2 settings64.sh before running this script." >&2
  exit 2
fi
if [[ ! -f "$fixture_dir/r1_blocks_task1/fusion0/input.bin" ]]; then
  echo "Frozen B0 ConvIco fixture is missing: $fixture_dir" >&2
  exit 2
fi

for parallelism in "${parallelism_values[@]}"; do
  if [[ "$parallelism" != 1 && "$parallelism" != 2 ]]; then
    echo "Supported output-channel parallelism values: 1 or 2" >&2
    exit 2
  fi
  name="conv_cache_p${parallelism}"
  (
    cd "$output_root"
    ICO_HLS_SOURCE_DIR="$project_dir" \
    ICO_HLS_MODULE=r1_convico \
    ICO_HLS_PROJECT_ROOT="$output_root" \
    ICO_HLS_PROJECT="$name" \
    ICO_HLS_TOP_OVERRIDE=ifan_r1_convico_top \
    ICO_HLS_PART=xczu7ev-ffvc1156-2-e \
    ICO_HLS_CLOCK=5.0 \
    ICO_HLS_MODE=cosim \
    ICO_HLS_TEST_DATA="$fixture_dir" \
    ICO_HLS_CPPFLAGS="-DIFAN_QUICK_COSIM=1 -DIFAN_R1_CACHE_CONV_WEIGHT -DIFAN_STAGE1_INPUT_W=18 -DIFAN_STAGE1_INPUT_I=4 -DIFAN_STAGE1_WEIGHT_W=20 -DIFAN_STAGE1_WEIGHT_I=4 -DIFAN_OC_PAR_FACTOR=$parallelism" \
      vitis_hls -l "$name.log" -f "$project_dir/run_hls.tcl"
  )
done
