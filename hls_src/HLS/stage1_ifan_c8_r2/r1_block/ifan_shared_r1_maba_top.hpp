#pragma once

#include "ifan_r1_block.hpp"
#include "../feature_maba/accelerator/maba_fixed_types.hpp"

extern "C" void ifan_shared_r1_maba_top(
    const float input[IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1],
    const data_t conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL],
    const data_t temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    const float maba_weights[maba_window::WCOUNT],
    int valid_frames,
    int reset,
    float output[maba_window::COUNT]);
