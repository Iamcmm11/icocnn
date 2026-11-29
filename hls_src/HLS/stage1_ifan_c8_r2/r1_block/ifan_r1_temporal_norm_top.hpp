#pragma once

#include "ifan_r1_block.hpp"

extern "C" void ifan_r1_temporal_norm_top(
    const data_t conv_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    const data_t temporal_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL],
    const data_t temporal_bias[IFAN_BRANCH_CHANNELS],
    const data_t norm_gamma[IFAN_BRANCH_CHANNELS],
    const data_t norm_beta[IFAN_BRANCH_CHANNELS],
    int block_index,
    int valid_frames,
    int reset,
    int apply_relu,
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]);
