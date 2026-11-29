#pragma once

#include "ifan_r1_block.hpp"

// One stateful, reusable R1 engine. The RTL scheduler selects one of the five
// frozen block parameter banks and invokes this IP five times per 6-frame
// window. Each block keeps an independent temporal-history bank in the IP.
extern "C" void ifan_r1_shared_engine_top(
    const data_t input[IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1],
    const data_t conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL],
    const data_t temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const data_t norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    int block_index,
    int valid_frames,
    int reset,
    int apply_relu,
    data_t output[IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1]);
