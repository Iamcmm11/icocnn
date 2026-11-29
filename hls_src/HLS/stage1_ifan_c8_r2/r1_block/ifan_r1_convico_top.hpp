#pragma once

#include "ifan_r1_block.hpp"

extern "C" void ifan_r1_convico_top(
    const data_t input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    const data_t conv_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]);

extern "C" void ifan_r1_convico_indexed_top(
    const data_t input[IFAN_STAGE1_T][8][6][5][2][4],
    const data_t conv_weight[8][8][6][7], const data_t conv_bias[8],
    const int kernel_idx[8][6][8][6][9][4], const int reorder_r1[6][5][4][6],
    data_t output[IFAN_STAGE1_T][8][6][5][2][4]);
