#pragma once

#include "../full_stage1_legacy/ifan_stage1.hpp"

#ifndef IFAN_R1_OC_PAR_FACTOR
#define IFAN_R1_OC_PAR_FACTOR 2
#endif

constexpr int IFAN_R1_OC_TILE = IFAN_R1_OC_PAR_FACTOR;

// One reusable R1 block. Caller invokes it five times with distinct weights,
// normalization parameters, ReLU mode and history bank.
extern "C" void ifan_r1_block_top(
    data_t input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    const data_t conv_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_BRANCH_CHANNELS],
    const data_t temporal_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL],
    const data_t temporal_bias[IFAN_BRANCH_CHANNELS],
    const data_t norm_gamma[IFAN_BRANCH_CHANNELS],
    const data_t norm_beta[IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    int valid_frames,
    int reset,
    int apply_relu,
    data_t temporal_history[IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t conv_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t temporal_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t norm_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]);

// Production path for the sequential shared scheduler. Intermediate ConvIco,
// temporal, and normalization tensors stay in two local scratch banks.
void ifan_r1_block_compute(
    data_t input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    const data_t conv_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_BRANCH_CHANNELS],
    const data_t temporal_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL],
    const data_t temporal_bias[IFAN_BRANCH_CHANNELS],
    const data_t norm_gamma[IFAN_BRANCH_CHANNELS],
    const data_t norm_beta[IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    int valid_frames,
    int reset,
    int apply_relu,
    act_t temporal_history[IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t scratch_a[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t scratch_b[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]);

constexpr int IFAN_R1_BLOCK_COUNT = 5;

