#pragma once

#include "ifan_stage1.hpp"
#include "../feature_maba/ifan_stage1_maba.hpp"
#include "../feature_maba/accelerator/maba_window.hpp"
#include "../post_maba/ifan_stage1_post.hpp"

constexpr int IFAN_B0_TEMPORAL_HISTORY_COUNT =
    5 * (IFAN_TEMPORAL_KERNEL - 1) * IFAN_BRANCH_CHANNELS * IFAN_R_FULL *
    IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1;

// One 6-frame C8/B0 window from precomputed PHAT/LMS feature maps to DOA.
// Both backbone causal history and FeatureMABA state/history persist between
// calls; assert reset only at recording boundaries.
extern "C" void ifan_b0_window_top(
    data_t input[IFAN_IN_CHANNELS][IFAN_STAGE1_T][IFAN_CHARTS][IFAN_H_R2][IFAN_W_R2],
    const IfanStage1Weights &stage_weights,
    const int reorder_r2_stem[1][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2],
    const int reorder_r2_main[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    const int kernel_idx_stem[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][1][1][9][4],
    const int kernel_idx_main[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][9][4],
    const float maba_weights[maba_window::WCOUNT],
    const PostMabaWeights &post_weights,
    int valid_frames,
    int reset,
    data_t backbone_history[5][IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    float maba_state[maba_window::STATE_COUNT],
    float maba_conv_history[maba_window::HISTORY_COUNT],
    data_t coords[IFAN_STAGE1_T][IFAN_COORD_DIMS]);
