// Vitis HLS only compiles source files reachable from the selected top in this
// project flow. Include the already-verified MABA implementation explicitly so
// the integrated top and standalone MABA top share one implementation.
#include "../feature_maba/accelerator/maba_fixed_window.cpp"

#include "ifan_b0_window.hpp"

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
    data_t coords[IFAN_STAGE1_T][IFAN_COORD_DIMS]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=1920
#pragma HLS INTERFACE m_axi port=maba_weights offset=slave bundle=gmem1 depth=maba_window::WCOUNT
#pragma HLS INTERFACE m_axi port=backbone_history offset=slave bundle=gmem2 depth=IFAN_B0_TEMPORAL_HISTORY_COUNT
#pragma HLS INTERFACE m_axi port=maba_state offset=slave bundle=gmem3 depth=maba_window::STATE_COUNT
#pragma HLS INTERFACE m_axi port=maba_conv_history offset=slave bundle=gmem4 depth=maba_window::HISTORY_COUNT
#pragma HLS INTERFACE m_axi port=coords offset=slave bundle=gmem5 depth=IFAN_STAGE1_T * IFAN_COORD_DIMS
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=stage_weights bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r2_stem bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r2_main bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=kernel_idx_stem bundle=control
#pragma HLS INTERFACE s_axilite port=kernel_idx_main bundle=control
#pragma HLS INTERFACE s_axilite port=post_weights bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=backbone_history bundle=control
#pragma HLS INTERFACE s_axilite port=maba_state bundle=control
#pragma HLS INTERFACE s_axilite port=maba_conv_history bundle=control
#pragma HLS INTERFACE s_axilite port=coords bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    static data_t final_head[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static data_t maba_output[IFAN_STAGE1_T][IFAN_MABA_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];

    ifan_stage1_window_top(input, stage_weights, reorder_r2_stem, reorder_r2_main,
        reorder_r1, kernel_idx_stem, kernel_idx_main, valid_frames, reset,
        backbone_history, final_head);
    maba_fixed_window_engine(
        reinterpret_cast<const float *>(&final_head[0][0][0][0][0][0]),
        maba_weights, valid_frames, reset, maba_state, maba_conv_history,
        reinterpret_cast<float *>(&maba_output[0][0][0][0][0][0]));
    post_maba_top(maba_output, post_weights, coords);
    const int valid = valid_frames < 0 ? 0 : (valid_frames > IFAN_STAGE1_T ? IFAN_STAGE1_T : valid_frames);
    for (int t = valid; t < IFAN_STAGE1_T; ++t)
        for (int d = 0; d < IFAN_COORD_DIMS; ++d)
            coords[t][d] = 0.0f;
}
