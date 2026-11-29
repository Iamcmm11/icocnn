#include "ifan_r1_block.hpp"
#include "../full_stage1_legacy/ifan_stage1_engines.hpp"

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
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=conv_weight offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS
#pragma HLS INTERFACE m_axi port=temporal_weight offset=slave bundle=gmem2 depth=IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL
#pragma HLS INTERFACE m_axi port=reorder_r1 offset=slave bundle=gmem3 depth=IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2)
#pragma HLS INTERFACE m_axi port=temporal_history offset=slave bundle=gmem4 depth=(IFAN_TEMPORAL_KERNEL - 1) * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=conv_output offset=slave bundle=gmem5 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=temporal_output offset=slave bundle=gmem6 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=norm_output offset=slave bundle=gmem7 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem8 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=conv_weight bundle=control
#pragma HLS INTERFACE s_axilite port=conv_bias bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_weight bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_bias bundle=control
#pragma HLS INTERFACE s_axilite port=norm_gamma bundle=control
#pragma HLS INTERFACE s_axilite port=norm_beta bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=apply_relu bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_history bundle=control
#pragma HLS INTERFACE s_axilite port=conv_output bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_output bundle=control
#pragma HLS INTERFACE s_axilite port=norm_output bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    static data_t conv_relu[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    ico_conv_r1_main_direct_engine(input, conv_weight, conv_bias, reorder_r1, conv_output);
    const int valid = valid_frames < 0 ? 0 : (valid_frames > IFAN_STAGE1_T ? IFAN_STAGE1_T : valid_frames);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
                            if (t < valid) {
                                const data_t value = conv_output[t][c][r][ch][h][w];
                                conv_relu[t][c][r][ch][h][w] = value > 0.0f ? value : 0.0f;
                            } else {
                                conv_output[t][c][r][ch][h][w] = 0.0f;
                                conv_relu[t][c][r][ch][h][w] = 0.0f;
                            }
                        }

    temporal_conv1d_r1_stateful_engine(conv_relu, temporal_weight, temporal_bias,
        valid, reset, temporal_history, temporal_output);
    lnorm_ico_r1_engine(temporal_output, norm_gamma, norm_beta, norm_output);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
                            data_t value = norm_output[t][c][r][ch][h][w];
                            if (apply_relu && value < 0.0f) value = 0.0f;
                            output[t][c][r][ch][h][w] = t < valid ? value : 0.0f;
                            if (t >= valid) norm_output[t][c][r][ch][h][w] = 0.0f;
                        }
}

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
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]) {
#pragma HLS INLINE off
    ico_conv_r1_main_direct_engine(input, conv_weight, conv_bias, reorder_r1, scratch_a);

    const int valid = valid_frames < 0 ? 0 : (valid_frames > IFAN_STAGE1_T ? IFAN_STAGE1_T : valid_frames);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
#pragma HLS PIPELINE II=1
                            if (t < valid && scratch_a[t][c][r][ch][h][w] < 0.0f)
                                scratch_a[t][c][r][ch][h][w] = 0.0f;
                            else if (t >= valid)
                                scratch_a[t][c][r][ch][h][w] = 0.0f;
                        }

    temporal_conv1d_r1_stateful_act_engine(scratch_a, temporal_weight, temporal_bias,
        valid, reset, temporal_history, scratch_b);
    lnorm_ico_r1_engine(scratch_b, norm_gamma, norm_beta, scratch_a);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
#pragma HLS PIPELINE II=1
                            data_t value = scratch_a[t][c][r][ch][h][w];
                            if (apply_relu && value < 0.0f) value = 0.0f;
                            output[t][c][r][ch][h][w] = t < valid ? value : 0.0f;
                        }
}
