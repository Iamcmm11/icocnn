#include "ifan_r1_shared_engine_top.hpp"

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
    data_t output[IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=conv_weight offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS
#pragma HLS INTERFACE m_axi port=conv_bias offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=temporal_weight offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL
#pragma HLS INTERFACE m_axi port=temporal_bias offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_gamma offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_beta offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=reorder_r1 offset=slave bundle=gmem1 depth=IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2)
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=conv_weight bundle=control
#pragma HLS INTERFACE s_axilite port=conv_bias bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_weight bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_bias bundle=control
#pragma HLS INTERFACE s_axilite port=norm_gamma bundle=control
#pragma HLS INTERFACE s_axilite port=norm_beta bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=block_index bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=apply_relu bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    typedef data_t feature_t[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static feature_t scratch_a;
    static feature_t scratch_b;
    static data_t resident_conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
    static data_t resident_conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
    static data_t resident_temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static act_t temporal_history[IFAN_R1_BLOCK_COUNT][IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static bool weights_loaded = false;

    data_t *out = output;
    if (block_index < 0 || block_index >= IFAN_R1_BLOCK_COUNT) {
        for (int i = 0; i < IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1; ++i) {
#pragma HLS PIPELINE II=1
            out[i] = 0.0f;
        }
        return;
    }

    if (reset && !weights_loaded) {
        for (int b = 0; b < IFAN_R1_BLOCK_COUNT; ++b) {
            for (int co = 0; co < IFAN_BRANCH_CHANNELS; ++co) {
                resident_conv_bias[b][co] = conv_bias[b][co];
                resident_temporal_bias[b][co] = temporal_bias[b][co];
                resident_norm_gamma[b][co] = norm_gamma[b][co];
                resident_norm_beta[b][co] = norm_beta[b][co];
                for (int ci = 0; ci < IFAN_BRANCH_CHANNELS; ++ci) {
                    for (int ri = 0; ri < IFAN_R_FULL; ++ri)
                        for (int k = 0; k < IFAN_KERNEL_NEIGHBORS; ++k)
                            resident_conv_weight[b][co][ci][ri][k] = conv_weight[b][co][ci][ri][k];
                    for (int k = 0; k < IFAN_TEMPORAL_KERNEL; ++k)
                        resident_temporal_weight[b][co][ci][k] = temporal_weight[b][co][ci][k];
                }
            }
        }
        weights_loaded = true;
    }

    feature_t *input_tensor = reinterpret_cast<feature_t *>(const_cast<data_t *>(input));
    feature_t *output_tensor = reinterpret_cast<feature_t *>(output);
    ifan_r1_block_compute(*input_tensor,
        resident_conv_weight[block_index], resident_conv_bias[block_index],
        resident_temporal_weight[block_index], resident_temporal_bias[block_index],
        resident_norm_gamma[block_index], resident_norm_beta[block_index], reorder_r1,
        valid_frames, reset, apply_relu, temporal_history[block_index],
        scratch_a, scratch_b, *output_tensor);
}
