#include "ifan_shared_r1_maba_top.hpp"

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
    float output[maba_window::COUNT]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=maba_window::COUNT
#pragma HLS INTERFACE m_axi port=conv_weight offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS
#pragma HLS INTERFACE m_axi port=conv_bias offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=temporal_weight offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL
#pragma HLS INTERFACE m_axi port=temporal_bias offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_gamma offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_beta offset=slave bundle=gmem1 depth=IFAN_R1_BLOCK_COUNT * IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=reorder_r1 offset=slave bundle=gmem1 depth=IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2)
#pragma HLS INTERFACE m_axi port=maba_weights offset=slave bundle=gmem1 depth=maba_window::WCOUNT
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=maba_window::COUNT
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=conv_weight bundle=control
#pragma HLS INTERFACE s_axilite port=conv_bias bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_weight bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_bias bundle=control
#pragma HLS INTERFACE s_axilite port=norm_gamma bundle=control
#pragma HLS INTERFACE s_axilite port=norm_beta bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=maba_weights bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    typedef data_t block_feature_t[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static block_feature_t feature_ping;
    static block_feature_t feature_pong;
    static block_feature_t scratch_a;
    static block_feature_t scratch_b;
    static act_t temporal_history[IFAN_R1_BLOCK_COUNT][IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static maba_fixed::state_t maba_state[maba_window::STATE_COUNT];
    static maba_fixed::act_t maba_history[maba_window::HISTORY_COUNT];
    static maba_fixed::FixedWeights resident_maba_weights;
    static data_t resident_conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
    static data_t resident_conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
    static data_t resident_temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
    static data_t resident_norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];

    const int valid = valid_frames < 0 ? 0 : (valid_frames > IFAN_STAGE1_T ? IFAN_STAGE1_T : valid_frames);
    data_t *ping_flat = &feature_ping[0][0][0][0][0][0];
    for (int i = 0; i < maba_window::COUNT; ++i) {
#pragma HLS PIPELINE II=1
        const int frame = i / (IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1);
        ping_flat[i] = frame < valid ? input[i] : 0.0f;
    }

    if (reset) {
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
        maba_fixed::load_weights(maba_weights, resident_maba_weights);
    }

    for (int block = 0; block < IFAN_R1_BLOCK_COUNT; ++block) {
        if ((block & 1) == 0) {
            ifan_r1_block_compute(feature_ping, resident_conv_weight[block], resident_conv_bias[block],
                resident_temporal_weight[block], resident_temporal_bias[block],
                resident_norm_gamma[block], resident_norm_beta[block], reorder_r1,
                valid, reset, block < 4, temporal_history[block], scratch_a, scratch_b, feature_pong);
        } else {
            ifan_r1_block_compute(feature_pong, resident_conv_weight[block], resident_conv_bias[block],
                resident_temporal_weight[block], resident_temporal_bias[block],
                resident_norm_gamma[block], resident_norm_beta[block], reorder_r1,
                valid, reset, block < 4, temporal_history[block], scratch_a, scratch_b, feature_ping);
        }
    }

    maba_fixed::run_window_engine(&feature_pong[0][0][0][0][0][0], resident_maba_weights,
                                  valid, reset, maba_state, maba_history, output);
}
