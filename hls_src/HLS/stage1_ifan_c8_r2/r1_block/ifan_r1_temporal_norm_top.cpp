#include "ifan_r1_temporal_norm_top.hpp"
#include "../full_stage1_legacy/ifan_stage1_engines.hpp"
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
#include "v19_csim_ranges.hpp"
#endif

#ifndef IFAN_TEMPORAL_OC_PAR_FACTOR
#define IFAN_TEMPORAL_OC_PAR_FACTOR 1
#endif
static_assert(IFAN_BRANCH_CHANNELS % IFAN_TEMPORAL_OC_PAR_FACTOR == 0,
              "temporal output-channel parallelism must divide the channel count");

// Fold the 8x5 channel/tap reduction onto one MAC pipeline. Keeping ci,k
// order preserves AP_RND/AP_SAT behavior of the reference accumulator.
static void temporal_folded(
    data_t input[IFAN_STAGE1_T][8][6][5][2][4],
    const data_t weight[8][8][5], const data_t bias[8],
    int valid, int reset, act_t history[4][8][6][5][2][4],
    data_t output[IFAN_STAGE1_T][8][6][5][2][4]) {
#pragma HLS INLINE off
    weight_t weights[8][8][5];
    for (int co = 0; co < 8; ++co)
        for (int ci = 0; ci < 8; ++ci)
            for (int k = 0; k < 5; ++k) {
#pragma HLS PIPELINE II=1
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
                v19_range::rounding_site<IFAN_STAGE1_WEIGHT_W, IFAN_STAGE1_WEIGHT_I>(
                    v19_range::temporal_weight, weight[co][ci][k]);
#endif
                weights[co][ci][k] = weight[co][ci][k];
            }
#pragma HLS ARRAY_PARTITION variable=weights cyclic factor=IFAN_TEMPORAL_OC_PAR_FACTOR dim=1
    if (reset)
        for (int k = 0; k < 4; ++k)
            for (int ci = 0; ci < 8; ++ci)
                for (int p = 0; p < 240; ++p) {
#pragma HLS PIPELINE II=1
                    history[k][ci][p / 40][(p / 8) % 5][(p / 4) % 2][p % 4] = 0;
                }
    for (int p = 0; p < 240; ++p) {
#pragma HLS PIPELINE off
        const int r = p / 40, ch = (p / 8) % 5, h = (p / 4) % 2, w = p % 4;
        for (int co_base = 0; co_base < 8; co_base += IFAN_TEMPORAL_OC_PAR_FACTOR) {
#pragma HLS PIPELINE off
            acc_t sums[IFAN_TEMPORAL_OC_PAR_FACTOR];
#pragma HLS ARRAY_PARTITION variable=sums complete
            for (int t = 0; t < IFAN_STAGE1_T; ++t) {
#pragma HLS PIPELINE off
                if (t < valid) {
                    for (int lane = 0; lane < IFAN_TEMPORAL_OC_PAR_FACTOR; ++lane) {
#pragma HLS UNROLL
                        sums[lane] = acc_t(bias[co_base + lane]);
                    }
                    for (int ci = 0; ci < 8; ++ci) {
#pragma HLS PIPELINE off
                        for (int k = 0; k < 5; ++k) {
#pragma HLS PIPELINE II=1
                            const int src = t - 4 + k;
                            data_t sample = src >= 0 ? input[src][ci][r][ch][h][w]
                                : data_t(history[src + 4][ci][r][ch][h][w]);
                            for (int lane = 0; lane < IFAN_TEMPORAL_OC_PAR_FACTOR; ++lane) {
#pragma HLS UNROLL
                                sums[lane] += acc_t(sample) *
                                    acc_t(weights[co_base + lane][ci][k]);
                            }
                        }
                    }
                }
                for (int lane = 0; lane < IFAN_TEMPORAL_OC_PAR_FACTOR; ++lane) {
#pragma HLS UNROLL
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
                    if (t < valid) v19_range::observe(v19_range::temporal_mac_result,
                        sums[lane].to_double(), -INFINITY, INFINITY);
#endif
                    output[t][co_base + lane][r][ch][h][w] =
                        t < valid ? data_t(sums[lane]) : 0.0f;
                }
            }
        }
    }
    // Copy the last four valid samples from the concatenation of old history
    // and this window. Ascending k keeps every history source unmodified.
    for (int k = 0; k < 4; ++k)
        for (int ci = 0; ci < 8; ++ci)
            for (int p = 0; p < 240; ++p) {
#pragma HLS PIPELINE II=1
                const int r = p / 40, ch = (p / 8) % 5, h = (p / 4) % 2, w = p % 4;
                const int src = valid + k;
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
                if (src >= 4) v19_range::rounding_site<IFAN_STAGE1_ACT_W, IFAN_STAGE1_ACT_I>(
                    v19_range::temporal_history, input[src - 4][ci][r][ch][h][w]);
#endif
                history[k][ci][r][ch][h][w] = src < 4
                    ? history[src][ci][r][ch][h][w]
                    : act_t(input[src - 4][ci][r][ch][h][w]);
            }
}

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
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]) {
#pragma HLS INTERFACE m_axi port=conv_output offset=slave bundle=gmem0 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=temporal_weight offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL
#pragma HLS INTERFACE m_axi port=temporal_bias offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_gamma offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=norm_beta offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE s_axilite port=conv_output bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_weight bundle=control
#pragma HLS INTERFACE s_axilite port=temporal_bias bundle=control
#pragma HLS INTERFACE s_axilite port=norm_gamma bundle=control
#pragma HLS INTERFACE s_axilite port=norm_beta bundle=control
#pragma HLS INTERFACE s_axilite port=block_index bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=apply_relu bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    typedef data_t feature_t[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
    static feature_t relu_input;
    static feature_t temporal_output;
    static feature_t norm_output;
    static act_t history[IFAN_R1_BLOCK_COUNT][IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];

    if (block_index < 0 || block_index >= IFAN_R1_BLOCK_COUNT) {
        data_t *out = &output[0][0][0][0][0][0];
        for (int i = 0; i < IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1; ++i) {
#pragma HLS PIPELINE II=1
            out[i] = 0.0f;
        }
        return;
    }
    const int valid = valid_frames < 0 ? 0 : (valid_frames > IFAN_STAGE1_T ? IFAN_STAGE1_T : valid_frames);
    feature_t *input = reinterpret_cast<feature_t *>(const_cast<data_t *>(
        &conv_output[0][0][0][0][0][0]));
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
#pragma HLS PIPELINE II=1
                            const data_t value = (*input)[t][c][r][ch][h][w];
                            relu_input[t][c][r][ch][h][w] = (t < valid && value > 0.0f) ? value : 0.0f;
                        }

#ifdef IFAN_TEMPORAL_FOLDED
    temporal_folded(relu_input, temporal_weight, temporal_bias, valid, reset,
                    history[block_index], temporal_output);
#else
    temporal_conv1d_r1_stateful_act_engine(relu_input,
        temporal_weight, temporal_bias, valid, reset,
        history[block_index], temporal_output);
#endif
    lnorm_ico_r1_engine(temporal_output, norm_gamma, norm_beta, norm_output);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
#pragma HLS PIPELINE II=1
                            data_t value = norm_output[t][c][r][ch][h][w];
                            if (apply_relu && value < 0.0f) value = 0.0f;
                            output[t][c][r][ch][h][w] = t < valid ? value : 0.0f;
                        }
}
