#include "ifan_r1_convico_top.hpp"
#include "../full_stage1_legacy/ifan_stage1_engines.hpp"

extern "C" void ifan_r1_convico_top(
    const data_t input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1],
    const data_t conv_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS],
    const data_t conv_bias[IFAN_BRANCH_CHANNELS],
    const int reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2],
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE m_axi port=conv_weight offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS
#pragma HLS INTERFACE m_axi port=conv_bias offset=slave bundle=gmem1 depth=IFAN_BRANCH_CHANNELS
#pragma HLS INTERFACE m_axi port=reorder_r1 offset=slave bundle=gmem1 depth=IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2)
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=conv_weight bundle=control
#pragma HLS INTERFACE s_axilite port=conv_bias bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    data_t (*input_mut)[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1] =
        const_cast<data_t (*)[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]>(input);
    // Pole/vertex smoothing reads and overwrites the convolution result.
    // Keep that read-modify-write inside a local RAM; the AXI output is a
    // sequential write-only transfer after smoothing has completed.
    static data_t local_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
#pragma HLS BIND_STORAGE variable=local_output type=ram_2p impl=bram
    ico_conv_r1_main_direct_engine(input_mut, conv_weight, conv_bias, reorder_r1, local_output);
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
#pragma HLS PIPELINE II=1
                            output[t][c][r][ch][h][w] = local_output[t][c][r][ch][h][w];
                        }
}
