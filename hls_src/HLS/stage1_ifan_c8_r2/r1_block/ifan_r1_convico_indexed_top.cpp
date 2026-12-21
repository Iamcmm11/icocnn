#include "ifan_r1_convico_top.hpp"
#include "../full_stage1_legacy/ifan_stage1_engines.hpp"

#ifndef IFAN_R1_GENERIC_INDEX
#error "The indexed baseline requires IFAN_R1_GENERIC_INDEX=1"
#endif

// Controlled baseline for the geometric-address ablation. Staging, arithmetic,
// smoothing, precision, and output buffering match ifan_r1_convico_top. The
// additional AXI parameter is the original runtime-expanded kernel index table.
extern "C" void ifan_r1_convico_indexed_top(
    const data_t input[IFAN_STAGE1_T][8][6][5][2][4],
    const data_t conv_weight[8][8][6][7], const data_t conv_bias[8],
    const int kernel_idx[8][6][8][6][9][4],
    const int reorder_r1[6][5][4][6],
    data_t output[IFAN_STAGE1_T][8][6][5][2][4]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IFAN_STAGE1_T*8*240
#pragma HLS INTERFACE m_axi port=conv_weight offset=slave bundle=gmem1 depth=8*8*6*7
#pragma HLS INTERFACE m_axi port=conv_bias offset=slave bundle=gmem1 depth=8
#pragma HLS INTERFACE m_axi port=kernel_idx offset=slave bundle=gmem1 depth=8*6*8*6*9*4
#pragma HLS INTERFACE m_axi port=reorder_r1 offset=slave bundle=gmem1 depth=6*5*4*6
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=IFAN_STAGE1_T*8*240
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=conv_weight bundle=control
#pragma HLS INTERFACE s_axilite port=conv_bias bundle=control
#pragma HLS INTERFACE s_axilite port=kernel_idx bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r1 bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    static data_t local_output[IFAN_STAGE1_T][8][6][5][2][4];
#pragma HLS BIND_STORAGE variable=local_output type=ram_2p impl=bram
    data_t (*input_mut)[8][6][5][2][4] =
        const_cast<data_t (*)[8][6][5][2][4]>(input);
#ifdef IFAN_R1_CACHE_KERNEL_INDEX
    // Preload the full table once per invocation. Keep the four coordinates
    // of a tap in one BRAM word so the lookup can read them together.
    static int local_index[8][6][8][6][9][4];
#pragma HLS ARRAY_RESHAPE variable=local_index complete dim=6
#pragma HLS BIND_STORAGE variable=local_index type=ram_2p impl=bram
    for (int co = 0; co < 8; ++co)
        for (int ro = 0; ro < 6; ++ro)
            for (int ci = 0; ci < 8; ++ci)
                for (int ri = 0; ri < 6; ++ri)
                    for (int tap = 0; tap < 9; ++tap)
                        preload_index: for (int component = 0; component < 4; ++component) {
#pragma HLS PIPELINE II=1
                            local_index[co][ro][ci][ri][tap][component] =
                                kernel_idx[co][ro][ci][ri][tap][component];
                        }
    ico_conv_r1_main_engine(input_mut, conv_weight, conv_bias, local_index, reorder_r1, local_output);
#else
    ico_conv_r1_main_engine(input_mut, conv_weight, conv_bias, kernel_idx, reorder_r1, local_output);
#endif
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < 8; ++c)
            for (int r = 0; r < 6; ++r)
                for (int ch = 0; ch < 5; ++ch)
                    for (int h = 0; h < 2; ++h)
                        for (int w = 0; w < 4; ++w) {
#pragma HLS PIPELINE II=1
                            output[t][c][r][ch][h][w] = local_output[t][c][r][ch][h][w];
                        }
}
