#include "ifan_pool_r2_r1.hpp"
#include "../full_stage1_legacy/ifan_stage1_engines.hpp"

extern "C" void ifan_pool_r2_r1_top(
    data_t input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2][IFAN_W_R2],
    const int reorder_r2[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2],
    data_t output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R2 * IFAN_W_R2
#pragma HLS INTERFACE m_axi port=reorder_r2 offset=slave bundle=gmem1 depth=IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R2 + 2) * (IFAN_W_R2 + 2)
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=reorder_r2 bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    pool_ico_r2_to_r1_engine(input, reorder_r2, output);
}
