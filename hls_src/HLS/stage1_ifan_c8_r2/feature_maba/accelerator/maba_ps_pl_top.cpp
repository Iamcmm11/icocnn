#include "maba_fixed_types.hpp"

#ifndef MABA_FP32_RESIDENT
#define MABA_FP32_RESIDENT 0
#endif

// State stays resident in the PL across accelerator invocations. The caller
// must assert reset for the first window of every recording.
extern "C" void maba_ps_pl_top(const float input[maba_window::COUNT],
                                const float weights[maba_window::WCOUNT],
                                int valid_frames,
                                int reset,
                                float output[maba_window::COUNT]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=maba_window::COUNT
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem1 depth=maba_window::WCOUNT
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem2 depth=maba_window::COUNT
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
#if MABA_FP32_RESIDENT
    // Controlled storage baseline: the arithmetic engine and epsilon contract
    // are identical to the production path. Only the cross-call representation
    // and per-call conversion of state/history/weights differ.
    static_assert(MABA_ACT_WIDTH <= 24 && MABA_WEIGHT_WIDTH <= 24,
                  "FP32 round-trip baseline requires exactly representable fixed values");
    static float resident_state[maba_window::STATE_COUNT];
    static float resident_history[maba_window::HISTORY_COUNT];
    static float packed_weights[maba_window::WCOUNT];
    maba_fixed::state_t state[maba_window::STATE_COUNT];
    maba_fixed::act_t history[maba_window::HISTORY_COUNT];
    maba_fixed::FixedWeights working_weights;
    if (reset) {
        for (int i = 0; i < maba_window::WCOUNT; ++i) {
#pragma HLS PIPELINE II=1
            packed_weights[i] = weights[i];
        }
    }
    maba_fixed::load_weights(packed_weights, working_weights);
    for (int i = 0; i < maba_window::STATE_COUNT; ++i) {
#pragma HLS PIPELINE II=1
        state[i] = resident_state[i];
    }
    for (int i = 0; i < maba_window::HISTORY_COUNT; ++i) {
#pragma HLS PIPELINE II=1
        history[i] = resident_history[i];
    }
    maba_fixed::run_window_engine(input, working_weights, valid_frames, reset,
                                  state, history, output);
    for (int i = 0; i < maba_window::STATE_COUNT; ++i) {
#pragma HLS PIPELINE II=1
        resident_state[i] = state[i].to_float();
    }
    for (int i = 0; i < maba_window::HISTORY_COUNT; ++i) {
#pragma HLS PIPELINE II=1
        resident_history[i] = history[i].to_float();
    }
#else
    static maba_fixed::state_t state[maba_window::STATE_COUNT];
    static maba_fixed::act_t history[maba_window::HISTORY_COUNT];
    static maba_fixed::FixedWeights resident_weights;
    if (reset) {
        maba_fixed::load_weights(weights, resident_weights);
    }
    maba_fixed::run_window_engine(input, resident_weights, valid_frames, reset,
                                  state, history, output);
#endif
}
