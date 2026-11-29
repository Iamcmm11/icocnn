#pragma once

#include "maba_window.hpp"

#include <ap_fixed.h>

#ifndef MABA_ACT_WIDTH
#define MABA_ACT_WIDTH 24
#endif
#ifndef MABA_ACT_INTEGER
#define MABA_ACT_INTEGER 8
#endif
#ifndef MABA_WEIGHT_WIDTH
#define MABA_WEIGHT_WIDTH 18
#endif
#ifndef MABA_ACC_WIDTH
#define MABA_ACC_WIDTH 48
#endif
#ifndef MABA_ACC_INTEGER
#define MABA_ACC_INTEGER 16
#endif
#ifndef MABA_VAR_WIDTH
#define MABA_VAR_WIDTH 32
#endif
#ifndef MABA_VAR_INTEGER
#define MABA_VAR_INTEGER 12
#endif
#ifndef MABA_VAR_ACC_WIDTH_EXTRA
#define MABA_VAR_ACC_WIDTH_EXTRA 2
#endif
#ifndef MABA_VAR_ACC_INTEGER_EXTRA
#define MABA_VAR_ACC_INTEGER_EXTRA 2
#endif
#ifndef MABA_VAR_WORK_WIDTH_EXTRA
#define MABA_VAR_WORK_WIDTH_EXTRA 12
#endif
#ifndef MABA_VAR_WORK_INTEGER_EXTRA
#define MABA_VAR_WORK_INTEGER_EXTRA 2
#endif

namespace maba_fixed {
using namespace maba_window;

typedef ap_fixed<MABA_ACT_WIDTH, MABA_ACT_INTEGER, AP_RND, AP_SAT> act_t;
typedef ap_fixed<MABA_WEIGHT_WIDTH, 3, AP_RND, AP_SAT> weight_t;
typedef ap_fixed<18, 6, AP_RND, AP_SAT> state_t;
typedef ap_fixed<MABA_ACC_WIDTH, MABA_ACC_INTEGER, AP_RND, AP_SAT> accum_t;
// Summing D=16 squared centered activations needs two additional integer bits
// to cover the declared |mixed| <= 43.84 range without accumulator saturation.
typedef ap_fixed<MABA_ACC_WIDTH + MABA_VAR_ACC_WIDTH_EXTRA,
                 MABA_ACC_INTEGER + MABA_VAR_ACC_INTEGER_EXTRA, AP_RND, AP_SAT> variance_acc_t;
typedef ap_ufixed<MABA_VAR_WIDTH, MABA_VAR_INTEGER, AP_RND, AP_SAT> variance_t;
// Keep extra fractional precision while adding LayerNorm epsilon and
// converting the population variance to the reciprocal-square-root input.
typedef ap_ufixed<MABA_VAR_WIDTH + MABA_VAR_WORK_WIDTH_EXTRA,
                  MABA_VAR_INTEGER + MABA_VAR_WORK_INTEGER_EXTRA, AP_RND, AP_SAT> variance_work_t;
typedef ap_ufixed<MABA_VAR_WIDTH + MABA_VAR_WORK_WIDTH_EXTRA,
                  MABA_VAR_INTEGER + MABA_VAR_WORK_INTEGER_EXTRA> rsqrt_input_t;
typedef ap_ufixed<18, 1, AP_RND, AP_SAT> gate_t;

struct FixedWeights {
    weight_t wi[D][C], bi[D], wc[D][3], bc[D], gamma[D], beta[D];
    weight_t ws[2 * S][D], bs[2 * S], wb[D][S], bb[D], wo[C][D], bo[C];
};

void load_weights(const float packed[WCOUNT], FixedWeights &weights);
variance_t inverse_std_from_variance_sum(variance_acc_t squared_deviation_sum);
void normalize(const act_t mixed[D], const FixedWeights &weights, act_t normalized[D]);

void run_window_engine(const float input[COUNT], const FixedWeights &weights,
                       int valid_frames, int reset, state_t state[STATE_COUNT],
                       act_t history[HISTORY_COUNT], float output[COUNT]);
}
