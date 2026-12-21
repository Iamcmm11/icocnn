#include "maba_fixed_types.hpp"

#include <hls_math.h>
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
#include "../../r1_block/v19_csim_ranges.hpp"
#endif

#ifndef MABA_LINEAR_UNROLL
#define MABA_LINEAR_UNROLL 1
#endif

namespace {
using namespace maba_window;
using namespace maba_fixed;

template <int NI, int NO>
void linear(const act_t x[NI], const weight_t w[NO][NI], const weight_t b[NO], act_t y[NO]) {
#pragma HLS INLINE
    for (int o = 0; o < NO; ++o) {
        accum_t sum = b[o];
#pragma HLS UNROLL factor=MABA_LINEAR_UNROLL
        for (int i = 0; i < NI; ++i) sum += x[i] * w[o][i];
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
        v19_range::rounding_site<MABA_ACT_WIDTH, MABA_ACT_INTEGER>(v19_range::maba_linear_result, sum.to_double());
#endif
        y[o] = act_t(sum);
    }
}

gate_t beta_from_logit(act_t gate_logit) {
#pragma HLS INLINE
    static const gate_t beta_table[257] = {
        0.999664650f, 0.999643029f, 0.999620015f, 0.999595519f, 0.999569443f, 0.999541687f,
        0.999512143f, 0.999480695f, 0.999447221f, 0.999411591f, 0.999373666f, 0.999333298f,
        0.999290330f, 0.999244594f, 0.999195914f, 0.999144099f, 0.999088949f, 0.999030248f,
        0.998967769f, 0.998901269f, 0.998830490f, 0.998755157f, 0.998674978f, 0.998589642f,
        0.998498818f, 0.998402155f, 0.998299278f, 0.998189789f, 0.998073265f, 0.997949256f,
        0.997817284f, 0.997676837f, 0.997527377f, 0.997368326f, 0.997199073f, 0.997018967f,
        0.996827317f, 0.996623388f, 0.996406397f, 0.996175516f, 0.995929862f, 0.995668498f,
        0.995390428f, 0.995094594f, 0.994779874f, 0.994445075f, 0.994088931f, 0.993710098f,
        0.993307149f, 0.992878571f, 0.992422759f, 0.991938008f, 0.991422515f, 0.990874363f,
        0.990291524f, 0.989671847f, 0.989013057f, 0.988312742f, 0.987568349f, 0.986777178f,
        0.985936373f, 0.985042913f, 0.984093608f, 0.983085087f, 0.982013790f, 0.980875963f,
        0.979667647f, 0.978384667f, 0.977022630f, 0.975576910f, 0.974042643f, 0.972414718f,
        0.970687769f, 0.968856169f, 0.966914022f, 0.964855154f, 0.962673113f, 0.960361161f,
        0.957912272f, 0.955319130f, 0.952574127f, 0.949669367f, 0.946596670f, 0.943347575f,
        0.939913350f, 0.936285006f, 0.932453309f, 0.928408801f, 0.924141820f, 0.919642531f,
        0.914900955f, 0.909907006f, 0.904650535f, 0.899121377f, 0.893309406f, 0.887204594f,
        0.880797078f, 0.874077235f, 0.867035760f, 0.859663751f, 0.851952802f, 0.843895103f,
        0.835483537f, 0.826711794f, 0.817574476f, 0.808067214f, 0.798186778f, 0.787931196f,
        0.777299861f, 0.766293643f, 0.754914987f, 0.743168009f, 0.731058579f, 0.718594393f,
        0.705785028f, 0.692641983f, 0.679178699f, 0.665410559f, 0.651354865f, 0.637030794f,
        0.622459331f, 0.607663170f, 0.592666600f, 0.577495365f, 0.562176501f, 0.546738152f,
        0.531209373f, 0.515619916f, 0.500000000f, 0.484380084f, 0.468790627f, 0.453261848f,
        0.437823499f, 0.422504635f, 0.407333400f, 0.392336830f, 0.377540669f, 0.362969206f,
        0.348645135f, 0.334589441f, 0.320821301f, 0.307358017f, 0.294214972f, 0.281405607f,
        0.268941421f, 0.256831991f, 0.245085013f, 0.233706357f, 0.222700139f, 0.212068804f,
        0.201813222f, 0.191932786f, 0.182425524f, 0.173288206f, 0.164516463f, 0.156104897f,
        0.148047198f, 0.140336249f, 0.132964240f, 0.125922765f, 0.119202922f, 0.112795406f,
        0.106690594f, 0.100878623f, 0.095349465f, 0.090092994f, 0.085099045f, 0.080357469f,
        0.075858180f, 0.071591199f, 0.067546691f, 0.063714994f, 0.060086650f, 0.056652425f,
        0.053403330f, 0.050330633f, 0.047425873f, 0.044680870f, 0.042087728f, 0.039638839f,
        0.037326887f, 0.035144846f, 0.033085978f, 0.031143831f, 0.029312231f, 0.027585282f,
        0.025957357f, 0.024423090f, 0.022977370f, 0.021615333f, 0.020332353f, 0.019124037f,
        0.017986210f, 0.016914913f, 0.015906392f, 0.014957087f, 0.014063627f, 0.013222822f,
        0.012431651f, 0.011687258f, 0.010986943f, 0.010328153f, 0.009708476f, 0.009125637f,
        0.008577485f, 0.008061992f, 0.007577241f, 0.007121429f, 0.006692851f, 0.006289902f,
        0.005911069f, 0.005554925f, 0.005220126f, 0.004905406f, 0.004609572f, 0.004331502f,
        0.004070138f, 0.003824484f, 0.003593603f, 0.003376612f, 0.003172683f, 0.002981033f,
        0.002800927f, 0.002631674f, 0.002472623f, 0.002323163f, 0.002182716f, 0.002050744f,
        0.001926735f, 0.001810211f, 0.001700722f, 0.001597845f, 0.001501182f, 0.001410358f,
        0.001325022f, 0.001244843f, 0.001169510f, 0.001098731f, 0.001032231f, 0.000969752f,
        0.000911051f, 0.000855901f, 0.000804086f, 0.000755406f, 0.000709670f, 0.000666702f,
        0.000626334f, 0.000588409f, 0.000552779f, 0.000519305f, 0.000487857f, 0.000458313f,
        0.000430557f, 0.000404481f, 0.000379985f, 0.000356971f, 0.000335350f
    };
    if (gate_logit <= act_t(-8)) return beta_table[0];
    if (gate_logit >= act_t(8)) return beta_table[256];
    const ap_ufixed<20, 9> position = ap_ufixed<20, 9>((gate_logit + act_t(8)) * 16);
    const int index = int(position);
    const ap_ufixed<20, 0> fraction = position - index;
    return gate_t(beta_table[index] + fraction * (beta_table[index + 1] - beta_table[index]));
}

void readout(const act_t x[C], const act_t z[D], const state_t h[S],
             const FixedWeights &w, act_t y[C]) {
#pragma HLS INLINE
    act_t state_as_act[S], back[D], refined[D], delta[C];
    for (int s = 0; s < S; ++s) state_as_act[s] = h[s];
    linear<S, D>(state_as_act, w.wb, w.bb, back);
    for (int d = 0; d < D; ++d) refined[d] = act_t(z[d] + back[d]);
    linear<D, C>(refined, w.wo, w.bo, delta);
    for (int c = 0; c < C; ++c) y[c] = act_t(x[c] + delta[c]);
}
}

namespace maba_fixed {
void load_weights(const float packed[WCOUNT], FixedWeights &w) {
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
    // The final 72 float coefficients are legacy folded readout fields. This
    // engine loads the first 792 coefficients and computes the readout itself.
    for (int i = 0; i < WCOUNT - 72; ++i)
        v19_range::rounding_site<MABA_WEIGHT_WIDTH, 3>(v19_range::maba_weight, packed[i]);
#endif
    int offset = 0;
#define LOAD2(field, A, B) for (int a = 0; a < A; ++a) for (int b = 0; b < B; ++b) w.field[a][b] = packed[offset++];
#define LOAD1(field, A) for (int a = 0; a < A; ++a) w.field[a] = packed[offset++];
    LOAD2(wi, D, C) LOAD1(bi, D) LOAD2(wc, D, 3) LOAD1(bc, D)
    LOAD1(gamma, D) LOAD1(beta, D) LOAD2(ws, 2 * S, D) LOAD1(bs, 2 * S)
    LOAD2(wb, D, S) LOAD1(bb, D) LOAD2(wo, C, D) LOAD1(bo, C)
#undef LOAD1
#undef LOAD2
}

variance_t inverse_std_from_variance_sum(variance_acc_t squared_deviation_sum) {
#pragma HLS INLINE
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
    v19_range::rounding_site<MABA_VAR_WIDTH + MABA_VAR_WORK_WIDTH_EXTRA,
        MABA_VAR_INTEGER + MABA_VAR_WORK_INTEGER_EXTRA, false>(
            v19_range::maba_population_variance, squared_deviation_sum.to_double() / D);
#endif
    const variance_work_t population_variance =
        variance_work_t(squared_deviation_sum / D);
    const variance_work_t denominator = population_variance + variance_work_t(1.0e-5);
    const rsqrt_input_t rsqrt_input = denominator;
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
    const auto inverse_std = hls::rsqrt(rsqrt_input);
    v19_range::rounding_site<MABA_VAR_WIDTH, MABA_VAR_INTEGER, false>(
        v19_range::maba_inverse_std, static_cast<double>(inverse_std));
    return variance_t(inverse_std);
#else
    return variance_t(hls::rsqrt(rsqrt_input));
#endif
}

void normalize(const act_t mixed[D], const FixedWeights &w, act_t z[D]) {
#pragma HLS INLINE
    accum_t mean = 0;
    for (int d = 0; d < D; ++d) mean += mixed[d];
    mean /= D;
    variance_acc_t variance_sum = 0;
    for (int d = 0; d < D; ++d) {
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
        v19_range::rounding_site<MABA_ACT_WIDTH, MABA_ACT_INTEGER>(
            v19_range::maba_centered, mixed[d].to_double() - mean.to_double());
#endif
        const act_t centered = act_t(mixed[d] - mean);
        variance_sum += centered * centered;
    }
    const variance_t inverse_std = inverse_std_from_variance_sum(variance_sum);
    for (int d = 0; d < D; ++d) {
        const act_t centered = act_t(mixed[d] - mean);
        z[d] = act_t(centered * inverse_std * w.gamma[d] + w.beta[d]);
    }
}

void run_window_engine(const float input[COUNT], const FixedWeights &w,
                       int valid_frames, int reset, state_t state[STATE_COUNT],
                       act_t history[HISTORY_COUNT], float output[COUNT]) {
    const int valid = valid_frames < 0 ? 0 : (valid_frames > T ? T : valid_frames);
    for (int base = 0; base < P; base += MABA_LANES) {
        act_t x[T][C][MABA_LANES], y[T][C][MABA_LANES];
        state_t h[MABA_LANES][S];
        act_t conv[MABA_LANES][2][D];
#pragma HLS ARRAY_PARTITION variable=x complete dim=3
#pragma HLS ARRAY_PARTITION variable=y complete dim=3
#pragma HLS ARRAY_PARTITION variable=h complete dim=1
#pragma HLS ARRAY_PARTITION variable=conv complete dim=1
        for (int lane = 0; lane < MABA_LANES; ++lane) {
            const int p = base + lane;
            for (int s = 0; s < S; ++s) h[lane][s] = reset ? state_t(0) : state[p * S + s];
            for (int k = 0; k < 2; ++k)
                for (int d = 0; d < D; ++d)
                    conv[lane][k][d] = reset ? act_t(0) : history[(p * 2 + k) * D + d];
        }
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c)
                for (int lane = 0; lane < MABA_LANES; ++lane) {
#pragma HLS PIPELINE II=1
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
                    if (t < valid) v19_range::rounding_site<MABA_ACT_WIDTH, MABA_ACT_INTEGER>(
                        v19_range::maba_input, input[(t * C + c) * P + base + lane]);
#endif
                    x[t][c][lane] = t < valid ? act_t(input[(t * C + c) * P + base + lane]) : act_t(0);
                }
        for (int t = 0; t < T; ++t) {
            if (t >= valid) continue;
            for (int lane = 0; lane < MABA_LANES; ++lane) {
#pragma HLS UNROLL
                act_t sample[C], projected[D], mixed[D], z[D], qg[2 * S], result[C];
                for (int c = 0; c < C; ++c) sample[c] = x[t][c][lane];
                linear<C, D>(sample, w.wi, w.bi, projected);
                for (int d = 0; d < D; ++d) {
                    act_t value = w.bc[d];
                    value = act_t(value + conv[lane][0][d] * w.wc[d][0]);
                    value = act_t(value + conv[lane][1][d] * w.wc[d][1]);
                    value = act_t(value + projected[d] * w.wc[d][2]);
                    conv[lane][0][d] = conv[lane][1][d];
                    conv[lane][1][d] = projected[d];
                    mixed[d] = act_t(projected[d] + value);
                }
                normalize(mixed, w, z);
                linear<D, 2 * S>(z, w.ws, w.bs, qg);
                for (int s = 0; s < S; ++s) {
                    const state_t candidate = qg[s];
                    const gate_t beta = beta_from_logit(qg[S + s]);
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
                    v19_range::rounding_site<18, 6>(v19_range::maba_candidate, qg[s].to_double());
                    v19_range::observe(v19_range::maba_gate_logit, qg[S + s].to_double(), -8,
                                       std::nextafter(8.0, INFINITY));
                    const double previous = h[lane][s].to_double();
                    v19_range::rounding_site<18, 6>(v19_range::maba_state_update,
                        previous + beta.to_double() * (candidate.to_double() - previous));
#endif
                    h[lane][s] = state_t(h[lane][s] + beta * (candidate - h[lane][s]));
                }
                readout(sample, z, h[lane], w, result);
                for (int c = 0; c < C; ++c) y[t][c][lane] = result[c];
            }
        }
        for (int lane = 0; lane < MABA_LANES; ++lane) {
            const int p = base + lane;
            for (int s = 0; s < S; ++s) state[p * S + s] = h[lane][s];
            for (int k = 0; k < 2; ++k)
                for (int d = 0; d < D; ++d)
                    history[(p * 2 + k) * D + d] = conv[lane][k][d];
        }
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c)
                for (int lane = 0; lane < MABA_LANES; ++lane) {
#pragma HLS PIPELINE II=1
                    output[(t * C + c) * P + base + lane] = t < valid ? float(y[t][c][lane]) : 0.0f;
                }
    }
}
}

void maba_fixed_window_engine(const float input[COUNT], const float weights[WCOUNT],
                              int valid_frames, int reset, float state[STATE_COUNT],
                              float history[HISTORY_COUNT], float output[COUNT]) {
    FixedWeights w;
    maba_fixed::load_weights(weights, w);
    state_t fixed_state[STATE_COUNT];
    act_t fixed_history[HISTORY_COUNT];
#pragma HLS ARRAY_PARTITION variable=w.wi complete dim=2
#pragma HLS ARRAY_PARTITION variable=w.wc complete dim=2
#pragma HLS ARRAY_PARTITION variable=w.ws complete dim=2
#pragma HLS ARRAY_PARTITION variable=w.wb complete dim=2
#pragma HLS ARRAY_PARTITION variable=w.wo complete dim=2
    for (int i = 0; i < STATE_COUNT; ++i) fixed_state[i] = reset ? state_t(0) : state_t(state[i]);
    for (int i = 0; i < HISTORY_COUNT; ++i) fixed_history[i] = reset ? act_t(0) : act_t(history[i]);
    maba_fixed::run_window_engine(input, w, valid_frames, reset, fixed_state, fixed_history, output);
    for (int i = 0; i < STATE_COUNT; ++i) state[i] = float(fixed_state[i]);
    for (int i = 0; i < HISTORY_COUNT; ++i) history[i] = float(fixed_history[i]);
}

extern "C" void maba_window_top(const float input[COUNT], const float weights[WCOUNT],
                                 int valid_frames, int reset, float state[STATE_COUNT],
                                 float history[HISTORY_COUNT], float output[COUNT]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=COUNT
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem1 depth=WCOUNT
#pragma HLS INTERFACE m_axi port=state offset=slave bundle=gmem2 depth=STATE_COUNT
#pragma HLS INTERFACE m_axi port=history offset=slave bundle=gmem3 depth=HISTORY_COUNT
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem4 depth=COUNT
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=valid_frames bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=state bundle=control
#pragma HLS INTERFACE s_axilite port=history bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    maba_fixed_window_engine(input, weights, valid_frames, reset, state, history, output);
}
