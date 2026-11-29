#pragma once

#include "maba_top.hpp"

#ifndef MABA_LANES
#define MABA_LANES 4
#endif

#ifndef MABA_FIXED_STATE
#define MABA_FIXED_STATE 0
#endif

#ifndef MABA_GATE_LUT
#define MABA_GATE_LUT 0
#endif

#ifndef MABA_DIFF_UPDATE
#define MABA_DIFF_UPDATE 1
#endif

namespace maba_window {
constexpr int T = MABA_T;
constexpr int C = maba_hw::C;
constexpr int D = maba_hw::D;
constexpr int S = maba_hw::S;
constexpr int P = maba_hw::P;
constexpr int COUNT = maba_hw::COUNT;
constexpr int WCOUNT = maba_hw::WCOUNT;
constexpr int STATE_COUNT = P * S;
constexpr int HISTORY_COUNT = P * 2 * D;
static_assert(MABA_LANES > 0 && P % MABA_LANES == 0, "lanes must divide positions");
}

// State and causal convolution history are external so callers can preserve them
// across six-frame windows and reset them at recording boundaries.
extern "C" void maba_window_top(
    const float input[maba_window::COUNT],
    const float weights[maba_window::WCOUNT],
    int valid_frames,
    int reset,
    float state[maba_window::STATE_COUNT],
    float history[maba_window::HISTORY_COUNT],
    float output[maba_window::COUNT]);

// PS/PL integration wrapper: recurrent state and causal-convolution history
// remain local to the PL between window calls. Call with reset=1 at the start
// of each independent recording.
extern "C" void maba_ps_pl_top(
    const float input[maba_window::COUNT],
    const float weights[maba_window::WCOUNT],
    int valid_frames,
    int reset,
    float output[maba_window::COUNT]);

// Internal datapath entry used when the MABA block is integrated into a larger
// HLS top. The public maba_window_top wrapper supplies the standalone AXI ports.
void maba_fixed_window_engine(
    const float input[maba_window::COUNT],
    const float weights[maba_window::WCOUNT],
    int valid_frames,
    int reset,
    float state[maba_window::STATE_COUNT],
    float history[maba_window::HISTORY_COUNT],
    float output[maba_window::COUNT]);
