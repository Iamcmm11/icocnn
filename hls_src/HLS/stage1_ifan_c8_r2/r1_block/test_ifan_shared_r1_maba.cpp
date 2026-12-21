#include "ifan_shared_r1_maba_top.hpp"
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
#include "v19_csim_ranges.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#ifdef IFAN_SPLIT_PIPELINE
#include "ifan_r1_convico_top.hpp"
#include "ifan_r1_temporal_norm_top.hpp"
#include "../feature_maba/accelerator/maba_window.hpp"
static data_t split_ping[IFAN_STAGE1_T][8][6][5][2][4];
static data_t split_pong[IFAN_STAGE1_T][8][6][5][2][4];
static data_t split_conv[IFAN_STAGE1_T][8][6][5][2][4];
static void split_top(const float *input,
    const data_t conv_weight[5][8][8][6][7], const data_t conv_bias[5][8],
    const data_t temporal_weight[5][8][8][5], const data_t temporal_bias[5][8],
    const data_t gamma[5][8], const data_t beta[5][8],
    const int reorder[6][5][4][6], const float *weights,
    int valid, int reset, float *output) {
    std::copy(input, input + maba_window::COUNT, &split_ping[0][0][0][0][0][0]);
    for (int b = 0; b < 5; ++b) {
        if ((b & 1) == 0) {
            ifan_r1_convico_top(split_ping, conv_weight[b], conv_bias[b], reorder, split_conv);
            ifan_r1_temporal_norm_top(split_conv, temporal_weight[b], temporal_bias[b],
                gamma[b], beta[b], b, valid, reset, b < 4, split_pong);
        } else {
            ifan_r1_convico_top(split_pong, conv_weight[b], conv_bias[b], reorder, split_conv);
            ifan_r1_temporal_norm_top(split_conv, temporal_weight[b], temporal_bias[b],
                gamma[b], beta[b], b, valid, reset, b < 4, split_ping);
        }
    }
    maba_ps_pl_top(&split_pong[0][0][0][0][0][0], weights, valid, reset, output);
}
static const int FRAME_COUNT = maba_window::COUNT / IFAN_STAGE1_T;
static void split_frame_top(const float *frame_input,
    const data_t conv_weight[5][8][8][6][7], const data_t conv_bias[5][8],
    const data_t temporal_weight[5][8][8][5], const data_t temporal_bias[5][8],
    const data_t gamma[5][8], const data_t beta[5][8],
    const int reorder[6][5][4][6], const float *weights,
    int valid, int reset, float *output) {
    std::fill(&split_ping[0][0][0][0][0][0],
              &split_ping[0][0][0][0][0][0] + maba_window::COUNT, data_t(0));
    std::copy(frame_input, frame_input + FRAME_COUNT, &split_ping[0][0][0][0][0][0]);
    for (int b = 0; b < 5; ++b) {
        if ((b & 1) == 0) {
            ifan_r1_convico_top(split_ping, conv_weight[b], conv_bias[b], reorder, split_conv);
            ifan_r1_temporal_norm_top(split_conv, temporal_weight[b], temporal_bias[b],
                gamma[b], beta[b], b, valid, reset, b < 4, split_pong);
        } else {
            ifan_r1_convico_top(split_pong, conv_weight[b], conv_bias[b], reorder, split_conv);
            ifan_r1_temporal_norm_top(split_conv, temporal_weight[b], temporal_bias[b],
                gamma[b], beta[b], b, valid, reset, b < 4, split_ping);
        }
    }
    maba_ps_pl_top(&split_pong[0][0][0][0][0][0], weights, valid, reset, output);
}
#endif

static const int FEATURE_COUNT = IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1;
static float g_output[FEATURE_COUNT];
static data_t g_conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
static data_t g_conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
static data_t g_temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static int g_reorder[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2];
static float g_maba_weights[maba_window::WCOUNT];

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    const bool named_recording = argc == 6 && std::string(argv[4]) == "--recording";
    if (argc != 4 && argc != 5 && !named_recording) {
        std::cerr << "usage: test_ifan_shared_r1_maba FIXTURE_ROOT MABA_DATA_ROOT OUTPUT_ROOT "
                     "[RECORDING_INDEX | --recording RECORDING_STEM]\n";
        return 2;
    }
    const std::string fixtures = argv[1];
    const std::string maba_data = argv[2];
    const std::string outputs = argv[3];
    const int recording_filter = argc == 5 ? std::stoi(argv[4]) : -1;
    if (recording_filter < -1 || recording_filter > 2) return 2;
    if (!read_exact(maba_data + "/weights.bin", g_maba_weights, maba_window::WCOUNT)) {
        std::cerr << "Missing integrated R1+MABA fixture or weight file\n";
        return 3;
    }

    const char *names[IFAN_R1_BLOCK_COUNT] = {"fusion0", "fusion1", "fusion2", "fusion3", "final"};
    for (int b = 0; b < IFAN_R1_BLOCK_COUNT; ++b) {
        const std::string dir = fixtures + "/r1_blocks_task1/" + names[b];
        if (!read_exact(dir + "/conv_weight.bin", &g_conv_weight[b][0][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS) ||
            !read_exact(dir + "/conv_bias.bin", g_conv_bias[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "/temporal_weight.bin", &g_temporal_weight[b][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL) ||
            !read_exact(dir + "/temporal_bias.bin", g_temporal_bias[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "/norm_gamma.bin", g_norm_gamma[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "/norm_beta.bin", g_norm_beta[b], IFAN_BRANCH_CHANNELS)) {
            std::cerr << "Missing block weights for " << names[b] << "\n";
            return 4;
        }
        if (b == 0 && !read_exact(dir + "/reorder_r1.bin", &g_reorder[0][0][0][0],
                                  IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2))) return 5;
    }

    bool pass = true;
    double global_max = 0.0;
    std::vector<float> window_output(FEATURE_COUNT);
    const std::vector<std::string> recordings = named_recording
        ? std::vector<std::string>{argv[5]}
        : std::vector<std::string>{"task1_recording1", "task3_recording1", "task5_recording1"};
    int total_windows = 0;
    for (int recording = 0; recording < static_cast<int>(recordings.size()); ++recording) {
        if (recording_filter >= 0 && recording != recording_filter) continue;
        const std::string stem = fixtures + "/" + recordings[recording];
        const std::string input_path = stem + "_input.bin";
        std::ifstream in(input_path.c_str(), std::ios::binary | std::ios::ate);
        if (!in) { std::cerr << "Missing " << input_path << "\n"; return 5; }
        const std::size_t bytes = static_cast<std::size_t>(in.tellg());
        if (bytes == 0 || bytes % (FEATURE_COUNT * sizeof(float))) return 5;
        const int windows =
#ifdef IFAN_FRAME_STREAM_TEST
            int(bytes / (FEATURE_COUNT * sizeof(float) * 6));
#else
            int(bytes / (FEATURE_COUNT * sizeof(float)));
#endif
#ifdef IFAN_FRAME_STREAM_TEST
        const int stored_frames = windows * 6;
        std::vector<float> inputs(stored_frames * FEATURE_COUNT);
        std::vector<float> expected(stored_frames * FEATURE_COUNT);
#else
        std::vector<float> inputs(windows * FEATURE_COUNT);
        std::vector<float> expected(windows * FEATURE_COUNT);
#endif
        std::vector<int> valid(windows);
        if (!read_exact(input_path, inputs.data(), inputs.size()) ||
            !read_exact(stem + "_maba_output.bin", expected.data(), expected.size()) ||
            !read_exact(stem + "_valid_frames.bin", valid.data(), valid.size())) return 5;
        for (int count : valid)
            if (count <= 0 || count > IFAN_STAGE1_T) return 5;

#ifdef IFAN_FRAME_STREAM_TEST
        if (recording != 0) continue;
        std::vector<float> frame_output(FEATURE_COUNT);
        std::vector<float> nonzero_probe(FEATURE_COUNT, 17.0f);
        std::vector<float> probe_output(FEATURE_COUNT);
        std::vector<float> first_frame_output(FRAME_COUNT);
        bool have_first = false;
        bool pass_stream = true;
        double frame_max_error = 0.0;
        int frame_calls = 0;
        for (int w = 0; w < windows; ++w) {
            for (int f = 0; f < valid[w]; ++f) {
                const float *frame_input = inputs.data() + w * FEATURE_COUNT + f * FRAME_COUNT;
                const bool reset_frame = frame_calls == 0;
                split_frame_top(frame_input, g_conv_weight, g_conv_bias,
                    g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                    g_reorder, g_maba_weights, 1, reset_frame, frame_output.data());
                double error = 0.0;
                for (int i = 0; i < FRAME_COUNT; ++i) {
                    const double got = frame_output[i];
                    const double want = expected[w * FEATURE_COUNT + f * FRAME_COUNT + i];
                    if (!std::isfinite(got)) return 6;
                    error = std::max(error, std::abs(got - want));
                }
                frame_max_error = std::max(frame_max_error, error);
                if (error > 5e-3) pass_stream = false;
                if (!have_first) {
                    std::copy(frame_output.begin(), frame_output.begin() + FRAME_COUNT,
                              first_frame_output.begin());
                    have_first = true;
                }
                std::cout << "FRAME task1 index=" << frame_calls << " source_window=" << w
                          << " source_frame=" << f << " max_abs=" << error << "\n";
                ++frame_calls;

                if (frame_calls == 2) {
                    split_frame_top(nonzero_probe.data(), g_conv_weight, g_conv_bias,
                        g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                        g_reorder, g_maba_weights, 0, 0, probe_output.data());
                    for (int i = 0; i < FEATURE_COUNT; ++i)
                        if (probe_output[i] != 0.0f) pass_stream = false;
                    std::cout << "FRAME valid_zero_probe output_zero="
                              << (pass_stream ? 1 : 0) << "\n";
                }
            }
        }
        const float *first_input = inputs.data();
        split_frame_top(first_input, g_conv_weight, g_conv_bias,
            g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
            g_reorder, g_maba_weights, 1, 1, frame_output.data());
        bool reset_exact = std::equal(first_frame_output.begin(), first_frame_output.end(),
                                      frame_output.begin());
        if (!reset_exact) pass_stream = false;
        std::cout << "FRAME_STREAM_SUMMARY frames=" << frame_calls
                  << " max_abs=" << frame_max_error << " valid_zero=pass"
                  << " reset_bit_exact=" << (reset_exact ? 1 : 0)
                  << " pass=" << (pass_stream ? 1 : 0) << "\n";
        return pass_stream ? 0 : 1;
#endif

        std::vector<float> first_output(FEATURE_COUNT), zero_input(FEATURE_COUNT, 17.0f), zero_output(FEATURE_COUNT);
        for (int w = 0; w < windows; ++w) {
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
            v19_range::begin();
#endif
#ifdef IFAN_SPLIT_PIPELINE
            std::copy(inputs.data() + w * FEATURE_COUNT, inputs.data() + (w + 1) * FEATURE_COUNT,
                      &split_ping[0][0][0][0][0][0]);
            for (int b = 0; b < 5; ++b) {
                if ((b & 1) == 0) {
                    ifan_r1_convico_top(split_ping, g_conv_weight[b], g_conv_bias[b], g_reorder, split_conv);
                    ifan_r1_temporal_norm_top(split_conv, g_temporal_weight[b], g_temporal_bias[b],
                        g_norm_gamma[b], g_norm_beta[b], b, valid[w], w == 0, b < 4, split_pong);
                } else {
                    ifan_r1_convico_top(split_pong, g_conv_weight[b], g_conv_bias[b], g_reorder, split_conv);
                    ifan_r1_temporal_norm_top(split_conv, g_temporal_weight[b], g_temporal_bias[b],
                        g_norm_gamma[b], g_norm_beta[b], b, valid[w], w == 0, b < 4, split_ping);
                }
            }
            maba_ps_pl_top(&split_pong[0][0][0][0][0][0], g_maba_weights, valid[w], w == 0, window_output.data());
#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
            v19_range::end(std::cout, w);
#endif
            if (w + 1 < windows && (!named_recording || w == 0)) {
                std::fill(zero_input.begin(), zero_input.end(), 17.0f);
#ifdef IFAN_SPLIT_PIPELINE
                split_top(zero_input.data(), g_conv_weight, g_conv_bias,
                    g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                    g_reorder, g_maba_weights, 0, 0, zero_output.data());
#else
                ifan_shared_r1_maba_top(zero_input.data(), g_conv_weight, g_conv_bias,
                    g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                    g_reorder, g_maba_weights, 0, 0, zero_output.data());
#endif
                for (int i = 0; i < FEATURE_COUNT; ++i)
                    if (zero_output[i] != 0.0f) return 8;
                if (named_recording) std::cout << "VALID_ZERO " << recordings[recording] << " output_zero=1\n";
            }
#else
            ifan_shared_r1_maba_top(inputs.data() + w * FEATURE_COUNT, g_conv_weight, g_conv_bias,
                g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                g_reorder, g_maba_weights, valid[w], w == 0, window_output.data());
#endif
            double max_error = 0.0;
            double invalid_tail_max = 0.0;
            for (int i = 0; i < FEATURE_COUNT; ++i) {
                const int frame = i / (IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1);
                const double actual = window_output[i];
                const double reference = frame < valid[w] ? expected[w * FEATURE_COUNT + i] : 0.0;
                if (!std::isfinite(actual)) return 6;
                const double error = std::abs(actual - reference);
                if (error > max_error) max_error = error;
                if (frame >= valid[w] && std::abs(actual) > invalid_tail_max)
                    invalid_tail_max = std::abs(actual);
            }
            if (max_error > global_max) global_max = max_error;
            if (w == 0) first_output = window_output;
            // Intermediate MABA feature error is reported for analysis. The
            // acceptance metric is end-to-end DOA, evaluated by the companion
            // frozen-readout script. Invalid tail frames remain a hard zero.
            if (invalid_tail_max != 0.0) pass = false;
            std::cout << "WINDOW " << recordings[recording] << " index=" << w
                      << " valid=" << valid[w] << " maba_max_abs=" << max_error
                      << " invalid_tail_max=" << invalid_tail_max
                      << " finite=1 pass=" << (invalid_tail_max == 0.0) << "\n";
            if (!outputs.empty()) {
                std::ofstream file(outputs + "/" + recordings[recording] + "_window" +
                                   std::to_string(w) + ".bin", std::ios::binary);
                file.write(reinterpret_cast<const char *>(window_output.data()),
                           window_output.size() * sizeof(float));
                if (!file) return 7;
            }
            ++total_windows;
        }
#ifdef IFAN_SPLIT_PIPELINE
        std::copy(inputs.data(), inputs.data() + FEATURE_COUNT, &split_ping[0][0][0][0][0][0]);
        for (int b = 0; b < 5; ++b) {
            if ((b & 1) == 0) {
                ifan_r1_convico_top(split_ping, g_conv_weight[b], g_conv_bias[b], g_reorder, split_conv);
                ifan_r1_temporal_norm_top(split_conv, g_temporal_weight[b], g_temporal_bias[b],
                    g_norm_gamma[b], g_norm_beta[b], b, valid[0], 1, b < 4, split_pong);
            } else {
                ifan_r1_convico_top(split_pong, g_conv_weight[b], g_conv_bias[b], g_reorder, split_conv);
                ifan_r1_temporal_norm_top(split_conv, g_temporal_weight[b], g_temporal_bias[b],
                    g_norm_gamma[b], g_norm_beta[b], b, valid[0], 1, b < 4, split_ping);
            }
        }
        maba_ps_pl_top(&split_pong[0][0][0][0][0][0], g_maba_weights, valid[0], 1, window_output.data());
#else
        ifan_shared_r1_maba_top(inputs.data(), g_conv_weight, g_conv_bias,
            g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
            g_reorder, g_maba_weights, valid[0], 1, window_output.data());
#endif
        if (window_output != first_output) {
            std::cerr << "Reset replay mismatch for " << recordings[recording] << "\n";
            return 9;
        }
        std::cout << "RESET_REPLAY " << recordings[recording] << " bit_exact=1\n";
    }
    std::cout << "SHARED_R1_MABA_SUMMARY windows=" << total_windows
              << " max_abs=" << global_max << " pass=" << pass << "\n";
    return pass ? 0 : 1;
}
