#include "ifan_r1_temporal_norm_top.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef IFAN_FRAME_STREAM_LIMIT
#define IFAN_FRAME_STREAM_LIMIT 0
#endif

static const int COUNT = IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1;
static const char *BLOCKS[IFAN_R1_BLOCK_COUNT] = {"fusion0", "fusion1", "fusion2", "fusion3", "final"};
static data_t g_input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
static data_t g_temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
#ifdef IFAN_QUICK_COSIM
static const int TEST_BLOCK_COUNT = 1;
static const int TEST_WINDOW_COUNT = 2;
#else
static const int TEST_BLOCK_COUNT = IFAN_R1_BLOCK_COUNT;
static const int TEST_WINDOW_COUNT = 4;
#endif

template <typename T>
static bool read_window(const std::string &path, int window, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    if (!file) return false;
    file.seekg(std::streamoff(window * count * sizeof(T)));
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T)));
}

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ifan_r1_temporal_norm FIXTURE_ROOT\n";
        return 2;
    }
    const std::string root = argv[1] + std::string("/r1_blocks_task1/");
    std::vector<data_t> conv(COUNT), expected(COUNT), output(COUNT);
    std::vector<int> valid(4);
    if (!read_exact(root + "fusion0/valid_frames.bin", valid.data(), valid.size())) return 3;
    double global_max = 0.0;
    bool pass = true;
    int calls = 0;
    for (int b = 0; b < TEST_BLOCK_COUNT; ++b) {
        const std::string dir = root + BLOCKS[b] + "/";
        if (!read_exact(dir + "temporal_weight.bin", &g_temporal_weight[b][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL) ||
            !read_exact(dir + "temporal_bias.bin", g_temporal_bias[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_gamma.bin", g_norm_gamma[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_beta.bin", g_norm_beta[b], IFAN_BRANCH_CHANNELS)) return 4;
#ifdef IFAN_FRAME_STREAM_TEST
        bool valid_zero_probe_done = false;
        for (int w = 0; w < TEST_WINDOW_COUNT; ++w) {
            if (!read_window(dir + "conv.bin", w, conv.data(), COUNT) ||
                !read_window(dir + "output.bin", w, expected.data(), COUNT)) return 5;
            for (int frame = 0; frame < valid[w]; ++frame) {
                std::fill(&g_input[0][0][0][0][0][0],
                          &g_input[0][0][0][0][0][0] + COUNT, data_t(0));
                std::copy(conv.begin() + frame * (COUNT / IFAN_STAGE1_T),
                          conv.begin() + (frame + 1) * (COUNT / IFAN_STAGE1_T),
                          &g_input[0][0][0][0][0][0]);
                const bool reset = (w == 0 && frame == 0);
                ifan_r1_temporal_norm_top(g_input, g_temporal_weight[b], g_temporal_bias[b],
                    g_norm_gamma[b], g_norm_beta[b], b, 1, reset, b < 4, g_output);
                double max_error = 0.0;
                for (int i = 0; i < COUNT / IFAN_STAGE1_T; ++i) {
                    const double got = (&g_output[0][0][0][0][0][0])[i];
                    const double want = expected[frame * (COUNT / IFAN_STAGE1_T) + i];
                    if (!std::isfinite(got)) return 6;
                    max_error = std::max(max_error, std::abs(got - want));
                }
                global_max = std::max(global_max, max_error);
                if (max_error > 1e-3) pass = false;
                std::cout << "TEMP_NORM_FRAME block=" << BLOCKS[b] << " window=" << w
                          << " frame=" << frame << " valid=1 max_abs=" << max_error
                          << " pass=" << (max_error <= 1e-3) << "\n";
                ++calls;

                if (!valid_zero_probe_done && frame == 1) {
                    std::fill(&g_input[0][0][0][0][0][0],
                              &g_input[0][0][0][0][0][0] + COUNT, data_t(17));
                    ifan_r1_temporal_norm_top(g_input, g_temporal_weight[b], g_temporal_bias[b],
                        g_norm_gamma[b], g_norm_beta[b], b, 0, 0, b < 4, g_output);
                    for (int i = 0; i < COUNT; ++i)
                        if (std::fabs((&g_output[0][0][0][0][0][0])[i]) > 1e-7) pass = false;
                    valid_zero_probe_done = true;
                    std::cout << "TEMP_NORM_FRAME valid=0 nonzero_input output_zero="
                              << (pass ? 1 : 0) << "\n";
                }
                if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) {
                    w = TEST_WINDOW_COUNT;
                    break;
                }
            }
            if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) break;
        }
#else
        for (int w = 0; w < TEST_WINDOW_COUNT; ++w) {
            if (!read_window(dir + "conv.bin", w, conv.data(), COUNT) ||
                !read_window(dir + "output.bin", w, expected.data(), COUNT)) return 5;
            std::copy(conv.begin(), conv.end(), &g_input[0][0][0][0][0][0]);
            ifan_r1_temporal_norm_top(g_input, g_temporal_weight[b], g_temporal_bias[b],
                g_norm_gamma[b], g_norm_beta[b], b, valid[w], w == 0, b < 4, g_output);
            std::copy(&g_output[0][0][0][0][0][0], &g_output[0][0][0][0][0][0] + COUNT, output.begin());
            double max_error = 0.0;
            for (int i = 0; i < COUNT; ++i) {
                const int frame = i / (IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1);
                const double got = output[i];
                if (!std::isfinite(got)) return 6;
                const double error = std::abs(got - expected[i]);
                max_error = std::max(max_error, error);
                if (frame >= valid[w] && std::abs(got) > 1e-7) pass = false;
            }
            global_max = std::max(global_max, max_error);
            if (max_error > 1e-3) pass = false;
            std::cout << "TEMP_NORM block=" << BLOCKS[b] << " window=" << w
                      << " max_abs=" << max_error << " pass=" << (max_error <= 1e-3) << "\n";
            ++calls;
        }
#endif
    }
#ifdef IFAN_FRAME_STREAM_TEST
    std::cout << "R1_TEMP_NORM_FRAME_STREAM_SUMMARY calls=" << calls
              << " max_abs=" << global_max << " pass=" << pass << "\n";
#else
    std::cout << "R1_TEMP_NORM_SUMMARY calls=" << calls << " max_abs=" << global_max
              << " pass=" << pass << "\n";
#endif
    return pass ? 0 : 1;
}
