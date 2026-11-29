#include "ifan_r1_temporal_norm_top.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr int FRAME_COUNT =
    IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1;
static const char *BLOCKS[IFAN_R1_BLOCK_COUNT] = {"fusion0", "fusion1", "fusion2", "fusion3", "final"};
static data_t input[1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t output[1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t temporal_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
static data_t temporal_bias[IFAN_BRANCH_CHANNELS];
static data_t gamma[IFAN_BRANCH_CHANNELS];
static data_t beta[IFAN_BRANCH_CHANNELS];

#ifndef IFAN_FRAME_STREAM_LIMIT
#define IFAN_FRAME_STREAM_LIMIT 0
#endif

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

template <typename T>
static bool read_frame(const std::string &path, int frame, T *dst) {
    std::ifstream file(path.c_str(), std::ios::binary);
    if (!file) return false;
    file.seekg(std::streamoff(frame * FRAME_COUNT * sizeof(T)));
    return bool(file.read(reinterpret_cast<char *>(dst), FRAME_COUNT * sizeof(T)));
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string root = argv[1] + std::string("/r1_blocks_task1/");
    int valid[4] = {};
    if (!read_exact(root + "fusion0/valid_frames.bin", valid, 4)) return 3;
    const int blocks =
#ifdef IFAN_QUICK_COSIM
        1;
#else
        IFAN_R1_BLOCK_COUNT;
#endif
    int calls = 0;
    double global_max = 0.0;
    bool pass = true;
    for (int b = 0; b < blocks; ++b) {
        const std::string dir = root + BLOCKS[b] + "/";
        if (!read_exact(dir + "temporal_weight.bin", &temporal_weight[0][0][0],
                        IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL) ||
            !read_exact(dir + "temporal_bias.bin", temporal_bias, IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_gamma.bin", gamma, IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_beta.bin", beta, IFAN_BRANCH_CHANNELS)) return 4;
        bool zero_probe_done = false;
        for (int w = 0; w < 4; ++w) {
            for (int f = 0; f < valid[w]; ++f) {
                std::vector<data_t> expected(FRAME_COUNT);
                if (!read_frame(dir + "conv.bin", w * 6 + f, &input[0][0][0][0][0][0]) ||
                    !read_frame(dir + "output.bin", w * 6 + f, expected.data())) return 5;
                const bool reset = (w == 0 && f == 0);
                ifan_r1_temporal_norm_top(input, temporal_weight, temporal_bias,
                    gamma, beta, b, 1, reset, b < 4, output);
                double error = 0.0;
                for (int i = 0; i < FRAME_COUNT; ++i) {
                    const double got = (&output[0][0][0][0][0][0])[i];
                    if (!std::isfinite(got)) return 6;
                    error = std::max(error, std::abs(got - expected[i]));
                }
                global_max = std::max(global_max, error);
                if (error > 1e-3) pass = false;
                ++calls;
                if (!zero_probe_done && calls == 2) {
                    std::fill(&input[0][0][0][0][0][0],
                              &input[0][0][0][0][0][0] + FRAME_COUNT, data_t(17));
                    ifan_r1_temporal_norm_top(input, temporal_weight, temporal_bias,
                        gamma, beta, b, 0, 0, b < 4, output);
                    bool zero = true;
                    for (int i = 0; i < FRAME_COUNT; ++i)
                        zero = zero && (&output[0][0][0][0][0][0])[i] == 0.0f;
                    if (!zero) pass = false;
                    zero_probe_done = true;
                }
                std::cout << "TEMP_T1 block=" << BLOCKS[b] << " frame=" << w * 6 + f
                          << " max_abs=" << error << "\n";
                if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) {
                    w = 4;
                    break;
                }
            }
            if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) break;
        }
    }
    std::cout << "TEMP_T1_SUMMARY calls=" << calls << " max_abs=" << global_max
              << " valid_zero=" << (pass ? 1 : 0) << " pass=" << pass << "\n";
    return pass ? 0 : 1;
}
