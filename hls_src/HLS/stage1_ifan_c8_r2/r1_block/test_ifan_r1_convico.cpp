#include "ifan_r1_convico_top.hpp"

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
static data_t g_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
static data_t g_bias[IFAN_BRANCH_CHANNELS];
static int g_reorder[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2];
#ifdef IFAN_R1_GENERIC_INDEX
static int g_kernel_idx[8][6][8][6][9][4];
#endif
static void run_conv() {
#ifdef IFAN_R1_GENERIC_INDEX
    ifan_r1_convico_indexed_top(g_input, g_weight, g_bias, g_kernel_idx, g_reorder, g_output);
#else
    ifan_r1_convico_top(g_input, g_weight, g_bias, g_reorder, g_output);
#endif
}
#ifdef IFAN_QUICK_COSIM
static const int TEST_BLOCK_COUNT = 1;
static const int TEST_WINDOW_COUNT = 2;
#else
static const int TEST_BLOCK_COUNT = IFAN_R1_BLOCK_COUNT;
static const int TEST_WINDOW_COUNT = 4;
#endif

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: test_ifan_r1_convico FIXTURE_ROOT [OUTPUT_ROOT]\n";
        return 2;
    }
    const std::string root = argv[1] + std::string("/r1_blocks_task1/");
    std::vector<data_t> input(COUNT), expected(COUNT), output(COUNT);
    std::vector<int> valid(4);
    double global_max = 0.0;
    bool pass = true;
    int calls = 0;
    for (int b = 0; b < TEST_BLOCK_COUNT; ++b) {
        const std::string dir = root + BLOCKS[b] + "/";
        if (!read_exact(dir + "conv_weight.bin", &g_weight[0][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS) ||
            !read_exact(dir + "conv_bias.bin", g_bias, IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "reorder_r1.bin", &g_reorder[0][0][0][0], IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2))) return 3;
        if (b == 0 && !read_exact(dir + "valid_frames.bin", valid.data(), valid.size())) return 4;
#ifdef IFAN_R1_GENERIC_INDEX
        if (!read_exact(dir + "kernel_idx_main.bin", &g_kernel_idx[0][0][0][0][0][0],
                        8 * 6 * 8 * 6 * 9 * 4)) return 8;
#endif
#ifdef IFAN_FRAME_STREAM_TEST
        for (int w = 0; w < TEST_WINDOW_COUNT; ++w) {
            std::ifstream input_file(dir + "input.bin", std::ios::binary);
            input_file.seekg(std::streamoff(w * COUNT * sizeof(data_t)));
            if (!input_file.read(reinterpret_cast<char *>(input.data()), COUNT * sizeof(data_t))) return 5;
            std::ifstream expected_file(dir + "conv.bin", std::ios::binary);
            expected_file.seekg(std::streamoff(w * COUNT * sizeof(data_t)));
            if (!expected_file.read(reinterpret_cast<char *>(expected.data()), COUNT * sizeof(data_t))) return 6;
            for (int frame = 0; frame < valid[w]; ++frame) {
                std::fill(&g_input[0][0][0][0][0][0],
                          &g_input[0][0][0][0][0][0] + COUNT, data_t(0));
                std::copy(input.begin() + frame * (COUNT / IFAN_STAGE1_T),
                          input.begin() + (frame + 1) * (COUNT / IFAN_STAGE1_T),
                          &g_input[0][0][0][0][0][0]);
                run_conv();
                double max_error = 0.0;
                for (int i = 0; i < COUNT / IFAN_STAGE1_T; ++i) {
                    const double got = (&g_output[0][0][0][0][0][0])[i];
                    const double want = expected[frame * (COUNT / IFAN_STAGE1_T) + i];
                    if (!std::isfinite(got)) return 7;
                    max_error = std::max(max_error, std::abs(got - want));
                }
                global_max = std::max(global_max, max_error);
                if (max_error > 1e-3) pass = false;
                std::cout << "CONV_FRAME block=" << BLOCKS[b] << " window=" << w
                          << " frame=" << frame << " valid=1 max_abs=" << max_error
                          << " pass=" << (max_error <= 1e-3) << "\n";
                ++calls;
                if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) {
                    w = TEST_WINDOW_COUNT;
                    break;
                }
            }
            if (IFAN_FRAME_STREAM_LIMIT > 0 && calls >= IFAN_FRAME_STREAM_LIMIT) break;
        }
#else
        for (int w = 0; w < TEST_WINDOW_COUNT; ++w) {
            std::ifstream input_file(dir + "input.bin", std::ios::binary);
            input_file.seekg(std::streamoff(w * COUNT * sizeof(data_t)));
            if (!input_file.read(reinterpret_cast<char *>(input.data()), COUNT * sizeof(data_t))) return 5;
            std::ifstream expected_file(dir + "conv.bin", std::ios::binary);
            expected_file.seekg(std::streamoff(w * COUNT * sizeof(data_t)));
            if (!expected_file.read(reinterpret_cast<char *>(expected.data()), COUNT * sizeof(data_t))) return 6;
            std::copy(input.begin(), input.end(), &g_input[0][0][0][0][0][0]);
            run_conv();
            std::copy(&g_output[0][0][0][0][0][0], &g_output[0][0][0][0][0][0] + COUNT, output.begin());
            double max_error = 0.0;
            for (int i = 0; i < COUNT; ++i) {
                const int frame = i / (IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1);
                const double got = output[i];
                if (!std::isfinite(got)) return 7;
                if (frame >= valid[w]) continue;
                const double error = std::abs(got - expected[i]);
                max_error = std::max(max_error, error);
            }
            global_max = std::max(global_max, max_error);
            if (max_error > 1e-3) pass = false;
            std::cout << "CONV block=" << BLOCKS[b] << " window=" << w
                      << " max_abs=" << max_error << " pass=" << (max_error <= 1e-3) << "\n";
            if (argc == 3) {
                const std::string path = std::string(argv[2]) + "/" + BLOCKS[b] +
                    "_window" + std::to_string(w) + ".bin";
                std::ofstream file(path.c_str(), std::ios::binary);
                file.write(reinterpret_cast<const char *>(output.data()), COUNT * sizeof(data_t));
                if (!file) return 9;
            }
            ++calls;
        }
#endif
    }
#ifdef IFAN_FRAME_STREAM_TEST
    std::cout << "R1_CONVICO_FRAME_STREAM_SUMMARY calls=" << calls
              << " max_abs=" << global_max << " pass=" << pass << "\n";
#else
    std::cout << "R1_CONVICO_SUMMARY calls=" << calls << " max_abs=" << global_max
              << " pass=" << pass << "\n";
#endif
    return pass ? 0 : 1;
}
