#include "ifan_r1_shared_engine_top.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static const int COUNT = IFAN_STAGE1_T * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1;
static const char *BLOCKS[IFAN_R1_BLOCK_COUNT] = {"fusion0", "fusion1", "fusion2", "fusion3", "final"};
static data_t g_conv_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
static data_t g_conv_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_temporal_weight[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
static data_t g_temporal_bias[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_gamma[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static data_t g_norm_beta[IFAN_R1_BLOCK_COUNT][IFAN_BRANCH_CHANNELS];
static int g_reorder[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2];

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ifan_r1_shared_engine FIXTURE_ROOT\n";
        return 2;
    }
    const std::string root = argv[1] + std::string("/r1_blocks_task1/");
    std::vector<std::vector<float> > inputs(IFAN_R1_BLOCK_COUNT), expected(IFAN_R1_BLOCK_COUNT);
    std::vector<int> valid(4);
    for (int b = 0; b < IFAN_R1_BLOCK_COUNT; ++b) {
        const std::string dir = root + BLOCKS[b] + "/";
        if (!read_exact(dir + "conv_weight.bin", &g_conv_weight[b][0][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_KERNEL_NEIGHBORS) ||
            !read_exact(dir + "conv_bias.bin", g_conv_bias[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "temporal_weight.bin", &g_temporal_weight[b][0][0][0], IFAN_BRANCH_CHANNELS * IFAN_BRANCH_CHANNELS * IFAN_TEMPORAL_KERNEL) ||
            !read_exact(dir + "temporal_bias.bin", g_temporal_bias[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_gamma.bin", g_norm_gamma[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "norm_beta.bin", g_norm_beta[b], IFAN_BRANCH_CHANNELS) ||
            !read_exact(dir + "reorder_r1.bin", &g_reorder[0][0][0][0], IFAN_R_FULL * IFAN_CHARTS * (IFAN_H_R1 + 2) * (IFAN_W_R1 + 2))) {
            std::cerr << "Missing R1 parameter fixture for " << BLOCKS[b] << "\n";
            return 3;
        }
        std::vector<float> actual_input(4 * COUNT), actual_output(4 * COUNT);
        if (!read_exact(dir + "input.bin", actual_input.data(), actual_input.size()) ||
            !read_exact(dir + "output.bin", actual_output.data(), actual_output.size())) {
            std::cerr << "Missing four-window tensor fixture for " << BLOCKS[b] << "\n";
            return 4;
        }
        inputs[b].swap(actual_input);
        expected[b].swap(actual_output);
        if (b == 0 && !read_exact(dir + "valid_frames.bin", valid.data(), valid.size())) return 5;
    }

    std::vector<float> output(COUNT);
    double global_max = 0.0;
    bool pass = true;
    for (int b = 0; b < IFAN_R1_BLOCK_COUNT; ++b) {
        for (int w = 0; w < 4; ++w) {
            const float *in = inputs[b].data() + w * COUNT;
            ifan_r1_shared_engine_top(in, g_conv_weight, g_conv_bias,
                g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
                g_reorder, b, valid[w], w == 0, b < 4, output.data());
            double max_error = 0.0;
            double invalid_max = 0.0;
            for (int i = 0; i < COUNT; ++i) {
                const int frame = i / (IFAN_BRANCH_CHANNELS * IFAN_R_FULL * IFAN_CHARTS * IFAN_H_R1 * IFAN_W_R1);
                const double got = output[i];
                if (!std::isfinite(got)) return 6;
                const double ref = expected[b][w * COUNT + i];
                const double error = std::abs(got - ref);
                if (error > max_error) max_error = error;
                if (frame >= valid[w] && std::abs(got) > invalid_max) invalid_max = std::abs(got);
            }
            if (max_error > global_max) global_max = max_error;
            if (max_error > 2e-3 || invalid_max != 0.0) pass = false;
            std::cout << "R1 block=" << BLOCKS[b] << " window=" << w
                      << " valid=" << valid[w] << " max_abs=" << max_error
                      << " invalid_tail_max=" << invalid_max
                      << " pass=" << (max_error <= 2e-3 && invalid_max == 0.0) << "\n";
        }
    }

    // Re-enter a dirty engine with reset asserted and verify the first-window
    // output is restored, proving that the selected block history is cleared.
    const float *first_input = inputs[0].data();
    ifan_r1_shared_engine_top(first_input, g_conv_weight, g_conv_bias,
        g_temporal_weight, g_temporal_bias, g_norm_gamma, g_norm_beta,
        g_reorder, 0, valid[0], 1, 1, output.data());
    double reset_max = 0.0;
    for (int i = 0; i < COUNT; ++i) {
        const double error = std::abs(double(output[i]) - expected[0][i]);
        if (error > reset_max) reset_max = error;
    }
    if (reset_max > 2e-3) pass = false;
    std::cout << "R1_RESET_REPLAY max_abs=" << reset_max << " pass=" << (reset_max <= 2e-3) << "\n";
    std::cout << "R1_SHARED_ENGINE_SUMMARY windows=20 max_abs=" << global_max
              << " reset_replay_max_abs=" << reset_max << " pass=" << pass << "\n";
    return pass ? 0 : 1;
}
