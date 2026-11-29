#include "ifan_r1_block.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static data_t g_input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_conv_expected[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_temporal_expected[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_norm_expected[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_output_expected[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_conv_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_KERNEL_NEIGHBORS];
static data_t g_conv_bias[IFAN_BRANCH_CHANNELS];
static data_t g_temporal_weight[IFAN_BRANCH_CHANNELS][IFAN_BRANCH_CHANNELS][IFAN_TEMPORAL_KERNEL];
static data_t g_temporal_bias[IFAN_BRANCH_CHANNELS];
static data_t g_norm_gamma[IFAN_BRANCH_CHANNELS];
static data_t g_norm_beta[IFAN_BRANCH_CHANNELS];
static int g_kernel_idx_main[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][9][4];
static int g_reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2];
static data_t g_history[IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_conv[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_temporal[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_norm[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
#ifndef IFAN_R1_CSIM_TOLERANCE
#define IFAN_R1_CSIM_TOLERANCE 1e-5
#endif

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

static double compare_tensor(const char *name, const data_t *actual, const data_t *expected,
                             std::size_t count, double tolerance) {
    double max_error = 0.0;
    double squared_error = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            std::cerr << "FAIL non-finite at " << name << " index=" << i << "\n";
            return 1e30;
        }
        const double error = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        max_error = error > max_error ? error : max_error;
        squared_error += error * error;
    }
    const double rmse = std::sqrt(squared_error / static_cast<double>(count));
    std::cout << name << " max=" << max_error << " rmse=" << rmse << "\n";
    if (max_error > tolerance) {
        std::cerr << "FAIL " << name << " exceeds " << tolerance << "\n";
    }
    return max_error;
}

static bool verify_compact_kernel_geometry() {
    static const signed char tap_index[IFAN_R_FULL][9] = {
        {5, 4, -1, 6, 0, 3, -1, 1, 2},
        {4, 3, -1, 5, 0, 2, -1, 6, 1},
        {3, 2, -1, 4, 0, 1, -1, 5, 6},
        {2, 1, -1, 3, 0, 6, -1, 4, 5},
        {1, 6, -1, 2, 0, 5, -1, 3, 4},
        {6, 5, -1, 1, 0, 4, -1, 2, 3}
    };
    for (int co = 0; co < IFAN_BRANCH_CHANNELS; ++co)
        for (int ro = 0; ro < IFAN_R_FULL; ++ro)
            for (int ci = 0; ci < IFAN_BRANCH_CHANNELS; ++ci)
                for (int ri = 0; ri < IFAN_R_FULL; ++ri)
                    for (int k = 0; k < 9; ++k) {
                        const int *entry = g_kernel_idx_main[co][ro][ci][ri][k];
                        const int expected_ri = (ri - ro + IFAN_R_FULL) % IFAN_R_FULL;
                        if (entry[0] != co || entry[1] != ci || entry[2] != expected_ri ||
                            entry[3] != tap_index[ro][k]) {
                            std::cerr << "Compact ConvIco map mismatch at co=" << co << " ro=" << ro
                                      << " ci=" << ci << " ri=" << ri << " tap=" << k << "\n";
                            return false;
                        }
                    }
    std::cout << "COMPACT_GEOMETRY entries=20736 pass=1 index_bytes="
              << sizeof(g_kernel_idx_main) << " map_bytes=" << sizeof(tap_index) << "\n";
    return true;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ifan_r1_block FIXTURE_DIR\n";
        return 2;
    }
    const std::string dir = argv[1];
    const std::size_t feature_count = sizeof(g_input) / sizeof(data_t);
    const std::size_t conv_weight_count = sizeof(g_conv_weight) / sizeof(data_t);
    const std::size_t temporal_weight_count = sizeof(g_temporal_weight) / sizeof(data_t);
    const std::size_t geometry_count = sizeof(g_kernel_idx_main) / sizeof(int);
    const std::size_t reorder_count = sizeof(g_reorder_r1) / sizeof(int);
    if (!read_exact(dir + "/conv_weight.bin", &g_conv_weight[0][0][0][0], conv_weight_count) ||
        !read_exact(dir + "/conv_bias.bin", &g_conv_bias[0], IFAN_BRANCH_CHANNELS) ||
        !read_exact(dir + "/temporal_weight.bin", &g_temporal_weight[0][0][0], temporal_weight_count) ||
        !read_exact(dir + "/temporal_bias.bin", &g_temporal_bias[0], IFAN_BRANCH_CHANNELS) ||
        !read_exact(dir + "/norm_gamma.bin", &g_norm_gamma[0], IFAN_BRANCH_CHANNELS) ||
        !read_exact(dir + "/norm_beta.bin", &g_norm_beta[0], IFAN_BRANCH_CHANNELS) ||
        !read_exact(dir + "/kernel_idx_main.bin", &g_kernel_idx_main[0][0][0][0][0][0], geometry_count) ||
        !read_exact(dir + "/reorder_r1.bin", &g_reorder_r1[0][0][0][0], reorder_count)) {
        std::cerr << "Missing or invalid R1 block fixture in " << dir << "\n";
        return 3;
    }
    if (!verify_compact_kernel_geometry()) return 5;
    int valid_frames[4] = {IFAN_STAGE1_T, IFAN_STAGE1_T, IFAN_STAGE1_T, 0};
    std::ifstream valid_file((dir + "/valid_frames.bin").c_str(), std::ios::binary);
    if (!valid_file.read(reinterpret_cast<char *>(valid_frames), sizeof(valid_frames))) return 4;
    const bool apply_relu = std::string(dir).find("/final") == std::string::npos;
    const std::size_t tensor_count = feature_count;

    for (int window = 0; window < 4; ++window) {
        // Fixture tensors are window-major; read each window directly.
        const std::size_t window_bytes = tensor_count * sizeof(data_t);
        std::ifstream in(dir + "/input.bin", std::ios::binary);
        std::ifstream conv(dir + "/conv.bin", std::ios::binary);
        std::ifstream temporal(dir + "/temporal.bin", std::ios::binary);
        std::ifstream norm(dir + "/norm.bin", std::ios::binary);
        std::ifstream output(dir + "/output.bin", std::ios::binary);
        in.seekg(static_cast<std::streamoff>(window) * window_bytes);
        conv.seekg(static_cast<std::streamoff>(window) * window_bytes);
        temporal.seekg(static_cast<std::streamoff>(window) * window_bytes);
        norm.seekg(static_cast<std::streamoff>(window) * window_bytes);
        output.seekg(static_cast<std::streamoff>(window) * window_bytes);
        if (!in.read(reinterpret_cast<char *>(&g_input[0][0][0][0][0][0]), window_bytes) ||
            !conv.read(reinterpret_cast<char *>(&g_conv_expected[0][0][0][0][0][0]), window_bytes) ||
            !temporal.read(reinterpret_cast<char *>(&g_temporal_expected[0][0][0][0][0][0]), window_bytes) ||
            !norm.read(reinterpret_cast<char *>(&g_norm_expected[0][0][0][0][0][0]), window_bytes) ||
            !output.read(reinterpret_cast<char *>(&g_output_expected[0][0][0][0][0][0]), window_bytes)) return 6;

        ifan_r1_block_top(g_input, g_conv_weight, g_conv_bias, g_temporal_weight, g_temporal_bias,
            g_norm_gamma, g_norm_beta, g_reorder_r1, valid_frames[window],
            window == 0, apply_relu ? 1 : 0, g_history, g_conv, g_temporal, g_norm, g_output);

        const double conv_error = compare_tensor("conv", &g_conv[0][0][0][0][0][0],
            &g_conv_expected[0][0][0][0][0][0], tensor_count, IFAN_R1_CSIM_TOLERANCE);
        const double temporal_error = compare_tensor("temporal", &g_temporal[0][0][0][0][0][0],
            &g_temporal_expected[0][0][0][0][0][0], tensor_count, IFAN_R1_CSIM_TOLERANCE);
        const double norm_error = compare_tensor("norm", &g_norm[0][0][0][0][0][0],
            &g_norm_expected[0][0][0][0][0][0], tensor_count, IFAN_R1_CSIM_TOLERANCE);
        const double output_error = compare_tensor("output", &g_output[0][0][0][0][0][0],
            &g_output_expected[0][0][0][0][0][0], tensor_count, IFAN_R1_CSIM_TOLERANCE);
        if (conv_error > IFAN_R1_CSIM_TOLERANCE || temporal_error > IFAN_R1_CSIM_TOLERANCE ||
            norm_error > IFAN_R1_CSIM_TOLERANCE || output_error > IFAN_R1_CSIM_TOLERANCE) return 7;
        std::cout << "R1_WINDOW " << window << " valid=" << valid_frames[window] << " pass=1\n";
    }
    std::cout << "R1_BLOCK_SUMMARY windows=4 pass=1\n";
    return 0;
}
