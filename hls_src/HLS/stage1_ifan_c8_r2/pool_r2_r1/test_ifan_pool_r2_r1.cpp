#include "ifan_pool_r2_r1.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

static data_t g_input[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2][IFAN_W_R2];
static int g_reorder[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2];
static data_t g_expected[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static data_t g_output[IFAN_STAGE1_T][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

static bool load_fixture(const std::string &path) {
    return read_exact(path + "/input.bin", &g_input[0][0][0][0][0][0],
                      sizeof(g_input) / sizeof(data_t)) &&
           read_exact(path + "/reorder.bin", &g_reorder[0][0][0][0],
                      sizeof(g_reorder) / sizeof(int)) &&
           read_exact(path + "/expected.bin", &g_expected[0][0][0][0][0][0],
                      sizeof(g_expected) / sizeof(data_t));
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ifan_pool_r2_r1 FIXTURE_DIR\n";
        return 2;
    }
    if (!load_fixture(argv[1])) {
        std::cerr << "Missing or invalid PoolIco fixture in " << argv[1] << "\n";
        return 3;
    }
    ifan_pool_r2_r1_top(g_input, g_reorder, g_output);

    double max_error = 0.0;
    double squared_error = 0.0;
    std::size_t count = 0;
    for (int t = 0; t < IFAN_STAGE1_T; ++t)
        for (int c = 0; c < IFAN_BRANCH_CHANNELS; ++c)
            for (int r = 0; r < IFAN_R_FULL; ++r)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R1; ++h)
                        for (int w = 0; w < IFAN_W_R1; ++w) {
                            const double actual = g_output[t][c][r][ch][h][w];
                            const double expected = g_expected[t][c][r][ch][h][w];
                            if (!std::isfinite(actual) || !std::isfinite(expected)) return 4;
                            const double error = std::fabs(actual - expected);
                            max_error = error > max_error ? error : max_error;
                            squared_error += error * error;
                            ++count;
                        }
    const double rmse = std::sqrt(squared_error / static_cast<double>(count));
    std::cout << "PoolIco R2->R1 max_error=" << max_error << " rmse=" << rmse << "\n";
    if (max_error > 1e-5 || rmse > 1e-6) {
        std::cerr << "FAIL PoolIco golden alignment\n";
        return 5;
    }
    std::cout << "PASS\n";
    return 0;
}
