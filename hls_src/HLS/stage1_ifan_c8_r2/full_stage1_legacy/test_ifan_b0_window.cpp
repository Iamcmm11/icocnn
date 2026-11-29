#include "ifan_b0_window.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

static data_t g_input[2][2][IFAN_STAGE1_T][IFAN_CHARTS][IFAN_H_R2][IFAN_W_R2];
static IfanStage1Weights g_stage_weights;
static int g_reorder_r2_stem[1][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2];
static int g_reorder_r2_main[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R2 + 2][IFAN_W_R2 + 2];
static int g_reorder_r1[IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1 + 2][IFAN_W_R1 + 2];
static int g_kernel_idx_stem[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][1][1][9][4];
static int g_kernel_idx_main[IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][9][4];
static float g_maba_weights[maba_window::WCOUNT];
static PostMabaWeights g_post_weights;
static data_t g_backbone_history[5][IFAN_TEMPORAL_KERNEL - 1][IFAN_BRANCH_CHANNELS][IFAN_R_FULL][IFAN_CHARTS][IFAN_H_R1][IFAN_W_R1];
static float g_maba_state[maba_window::STATE_COUNT];
static float g_maba_conv_history[maba_window::HISTORY_COUNT];
static data_t g_output[IFAN_STAGE1_T][IFAN_COORD_DIMS];
static data_t g_reference[12][IFAN_COORD_DIMS];
static int g_valid_frames = 0;

template <typename T>
static bool read_exact(const std::string &path, T *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(T))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ifan_b0_window DATA_DIR\n";
        return 2;
    }
    const std::string dir = argv[1];
    static_assert(sizeof(IfanStage1Weights) % sizeof(float) == 0, "stage weight struct must be packed floats");
    if (!read_exact(dir + "/input.bin", &g_input[0][0][0][0][0][0], 2 * 2 * IFAN_STAGE1_T * IFAN_CHARTS * IFAN_H_R2 * IFAN_W_R2) ||
        !read_exact(dir + "/stage1_weights.bin", reinterpret_cast<float *>(&g_stage_weights), sizeof(g_stage_weights) / sizeof(float)) ||
        !read_exact(dir + "/maba_weights.bin", g_maba_weights, maba_window::WCOUNT) ||
        !read_exact(dir + "/post_weights.bin", reinterpret_cast<float *>(&g_post_weights), sizeof(g_post_weights) / sizeof(float)) ||
        !read_exact(dir + "/coords.bin", &g_reference[0][0], 12 * IFAN_COORD_DIMS) ||
        !read_exact(dir + "/valid_frames.bin", &g_valid_frames, 1)) {
        std::cerr << "Missing or invalid full-chain smoke bundle in " << dir << "\n";
        return 3;
    }

    // The geometry file is a concatenation of distinct arrays; re-read each
    // segment at its exact offset to avoid relying on struct packing.
    std::ifstream geometry(dir + "/geometry.bin", std::ios::binary);
    if (!geometry) return 4;
    geometry.read(reinterpret_cast<char *>(g_reorder_r2_stem), sizeof(g_reorder_r2_stem));
    geometry.read(reinterpret_cast<char *>(g_reorder_r2_main), sizeof(g_reorder_r2_main));
    geometry.read(reinterpret_cast<char *>(g_reorder_r1), sizeof(g_reorder_r1));
    geometry.read(reinterpret_cast<char *>(g_kernel_idx_stem), sizeof(g_kernel_idx_stem));
    geometry.read(reinterpret_cast<char *>(g_kernel_idx_main), sizeof(g_kernel_idx_main));
    if (!geometry || geometry.peek() != EOF) return 5;

    for (int window = 0; window < 2; ++window) {
        data_t window_input[2][IFAN_STAGE1_T][IFAN_CHARTS][IFAN_H_R2][IFAN_W_R2];
        for (int c = 0; c < 2; ++c)
            for (int t = 0; t < IFAN_STAGE1_T; ++t)
                for (int ch = 0; ch < IFAN_CHARTS; ++ch)
                    for (int h = 0; h < IFAN_H_R2; ++h)
                        for (int w = 0; w < IFAN_W_R2; ++w)
                            window_input[c][t][ch][h][w] = g_input[c][window][t][ch][h][w];
        const int valid = g_valid_frames - window * IFAN_STAGE1_T > IFAN_STAGE1_T ? IFAN_STAGE1_T :
            (g_valid_frames - window * IFAN_STAGE1_T > 0 ? g_valid_frames - window * IFAN_STAGE1_T : 0);
        ifan_b0_window_top(window_input, g_stage_weights, g_reorder_r2_stem,
            g_reorder_r2_main, g_reorder_r1, g_kernel_idx_stem, g_kernel_idx_main,
            g_maba_weights, g_post_weights, valid, window == 0,
            g_backbone_history, g_maba_state, g_maba_conv_history, g_output);
        double full_error = 0.0;
        for (int t = 0; t < IFAN_STAGE1_T; ++t)
            for (int d = 0; d < IFAN_COORD_DIMS; ++d) {
                const int frame = window * IFAN_STAGE1_T + t;
                if (frame >= g_valid_frames) {
                    if (g_output[t][d] != 0.0f) {
                        std::cerr << "FAIL invalid tail is nonzero at frame=" << frame << " dim=" << d << "\n";
                        return 7;
                    }
                    continue;
                }
                const double error = std::fabs(double(g_output[t][d]) - g_reference[frame][d]);
                if (!std::isfinite(g_output[t][d]) || error > 5e-4) {
                    std::cerr << "FAIL window=" << window << " t=" << t << " dim=" << d
                              << " actual=" << g_output[t][d]
                              << " expected=" << g_reference[frame][d]
                              << " abs_error=" << error << "\n";
                    return 6;
                }
                if (error > full_error) full_error = error;
            }
        std::cout << "CHAIN_WINDOW " << window << " full_max=" << full_error << " pass=" << (full_error <= 5e-4) << "\n";
        if (full_error > 5e-4) return 6;
    }
    std::cout << "CHAIN_SUMMARY frames=12 max_coord_abs_gate=5e-4 pass=1\n";
    return 0;
}
