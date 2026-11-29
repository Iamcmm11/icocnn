#include "maba_window.hpp"
#include "maba_fixed_types.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace maba_window;

#ifndef MABA_FULL_FIXED
#define MABA_FULL_FIXED 0
#endif
#ifndef MABA_FRAME_STREAM_TEST
#define MABA_FRAME_STREAM_TEST 0
#endif

#if MABA_FULL_FIXED
static bool layernorm_edge_case_smoke() {
    maba_fixed::FixedWeights weights = {};
    maba_fixed::act_t constant[maba_fixed::D];
    maba_fixed::act_t normalized[maba_fixed::D];
    maba_fixed::act_t near_constant[maba_fixed::D];
    for (int d = 0; d < maba_fixed::D; ++d) {
        weights.gamma[d] = 1;
        weights.beta[d] = 0;
        constant[d] = 1.25;
        near_constant[d] = 1.25 + ((d & 1) ? -0.001 : 0.001);
    }

    const maba_fixed::variance_t zero_variance_inv =
        maba_fixed::inverse_std_from_variance_sum(maba_fixed::variance_acc_t(0));
    if (zero_variance_inv.to_double() < 315.0 || zero_variance_inv.to_double() > 317.0) {
        std::cerr << "LayerNorm epsilon lost at zero variance: inverse_std="
                  << zero_variance_inv.to_double() << "\n";
        return false;
    }

    maba_fixed::normalize(constant, weights, normalized);
    for (int d = 0; d < maba_fixed::D; ++d) {
        if (!std::isfinite(normalized[d].to_double()) || std::fabs(normalized[d].to_double()) > 1e-4) {
            std::cerr << "LayerNorm constant-vector failure at d=" << d << "\n";
            return false;
        }
    }

    maba_fixed::normalize(near_constant, weights, normalized);
    for (int d = 0; d < maba_fixed::D; ++d) {
        const double value = normalized[d].to_double();
        if (!std::isfinite(value) || std::fabs(value) < 0.25 || std::fabs(value) > 0.4) {
            std::cerr << "LayerNorm near-constant-vector failure at d=" << d
                      << " output=" << value << "\n";
            return false;
        }
    }
    const maba_fixed::variance_t high_variance_inv =
        maba_fixed::inverse_std_from_variance_sum(maba_fixed::variance_acc_t(16 * 1900));
    if (!std::isfinite(high_variance_inv.to_double()) ||
        std::fabs(high_variance_inv.to_double() - 1.0 / std::sqrt(1900.0 + 1.0e-5)) > 2.0e-4) {
        std::cerr << "LayerNorm high-variance range failure: inverse_std="
                  << high_variance_inv.to_double() << "\n";
        return false;
    }
    std::cout << "LAYERNORM_EDGE_CASES constant=pass near_constant=pass high_variance=pass epsilon=1e-5\n";
    return true;
}
#endif

static bool read_exact(const std::string &path, float *dst, std::size_t count) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(dst), count * sizeof(float))) && file.peek() == EOF;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: test_window DATA_DIR [max_windows_per_case]\n";
        return 2;
    }
    const std::string dir = argv[1];
#if MABA_FULL_FIXED
    if (!layernorm_edge_case_smoke()) return 9;
#endif
    const int max_windows = argc > 2 ? std::stoi(argv[2]) : 0;
    const int max_scenes = argc > 3 ? std::stoi(argv[3]) : 4;
    std::vector<float> weights(WCOUNT);
    if (!read_exact(dir + "/weights.bin", weights.data(), WCOUNT)) return 3;
    bool pass = true;
    for (int scene = 1; scene <= max_scenes; ++scene) {
        const std::string name = "scene" + std::to_string(scene);
        const std::string input_path = dir + "/" + name + ".input.bin";
        std::ifstream input_file(input_path.c_str(), std::ios::binary | std::ios::ate);
        if (!input_file) return 4;
        const std::size_t bytes = static_cast<std::size_t>(input_file.tellg());
        if (bytes % (C * P * sizeof(float))) return 5;
        const int frames = int(bytes / (C * P * sizeof(float)));
        std::vector<float> input(frames * C * P), expected(frames * C * P);
        std::vector<float> produced(frames * C * P, 0.0f);
        if (!read_exact(input_path, input.data(), input.size()) ||
            !read_exact(dir + "/" + name + ".output.bin", expected.data(), expected.size())) return 6;
        std::vector<float> state(STATE_COUNT, 123.0f), history(HISTORY_COUNT, 123.0f);
        std::vector<float> window_in(COUNT, 0.0f), window_out(COUNT, 0.0f);
        double max_abs = 0.0, squared = 0.0;
        int compared = 0;
#if MABA_FRAME_STREAM_TEST
        const int transaction_step = 1;
        const int transaction_valid = 1;
#else
        const int transaction_step = T;
        const int transaction_valid = T;
#endif
        for (int base = 0, index = 0; base < frames && (!max_windows || index < max_windows);
             base += transaction_step, ++index) {
            const int valid = std::min(transaction_valid, frames - base);
            std::fill(window_in.begin(), window_in.end(), 0.0f);
            for (int t = 0; t < valid; ++t)
                for (int c = 0; c < C; ++c)
                    for (int p = 0; p < P; ++p)
                        window_in[(t * C + c) * P + p] = input[((base + t) * C + c) * P + p];
#if MABA_PS_PL
            maba_ps_pl_top(window_in.data(), weights.data(), valid, index == 0,
                           window_out.data());
#else
            maba_window_top(window_in.data(), weights.data(), valid, index == 0,
                            state.data(), history.data(), window_out.data());
#endif
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < C; ++c)
                    for (int p = 0; p < P; ++p) {
                        const int offset = (t * C + c) * P + p;
                        const double reference = t < valid ? expected[((base + t) * C + c) * P + p] : 0.0;
                        const double actual = window_out[offset];
                        if (t < valid) produced[((base + t) * C + c) * P + p] = window_out[offset];
                        if (!std::isfinite(actual)) return 7;
                        const double difference = actual - reference;
                        max_abs = std::max(max_abs, std::abs(difference));
                        squared += difference * difference;
                        ++compared;
                    }
#if MABA_FRAME_STREAM_TEST
            if (index == 1) {
                std::fill(window_in.begin(), window_in.end(), 17.0f);
#if MABA_PS_PL
                maba_ps_pl_top(window_in.data(), weights.data(), 0, 0, window_out.data());
#else
                maba_window_top(window_in.data(), weights.data(), 0, 0,
                                state.data(), history.data(), window_out.data());
#endif
                bool zero_probe = true;
                for (float value : window_out) zero_probe = zero_probe && value == 0.0f;
                std::cout << "FRAME_VALID_ZERO scene=" << name
                          << " output_zero=" << (zero_probe ? 1 : 0) << "\n";
                if (!zero_probe) pass = false;
            }
#endif
        }
        const double rmse = std::sqrt(squared / compared);
        const double max_gate = MABA_FIXED_STATE ? 5e-3 : (MABA_GATE_LUT ? 1e-3 : 2e-5);
        const double rmse_gate = MABA_FIXED_STATE ? 1e-3 : (MABA_GATE_LUT ? 2e-4 : 2e-6);
        const bool ok = max_abs <= max_gate && rmse <= rmse_gate;
        if (argc > 4) {
            std::ofstream file((std::string(argv[4]) + "/" + name + ".bin").c_str(), std::ios::binary);
            file.write(reinterpret_cast<const char *>(produced.data()),
                       produced.size() * sizeof(float));
            if (!file) return 8;
        }
        std::cout << std::setprecision(9) << "CASE " << name << " frames=" << frames
                  << " compared=" << compared << " max_abs=" << max_abs << " rmse=" << rmse
                  << " pass=" << ok << "\n";
        pass = pass && ok;
    }
    std::cout << "SUMMARY lanes=" << MABA_LANES << " fixed_state=" << MABA_FIXED_STATE
              << " diff_update=" << MABA_DIFF_UPDATE << " gate_lut=" << MABA_GATE_LUT
              << " pass=" << pass << "\n";
    return pass ? 0 : 1;
}
