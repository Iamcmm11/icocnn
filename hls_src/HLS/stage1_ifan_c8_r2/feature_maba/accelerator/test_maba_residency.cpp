// Exercise both storage representations against the same arithmetic engine.
#include "maba_fixed_types.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#undef MABA_FP32_RESIDENT
#define MABA_FP32_RESIDENT 0
#include "maba_ps_pl_top.cpp"
#undef MABA_FP32_RESIDENT
#define MABA_FP32_RESIDENT 1
#define maba_ps_pl_top maba_fp32_resident_top
#include "maba_ps_pl_top.cpp"
#undef maba_ps_pl_top

using namespace maba_window;

static bool read(const std::string &path, std::vector<float> &values) {
    std::ifstream file(path.c_str(), std::ios::binary);
    return bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float)));
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::vector<float> weights(WCOUNT), frames(12 * C * P), first(COUNT), second(COUNT);
    if (!read(std::string(argv[1]) + "/weights.bin", weights) ||
        !read(std::string(argv[1]) + "/scene1.input.bin", frames)) return 3;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            for (int p = 0; p < P; ++p) {
                first[(t * C + c) * P + p] = frames[(t * C + c) * P + p];
                second[(t * C + c) * P + p] = frames[((T + t) * C + c) * P + p];
            }
    std::vector<float> out_fixed(COUNT), out_fp32(COUNT), first_output, after_probe;
    auto identical = [](const std::vector<float> &a, const std::vector<float> &b) {
        return a.size() == b.size() &&
            std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    auto run = [&](const std::vector<float> &input, const std::vector<float> &parameters,
                   int valid, int reset) {
        maba_ps_pl_top(input.data(), parameters.data(), valid, reset, out_fixed.data());
        maba_fp32_resident_top(input.data(), parameters.data(), valid, reset, out_fp32.data());
        if (!identical(out_fixed, out_fp32)) return false;
        for (int i = 0; i < COUNT; ++i)
            if (!std::isfinite(out_fixed[i]) || (i >= valid * C * P && out_fixed[i] != 0)) return false;
        return true;
    };
    if (!run(first, weights, 6, 1)) return 4;
    first_output = out_fixed;
    std::vector<float> changed_weights = weights, poison(COUNT, 17.0f);
    for (float &value : changed_weights) value += 0.125f;
    if (!run(poison, changed_weights, 0, 0)) return 5;
    if (!run(second, changed_weights, 4, 0)) return 6;
    after_probe = out_fixed;
    if (!run(first, weights, 6, 1) || !identical(out_fixed, first_output)) return 7;
    if (!run(second, weights, 4, 0) || !identical(out_fixed, after_probe)) return 8;
    if (!run(second, weights, 1, 0)) return 9;
    if (!run(first, changed_weights, 6, 1) || identical(out_fixed, first_output)) return 10;
    if (!run(first, weights, 6, 1) || !identical(out_fixed, first_output)) return 11;
    std::cout << "MABA_RESIDENCY_CONTROLS bit_exact=1 valid_zero_state=pass "
                 "tail4=pass tail1=pass reset_replay=pass weights_reset_only=pass finite=1\n";
    return 0;
}
