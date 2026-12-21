#pragma once

#if defined(IFAN_V19_RANGE_AUDIT) && !defined(__SYNTHESIS__)
#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
namespace v19_range {
enum Node {
    r1_conv_input, r1_conv_weight,
    temporal_weight, temporal_mac_result, temporal_history,
    maba_input, maba_weight, maba_centered, maba_population_variance,
    maba_inverse_std, maba_linear_result, maba_candidate, maba_gate_logit,
    maba_state_update, node_count
};

struct Range {
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    unsigned long long count = 0;
    unsigned long long clipped = 0;
    unsigned long long nonfinite = 0;
};

inline Range *ranges() {
    static Range samples[node_count];
    return samples;
}

inline bool &enabled() {
    static bool collecting = false;
    return collecting;
}

inline void begin() {
    std::fill(ranges(), ranges() + node_count, Range{});
    enabled() = true;
}

inline void observe(Node node, double value, double low, double high) {
    if (!enabled()) return;
    Range &range = ranges()[node];
    if (!std::isfinite(value)) {
        ++range.nonfinite;
        return;
    }
    ++range.count;
    range.min = std::min(range.min, value);
    range.max = std::max(range.max, value);
    if (value < low || value >= high) ++range.clipped;
}

template <int W, int I, bool Signed = true>
inline void rounding_site(Node node, double value) {
    const double boundary = std::ldexp(1.0, Signed ? I - 1 : I);
    const double half_lsb = std::ldexp(1.0, I - W - 1);
    // AP_RND uses half ties toward positive infinity.
    observe(node, value, (Signed ? -boundary : 0.0) - half_lsb, boundary - half_lsb);
}

inline void end(std::ostream &out, int window) {
    enabled() = false;
    static const char *names[] = {
        "r1_conv_input", "r1_conv_weight",
        "temporal_weight", "temporal_mac_result", "temporal_history",
        "maba_input", "maba_weight", "maba_centered", "maba_population_variance",
        "maba_inverse_std", "maba_linear_result", "maba_candidate", "maba_gate_logit",
        "maba_state_update"
    };
    for (int node = 0; node < node_count; ++node) {
        const Range &range = ranges()[node];
        if (range.count == 0 && range.nonfinite == 0) continue;
        out << "V19_RANGE window=" << window << " node=" << names[node]
            << " min=" << range.min << " max=" << range.max << " count=" << range.count
            << " clipped=" << range.clipped << " nonfinite=" << range.nonfinite << "\n";
    }
}
}
#endif
