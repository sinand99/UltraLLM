#pragma once
#include <cstdint>

namespace fnx {
    // Fused dequant+dot: out = dot(dequant(row), x). No intermediate float row.
    // Supported: Q6_K (14), IQ3_XXS (18), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), Q2_0 (42)
    bool vec_dot_fused_supported(uint32_t type, int64_t n);
    bool vec_dot_fused(uint32_t type, const uint8_t* row, const float* x,
        int64_t n, float& out);
} // namespace fnx