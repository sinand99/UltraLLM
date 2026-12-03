#pragma once
#include <cstdint>

namespace fnx {
    // Fused dequant+dot: out = dot(dequant(row), x). No intermediate float row.
    // Supported: Q6_K (14), IQ3_XXS (18), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), Q2_0 (42)
    bool vec_dot_fused_supported(uint32_t type, int64_t n);
    bool vec_dot_fused(uint32_t type, const uint8_t* row, const float* x,
        int64_t n, float& out);

    // One weight decode, four independent dots. BIT-EXACT per column:
    // each column keeps its own accumulator, sees the same w sequence in
    // the same order, and reduces at the same point as vec_dot_fused.
    // Only the grid formats that share iq8 are covered (18/21/22).
    // out4 must have room for 4 floats.
    bool vec_dot_fused_x4_supported(uint32_t type, int64_t n);
    bool vec_dot_fused_x4(uint32_t type, const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out4);

    // Phase B (down projection): IQ4_NL (20) and Q2_0 (42). Separate name
    // from x4 because the format set AND the block size differ:
    //   x4  : 18/21/22, n % 256 == 0   (gate/up, shared iq8 decode)
    //   dn4 : 20 -> n%32, 42 -> n%64   (down, two DIFFERENT kernels)
    // BIT-EXACT per column: IQ4_NL keeps its acc0/acc1 split per column,
    // Q2_0 keeps its per-block acc + hsum + scalar sum. out4 = 4 floats.
    bool vec_dot_fused_dn4_supported(uint32_t type, int64_t n);
    bool vec_dot_fused_dn4(uint32_t type, const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out4);
} // namespace fnx