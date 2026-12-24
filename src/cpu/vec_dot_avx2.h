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

    // P11-G4: IQ3_S row dot with a Q8_K-quantized ACTIVATION - Strata's CPU
    // expert path (src/kernels/cpu/iq_avx2.cpp Fmt32<121> gather decode +
    // iq_avx2_rows.inl row_dot_ggml_one NT=1): pure integer maddubs/madd,
    // measured 1.43x over the FP32-activation dot (ktest port-bench,
    // 0.30 vs 0.43 us/2560-col row, cold 64 MB stream).
    //   vdf_q8_bytes(n)                q8_K buffer size (n % 256 == 0)
    //   vdf_q8_quant(x, n, y)          ggml q8_K quant: per 256-value block
    //                                  d = amax/127 (float), int8 qs[256]
    //   vdf_q8_dot(type, row, n, y, out)   IQ3_XXS (18) + IQ3_S (21).
    //   IQ3_XXS 2560-col rows measured 0.38 -> 0.21 us (1.80x); this is the
    //   format the model's gate/up experts actually use (GSQ IQ3_XXS, 98 B).
    // P11-G4 cont.: IQ4_NL down-projection rows use ggml's q8_0 activation
    // (f16 scale): ggml_vec_dot_iq4_nl_q8_0, AVX2 body verbatim from Strata.
    //   vdf_q80_bytes(n)                 q8_0 buffer size (n % 32 == 0)
    //   vdf_q80_quant(x, n, y)           ggml q8_0 quant (d f16, int8 qs[32])
    //   vdf_q80_dot(type, row, n, y, out)   IQ4_NL only (type 20)
    // NOT bit-exact vs vec_dot_fused: the activation contract differs (int8,
    // ~4e-3 rel) - this is deliberately Strata's own CPU-tier contract, so
    // CPU and GPU expert tiers see the same numbers they do. The x side is
    // quantized ONCE per (layer, token); cost ~14 us, shared by all rows.
    bool vdf_q8_dot_supported(uint32_t type, int64_t n);
    size_t vdf_q8_bytes(int64_t n);
    void vdf_q8_quant(const float* x, int64_t n, uint8_t* y);
    bool vdf_q8_dot(uint32_t type, const uint8_t* row, int64_t n,
        const uint8_t* y, float& out);
    size_t vdf_q80_bytes(int64_t n);
    void vdf_q80_quant(const float* x, int64_t n, uint8_t* y);
    bool vdf_q80_dot(uint32_t type, const uint8_t* row, int64_t n,
        const uint8_t* y, float& out);
    // Validation: the integer path vs vec_dot_fused on the DEQUANTIZED
    // activation (y decoded back to float) must agree to fp32 accumulation
    // order only (rel < 1e-5). Catches wrong gather/sign/scale wiring.
    bool vdf_q8_selftest();
} // namespace fnx