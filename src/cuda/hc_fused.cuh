#pragma once
#include <cstdint>

namespace fnx { namespace cuda {
// down + inject + silu*scale + up in ONE submission, ONE D2H, ONE wait.
// lo receives the SILU'D values (same as the host path). gate = up output.
// Returns false if anything is unsupported -> caller uses the old two-step path.
bool native_hc_fused(int sg, int kg, int si, int ki, int su, int ku,
                     const float* xn, float* lo, float* inj, float* gate,
                    int64_t lr, int64_t W, int64_t hc, float inv_hc);
// Cumulative successful fused calls. Expect 96 per forward pass.
long long native_hc_fused_calls();
}}