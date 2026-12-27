// apps/fnx_ktest/act_q81_selftest.cuh - §23 row 1.1 activation-contract test entry.
// Called from fnx_ktest.cpp; exit code of fnx_ktest counts it.
// The kernels under test live in src/vendor/ggml/ggml-cuda/quantize.cu (compiled into
// fnx_core with -prec-div=true -prec-sqrt=true -ftz=false - see fnx_core.vcxproj).
#pragma once

namespace ktest {

// Byte-exact check of quantize_mmq_q8_1 (+ ids indirection + scatter) against a host
// scalar reference implementing the q8_1 contract:
//   d_inv = 127.0f/amax ; q = (int8)roundf(x*d_inv) ; d = 1.0f/d_inv ;
//   ds layouts D4 (fp32 d per 32), DS4 (fp16 d,sum per 32), D2S6 (fp16 d per 64 +
//   fp16 sum per 16 for the first 96), with the EXACT butterfly orders the kernel uses.
// FAILS when the TU is built with FastMath (MUFU.RCP d off by 1-2 ulp, subnormal d
// flushed to 0) - that is the point: it guards the per-TU IEEE flag rule (§23).
bool act_q81_selftest();

} // namespace ktest
