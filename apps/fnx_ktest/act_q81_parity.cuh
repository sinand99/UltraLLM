// apps/fnx_ktest/act_q81_parity.cuh - see act_q81_parity.cu
#pragma once

namespace ktest {
    // Row 1.1 (q8_1 activation contract): the engine's ONE activation format
    // for every tensor-core expert/dense dot must be q8_1 exactly as the
    // ported MMQ converter produces it (src/cuda/mmq_port/quantize_mmq.cuh,
    // verbatim llama.cpp). This selftest pins that contract: a host scalar
    // reference re-implements the documented rule (d_inv=127/amax, q=roundf
    // (x*d_inv), d=1/d_inv, per-layout d/sum storage with the kernel's exact
    // fp32 summation trees) and the GPU kernel must match it BYTE-FOR-BYTE
    // for all three ds-layouts (power-of-two rows, random rows, zero blocks,
    // denormals; identity and permuted ids; scatter fan-out).
    bool act_q81_selftest();
} // namespace ktest
