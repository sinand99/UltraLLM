// apps/fnx_ktest/pf_grouped_parity.cuh - see pf_grouped_parity.cu.
#pragma once

namespace ktest {
    // V9-1 row 1.2 step A: the full grouped MMQ MoE chain (quantize_scatter
    // -> gate/up pointer-table launch with bounds/ids -> swiglu -> quantize
    // -> down table launch -> combine) at model shapes vs the CPU tier on the
    // SAME quantized operands. Ports Strata's pipeline (prefill.cpp group
    // launch, moe_mmq.cu fill, moe_helpers.cu swiglu) before engine wiring.
    bool pf_grouped_selftest();
} // namespace ktest
