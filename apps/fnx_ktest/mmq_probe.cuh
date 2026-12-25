// apps/fnx_ktest/mmq_probe.cuh - see mmq_probe.cu.
#pragma once

namespace ktest {
    // P11-E: correctness of the verbatim-ported llama.cpp MMQ kernel
    // (GGML_TYPE_IQ3_XXS, decode shape) + q8_1 activation converter against
    // the engine's own CPU iq3_xxs dot on the SAME q8_1-dequantized
    // activation. Also times the MMQ launch (us/expert-row-set).
    bool mmq_selftest();
} // namespace ktest
