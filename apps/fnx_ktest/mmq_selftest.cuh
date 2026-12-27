// apps/fnx_ktest/mmq_selftest.cuh - §23 row 1.2: the grouped IQ MMQ contract test (fnx_ktest).
// Parts (per the Progress.md row 1.2 plan):
//  A) Context::run Product vs host reference (q8_1_mmq bytes dequantized on the host x
//     ggml-quants.c dequantized weights) - all 6 x-types, int8-pipeline tolerance.
//  B) pointer-table (tab) launch vs the gathered launch: BIT-EXACT.
//  C) quantize_scatter vs quantize through the same Product: BIT-EXACT.
// (D) moe_mmq_layer vs the CPU expert reference is added when the driver lands.)
// The reference is HOST-SIDE on purpose: the xq bytes MMQ actually consumed are D2H'd and
// dequantized with independent host code; a device-side reference could hide a shared bug.
#pragma once

namespace ktest {
bool mmq_selftest();
}  // namespace ktest
