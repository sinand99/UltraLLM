// src/core/prefill/stream_floor_rule.hpp - VERBATIM port of Strata
// include/strata/prefill/stream_floor_rule.hpp (row 1.3; namespace renamed
// strata->fnx, every constant/branch/comment kept as measured there).
// From which chunk size a prompt chunk takes the long-prompt path
// (our equivalent of prefill.cpp stream_all_min()).
//
// A chunk of the floor's size or more is read by the streamed walk: every
// non-resident expert of every layer comes through the ring in layer order.
// A shorter chunk takes the staged walk: only the routed experts are staged.
// NOTE for our engine (verified 2026-12-30, Progress.md "R1.3 PLAN v1.2"):
// at T >= 1024 an expert's P(not routed by any token) = (1-10/512)^1024 ~
// 1e-9, so above the floor our gather walk already reads ~all blobs per
// layer, in ascending id order (moe_mmq_layer.cu dmask scan) - the two
// walks coincide there; the floor still drives the chunk-scan/limit rules.
//
// The rule: the default floor is 1,024 (kStreamFloorDefault, measured on a
// discrete card). The fused-only / plain-pack / trellis lowerings below are
// the no-MMQ-build cases (STRATA_PF_OWN_ONLY class); our build is the MMQ
// equivalent on a native IQ3_S pack, so every flag arrives false and the
// answer is kStreamFloorDefault unless switch_point_rule.hpp moves it.
// Pure: no GPU, no environment read here.
// RE-FIT PENDING (owner 2026-12-30, Progress.md "R1.3 NOTE #2"): 1,024 is
// a measured value on THEIR card (A6000-class), not a derived constant.
// After the A3 gate run measures OUR staged-vs-streamed cost curve on the
// 3070 Ti, this floor is re-fitted to our card (structure unchanged,
// values local). The unit tests pin the mechanism, not the numbers.
#pragma once

#include <cstdint>

namespace fnx::prefill {

inline constexpr int64_t kStreamFloorDefault = 1024;
inline constexpr int64_t kFusedOnlyFloor = 64;   // the streamed walk is faster than the FP16 path at every size measured from 96 up (par/RESULTS-STRIX-SHORT.md); the server reads pieces of up to --short-read tokens through the verify windows and longer ones batched

inline constexpr int64_t kTrellisCudaFloor = 64;   // sweep on an RTX A6000 (sm_86, Gyro-S, floors 64 / 128 / 256 / 512 / 1,024 at 128 to 1,000 tokens, two rounds, par/RESULTS-MMQ-TAIL.md): 64 is the fastest at every size (a prompt of N tokens streams from a floor of N - 1 down, so 128 / 256 / 512 token prompts need 64 / 128 / 256 or lower)

/// `class_measured`: the device class this default was measured on (Windows
/// gfx1151). `all_layers_fused_only`: the layer set has no MMQ tile and the
/// fused kernels take every layer. `staged_entry`: the staged walk takes
/// such layers on its fused group entry (staged_fo_rule.hpp), so the old
/// FP16 path below the floor is gone and the floor needs no lowering.
///
/// `plain_pack_fused`: a build without MMQ loading a non-native pack whose
/// layers the plan marks fused: no staged entry or int8 path reads that
/// layout, so the floor is kFusedOnlyFloor on every class. A build with
/// MMQ passes false.
///
/// `trellis_gfx12_fused` / `trellis_cuda_fused` / `trellis_g1151_fused`:
/// the trellis-pair (Gyro-S) layer-set cases measured on gfx12, on CUDA
/// (RTX A6000 numbers in the original header), and on Windows gfx1151.
/// A build with MMQ passes false for all three.
constexpr int64_t stream_floor_default(bool class_measured, bool all_layers_fused_only, bool staged_entry, bool plain_pack_fused = false, bool trellis_gfx12_fused = false,
                                       bool trellis_cuda_fused = false, bool trellis_g1151_fused = false) {
    return (class_measured && all_layers_fused_only && !staged_entry) || plain_pack_fused || trellis_gfx12_fused || trellis_g1151_fused ? kFusedOnlyFloor
           : trellis_cuda_fused                                                                              ? kTrellisCudaFloor
                                                                                                              : kStreamFloorDefault;
}

}  // namespace fnx::prefill
