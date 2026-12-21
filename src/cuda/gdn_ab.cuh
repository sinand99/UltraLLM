// gdn_ab.cuh - device-side GDN alpha/beta (P11-D D9).
// Bit-exact contract with src/core/forward.cpp: dot() (FNX_DOT_FP32=1 arm,
// the shipped arm) and the sig()/splus() transforms. See gdn_ab.cu.
#pragma once
#include <cuda_runtime.h>

namespace fnx { namespace cuda {

// Phase A contract: dots on device (bit-exact), the al/be D2H and the
// sig/splus transform stay on the host. Device expf/log1pf are NOT
// bit-identical to MSVC's (probe: 476k/2.1M sig mismatches even with
// -prec-div/-prec-sqrt overrides), so phase B (fully-device gg/be) is
// NOT taken; the raw outputs are copied back for the host transform.

// Verifies gdn_ab_dot_kernel against the host dot bit-for-bit, and probes
// device expf/log1pf vs the host CRT for the sig/splus transforms.
// Returns false on any dot mismatch; the math-probe mismatch counts are
// printed, not gated (they decide phase A vs phase B wiring).
bool gdn_ab_selftest();

// One launch computing both dots for one token: rows 0..Hv-1 from wa,
// Hv..2Hv-1 from wb. wa/wb are the device-mirrored ssm_alpha/beta rows
// (gdn_dev_ab_wa/wb), x is the T=1 current activation on device.
bool gdn_ab_pair_submit(cudaStream_t s, const float* wa, const float* wb, const float* x,
    float* oa, float* ob, int Hv, int cols);

}} // namespace fnx::cuda
