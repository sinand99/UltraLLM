// moe_mmq_tab.hpp - ported from Strata src/prefill/moe_mmq_tab.hpp (declarations + the
// pointer-table struct). Kept as a separate header exactly like Strata.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// ggml_type / mmq_args come from mmq.cuh (this header is included by it in the port).

namespace fnx_mmq {

/// Expert z's weight matrix base pointer (up to 16 experts per launch).
struct mmq_x_tab {
    const char * p[16];
};

/// table variant of mul_mat_q_case (see moe_mmq_tab.cuh); false when rows % 128 != 0.
template <ggml_type T>
bool mul_mat_q_tab_case(ggml_backend_cuda_context & ctx, const mmq_args & args, const mmq_x_tab & tab, cudaStream_t stream);

}  // namespace fnx_mmq
