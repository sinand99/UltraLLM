// mmq_tab_instance_IQ3_XXS.cu - ULTRA PORT of Strata src/prefill/mmq_tab_instance.cu.in (hand-instantiated per type;
// CMake generated these in Strata). §23 row 1.2: the pointer-table MMQ for one x-type.
#include "moe_mmq_tab.cuh"

namespace strata::prefill::mmq {
template bool mul_mat_q_tab_case<GGML_TYPE_IQ3_XXS>(ggml_backend_cuda_context&, const mmq_args&, const mmq_x_tab&, cudaStream_t);
}
