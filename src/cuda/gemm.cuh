#pragma once
#include <cstdint>

namespace fnx {
	namespace cuda {

		// Initialize CUDA context and cuBLAS handle
		bool init();

		// Cleanup
		void shutdown();

		// Dense FP32 GEMV: y = M @ x
		// M: [rows, cols] row-major
		// x: [cols]
		// y: [rows]
		bool gemv_fp32(const float* M, const float* x, float* y, int64_t rows, int64_t cols);

	} // namespace cuda
} // namespace fnx