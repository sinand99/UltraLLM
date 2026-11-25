#pragma once
#include <cstdint>

namespace fnx {

	bool dequantize_row(uint32_t type, const void* src, float* dst, int64_t n);
	int64_t type_block_size(uint32_t type);
	const char* quant_ref_backend();

} // namespace fnx