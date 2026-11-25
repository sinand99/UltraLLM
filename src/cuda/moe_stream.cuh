#pragma once
#include <cstdint>

namespace fnx {
    namespace cuda {
        // Async H2D into an already-allocated slab slot, on the native stream.
        // NO synchronize: the caller relies on stream ordering against the
        // expert kernels launched afterwards on the same stream.
        bool moe_down_upload_async(int slot, const void* host, int64_t nbytes);
        int64_t moe_down_offset(int slot);
    }
}