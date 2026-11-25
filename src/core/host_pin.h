#pragma once
#include <cstddef>
#ifdef _WIN32
#include <windows.h>
#endif
#include <cuda_runtime.h>

namespace fnx {
struct PinResult {
    size_t locked_bytes = 0, registered_bytes = 0;
    int slices = 0, lock_fails = 0, reg_fails = 0;
};
// Range must be page-aligned and must contain whole expert blobs.
inline void pin_slice(void* p, size_t n, bool want_cuda, PinResult& r) {
    ++r.slices;
#ifdef _WIN32
    if (VirtualLock(p, n)) r.locked_bytes += n; else ++r.lock_fails;
#endif
    if (want_cuda) {
        cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterDefault);
        if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered)
            r.registered_bytes += n;
        else { ++r.reg_fails; cudaGetLastError(); }
    }
}
inline double avail_phys_gb() {
#ifdef _WIN32
    MEMORYSTATUSEX s{ sizeof(s) };
    if (GlobalMemoryStatusEx(&s)) return (double)s.ullAvailPhys / 1e9;
#endif
    return 0.0;
}
}