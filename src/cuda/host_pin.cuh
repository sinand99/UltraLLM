#pragma once
#include <cstddef>
#include <cstdint>

namespace fnx {
    namespace cuda {

        // Page-lock an existing host range (VirtualAlloc'd arena memory).
        // ptr/bytes should be page-aligned; the caller guarantees it by walking
        // the arena in power-of-two chunks from its page-aligned base.
        bool host_register(void* ptr, size_t bytes);
        void host_unregister(void* ptr);

        // H2D bandwidth probe. Allocates a temporary device buffer, times `reps`
        // copies of `bytes` from host_src, FREES the buffer, returns GB/s.
        // 0.0 on any failure. Call AFTER dense upload; the temp allocation is
        // released before the expert-cache slab is sized.
        double h2d_bandwidth(const void* host_src, size_t bytes, int reps);
        // Peek-and-CLEAR the sticky CUDA error as a string. Lets core files
        // report driver state without including cuda_runtime.h.
        const char* last_error_string();
        // Non-clearing error + VRAM report. Callable from core files.
        void probe_state(const char* tag);
        // DXGI LOCAL + NON_LOCAL usage, queried WITHOUT the CUDA runtime, so it
        // still reports when cudaMemGetInfo is erroring. Defined in
        // expert_arena.cpp (which has the DXGI helpers).
        void probe_vram_segments(const char* tag);

    }
}