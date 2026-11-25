#pragma once
#include <cstdint>
#include <vector>
#include <string>

namespace fnx {
    namespace cuda {

        struct GpuMat {
            float* d_w = nullptr;           // device weight buffer
            mutable float* d_x = nullptr;   // mutable scratch buffer for input
            mutable float* d_y = nullptr;   // mutable scratch buffer for output
            int64_t rows = 0;
            int64_t cols = 0;
            bool uploaded = false;

            GpuMat() = default;
            ~GpuMat();

            // Delete copy operations to prevent accidental shallow copies
            GpuMat(const GpuMat&) = delete;
            GpuMat& operator=(const GpuMat&) = delete;

            // Add move operations to properly transfer VRAM ownership
            GpuMat(GpuMat&& other) noexcept;
            GpuMat& operator=(GpuMat&& other) noexcept;

            bool upload(const float* M, int64_t rows, int64_t cols);
            bool gemv(const float* x, float* y) const;
            void free();
        };

    } // namespace cuda
} // namespace fnx