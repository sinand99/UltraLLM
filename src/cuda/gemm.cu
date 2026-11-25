#include "gemm.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>

namespace fnx {
    namespace cuda {

        static cublasHandle_t g_handle = nullptr;
        static bool g_initialized = false;

        bool init() {
            if (g_initialized) return true;

            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
                fprintf(stderr, "CUDA: no devices found\n");
                return false;
            }

            cudaSetDevice(0);

            // Print device name to confirm we got the right GPU
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, 0);
            fprintf(stderr, "CUDA: using device 0: %s\n", prop.name);

            if (cublasCreate(&g_handle) != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "CUDA: cuBLAS init failed\n");
                return false;
            }

            // Use tensor cores if available (good for future BF16/FP16 ops)
            cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH);

            g_initialized = true;
            return true;
        }

        void shutdown() {
            if (g_handle) {
                cublasDestroy(g_handle);
                g_handle = nullptr;
            }
            g_initialized = false;
        }

        bool gemv_fp32(const float* M_host, const float* x_host, float* y_host, int64_t rows, int64_t cols) {
            if (!g_initialized) return false;

            float* d_M = nullptr, * d_x = nullptr, * d_y = nullptr;

            // Allocate device memory
            if (cudaMalloc(&d_M, rows * cols * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_x, cols * sizeof(float)) != cudaSuccess) { cudaFree(d_M); return false; }
            if (cudaMalloc(&d_y, rows * sizeof(float)) != cudaSuccess) { cudaFree(d_M); cudaFree(d_x); return false; }

            // Copy Host -> Device
            cudaMemcpy(d_M, M_host, rows * cols * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_x, x_host, cols * sizeof(float), cudaMemcpyHostToDevice);

            const float alpha = 1.0f;
            const float beta = 0.0f;

            // cuBLAS assumes column-major. 
            // To compute y = M @ x (row-major), we compute y = M^T @ x (column-major).
            // cublasSgemv(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy)
            cublasStatus_t status = cublasSgemv(g_handle, CUBLAS_OP_T,
                (int)cols, (int)rows,
                &alpha, d_M, (int)cols,
                d_x, 1,
                &beta, d_y, 1);

            bool success = (status == CUBLAS_STATUS_SUCCESS);

            if (success) {
                // Copy Device -> Host
                cudaMemcpy(y_host, d_y, rows * sizeof(float), cudaMemcpyDeviceToHost);
            }

            cudaFree(d_M);
            cudaFree(d_x);
            cudaFree(d_y);

            return success;
        }

    } // namespace cuda
} // namespace fnx