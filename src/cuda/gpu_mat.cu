#include "gpu_mat.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>

namespace fnx {
    namespace cuda {

        GpuMat::~GpuMat() {
            free();
        }

        // Move constructor: steal pointers from 'other', then nullify 'other'
        GpuMat::GpuMat(GpuMat&& other) noexcept
            : d_w(other.d_w), d_x(other.d_x), d_y(other.d_y),
            rows(other.rows), cols(other.cols), uploaded(other.uploaded) {
            other.d_w = nullptr;
            other.d_x = nullptr;
            other.d_y = nullptr;
            other.rows = 0;
            other.cols = 0;
            other.uploaded = false;
        }

        // Move assignment: free current memory, steal from 'other', nullify 'other'
        GpuMat& GpuMat::operator=(GpuMat&& other) noexcept {
            if (this != &other) {
                free();
                d_w = other.d_w;
                d_x = other.d_x;
                d_y = other.d_y;
                rows = other.rows;
                cols = other.cols;
                uploaded = other.uploaded;

                other.d_w = nullptr;
                other.d_x = nullptr;
                other.d_y = nullptr;
                other.rows = 0;
                other.cols = 0;
                other.uploaded = false;
            }
            return *this;
        }

        void GpuMat::free() {
            if (d_w) { cudaFree(d_w); d_w = nullptr; }
            if (d_x) { cudaFree(d_x); d_x = nullptr; }
            if (d_y) { cudaFree(d_y); d_y = nullptr; }
            uploaded = false;
        }

        bool GpuMat::upload(const float* M, int64_t r, int64_t c) {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) return false;

            free();
            rows = r;
            cols = c;

            if (cudaMalloc(&d_w, rows * cols * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_x, cols * sizeof(float)) != cudaSuccess) { free(); return false; }
            if (cudaMalloc(&d_y, rows * sizeof(float)) != cudaSuccess) { free(); return false; }

            if (cudaMemcpy(d_w, M, rows * cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                free();
                return false;
            }

            uploaded = true;
            return true;
        }

        bool GpuMat::gemv(const float* x, float* y) const {
            if (!uploaded || !d_w) return false;

            cudaError_t cerr = cudaMemcpy(d_x, x, cols * sizeof(float), cudaMemcpyHostToDevice);
            if (cerr != cudaSuccess) {
                static bool h2d_err = false;
                if (!h2d_err) {
                    fprintf(stderr, "CUDA H2D failed: %s\n", cudaGetErrorString(cerr));
                    h2d_err = true;
                }
                return false;
            }

            const float alpha = 1.0f;
            const float beta = 0.0f;

            static cublasHandle_t local_handle = nullptr;
            if (!local_handle) {
                if (cublasCreate(&local_handle) != CUBLAS_STATUS_SUCCESS) {
                    return false;
                }
            }

            cublasStatus_t status = cublasSgemv(local_handle, CUBLAS_OP_T,
                (int)cols, (int)rows,
                &alpha, d_w, (int)cols,
                d_x, 1,
                &beta, d_y, 1);

            if (status != CUBLAS_STATUS_SUCCESS) {
                static bool gemv_err = false;
                if (!gemv_err) {
                    fprintf(stderr, "cuBLAS Sgemv failed: status=%d (rows=%lld, cols=%lld)\n",
                        (int)status, (long long)rows, (long long)cols);
                    gemv_err = true;
                }
                return false;
            }

            cerr = cudaMemcpy(y, d_y, rows * sizeof(float), cudaMemcpyDeviceToHost);
            if (cerr != cudaSuccess) {
                static bool d2h_err = false;
                if (!d2h_err) {
                    fprintf(stderr, "CUDA D2H failed: %s\n", cudaGetErrorString(cerr));
                    d2h_err = true;
                }
                return false;
            }

            return true;
        }

    } // namespace cuda
} // namespace fnx