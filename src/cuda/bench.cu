#include "bench.h"
#include "log.h"
#include <cuda_runtime.h>
#include <cstdio>

namespace fnx {
#define CU(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ LOGE("CUDA %s: %s", #x, cudaGetErrorString(e)); return false; } }while(0)
bool cuda_ok(const char* what) {
    int n=0; if (cudaGetDeviceCount(&n)!=cudaSuccess||!n){ LOGE("no CUDA device"); return false; }
    CU(cudaSetDevice(0)); CU(cudaFree(0));
    LOGI("CUDA init ok (%s), devices=%d", what, n); return true;
}
__global__ void read_bw(const float4* __restrict__ p, size_t n4, float* out) {
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 acc = {0,0,0,0};
    for (; i < n4; i += (size_t)gridDim.x*blockDim.x) {
        float4 v = p[i]; acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w;
    }
    out[blockIdx.x] = acc.x+acc.y+acc.z+acc.w;
}
#define MMA16(D0,D1,D2,D3, A0,A1,A2,A3, B0,B1, TY) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TY "." TY ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
        : "+f"(D0),"+f"(D1),"+f"(D2),"+f"(D3) \
        : "r"(A0),"r"(A1),"r"(A2),"r"(A3),"r"(B0),"r"(B1))
#define MMA8(D0,D1,D2,D3, A0,A1,A2,A3, B0,B1) \
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
        : "+f"(D0),"+f"(D1),"+f"(D2),"+f"(D3) \
        : "r"(A0),"r"(A1),"r"(A2),"r"(A3),"r"(B0),"r"(B1))

template<int KIND>
__global__ void mma_peak(float* out, int iters) {
    unsigned a0=threadIdx.x+1,a1=threadIdx.x+2,a2=threadIdx.x+3,a3=threadIdx.x+4,b0=threadIdx.x+5,b1=threadIdx.x+6;
    float d0=1,d1=2,d2=3,d3=4, e0=5,e1=6,e2=7,e3=8, f0=9,f1=10,f2=11,f3=12, g0=13,g1=14,g2=15,g3=16;
    for (int i=0;i<iters;++i) {
        if constexpr (KIND==2) { MMA8(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1); MMA8(e0,e1,e2,e3,a0,a1,a2,a3,b0,b1);
                                 MMA8(f0,f1,f2,f3,a0,a1,a2,a3,b0,b1); MMA8(g0,g1,g2,g3,a0,a1,a2,a3,b0,b1); }
        else if constexpr (KIND==1) { MMA16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,"bf16"); MMA16(e0,e1,e2,e3,a0,a1,a2,a3,b0,b1,"bf16");
                                      MMA16(f0,f1,f2,f3,a0,a1,a2,a3,b0,b1,"bf16"); MMA16(g0,g1,g2,g3,a0,a1,a2,a3,b0,b1,"bf16"); }
        else { MMA16(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,"f16"); MMA16(e0,e1,e2,e3,a0,a1,a2,a3,b0,b1,"f16");
               MMA16(f0,f1,f2,f3,a0,a1,a2,a3,b0,b1,"f16"); MMA16(g0,g1,g2,g3,a0,a1,a2,a3,b0,b1,"f16"); }
    }
    out[blockIdx.x*(blockDim.x/32) + (threadIdx.x>>5)] = d0+d1+d2+d3+e0+e1+e2+e3+f0+f1+f2+f3+g0+g1+g2+g3;
}
static double time_kernel_ms(cudaEvent_t a, cudaEvent_t b) { float ms=0; cudaEventElapsedTime(&ms,a,b); return ms; }

double bench_vram_read_gb_s(uint64_t bytes, int reps) {
    void* d=nullptr; float* out=nullptr;
    if (cudaMalloc(&d, bytes)!=cudaSuccess) { LOGE("vram alloc failed"); return 0; }
    cudaMemset(d, 1, bytes);
    int blocks=0; cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, 0); blocks*=16;
    cudaMalloc(&out, blocks*sizeof(float));
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    read_bw<<<blocks,256>>>((const float4*)d, bytes/16, out); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i=0;i<reps;++i) read_bw<<<blocks,256>>>((const float4*)d, bytes/16, out);
    cudaEventRecord(b); cudaEventSynchronize(b);
    double ms=time_kernel_ms(a,b), gbs=(double)bytes*reps/ms/1e6;
    LOGI("VRAM read: %.1f GB/s (%.2f GiB x%d, %.1f ms)", gbs, bytes/1073741824.0, reps, ms);
    cudaFree(d); cudaFree(out); cudaEventDestroy(a); cudaEventDestroy(b); return gbs;
}
double bench_host_read_gb_s(uint64_t bytes, int reps) {
    void* h=nullptr; if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped)!=cudaSuccess) return 0;
    memset(h, 1, bytes); void* dp=nullptr; cudaHostGetDevicePointer(&dp, h, 0);
    int blocks=0; cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, 0); blocks*=16;
    float* out; cudaMalloc(&out, blocks*sizeof(float));
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    read_bw<<<blocks,256>>>((const float4*)dp, bytes/16, out); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i=0;i<reps;++i) read_bw<<<blocks,256>>>((const float4*)dp, bytes/16, out);
    cudaEventRecord(b); cudaEventSynchronize(b);
    double ms=time_kernel_ms(a,b), gbs=(double)bytes*reps/ms/1e6;
    LOGI("zero-copy host read (GPU reads pinned RAM): %.1f GB/s  <- KV-gather / expert-stream path", gbs);
    cudaFree(out); cudaFreeHost(h); cudaEventDestroy(a); cudaEventDestroy(b); return gbs;
}
static double pcie(uint64_t bytes, int reps, bool h2d) {
    void *h=nullptr,*d=nullptr; cudaHostAlloc(&h,bytes,0); cudaMalloc(&d,bytes); memset(h,1,bytes);
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaMemcpy(d,h,bytes,h2d?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for(int i=0;i<reps;++i) cudaMemcpy(d,h,bytes,h2d?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost);
    cudaEventRecord(b); cudaEventSynchronize(b);
    double ms=time_kernel_ms(a,b), gbs=(double)bytes*reps/ms/1e6;
    LOGI("PCIe %s: %.1f GB/s (%llu MiB x%d)", h2d?"H2D":"D2H", gbs,(unsigned long long)(bytes>>20),reps);
    cudaFreeHost(h); cudaFree(d); cudaEventDestroy(a); cudaEventDestroy(b); return gbs;
}
double bench_pcie_h2d_gb_s(uint64_t b,int r){ return pcie(b,r,true); }
double bench_pcie_d2h_gb_s(uint64_t b,int r){ return pcie(b,r,false); }

double bench_mma_tflops(int kind, int iters) {
    int sms=0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks=sms*8, threads=256, warps=blocks*(threads/32);
    float* out; cudaMalloc(&out, (size_t)warps*sizeof(float));
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto launch=[&](){ if(kind==2) mma_peak<2><<<blocks,threads>>>(out,iters);
                       else if(kind==1) mma_peak<1><<<blocks,threads>>>(out,iters);
                       else mma_peak<0><<<blocks,threads>>>(out,iters); };
    launch(); cudaDeviceSynchronize();
    cudaEventRecord(a); launch(); launch(); cudaEventRecord(b); cudaEventSynchronize(b);
    double ms=time_kernel_ms(a,b);
    double flop_per_mma = (kind==2) ? 2048.0 : 4096.0;
    double tflops = (double)warps*iters*4*2*flop_per_mma/ms/1e9;
    static const char* nm[]={"FP16","BF16","TF32"};
    LOGI("MMA %s (FP32 acc): %.1f TFLOPS  [%d blocks x %d thr, %d iters, %.1f ms]", nm[kind], tflops, blocks, threads, iters, ms);
    cudaFree(out); cudaEventDestroy(a); cudaEventDestroy(b); return tflops;
}
} // namespace fnx