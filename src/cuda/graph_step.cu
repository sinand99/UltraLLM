// src/cuda/graph_step.cu - see graph_step.cuh.
//
// Boundary kernels for the P11-D whole-step graph plus the box's first
// proof (plan v8 §2d): a 4096-node graph with an in-graph host-flag wait
// captures, uploads, launches (from a helper thread), drains, and releases
// cleanly under WDDM. Kernels are transcribed from Strata
// verify_kernels.cu / elementwise.cu with the same launch shapes, so the
// Verifier can later record the identical node sequence.
#include "graph_step.cuh"
#include "../core/host_graph_launch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <atomic>
#include <chrono>
#include <thread>

namespace fnx {
    namespace cuda {

        bool step_capture_active();   // gemv_quant.cuh (not included here)

        // ---- boundary nodes -------------------------------------------------

        // Strata verify_kernels.cu: while (*flag < value) spin_pause();
        // __threadfence_system(). One block, one thread: the node exists to
        // hold the graph, not to compute.
        __global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
            while (*flag < value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(100);   // strata_spin_pause on sm_70+
#endif
            }
            __threadfence_system();
        }

        void wait_flag_ge(const uint32_t* flag, uint32_t value, cudaStream_t stream) {
            wait_flag_ge_kernel<<<1, 1, 0, stream>>>(flag, value);
        }

        // Strata elementwise.cu: grid-stride volatile reads from mapped host
        // memory, at most 64 blocks of 128.
        __global__ void copy_i32_from_mapped_kernel(int32_t* __restrict__ dst,
            const volatile int32_t* src, int64_t n) {
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
                i += (int64_t)gridDim.x * blockDim.x)
                dst[i] = src[i];
        }

        void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t stream) {
            if (n <= 0) return;
            const unsigned bx = (unsigned)((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
            copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, stream>>>(
                dst, (const volatile int32_t*)src, n);
        }

        // Device -> mapped pinned, for the host islands (PLE) that sit inside a
        // captured graph: the graph records [copy res out][publish][wait go]
        // [copy res back]; the host services the island between the flags.
        // Stores go through volatile ints so every thread's writes land posted
        // before the doorbell publish's system fence orders them (same
        // guarantee from_mapped relies on for loads).
        __global__ void copy_f32_to_mapped_kernel(volatile int32_t* dst,
            const int32_t* __restrict__ src, int64_t n) {
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
                i += (int64_t)gridDim.x * blockDim.x)
                dst[i] = src[i];
        }

        void copy_f32_to_mapped(void* dst_mapped, const float* src, int64_t n, cudaStream_t stream) {
            if (n <= 0) return;
            const unsigned bx = (unsigned)((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
            copy_f32_to_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, stream>>>(
                (volatile int32_t*)dst_mapped, (const int32_t*)src, n);
        }

        __global__ void doorbell_publish_kernel(volatile uint32_t* seq) {
            __threadfence_system();
            *seq += 1;
        }

        void doorbell_publish(volatile uint32_t* seq, cudaStream_t stream) {
            doorbell_publish_kernel<<<1, 1, 0, stream>>>(seq);
        }

        // ---- mapped doorbell with payload (D3a) ------------------------------
        // One block, one warp: copy the plan row into host-visible memory,
        // fence for the system, then bump seq. The host spin on seq is safe
        // only because the payload writes are ordered before it.
        __global__ void doorbell_publish_ids_kernel(
            int32_t* __restrict__ h_ids, float* __restrict__ h_w,
            const int32_t* __restrict__ ids, const float* __restrict__ w,
            int n, volatile uint32_t* seq) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                h_ids[i] = ids[i];
                h_w[i] = w[i];
            }
            __syncthreads();
            __threadfence_system();
            if (threadIdx.x == 0) *seq += 1;
        }

        void doorbell_publish_ids(const Doorbell& db, const int32_t* ids_dev,
            const float* weights_dev, cudaStream_t stream) {
            if (!db.mapped || !ids_dev || !weights_dev || db.n_ids <= 0) return;
            doorbell_publish_ids_kernel<<<1, 32, 0, stream>>>(
                db.h_ids, db.h_weights, ids_dev, weights_dev, db.n_ids,
                (volatile uint32_t*)db.d_seq);
        }

        bool doorbell_init(Doorbell& db, int n_ids) {
            if (db.mapped) return true;
            if (n_ids <= 0) return false;
            // [seq + pad:64B][ids][weights] - payload never shares the seq line.
            const size_t bytes = 64 + (size_t)n_ids * 4 * 2;
            void* p = nullptr;
            if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memset(p, 0, bytes);
            db.h_seq = (volatile uint32_t*)p;
            db.h_ids = (int32_t*)((char*)p + 64);
            db.h_weights = (float*)((char*)p + 64 + (size_t)n_ids * 4);
            uint32_t* dp = nullptr;
            if (cudaHostGetDevicePointer((void**)&dp, p, 0) != cudaSuccess) {
                cudaGetLastError(); cudaFreeHost(p); db = Doorbell{}; return false;
            }
            db.mapped = p;
            db.d_seq = dp;
            db.d_ids = (int32_t*)((char*)dp + 64);
            db.d_weights = (float*)((char*)dp + 64 + (size_t)n_ids * 4);
            db.n_ids = n_ids;
            return true;
        }

        void doorbell_free(Doorbell& db) {
            if (db.mapped) cudaFreeHost(db.mapped);
            db = Doorbell{};
        }

        // P11-D gap attribution (self-accounting; forward.cpp reports these
        // in its deep-diag line). doorbell_wait is the ONLY host-side GPU
        // wait inside a graphed phase, so its time must reconcile against
        // the in-loop unattributed remainder (layerloop - covered).
        std::atomic<int64_t> g_db_wait_ns{ 0 };
        std::atomic<int64_t> g_db_calls{ 0 };
        std::atomic<int64_t> g_db_pokes{ 0 };
        std::atomic<int64_t> g_gl_count{ 0 };
        void db_reset_counters() {
            g_db_wait_ns = 0; g_db_calls = 0; g_db_pokes = 0; g_gl_count = 0;
        }

        bool doorbell_wait(Doorbell& db, uint32_t want, cudaStream_t poke_stream,
            int timeout_ms) {
            if (!db.mapped) return false;
            g_db_calls.fetch_add(1, std::memory_order_relaxed);
            const auto t0 = std::chrono::steady_clock::now();
            auto last_poke = t0;
            bool ok = false;
            for (;;) {
                if (*(volatile uint32_t*)db.h_seq >= want) { ok = true; break; }
                const auto now = std::chrono::steady_clock::now();
                const auto el = std::chrono::duration_cast<
                    std::chrono::milliseconds>(now - t0).count();
                if (el >= timeout_ms) break;
                // A pure memory spin never runs the GPU under WDDM: poke the
                // driver every ~2 ms (Strata graph.cpp NOTE 1).
                if (std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last_poke).count() >= 2) {
                    cudaStreamQuery(poke_stream ? poke_stream : (cudaStream_t)0);
                    ++db.pokes;
                    g_db_pokes.fetch_add(1, std::memory_order_relaxed);
                    last_poke = now;
                }
                std::this_thread::yield();
            }
            g_db_wait_ns.fetch_add(std::chrono::duration_cast<
                std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
            return ok;
        }

        bool doorbell_selftest() {
            static int latch = -1;
            if (latch >= 0) return latch == 1;
            Doorbell db;
            const int N = 8;
            bool pass = doorbell_init(db, N);
            if (!pass) { fprintf(stderr, "doorbell selftest: FAIL init\n"); latch = 0; return false; }
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                pass = false;
            }
            int32_t* di = nullptr; float* dw = nullptr;
            if (pass && (cudaMalloc((void**)&di, N * 4) != cudaSuccess ||
                cudaMalloc((void**)&dw, N * 4) != cudaSuccess)) {
                cudaGetLastError(); pass = false;
            }
            int32_t hi[N]; float hw[N];
            for (int i = 0; i < N; ++i) { hi[i] = i + 1; hw[i] = (float)i * 0.5f; }
            if (pass && (cudaMemcpy(di, hi, N * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(dw, hw, N * 4, cudaMemcpyHostToDevice) != cudaSuccess)) {
                pass = false;
            }
            // Three replays: every launch must publish its payload and bump seq
            // exactly once - that is the host's "no sync" contract. seq starts
            // at 0 and each replay increments it, so want = rep + 1.
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            if (pass) {
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError(); pass = false;
                }
                else {
                    doorbell_publish_ids(db, di, dw, s);
                    if (cudaGetLastError() != cudaSuccess) {
                        cudaGraph_t junk = nullptr; cudaStreamEndCapture(s, &junk);
                        if (junk) cudaGraphDestroy(junk);
                        pass = false;
                    }
                    else if (cudaStreamEndCapture(s, &g) != cudaSuccess || !g) pass = false;
                }
            }
            if (pass) {
                size_t nn = 0; cudaGraphGetNodes(g, nullptr, &nn);
                if (nn == 0 || cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) {
                    pass = false; cudaGetLastError();
                }
            }
            for (int rep = 0; pass && rep < 3; ++rep) {
                if (db.h_seq) *(volatile uint32_t*)db.mapped = 0;   // reset once
                const uint32_t want = rep + 1;
                // (seq starts at 0; each replay increments it exactly once)
                if (rep > 0) *(volatile uint32_t*)db.mapped = rep;  // keep monotonic
                if (graph_launch(ex, s) != cudaSuccess) { pass = false; break; }
                if (!doorbell_wait(db, want, s, 3000)) { pass = false; break; }
                if (cudaStreamSynchronize(s) != cudaSuccess) { pass = false; break; }
                bool bad = false;
                for (int i = 0; i < N; ++i)
                    if (db.h_ids[i] != hi[i] || db.h_weights[i] != hw[i]) bad = true;
                if (bad) { pass = false; break; }
            }
            if (pass) {
                // timeout behaviour: a wait for a seq that will never come
                // must fail in bounded time and must NOT deadlock the caller.
                const auto t0 = std::chrono::steady_clock::now();
                const bool to = doorbell_wait(db, 999999u, s, 20);
                const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (to || el < 15 || el > 200) pass = false;
            }
            if (ex) cudaGraphExecDestroy(ex);
            if (g) cudaGraphDestroy(g);
            if (di) cudaFree(di);
            if (dw) cudaFree(dw);
            if (s) cudaStreamDestroy(s);
            doorbell_free(db);
            fprintf(stderr, "doorbell selftest: %s\n", pass ? "PASS" : "FAIL");
            latch = pass ? 1 : 0;
            return pass;
        }

        // ---- layer residual merge (plan v8 2d work item 1) ------------------
        // Mirrors forward.cpp hc_combine exactly:
        //   w = 2.0f * (1.0f / (1.0f + expf(-(inj[h] * (1.0f/(float)hc)))));
        //   res[h*E + i] += blk[i] * w;
        // Same expression, same fp32 op order; only expf differs (CUDA vs
        // MSVC, <=2 ulp) - the same tolerance native_hc_mix already runs on
        // every decode token today. blk/w broadcast over E, hc planes.
        __global__ void hc_combine_kernel(float* __restrict__ res,
            const float* __restrict__ blk, const float* __restrict__ inj,
            int E, int hc) {
            const int h = blockIdx.y;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= E) return;
            const float inv_hc = 1.0f / (float)hc;
            const float w = 2.0f * (1.0f / (1.0f + expf(-(inj[h] * inv_hc))));
            float* row = res + (int64_t)h * E;
            row[i] = row[i] + blk[i] * w;
        }

        // P11-H debug: record a NaN scan for one device residual row INSIDE
        // the capture walk. The scan nodes replay with the graph, so one
        // fetch after the token names the first (layer,row) whose res row
        // contains NaN - no extra launches, no stream breaks.
        float* rc_res_dev(int rowoff);   // gemv_quant.cu (same pattern as
                                         // step_capture_active above)
        __global__ void vw_nan_scan_k(const float* p, int n, unsigned* f) {
            for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
                if (p[i] != p[i]) { *f = 1u; break; }
        }
        static unsigned* g_nanD = nullptr;
        // slot layout: attn-combine [0,64), moe-combine [64,128),
        // gdn-conv-out [128,192), gdn-step-out [192,256) - the P11-H NaN
        // bisect inside the window GDN chain (the post-attn/post-moe pair
        // could not say WHICH node of the chain first sees the NaN).
        static const int VW_NN_SL = 64;    // slots per scan variant
        static const int VW_NN_V = 10;     // scan variants
        static const int VW_NN_N = VW_NN_SL * VW_NN_V;   // total scan slots
        // ONE allocation, at reserve_workspaces (coding_rules: no lazy allocations
        // after the arena pin; cudaMalloc inside a capture corrupts the
        // graph - measured as "moe combine refused ... lasterr=cudaSuccess").
        bool vw_nan_reserve() {
            if (g_nanD) return true;
            if (cudaMalloc((void**)&g_nanD, (size_t)VW_NN_N * 8 * 4) != cudaSuccess) {
                cudaGetLastError(); g_nanD = nullptr; return false;
            }
            cudaMemset(g_nanD, 0, VW_NN_N * 8 * 4);
            return true;
        }
        bool vw_nan_rec(int L, int row, int n, cudaStream_t s, bool afterMoe) {
            const float* p = rc_res_dev(row);
            if (!p || !g_nanD || n <= 0 || L < 0 || L >= VW_NN_SL || row < 0 || row >= 8)
                return false;
            const int slot = (afterMoe ? VW_NN_SL : 0) + L;
            vw_nan_scan_k<<<1, 256, 0, s>>>(p, n, &g_nanD[slot * 8 + row]);
            return cudaGetLastError() == cudaSuccess;
        }
        // P11-H debug: scan an explicit device buffer (window GDN chain
        // internals; rows are slices of one staged buffer).
        bool vw_nan_rec_buf(int L, int row, const float* p, int n, int variant,
            cudaStream_t s) {
            if (!p || !g_nanD || n <= 0 || L < 0 || L >= VW_NN_SL ||
                row < 0 || row >= 8 || variant < 0 || variant >= VW_NN_V)
                return false;
            const int slot = variant * VW_NN_SL + L;
            vw_nan_scan_k<<<1, 256, 0, s>>>(p, n, &g_nanD[slot * 8 + row]);
            return cudaGetLastError() == cudaSuccess;
        }
        // P11-H debug: per-(layer,row) res-row D2H into pinned memory via
        // captured memcpy nodes. The host then FNV-hashes each slice: window
        // row t must equal the t-th sequential T=1 step at every layer - the
        // FIRST differing (L,row) names the divergence point exactly (the
        // NaN scan only sees the downstream symptom). Reserved once in
        // reserve_workspaces; [64 slots][8 rows][E].
        static float* g_hashP = nullptr;   // [2 bufs][64 slots][8 rows][E]
        static int g_hashE = 0;
        bool vw_hash_reserve(int E) {
            if (g_hashP) return g_hashE == E;
            if (E <= 0) return false;
            if (cudaHostAlloc((void**)&g_hashP,
                (size_t)2 * 64 * 8 * (size_t)E * 4, cudaHostAllocDefault)
                != cudaSuccess) { cudaGetLastError(); g_hashP = nullptr; return false; }
            g_hashE = E;
            return true;
        }
        float* vw_hash_pin() { return g_hashP; }
        bool vw_hash_rec(int L, int row, const float* d_src, cudaStream_t s,
            bool postAttn) {
            if (!g_hashP || !d_src || L < 0 || L >= 64 || row < 0 || row >= 8)
                return false;
            const size_t buf = postAttn ? 0 : (size_t)64 * 8 * (size_t)g_hashE;
            if (cudaMemcpyAsync(g_hashP + buf + ((size_t)L * 8 + row) * (size_t)g_hashE,
                d_src, (size_t)g_hashE * 4, cudaMemcpyDeviceToHost, s)
                != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        // P11-H debug: GDN-chain-INTERNAL row hashes. Same technique as
        // vw_hash_rec but keyed by gidx and a region id (0=qkv stage,
        // 1=conv out, 2=step out, 3=gate rows). Recorded at the shared
        // staging GEMM and in BOTH chain enqueues (T=1 and window), so
        // window row t can be compared against the t-th T=1 step at the
        // exact intermediate, not just at the layer output. One reserve,
        // fixed width = max(qkvD, inner); 5 regions x 64 slots x 8 rows.
        static float* g_gdhP = nullptr;
        static int g_gdhW = 0;
        bool gdnh_reserve(int wmax) {
            if (g_gdhP) return g_gdhW == wmax;
            if (wmax <= 0) return false;
            if (cudaHostAlloc((void**)&g_gdhP,
                (size_t)7 * 64 * 8 * (size_t)wmax * 4, cudaHostAllocDefault)
                != cudaSuccess) { cudaGetLastError(); g_gdhP = nullptr; return false; }
            g_gdhW = wmax;
            return true;
        }
        float* gdnh_pin() { return g_gdhP; }
        int gdnh_width() { return g_gdhW; }
        bool gdnh_rec(int gidx, int row, int region, const float* d_src,
            cudaStream_t s) {
            if (!g_gdhP || !d_src || gidx < 0 || gidx >= 64 || row < 0
                || row >= 8 || region < 0 || region >= 7) return false;
            const size_t slot = ((size_t)region * 64 + gidx) * 8 + row;
            if (cudaMemcpyAsync(g_gdhP + slot * (size_t)g_gdhW, d_src,
                (size_t)g_gdhW * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }
        bool vw_nan_fetch(unsigned* host, int nl) {
            if (!g_nanD || nl <= 0 || nl > VW_NN_SL) return false;
            if (cudaMemcpy(host, g_nanD, (size_t)VW_NN_N * 8 * 4,
                cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            cudaMemset(g_nanD, 0, (size_t)VW_NN_N * 8 * 4);
            return true;
        }

        bool hc_combine_dev(float* res, const float* blk, const float* inj,
            int64_t E, int hc, cudaStream_t stream) {
            if (!res || !blk || !inj || E <= 0 || hc <= 0 || hc > 8) return false;
            const int e = (int)E;
            dim3 block(256);
            dim3 grid((e + 255) / 256, (unsigned)hc);
            hc_combine_kernel<<<grid, block, 0, stream>>>(res, blk, inj, e, (int)hc);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess && step_capture_active())
                fprintf(stderr, "hc_combine_dev launch refused: %s (grid %u x %u)\n",
                    cudaGetErrorName(le), grid.x, grid.y);
            return le == cudaSuccess;
        }
        static bool hc_selftest_run() {
            const int E = 1024, HC = 4;
            const size_t ne = (size_t)E * (size_t)HC;
            std::vector<float> res_in(ne), blk((size_t)E), inj(HC), want(ne), got(ne);
            for (size_t i = 0; i < ne; ++i)
                res_in[i] = (float)std::sin(0.021 * (double)i) * 5.0;
            for (size_t i = 0; i < (size_t)E; ++i) {
                double x = std::sin(0.013 * (double)i) * 3.0;
                if ((i % 97) == 0) x = 120.0;   // saturation
                if ((i % 53) == 0) x = -1e-7;   // near zero
                blk[i] = (float)x;
            }
            const float iv[HC] = { 0.0f, -1e-6f, 2.4f, 90.0f };
            for (int h = 0; h < HC; ++h) inj[h] = iv[h];
            // host reference: the exact hc_combine expression (MSVC expf)
            const float inv_hc = 1.0f / (float)HC;
            for (int h = 0; h < HC; ++h) {
                const float w = 2.0f * (1.0f / (1.0f + expf(-(inj[h] * inv_hc))));
                for (int i = 0; i < E; ++i)
                    want[(size_t)h * E + (size_t)i] = res_in[(size_t)h * E + (size_t)i] + blk[i] * w;
            }
            float *dr = nullptr, *db = nullptr, *di = nullptr, *pin = nullptr;
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                fprintf(stderr, "hc combine selftest: FAIL stream\n"); return false;
            }
            bool ok = cudaMalloc((void**)&dr, ne * 4) == cudaSuccess
                && cudaMalloc((void**)&db, (size_t)E * 4) == cudaSuccess
                && cudaMalloc((void**)&di, (size_t)HC * 4) == cudaSuccess
                && cudaHostAlloc((void**)&pin, ne * 4, cudaHostAllocMapped) == cudaSuccess;
            if (!ok) fprintf(stderr, "hc combine selftest: FAIL alloc\n");
            double max_abs = 0.0, max_rel = 0.0;
            std::vector<float> ref_dev(ne, 0.0f);
            if (ok) {
                cudaMemcpy(di, inj.data(), (size_t)HC * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(db, blk.data(), (size_t)E * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dr, res_in.data(), ne * 4, cudaMemcpyHostToDevice);
                // leg 1: all-device buffers vs the host reference. The bound is
                // on the PRODUCT blk*w: -use_fast_math gives sigmoid abs error
                // ~1e-6, so |diff| <= 1e-6 * |blk| dominates. ulp of the sum is
                // meaningless where res_in cancels the product.
                ok = hc_combine_dev(dr, db, di, E, HC, stream)
                    && cudaStreamSynchronize(stream) == cudaSuccess
                    && cudaMemcpy(got.data(), dr, ne * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
                if (ok) {
                    ref_dev = got;
                    for (size_t i = 0; i < ne; ++i) {
                        const double d = std::fabs((double)got[i] - (double)want[i]);
                        const int e_col = (int)(i % (size_t)E);
                        const double scale = 1.0 + std::fabs((double)blk[e_col]);
                        if (d > max_abs) max_abs = d;
                        if (d / scale > max_rel) max_rel = d / scale;
                    }
                    if (max_rel > 1e-5) ok = false;
                }
            }
            // leg 2: res through mapped pinned host memory (production shape);
            // same kernel + same inputs must give BIT-IDENTICAL results
            if (ok) {
                std::memcpy(pin, res_in.data(), ne * 4);
                ok = hc_combine_dev(pin, db, di, E, HC, stream)
                    && cudaStreamSynchronize(stream) == cudaSuccess;
                if (ok)
                    for (size_t i = 0; i < ne && ok; ++i)
                        if (pin[i] != ref_dev[i]) ok = false;
            }
            // leg 3: capture -> instantiate -> launch records the node
            if (ok) {
                cudaMemcpy(dr, res_in.data(), ne * 4, cudaMemcpyHostToDevice);
                cudaGraph_t g = nullptr; cudaGraphExec_t gx = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    hc_combine_dev(dr, db, di, E, HC, stream);
                    if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g &&
                        cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0) == cudaSuccess) {
                        cudaGraphDestroy(g);
                        ok = graph_launch(gx, stream) == cudaSuccess
                            && cudaStreamSynchronize(stream) == cudaSuccess
                            && cudaMemcpy(got.data(), dr, ne * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
                        cudaGraphExecDestroy(gx);
                    } else { ok = false; if (g) cudaGraphDestroy(g); }
                } else { ok = false; }
                // replay must be BIT-EXACT with leg 1 (isolates capture, not math)
                if (ok)
                    for (size_t i = 0; i < ne && ok; ++i)
                        if (got[i] != ref_dev[i]) ok = false;
            }
            cudaFree(dr); cudaFree(db); cudaFree(di);
            if (pin) cudaFreeHost(pin);
            if (stream) cudaStreamDestroy(stream);
            fprintf(stderr, "hc combine selftest: %s (max abs %.2e, max rel %.2e)\n",
                ok ? "PASS" : "FAIL", max_abs, max_rel);
            return ok;
        }

        bool hc_combine_selftest() {
            static int latch = -1;
            if (latch < 0) {
                const char* off = getenv("FNX_GRAPH_STEP");
                if (off && off[0] == '0') {
                    fprintf(stderr, "hc combine selftest: skipped (FNX_GRAPH_STEP=0)\n");
                    latch = 1;
                }
                else latch = hc_selftest_run() ? 1 : 0;
            }
            return latch == 1;
        }

        __global__ void tick_kernel(uint32_t* value) { ++*value; }

        static void gs_fail(const char* what) {
            fprintf(stderr, "graph step selftest: FAIL %s\n", what);
        }

        static bool gs_run_selftest() {
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                gs_fail("stream create"); return false;
            }
            uint32_t* host = nullptr;
            uint32_t* flag_dev = nullptr;
            uint32_t* value = nullptr;
            if (cudaHostAlloc((void**)&host, sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer((void**)&flag_dev, host, 0) != cudaSuccess) {
                gs_fail("mapped flag alloc"); return false;
            }
            if (cudaMalloc((void**)&value, sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(value, 0, sizeof(uint32_t)) != cudaSuccess) {
                gs_fail("device counter"); return false;
            }
            *host = 0;

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
                gs_fail("begin capture"); return false;
            }
            wait_flag_ge(flag_dev, 1, stream);
            for (int i = 0; i < 4096; ++i) tick_kernel<<<1, 1, 0, stream>>>(value);
            // Capture discipline (Strata graph.cpp:96): check the error BEFORE EndCapture.
            if (cudaGetLastError() != cudaSuccess) {
                cudaGraph_t junk = nullptr;
                cudaStreamEndCapture(stream, &junk);
                if (junk) cudaGraphDestroy(junk);
                gs_fail("capture body left an error"); return false;
            }
            if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) {
                gs_fail("end capture"); return false;
            }
            size_t nodes = 0;
            bool pass = false;   // single result flag; cleanup always runs
            cudaGraphGetNodes(graph, nullptr, &nodes);
            if (nodes == 0) {
                cudaGraphDestroy(graph);
                gs_fail("zero-node capture"); return false;
            }
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                cudaGraphDestroy(graph); graph = nullptr;
                gs_fail("instantiate"); return false;
            }
            if (cudaGraphUpload(exec, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                gs_fail("upload");   // keep exec/graph: cleanup below still runs
            }
            else {
                // 1) launch from the helper thread; the graph must WAIT for host
                //    service, the service must proceed with no launch deadlock,
                //    and every node must run.
                std::atomic<bool> done{ false }, timed_out{ false };
                std::thread watchdog([&] {
                    const auto start = std::chrono::steady_clock::now();
                    while (!done && std::chrono::steady_clock::now() - start < std::chrono::seconds(8))
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    if (!done) { timed_out = true; *(volatile uint32_t*)host = 1; }
                });
                bool ok = true;
                {
                    HostGraphLaunch launch(exec, stream, 0, true,
                        [&] { *(volatile uint32_t*)host = 1; });
                    if (launch.status() != cudaSuccess) ok = false;
                    if (ok && launch.query() != cudaErrorNotReady) ok = false;  // must be WAITING on the flag
                    *(volatile uint32_t*)host = 1;
                    if (launch.finish() != cudaSuccess) ok = false;
                    if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
                }
                done = true;
                watchdog.join();
                pass = ok;
                if (timed_out) { gs_fail("host service deadlocked behind the launch"); pass = false; }
                unsigned count = 0;
                if (pass && (cudaMemcpy(&count, value, sizeof(count), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    count != 4096u)) {
                    gs_fail("window 1 node count");
                    pass = false;
                }

                // 2) an early-returning launcher must RELEASE the GPU-side waits
                //    (destructor path) and still drain the real graph (#267).
                if (pass) {
                    *host = 0;
                    std::atomic<bool> released{ false };
                    {
                        HostGraphLaunch launch(exec, stream, 0, true,
                            [&] { released = true; *(volatile uint32_t*)host = 1; });
                        // scope ends while the launcher thread is still blocked
                        // behind the in-graph wait: the destructor must release.
                    }
                    if (!released) { gs_fail("early return did not release waits"); pass = false; }
                    if (pass && cudaStreamSynchronize(stream) != cudaSuccess) {
                        gs_fail("early-return drain"); pass = false;
                    }
                    if (pass && (cudaMemcpy(&count, value, sizeof(count), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        count != 8192u)) {
                        gs_fail("early-return node count"); pass = false;
                    }
                }
                if (pass) {
                    fprintf(stderr, "graph step selftest: PASS (%zu-node graph, in-graph host-flag wait, "
                        "helper-thread launch, early-release drain)\n", nodes);
                }
            }
            cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            cudaFree(value);
            cudaFreeHost(host);
            cudaStreamDestroy(stream);
            return pass;
        }

        bool graph_step_selftest() {
            static int latch = -1;
            if (latch < 0) {
                const char* off = getenv("FNX_GRAPH_STEP");
                if (off && off[0] == '0') {
                    fprintf(stderr, "graph step selftest: skipped (FNX_GRAPH_STEP=0)\n");
                    latch = 1;
                }
                else {
                    latch = gs_run_selftest() ? 1 : 0;
                }
            }
            return latch == 1;
        }

        // ---- D10.7 (revised): ONE step graph, module bodies recorded inline --
        // Measured on this box (CUDA 13.x, 2026-12-31): cudaGraphLaunch during
        // stream capture is REFUSED - an instantiated graph cannot be nested
        // as a child node of a host-built capture. Strata proves the way: no
        // child graphs anywhere; the whole-step verify graph records every
        // module's kernel sequence INLINE inside one capture. So the step
        // graph re-records the gdn/hc/rt body sequences (their capture-body
        // functions, un-wrapped) instead of launching their graphs.
        // This probe is exactly that shape: two "module bodies" (wait node +
        // work) re-recorded inline, waits waiting on ONE monotonic mapped
        // flag with values baked at capture (1 then 2 - the Strata ring), the
        // host raising the flag from outside while the graph runs, window A
        // observable (via a separate peek stream - a copy on the graph's own
        // stream would serialize behind it) while window B is still held,
        // 2 replays.
        __global__ void cg_body_write_kernel(uint32_t* slot, uint32_t v) { *slot = v; }

        static bool cg_run_selftest() {
            bool pass = false;
            cudaStream_t stream = nullptr, peek = nullptr;
            uint32_t* host_flag = nullptr;      // mapped pinned [flag]
            uint32_t* dev_flag = nullptr;       // device alias
            uint32_t* slots = nullptr;          // device [2]
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            size_t nodes = 0;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaStreamCreateWithFlags(&peek, cudaStreamNonBlocking) != cudaSuccess) {
                gs_fail("cg stream create"); goto done;
            }
            if (cudaHostAlloc((void**)&host_flag, 64, cudaHostAllocMapped) != cudaSuccess) {
                gs_fail("cg mapped flag"); goto done;
            }
            memset(host_flag, 0, 64);
            if (cudaHostGetDevicePointer((void**)&dev_flag, host_flag, 0) != cudaSuccess) {
                gs_fail("cg flag alias"); goto done;
            }
            if (cudaMalloc((void**)&slots, 8) != cudaSuccess) { gs_fail("cg slots"); goto done; }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                gs_fail("cg begin"); goto done;
            }
            wait_flag_ge(dev_flag, 1, stream);                            // "layer A gate"
            cg_body_write_kernel<<<1, 1, 0, stream>>>(slots, 0xA1u);     // "A body inline"
            wait_flag_ge(dev_flag, 2, stream);                            // "layer B gate"
            cg_body_write_kernel<<<1, 1, 0, stream>>>(slots + 1, 0xB2u); // "B body inline"
            if (cudaStreamEndCapture(stream, &graph) != cudaSuccess) { gs_fail("cg end"); goto done; }
            if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess || nodes != 4) {
                gs_fail("cg node count"); goto done;
            }
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                gs_fail("cg instantiate"); goto done;
            }
            if (cudaGraphUpload(exec, stream) != cudaSuccess) { gs_fail("cg upload"); goto done; }
            for (int rep = 0; rep < 2; ++rep) {
                const uint32_t z[2] = { 0u, 0u };
                if (cudaMemcpyAsync(slots, z, 8, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) { gs_fail("cg clear"); goto done; }
                *host_flag = 0;
                if (graph_launch(exec, stream) != cudaSuccess) { gs_fail("cg launch"); goto done; }
                // Serve window A only; window B must still be held after it.
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                *host_flag = 1;
                bool mid = false;
                uint32_t seen[2] = { 0u, 0u };
                const auto t0 = std::chrono::steady_clock::now();
                while (!mid) {
                    if (cudaMemcpyAsync(seen, slots, 8, cudaMemcpyDeviceToHost, peek) == cudaSuccess &&
                        cudaStreamSynchronize(peek) == cudaSuccess &&
                        seen[0] == 0xA1u && seen[1] == 0u) {
                        mid = true; break;
                    }
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(500)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                if (!mid) { gs_fail("cg window A not served-while-B-held"); goto done; }
                *host_flag = 2;                       // serve window B
                bool served = false;
                const auto t1 = std::chrono::steady_clock::now();
                while (!served) {
                    if (cudaStreamQuery(stream) == cudaSuccess) { served = true; break; }
                    if (std::chrono::steady_clock::now() - t1 > std::chrono::seconds(5)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (!served) { gs_fail("cg not served"); goto done; }
                uint32_t hb[2] = { 0u, 0u };
                if (cudaMemcpy(hb, slots, 8, cudaMemcpyDeviceToHost) != cudaSuccess) { gs_fail("cg readback"); goto done; }
                if (hb[0] != 0xA1u || hb[1] != 0xB2u) { gs_fail("cg window outputs wrong"); goto done; }
            }
            pass = true;
            fprintf(stderr, "inline step graph selftest: PASS (%zu nodes, 2 inline bodies, "
                "monotonic mapped flag served post-launch, A observed while B held, 2 replays)\n",
                nodes);
        done:
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (slots) cudaFree(slots);
            if (host_flag) cudaFreeHost(host_flag);
            if (peek) cudaStreamDestroy(peek);
            if (stream) cudaStreamDestroy(stream);
            return pass;
        }

        bool inline_step_graph_selftest() {
            static int latch = -1;
            if (latch < 0) {
                const char* off = getenv("FNX_GRAPH_STEP");
                if (off && off[0] == '0') {
                    fprintf(stderr, "inline step graph selftest: skipped (FNX_GRAPH_STEP=0)\n");
                    latch = 1;
                }
                else {
                    latch = cg_run_selftest() ? 1 : 0;
                }
            }
            return latch == 1;
        }

    } // namespace cuda
} // namespace fnx
