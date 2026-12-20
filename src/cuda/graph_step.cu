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
#include <atomic>
#include <chrono>
#include <thread>

namespace fnx {
    namespace cuda {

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

        __global__ void doorbell_publish_kernel(volatile uint32_t* seq) {
            __threadfence_system();
            *seq += 1;
        }

        void doorbell_publish(volatile uint32_t* seq, cudaStream_t stream) {
            doorbell_publish_kernel<<<1, 1, 0, stream>>>(seq);
        }

        // ---- the box proof (Strata tests/core/host_graph_launch_test.cu) ----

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
                bool pass = ok;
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
            return false;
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

    } // namespace cuda
} // namespace fnx
