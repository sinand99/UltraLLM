// verify.cpp - P11-D D10b whole-step Verifier (see verify.h).
//
// C1: step-graph harness. Shape mirrors cuda::inline_step_graph_selftest
// (proven on WDDM, 2026-12-31) but drives it through the gstep plumbing
// (graph.cpp) and through the exact node kinds a real step uses:
//   copy_i32_from_mapped  - token/pos/n_kv and MoE rows enter as nodes
//   wait_flag_ge          - MoE boundary, value baked at capture (ring 1,3)
//   doorbell_publish      - seq++ in mapped pinned, no host sync
//   (copy work between gates - stands in for the module bodies in C2/C3)
// The host services the ring after launch (the launch call returns early;
// proven) and observes window A while window B is still held - i.e. the
// graph really runs WHILE the host serves, which is the whole point of
// the D10.1 stream split.
#include "verify.h"
#include "graph.h"
#include "../cuda/graph_step.cuh"
#include "log.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace fnx {
    namespace verify {

        bool enabled() {
            static const bool on = [] {
                // P11-G: graph decode is the default path (capture works
                // first-try, token parity proven 12-24). FNX_GRAPH_DECODE=0
                // opts back out to the eager pipeline.
                const char* e = getenv("FNX_GRAPH_DECODE");
                return !(e && e[0] == '0');
            }();
            return on;
        }

        namespace {

            // mapped control block layout (u32 indices):
            constexpr int CTRL_RING = 0;
            constexpr int CTRL_SEQ = 1;
            constexpr int MAP_A = 8;   // 4 ints each
            constexpr int MAP_B = 12;
            constexpr int MAP_C = 16;
            constexpr int I32S = 4;

            bool wait_seq(const volatile uint32_t* seq, uint32_t want,
                cudaStream_t poke, int timeout_ms) {
                // Strata graph.hpp NOTE 1: a pure memory spin never advances
                // submitted work under WDDM - poke the driver on another stream.
                const auto t0 = std::chrono::steady_clock::now();
                while (*seq < want) {
                    cudaStreamQuery(poke);
                    if (std::chrono::steady_clock::now() - t0 >
                        std::chrono::milliseconds(timeout_ms)) return false;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return true;
            }

            bool run_selftest(std::string& err) {
                cudaStream_t stream = nullptr, peek = nullptr;
                uint32_t* ctlH = nullptr;   // mapped: ring, seq, payloads
                uint32_t* ringD = nullptr;  // device aliases (same UVA addrs)
                uint32_t* seqD = nullptr;
                int32_t* dBuf = nullptr;    // device [3*I32S]
                gstep::StepGraph sg;
                bool pass = false;
                if (true) {   // body; goto done for cleanup (graph_step.cu shape)
                if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
                    cudaStreamCreateWithFlags(&peek, cudaStreamNonBlocking) != cudaSuccess) {
                    err = "stream create"; goto done;
                }
                if (cudaHostAlloc((void**)&ctlH, 128, cudaHostAllocMapped) != cudaSuccess) {
                    err = "mapped ctl"; goto done;
                }
                memset(ctlH, 0, 128);
                if (cudaHostGetDevicePointer((void**)&ringD, ctlH, 0) != cudaSuccess) {
                    err = "ctl alias"; goto done;
                }
                seqD = ringD + 1;
                if (cudaMalloc((void**)&dBuf, 3 * I32S * 4) != cudaSuccess) {
                    err = "device buf"; goto done;
                }
                // Fixed payloads (written once; the copy nodes read them live).
                for (int i = 0; i < I32S; ++i) {
                    ctlH[MAP_A + i] = 0xA0 + i;
                    ctlH[MAP_B + i] = 0xB0 + i;
                    ctlH[MAP_C + i] = 0xC0 + i;
                }

                auto walk = [&] {
                    cuda::copy_i32_from_mapped(dBuf, (const int32_t*)(ctlH + MAP_A), I32S, stream);
                    cuda::wait_flag_ge(ringD, 1, stream);                    // MoE gate 1
                    cuda::copy_i32_from_mapped(dBuf + I32S, (const int32_t*)(ctlH + MAP_B), I32S, stream);
                    cuda::doorbell_publish((volatile uint32_t*)seqD, stream);
                    cuda::wait_flag_ge(ringD, 3, stream);                    // MoE gate 2
                    cuda::copy_i32_from_mapped(dBuf + 2 * I32S, (const int32_t*)(ctlH + MAP_C), I32S, stream);
                    cuda::doorbell_publish((volatile uint32_t*)seqD, stream);
                };
                if (!gstep::capture(sg, stream, walk, err)) goto done;

                for (int rep = 0; rep < 2; ++rep) {
                    const int32_t z[3 * I32S] = {};
                    if (cudaMemcpyAsync(dBuf, z, sizeof(z), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) { err = "clear"; goto done; }
                    ctlH[CTRL_RING] = 0;
                    ctlH[CTRL_SEQ] = 0;
                    // Fence: the ring/seq writes must reach the GPU-visible
                    // mapped page before the launch (x86 store buffer is fine,
                    // keep it explicit for the reader).
                    std::atomic_thread_fence(std::memory_order_seq_cst);

                    if (!gstep::replay(sg, stream, err)) goto done;
                    // Serve gate 1 immediately (the graph's first wait); the
                    // gate-2 ring value is raised only after window A proved.
                    ctlH[CTRL_RING] = 1;
                    std::atomic_thread_fence(std::memory_order_seq_cst);

                    // Gate 1 must hold gate 2: after serving gate 1, window C
                    // is still empty while seq (gate 1's publish) has landed.
                    if (!wait_seq((volatile uint32_t*)&ctlH[CTRL_SEQ], 1, peek, 3000)) {
                        err = "publish 1 not observed"; goto done;
                    }
                    {
                        int32_t mid[3 * I32S] = {};
                        bool okMid = false;
                        const auto t0 = std::chrono::steady_clock::now();
                        while (!okMid) {
                            if (cudaMemcpyAsync(mid, dBuf, sizeof(mid), cudaMemcpyDeviceToHost, peek) == cudaSuccess &&
                                cudaStreamSynchronize(peek) == cudaSuccess) {
                                okMid = true;
                                for (int i = 0; i < I32S; ++i) {
                                    if (mid[i] != 0xA0 + i || mid[I32S + i] != 0xB0 + i ||
                                        mid[2 * I32S + i] != 0) { okMid = false; break; }
                                }
                            }
                            if (okMid) break;
                            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(1000)) {
                                err = "window A/B served wrong"; goto done;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    }
                    ctlH[CTRL_RING] = 3;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (!wait_seq((volatile uint32_t*)&ctlH[CTRL_SEQ], 2, peek, 3000)) {
                        err = "publish 2 not observed"; goto done;
                    }
                    bool done = false;
                    const auto t1 = std::chrono::steady_clock::now();
                    while (!done) {
                        if (cudaStreamQuery(peek) == cudaSuccess) { done = true; break; }
                        if (std::chrono::steady_clock::now() - t1 > std::chrono::seconds(5)) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    if (!done) { err = "stream not drained"; goto done; }
                    // The graph's own stream must be idle too (it ran on it).
                    if (cudaStreamQuery(stream) != cudaSuccess) { err = "graph stream busy"; goto done; }
                    int32_t hb[3 * I32S] = {};
                    if (cudaMemcpy(hb, dBuf, sizeof(hb), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "readback"; goto done;
                    }
                    for (int i = 0; i < I32S; ++i) {
                        if (hb[i] != 0xA0 + i || hb[I32S + i] != 0xB0 + i ||
                            hb[2 * I32S + i] != 0xC0 + i) { err = "payload mismatch"; goto done; }
                    }
                    if (ctlH[CTRL_SEQ] != 2) { err = "seq wrong"; goto done; }
                }
                    fprintf(stderr, "verify step graph: PASS (%zu nodes, mapped copy + "
                        "ring gates 1/3 + publish, A served while B held, 2 replays)\n", sg.nodes);
                    pass = true;
                }
            done:
                if (sg.exec) cudaGraphExecDestroy(sg.exec);
                if (sg.graph) cudaGraphDestroy(sg.graph);
                if (dBuf) cudaFree(dBuf);
                if (ctlH) cudaFreeHost(ctlH);
                if (peek) cudaStreamDestroy(peek);
                if (stream) cudaStreamDestroy(stream);
                return pass;
            }

        } // namespace

        bool step_graph_selftest() {
            static int latch = -1;
            if (latch < 0) {
                const char* off = getenv("FNX_GRAPH_STEP");
                if (off && off[0] == '0') {
                    fprintf(stderr, "verify step graph: skipped (FNX_GRAPH_STEP=0)\n");
                    latch = 1;
                }
                else {
                    std::string err;
                    latch = run_selftest(err) ? 1 : 0;
                    if (!latch) fprintf(stderr, "verify step graph: FAIL (%s)\n", err.c_str());
                }
            }
            return latch == 1;
        }

    } // namespace verify
} // namespace fnx
