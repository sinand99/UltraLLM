// moe_graph.cu - see moe_graph.cuh. Device-side MoE for the captured step
// graph (non-split Qwen3.8-Flash-Next design, verify.cpp): profile-ranked
// experts are seeded once into the pre-reserved slab (no allocation after the
// arena pin), unseeded pairs keep reading their blobs from the pinned host
// blobs through the device alias of the pinned region ("... or mapped",
// verify.cpp's MAPPED tier), shared expert inside the same graph, combine =
// k-ascending weighted sum + shared row last (the engine's own moe_service
// order, kernels/cuda/native_moe.cu combine).
#include "moe_graph.cuh"
#include "gemv_quant.cuh"
#include <cuda_runtime.h>
#include <cstring>
#include <cstdio>
#include <vector>

namespace fnx {
    namespace cuda {

namespace {

    // Passed by value into every kernel: device addresses only.
    struct MgTables {
        int NL, NX, NU;
        const size_t* ep[3];             // [NL*NX] per-pair segment addresses (slab or pinned host)
        const int* slot_of;              // [NL*NX] resident slot index, -1 = host blob
        size_t* pairs;                   // [3][NU] this layer's segment addresses (device)
        const int* topi;                 // [NU] device top-k ids (router graph output)
        const float* topw;               // [NU] device renormalized weights
        int* stat;                       // [2] cumulative hits, misses
    };

    MgTables g_mg;
    bool g_mg_ready = false;
    bool g_mg_armed = false;
    int64_t g_mg_E = 0, g_mg_FE = 0, g_mg_FSH = 0;
    int g_mg_NU = 0;
    float* g_mg_logits = nullptr;   // [NX] router logits (device, fixed)
    float* g_mg_shlogit = nullptr;  // [1] shared gate dot
    float* g_mg_shg = nullptr;      // [FE]
    float* g_mg_shu = nullptr;      // [FE]
    float* g_mg_shh = nullptr;      // [FE]
    float* g_mg_sho = nullptr;      // [E]
    float* g_mg_selfx = nullptr;    // [E] one-hot input for the self-check
    int* g_mg_dts = nullptr;        // [NU] token indices: always 0 (T=1)

    // Host-side shadow of the tables, filled while seeding, uploaded once at
    // mg_seed_flush (device tables are fixed after that: nothing evicts).
    std::vector<size_t> g_mg_hep[3];
    std::vector<int> g_mg_hslot;
    int g_mg_seeded = 0;

    // Turn the router's ids into the layer's blob segment addresses. One warp;
    // fixed grid; runs before the expert GEMVs inside the graph. The reference
    // engine's grouped()/resident_plan pattern (verify.cpp) in its T=1 form:
    // our data plane is per-pair addresses, so no dedup/group scan is needed.
    __global__ void mg_ptrs_kernel(MgTables t, int L) {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x & 31;
        const int base = L * t.NX;
        int hits = 0;
        for (int j = lane; j < t.NU; j += 32) {
            const int g = base + t.topi[j];
            t.pairs[0 * (size_t) t.NU + j] = t.ep[0][g];
            t.pairs[1 * (size_t) t.NU + j] = t.ep[1][g];
            t.pairs[2 * (size_t) t.NU + j] = t.ep[2][g];
            if (t.slot_of[g] >= 0) ++hits;
        }
        hits += __shfl_down_sync(0xffffffffu, hits, 16);
        hits += __shfl_down_sync(0xffffffffu, hits, 8);
        hits += __shfl_down_sync(0xffffffffu, hits, 8);
        hits += __shfl_down_sync(0xffffffffu, hits, 2);
        hits += __shfl_down_sync(0xffffffffu, hits, 1);
        if (lane == 0 && t.stat) { t.stat[0] += hits; t.stat[1] += t.NU - hits; }
    }

    // Shared expert swiglu: the host path's exact expression
    // (forward.cpp `h[j] = silu(g[j]) * u[j]`, silu = x*sigmoid(x)).
    __global__ void mg_swiglu_sh_kernel(const float* g, const float* u, float* h, int fe) {
        const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= fe) return;
        const float gv = g[i];
        h[i] = gv * (1.0f / (1.0f + expf(-gv))) * u[i];
    }

    // combine: acc = k-ascending sum of parts*topw, then + sigmoid(gate_dot)
    // * shared row (the engine's own order).
    __global__ void mg_combine_kernel(const float* parts, const float* topw,
        const float* shlogit, const float* shared, float* out, int k, int e_n) {
        const int col = (int) blockIdx.x * blockDim.x + threadIdx.x;
        const int e_n2 = e_n;
        if (col >= e_n) return;
        float sum = parts[col] * topw[0];
        for (int expert = 1; expert < k; ++expert)
            sum += parts[(size_t) expert * e_n + col] * topw[expert];
        const float sg = 1.0f / (1.0f + expf(-shlogit[0]));
        out[col] = sum + shared[col] * sg;
    }

}   // anon

bool mg_init(const MgInit& in, std::string& err) {
    if (g_mg_ready) return true;
    if (in.NL <= 0 || in.NX <= 0 || in.NU <= 0 || in.E <= 0 || in.FE <= 0) {
        err = "mg: bad geometry"; return false;
    }
    const int64_t FSH = in.FSH > 0 ? in.FSH : in.FE;
    const size_t NP = (size_t) in.NL * in.NX;

    cudaStream_t s = native_stream();
    if (!s) { err = "mg: no native stream"; return false; }

    MgTables t;
    memset(&t, 0, sizeof(t));
    t.NL = in.NL; t.NX = in.NX; t.NU = in.NU;
    bool bad = false;
    auto A = [&](void** p, size_t bytes) {
        if (!bytes) return;
        if (cudaMalloc(p, bytes) != cudaSuccess) { cudaGetLastError(); bad = true; }
    };
    for (int i = 0; i < 3; ++i) A((void**) &t.ep[i], sizeof(size_t) * NP);
    A((void**) &t.slot_of, sizeof(int) * NP);
    A((void**) &t.pairs, sizeof(size_t) * 3 * (size_t) in.NU);
    A((void**) &t.stat, sizeof(int) * 2);
    A((void**) &g_mg_logits, sizeof(float) * (size_t) in.NX);
    A((void**) &g_mg_shlogit, sizeof(float));
    A((void**) &g_mg_shg, sizeof(float) * (size_t) FSH);
    A((void**) &g_mg_shu, sizeof(float) * (size_t) FSH);
    A((void**) &g_mg_shh, sizeof(float) * (size_t) FSH);
    A((void**) &g_mg_sho, sizeof(float) * (size_t) in.E);
    A((void**) &g_mg_selfx, sizeof(float) * (size_t) in.E);
    A((void**) &g_mg_dts, sizeof(int) * (size_t) in.NU);
    if (bad) { err = "mg: device allocation failed"; return false; }
    if (!moe_step_ensure(in.E, in.FE, in.NU)) { err = "mg: moe staging ensure failed"; return false; }

    for (int seg = 0; seg < 3; ++seg) g_mg_hep[seg].assign(NP, 0);
    g_mg_hslot.assign(NP, -2);   // -2 unset, -1 host blob, >=0 resident slot
    g_mg_seeded = 0;

    std::vector<int> h_dts((size_t) in.NU, 0);
    cudaMemcpyAsync(g_mg_dts, h_dts.data(), sizeof(int) * in.NU, cudaMemcpyHostToDevice, s);
    const int z[2] = { 0, 0 };
    cudaMemcpyAsync(t.stat, z, sizeof(z), cudaMemcpyHostToDevice, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) { cudaGetLastError(); err = "mg: table upload failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "mg: table upload"; return false; }

    g_mg = t;
    g_mg_E = in.E; g_mg_FE = in.FE; g_mg_NU = in.NU; g_mg_FSH = FSH;
    g_mg_armed = false;
    g_mg_ready = true;
    return true;
}

bool mg_ready() { return g_mg_ready; }
bool mg_armed() { return g_mg_armed; }
void mg_disarm() { g_mg_armed = false; }

void mg_set(int L, int e, int64_t g_addr, int64_t u_addr, int64_t d_addr,
    bool resident) {
    if (!g_mg_ready || L < 0 || L >= g_mg.NL || e < 0 || e >= g_mg.NX) return;
    const size_t idx = (size_t) L * g_mg.NX + e;
    if (g_mg_hslot[idx] >= 0) --g_mg_seeded;   // re-set of a resident pair
    g_mg_hslot[idx] = resident ? g_mg_seeded++ : -1;
    g_mg_hep[0][idx] = (size_t) g_addr;
    g_mg_hep[1][idx] = (size_t) u_addr;
    g_mg_hep[2][idx] = (size_t) d_addr;
}

bool mg_seed_flush(std::string& err) {
    if (!g_mg_ready) { err = "mg: not ready"; return false; }
    const size_t NP = (size_t) g_mg.NL * g_mg.NX;
    cudaStream_t s = native_stream();
    // Fail closed BEFORE the tables go live: the host-blob entries are read
    // INSIDE the GEMV kernels via the device alias, so every non-resident
    // address must be host-registered pinned memory. A pageable pointer would
    // fault at replay, far from the cause.
    for (size_t i = 0; i < NP; ++i) {
        if (g_mg_hslot[i] < 0 && g_mg_hslot[i] != -1) { err = "mg: table entry unset"; return false; }
        if (g_mg_hslot[i] >= 0) continue;
        if (!g_mg_hep[0][i] || !g_mg_hep[1][i] || !g_mg_hep[2][i]) { err = "mg: table entry null"; return false; }
        cudaPointerAttributes at{};
        if (cudaPointerGetAttributes(&at, (const void*) g_mg_hep[0][i]) != cudaSuccess
            || at.type != cudaMemoryTypeHost) {
            cudaGetLastError();
            err = "mg: host blob not device-accessible (not pinned)";
            return false;
        }
    }
    for (int seg = 0; seg < 3; ++seg)
        cudaMemcpyAsync((void*) g_mg.ep[seg], g_mg_hep[seg].data(),
            sizeof(size_t) * NP, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync((void*) g_mg.slot_of, g_mg_hslot.data(), sizeof(int) * NP,
        cudaMemcpyHostToDevice, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) { cudaGetLastError(); err = "mg: seed flush failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "mg: seed flush"; return false; }
    g_mg_armed = true;
    printf("[MEM] moe-graph: %d/%zu pairs resident (device slab), %llu read from pinned host\n",
        g_mg_seeded, (unsigned long long) NP,
        (unsigned long long) (NP - (size_t) g_mg_seeded));
    return true;
}

bool mg_selftest_row(int L, int e, int gu_kind, int dn_kind,
    std::vector<float>& row_out, std::string& err) {
    if (!g_mg_ready || L < 0 || L >= g_mg.NL || e < 0 || e >= g_mg.NX) {
        err = "mg: selftest bad pair"; return false;
    }
    const size_t idx = (size_t) L * g_mg.NX + e;
    // One-hot input, deterministic and small.
    std::vector<float> hx((size_t) g_mg_E, 0.f);
    hx[3] = 1.f;
    cudaStream_t s = native_stream();
    if (cudaMemcpyAsync(g_mg_selfx, hx.data(), sizeof(float) * (size_t) g_mg_E,
        cudaMemcpyHostToDevice, s) != cudaSuccess) { cudaGetLastError(); err = "mg: selftest copy"; return false; }
    // Run the expert GEMVs reading the TABLE addresses (single pair).
    if (!moe_step_gu_dn(1, g_mg.ep[0] + idx, g_mg.ep[1] + idx,
        g_mg.ep[2] + idx,         g_mg_dts, g_mg_selfx, g_mg_E, g_mg_FE, gu_kind, dn_kind)) {
        err = "mg: selftest moe_step refused"; return false;
    }
    if (cudaMemcpyAsync(hx.data(), moe_step_o_dev(), sizeof(float) * (size_t) g_mg_E,
        cudaMemcpyDeviceToHost, s) != cudaSuccess) { cudaGetLastError(); err = "mg: selftest readback"; return false; }
    if (cudaStreamSynchronize(s) != cudaSuccess) { cudaGetLastError(); err = "mg: selftest sync"; return false; }
    row_out.swap(hx);
    return true;
}

float* mg_logits() { return g_mg_logits; }
float* mg_shlogit() { return g_mg_shlogit; }
float* mg_shg() { return g_mg_shg; }
float* mg_shu() { return g_mg_shu; }
float* mg_shh() { return g_mg_shh; }
float* mg_sho() { return g_mg_sho; }

bool mg_step_layer(int L, const float* d_x, int gu_kind, int dn_kind) {
    if (!g_mg_ready || L < 0 || L >= g_mg.NL || !d_x) return false;
    const int32_t* ids = native_router_dev_ids();
    const float* w = native_router_dev_weights();
    if (!ids || !w) return false;
    g_mg.topi = (const int*) ids;
    g_mg.topw = w;
    cudaStream_t s = native_stream();
    mg_ptrs_kernel << <1, 32, 0, s >> > (g_mg, L);
    if (cudaGetLastError() != cudaSuccess) return false;
    return moe_step_gu_dn(g_mg.NU, g_mg.pairs, g_mg.pairs + (size_t) g_mg_NU,
        g_mg.pairs + 2 * (size_t) g_mg_NU, g_mg_dts, d_x, g_mg_E, g_mg_FE,
        gu_kind, dn_kind);
}

bool mg_step_sh_swiglu() {
    if (!g_mg_ready) return false;
    const int blk = 256;
    mg_swiglu_sh_kernel << <(unsigned) ((g_mg_FSH + blk - 1) / blk), blk, 0,
        native_stream() >> > (g_mg_shg, g_mg_shu, g_mg_shh, (int) g_mg_FSH);
    return cudaGetLastError() == cudaSuccess;
}

bool mg_step_combine(float* d_blk) {
    if (!g_mg_ready || !d_blk || !g_mg.topw) return false;
    const int blk = 256;
    mg_combine_kernel << <(unsigned) ((g_mg_E + blk - 1) / blk), blk, 0,
        native_stream() >> > (moe_step_o_dev(), g_mg.topw, g_mg_shlogit,
        g_mg_sho, d_blk, g_mg_NU, (int) g_mg_E);
    return cudaGetLastError() == cudaSuccess;
}

void mg_stats(long long& hits, long long& misses) {
    hits = misses = 0;
    if (!g_mg_ready) return;
    int h[2] = { 0, 0 };
    if (cudaMemcpy(h, g_mg.stat, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    hits = h[0]; misses = h[1];
}

}   // namespace cuda
}   // namespace fnx
