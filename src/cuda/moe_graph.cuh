// moe_graph.cuh - P11-G: the MoE half of a decoded token lives INSIDE the
// captured step graph. Mirrors the reference engine's window path
// (src/core/verify.cpp: device-side router, per-layer blob-pointer tables,
// grouped expert GEMVs, combine folded after the shared row) with ONE
// simplification the user asked for: NO host round-trip at all, so the CPU
// expert tier is not used. Residency is fixed: ranked experts are seeded once
// into the existing expert slab (no allocation after the arena pin - the seed
// reuses the pre-reserved segments exactly like the host-side cache build
// does); unseeded pairs keep pointing at the pinned host blobs, which the
// expert GEMV kernels read through the device alias (the reference engine's
// "staged (DMA) or MAPPED" PCIe tier, MAPPED branch).
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace fnx {
    namespace cuda {
        struct MgInit {
            int NL, NX, NU;              // layers, experts per layer, top-k
            int64_t E, FE;               // expert dims (must match the batch path)
            int64_t FSH;                 // shared-expert dims (0 = same as FE)
        };

        // Allocate tables + fixed device buffers. Call at reserve time
        // (gpu_reserve_all), before ws_mark_pinned. Pointing pairs at blobs
        // (mg_set) is separate and allocation-free.
        bool mg_init(const MgInit&, std::string& err);
        bool mg_ready();
        // True once every pair is addressed and the tables went live
        // (mg_seed_flush succeeded). The step graph refuses without it.
        bool mg_armed();

        // Point pair (L,e) at its blobs; sizes are per-class, the tables only
        // store addresses. Resident pairs: the caller already allocated the
        // three slab slots (moe_down_alloc) and uploaded (moe_down_upload).
        // Non-resident pairs: the PINNED HOST blob addresses - they are read
        // inside the expert GEMV kernels via the device alias, so
        // mg_seed_flush fail-closes if any is not host-registered. All calls
        // touch a host-side shadow only; one bulk upload at mg_seed_flush.
        void mg_set(int L, int e, int64_t g_addr, int64_t u_addr,
            int64_t d_addr, bool resident);
        bool mg_seed_flush(std::string& err);
        // Table self-check failed: retract the arming (capture declines).
        void mg_disarm();

        // One-hot self-check of the whole device-address chain: run the expert
        // GEMVs for pair (L,e) reading the TABLE addresses, return the row.
        // The caller byte-compares against the host-address path
        // (moe_gu_batch_submit) - same kernels, so equality is bit-exact.
        bool mg_selftest_row(int L, int e, int gu_kind, int dn_kind,
            std::vector<float>& row_out, std::string& err);

        // Fixed device buffers used by the walked layer (reused across layers;
        // the graph runs layers in stream order).
        float* mg_logits();             // [NX] router logits
        float* mg_shlogit();            // [1] shared-expert gate dot
        float* mg_shg();                // [FE] shared gate rows
        float* mg_shu();                // [FE] shared up rows
        float* mg_shh();                // [FE] shared swiglu
        float* mg_sho();                // [E] shared down rows

        // Record (capture mode) the MoE body of layer L: blob-pointer kernel
        // from the router's device ids, then gate/up+swiglu and down GEMVs.
        // The caller already ran the router GEMV into mg_logits() and
        // native_router_top10_dev(); d_x is the device FFN input row (the mix
        // output - hyper-connections carry the norms, the host path reads the
        // same unnormalized row).
        bool mg_step_layer(int L, const float* d_x, int gu_kind, int dn_kind);
        // Shared expert: swiglu(mg_shg, mg_shu) -> mg_shh. The caller GEMVs
        // ffn_down_shexp into mg_sho afterwards.
        bool mg_step_sh_swiglu();
        // combine: parts * topw (k-ascending, the engine's host order), then
        // + sigmoid(mg_shlogit) * mg_sho, into d_blk (the graph combine node
        // reads rc_blk_dev() unchanged).
        bool mg_step_combine(float* d_blk);

        // Cumulative device hit counters (read at a quany point, e.g. the
        // per-request stats line).
        void mg_stats(long long& hits, long long& misses);
    }
}
