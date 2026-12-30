// src/core/prefill/chunk_plan.cpp - implementation of the A3 auto-chunk
// planner (header = the rule's documentation). Code moved verbatim from
// forward.cpp gpu_reserve_all / pf_stream_floor (owner refactor request,
// 2026-12-30). Behaviour must not change; the ktest mirrors
// (prefill_rules2 fit_out test, prefill_region_selftest, moe_lend_selftest)
// cover the pricing.
#include "chunk_plan.hpp"

#include "fit_out_rule.hpp"
#include "small_card_rule.hpp"
#include "stream_floor_rule.hpp"
#include "switch_point_rule.hpp"
#include "../../cuda/gemv_quant.cuh"
#include "../log.h"

#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>

namespace fnx::prefill {

ChunkPlan plan_auto_chunk(int64_t slab_bytes, size_t slot_bytes,
    int64_t E, int64_t FE, int64_t NU, int64_t max_ctx) {
    ChunkPlan out;
    // ---- The auto-chunk LEND scan (row 1.3 A3, §6.4) -------------------
    // S 6.4 rule verbatim: the largest chunk whose buffers the expert
    // cache can LEND (generate.cpp:949/10500-10680). The chunk buffers
    // are NOT a VRAM reservation: at prompt entry the cache rolls back
    // its tail slots (T6 lend, forward.cpp) and the prompt carves its
    // ws from them (ws_region_acquire, gemv_quant.cu "P2 prefill
    // region") plus the MQ regions; the post-prompt REFILL (C3)
    // restores the slotted experts into the SAME slots. The cache never
    // shrinks permanently and the 512-arm ws/slab geometry NEVER
    // changes (P11-B: ws pointers are final before the pin; larger T
    // is a pointer SWAP for the duration of one prefill; the chainT
    // graph cache is dropped around the swap).
    // The scan mirrors their plan_lend: price(T) = ws_region_bytes(T)
    // + moe_mmq_borrow_bytes(T) (ktest: count == carve, monotone);
    // budget = max_take x exact per-pair bytes with max_take =
    // min(total-128, total*85%) - kAutoLendPct is 90 only at
    // pinned_share >= 0.9 (generate.cpp:10508); ours is 0.874 -> 85,
    // the same cap the runtime lend applies - the plan guarantees the
    // lend. Bisection: fit_out::biggest_chunk (their loop) on the
    // 256-grid; a bare auto reaches 8192 (10516).
    const size_t slab = (size_t)(slab_bytes > 0 ? slab_bytes : 0);
    const size_t total = slot_bytes ? slab / slot_bytes : 0;
    const size_t max_take = total > 128
        ? (std::min)(total - 128, total * 85 / 100) : 0;
    const size_t budget = max_take * slot_bytes;
    // A3 one-layout: ONE price - ws_region_bytes counts the whole chunk
    // layout INCLUDING the MMQ group buffers (the registered taker, same
    // sequence ws_region_acquire carves; Strata bytes_needed).
    auto fits_lend = [&](int64_t T) {
        return cuda::ws_region_bytes((int)T, E, FE, NU, max_ctx) <= budget;
    };
    const int64_t scanned = fit_out::biggest_chunk(8192, fits_lend);
    if (scanned > 512) {
        out.chunk = (int)scanned;
        LOGI("vram budget: planned chunk %lld - the cache lends "
            "%zu of %zu slots (%.0f MB max) for the prompt; layout "
            "%.0f MB at the planned chunk. keep %lld slots, "
            "cap 85%%; the post-prompt refill restores them.",
            (long long)scanned, max_take, total,
            (double)budget / 1e6,
            (double)cuda::ws_region_bytes((int)scanned, E, FE, NU, max_ctx) / 1e6,
            (long long)(total - max_take));
    } else {
        LOGI("vram budget: no chunk above 512 fits the lend "
            "budget (%.0f MB from %zu slots, keep %lld, cap "
            "85%%); staying at the default 512 arm",
            (double)budget / 1e6, total, (long long)(total - max_take));
    }
    // The small-card prompt path (small_card_rule.hpp; Strata's gate
    // generate.cpp:11695): auto chunk only (this arm), one CUDA card,
    // native pack; runs unless FNX_PF_SMALL starts with '0'. Under
    // 8,192-token chunks the per-chunk re-read of every streamed
    // expert is the cost; the unfused experts and, from two chunks
    // on, the layer-major walk read the same prompt 9-50% sooner
    // (RESULTS-DF2MEM, RTX 3080-class caches - this card's class).
    // Their re-scan for the unfused layout is a no-op here: the
    // grouped MMQ pipeline IS the unfused layout, so the chunk
    // cannot change. layer_major is consumed by task B's walk.
    if (out.chunk > 0 &&
        !(getenv("FNX_PF_SMALL") && getenv("FNX_PF_SMALL")[0] == '0')) {
        const char* le = getenv("FNX_PREFILL_LAYER_MAJOR");
        const SmallCardPromptPath pp = small_card_prompt_path(
            out.chunk, false /* hip */, 1 /* stages: one GPU */,
            true /* native IQ pack */, false /* defaults026 */,
            false /* no FNX_PF_FUSED switch in this engine */,
            le != nullptr && le[0] != '\0');
        if (pp.any()) {
            out.small_path = true;
            out.layer_major = pp.layer_major;
            LOGI("small expert cache: chunks under %lld tokens, the "
                "prompt takes the unfused experts%s (our default path "
                "already is that layout - nothing to re-plan). "
                "FNX_PF_SMALL=0 keeps the default path; "
                "FNX_PREFILL_LAYER_MAJOR set by hand wins.",
                (long long)kSmallCardChunkBelow,
                pp.layer_major ? " + the layer-major walk" : "");
        }
    }
    return out;
}

int64_t equal_cut_floor(int64_t resident_pairs, int64_t total_pairs,
    double link_gbps, int64_t slab_bytes) {
    // The equal-cut floor = Strata's Prefill::stream_all_min_tokens():
    // the switch-point floor computed from the measured card once the
    // cache is built (their set_card_expert_share at cache sizing;
    // switch_point_rule.hpp, ported row 1.3). Our engine has NO streamed
    // walk (the grouped MMQ pipeline is always the staged one), so the
    // floor serves ONLY as the equal-cut's last-chunk guard here - one
    // of its two uses in Strata. The facts:
    //   cc/sm = the device's compute capability / SM count (the rule's
    //           measured class is 8.6 - this RTX 3070 Ti is that class),
    //   link  = the P3c H2D probe (g_pcie_bw_gbs; Strata uses its own
    //           start-up probe the same way),
    //   blob  = the mean expert the cache holds: the reserved slab bytes
    //           / pairs resident (the cache fills the slab, so this IS
    //           their "mean expert blob" of the sizing).
    switch_point::DeviceClass d;
    d.cuda = true; d.discrete = true; d.single_gpu = true;
    d.link_probed = true;
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, 0) != cudaSuccess)
        return kStreamFloorDefault;
    d.cc_major = dp.major; d.cc_minor = dp.minor;
    int64_t floor_out = kStreamFloorDefault;
    switch_point::Card c;
    c.sm = dp.multiProcessorCount;
    c.link_gbps = link_gbps;
    c.blob_mb = resident_pairs > 0
        ? (double)(slab_bytes / (int64_t)resident_pairs) / 1e6 : 0.0;
    if (switch_point::enabled(d, switch_point::env_state(
            getenv("FNX_SWITCH_POINT"))))
        floor_out = switch_point::floor_for_card(resident_pairs, total_pairs, c);
    LOGI("switch point: cc %d.%d sm %d link %.2f GB/s blob %.2f "
        "MB pairs %lld/%lld -> equal floor %lld",
        dp.major, dp.minor, dp.multiProcessorCount,
        c.link_gbps, c.blob_mb, (long long)resident_pairs,
        (long long)total_pairs, (long long)floor_out);
    return floor_out;
}

}  // namespace fnx::prefill
