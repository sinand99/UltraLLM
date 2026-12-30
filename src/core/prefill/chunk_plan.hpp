// src/core/prefill/chunk_plan.hpp - the R1.3 A3 auto-chunk planner
// (row 1.3, plan §6.4; extracted out of forward.cpp's gpu_reserve_all on
// owner request 2026-12-30: "refactor the new planner code to a new
// file"). The §6.4 rule lives here: the planned chunk is the LARGEST one
// the expert cache can LEND, priced with the exact mirrors the runtime
// lend applies (cuda::ws_region_bytes + cuda::moe_mmq_borrow_bytes vs
// the same tail-slot budget) - so a plan that is accepted guarantees the
// runtime lend succeeds. The small-card prompt-path decision
// (small_card_rule.hpp) runs right after the scan, exactly like Strata's
// gate at generate.cpp:11695.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fnx::prefill {

struct ChunkPlan {
    int chunk = 0;              // >512 only when the scan found one
    bool small_path = false;    // small_card_rule fired (log-only until B)
    bool layer_major = false;   // walk choice (task B consumes it)
};

// §6.4 scan (fit_out::biggest_chunk bisection on the 256 grid, bare auto
// ceiling 8192 = generate.cpp:10516) + the small-card gate after it.
//   slab_bytes   = the bytes the expert cache owns at the default arm
//                  (the reserved slab; reserve_rung(512) result),
//   slot_bytes   = the exact per-pair blob bytes, 256-rounded exactly as
//                  the runtime lend walk rounds them,
//   E/FE/NU      = model dims (n_embd, n_ff_exp, n_expert_used),
//   max_ctx      = the context the ws reserve priced the FA2 dense-mask
//                  plane at; the runtime MUST pass the same value (the
//                  price includes that plane).
// Logs both outcomes (the accepted plan, or why the 512 arm stays).
ChunkPlan plan_auto_chunk(int64_t slab_bytes, size_t slot_bytes,
    int64_t E, int64_t FE, int64_t NU, int64_t max_ctx);

// The equal-cut floor guard - the switch_point rule's only use in this
// engine (we have no streamed walk; the floor guards the equal-cut's last
// chunk). R1.3 NOTE #1/#2: the rule's constants are a foreign-card fit
// until our own sweep; unknown card or disabled = kStreamFloorDefault.
// Facts: measured H2D link (g_pcie_bw_gbs probe), the cache's resident
// pairs after build, the model's total pairs, and the slab bytes the
// cache holds (blob_mb = slab / pairs - Strata's "mean expert blob").
int64_t equal_cut_floor(int64_t resident_pairs, int64_t total_pairs,
    double link_gbps, int64_t slab_bytes);

}  // namespace fnx::prefill
