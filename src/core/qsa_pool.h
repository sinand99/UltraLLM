#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fnx {
namespace qsa {

// P6a grouping, transcribed from llama_memory_hybrid_idx::kpool_layout_update()
// and llama_memory_hybrid_idx_context::set_input_kpool().
//
// CONFIRMED from the reference:
//  * pools are COMPLETE blocks of kpool consecutive cells in sequence order
//    ("for (; j + kpool <= cells.size(); j += kpool)"); a partial block is
//    never pooled. The graph tensor is padded to max(64, PAD(n_real+1,64))
//    and the padding is masked -INF, so it is invisible.
//  * indexer_top_k counts CELLS: n_top_pool = top_k / kpool.
//  * a query at rank r sees nv = (r+1)/kpool pools -- its OWN open block is
//    not pooled -- and keeps n_tail = (r+1)%kpool cells taken backwards
//    from r.
//  * the pooled key is the mean of the raw keys, then RMSNorm, then RoPE at
//    the FIRST member's position.
//
// Append-only text: cell index == position, so block b rotates at b*kpool.
struct Grouping {
    uint32_t kpool     = 0;   // 0 => no indexer, dense attention is the model
    uint32_t top_cells = 0;   // indexer.top_k, in CELLS

    uint32_t top_pool() const { return kpool ? top_cells / kpool : 0; }

    uint32_t n_visible(int64_t rank) const {
        return kpool ? (uint32_t)((rank + 1) / kpool) : 0;
    }
    uint32_t n_tail(int64_t rank) const {
        return kpool ? (uint32_t)((rank + 1) % kpool) : 0;
    }
    // True when top-k cannot drop anything, i.e. dense attention is exact.
    bool dense_exact(int64_t rank) const {
        return kpool == 0 || n_visible(rank) <= top_pool();
    }
};

// mask needs rank+1 bytes: 1 = attend, 0 = drop. Allocation-free.
// `pick` holds the chosen pool indices (unordered, as ggml_top_k returns);
// it is ignored when dense_exact(rank), because every visible pool is kept.
void fill_mask(const Grouping& g, int64_t rank,
    const uint32_t* pick, uint32_t n_pick, uint8_t* mask);

// P9d.2: same selection as fill_mask, emitted as an ASCENDING cell list
// instead of n_kv bytes. Removes the O(n_kv) mask write + scan from decode.
// `out` is cleared then filled; capacity is retained (grow-only).
void fill_cells(const Grouping& g, int64_t rank,
    const uint32_t* pick, uint32_t n_pick,
    std::vector<uint32_t>& out);

// Gate: for every rank in [0, n_cells), fill_cells must equal a scan of
// fill_mask exactly. Reversed pick order exercises the sort.
bool cells_selftest(uint32_t kpool, uint32_t top_cells, int64_t n_cells,
    std::string& why);

// Exhaustive structural self-test: no weights, no fp, no reference capture.
// Checks the two provable identities -- below the ceiling the kept set is
// exactly [0,rank]; above it the count is exactly top_pool*kpool + n_tail
// with no pool/tail overlap -- and that no future cell is ever kept.
bool selftest(uint32_t kpool, uint32_t top_cells, int64_t n_cells,
              std::string& why);

// Grow-only scratch for score_pick. resize() on an already-large vector
// does not reallocate, so this is allocation-free after warmup.
struct ScoreScratch {
    std::vector<float>    s;    // [n_vis] head-summed scores
    std::vector<uint32_t> idx;  // [n_vis] candidate pool indices
};

// Score one query against the n_vis VISIBLE pooled keys and write the top
// np pool indices to pick[] (unordered, as ggml_top_k returns them).
//
// Transcribed from lightning-indexer.cu (4-head paths, which ARE supported
// despite the stale comment in qwen4exp.cpp) and build_qsa_sel:
//   score = sum_h max(dot(q_h, k_pool), 0) * (1/sqrt(dim))
//   * ReLU on the FULL head dot, then scale, then sum over heads ASCENDING
//   * q is [n_head, dim], already RMSNorm'd and RoPE'd, NEVER f16-rounded
//   * pooled keys are f16-rounded twice by the reference cache (raw store,
//     pooled store); that rounding is the caller's job, not this function's
//
// NOT bit-exact vs the CUDA kernels: this uses a sequential fp32 dot, the
// vec kernel uses lane-partitioned FMA + warp_reduce_sum, the tile kernel
// uses sequential half2 FMA. Difference ~1e-7 relative on the score, which
// reorders selection only for pools within that of the cut. Gate on ids.
//
// Tie-break: lowest pool index wins, matching top_k_radix_gather's
// "the ties fill the last rank slots in column order, the lowest columns win".
//
// Caller must pass n_vis = g.n_visible(rank) and np = g.top_pool(), and may
// skip this entirely when g.dense_exact(rank) -- every visible pool is kept.
// When dense_exact is false, n_vis > np, so all np entries of pick are written.
void score_pick(const float* q, const float* pooled,
    int64_t n_vis, uint32_t n_head, uint32_t dim,
    uint32_t np, uint32_t* pick, ScoreScratch& sc);

// Hand-computable check of ReLU placement, the 1/sqrt(dim) scale, and the
// tie-break. No model weights, no CUDA.
bool score_selftest(std::string& why);

} // namespace qsa
} // namespace fnx