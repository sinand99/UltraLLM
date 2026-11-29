#pragma once
#include <cstdint>
#include <string>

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

// Exhaustive structural self-test: no weights, no fp, no reference capture.
// Checks the two provable identities -- below the ceiling the kept set is
// exactly [0,rank]; above it the count is exactly top_pool*kpool + n_tail
// with no pool/tail overlap -- and that no future cell is ever kept.
bool selftest(uint32_t kpool, uint32_t top_cells, int64_t n_cells,
              std::string& why);

} // namespace qsa
} // namespace fnx