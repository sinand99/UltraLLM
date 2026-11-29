#pragma once
#include "model_spec.h"
#include <vector>
#include <cstdint>

namespace fnx {

struct InferContext {
    int64_t n_max_ctx = 0;    // max context length (allocates KV cache size)
    int64_t n_ctx = 0;        // current context length (tokens processed so far)
    // Absolute token history. PLE n-gram hashing indexes by absolute position;
    // the per-call `tokens` vector only holds the current chunk.
    std::vector<int32_t> tok_hist;
    
    // GDN caches: one per GDN layer (36 layers)
    // gdn_state[i]: [Hv * Sk * Sk] = [48 * 128 * 128] floats, zeroed initially
    // gdn_conv[i]:  [(kern-1) * qkv_dim] = [3 * 10240] floats
    std::vector<std::vector<float>> gdn_state;
    std::vector<std::vector<float>> gdn_conv;
    
    // QSA caches: one per QSA layer (12 layers)
    // qsa_k[i]: [n_max_ctx * kv_dim] = [n_max_ctx * 512] floats
    // qsa_v[i]: [n_max_ctx * kv_dim] = [n_max_ctx * 512] floats
    std::vector<std::vector<float>> qsa_k;
    std::vector<std::vector<float>> qsa_v;
    
    // PLE conv history: [(kern-1)*ngram * hc_dim] = [6 * 10240] floats
    std::vector<float> ple_conv;

    // P6a: QSA indexer k-pool state, one entry per QSA layer.
    // idx_pooled[i]: [n_pool_cap * idx_head_dim] -- one row per COMPLETE
    //   block of idx_kpool cells, in sequence order. F32 storage holding
    //   F16-rounded keys when the reference's rounding is emulated.
    // idx_raw[i]: [idx_kpool * idx_head_dim] -- the OPEN block's raw keys,
    //   slot = idx_open. Must persist across calls: decode adds one cell
    //   per call, so a block completes every kpool-th step.
    std::vector<std::vector<float>> idx_pooled;
    std::vector<std::vector<float>> idx_raw;
    // Shared by all QSA layers: they see the same cells, so the grouping
    // is identical and only the key VALUES differ per layer.
    int64_t idx_n_pool = 0;   // complete blocks so far
    int64_t idx_open = 0;   // cells in the open block, 0..idx_kpool-1
    
    // Layer index mapping
    std::vector<int> gdn_layer_idx;  // physical layer -> GDN cache index
    std::vector<int> qsa_layer_idx;  // physical layer -> QSA cache index
    
    bool allocate(const ModelSpec& m, int64_t max_ctx);
    void reset();
};

} // namespace fnx