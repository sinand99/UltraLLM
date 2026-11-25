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
    
    // Layer index mapping
    std::vector<int> gdn_layer_idx;  // physical layer -> GDN cache index
    std::vector<int> qsa_layer_idx;  // physical layer -> QSA cache index
    
    bool allocate(const ModelSpec& m, int64_t max_ctx);
    void reset();
};

} // namespace fnx