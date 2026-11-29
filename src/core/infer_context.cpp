#include "infer_context.h"
#include "log.h"
#include <cstring>

namespace fnx {

bool InferContext::allocate(const ModelSpec& m, int64_t max_ctx) {
    n_max_ctx = max_ctx;
    n_ctx = 0;
    
    const auto& hp = m.hp;
    const int64_t Hv = hp.ssm_dt_rank;      // 48
    const int64_t Sk = hp.ssm_state;       // 128
    const int64_t qkv_dim = hp.gdn_qkv();  // 10240
    const int64_t kern = hp.ssm_conv;      // 4
    const int64_t kv_dim = hp.n_head_kv * hp.head_dim;  // 512
    const int64_t hc_dim = hp.hc_width();  // 10240
    const int64_t ple_kern = hp.ple_conv;  // 4
    const int64_t ple_ngram = hp.ple_ngram; // 3
    
    gdn_layer_idx.assign(hp.n_layers, -1);
    qsa_layer_idx.assign(hp.n_layers, -1);
    
    int gdn_count = 0, qsa_count = 0;
    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        if (hp.is_full_attn(L)) {
            qsa_layer_idx[L] = qsa_count++;
        } else {
            gdn_layer_idx[L] = gdn_count++;
        }
    }
    
    // Allocate GDN caches
    gdn_state.resize(gdn_count);
    gdn_conv.resize(gdn_count);
    for (int i = 0; i < gdn_count; ++i) {
        gdn_state[i].assign((size_t)(Hv * Sk * Sk), 0.0f);
        gdn_conv[i].assign((size_t)((kern - 1) * qkv_dim), 0.0f);
    }
    
    // Allocate QSA caches
    qsa_k.resize(qsa_count);
    qsa_v.resize(qsa_count);
    for (int i = 0; i < qsa_count; ++i) {
        qsa_k[i].assign((size_t)(max_ctx * kv_dim), 0.0f);
        qsa_v[i].assign((size_t)(max_ctx * kv_dim), 0.0f);
    }
    
    // P6a: QSA indexer k-pool storage. Block b covers cells [b*kpool,
    // b*kpool+kpool), so its RoPE position (the FIRST member) is b*kpool.
    // Append-only means cell index == position, so no position array is
    // needed -- confirmed against kpool_layout_update(), which groups
    // "consecutive cells in sequence order, whatever their positions".
    const int64_t kpool = hp.idx_kpool;      // 4; 0 = no indexer
    const int64_t idim = hp.idx_head_dim;   // 128
    int64_t n_pool_cap = 0;
    idx_n_pool = 0;
    idx_open = 0;
    if (kpool > 0 && idim > 0 && qsa_count > 0) {
        n_pool_cap = max_ctx / kpool + 1;    // +1 slack row
        idx_pooled.resize(qsa_count);
        idx_raw.resize(qsa_count);
        for (int i = 0; i < qsa_count; ++i) {
            idx_pooled[i].assign((size_t)(n_pool_cap * idim), 0.0f);
            idx_raw[i].assign((size_t)(kpool * idim), 0.0f);
        }
    }
    else {
        idx_pooled.clear();
        idx_raw.clear();
    }

    // Allocate PLE conv history
    ple_conv.assign((size_t)((ple_kern - 1) * ple_ngram * hc_dim), 0.0f);
    
    LOGI("InferContext: allocated for max_ctx=%lld, %d GDN layers, %d QSA layers",
         (long long)max_ctx, gdn_count, qsa_count);
    LOGI("  GDN state: %d x %lld floats (%.1f MB)",
         gdn_count, (long long)(Hv*Sk*Sk), gdn_count * Hv * Sk * Sk * 4.0 / 1e6);
    LOGI("  GDN conv:  %d x %lld floats (%.1f MB)",
         gdn_count, (long long)((kern-1)*qkv_dim), gdn_count * (kern-1) * qkv_dim * 4.0 / 1e6);
    LOGI("  QSA KV:    %d x 2 x %lld floats (%.1f MB)",
         qsa_count, (long long)(max_ctx * kv_dim), qsa_count * 2 * max_ctx * kv_dim * 4.0 / 1e6);
    LOGI("  PLE conv:  %lld floats (%.1f MB)",
        (long long)ple_conv.size(), ple_conv.size() * 4.0 / 1e6);
    if (n_pool_cap > 0) {
        const double mb = (double)qsa_count * (double)(n_pool_cap + kpool)
            * (double)idim * 4.0 / 1e6;
        LOGI("  QSA index: %d x (%lld pools + %lld open) x %lld floats (%.1f MB), kpool=%lld",
            qsa_count, (long long)n_pool_cap, (long long)kpool,
            (long long)idim, mb, (long long)kpool);
    }
    
    return true;
}

void InferContext::reset() {
    n_ctx = 0;
    // tok_hist MUST be cleared with n_ctx. PLE hashes ABSOLUTE positions
    // into it (forward.cpp: ptok = ctx->tok_hist, ple_rows(..., pos_start)),
    // so a stale history makes the next run read the previous sequence's
    // tokens as predecessors while n_ctx claims 0.
    tok_hist.clear();
    idx_n_pool = 0;
    idx_open = 0;
    for (auto& v : idx_pooled) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_raw)    std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_state) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_v) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(ple_conv.begin(), ple_conv.end(), 0.0f);
}

} // namespace fnx