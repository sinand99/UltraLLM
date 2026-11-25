#pragma once
#include "gguf.h"
#include <string>
#include <vector>
#include <cstdint>

namespace fnx {

    struct HParams {
        int n_layer = 48, n_embd = 2560, n_vocab = 248320;
        int n_head = 24, n_head_kv = 2, head_dim = 256;
        int rope_dim = 64, rope_sections[4] = { 11, 11, 10, 0 };
        double rope_base = 1e7, eps = 1e-6;
        int n_expert = 512, n_used = 10, n_ff_exp = 640, n_ff_shexp = 640;
        int ssm_conv = 4, ssm_state = 128, ssm_group = 16, ssm_rank = 48, ssm_inner = 6144;
        int full_attn_interval = 4;
        int hc_count = 4, hc_low_rank = 320;
        int idx_head = 4, idx_dim = 128, idx_topk = 2048, idx_pool = 4;
        int ctx = 262144;
        int ple_layer = -1, ple_ngram = 3, ple_heads_per_ngram = 8, ple_conv = 4, ple_embd = 160;
        int ple_eos = 248044, ple_image_tok = 248056;
        int tok_eos = 248046, tok_bos = 248044, tok_pad = 248044;
        uint64_t ple_mult[4] = { 0, 0, 0, 0 };
        uint32_t ple_off[32] = {}, ple_vocab[32] = {};
        int ple_n_heads = 0;
        std::vector<int> compress;

        bool is_qsa(int il) const { return (il + 1) % full_attn_interval == 0; }
        int n_qsa() const;
        int n_gdn() const { return n_layer - n_qsa(); }
        int conv_channels() const { return 2 * ssm_group * ssm_state + ssm_rank * ssm_state; }
    };

    bool load_hparams(const GgufFile& g, HParams& hp, std::string& err);

    struct ExpertLayer {
        int il = 0;
        uint32_t t_gate = 0, t_up = 0, t_down = 0;
        uint64_t b_gate = 0, b_up = 0, b_down = 0;
        uint64_t per_expert() const { return (b_gate + b_up + b_down) / 512; }
        uint64_t total() const { return b_gate + b_up + b_down; }
    };

    struct SlabClass {
        uint64_t per_expert = 0;
        int layers = 0;
        std::string desc;
    };

    struct ModelPlan {
        HParams hp;
        std::vector<ExpertLayer> experts;
        std::vector<SlabClass> slabs;
        uint64_t expert_total = 0, dense_total = 0, dense_matmul_bytes = 0;
        uint64_t embed_bytes = 0, output_bytes = 0, hc_bytes = 0, router_bytes = 0;
        uint64_t dense_matmul_params = 0, active_expert_params = 0;
        uint64_t active_expert_bytes = 0;
        uint64_t gdn_state_bytes = 0, conv_state_bytes = 0, ple_hist_bytes = 0;

        bool have_ple = false;
        uint32_t ple_type = 0;
        uint64_t ple_rows = 0, ple_row_bytes = 0, ple_total = 0;

        bool have_vision = false;
        uint64_t vision_bytes = 0;
        int vision_tensors = 0;

        uint64_t kv_bytes_per_token(int format) const;   // 0=q8_0, 1=f16
        uint64_t pool_bytes(int ctx, int format) const;  // 0=f16, 1=f32
    };

    bool build_plan(const GgufFile& shard1, ModelPlan& p, std::string& err);
    bool attach_ple(ModelPlan& p, const GgufFile& shard2, std::string& err);
    bool attach_vision(ModelPlan& p, const GgufFile& mmproj, std::string& err);

    struct Machine {
        double ram_gbs = 48.8, vram_gbs = 534.7, pcie_gbs = 26.3, tflops = 93.8;
        double cpu_gemm_tflops = 1.0, gpu_gemm_eff = 0.5;
    };

    struct Budget {
        double vram_gib = 8.0, wddm_gib = 0.60, margin_gib = 0.25;
        double ram_gib = 63.9, windows_gib = 4.0;
        int ctx = 262144;
        int kv_tail = 4096;
        double ple_cache_gib = 2.0;
        bool embed_in_ram = true;
    };

    void log_plan(const ModelPlan& p);
    void log_budget(const ModelPlan& p, const Budget& b);
    void log_roofline(const ModelPlan& p, const Budget& b, const Machine& m);
    bool write_plan_json(const ModelPlan& p, const Budget& b, const Machine& m, const std::string& path);

} // namespace fnx

