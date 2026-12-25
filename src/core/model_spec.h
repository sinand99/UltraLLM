#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <list>

namespace fnx {

    class ExpertArena; // Forward declaration

    // ggml type helpers (prefixed to avoid clashing with ggml.h's global names)
    const char* spec_type_name(uint32_t t);
    int64_t     spec_block_size(uint32_t t);
    int64_t     spec_type_bytes(uint32_t t);
    uint64_t    spec_row_bytes(uint32_t t, int64_t ne0);

    class ModelSpec {
    public:
        struct Tensor {
            std::string    name;
            uint32_t       type = 0;
            uint32_t       n_dims = 0;
            int64_t        ne[4] = { 1,1,1,1 };
            int64_t        nelem = 0;
            int64_t        nrows = 0;   // product of ne[1..n_dims-1]
            uint64_t       nbytes = 0;
            uint64_t       row_bytes = 0;
            uint64_t       offset = 0;   // relative to shard data section
            int            shard = -1;
            const uint8_t* data = nullptr;
            uint8_t* pinned_ptr = nullptr;  // If set, row() uses this instead of shard mmap
        };

        struct Shard {
            std::string    path;
            void* hfile = nullptr;
            void* hmap = nullptr;
            const uint8_t* base = nullptr;
            uint64_t       file_size = 0;
            uint64_t       data_off = 0;
            uint32_t       alignment = 32;
            int            split_no = -1;
            int            n_tensors = 0;
        };

        struct HP {
            // core
            uint32_t n_layers = 0;
            uint32_t n_embd = 0;
            uint32_t n_ctx_train = 0;
            uint32_t n_vocab = 0;   // from token_embd shape
            // attention
            uint32_t n_head = 0;
            uint32_t n_head_kv = 0;
            uint32_t head_dim = 0;   // attention.key_length
            uint32_t v_head_dim = 0;   // attention.value_length
            float    rms_eps = 0.f;
            float    rope_base = 0.f;
            uint32_t rope_dims = 0;
            int32_t  rope_sections[4] = { 0,0,0,0 };
            uint32_t full_attn_interval = 0;
            std::vector<int32_t> compress_ratios;
            // MoE
            uint32_t n_expert = 0;
            uint32_t n_expert_used = 0;
            uint32_t n_ff_exp = 0;
            uint32_t n_ff_shexp = 0;
            // GDN / ssm
            uint32_t ssm_conv = 0;
            uint32_t ssm_state = 0;
            uint32_t ssm_groups = 0;
            uint32_t ssm_dt_rank = 0;
            uint32_t ssm_inner = 0;
            // indexer
            uint32_t idx_heads = 0;
            uint32_t idx_head_dim = 0;
            uint32_t idx_top_k = 0;
            // P6a: uniform compress ratio across QSA layers, 0 = no pooling.
            // indexer_top_k counts CELLS, so the pool budget is top_k/kpool.
            // See llama_model_qwen4exp::load_arch_hparams: one ratio for the
            // whole model, > 1, and it must divide top_k.
            uint32_t idx_kpool = 0;
            uint32_t idx_top_pool() const { return idx_kpool ? idx_top_k / idx_kpool : 0; }
            // hyper-connections
            uint32_t hc_count = 0;
            uint32_t hc_low_rank = 0;
            // PLE
            std::vector<int32_t>  ple_layers;
            uint32_t ple_ngram = 0;
            uint32_t ple_heads_per_ngram = 0;
            uint32_t ple_n_heads = 0;   // DERIVED: (ngram-1)*heads_per_ngram == ple_vocab.size()
            uint32_t ple_conv = 0;
            uint32_t ple_eos = 0;
            uint32_t ple_image_token = 0;
            uint32_t n_embd_ple = 0;   // per-head dim (embedding_length_per_layer_input)
            std::vector<uint64_t> ple_mult;
            std::vector<uint64_t> ple_offsets;
            std::vector<uint64_t> ple_vocab;
            uint64_t ple_table_rows = 0;   // from per_layer_token_embd shape
            // tokenizer ids
            int32_t  bos_id = -1;
            int32_t  eos_id = -1;
            int32_t  pad_id = -1;
            bool     add_bos = false;
            // misc
            uint32_t file_type = 0;
            uint32_t quant_version = 0;
            std::string architecture;

            // derived
            uint32_t hc_width()  const { return n_embd * hc_count; }
            uint32_t gdn_q_dim() const { return ssm_groups * ssm_state; }
            uint32_t gdn_k_dim() const { return ssm_groups * ssm_state; }
            uint32_t gdn_v_dim() const { return ssm_inner; }
            uint32_t gdn_qkv()   const { return gdn_q_dim() + gdn_k_dim() + gdn_v_dim(); }
            uint32_t qsa_q_dim() const { return n_head * head_dim; }
            uint32_t qsa_kv_dim()const { return n_head_kv * head_dim; }
            uint32_t ple_width() const { return n_embd_ple * ple_n_heads; }
            bool     is_full_attn(uint32_t L) const {
                if (L < compress_ratios.size()) return compress_ratios[L] != 0;
                return full_attn_interval && ((L + 1) % full_attn_interval == 0);
            }
            bool     has_ple(uint32_t L) const {
                for (int32_t v : ple_layers) if (v == (int32_t)L) return true;
                return false;
            }
            uint32_t n_full_attn() const {
                uint32_t n = 0;
                for (uint32_t L = 0; L < n_layers; ++L) if (is_full_attn(L)) ++n;
                return n;
            }
        };

        HP                                    hp;
        std::vector<Shard>                    shards;
        std::vector<Tensor>                   tensors;
        std::unordered_map<std::string, int>  index;   // tensor name -> tensors[] slot
        std::vector<std::string>              kv_keys_seen;

        bool load(const std::vector<std::string>& paths, std::string& err);
        void close();

        const Tensor* find(const std::string& name) const;
        const Tensor* blk(uint32_t L, const std::string& suffix) const;

        // address of row i1 within slice i2 (i2 = 0 for 1D/2D tensors)
        const uint8_t* row(const Tensor& t, int64_t i1, int64_t i2 = 0) const;

        // shape/presence audit. problems = hard failures, notes = informational
        bool validate(std::vector<std::string>& problems,
            std::vector<std::string>& notes) const;

        uint64_t total_weight_bytes() const;
        uint64_t total_mapped_bytes() const;

        // Copy MoE expert weights from mmap into the host arena.
        // NOTE: this only allocates + reads. It does NOT page-lock anything.
        bool pin_experts(ExpertArena& arena, std::string& err);

        // Set by pin_experts. Registration needs it later, after dense upload.
        ExpertArena* arena_ptr = nullptr;

        // Unmap both shard views, register the arena, remap. See .cpp.
        bool finalize_arena(ExpertArena& arena);

        // Hot-miss arena: a ranked, page-locked COPY of the most-routed experts
        // that are NOT VRAM-resident. The main arena is laid out in tensor order,
        // so a capped prefix of it covers only the first ~4 layers (8% of misses).
        // This arena is ranked by the prefill routing profile, so every byte in it
        // is streamable. miss_route[L*NX+e] = route count, 0 for resident experts.
        // FNX_HOT_GIB: budget in GiB, default 3.5, 0 disables.
        struct HotEntry { size_t off = 0; uint32_t gb = 0, ub = 0, db = 0; };
        bool build_hot_arena(const std::vector<uint32_t>& miss_route);
        const HotEntry* hot_find(uint32_t L, int32_t e) const;
        uint8_t* hot_base()  const { return m_hot_base; }
        size_t   hot_bytes() const { return m_hot_used; }
        // Registered prefix of hot_base() (registration runs in chunks from
        // the base; a rejected tail stays pageable).
        size_t   hot_reg_bytes() const { return m_hot_reg; }

        // P11-E direct-read guard: is [p,p+n) inside a cudaHostRegister'd
        // range (device kernels may read it over PCIe)? Prefix ranges only.
        bool arena_reg(const uint8_t* p, size_t n) const;   // cpp: needs ExpertArena
        bool hot_reg(const uint8_t* p, size_t n) const {
            return m_hot_base && p >= m_hot_base &&
                p + n <= m_hot_base + m_hot_reg;
        }

        uint8_t* m_hot_base = nullptr;
        size_t   m_hot_cap = 0, m_hot_used = 0, m_hot_reg = 0;
        std::unordered_map<uint64_t, HotEntry> m_hot_index;

        // ---- P7a: PLE sector store (DirectIO + LRU) ----
        // Enabled only above FNX_PLE_IO_CTX (default 32768). Below that the
        // mmap is faster: measured 4701 misses x 107 us = 0.50 s vs ~11 ms
        // cached mmap at 3416 tokens. QD1 == QD32 on this device (107 us
        // both, 32 confirmed in flight), so reads are synchronous.
        // No Windows types here: this header is included by TUs that do not
        // pull in windows.h. h is a HANDLE stored as void*, sec a DWORD as
        // uint32_t; model_spec.cpp casts at the call sites.
        struct PleStore {
            void* h = nullptr;
            uint32_t sec = 512;
            uint64_t base = 0, rb = 0, nrows = 0;
            size_t   cap = 0;                 // sectors
            uint8_t* pool = nullptr;          // cap * sec, plain memory
            uint8_t* scratch = nullptr;       // one sector, page-aligned
            std::vector<uint32_t> free_slot;
            std::list<uint64_t> lru;
            struct Ent { std::list<uint64_t>::iterator it; uint32_t slot; };
            std::unordered_map<uint64_t, Ent> map;
            uint64_t hits = 0, misses = 0, evicts = 0;
            bool ok = false;
        };
        // mutable: ple_row_copy is const (callers hold const ModelSpec&) but
        // updates the LRU and the hit/miss counters on every access.
        mutable PleStore ple;
        // const: callers hold const ModelSpec&; ple is mutable.
        bool ple_store_open(double gib) const;
        void ple_store_close() const;
        // Copy row r into dst (rb bytes). Uses the store when open, else mmap.
        bool ple_row_copy(const Tensor& t, int64_t r, uint8_t* dst) const;
        bool ple_io_active() const { return ple.ok; }
    };

    // P7a probe: read `rows` PLE rows via FILE_FLAG_NO_BUFFERING + IOCP at
    // queue depth `qd`. No cache. MUST be after ModelSpec: the parameter is
    // const ModelSpec&, which is not a complete type above the class.
    bool ple_io_probe(const ModelSpec& m, const std::vector<int32_t>& rows,
        int qd, std::string& err);

    // P7a: sector-LRU hit-rate simulation over the real trace. NO IO.
    bool ple_lru_probe(const ModelSpec& m, const std::vector<int32_t>& rows,
        double cache_gib, std::string& err);

} // namespace fnx