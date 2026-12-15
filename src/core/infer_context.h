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

    // ---- P9a: Q8_0 KV --------------------------------------------------
    // 34 bytes per 32 values: FP16 scale + 32 int8 (NOT 36 - the scale is
    // uint16, see correction #14). kv_dim 512 -> 16 blocks -> 544 B/row
    // against 2048 B F32. Allocated INSTEAD of qsa_k/qsa_v when kv_q8.
    bool kv_q8 = false;
    // P9a: V rotated by the orthonormal FWHT-256 before storage; the attention
    // output is rotated back (H is self-inverse). K and q stay unrotated, so
    // the scores are unchanged -- Strata's K8V4 shape (layer.cpp:1222).
    // Park header bit4 records it; a mismatched restore is refused.
    bool kv_rot = false;
    // P9c: bumped by EVERY park_scatter attempt. forward.cpp compares it and
    // invalidates the device KV window on a change. Covers all four scatter
    // sites (park_load_file, the probe, the conversation cache, the app's
    // roundtrip) without giving this CUDA-free TU a CUDA dependency.
    uint64_t kv_epoch = 0;
    std::vector<std::vector<uint8_t>> qsa_k8;
    std::vector<std::vector<uint8_t>> qsa_v8;
    int64_t kv_dim_ = 0;          // Hkv*Dh, set at allocate
    // Bytes one KV row occupies in whichever format is live.
    size_t kv_row_bytes() const {
        return kv_q8 ? (size_t)(kv_dim_ / 32) * 34 : (size_t)kv_dim_ * 4;
    }
    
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
    // No cursor: block = cell/kpool, slot = cell%kpool, n_vis = (cell+1)/kpool.
    // All derived from the absolute cell index, so the 12 QSA layers agree by
    // construction and a shared mutable counter would advance 12x per token.
    
    // Layer index mapping
    std::vector<int> gdn_layer_idx;  // physical layer -> GDN cache index
    std::vector<int> qsa_layer_idx;  // physical layer -> QSA cache index
    
    bool allocate(const ModelSpec& m, int64_t max_ctx);
    void reset();

    // One descriptor per block type. Fixed array so the header stays a
    // constant size and the payload can start on a 4 KiB boundary, which
    // FILE_FLAG_NO_BUFFERING requires.
    struct ParkRegion {
        uint64_t off;          // bytes from payload start
        uint64_t bytes;
        uint32_t crc;          // crc32 of this region's bytes
        uint32_t pad;
    };
    enum {
        R_GDN_STATE = 0, R_GDN_CONV, R_QSA_K, R_QSA_V,
        R_IDX_POOLED, R_IDX_RAW, R_PLE_CONV, R_TOK_HIST, R_COUNT
    };
    static constexpr size_t HDR_BYTES = 4096;   // payload starts here

    // ---- P7b: gathered state park -------------------------------------
    // Strata's measured split (DETAILS.md): checkpoint 104->34 ms with FRESH
    // destination vectors but 71.4->0.9 ms with REUSED ones. The cost was
    // allocating and faulting the destination, not the copy. So the park is
    // one persistent pre-faulted buffer, and gather/scatter are pure memcpy.
    // src=0 host today; src=1 reserved for P9c's device-resident KV tail.
    struct ParkHeader {
        uint32_t magic;        // 'FNXP'
        uint32_t version;      // 3: regions + crc + seal + rng + tail
        int64_t  n_ctx;
        int64_t  n_max_ctx;
        uint64_t geom;
        uint64_t payload;      // bytes following HDR_BYTES
        uint32_t n_gdn, n_qsa;
        uint32_t flags;        // bit0 device blocks, bit1 SEALED
        uint8_t  model_fp[32];
        uint64_t rng_state;    // sampler RNG, so a restore resumes the stream
        int32_t  last_tokens[3];  // PLE n-gram predecessors
        uint32_t n_regions;
        uint32_t hdr_crc;      // crc32 of the header with this field zeroed
        ParkRegion regions[12];
    };
    // Set by the caller before gathering; carried through the park.
    uint64_t rng_state = 0;
    // Set once at load. A park from a different quant of the same shape must
    // be refused, which the FNV-over-sizes geom could not detect.
    uint8_t model_fp[32] = { 0 };
    void set_model_fp(const std::vector<std::string>& paths, const std::string& quant);
    uint64_t park_geom() const;
    // Payload for an ARBITRARY n_ctx, so a caller can size a buffer for the
    // largest position it will ever hold. Sizing at the current n_ctx and then
    // gathering after an append overran the buffer by 1.57 MB and killed the
    // process with no diagnostic.
    size_t   park_payload_for(int64_t n) const;
    size_t   park_payload() const { return park_payload_for(n_ctx); }
    size_t   park_bytes_for(int64_t n) const { return HDR_BYTES + park_payload_for(n); }
    size_t   park_bytes() const { return HDR_BYTES + park_payload(); }
    // BOUNDS-CHECKED: refuses if dst_bytes < park_bytes(). Never overruns.
    // with_crc: compute per-region crc32. OFF for in-memory parks (byte-wise
    // crc runs at 0.6 GB/s and turned a 14 ms park into 454 ms); ON for a
    // durable file, where corruption is the actual threat.
    bool park_gather(uint8_t* dst, size_t dst_bytes, bool with_crc = false) const;
    // Validates magic/version/geom/n_max_ctx, then scatters and zeroes the
    // untouched KV/pool tails so the result equals a freshly-built context.
    bool park_scatter(const uint8_t* src, size_t bytes);
};

// ---- P7c: multi-conversation park set -------------------------------
// ONE live context, N parked conversations, LRU eviction with a pinned
// root. This is ALTERNATION, not simultaneity -- Strata's answer to the
// same request (issue #57: controller + worker alternating against one
// server). omp's parallel subagents interleave this way; true concurrent
// decode would need parallel slots, which this engine does not have.
// MEASURED on this box at ctx 4096: park 14 ms + restore 15 ms = ~29 ms,
// against a 1.85 s turn. Each parked conversation is 292 MB.
class ConvCache {
public:
    struct Entry {
        std::vector<uint8_t> buf;   // sized for the worst position, reused
        int64_t  n_ctx = 0;
        uint64_t use = 0;
        bool     pinned = false;
    };
    bool init(size_t budget_bytes);
    // Shrink (or grow) the cap and evict down to it. A fixed cap is wrong
    // when free RAM depends on what else is resident.
    void set_budget(size_t budget_bytes);
    // Park ctx under id. worst_n is the largest n_ctx this id will reach;
    // sizing at the current n_ctx overran the buffer and killed the process.
    bool put(const std::string& id, const InferContext& ctx, int64_t worst_n);
    bool get(const std::string& id, InferContext& ctx);
    bool has(const std::string& id) const;
    // Content-addressed resume needs to enumerate and rank parks.
    std::vector<std::string> keys() const;
    int64_t parked_n_ctx(const std::string& id) const;
    void pin(const std::string& id);
    size_t bytes() const;
    size_t count() const { return m.size(); }
    uint64_t hits = 0, misses = 0, parks = 0, evictions = 0;
private:
    std::unordered_map<std::string, Entry> m;
    size_t budget = 0;
    uint64_t tick = 0;
};

// SHA256, one-shot. Input is small (paths + sizes + quant).
std::string sha256_hex(const std::string& in);

// Q8_0 row codec. n must be a multiple of 32. Layout matches ggml
// block_q8_0 so the existing native Q8 kernels can read it later.
size_t q8_row_bytes(int64_t n);
void   q8_quant_row(const float* src, uint8_t* dst, int64_t n);
void   q8_dequant_row(const uint8_t* src, float* dst, int64_t n);
// Known-answer gate: fp16 encode vectors + a quant/dequant error bound.
bool   kv_q8_selftest();
uint32_t crc32_buf(const void* p, size_t n, uint32_t seed = 0);
bool crc32_selftest();   // crc32("123456789") == 0xCBF43926
// Known-answer test: sha256("abc"). A wrong implementation must fail here,
// not silently produce a fingerprint that never matches anything.
bool sha256_selftest();

// Durable park file. FILE_FLAG_NO_BUFFERING + WRITE_THROUGH, so a completed
// write is on the platter and not in the OS cache. Header occupies the first
// 4 KiB; the payload is padded up to a sector multiple, which NO_BUFFERING
// requires. Written to path+".tmp" then atomically renamed, so a crash mid-
// write leaves the previous file intact rather than a truncated one.
bool park_save_file(const InferContext& ctx, const std::string& path, std::string& err);
bool park_load_file(InferContext& ctx, const std::string& path, std::string& err);

// P7b spike: gather/scatter rate + byte-for-byte restore parity.
bool park_probe(const ModelSpec& m, int64_t max_ctx, int64_t n_ctx,
    std::string& err);

} // namespace fnx