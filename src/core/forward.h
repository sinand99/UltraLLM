#pragma once
#include "model_spec.h"
#include "infer_context.h"
#include <cstdint>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fnx {

    // Default CPU worker count: one logical processor per PHYSICAL core, minus
    // the one core the pool reserves for the host thread (thread_pool.h pins
    // workers to one thread per physical core and pins the caller to the last
    // core). On the 5900X this is 11. Used by FwdConfig and every app that
    // takes --threads, so a bare run matches the --threads 11 convention.
    inline int default_cpu_threads() {
#ifdef _WIN32
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len) {
            std::vector<char> buf((size_t)len);
            if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
                int n = 0;
                for (size_t off = 0; off < len; ) {
                    auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
                    if (p->Relationship == RelationProcessorCore) ++n;
                    off += p->Size;
                }
                if (n > 1) return n - 1;
            }
        }
#endif
        const unsigned hw = std::thread::hardware_concurrency();
        return hw >= 4 ? (int)(hw / 2) - 1 : 1;
    }

    // P7a sector-LRU hit-rate driver (no IO). tokpath: real ids file; empty
    // falls back to a synthetic counter, which is adversarial for n-grams.
    bool ple_lru_probe_report(const ModelSpec& m, double gib, int64_t count,
        const char* tokpath, std::string& err);

    // P7a PLE direct-IO probe driver.
    bool ple_io_probe_report(const ModelSpec& m, int qd, int64_t count,
        std::string& err);

    // T-batched QSA pool-scoring spike driver.
    bool spike_qsa_score_T_report(const ModelSpec& m, int T, int n_vis, int np,
        std::string& err);

    // QSA pool-scoring spike driver (forward.cpp, non-static).
    bool spike_qsa_score_report(const ModelSpec& m, int n_vis, int np,
        std::string& err);

    // P6f FA2 prefill spike driver (defined in forward.cpp, non-static).
    bool spike_fa2_report(const ModelSpec& m, int T, int n_kv, int masked,
        std::string& err);

    // P6e grouped-WMMA spike driver. Non-static so main.cpp can call it.
    bool spike_moe_grouped_report(const ModelSpec& m, uint32_t L, int NG, int K,
        std::string& err);

    // Runs the spike once per distinct (gu_type, dn_type) pair across all
    // layers, so one run exercises every format instead of guessing which
    // layer holds IQ3_S (type 21).
    bool spike_moe_grouped_scan(const ModelSpec& m, int NG, int K, std::string& err);

    // What this forward call IS. Set by the caller; Auto reproduces the legacy
    // T>1 inference so every existing caller is unchanged.
    //   Prefill : a prompt chunk. May lend the expert slab to the grouped path.
    //   Decode  : one generated token. Cache resident, never lends.
    //   Verify  : k draft rows during generation. Needs logits for EVERY row,
    //             cache resident, never lends, never rebuilds.
    enum class FwdPhase { Auto = 0, Prefill, Decode, Verify };

    struct FwdConfig {
        int  n_layers = -1;
        // VERIFIED 2026-11-23, 53-token frozen prompt, IQ3_S:
        //   false = strided (h % Hk)  -> RMS20 0.858724, top1 'We',  18/20  CORRECT
        //   true  = tiled   (h / grp) -> RMS19 5.702069, top1 'The',  2/20  WRONG
        // fnx_fwd sets this explicitly; fnx_infer does NOT, so the default must
        // stay false or every fnx_infer run is silently wrong.
        bool gdn_tiled = false;
        // Physical cores minus the host core; see default_cpu_threads().
        int  threads = default_cpu_threads();
        bool verbose = true;
        int  dump_layer = -1;
        // Core-chunk wrapper sets this false for every chunk but the last.
        // Default true so every existing caller is unchanged.
        bool need_logits = true;
        // P10: the engine used to infer phase from T>1 and need_logits, which
        // makes a VERIFY window identical to a LAST PREFILL CHUNK -- so every
        // window lent the slab and rebuilt the cache. MEASURED 16-12: 41 lends
        // for 41 T>1 calls. Auto keeps the old behaviour until a caller opts in.
        FwdPhase phase = FwdPhase::Auto;
        // P11-H: verify-width WINDOW decode call: this call is one window
        // decode step of T rows. 2..8 = window width, 0 = off. Only valid
        // with phase=Decode, use_cache and the graph path; the walk then
        // runs the window arms (see forward.cpp P11-H notes).
        int  window_win = 0;
    };

    struct FwdOutput {
        std::vector<float> logits;
        // P10-T4: device-computed greedy id (same tie rule as a host scan:
        // first max wins). -1 when the head ran on CPU or the path declined.
        int32_t top1 = -1;
        // P11-H: window self-test - greedy id of EVERY window row
        // (row t = the greedy id at position pos_start+t). Only filled for
        // window calls (cfg.window_win >= 2); empty otherwise.
        std::vector<int32_t> vw_row_ids;
        int  layers_run = 0;
        bool finished = false;
    };

    // Reserve EVERY device buffer before the arena is registered. After
    // cudaHostRegister maps 44 GiB, WDDM has no budget for cudaMalloc:
    // MEASURED "nat_upload: cudaMalloc(3 MB) FAILED" then "moe grp: pool
    // 46894080 B failed". Call between m.validate() and arena.init() in
    // EVERY tool -- fnx_fwd, fnx_infer, ultrallm.
    bool gpu_reserve_all(const ModelSpec& m, int max_core_chunk,
        int64_t max_ctx, std::string& err);

    bool forward_run(const ModelSpec& m,
        const std::vector<int32_t>& tokens,
        const FwdConfig& cfg,
        FwdOutput& out,
        std::string& err,
        InferContext* ctx = nullptr);

    // P6e spike driver. Implemented in forward.cpp because native_resolve and
    // the cuda:: namespace are in scope there; main.cpp includes neither.
    bool spike_dense_gemm_report(const ModelSpec& m, const char* name,
        int T, std::string& err);

    // P6e expert spike driver. Defined in forward.cpp WITHOUT static so
    // main.cpp can call it -- same pattern as spike_dense_gemm_report.
    // Resolves one (L,e), runs dequant-once + cuBLAS for K tokens, and
    // compares against the CPU fused path. Measurement only.
    bool spike_moe_expert_report(const ModelSpec& m, uint32_t L, int32_t e,
        int K, std::string& err);

} // namespace fnx