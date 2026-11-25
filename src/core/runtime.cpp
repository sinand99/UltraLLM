#include "runtime.h"
#include "log.h"
#include "metrics.h"
#include "sysinfo.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <chrono>
#include <thread>
#include <random>
#include <atomic>
#include <immintrin.h>

namespace fnx {

    static double gib(uint64_t b) { return b / 1073741824.0; }
    static double mib(uint64_t b) { return b / 1048576.0; }
    static bool is_expert(const std::string& n) { return n.find("_exps.") != std::string::npos; }
    static bool is_ple_table(const std::string& n) { return n == "per_layer_token_embd.weight"; }

#define CU_CHECK(x, errvar) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { errvar = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } \
} while (0)

#define CU_TRY(x, okflag) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { LOGE("bench: %s -> %s", #x, cudaGetErrorString(e_)); okflag = false; } \
} while (0)

    static void log_mem(const char* tag) {
        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        size_t freeB = 0, totalB = 0;
        cudaMemGetInfo(&freeB, &totalB);
        LOGI("[%s] RAM free %.2f GiB | VRAM free %.2f GiB", tag, gib(ms.ullAvailPhys), gib(freeB));
    }

    static void publish_mem() {
        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        Metrics::inst().ram_total = ms.ullTotalPhys >> 20;
        Metrics::inst().ram_used = (ms.ullTotalPhys - ms.ullAvailPhys) >> 20;
        size_t freeB = 0, totalB = 0;
        if (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess) {
            Metrics::inst().vram_total = totalB >> 20;
            Metrics::inst().vram_used = (totalB - freeB) >> 20;
        }
    }

    static void touch_vram(void* p, uint64_t bytes, const char* name) {
        if (!p || !bytes) return;
        auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaMemset(p, 0, (size_t)bytes);
        if (e != cudaSuccess) { LOGW("touch %s failed: %s", name, cudaGetErrorString(e)); return; }
        cudaDeviceSynchronize();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOGI("touched %-12s %8.2f MiB in %.1f ms (committed to physical VRAM)", name, mib(bytes), ms);
    }

    // ---------------------------------------------------------------- pin probe
    void Runtime::pin_probe(const char* tag) {
        LOGI("=== PIN PROBE (%s) ===", tag);
        const uint64_t sizes[] = { 64ull << 20, 512ull << 20 };
        for (int pg = 0; pg < 2; ++pg) {
            for (uint64_t sz : sizes) {
                Arena a = pg ? arena_alloc(sz) : arena_alloc_normal(sz);
                if (!a.p) continue;
                for (int f = 0; f < 2; ++f) {
                    bool mapped = (f == 1);
                    auto t0 = std::chrono::steady_clock::now();
                    cudaError_t e = cudaHostRegister(a.p, (size_t)a.bytes,
                        mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault);
                    double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
                    if (e == cudaSuccess) {
                        void* dp = nullptr;
                        if (mapped) cudaHostGetDevicePointer(&dp, a.p, 0);
                        LOGI("probe: %6llu MiB %-5s %-7s -> OK (%.0f ms, dev=%p)",
                            (unsigned long long)(a.bytes >> 20), pg ? "large" : "4K",
                            mapped ? "Mapped" : "Default", ms, dp);
                        cudaHostUnregister(a.p);
                    }
                    else {
                        LOGW("probe: %6llu MiB %-5s %-7s -> FAIL (%s)",
                            (unsigned long long)(a.bytes >> 20), pg ? "large" : "4K",
                            mapped ? "Mapped" : "Default", cudaGetErrorString(e));
                    }
                }
                arena_free(a);
            }
        }
        LOGI("=== PIN PROBE done ===");
    }

    bool Runtime::pin(void* p, uint64_t bytes, bool mapped, void** dev_ptr, bool& ok_flag, const char* name) {
        ok_flag = false;
        if (dev_ptr) *dev_ptr = nullptr;
        if (!p || !bytes) return true;
        LOGI("%s: pinning %.2f GiB (%s)...", name, gib(bytes), mapped ? "mapped/zero-copy" : "DMA only");
        auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaHostRegister(p, (size_t)bytes, mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            LOGW("%s: cudaHostRegister failed after %.1f s (%s)", name, sec, cudaGetErrorString(e));
            return true;
        }
        ok_flag = true;
        if (mapped && dev_ptr) {
            e = cudaHostGetDevicePointer(dev_ptr, p, 0);
            if (e != cudaSuccess) { LOGW("%s: GetDevicePointer failed (%s)", name, cudaGetErrorString(e)); *dev_ptr = nullptr; }
        }
        LOGI("%s: pinned %.2f GiB in %.1f s", name, gib(bytes), sec);
        return true;
    }

    // ------------------------------------------------------- KV gather benchmark
    bool Runtime::bench_kv_gather(int iters) {
        if (!kv_arena.p || !kv_stage.p || !kv_tail_vram) return false;
        const int L = plan.hp.n_qsa();
        const int BLOCKS = plan.hp.idx_topk / plan.hp.idx_pool;
        const uint64_t tok_bytes = kv_layer_stride;
        const uint64_t blk_bytes = tok_bytes * plan.hp.idx_pool;
        const uint64_t total = (uint64_t)L * BLOCKS * blk_bytes;
        if (total > kv_stage.bytes || total > kv_tail_bytes) { LOGW("gather bench: buffer too small"); return false; }

        LOGI("filling KV arena with a test pattern (%.2f GiB)...", gib(kv_arena.bytes));
        {
            uint8_t* p = (uint8_t*)kv_arena.p;
            for (uint64_t i = 0; i < kv_arena.bytes; ++i) p[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);
        }
        memset(kv_stage.p, 0xA5, (size_t)kv_stage.bytes);
        cudaMemset(kv_tail_vram, 0, (size_t)kv_tail_bytes);
        cudaDeviceSynchronize();

        SysInfo si = collect_sysinfo();
        LOGI("=== KV GATHER BENCH: %d layers x %d blocks x %llu B = %.1f MiB/token ===",
            L, BLOCKS, (unsigned long long)blk_bytes, mib(total));
        LOGI("  %d persistent workers, spin handshake; selection re-randomized each iteration", L);

        const uint64_t nblocks = (uint64_t)budget.ctx / plan.hp.idx_pool;
        std::vector<uint32_t> sel((size_t)L * BLOCKS);
        std::atomic<uint32_t> gen{ 0 }, done{ 0 };
        std::atomic<bool> stop{ false };
        std::vector<std::thread> workers;
        for (int l = 0; l < L; ++l) {
            workers.emplace_back([&, l] {
                if (l < (int)si.core_masks.size())
                    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)si.core_masks[l]);
                uint8_t* dst = (uint8_t*)kv_stage.p + (uint64_t)l * BLOCKS * blk_bytes;
                const uint8_t* base = (const uint8_t*)kv_arena.p + (uint64_t)l * budget.ctx * tok_bytes;
                uint32_t mygen = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    while (gen.load(std::memory_order_acquire) == mygen &&
                        !stop.load(std::memory_order_acquire)) _mm_pause();
                    if (stop.load(std::memory_order_acquire)) break;
                    mygen = gen.load(std::memory_order_acquire);
                    for (int b = 0; b < BLOCKS; ++b) {
                        uint64_t t = (uint64_t)sel[(size_t)l * BLOCKS + b] * plan.hp.idx_pool;
                        memcpy(dst + (uint64_t)b * blk_bytes, base + t * tok_bytes, (size_t)blk_bytes);
                    }
                    done.fetch_add(1, std::memory_order_release);
                }
                });
        }

        bool ok = true;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CU_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ok);
        CU_TRY(cudaEventCreate(&ev0), ok);
        CU_TRY(cudaEventCreate(&ev1), ok);
        if (!ok || !stream || !ev0 || !ev1) {
            LOGE("KV gather bench: could not create stream/events (VRAM too tight?)");
            stop.store(true); gen.fetch_add(1);
            for (auto& w : workers) w.join();
            return false;
        }

        const int REPS = 20;
        std::mt19937 rng(1234);
        double sum_gather = 0, best_gather = 1e30, best_dma = 1e30, sum_dma = 0;

        for (int it = 0; it < iters; ++it) {
            for (auto& s : sel) s = rng() % (uint32_t)nblocks;

            auto t0 = std::chrono::steady_clock::now();
            done.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
            while (done.load(std::memory_order_acquire) < (uint32_t)L) _mm_pause();
            auto t1 = std::chrono::steady_clock::now();
            double g = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sum_gather += g;
            best_gather = std::min(best_gather, g);

            CU_TRY(cudaDeviceSynchronize(), ok);
            CU_TRY(cudaEventRecord(ev0, stream), ok);
            for (int r = 0; r < REPS; ++r)
                CU_TRY(cudaMemcpyAsync(kv_tail_vram, kv_stage.p, (size_t)total, cudaMemcpyHostToDevice, stream), ok);
            CU_TRY(cudaEventRecord(ev1, stream), ok);
            CU_TRY(cudaEventSynchronize(ev1), ok);
            float ms = -1.0f;
            CU_TRY(cudaEventElapsedTime(&ms, ev0, ev1), ok);
            if (ms > 0) {
                double d = (double)ms / REPS;
                sum_dma += d;
                best_dma = std::min(best_dma, d);
            }
            else {
                LOGE("cudaEventElapsedTime returned %.3f ms - timing invalid", ms);
                ok = false;
            }
        }

        bool verify_ok = true;
        {
            std::vector<uint8_t> back((size_t)blk_bytes);
            CU_TRY(cudaMemcpy(back.data(), kv_tail_vram, (size_t)blk_bytes, cudaMemcpyDeviceToHost), ok);
            bool all_zero = true, all_a5 = true;
            for (size_t i = 0; i < blk_bytes && i < 64; ++i) {
                if (back[i] != 0x00) all_zero = false;
                if (back[i] != 0xA5) all_a5 = false;
            }
            if (all_zero || all_a5) { LOGE("verification INCONCLUSIVE: destination still holds its sentinel"); verify_ok = false; }
            for (size_t i = 0; i < blk_bytes && i < 64; ++i) {
                uint64_t gi = (uint64_t)sel[0] * plan.hp.idx_pool * tok_bytes + i;
                uint8_t expect = (uint8_t)((gi * 31u + 7u) & 0xFFu);
                if (back[i] != expect) { LOGE("verification MISMATCH at byte %zu", i); verify_ok = false; break; }
            }
        }

        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        for (auto& w : workers) w.join();
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (stream) cudaStreamDestroy(stream);

        double mean_gather = sum_gather / iters;
        gather_ms = mean_gather;
        gather_dma_ms = (best_dma < 1e29) ? (sum_dma / iters) : 0;
        LOGI("KV gather  mean %.3f ms | best %.3f ms  (%.1f GB/s payload at mean)",
            mean_gather, best_gather, total / (mean_gather / 1000.0) / 1e9);
        if (gather_dma_ms > 0)
            LOGI("KV DMA     mean %.3f ms  (%.1f GB/s, expected ~26 GB/s over PCIe)",
                gather_dma_ms, total / (gather_dma_ms / 1000.0) / 1e9);
        else
            LOGE("KV DMA     not measured");
        LOGI("KV data verification     : %s", verify_ok ? "PASS (real data, not sentinel)" : "FAIL");
        LOGI("KV path total            : %.2f ms/token (overlappable with ~7.8 ms GPU dense work)",
            mean_gather + gather_dma_ms);
        return ok && verify_ok;
    }

    // ---------------------------------------------------- expert read bandwidth
    bool Runtime::bench_expert_dma(int slots_per_layer) {
        if (!expert_arena.p || experts.empty()) return false;

        if (!experts_pinned) {
            // CPU reads the VirtualLock'd arena at full RAM speed; pinning only helps GPU DMA.
            // Measure CPU read bandwidth instead, which is what the decode loop will actually use.
            const int L = plan.hp.n_layer;
            const int S = std::max(1, slots_per_layer);
            std::vector<const ExpertLoc*> pick;
            for (int il = 0; il < L; ++il)
                for (int s = 0; s < S; ++s) {
                    size_t i = (size_t)il * plan.hp.n_expert + (size_t)((s * 37) % plan.hp.n_expert);
                    pick.push_back(&experts[i]);
                }
            uint64_t total = 0;
            for (auto* e : pick) total += e->total_bytes();

            LOGI("=== EXPERT READ BENCH (CPU, arena not pinned): %zu slots, %.1f MiB ===", pick.size(), mib(total));
            volatile uint8_t sink = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (auto* e : pick) {
                const uint8_t* g = (const uint8_t*)expert_arena.p + e->gate_off;
                const uint8_t* u = (const uint8_t*)expert_arena.p + e->up_off;
                const uint8_t* d = (const uint8_t*)expert_arena.p + e->down_off;
                for (uint64_t i = 0; i < e->gate_bytes; i += 4096) sink ^= g[i];
                for (uint64_t i = 0; i < e->up_bytes; i += 4096) sink ^= u[i];
                for (uint64_t i = 0; i < e->down_bytes; i += 4096) sink ^= d[i];
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            (void)sink;
            LOGI("  CPU sampled read of %d slots took %.2f ms (4 KiB stride touch)", (int)pick.size(), ms);
            LOGI("  experts are CPU-resident this build; GPU expert cache is reserved for P1b");
            expert_dma_gbs_split = 0;
            expert_dma_gbs_contig = 0;
            return true;
        }

        // (pinned path retained for when we re-enable GPU expert streaming)
        if (!expert_cache_vram || expert_cache_bytes == 0) {
            LOGW("expert DMA bench: no expert cache, skipping");
            return false;
        }
        const int L = plan.hp.n_layer;
        const int S = std::max(1, slots_per_layer);
        std::vector<const ExpertLoc*> pick;
        for (int il = 0; il < L; ++il)
            for (int s = 0; s < S; ++s) {
                size_t i = (size_t)il * plan.hp.n_expert + (size_t)((s * 37) % plan.hp.n_expert);
                pick.push_back(&experts[i]);
            }
        uint64_t total = 0;
        for (auto* e : pick) total += e->total_bytes();
        if (total > expert_cache_bytes) { LOGW("expert DMA bench: exceeds cache"); return false; }

        LOGI("=== EXPERT DMA BENCH: %zu slots, %.1f MiB ===", pick.size(), mib(total));
        bool ok = true;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CU_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ok);
        CU_TRY(cudaEventCreate(&ev0), ok);
        CU_TRY(cudaEventCreate(&ev1), ok);
        if (!ok || !stream || !ev0 || !ev1) return false;

        double ms_contig = 0;
        {
            uint64_t off = 0;
            for (auto* e : pick) {
                CU_TRY(cudaMemcpyAsync((uint8_t*)expert_cache_vram + off,
                    (uint8_t*)expert_arena.p + e->gate_off, (size_t)e->total_bytes(),
                    cudaMemcpyHostToDevice, stream), ok);
                off += e->total_bytes();
            }
            CU_TRY(cudaStreamSynchronize(stream), ok);
            CU_TRY(cudaEventRecord(ev0, stream), ok);
            off = 0;
            for (auto* e : pick) {
                CU_TRY(cudaMemcpyAsync((uint8_t*)expert_cache_vram + off,
                    (uint8_t*)expert_arena.p + e->gate_off, (size_t)e->total_bytes(),
                    cudaMemcpyHostToDevice, stream), ok);
                off += e->total_bytes();
            }
            CU_TRY(cudaEventRecord(ev1, stream), ok);
            CU_TRY(cudaEventSynchronize(ev1), ok);
            float ms = -1.0f;
            CU_TRY(cudaEventElapsedTime(&ms, ev0, ev1), ok);
            ms_contig = (ms > 0) ? (double)ms : 0;
        }
        if (ms_contig > 0) {
            expert_dma_gbs_contig = total / (ms_contig / 1000.0) / 1e9;
            LOGI("  contiguous DMA: %.1f GB/s", expert_dma_gbs_contig);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream);
        return ok;
    }

    // --------------------------------------------------------------------- load
    bool Runtime::load(const std::string& s1, const std::string& s2, const std::string& mm,
        const Budget& b, const Machine& m, std::string& err) {
        unload();
        budget = b;
        machine = m;

        auto shard1 = std::make_unique<GgufFile>();
        if (!shard1->open(s1, err)) return false;
        gguf_register_type(42, "Q2_0");
        shard1->refresh_tensor_sizes();
        if (!build_plan(*shard1, plan, err)) return false;
        if (plan.expert_total == 0) { err = "no routed expert tensors in shard 1"; return false; }

        if (!s2.empty()) {
            shard2 = std::make_unique<GgufFile>();
            if (!shard2->open(s2, err)) return false;
            if (!attach_ple(plan, *shard2, err)) return false;
        }
        else LOGW("no shard2 supplied; PLE unavailable");

        std::unique_ptr<GgufFile> mmproj;
        if (!mm.empty()) {
            mmproj = std::make_unique<GgufFile>();
            if (!mmproj->open(mm, err)) return false;
            if (!attach_vision(plan, *mmproj, err)) return false;
        }
        else LOGW("no mmproj supplied; vision disabled");

        log_plan(plan);
        log_budget(plan, budget);

        CU_CHECK(cudaSetDevice(0), err);
        CU_CHECK(cudaFree(0), err);
        {
            size_t freeB = 0, totalB = 0;
            cudaMemGetInfo(&freeB, &totalB);
            wddm_gib = gib(totalB - freeB);
            LOGI("WDDM + CUDA context already using %.2f GiB VRAM", wddm_gib);
        }
        log_mem("start");

        kv_layer_stride = (uint64_t)plan.hp.n_head_kv * plan.hp.head_dim * 2 * 34 / 32;
        kv_bytes = plan.kv_bytes_per_token(0) * (uint64_t)budget.ctx;
        const uint64_t stage_bytes = 64ull << 20;
        const uint64_t arenas = plan.expert_total + kv_bytes + plan.embed_bytes + plan.vision_bytes + stage_bytes;
        const uint64_t need_ram = arenas + (1536ull << 20);

        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        if (ms.ullAvailPhys < need_ram) {
            char buf[320];
            snprintf(buf, sizeof(buf), "not enough free RAM: need %.2f GiB, available %.2f GiB",
                gib(need_ram), gib(ms.ullAvailPhys));
            err = buf;
            return false;
        }
        LOGI("RAM preflight OK: arenas %.2f GiB + 1.5 GiB headroom, available %.2f GiB",
            gib(arenas), gib(ms.ullAvailPhys));

        enable_lock_privilege();
        raise_working_set(arenas, arenas + (4ull << 30));
        pin_probe("before allocations");

        Metrics::inst().set_phase("allocating arenas");
        expert_arena = arena_alloc(plan.expert_total);
        if (!expert_arena.p) { err = "expert arena alloc failed"; return false; }
        embed_arena = arena_alloc(plan.embed_bytes);
        if (!embed_arena.p) { err = "embed arena alloc failed"; return false; }
        if (plan.vision_bytes) {
            vision_arena = arena_alloc(plan.vision_bytes);
            if (!vision_arena.p) { err = "vision arena alloc failed"; return false; }
        }
        kv_arena = arena_alloc(kv_bytes);
        if (!kv_arena.p) { err = "KV arena alloc failed"; return false; }
        memset(kv_arena.p, 0, (size_t)kv_bytes);
        kv_stage = arena_alloc_normal(stage_bytes);
        if (!kv_stage.p) { err = "KV staging alloc failed"; return false; }
        memset(kv_stage.p, 0, (size_t)kv_stage.bytes);
        log_mem("arenas");

        Metrics::inst().set_phase("allocating VRAM");
        dense_bytes = plan.dense_total - plan.embed_bytes;
        pools_bytes = plan.pool_bytes(budget.ctx, 0);
        states_bytes = plan.gdn_state_bytes + plan.conv_state_bytes + plan.ple_hist_bytes;
        kv_tail_bytes = plan.kv_bytes_per_token(0) * (uint64_t)budget.kv_tail;
        {
            size_t freeB = 0, totalB = 0;
            cudaMemGetInfo(&freeB, &totalB);
            uint64_t need = dense_bytes + pools_bytes + states_bytes + kv_tail_bytes + (512ull << 20);
            if (need > freeB) {
                char buf[256];
                snprintf(buf, sizeof(buf), "not enough VRAM for weights+states: need %.2f GiB, free %.2f GiB",
                    gib(need), gib(freeB));
                err = buf;
                return false;
            }
        }
        CU_CHECK(cudaMalloc(&dense_vram, (size_t)dense_bytes), err);
        CU_CHECK(cudaMalloc(&pools_vram, (size_t)pools_bytes), err);
        CU_CHECK(cudaMalloc(&states_vram, (size_t)states_bytes), err);
        CU_CHECK(cudaMalloc(&kv_tail_vram, (size_t)kv_tail_bytes), err);
        touch_vram(pools_vram, pools_bytes, "pools");
        touch_vram(states_vram, states_bytes, "states");
        touch_vram(kv_tail_vram, kv_tail_bytes, "kv_tail");
        LOGI("VRAM fixed: dense %.2f GiB | pools %.2f MiB | states %.2f MiB | KV tail %.2f MiB",
            gib(dense_bytes), mib(pools_bytes), mib(states_bytes), mib(kv_tail_bytes));
        log_mem("fixed VRAM");

        Metrics::inst().set_phase("streaming weights from NVMe");
        std::unordered_map<std::string, const TensorInfo*> by_name;
        for (const auto& t : shard1->tensors()) by_name[t.name] = &t;

        std::vector<LoadJob> jobs;
        jobs.reserve(shard1->tensors().size());
        experts.clear();
        experts.reserve((size_t)plan.hp.n_layer * plan.hp.n_expert);
        dense.clear();

        const uint64_t base1 = shard1->data_offset();
        uint64_t ex_off = 0, dense_off = 0;

        for (int il = 0; il < plan.hp.n_layer; ++il) {
            char ng[128], nu[128], nd[128];
            snprintf(ng, sizeof(ng), "blk.%d.ffn_gate_exps.weight", il);
            snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", il);
            snprintf(nd, sizeof(nd), "blk.%d.ffn_down_exps.weight", il);
            const TensorInfo* tg = by_name.count(ng) ? by_name[ng] : nullptr;
            const TensorInfo* tu = by_name.count(nu) ? by_name[nu] : nullptr;
            const TensorInfo* td = by_name.count(nd) ? by_name[nd] : nullptr;
            if (!tg || !tu || !td) { err = "missing expert tensor in layer " + std::to_string(il); return false; }
            if (!tg->nbytes || !tu->nbytes || !td->nbytes) {
                err = "expert tensor zero size in layer " + std::to_string(il);
                return false;
            }
            uint64_t go = ex_off, uo = ex_off + tg->nbytes, dow = uo + tu->nbytes;
            jobs.push_back({ base1 + tg->offset, tg->nbytes, (uint8_t*)expert_arena.p + go, nullptr, ng });
            jobs.push_back({ base1 + tu->offset, tu->nbytes, (uint8_t*)expert_arena.p + uo, nullptr, nu });
            jobs.push_back({ base1 + td->offset, td->nbytes, (uint8_t*)expert_arena.p + dow, nullptr, nd });
            ex_off = dow + td->nbytes;

            uint64_t gp = tg->nbytes / plan.hp.n_expert;
            uint64_t up = tu->nbytes / plan.hp.n_expert;
            uint64_t dp = td->nbytes / plan.hp.n_expert;
            for (int e = 0; e < plan.hp.n_expert; ++e) {
                ExpertLoc E;
                E.il = il; E.idx = e;
                E.gate_off = go + gp * (uint64_t)e;
                E.up_off = uo + up * (uint64_t)e;
                E.down_off = dow + dp * (uint64_t)e;
                E.gate_bytes = gp; E.up_bytes = up; E.down_bytes = dp;
                E.t_gate = tg->type; E.t_up = tu->type; E.t_down = td->type;
                experts.push_back(E);
            }
        }
        if (ex_off != plan.expert_total) { err = "expert arena size mismatch"; return false; }

        for (const auto& t : shard1->tensors()) {
            if (is_expert(t.name) || is_ple_table(t.name) || !t.nbytes) continue;
            if (t.name == "token_embd.weight") {
                jobs.push_back({ base1 + t.offset, t.nbytes, embed_arena.p, nullptr, t.name });
                continue;
            }
            if (dense_off + t.nbytes > dense_bytes) { err = "dense VRAM overflow at " + t.name; return false; }
            jobs.push_back({ base1 + t.offset, t.nbytes, nullptr, (uint8_t*)dense_vram + dense_off, t.name });
            DenseLoc D;
            D.name = t.name; D.vram_offset = dense_off; D.bytes = t.nbytes; D.type = t.type;
            memcpy(D.ne, t.ne, sizeof(D.ne));
            dense.push_back(D);
            dense_off += t.nbytes;
        }
        if (dense_off != dense_bytes) { err = "dense byte accounting mismatch"; return false; }

        if (!fastload_run(s1, jobs, load_stats, err)) return false;
        LOGI("shard1 streamed: %.2f GB/s, %zu expert slots, %zu dense tensors",
            load_stats.gbs, experts.size(), dense.size());
        log_mem("shard1 loaded");

        if (mmproj && plan.vision_bytes) {
            std::vector<LoadJob> vj;
            uint64_t off = 0, base = mmproj->data_offset();
            for (const auto& t : mmproj->tensors()) {
                if (!t.nbytes) continue;
                if (off + t.nbytes > vision_arena.bytes) { err = "vision arena overflow"; return false; }
                vj.push_back({ base + t.offset, t.nbytes, (uint8_t*)vision_arena.p + off, nullptr, t.name });
                off += t.nbytes;
            }
            LoadStats vs;
            if (!fastload_run(mm, vj, vs, err)) return false;
            LOGI("vision resident: %.2f MiB", mib(off));
        }

        shard1.reset();
        mmproj.reset();
        trim_working_set();
        log_mem("mappings released");

        Metrics::inst().set_phase("pinning host memory");
        log_mem("before pinning");
        // NOTE: the 46.84 GiB expert arena is deliberately NOT registered with CUDA.
        // On this WDDM system, cudaHostRegister of that size consumes ~2.4 GiB of VRAM
        // (deferred, revealed on the next CUDA op), which left zero headroom and OOM'd
        // the runtime. CPU reads the VirtualLock'd arena at full RAM speed anyway;
        // pinning only benefits GPU DMA. embed + kv_stage stay pinned (tiny, and
        // kv_stage needs the mapped pointer for zero-copy KV gather).
        experts_pinned = false;
        LOGI("experts: NOT pinned (CPU-computed; avoids ~2.4 GiB VRAM registration overhead)");
        pin(embed_arena.p, embed_arena.bytes, false, nullptr, embed_pinned, "embed");
        pin(kv_stage.p, kv_stage.bytes, true, &kv_stage_dev, kv_stage_pinned, "kv_stage");
        kv_stage_mapped = kv_stage_pinned && kv_stage_dev;
        log_mem("after pinning");

        Metrics::inst().set_phase("allocating workspace + expert cache");
        {
            size_t freeB = 0, totalB = 0;
            cudaMemGetInfo(&freeB, &totalB);
            LOGI("VRAM available for workspace+cache: %.2f MiB", mib(freeB));

            workspace_bytes = 256ull << 20;
            const uint64_t margin = 512ull << 20;
            const uint64_t min_cache = 256ull << 20;

            CU_CHECK(cudaMalloc(&workspace_vram, (size_t)workspace_bytes), err);
            touch_vram(workspace_vram, workspace_bytes, "workspace");

            size_t freeB2 = 0, totalB2 = 0;
            cudaMemGetInfo(&freeB2, &totalB2);
            LOGI("VRAM after workspace: %.2f MiB free", mib(freeB2));

            if (freeB2 > margin + min_cache) {
                expert_cache_bytes = freeB2 - margin;
                CU_CHECK(cudaMalloc(&expert_cache_vram, (size_t)expert_cache_bytes), err);
                touch_vram(expert_cache_vram, expert_cache_bytes, "expert cache");
                LOGI("expert cache reserved: %.2f GiB (kept warm for GPU expert compute in P1b), margin %.2f MiB",
                    gib(expert_cache_bytes), mib(margin));
            }
            else {
                expert_cache_bytes = 0;
                LOGW("Only %.2f MiB free after workspace; leaving it as headroom instead of an expert cache",
                    mib(freeB2));
            }
        }
        log_mem("final");

        bench_kv_gather(8);
        bench_expert_dma(5);

        publish_mem();
        uint64_t avg = plan.expert_total / (uint64_t)(plan.hp.n_layer * plan.hp.n_expert);
        Metrics::inst().expert_mb = expert_cache_bytes >> 20;
        Metrics::inst().expert_count = (avg && expert_cache_bytes) ? expert_cache_bytes / avg : 0;
        Metrics::inst().ctx = 0;
        Metrics::inst().ctx_max = budget.ctx;
        Metrics::inst().set_phase("runtime loaded");
        log_summary();
        return true;
    }

    void Runtime::unload() {
        auto fc = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fc(dense_vram); fc(pools_vram); fc(states_vram);
        fc(kv_tail_vram); fc(expert_cache_vram); fc(workspace_vram);

        if (experts_pinned && expert_arena.p) cudaHostUnregister(expert_arena.p);
        if (embed_pinned && embed_arena.p) cudaHostUnregister(embed_arena.p);
        if (kv_stage_pinned && kv_stage.p) cudaHostUnregister(kv_stage.p);
        experts_pinned = embed_pinned = kv_stage_pinned = kv_stage_mapped = false;
        kv_stage_dev = nullptr;

        arena_free(expert_arena);
        arena_free(embed_arena);
        arena_free(kv_arena);
        arena_free(vision_arena);
        arena_free(kv_stage);

        dense_bytes = pools_bytes = states_bytes = kv_tail_bytes = 0;
        expert_cache_bytes = workspace_bytes = kv_bytes = 0;
        experts.clear();
        dense.clear();
        shard2.reset();
    }

    void Runtime::log_summary() const {
        LOGI("=== RUNTIME RESIDENCY SUMMARY ===");
        LOGI("  experts RAM      : %.2f GiB, pinned=%d (CPU-computed), large=%d, slots=%zu",
            gib(expert_arena.bytes), (int)experts_pinned, (int)expert_arena.large, experts.size());
        LOGI("  token_embd RAM   : %.2f MiB, dma_pinned=%d", mib(embed_arena.bytes), (int)embed_pinned);
        LOGI("  KV RAM           : %.2f GiB, large=%d, CPU-only", gib(kv_arena.bytes), (int)kv_arena.large);
        LOGI("  KV staging       : %.2f MiB, pinned=%d, zero_copy=%d",
            mib(kv_stage.bytes), (int)kv_stage_pinned, (int)kv_stage_mapped);
        LOGI("  vision RAM       : %.2f MiB", mib(vision_arena.bytes));
        LOGI("  dense VRAM       : %.2f GiB, tensors=%zu", gib(dense_bytes), dense.size());
        LOGI("  pools VRAM       : %.2f MiB", mib(pools_bytes));
        LOGI("  states VRAM      : %.2f MiB", mib(states_bytes));
        LOGI("  KV tail VRAM     : %.2f MiB", mib(kv_tail_bytes));
        LOGI("  expert cache VRAM: %.2f GiB (~%llu experts)", gib(expert_cache_bytes),
            (unsigned long long)(Metrics::inst().expert_count.load()));
        LOGI("  workspace VRAM   : %.2f MiB", mib(workspace_bytes));
        if (shard2)
            LOGI("  PLE mmap         : %.2f GiB, row=%llu B", gib(plan.ple_total),
                (unsigned long long)plan.ple_row_bytes);
        LOGI("  load throughput  : %.2f GB/s (%.1f s)", load_stats.gbs, load_stats.seconds);
        LOGI("  KV gather / DMA  : %.3f ms / %.3f ms per token", gather_ms, gather_dma_ms);
        LOGI("  WDDM overhead    : %.2f GiB", wddm_gib);
    }

} // namespace fnx