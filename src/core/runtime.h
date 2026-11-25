#pragma once
#include "gguf.h"
#include "model.h"
#include "winmem.h"
#include "fastload.h"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <cuda_runtime.h>

namespace fnx {

    struct ExpertLoc {
        int il = 0;
        int idx = 0;
        uint64_t gate_off = 0, up_off = 0, down_off = 0;
        uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        uint32_t t_gate = 0, t_up = 0, t_down = 0;
        uint64_t total_bytes() const { return gate_bytes + up_bytes + down_bytes; }
    };

    struct DenseLoc {
        std::string name;
        uint64_t vram_offset = 0;
        uint64_t bytes = 0;
        uint32_t type = 0;
        uint64_t ne[4] = { 1, 1, 1, 1 };
    };

    struct Runtime {
        ModelPlan plan;
        Budget budget;
        Machine machine;

        std::unique_ptr<GgufFile> shard2;   // PLE table stays mapped for row reads

        Arena expert_arena;      // pinned DMA-only
        Arena embed_arena;       // pinned DMA-only
        Arena kv_arena;          // large pages, CPU-only, NOT registered
        Arena vision_arena;      // CPU-only
        Arena kv_stage;          // small, normal pages, pinned + mapped

        void* dense_vram = nullptr;
        void* pools_vram = nullptr;
        void* states_vram = nullptr;
        void* kv_tail_vram = nullptr;
        void* expert_cache_vram = nullptr;
        void* workspace_vram = nullptr;

        uint64_t dense_bytes = 0, pools_bytes = 0, states_bytes = 0;
        uint64_t kv_tail_bytes = 0, expert_cache_bytes = 0, workspace_bytes = 0;
        uint64_t kv_bytes = 0, kv_layer_stride = 0;

        bool experts_pinned = false;
        bool embed_pinned = false;
        bool kv_stage_pinned = false;
        bool kv_stage_mapped = false;
        void* kv_stage_dev = nullptr;

        std::vector<ExpertLoc> experts;
        std::vector<DenseLoc> dense;

        LoadStats load_stats;
        double wddm_gib = 0;
        double gather_ms = 0, gather_dma_ms = 0;
        double expert_dma_gbs_split = 0, expert_dma_gbs_contig = 0;
        double expert_copy_us_split = 0, expert_copy_us_contig = 0;

        bool load(const std::string& shard1_path,
            const std::string& shard2_path,
            const std::string& mmproj_path,
            const Budget& b, const Machine& m, std::string& err);
        void unload();
        ~Runtime() { unload(); }
        void log_summary() const;

        void pin_probe(const char* tag);
        bool bench_kv_gather(int iters);
        bool bench_expert_dma(int slots_per_layer);

    private:
        bool pin(void* p, uint64_t bytes, bool mapped, void** dev_ptr, bool& ok_flag, const char* name);
    };

} // namespace fnx