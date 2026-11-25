#include "model.h"
#include "log.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <map>

namespace fnx {

    static void line(const char* fmt, ...) {
        char buf[1024];
        va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
        LOGI("%s", buf);
    }
    static double gib(uint64_t b) { return b / 1073741824.0; }
    static double mib(uint64_t b) { return b / 1048576.0; }

    int HParams::n_qsa() const {
        int n = 0;
        for (int i = 0; i < n_layer; ++i) if (is_qsa(i)) n++;
        return n;
    }

    static bool is_expert(const std::string& n) { return n.find("_exps.") != std::string::npos; }
    static bool is_ple_table(const std::string& n) { return n == "per_layer_token_embd.weight"; }
    static bool is_non_matmul(const std::string& n) {
        if (n.find("_norm") != std::string::npos) return true;
        if (n.find("norm.") != std::string::npos) return true;
        if (n.find("conv1d") != std::string::npos) return true;
        if (n.find("dt.bias") != std::string::npos) return true;
        if (n.size() >= 5 && n.compare(n.size() - 5, 5, "ssm_a") == 0) return true;
        return false;
    }
    static int layer_of(const std::string& n) {
        if (n.compare(0, 4, "blk.") != 0) return -1;
        return atoi(n.c_str() + 4);
    }

    bool load_hparams(const GgufFile& g, HParams& hp, std::string& err) {
        if (g.get_s("general.architecture") != "qwen4exp") { err = "not a qwen4exp GGUF"; return false; }
        hp.n_layer = (int)g.get_u("qwen4exp.block_count", 48);
        hp.n_embd = (int)g.get_u("qwen4exp.embedding_length", 2560);
        hp.n_head = (int)g.get_u("qwen4exp.attention.head_count", 24);
        hp.n_head_kv = (int)g.get_u("qwen4exp.attention.head_count_kv", 2);
        hp.head_dim = (int)g.get_u("qwen4exp.attention.key_length", 256);
        hp.rope_dim = (int)g.get_u("qwen4exp.rope.dimension_count", 64);
        hp.rope_base = g.get_f("qwen4exp.rope.freq_base", 1e7);
        hp.eps = g.get_f("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        hp.ctx = (int)g.get_u("qwen4exp.context_length", 262144);
        hp.n_expert = (int)g.get_u("qwen4exp.expert_count", 512);
        hp.n_used = (int)g.get_u("qwen4exp.expert_used_count", 10);
        hp.n_ff_exp = (int)g.get_u("qwen4exp.expert_feed_forward_length", 640);
        hp.n_ff_shexp = (int)g.get_u("qwen4exp.expert_shared_feed_forward_length", 640);
        hp.ssm_conv = (int)g.get_u("qwen4exp.ssm.conv_kernel", 4);
        hp.ssm_state = (int)g.get_u("qwen4exp.ssm.state_size", 128);
        hp.ssm_group = (int)g.get_u("qwen4exp.ssm.group_count", 16);
        hp.ssm_rank = (int)g.get_u("qwen4exp.ssm.time_step_rank", 48);
        hp.ssm_inner = (int)g.get_u("qwen4exp.ssm.inner_size", 6144);
        hp.full_attn_interval = (int)g.get_u("qwen4exp.full_attention_interval", 4);
        hp.hc_count = (int)g.get_u("qwen4exp.hyper_connection.count", 4);
        hp.hc_low_rank = (int)g.get_u("qwen4exp.hyper_connection.low_rank", 320);
        hp.idx_head = (int)g.get_u("qwen4exp.attention.indexer.head_count", 4);
        hp.idx_dim = (int)g.get_u("qwen4exp.attention.indexer.key_length", 128);
        hp.idx_topk = (int)g.get_u("qwen4exp.attention.indexer.top_k", 2048);
        hp.ple_ngram = (int)g.get_u("qwen4exp.ple.ngram_size", 3);
        hp.ple_heads_per_ngram = (int)g.get_u("qwen4exp.ple.heads_per_ngram", 8);
        hp.ple_conv = (int)g.get_u("qwen4exp.ple.conv_kernel", 4);
        hp.ple_embd = (int)g.get_u("qwen4exp.embedding_length_per_layer_input", 160);
        hp.ple_eos = (int)g.get_u("qwen4exp.ple.eos_token_id", 248044);
        hp.ple_image_tok = (int)g.get_u("qwen4exp.ple.image_token_id", 248056);
        hp.tok_eos = (int)g.get_u("tokenizer.ggml.eos_token_id", 248046);
        hp.tok_bos = (int)g.get_u("tokenizer.ggml.bos_token_id", 248044);
        hp.tok_pad = (int)g.get_u("tokenizer.ggml.padding_token_id", 248044);
        hp.n_vocab = (int)g.get_u("qwen4exp.vocab_size", 248320);

        if (const GgufValue* v = g.find("qwen4exp.rope.dimension_sections"))
            for (size_t i = 0; i < v->arr.size() && i < 4; ++i) hp.rope_sections[i] = (int)v->arr[i].u;
        if (const GgufValue* v = g.find("qwen4exp.ple.layers"); v && !v->arr.empty())
            hp.ple_layer = (int)v->arr[0].u;
        if (const GgufValue* v = g.find("qwen4exp.ple.layer_multipliers"))
            for (size_t i = 0; i < v->arr.size() && i < 4; ++i) hp.ple_mult[i] = v->arr[i].u;
        hp.ple_n_heads = (hp.ple_ngram - 1) * hp.ple_heads_per_ngram;
        if (const GgufValue* v = g.find("qwen4exp.ple.head_offsets"))
            for (size_t i = 0; i < v->arr.size() && i < 32; ++i) hp.ple_off[i] = (uint32_t)v->arr[i].u;
        if (const GgufValue* v = g.find("qwen4exp.ple.head_vocab_sizes"))
            for (size_t i = 0; i < v->arr.size() && i < 32; ++i) hp.ple_vocab[i] = (uint32_t)v->arr[i].u;
        if (const GgufValue* v = g.find("qwen4exp.attention.compress_ratios"))
            for (auto& e : v->arr) hp.compress.push_back((int)e.u);
        for (int i = 0; i < hp.n_layer; ++i) {
            int r = (i < (int)hp.compress.size()) ? hp.compress[i] : (hp.is_qsa(i) ? 4 : 0);
            if (r > 1) { hp.idx_pool = r; break; }
        }
        if (hp.n_vocab == 248320) { /* default ok */ }
        if (const GgufValue* v = g.find("tokenizer.ggml.tokens")) hp.n_vocab = (int)v->arr.size();
        return true;
    }

    uint64_t ModelPlan::kv_bytes_per_token(int format) const {
        uint64_t vals = (uint64_t)hp.n_qsa() * hp.n_head_kv * hp.head_dim * 2;
        return format == 0 ? vals * 34 / 32 : vals * 2;
    }
    uint64_t ModelPlan::pool_bytes(int ctx, int format) const {
        uint64_t pools = ((uint64_t)ctx + hp.idx_pool - 1) / hp.idx_pool;
        return (uint64_t)hp.n_qsa() * pools * hp.idx_dim * (format == 0 ? 2 : 4);
    }

    bool build_plan(const GgufFile& g, ModelPlan& p, std::string& err) {
        if (!load_hparams(g, p.hp, err)) return false;
        const HParams& h = p.hp;

        std::map<int, ExpertLayer> ex;
        for (const auto& t : g.tensors()) {
            int il = layer_of(t.name);
            if (is_ple_table(t.name)) continue;
            if (is_expert(t.name)) {
                if (il < 0) continue;
                ExpertLayer& e = ex[il];
                e.il = il;
                if (t.name.find("ffn_gate_exps") != std::string::npos) { e.t_gate = t.type; e.b_gate = t.nbytes; }
                else if (t.name.find("ffn_up_exps") != std::string::npos) { e.t_up = t.type; e.b_up = t.nbytes; }
                else if (t.name.find("ffn_down_exps") != std::string::npos) { e.t_down = t.type; e.b_down = t.nbytes; }
                p.expert_total += t.nbytes;
                continue;
            }
            p.dense_total += t.nbytes;
            if (t.name == "token_embd.weight") { p.embed_bytes = t.nbytes; continue; }
            if (t.name == "output.weight") p.output_bytes = t.nbytes;
            if (t.name.find(".hc_") != std::string::npos || t.name.compare(0, 10, "output_hc_") == 0)
                p.hc_bytes += t.nbytes;
            if (t.name.find("ffn_gate_inp.weight") != std::string::npos) p.router_bytes += t.nbytes;
            if (!is_non_matmul(t.name)) {
                p.dense_matmul_bytes += t.nbytes;
                p.dense_matmul_params += t.n_elem();
            }
        }
        for (auto& kv : ex) p.experts.push_back(kv.second);
        std::sort(p.experts.begin(), p.experts.end(), [](const ExpertLayer& a, const ExpertLayer& b) { return a.il < b.il; });

        std::map<uint64_t, SlabClass> sl;
        for (const auto& e : p.experts) {
            SlabClass& s = sl[e.per_expert()];
            s.per_expert = e.per_expert();
            s.layers++;
            s.desc = std::string(quant_name(e.t_gate)) + "/" + quant_name(e.t_up) + "/" + quant_name(e.t_down);
            p.active_expert_bytes += e.per_expert() * h.n_used;
        }
        for (auto& kv : sl) p.slabs.push_back(kv.second);
        std::sort(p.slabs.begin(), p.slabs.end(), [](const SlabClass& a, const SlabClass& b) { return a.per_expert < b.per_expert; });

        p.active_expert_params = (uint64_t)h.n_layer * h.n_used * 3 * h.n_embd * h.n_ff_exp;
        p.gdn_state_bytes = (uint64_t)h.n_gdn() * h.ssm_rank * h.ssm_state * h.ssm_state * 4;
        p.conv_state_bytes = (uint64_t)h.n_gdn() * (h.ssm_conv - 1) * h.conv_channels() * 4;
        p.ple_hist_bytes = (uint64_t)(h.ple_conv - 1) * h.ple_ngram * h.hc_count * h.n_embd * 4;
        return true;
    }

    bool attach_ple(ModelPlan& p, const GgufFile& g, std::string& err) {
        for (const auto& t : g.tensors()) {
            if (!is_ple_table(t.name)) continue;
            const QuantTypeDesc* q = quant_desc(t.type);
            if (!q) { err = "PLE table has unknown quant type"; return false; }
            if (t.ne[0] % q->block) { err = "PLE row not divisible by block"; return false; }
            p.have_ple = true;
            p.ple_type = t.type;
            p.ple_rows = t.ne[1];
            p.ple_row_bytes = t.ne[0] / q->block * q->bytes;
            p.ple_total = t.nbytes;
            return true;
        }
        err = "per_layer_token_embd.weight not found in shard 2";
        return false;
    }

    bool attach_vision(ModelPlan& p, const GgufFile& g, std::string& err) {
        p.have_vision = true;
        p.vision_tensors = (int)g.tensors().size();
        for (const auto& t : g.tensors()) p.vision_bytes += t.nbytes;
        if (!p.vision_bytes) { err = "mmproj has no tensor bytes"; return false; }
        return true;
    }

    void log_plan(const ModelPlan& p) {
        const HParams& h = p.hp;
        line("=== MODEL ===");
        line("  layers %d (%d GDN + %d QSA)  hidden %d  vocab %d  ctx %d",
            h.n_layer, h.n_gdn(), h.n_qsa(), h.n_embd, h.n_vocab, h.ctx);
        line("  experts %d, top-%d, ff %d | HC %d streams rank %d | indexer %dx%d top-%d pool %d",
            h.n_expert, h.n_used, h.n_ff_exp, h.hc_count, h.hc_low_rank, h.idx_head, h.idx_dim, h.idx_topk, h.idx_pool);
        line("  PLE layer %d, %d heads x %d dim, ngram %d, conv %d (dilation %d, history %d)",
            h.ple_layer, h.ple_n_heads, h.ple_embd, h.ple_ngram, h.ple_conv, h.ple_ngram, (h.ple_conv - 1) * h.ple_ngram);
        line("  PLE window EOS = %d   |   tokenizer EOS = %d   (THESE DIFFER - do not confuse them)", h.ple_eos, h.tok_eos);
        line("=== BYTES ===");
        line("  routed experts   %8.2f GiB   (%.3f GiB/token active)", gib(p.expert_total), gib(p.active_expert_bytes));
        line("  dense total      %8.2f GiB   (matmul %.2f GiB/token, %.2f G params)",
            gib(p.dense_total), gib(p.dense_matmul_bytes), p.dense_matmul_params / 1e9);
        line("    of which HC    %8.2f GiB   routers %.2f GiB   output %.2f GiB   embed %.2f GiB",
            gib(p.hc_bytes), gib(p.router_bytes), gib(p.output_bytes), gib(p.embed_bytes));
        line("  GDN state %.1f MiB | conv state %.2f MiB | PLE history %.2f MiB",
            mib(p.gdn_state_bytes), mib(p.conv_state_bytes), mib(p.ple_hist_bytes));
        if (p.have_ple)
            line("  PLE table        %8.2f GiB   %s  rows %llu x %llu B",
                gib(p.ple_total), quant_name(p.ple_type),
                (unsigned long long)p.ple_rows, (unsigned long long)p.ple_row_bytes);
        else line("  PLE table        (shard 2 not supplied)");
        if (p.have_vision) line("  vision mmproj    %8.2f GiB   %d tensors", gib(p.vision_bytes), p.vision_tensors);
        line("=== EXPERT SLAB CLASSES ===");
        for (const auto& s : p.slabs)
            line("  %7.3f MiB/expert  x%2d layers  %s", mib(s.per_expert), s.layers, s.desc.c_str());
    }

    void log_budget(const ModelPlan& p, const Budget& b) {
        const HParams& h = p.hp;
        double kv_ram = gib(p.kv_bytes_per_token(0) * (uint64_t)b.ctx);
        double pools = gib(p.pool_bytes(b.ctx, 0));
        double kv_tail = gib(p.kv_bytes_per_token(0) * (uint64_t)b.kv_tail);
        double states = gib(p.gdn_state_bytes + p.conv_state_bytes + p.ple_hist_bytes);
        double dense_vram = gib(p.dense_total) - (b.embed_in_ram ? gib(p.embed_bytes) : 0.0);
        double ws = 0.40, staging = 0.04;
        double fixed = b.wddm_gib + dense_vram + states + pools + kv_tail + staging + ws + b.margin_gib;
        double cache = b.vram_gib - fixed;
        if (cache < 0) cache = 0;
        double avg_expert_mib = mib(p.expert_total) / (h.n_layer * h.n_expert);
        int n_cached = (int)(cache * 1024.0 / avg_expert_mib);

        line("=== VRAM BUDGET (%.2f GiB, ctx %d) ===", b.vram_gib, b.ctx);
        line("  WDDM + CUDA ctx  %6.2f", b.wddm_gib);
        line("  dense weights    %6.2f   %s", dense_vram, b.embed_in_ram ? "(token_embd moved to RAM)" : "(embed in VRAM)");
        line("  recurrent states %6.2f", states);
        line("  indexer pools    %6.2f   (FP16, fully resident - scored every token)", pools);
        line("  KV tail %5d    %6.2f   + staging %.2f", b.kv_tail, kv_tail, staging);
        line("  workspace/graphs %6.2f   margin %.2f", ws, b.margin_gib);
        line("  ------------------------------------");
        line("  EXPERT CACHE     %6.2f GiB  -> ~%d experts (%.1f%% of %d)",
            cache, n_cached, 100.0 * n_cached / (h.n_layer * h.n_expert), h.n_layer * h.n_expert);

        double ram_engine = gib(p.expert_total) + kv_ram + (b.embed_in_ram ? gib(p.embed_bytes) : 0.0)
            + b.ple_cache_gib + gib(p.vision_bytes) + 0.33 + 0.40;
        line("=== RAM BUDGET (%.1f GiB) ===", b.ram_gib);
        line("  experts (pinned) %6.2f | KV q8 %6.2f | embed %5.2f | PLE cache %5.2f",
            gib(p.expert_total), kv_ram, b.embed_in_ram ? gib(p.embed_bytes) : 0.0, b.ple_cache_gib);
        line("  vision %5.2f | checkpoints 0.33 | engine 0.40 | Windows %5.2f", gib(p.vision_bytes), b.windows_gib);
        line("  TOTAL            %6.2f GiB   -> need %.1f GiB free before launch",
            ram_engine + b.windows_gib, ram_engine + 1.0);
        if (ram_engine + b.windows_gib > b.ram_gib) line("  *** DOES NOT FIT - close applications or shrink PLE cache ***");
        if (p.have_ple) {
            double rows = b.ple_cache_gib * 1073741824.0 / (double)p.ple_row_bytes;
            line("  PLE cache holds %.1fM rows of %.1fM (%.1f%%)", rows / 1e6, p.ple_rows / 1e6, 100.0 * rows / p.ple_rows);
        }
    }

    void log_roofline(const ModelPlan& p, const Budget& b, const Machine& m) {
        const HParams& h = p.hp;
        double dense_ms = gib(p.dense_matmul_bytes) * 1073741824.0 / (m.vram_gbs * 1e9) * 1000.0;
        double gdn_ms = 2.0 * p.gdn_state_bytes / (m.vram_gbs * 1e9) * 1000.0;
        double pool_ms = (double)p.pool_bytes(b.ctx, 0) / (m.vram_gbs * 1e9) * 1000.0;
        uint64_t kv_sel = (uint64_t)h.n_qsa() * (h.idx_topk + 64) * h.n_head_kv * h.head_dim * 2 * 34 / 32;
        double kv_ms = (double)kv_sel / (m.pcie_gbs * 1e9) * 1000.0;
        double fixed = dense_ms + gdn_ms + pool_ms + kv_ms;
        int slots = h.n_layer * h.n_used;
        double per_slot = (double)p.active_expert_bytes / slots;
        double g_slot = per_slot / (m.pcie_gbs * 1e9) * 1000.0;
        double c_slot = per_slot / (m.ram_gbs * 1e9) * 1000.0;
        double h_slot = per_slot / (m.vram_gbs * 1e9) * 1000.0;
        double overhead = 0.5;

        line("=== DECODE ROOFLINE (ctx %d, measured %.1f/%.1f/%.1f GB/s) ===", b.ctx, m.vram_gbs, m.ram_gbs, m.pcie_gbs);
        line("  GPU fixed: dense %.2f + GDN %.2f + pools %.2f + KV gather %.2f = %.2f ms",
            dense_ms, gdn_ms, pool_ms, kv_ms, fixed);
        line("  per expert slot %.3f MB -> GPU-stream %.1f us | CPU %.1f us | cache-hit %.1f us",
            per_slot / 1e6, g_slot * 1000, c_slot * 1000, h_slot * 1000);
        for (double hit : { 0.0, 0.20, 0.30, 0.40 }) {
            double H = hit * slots;
            double s = ((slots - H) * c_slot - fixed - H * h_slot) / (g_slot + c_slot);
            if (s < 0) s = 0;
            if (s > slots - H) s = slots - H;
            double gpu = fixed + s * g_slot + H * h_slot;
            double cpu = (slots - H - s) * c_slot;
            double T = std::max(gpu, cpu) + overhead;
            line("  hit %3.0f%%: GPU %5.2f ms (%3.0f streamed) | CPU %5.2f ms (%3.0f slots) -> %5.2f ms = %5.1f tok/s ceiling",
                hit * 100, gpu, s, cpu, slots - H - s, T, 1000.0 / T);
        }
        line("  (subtract ~1.3 ms at ctx<=32K; prompt-lookup drafting multiplies effective rate on copy/edit tasks)");

        line("=== PREFILL ROOFLINE (expert traffic %.2f GiB per batch, constant for U>=512) ===", gib(p.expert_total));
        double ex_traffic = gib(p.expert_total) * 1073741824.0;
        for (int U : { 1024, 2048, 4096, 8192 }) {
            double ex_flops = 2.0 * p.active_expert_params * U;
            double dn_flops = 2.0 * p.dense_matmul_params * U;
            double best_T = 1e30; double best_f = 0;
            for (double f = 0.0; f <= 0.60; f += 0.01) {
                double pcie = (1.0 - f) * ex_traffic / (m.pcie_gbs * 1e9);
                double gcomp = ((1.0 - f) * ex_flops + dn_flops) / (m.tflops * 1e12 * m.gpu_gemm_eff);
                double ccomp = f * ex_flops / (m.cpu_gemm_tflops * 1e12);
                double T = std::max({ pcie, gcomp, ccomp });
                if (T < best_T) { best_T = T; best_f = f; }
            }
            line("  U=%5d: CPU share %3.0f%% | batch %5.2f s -> %6.0f tok/s (short ctx, no attention term)",
                U, best_f * 100, best_T, U / best_T);
        }
        line("  NOTE: at long ctx add indexer+sparse-attention compute; full 262K cold prefill is minutes, not seconds.");
        line("  Prefix caching is what makes OMP turns fast - never re-prefill a conversation.");
    }

    bool write_plan_json(const ModelPlan& p, const Budget& b, const Machine& m, const std::string& path) {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return false;
        fprintf(f, "{\n");
        fprintf(f, "  \"ctx\": %d,\n", b.ctx);
        fprintf(f, "  \"expert_bytes\": %llu,\n", (unsigned long long)p.expert_total);
        fprintf(f, "  \"dense_bytes\": %llu,\n", (unsigned long long)p.dense_total);
        fprintf(f, "  \"dense_matmul_bytes\": %llu,\n", (unsigned long long)p.dense_matmul_bytes);
        fprintf(f, "  \"dense_matmul_params\": %llu,\n", (unsigned long long)p.dense_matmul_params);
        fprintf(f, "  \"embed_bytes\": %llu,\n", (unsigned long long)p.embed_bytes);
        fprintf(f, "  \"embed_in_ram\": %s,\n", b.embed_in_ram ? "true" : "false");
        fprintf(f, "  \"active_expert_bytes\": %llu,\n", (unsigned long long)p.active_expert_bytes);
        fprintf(f, "  \"active_expert_params\": %llu,\n", (unsigned long long)p.active_expert_params);
        fprintf(f, "  \"gdn_state_bytes\": %llu,\n", (unsigned long long)p.gdn_state_bytes);
        fprintf(f, "  \"conv_state_bytes\": %llu,\n", (unsigned long long)p.conv_state_bytes);
        fprintf(f, "  \"ple_hist_bytes\": %llu,\n", (unsigned long long)p.ple_hist_bytes);
        fprintf(f, "  \"kv_bytes_per_token\": %llu,\n", (unsigned long long)p.kv_bytes_per_token(0));
        fprintf(f, "  \"pool_bytes\": %llu,\n", (unsigned long long)p.pool_bytes(b.ctx, 0));
        fprintf(f, "  \"ple_row_bytes\": %llu,\n", (unsigned long long)p.ple_row_bytes);
        fprintf(f, "  \"ple_rows\": %llu,\n", (unsigned long long)p.ple_rows);
        fprintf(f, "  \"ple_eos\": %d,\n", p.hp.ple_eos);
        fprintf(f, "  \"tok_eos\": %d,\n", p.hp.tok_eos);
        fprintf(f, "  \"machine\": { \"ram_gbs\": %.2f, \"vram_gbs\": %.2f, \"pcie_gbs\": %.2f, \"tflops\": %.2f },\n",
            m.ram_gbs, m.vram_gbs, m.pcie_gbs, m.tflops);
        fprintf(f, "  \"slabs\": [");
        for (size_t i = 0; i < p.slabs.size(); ++i)
            fprintf(f, "%s{ \"per_expert\": %llu, \"layers\": %d }", i ? "," : "",
                (unsigned long long)p.slabs[i].per_expert, p.slabs[i].layers);
        fprintf(f, "],\n  \"experts\": [");
        for (size_t i = 0; i < p.experts.size(); ++i) {
            const ExpertLayer& e = p.experts[i];
            fprintf(f, "%s{ \"il\": %d, \"gate\": \"%s\", \"up\": \"%s\", \"down\": \"%s\", \"per_expert\": %llu }",
                i ? "," : "", e.il, quant_name(e.t_gate), quant_name(e.t_up), quant_name(e.t_down),
                (unsigned long long)e.per_expert());
        }
        fprintf(f, "]\n}\n");
        fclose(f);
        return true;
    }

} // namespace fnx