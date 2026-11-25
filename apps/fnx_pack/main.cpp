#include "log.h"
#include "gguf.h"
#include "model.h"
#include "runtime.h"
#include "metrics.h"
#include "http.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include <thread>
#include <atomic>
#include <windows.h>

using namespace fnx;

static void usage() {
    printf("fnx_pack --inspect <shard1.gguf> [--alloc <txt>] [--json <out.json>]\n");
    printf("fnx_pack --plan <shard1.gguf> [--shard2 <ple.gguf>] [--mmproj <f.gguf>]\n");
    printf("                [--ctx 262144] [--vram 8.0] [--ram 63.9] [--ple-cache 2.0]\n");
    printf("                [--ram-gbs 48.8] [--vram-gbs 534.7] [--pcie-gbs 26.3] [--tflops 93.8]\n");
    printf("                [--json plan.json]\n");
    printf("fnx_pack --load <shard1.gguf> [--shard2 <ple.gguf>] [--mmproj <f.gguf>]\n");
    printf("                [--ctx 262144] [--port 8090] [--ple-cache 2.0]\n");
    printf("fnx_pack --sha256 <file> [--limit-gb N]\n");
}

static bool is_expert(const std::string& n) { return n.find("_exps.") != std::string::npos; }
static bool is_ple_table(const std::string& n) { return n == "per_layer_token_embd.weight"; }

static std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '\\' || c == '"') o += '\\';
        if (c == '\n' || c == '\r' || c == '\t') { o += ' '; continue; }
        o += c;
    }
    return o;
}

static int inspect(const std::string& path, const std::string& alloc_path, const std::string& json_out) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) { LOGE("open failed: %s", err.c_str()); return 2; }

    LOGI("=== METADATA (%zu entries) ===", g.kv().size());
    for (const auto& kv : g.kv())
        LOGI("  %-52s = %s", kv.first.c_str(), kv.second.to_string().c_str());

    Allocation alloc;
    bool have_alloc = false;
    if (!alloc_path.empty()) {
        if (!alloc.load(alloc_path, err)) { LOGE("%s", err.c_str()); return 2; }
        have_alloc = true;
    }

    if (have_alloc) {
        std::map<uint32_t, std::set<std::string>> unknown;
        for (const auto& t : g.tensors())
            if (!quant_desc(t.type)) unknown[t.type].insert(t.name);
        for (const auto& unk : unknown) {
            std::map<std::string, std::set<std::string>> by_name;
            for (const auto& a : alloc.type_of) by_name[a.second].insert(a.first);
            for (const auto& bn : by_name) {
                if (bn.second == unk.second) {
                    gguf_register_type(unk.first, bn.first.c_str());
                    LOGW("inferred ggml type id %u = %s (matched %zu tensors)",
                         unk.first, bn.first.c_str(), unk.second.size());
                }
            }
        }
    }
    g.refresh_tensor_sizes();

    LOGI("=== TENSORS (%zu) ===", g.tensors().size());
    uint64_t expert_bytes = 0, dense_bytes = 0, ple_bytes = 0, total = 0, dense_matmul = 0;
    std::map<std::string, uint64_t> hist, hist_bytes;
    std::vector<std::string> mismatches;
    size_t unknown_left = 0;

    for (const auto& t : g.tensors()) {
        const char* tn = quant_name(t.type);
        if (!quant_desc(t.type)) unknown_left++;
        char dims[128];
        snprintf(dims, sizeof(dims), "[%llu,%llu,%llu,%llu]",
                 (unsigned long long)t.ne[0], (unsigned long long)t.ne[1],
                 (unsigned long long)t.ne[2], (unsigned long long)t.ne[3]);
        LOGI("  %-40s %-26s %-10s %10.2f MiB @%llu",
             t.name.c_str(), dims, tn, t.nbytes / 1048576.0, (unsigned long long)t.offset);
        hist[tn]++; hist_bytes[tn] += t.nbytes; total += t.nbytes;
        if (is_ple_table(t.name)) ple_bytes += t.nbytes;
        else if (is_expert(t.name)) expert_bytes += t.nbytes;
        else { dense_bytes += t.nbytes; if (t.name != "token_embd.weight") dense_matmul += t.nbytes; }
        if (have_alloc) {
            auto it = alloc.type_of.find(t.name);
            if (it == alloc.type_of.end()) mismatches.push_back(t.name + ": missing in allocation");
            else if (it->second != tn) mismatches.push_back(t.name + ": gguf=" + tn + " alloc=" + it->second);
        }
    }
    if (unknown_left) LOGW("%zu tensors still have an unknown ggml type id", unknown_left);

    LOGI("=== TYPE HISTOGRAM ===");
    for (const auto& h : hist)
        LOGI("  %-10s x%-5llu %10.2f GiB", h.first.c_str(), (unsigned long long)h.second, hist_bytes[h.first] / 1073741824.0);
    if (have_alloc) {
        if (mismatches.empty()) LOGI("ALLOCATION MATCH: all %zu tensors agree", g.tensors().size());
        else { LOGE("ALLOCATION MISMATCHES: %zu", mismatches.size()); for (auto& m : mismatches) LOGE("  %s", m.c_str()); }
    }
    LOGI("=== TOTALS ===");
    LOGI("  experts %.2f GiB | dense %.2f GiB (matmul %.2f) | PLE %.2f GiB | file %.2f GiB",
         expert_bytes / 1073741824.0, dense_bytes / 1073741824.0,
         dense_matmul / 1073741824.0, ple_bytes / 1073741824.0, total / 1073741824.0);

    if (!json_out.empty()) {
        FILE* f = fopen(json_out.c_str(), "wb");
        if (f) {
            fprintf(f, "{\"file\":\"%s\",\"tensors\":%zu,\"expert_gib\":%.3f,\"dense_gib\":%.3f,\"mismatches\":%zu}\n",
                    jesc(path).c_str(), g.tensors().size(), expert_bytes / 1073741824.0,
                    dense_bytes / 1073741824.0, mismatches.size());
            fclose(f);
            LOGI("json written: %s", json_out.c_str());
        }
    }
    return mismatches.empty() ? 0 : 3;
}

static int plan(const std::string& s1, const std::string& s2, const std::string& mm,
                const Budget& b, const Machine& m, const std::string& json_out) {
    GgufFile g1;
    std::string err;
    if (!g1.open(s1, err)) { LOGE("shard1: %s", err.c_str()); return 2; }
    gguf_register_type(42, "Q2_0");
    g1.refresh_tensor_sizes();

    ModelPlan p;
    if (!build_plan(g1, p, err)) { LOGE("plan: %s", err.c_str()); return 2; }

    GgufFile g2, g3;
    if (!s2.empty()) {
        if (!g2.open(s2, err)) { LOGE("shard2: %s", err.c_str()); return 2; }
        if (!attach_ple(p, g2, err)) { LOGE("shard2: %s", err.c_str()); return 2; }
    } else LOGW("shard 2 not supplied - PLE table size unknown");
    if (!mm.empty()) {
        if (!g3.open(mm, err)) { LOGE("mmproj: %s", err.c_str()); return 2; }
        if (!attach_vision(p, g3, err)) { LOGE("mmproj: %s", err.c_str()); return 2; }
    } else LOGW("mmproj not supplied - vision size assumed 0");

    log_plan(p);
    log_budget(p, b);
    log_roofline(p, b, m);

    if (!json_out.empty()) {
        if (write_plan_json(p, b, m, json_out)) LOGI("plan written: %s", json_out.c_str());
        else LOGE("cannot write %s", json_out.c_str());
    }
    return 0;
}

static void publish_mem_loop(std::atomic<bool>& run) {
    while (run) {
        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        Metrics::inst().ram_total = ms.ullTotalPhys >> 20;
        Metrics::inst().ram_used = (ms.ullTotalPhys - ms.ullAvailPhys) >> 20;
        size_t freeB = 0, totalB = 0;
        cudaMemGetInfo(&freeB, &totalB);
        Metrics::inst().vram_total = totalB >> 20;
        Metrics::inst().vram_used = (totalB - freeB) >> 20;
        Metrics::inst().push_sample();
        Sleep(250);
    }
}

static int load_runtime(const std::string& s1, const std::string& s2, const std::string& mm,
                        const Budget& b, const Machine& m, int port) {
    Dashboard dash;
    dash.start(port);
    std::atomic<bool> run{ true };
    std::thread memth(publish_mem_loop, std::ref(run));

    Runtime rt;
    std::string err;
    if (!rt.load(s1, s2, mm, b, m, err)) {
        LOGE("LOAD FAILED: %s", err.c_str());
        run = false; memth.join(); dash.stop();
        return 2;
    }

    LOGI("runtime loaded successfully; dashboard stays up. Ctrl+C to exit.");
    while (run) Sleep(500);
    run = false; memth.join(); dash.stop();
    rt.unload();
    return 0;
}

int main(int argc, char** argv) {
    Log::inst().open("pack");
    Log::inst().set_level(LogLevel::Debug);
    LOGI("fnx_pack | log: %s", Log::inst().path().c_str());
    if (argc < 3) { usage(); return 1; }

    std::string mode = argv[1], path = argv[2];
    std::string alloc, json, s2, mm;
    uint64_t limit = 0;
    int port = 8090;
    Budget b; Machine m;
    for (int i = 3; i < argc; ++i) {
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (!strcmp(argv[i], "--alloc")) alloc = next();
        else if (!strcmp(argv[i], "--json")) json = next();
        else if (!strcmp(argv[i], "--shard2")) s2 = next();
        else if (!strcmp(argv[i], "--mmproj")) mm = next();
        else if (!strcmp(argv[i], "--port")) port = atoi(next());
        else if (!strcmp(argv[i], "--limit-gb")) limit = (uint64_t)atoll(next()) << 30;
        else if (!strcmp(argv[i], "--ctx")) b.ctx = atoi(next());
        else if (!strcmp(argv[i], "--vram")) b.vram_gib = atof(next());
        else if (!strcmp(argv[i], "--ram")) b.ram_gib = atof(next());
        else if (!strcmp(argv[i], "--ple-cache")) b.ple_cache_gib = atof(next());
        else if (!strcmp(argv[i], "--ram-gbs")) m.ram_gbs = atof(next());
        else if (!strcmp(argv[i], "--vram-gbs")) m.vram_gbs = atof(next());
        else if (!strcmp(argv[i], "--pcie-gbs")) m.pcie_gbs = atof(next());
        else if (!strcmp(argv[i], "--tflops")) m.tflops = atof(next());
        else if (!strcmp(argv[i], "--embed-vram")) b.embed_in_ram = false;
    }

    int rc = 0;
    if (mode == "--inspect") rc = inspect(path, alloc, json);
    else if (mode == "--plan") rc = plan(path, s2, mm, b, m, json);
    else if (mode == "--load") rc = load_runtime(path, s2, mm, b, m, port);
    else if (mode == "--sha256") {
        std::string err, h = sha256_file(path, limit, err);
        if (h.empty()) { LOGE("sha256 failed: %s", err.c_str()); rc = 2; }
        else LOGI("SHA256 %s = %s", path.c_str(), h.c_str());
    } else { usage(); rc = 1; }

    LOGI("exit code %d", rc);
    Log::inst().close();
    return rc;
}