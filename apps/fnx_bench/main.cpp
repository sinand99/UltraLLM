#include <algorithm>   // std::min / std::max with NOMINMAX
#include "log.h"
#include "sysinfo.h"
#include "winmem.h"
#include "metrics.h"
#include "http.h"
#include "gguf.h"
#include "bench.h"
#include <windows.h>
#include <thread>
#include <atomic>
#include <random>
#include <cstring>
#include <immintrin.h>
#include <vector>
#include <unordered_map>
#include <fstream>

using namespace fnx;

static void publish_mem() {
    MEMORYSTATUSEX ms{sizeof(ms)}; GlobalMemoryStatusEx(&ms);
    Metrics::inst().ram_total = ms.ullTotalPhys>>20;
    Metrics::inst().ram_used  = (ms.ullTotalPhys-ms.ullAvailPhys)>>20;
    size_t freeB=0,totalB=0; cudaMemGetInfo(&freeB,&totalB);
    Metrics::inst().vram_total = totalB>>20; Metrics::inst().vram_used = (totalB-freeB)>>20;
}
static void sampler_thread(std::atomic<bool>& run) {
    while (run) { publish_mem(); Metrics::inst().push_sample(); Sleep(250); }
}

// ---- RAM read bandwidth, one thread per physical core, CCD-aware ----
static double bench_ram_read(const SysInfo& si, uint64_t total_bytes) {
    Metrics::inst().set_phase("RAM read bandwidth");
    enable_lock_privilege(); raise_working_set(total_bytes, total_bytes + (2ull<<30));
    Arena a = arena_alloc(total_bytes);
    if (!a.p) return 0;
    memset(a.p, 1, (size_t)total_bytes);
    unsigned nt = std::max(1u, std::min<unsigned>(si.physical ? si.physical : 12, 16));
    uint64_t slice = total_bytes / nt / 16 * 16;
    std::atomic<double> gbs{0}; std::atomic<int> done{0};
    const int passes = 4;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ths;
    for (unsigned t = 0; t < nt; ++t) {
        ths.emplace_back([&, t] {
            if (t < si.core_masks.size())
                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)si.core_masks[t]);
            const float4* p = (const float4*)((uint8_t*)a.p + (uint64_t)t*slice);
            size_t n4 = slice/16; float acc = 0;
            for (int pass = 0; pass < passes; ++pass) {
                float4 s = {0,0,0,0};
                for (size_t i = 0; i < n4; i += 4) {
                    _mm_prefetch((const char*)(p+i+64), _MM_HINT_T0);
                    float4 v0=p[i], v1=p[i+1], v2=p[i+2], v3=p[i+3];
                    s.x+=v0.x+v1.x+v2.x+v3.x; s.y+=v0.y+v1.y+v2.y+v3.y;
                    s.z+=v0.z+v1.z+v2.z+v3.z; s.w+=v0.w+v1.w+v2.w+v3.w;
                }
                acc += s.x+s.y+s.z+s.w;
            }
            volatile float sink = acc; (void)sink;
            done++;
        });
    }
    for (auto& th : ths) th.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    double gb = (double)slice*nt*passes/sec/1e9;
    LOGI("RAM read: %.1f GB/s (%u threads pinned to physical cores, %.2f GiB x%d, large=%d)",
         gb, nt, total_bytes/1073741824.0, passes, (int)a.large);
    arena_free(a); return gb;
}

// ---- sequential NVMe read ----
static double bench_disk_seq(const std::string& file, uint64_t bytes) {
    Metrics::inst().set_phase("NVMe sequential read");
    HANDLE h = CreateFileA(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING|FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h==INVALID_HANDLE_VALUE) { LOGE("disk: open failed %lu", GetLastError()); return 0; }
    LARGE_INTEGER sz; GetFileSizeEx(h,&sz); bytes = std::min<uint64_t>(bytes,(uint64_t)sz.QuadPart);
    const DWORD CH = 4u<<20;
    void* buf = VirtualAlloc(nullptr, CH, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);
    Progress prog("disk seq", bytes);
    uint64_t got=0; auto t0=std::chrono::steady_clock::now();
    while (got<bytes) { DWORD n=0; DWORD want=(DWORD)std::min<uint64_t>(CH,bytes-got);
        if(!ReadFile(h,buf,want,&n,nullptr)||!n) break; got+=n; prog.update(got); }
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    prog.finish(got); VirtualFree(buf,0,MEM_RELEASE); CloseHandle(h);
    double gbs=got/sec/1e9; LOGI("NVMe seq (unbuffered): %.2f GB/s", gbs); return gbs;
}

// ---- PLE emulation: 16 random 170-byte rows per token, IOCP QD32 ----
static void bench_ple_random(const std::string& file, int seconds) {
    Metrics::inst().set_phase("PLE random rows (Q8 table, IOCP QD32)");
    HANDLE h = CreateFileA(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED, nullptr);
    if (h==INVALID_HANDLE_VALUE) { LOGE("ple: open failed %lu", GetLastError()); return; }
    LARGE_INTEGER sz; GetFileSizeEx(h,&sz);
    uint64_t rows = ((uint64_t)sz.QuadPart - 4096) / 170;   // approximate; header offset ignored for latency test
    HANDLE iocp = CreateIoCompletionPort(h, nullptr, 0, 0);
    const int QD = 32;
    struct Req { OVERLAPPED ov; void* buf; };
    std::vector<Req> reqs(QD);
    std::mt19937_64 rng(12345);
    for (auto& r : reqs) { r.buf = VirtualAlloc(nullptr, 8192, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);
        memset(&r.ov,0,sizeof(r.ov)); r.ov.hEvent = CreateEventA(nullptr,TRUE,FALSE,nullptr); }
    auto submit=[&](Req& r){ uint64_t row = rng()%rows; uint64_t off = row*170; uint64_t base = off & ~4095ull;
        DWORD len = (off+170 > base+4096) ? 8192 : 4096;
        memset(&r.ov,0,sizeof(r.ov)); r.ov.Offset=(DWORD)(base&0xFFFFFFFF); r.ov.OffsetHigh=(DWORD)(base>>32);
        ReadFile(h, r.buf, len, nullptr, &r.ov); };
    for (auto& r : reqs) submit(r);
    uint64_t completed=0; auto t0=std::chrono::steady_clock::now(); double last=0;
    for (;;) {
        DWORD n=0; ULONG_PTR key=0; OVERLAPPED* ov=nullptr;
        if (!GetQueuedCompletionStatus(iocp,&n,&key,&ov,100)) { if(!ov) continue; }
        completed++;
        //Req* r = (Req*)((uint8_t*)ov - offsetof(Req,ov));
        Req* r = reinterpret_cast<Req*>(ov);   // ov is the first member of Req
        submit(*r);
        double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        if (el-last>1.0) { last=el; double iops=completed/el;
            Metrics::inst().ple_lat_us = 16.0/iops*1e6; Metrics::inst().ple_hit_pct = 0;
            LOGI("PLE: %.0f rows/s, emulated %.0f µs/token (16 rows, cold, QD32)", iops, 16.0/iops*1e6); }
        if (el>=seconds) break;
    }
    double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    LOGI("PLE result: %.0f random rows/s -> %.0f µs/token cold (cache will remove most of this)", completed/el, 16.0/(completed/el)*1e6);
    for (auto& r:reqs){ VirtualFree(r.buf,0,MEM_RELEASE); CloseHandle(r.ov.hEvent);} CloseHandle(iocp); CloseHandle(h);
}

// ---- P10b.2: n-gram acceptance-rate probe --------------------------------
// Offline. No model, no GPU, no live path. Measures E[L] for a lookup drafter
// on a REAL token stream -- the number that decides whether P10c is built.
// The cost probe (--synth-width/--synth-accept) ASSUMES L; nothing else in the
// engine measures it. Two independent reports found n-gram gave ~nothing on
// code, incl. the exact n=24/48/64 config MAIN_PLAN recommends, so the plan's
// 2.5-3.5x is VENDOR and NOT established here.
//
// Semantics (ik_llama.cpp n-gram / Strata prompt lookup): at position i take
// the n tokens ending at i-1, find the MOST RECENT earlier occurrence of that
// n-gram, propose the tokens that followed it, accept the longest prefix equal
// to the real continuation. The bonus token is free, so E[L] = 1 + mean(acc).
struct NgramStat {
    int n = 0, cap = 0;
    uint64_t pos = 0, hits = 0, acc = 0;
    std::vector<uint64_t> hist;
    double eL()     const { return pos ? 1.0 + (double)acc / (double)pos : 1.0; }
    double hitpct() const { return pos ? 100.0 * (double)hits / (double)pos : 0.0; }
};

static NgramStat ngram_probe(const std::vector<int>& ids, int n, int cap) {
    NgramStat st; st.n = n; st.cap = cap; st.hist.assign((size_t)cap + 1, 0);
    const int64_t N = (int64_t)ids.size();
    if (n < 1 || cap < 1 || N <= n) return st;
    std::unordered_map<uint64_t, int64_t> last;   // key -> latest start
    last.reserve((size_t)N * 2);
    auto hash_at = [&](int64_t s) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t k = 0; k < n; ++k) {
            h ^= (uint64_t)(uint32_t)ids[(size_t)(s + k)];
            h *= 1099511628211ull;
        }
        return h;
        };
    int64_t inserted = 0;
    for (int64_t i = n; i < N; ++i) {
        // Insert every start STRICTLY before i-n. Two consequences: the current
        // key can never match itself, and the match's continuation always begins
        // before i. Latest wins, which is the "most recent occurrence" rule.
        while (inserted < i - n) { last[hash_at(inserted)] = inserted; ++inserted; }
        const int64_t cur = i - n;
        const uint64_t h = hash_at(cur);
        ++st.pos;
        int a = 0;
        auto it = last.find(h);
        if (it != last.end()) {
            const int64_t s = it->second;
            bool eq = true;
            for (int64_t k = 0; k < n; ++k)
                if (ids[(size_t)(s + k)] != ids[(size_t)(cur + k)]) { eq = false; break; }
            if (eq) {
                ++st.hits;
                const int64_t from = s + n;
                // THREE bounds, all required:
                //   cap    the drafter's configured maximum
                //   N - i  tokens remaining to compare against
                //   i-from the draft may only read HISTORY. from < i, and a
                //          drafter cannot propose tokens at positions >= i.
                //          Omitting this reads the future and compares it to
                //          itself, which inflates acceptance without bound on
                //          repetitive text. Measured 16-12: E[L] 40.07 vs the
                //          VENDOR 2.5-3.5 -- the tell that found this bug.
                const int64_t lim = std::min<int64_t>((int64_t)cap,
                    std::min<int64_t>(N - i, i - from));
                while (a < lim && ids[(size_t)(from + a)] == ids[(size_t)(i + a)]) ++a;
            }
        }
        st.acc += (uint64_t)a;
        st.hist[(size_t)a] += 1;
    }
    return st;
}

// Gate. Exact integers, derived by hand, not fitted to the implementation.
//   period-5 stream, n=3, cap=4, N=400:
//     pos  = N-n = 397            (i = 3..399)
//     a match needs start i-n-5 >= 0 -> i >= 8, so hits = 399-8+1 = 392
//     hist[0] = i=3..7 = 5        (no prior occurrence yet)
//     a=4 for i=8..396 = 389; tail i=397,398,399 give a=3,2,1
//   all-distinct stream: no n-gram ever repeats -> hits 0, E[L] 1.0
static bool ngram_selftest() {
    std::vector<int> per(400), uniq(400);
    for (int i = 0; i < 400; ++i) { per[i] = (i % 5) + 1; uniq[i] = 1000 + i; }
    const NgramStat p = ngram_probe(per, 3, 4);
    const NgramStat u = ngram_probe(uniq, 3, 4);
    bool ok = true;
    if (p.pos != 397 || p.hits != 392 || p.hist[0] != 5 || p.hist[4] != 389) {
        LOGE("ngram selftest PERIODIC: pos=%llu hits=%llu h0=%llu h4=%llu "
            "(want 397/392/5/389)", (unsigned long long)p.pos,
            (unsigned long long)p.hits, (unsigned long long)p.hist[0],
            (unsigned long long)p.hist[4]); ok = false;
    }
    if (u.hits != 0 || u.acc != 0 || u.pos != 397) {
        LOGE("ngram selftest DISTINCT: pos=%llu hits=%llu acc=%llu (want 397/0/0)",
            (unsigned long long)u.pos, (unsigned long long)u.hits,
            (unsigned long long)u.acc); ok = false;
    }
    // SHORT PERIOD: period 3 < cap 8. This is the case the periodic test above
    // CANNOT catch, because there period 5 > cap 4 and the history bound never
    // binds. Derivation, n=2 cap=8 N=100:
    //   pos = N-n = 98            (i = 2..99)
    //   match needs start i-n-3 >= 0 -> i >= 5, hits = 99-5+1 = 95
    //   from = i-3, so i-from = 3 -> a = 3 for i = 5..97 = 93 positions
    //   tail i=98 -> a=2, i=99 -> a=1
    //   hist[0] = i=2,3,4 = 3     hist[8] MUST be 0
    // Without the i-from bound hist[8] = 93 and hist[3] = 0.
    std::vector<int> shortp(100);
    for (int i = 0; i < 100; ++i) shortp[i] = (i % 3) + 1;
    const NgramStat sp = ngram_probe(shortp, 2, 8);
    if (sp.pos != 98 || sp.hits != 95 || sp.hist[0] != 3 ||
        sp.hist[3] != 93 || sp.hist[8] != 0) {
        LOGE("ngram selftest SHORT-PERIOD: pos=%llu hits=%llu h0=%llu h3=%llu h8=%llu "
            "(want 98/95/3/93/0)", (unsigned long long)sp.pos,
            (unsigned long long)sp.hits, (unsigned long long)sp.hist[0],
            (unsigned long long)sp.hist[3], (unsigned long long)sp.hist[8]); ok = false;
    }
    LOGI("ngram selftest: %s | periodic E[L]=%.4f | distinct E[L]=%.4f | "
        "short-period E[L]=%.4f h8=%llu (must be 0)",
        ok ? "PASS" : "FAIL", p.eL(), u.eL(), sp.eL(),
        (unsigned long long)sp.hist[8]);
    return ok;
}

static int run_ngram_rate(const std::string& file, int only_n, int only_cap) {
    if (!ngram_selftest()) return 2;
    std::ifstream f(file);
    if (!f) { LOGE("ngram-rate: cannot open %s", file.c_str()); return 2; }
    std::vector<int> ids; int v;
    while (f >> v) ids.push_back(v);
    if (ids.size() < 64) { LOGE("ngram-rate: %zu tokens, need >= 64", ids.size()); return 2; }
    LOGI("ngram-rate: %s, %zu tokens", file.c_str(), ids.size());

    const int NS[4] = { 8, 16, 24, 32 };
    // Small caps FIRST. The cost sweep says the only widths that can pay are
    // k=2..8 (ratio 1.68/2.53/3.92); the plan's 24-64 cost 15-50x. Measuring
    // E[L] only at 16..64 left the viable range unmeasured.
    const int CS[7] = { 2, 4, 8, 16, 24, 48, 64 };
    double best = 1.0; int bn = 0, bc = 0;
    for (int ni = 0; ni < 4; ++ni) {
        if (only_n > 0 && NS[ni] != only_n) continue;
        for (int ci = 0; ci < 7; ++ci) {
            if (only_cap > 0 && CS[ci] != only_cap) continue;
            const NgramStat s = ngram_probe(ids, NS[ni], CS[ci]);
            LOGI("ngram n=%2d cap=%2d | match %5.1f%% | E[L] %.3f | "
                "a=0 %5.1f%% | a=cap %5.1f%%",
                s.n, s.cap, s.hitpct(), s.eL(),
                s.pos ? 100.0 * (double)s.hist[0] / (double)s.pos : 0.0,
                s.pos ? 100.0 * (double)s.hist[(size_t)s.cap] / (double)s.pos : 0.0);
            if (s.eL() > best) { best = s.eL(); bn = s.n; bc = s.cap; }
        }
    }
    // E[L] alone is NOT a gate. MEASURED 16-12: E[L] 2.967 at cap 64 looked like
    // a pass while the cost ratio there was 50.22. The gate is the COMPARISON.
    LOGI("ngram-rate BEST: n=%d cap=%d E[L]=%.3f (acceptance only, not a verdict)",
        bn, bc, best);
    LOGI("ngram-rate a width k pays iff E[L](k) > forward_ms(k)/forward_ms(1)");
    LOGI("ngram-rate get the cost side from: fnx_fwd --synth-cost");
    // Honesty check on the CORPUS, not the algorithm. A tiled prompt repeats
    // every n-gram, so match% near 100 means the number is an artifact of the
    // file, not evidence about the workload.
    // Corpus validity. match% is the WRONG tell: a synthetic file whose sections
    // differ only in a number keeps match at 75% while acceptance runs to 40.
    // Use the acceptance distribution itself. VENDOR claims 2.5-3.5x, i.e.
    // E[L] 2.5-3.5; real code/prose gives ~2-5. Either condition disqualifies.
    const NgramStat r = ngram_probe(ids, 24, 64);
    uint64_t long_acc = 0;
    for (size_t a = 32; a < r.hist.size(); ++a) long_acc += r.hist[a];
    const double longpct = r.pos ? 100.0 * (double)long_acc / (double)r.pos : 0.0;
    if (best > 8.0 || longpct > 10.0) {
        LOGW("ngram-rate: CORPUS INVALID -- best E[L]=%.2f, a>=32 %.1f%% at n=24. "
            "Real code/prose gives E[L] ~2-5. This stream is synthetic or "
            "repetitive: the number describes the FILE, not the workload. "
            "Re-run on a real file-reproduction or agent-edit trace.", best, longpct);
        return 3;
    }
    return best >= 2.0 ? 0 : 1;
}

int main(int argc, char** argv) {
    Log::inst().open("bench"); Log::inst().set_level(LogLevel::Debug);
    LOGI("fnx_bench P0 | log: %s", Log::inst().path().c_str());
    int port=8090; uint64_t ram_gb=3, pcie_mb=256, disk_gb=8; std::string model; int ple_s=0;
    bool gpu = true, unlock = false;
    std::string ngram_file; int ngram_n = 0, ngram_cap = 0;
    for(int i=1;i<argc;++i){
        if(!strcmp(argv[i],"--port")&&i+1<argc) port=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--ram-gb")&&i+1<argc) ram_gb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--pcie-mb")&&i+1<argc) pcie_mb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--disk-gb")&&i+1<argc) disk_gb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--model")&&i+1<argc) model=argv[++i];
        else if(!strcmp(argv[i],"--ple-seconds")&&i+1<argc) ple_s=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--gpu")) gpu=true;
        else if(!strcmp(argv[i],"--no-gpu")) gpu=false;
        else if (!strcmp(argv[i], "--unlock-check")) unlock = true;
        else if (!strcmp(argv[i], "--ngram-rate") && i + 1 < argc) ngram_file = argv[++i];
        else if (!strcmp(argv[i], "--ngram-n") && i + 1 < argc) ngram_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngram-cap") && i + 1 < argc) ngram_cap = atoi(argv[++i]);
    }
    // P10b.2: offline probe. Returns BEFORE SysInfo/Dashboard/sampler so it does
    // not fall into the `while (run) Sleep(500)` dashboard loop at the end of main.
    if (!ngram_file.empty()) {
        const int rc = run_ngram_rate(ngram_file, ngram_n, ngram_cap);
        Log::inst().close();
        return rc;
    }
    SysInfo si = collect_sysinfo(); log_sysinfo(si);
    Dashboard dash; dash.start(port);
    std::atomic<bool> run{true}; std::thread samp(sampler_thread,std::ref(run));
    Metrics::inst().ctx_max=262144;

    bench_ram_read(si, ram_gb<<30);
    if (gpu && cuda_ok("bench")) {
        Metrics::inst().set_phase("VRAM bandwidth");
        bench_vram_read_gb_s(1ull<<30, 8);
        Metrics::inst().set_phase("PCIe transfers");
        double h2d=bench_pcie_h2d_gb_s(pcie_mb<<20,8), d2h=bench_pcie_d2h_gb_s(pcie_mb<<20,8);
        Metrics::inst().pcie_gbps=h2d;
        Metrics::inst().set_phase("zero-copy host read");
        bench_host_read_gb_s(pcie_mb<<20,8);
        Metrics::inst().set_phase("tensor MMA peak");
        double f16=bench_mma_tflops(0,2000000);
        Metrics::inst().mma_f16_tflops=f16;
        double bf16=bench_mma_tflops(1,2000000); Metrics::inst().mma_bf16_tflops=bf16;
        double tf32=bench_mma_tflops(2,2000000); Metrics::inst().mma_tf32_tflops=tf32;
        if (unlock) {
            LOGI("=== UNLOCK CHECK ===");
            LOGI("FP16 %.1f TFLOPS | BF16 %.1f | TF32 %.1f (FP32 accumulate)", f16,bf16,tf32);
            LOGI("Stock RTX 3070 Ti expectation ~43 TFLOPS FP16; unlocked ~87. Run before/after the UEFI tool.");
            LOGI("Decode is bandwidth-bound: this number does NOT change tok/s directly; it removes prefill compute risk.");
        }
    }
    if (!model.empty()) {
        std::string s1=model+"\\IQ3_S-00001.gguf", s2=model+"\\IQ3_S-00002.gguf";
        if (GetFileAttributesA(s1.c_str())!=INVALID_FILE_ATTRIBUTES) bench_disk_seq(s1,disk_gb<<30);
        if (ple_s>0 && GetFileAttributesA(s2.c_str())!=INVALID_FILE_ATTRIBUTES) bench_ple_random(s2,ple_s);
    }
    Metrics::inst().set_phase("bench complete — dashboard stays up (Ctrl+C to exit)");
    LOGI("All benchmarks finished. Compare numbers against docs/BUILD.md expectations.");
    while (run) Sleep(500);
    run=false; samp.join(); dash.stop(); Log::inst().close(); return 0;
}