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

int main(int argc,char**argv){
    Log::inst().open("bench"); Log::inst().set_level(LogLevel::Debug);
    LOGI("fnx_bench P0 | log: %s", Log::inst().path().c_str());
    int port=8090; uint64_t ram_gb=3, pcie_mb=256, disk_gb=8; std::string model; int ple_s=0;
    bool gpu=true, unlock=false;
    for(int i=1;i<argc;++i){
        if(!strcmp(argv[i],"--port")&&i+1<argc) port=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--ram-gb")&&i+1<argc) ram_gb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--pcie-mb")&&i+1<argc) pcie_mb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--disk-gb")&&i+1<argc) disk_gb=atoll(argv[++i]);
        else if(!strcmp(argv[i],"--model")&&i+1<argc) model=argv[++i];
        else if(!strcmp(argv[i],"--ple-seconds")&&i+1<argc) ple_s=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--gpu")) gpu=true;
        else if(!strcmp(argv[i],"--no-gpu")) gpu=false;
        else if(!strcmp(argv[i],"--unlock-check")) unlock=true;
    }
    SysInfo si=collect_sysinfo(); log_sysinfo(si);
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