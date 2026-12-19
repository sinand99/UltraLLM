#include "sysinfo.h"
#include "log.h"
#include <windows.h>
#include <tlhelp32.h>
#include <intrin.h>
#include <cstring>
#include <cstdio>
#include <cuda_runtime.h>

namespace fnx {

    const char* running_engine() {
        static const char* kEngines[] = {
            "fnx_fwd.exe", "ultrallm.exe", "strata.exe", "llama-server.exe" };
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap == INVALID_HANDLE_VALUE) return nullptr;
        PROCESSENTRY32W pe;
        pe.dwSize = sizeof(pe);
        const DWORD self = GetCurrentProcessId();
        const char* hit = nullptr;
        for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
            if (pe.th32ProcessID == self) continue;
            for (const char* n : kEngines) {
                wchar_t w[64] = { 0 };
                mbstowcs(w, n, 63);
                if (_wcsicmp(pe.szExeFile, w) == 0) { hit = n; break; }
            }
            if (hit) break;
        }
        CloseHandle(snap);
        return hit;
    }

    namespace {

        // Layout-compatible with RTL_OSVERSIONINFOW. We avoid winternl.h/NTSTATUS entirely:
        // RtlGetVersion is not reliably declared in SDK headers, so resolve it dynamically.
        struct OsVersionInfo {
            ULONG size;
            ULONG major;
            ULONG minor;
            ULONG build;
            ULONG platform;
            WCHAR csd[128];
        };
        using RtlGetVersionFn = LONG(WINAPI*)(OsVersionInfo*);

        void get_os_string(char* out, size_t cap) {
            out[0] = 0;
            HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
            if (ntdll) {
                void* raw = reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion"));
                auto fn = reinterpret_cast<RtlGetVersionFn>(raw);
                if (fn) {
                    OsVersionInfo vi{};
                    vi.size = sizeof(vi);
                    if (fn(&vi) == 0) {
                        snprintf(out, cap, "Windows %lu.%lu build %lu", vi.major, vi.minor, vi.build);
                        return;
                    }
                }
            }
            snprintf(out, cap, "Windows (version unknown)");
        }

    } // anonymous namespace

    SysInfo collect_sysinfo() {
        SysInfo s;

        int regs[4];
        char brand[49] = {};
        __cpuid(regs, 0x80000000);
        if ((unsigned)regs[0] >= 0x80000004) {
            for (int i = 0; i < 3; ++i) {
                __cpuid(regs, 0x80000002 + i);
                memcpy(brand + i * 16, regs, 16);
            }
        }
        s.cpu = brand;

        char os[160];
        get_os_string(os, sizeof(os));
        s.os = os;

        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
        if (len) {
            std::vector<uint8_t> buf(len);
            auto* base = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
            if (GetLogicalProcessorInformationEx(RelationAll, base, &len)) {
                size_t off = 0;
                std::vector<uint64_t> l3masks;
                while (off < len) {
                    auto* p = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (p->Relationship == RelationProcessorCore) {
                        s.physical++;
                        uint64_t mask = p->Processor.GroupMask[0].Mask;
                        s.core_masks.push_back(mask);
                        for (int b = 0; b < 64; ++b) {
                            if (mask & (1ull << b)) s.logical++;
                        }
                    }
                    else if (p->Relationship == RelationCache && p->Cache.Level == 3) {
                        l3masks.push_back(p->Cache.GroupMask.Mask);
                    }
                    off += p->Size;
                }
                for (uint64_t m : l3masks) {
                    std::vector<uint32_t> ids;
                    for (int b = 0; b < 64; ++b) {
                        if (m & (1ull << b)) ids.push_back((uint32_t)b);
                    }
                    if (!ids.empty()) s.ccds.push_back(ids);
                }
            }
        }
        if (!s.logical) {
            SYSTEM_INFO si;
            GetSystemInfo(&si);
            s.logical = si.dwNumberOfProcessors;
        }

        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        s.ram_total = ms.ullTotalPhys;
        s.ram_avail = ms.ullAvailPhys;

        int n = 0;
        if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) {
            s.cuda_dev = n;
            cudaDeviceProp pr{};
            cudaGetDeviceProperties(&pr, 0);
            s.gpu = pr.name;
            s.sm = pr.multiProcessorCount;
            s.cc_major = pr.major;
            s.cc_minor = pr.minor;
            s.vram_total = pr.totalGlobalMem;
            // CUDA 13 removed memoryClockRate/memoryBusWidth from cudaDeviceProp.
            // Achieved bandwidth is measured by fnx_bench instead.
            s.vram_bw_theoretical = 0.0;
        }
        else {
            s.gpu = "no CUDA device";
        }
        return s;
    }

    void log_sysinfo(const SysInfo& s) {
        char buf[768];

        snprintf(buf, sizeof(buf), "CPU: %s | %u logical / %u physical", s.cpu.c_str(), s.logical, s.physical);
        LOGI("%s", buf);

        for (size_t i = 0; i < s.ccds.size(); ++i) {
            std::string ids;
            for (auto id : s.ccds[i]) ids += std::to_string(id) + " ";
            snprintf(buf, sizeof(buf), "  CCD/L3 #%zu logical ids: %s", i, ids.c_str());
            LOGI("%s", buf);
        }

        snprintf(buf, sizeof(buf), "OS: %s | RAM %.1f GiB total, %.1f GiB available", s.os.c_str(), s.ram_total / 1073741824.0, s.ram_avail / 1073741824.0);
        LOGI("%s", buf);

        snprintf(buf, sizeof(buf), "GPU: %s sm_%d%d, %d SMs, VRAM %.2f GiB (bandwidth: see fnx_bench measured VRAM read)", s.gpu.c_str(), s.cc_major, s.cc_minor, s.sm, s.vram_total / 1073741824.0);
        LOGI("%s", buf);
    }

} // namespace fnx