#include "fastload.h"
#include "log.h"
#include <windows.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstring>

namespace fnx {

namespace {
struct OvReq {
    OVERLAPPED ov{};
    HANDLE ev = nullptr;
    void* buf = nullptr;
    bool pinned = false;
    uint64_t off = 0;
    DWORD len = 0;
};
}

bool fastload_run(const std::string& path, std::vector<LoadJob>& jobs,
                  LoadStats& stats, std::string& err, uint64_t chunk_bytes, int qd) {
    if (jobs.empty()) return true;
    if (qd < 1) qd = 1;
    if (chunk_bytes < (1ull << 20)) chunk_bytes = 1ull << 20;

    std::sort(jobs.begin(), jobs.end(),
              [](const LoadJob& a, const LoadJob& b) { return a.file_off < b.file_off; });

    uint64_t total = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        total += jobs[i].bytes;
        if (i && jobs[i].file_off < jobs[i - 1].file_off + jobs[i - 1].bytes) {
            err = "fastload: overlapping jobs (" + jobs[i - 1].tag + " / " + jobs[i].tag + ")";
            return false;
        }
    }
    const uint64_t span0 = jobs.front().file_off;
    const uint64_t span1 = jobs.back().file_off + jobs.back().bytes;

    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "fastload: CreateFile failed"; return false; }

    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    if (span1 > (uint64_t)sz.QuadPart) { err = "fastload: job range beyond EOF"; CloseHandle(h); return false; }

    std::vector<OvReq> reqs((size_t)qd);
    for (auto& r : reqs) {
        r.ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (cudaHostAlloc(&r.buf, (size_t)chunk_bytes, cudaHostAllocDefault) == cudaSuccess) {
            r.pinned = true;
        } else {
            r.buf = VirtualAlloc(nullptr, (SIZE_T)chunk_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            r.pinned = false;
        }
        if (!r.buf) { err = "fastload: staging alloc failed"; CloseHandle(h); return false; }
    }
    LOGI("fastload: %zu jobs, %.2f GiB, chunk %llu MiB, qd %d, staging %s",
         jobs.size(), total / 1073741824.0, (unsigned long long)(chunk_bytes >> 20), qd,
         reqs[0].pinned ? "pinned" : "pageable");

    uint64_t submit_off = span0;
    int inflight = 0, head = 0;
    bool failed = false;

    auto submit = [&](int i) -> bool {
        if (submit_off >= span1) return false;
        DWORD len = (DWORD)std::min<uint64_t>(chunk_bytes, span1 - submit_off);
        reqs[i].off = submit_off;
        reqs[i].len = len;
        memset(&reqs[i].ov, 0, sizeof(OVERLAPPED));
        reqs[i].ov.Offset = (DWORD)(submit_off & 0xFFFFFFFFull);
        reqs[i].ov.OffsetHigh = (DWORD)(submit_off >> 32);
        reqs[i].ov.hEvent = reqs[i].ev;
        ResetEvent(reqs[i].ev);
        BOOL ok = ReadFile(h, reqs[i].buf, len, nullptr, &reqs[i].ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            char b[160];
            snprintf(b, sizeof(b), "fastload: ReadFile failed at %llu (err %lu)",
                     (unsigned long long)submit_off, GetLastError());
            err = b; failed = true; return false;
        }
        submit_off += len;
        inflight++;
        return true;
    };

    for (int i = 0; i < qd; ++i) { if (!submit(i)) break; }

    Progress prog("fastload", total);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t copied = 0;
    size_t ji = 0;

    while (inflight > 0 && !failed) {
        int i = head;
        DWORD got = 0;
        if (!GetOverlappedResult(h, &reqs[i].ov, &got, TRUE)) {
            char b[160];
            snprintf(b, sizeof(b), "fastload: GetOverlappedResult failed at %llu (err %lu)",
                     (unsigned long long)reqs[i].off, GetLastError());
            err = b; failed = true; break;
        }
        if (got == 0) { err = "fastload: unexpected EOF"; failed = true; break; }

        const uint64_t c0 = reqs[i].off, c1 = c0 + got;
        while (ji < jobs.size() && jobs[ji].file_off + jobs[ji].bytes <= c0) ji++;
        for (size_t k = ji; k < jobs.size(); ++k) {
            const LoadJob& j = jobs[k];
            if (j.file_off >= c1) break;
            uint64_t a = std::max(c0, j.file_off);
            uint64_t b = std::min(c1, j.file_off + j.bytes);
            if (a >= b) continue;
            uint64_t n = b - a;
            const uint8_t* src = (const uint8_t*)reqs[i].buf + (a - c0);
            uint64_t doff = a - j.file_off;
            if (j.dev_dst) {
                cudaError_t e = cudaMemcpy((uint8_t*)j.dev_dst + doff, src, (size_t)n, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) {
                    err = std::string("fastload: cudaMemcpy failed for ") + j.tag + ": " + cudaGetErrorString(e);
                    failed = true; break;
                }
            } else {
                memcpy((uint8_t*)j.host_dst + doff, src, (size_t)n);
            }
            copied += n;
        }
        if (failed) break;

        prog.update(copied);
        inflight--;
        head = (head + 1) % qd;
        submit(i);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    prog.finish(copied);
    stats.bytes = copied;
    stats.seconds = sec;
    stats.gbs = sec > 0 ? copied / sec / 1e9 : 0;
    LOGI("fastload: %.2f GiB in %.2f s (%.2f GB/s)", copied / 1073741824.0, sec, stats.gbs);

    for (auto& r : reqs) {
        if (r.buf) { if (r.pinned) cudaFreeHost(r.buf); else VirtualFree(r.buf, 0, MEM_RELEASE); }
        if (r.ev) CloseHandle(r.ev);
    }
    CloseHandle(h);
    return !failed && copied == total;
}

} // namespace fnx