#include "winmem.h"
#include "log.h"
#include <windows.h>

#pragma comment(lib, "advapi32.lib")

namespace fnx {

    static bool enable_privilege(const char* name) {
        HANDLE tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok))
            return false;
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        bool ok = false;
        if (LookupPrivilegeValueA(nullptr, name, &tp.Privileges[0].Luid)) {
            SetLastError(ERROR_SUCCESS);
            if (AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr) &&
                GetLastError() == ERROR_SUCCESS) ok = true;
        }
        CloseHandle(tok);
        return ok;
    }

    bool enable_lock_privilege() {
        bool ok = enable_privilege("SeLockMemoryPrivilege");
        LOGI("SeLockMemoryPrivilege: %s", ok ? "enabled" : "NOT available");
        return ok;
    }

    bool raise_working_set(uint64_t mn, uint64_t mx) {
        SetLastError(ERROR_SUCCESS);
        BOOL ok = SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)mn, (SIZE_T)mx,
            QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
        if (ok) LOGI("working set quota %.1f/%.1f GiB: ok", mn / 1073741824.0, mx / 1073741824.0);
        else LOGW("working set quota %.1f/%.1f GiB: failed (err %lu)",
            mn / 1073741824.0, mx / 1073741824.0, GetLastError());
        return ok != 0;
    }

    bool trim_file_cache() {
        static bool tried_and_failed = false;
        if (tried_and_failed) return false;
        enable_privilege("SeIncreaseQuotaPrivilege");
        SetLastError(ERROR_SUCCESS);
        BOOL ok = SetSystemFileCacheSize((SIZE_T)-1, (SIZE_T)-1, 0);
        if (ok) {
            LOGI("system file cache trim: ok");
        }
        else {
            DWORD e = GetLastError();
            tried_and_failed = true;
            // err 5 = ACCESS_DENIED: needs elevation. Harmless - we no longer depend on it.
            LOGI("system file cache trim: skipped (err %lu%s)", e,
                e == 5 ? " = needs admin; not required" : "");
        }
        return ok != 0;
    }

    void trim_working_set() {
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
    }

    static Arena alloc_normal(uint64_t bytes) {
        Arena a;
        a.bytes = bytes;
        a.p = VirtualAlloc(nullptr, (SIZE_T)bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!a.p) { LOGE("arena: VirtualAlloc failed err %lu", GetLastError()); return a; }
        if (VirtualLock(a.p, (SIZE_T)bytes)) a.locked = true;
        else LOGW("arena: VirtualLock failed err %lu", GetLastError());
        LOGI("arena: %.2f GiB normal pages, locked=%d", bytes / 1073741824.0, (int)a.locked);
        return a;
    }

    Arena arena_alloc_normal(uint64_t bytes) { return alloc_normal(bytes); }

    Arena arena_alloc(uint64_t bytes) {
        SIZE_T lp = GetLargePageMinimum();
        if (lp) {
            uint64_t rounded = (bytes + lp - 1) / lp * lp;
            void* p = VirtualAlloc(nullptr, (SIZE_T)rounded,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (!p) {
                DWORD e = GetLastError();
                LOGI("arena: %.2f GiB large-page request failed (err %lu%s), retrying once",
                    bytes / 1073741824.0, e,
                    e == 1450 ? " = NO_SYSTEM_RESOURCES / not enough contiguous 2 MiB blocks" : "");
                trim_file_cache();
                trim_working_set();
                Sleep(200);
                p = VirtualAlloc(nullptr, (SIZE_T)rounded,
                    MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            }
            if (p) {
                Arena a;
                a.p = p;
                a.bytes = rounded;
                a.large = true;
                a.locked = true;
                LOGI("arena: %.2f GiB LARGE pages (%zu KiB each)", rounded / 1073741824.0, lp / 1024);
                return a;
            }
            LOGI("arena: %.2f GiB falling back to 4K pages (streaming reads lose only a few %%)",
                bytes / 1073741824.0);
        }
        return alloc_normal(bytes);
    }

    void arena_free(Arena& a) {
        if (a.p) {
            if (!a.large) VirtualUnlock(a.p, (SIZE_T)a.bytes);
            VirtualFree(a.p, 0, MEM_RELEASE);
        }
        a = {};
    }

} // namespace fnx