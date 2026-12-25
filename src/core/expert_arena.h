#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fnx {

    // ---------------- shared host-pinning bookkeeping ----------------
    // Used by ExpertArena AND by any other host arena (hot arena, KV, PLE).
    // One counter set per arena; log_host_pin_stats() prints one line.
    struct HostPinStats {
        size_t lock_bytes = 0;      // VirtualLock succeeded
        size_t reg_bytes = 0;      // cudaHostRegister succeeded
        int    lock_calls = 0, lock_fails = 0;
        int    reg_calls = 0, reg_fails = 0;
        unsigned long first_lock_err = 0;   // GetLastError of first failure
        int    first_reg_err = 0;      // cudaError_t of first failure
    };

    // Lock one page-aligned range; optionally CUDA-register it.
    // Never fails the run: every failure is counted and reported.
    // If this range will be a DMA source, a slice must not split a blob.
    void host_pin_range(void* p, size_t bytes, bool want_cuda, HostPinStats& st);

    // Undo one range previously passed to host_pin_range.
    void host_unpin_range(void* p, size_t bytes, bool was_registered);

    // "tag: VirtualLock=NNN MB (n slices, f failed) cudaHostRegister=NNN MB ... availPhys=X.XX GB"
    void log_host_pin_stats(const char* tag, const HostPinStats& st);

    double        avail_phys_gb();      // GlobalMemoryStatusEx().ullAvailPhys
    unsigned long proc_page_faults();   // PROCESS_MEMORY_COUNTERS.PageFaultCount

    // ---------------- the 48 GiB routed-expert arena ----------------
    // VirtualAlloc (4 KB, or 2 MB large pages when asked and permitted),
    // raised working-set minimum, then SLICED VirtualLock after the load.
    //
    //   FNX_ARENA_LOCK        unset/1 = lock after finalize() (default ON)
    //                         0       = never lock (old behaviour, for A/B)
    //   FNX_ARENA_LARGE_PAGES 1       = try MEM_LARGE_PAGES, fall back to 4 KB
    //   FNX_ARENA_PIN_GIB     N       = cudaHostRegister up to N GiB (0 = off)
    //   FNX_ARENA_SLICE_MIB   N       = slice size, default 64
    class ExpertArena {
    public:
        ExpertArena() = default;
        ~ExpertArena();

        ExpertArena(const ExpertArena&) = delete;
        ExpertArena& operator=(const ExpertArena&) = delete;

        bool init(size_t capacity_bytes);

        // Bump allocator, 64-byte aligned for AVX2. nullptr if out of space.
        uint8_t* alloc(size_t bytes);

        // Call ONCE after pin_experts() has filled the arena.
        // Locks (and optionally registers) only the bytes actually used.
        // Idempotent. Safe to skip: then behaviour is the old unlocked arena.
        void finalize();

        void shutdown();

        size_t capacity() const { return m_capacity; }
        size_t used()     const { return m_used; }
        bool   locked()   const { return m_pin.lock_bytes > 0 || m_large; }
        bool   large_pages() const { return m_large; }
        // Page-aligned VirtualAlloc base. Needed to register aligned chunks.
        uint8_t* base()   const { return (uint8_t*)m_data; }

        const HostPinStats& pin_stats() const { return m_pin; }

        // Registered PREFIX of base(): cudaHostRegister runs monolithically
        // from the base, so registered = [base(), base()+reg_bytes()). Used
        // by the P11-E direct-read path to reject unregistered sources.
        size_t reg_prefix() const { return m_pin.reg_bytes; }

    private:
        struct Slice { void* p; size_t n; bool reg; };
        // One entry per alloc(): a single expert tensor's offset and size.
        // Each cudaHostRegister range is a separate driver memobj, so a
        // registration must never split a tensor -- a DMA copy of an expert
        // blob spanning two memobjs is rejected with invalid argument.
        struct Span { size_t off; size_t n; };

        void* m_data = nullptr;
        size_t m_capacity = 0;
        size_t m_used = 0;
        bool   m_large = false;
        bool   m_final = false;
        HostPinStats        m_pin;
        std::vector<Slice>  m_slices;
        std::vector<Span>   m_spans;
        // Budget fixed on the FIRST alloc, while the arena is still untouched
        // and RAM is free. Recomputing per alloc would shrink it as the load
        // fills RAM and stop registration early.
        size_t              m_reg_budget = 0;
        bool                m_reg_set = false;

    };

} // namespace fnx