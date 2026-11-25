#pragma once
#include <cstdint>
#include <string>

namespace fnx {

    bool enable_lock_privilege();
    bool raise_working_set(uint64_t min_bytes, uint64_t max_bytes);
    bool trim_file_cache();
    void trim_working_set();

    struct Arena {
        void* p = nullptr;
        uint64_t bytes = 0;
        bool large = false;
        bool locked = false;
    };

    // Try 2 MiB pages first, fall back to 4K + VirtualLock.
    Arena arena_alloc(uint64_t bytes);
    // Force 4K pages + VirtualLock (used for buffers we hand to cudaHostRegister).
    Arena arena_alloc_normal(uint64_t bytes);
    void  arena_free(Arena& a);

} // namespace fnx