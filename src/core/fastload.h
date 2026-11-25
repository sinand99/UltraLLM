#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace fnx {

// One contiguous slice of a file to place either in host RAM or in VRAM.
struct LoadJob {
    uint64_t file_off = 0;   // absolute byte offset in the file
    uint64_t bytes = 0;
    void* host_dst = nullptr;   // used when dev_dst == nullptr
    void* dev_dst = nullptr;    // CUDA device pointer base
    std::string tag;
};

struct LoadStats {
    uint64_t bytes = 0;
    double seconds = 0;
    double gbs = 0;
};

// Sequential, overlapped, queue-depth read of the union of all job ranges.
// Jobs may be in any order; they must not overlap each other.
bool fastload_run(const std::string& path,
                  std::vector<LoadJob>& jobs,
                  LoadStats& stats,
                  std::string& err,
                  uint64_t chunk_bytes = 8ull << 20,
                  int qd = 4);

} // namespace fnx