// sysinfo.h
#pragma once
#include <vector>
#include <cstdint>
#include <string>
namespace fnx {
struct SysInfo {
    std::string cpu, os;
    uint32_t logical = 0, physical = 0;
    std::vector<uint64_t> core_masks;      // one per physical core (group 0)
    std::vector<std::vector<uint32_t>> ccds; // logical ids grouped by L3
    uint64_t ram_total = 0, ram_avail = 0;
    int cuda_dev = 0; std::string gpu; int sm = 0, cc_major = 0, cc_minor = 0;
    uint64_t vram_total = 0; double vram_bw_theoretical = 0;
};
SysInfo collect_sysinfo();
void log_sysinfo(const SysInfo& s);
} // namespace fnx