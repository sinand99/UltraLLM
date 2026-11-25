// metrics.h
#pragma once
#include <atomic>
#include <string>
#include <mutex>
#include <deque>
#include <cstdint>
namespace fnx {
struct Sample { double t, prefill, decode; };
class Metrics {
public:
    static Metrics& inst();
    std::atomic<double> prefill_tps{0}, decode_tps{0}, ttft_ms{0}, pcie_gbps{0};
    std::atomic<uint64_t> ctx{0}, ctx_max{262144}, prompt_tokens{0}, cached_tokens{0}, tokens_out{0};
    std::atomic<uint64_t> vram_used{0}, vram_total{0}, ram_used{0}, ram_total{0};
    std::atomic<uint64_t> expert_hits{0}, expert_misses{0}, expert_count{0}, expert_mb{0};
    std::atomic<double> ple_hit_pct{0}, ple_lat_us{0};
    std::atomic<double> mma_f16_tflops{0}, mma_bf16_tflops{0}, mma_tf32_tflops{0};
    void set_phase(const std::string& p);
    void push_sample();
    std::string json();
private:
    std::mutex m_; std::string phase_ = "idle";
    std::deque<Sample> samples_; double t0_ = 0;
};
} // namespace fnx