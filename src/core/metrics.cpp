// metrics.cpp
#include "metrics.h"
#include "log.h"
#include <sstream>
#include <iomanip>
namespace fnx {
Metrics& Metrics::inst() { static Metrics m; return m; }
void Metrics::set_phase(const std::string& p) { std::lock_guard<std::mutex> g(m_); phase_ = p; LOGI("phase: %s", p.c_str()); }
void Metrics::push_sample() {
    std::lock_guard<std::mutex> g(m_);
    double t = now_ms(); if (!t0_) t0_ = t;
    samples_.push_back({(t - t0_)/1000.0, prefill_tps.load(), decode_tps.load()});
    while (samples_.size() > 300) samples_.pop_front();
}
static std::string esc(const std::string& s) {
    std::string o; for (char c : s) { if (c=='"'||c=='\\') o+='\\'; if (c=='\n'||c=='\r'||c=='\t') {o+=' ';continue;} o+=c; } return o;
}
std::string Metrics::json() {
    std::ostringstream o; o << std::fixed << std::setprecision(2);
    uint64_t eh = expert_hits.load(), em = expert_misses.load();
    double hit = (eh+em) ? 100.0*eh/(eh+em) : 0;
    uint64_t pt = prompt_tokens.load(), ct = cached_tokens.load();
    o << "{\"phase\":\"" << esc(phase_) << "\",\"prefill\":" << prefill_tps.load()
      << ",\"decode\":" << decode_tps.load() << ",\"ttft_ms\":" << ttft_ms.load()
      << ",\"ctx\":" << ctx.load() << ",\"ctx_max\":" << ctx_max.load()
      << ",\"prompt_tokens\":" << pt << ",\"cached_tokens\":" << ct
      << ",\"cache_hit_pct\":" << (pt ? 100.0*ct/pt : 0)
      << ",\"tokens_out\":" << tokens_out.load()
      << ",\"vram_used_mb\":" << vram_used.load() << ",\"vram_total_mb\":" << vram_total.load()
      << ",\"ram_used_mb\":" << ram_used.load() << ",\"ram_total_mb\":" << ram_total.load()
      << ",\"expert_hit_pct\":" << hit << ",\"expert_count\":" << expert_count.load()
      << ",\"expert_mb\":" << expert_mb.load()
      << ",\"ple_hit_pct\":" << ple_hit_pct.load() << ",\"ple_lat_us\":" << ple_lat_us.load()
      << ",\"pcie_gbps\":" << pcie_gbps.load()
      << ",\"mma_f16\":" << mma_f16_tflops.load() << ",\"mma_bf16\":" << mma_bf16_tflops.load()
      << ",\"mma_tf32\":" << mma_tf32_tflops.load() << ",\"samples\":[";
    std::lock_guard<std::mutex> g(m_);
    bool first = true;
    for (auto& s : samples_) { if(!first)o<<','; first=false; o<<'['<<s.t<<','<<s.prefill<<','<<s.decode<<']'; }
    o << "],\"log\":[";
    auto tail = Log::inst().tail(24);
    first = true;
    for (auto& l : tail) { if(!first)o<<','; first=false; o<<'"'<<esc(l)<<'"'; }
    o << "]}";
    return o.str();
}
} // namespace fnx