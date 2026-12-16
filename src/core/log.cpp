#include "log.h"
#include <windows.h>
#include <cstdarg>
#include <cstring>
#include <direct.h>

namespace fnx {
double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
Log& Log::inst() { static Log l; return l; }

void Log::open(const std::string& app, const std::string& dir) {
    std::lock_guard<std::mutex> g(m_);
    _mkdir(dir.c_str());
    SYSTEMTIME st; GetLocalTime(&st);
    char name[512];
    snprintf(name, sizeof(name), "%s\\fnx_%s_%04d%02d%02d_%02d%02d%02d.log",
             dir.c_str(), app.c_str(), st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    path_ = name;
    f_ = fopen(path_.c_str(), "wb");
    ring_.assign(kRing, std::string());
}
void Log::close() { std::lock_guard<std::mutex> g(m_); if (f_) { fclose(f_); f_ = nullptr; } }

void Log::write(LogLevel l, const char* fmt, ...) {
    if ((int)l < (int)level_) return;
    char buf[4096];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
    SYSTEMTIME st; GetLocalTime(&st);
    static const char* tag[] = {"TRACE","DEBUG","INFO ","WARN ","ERROR"};
    char line[4600];
    snprintf(line, sizeof(line), "%02d:%02d:%02d.%03d [%s] [%-11s] [t%lu] %s",
        st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
        tag[(int)l], stage_.load(std::memory_order_relaxed),
        GetCurrentThreadId(), buf);
    std::lock_guard<std::mutex> g(m_);
    fprintf(stderr, "%s\n", line);
    if (f_) { fprintf(f_, "%s\n", line); fflush(f_); }
    ring_[ring_head_] = line;
    ring_head_ = (ring_head_ + 1) % kRing;
}
std::vector<std::string> Log::tail(size_t n) {
    std::lock_guard<std::mutex> g(m_);
    std::vector<std::string> out;
    if (ring_.empty()) return out;
    if (n > kRing) n = kRing;
    for (size_t i = 0; i < n; ++i) {
        size_t idx = (ring_head_ + kRing - n + i) % kRing;
        if (!ring_[idx].empty()) out.push_back(ring_[idx]);
    }
    return out;
}

Progress::Progress(const char* label, uint64_t total, uint64_t div, const char* unit)
    : label_(label), total_(total), div_(div), unit_(unit),
      t0_(std::chrono::steady_clock::now()), last_(t0_), last_done_(0) {
    LOGI("%s: start (total %.1f %s)", label_, (double)total_/div_, unit_);
}
void Progress::update(uint64_t done) {
    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - last_).count();
    if (dt < 2.0 && done < total_) return;
    double rate = (done - last_done_) / (double)div_ / (dt > 0 ? dt : 1);
    double pct = total_ ? 100.0 * done / total_ : 0;
    LOGI("%s: %.1f%% (%.1f/%.1f %s) %.1f %s/s", label_, pct,
         (double)done/div_, (double)total_/div_, unit_, rate, unit_);
    last_ = now; last_done_ = done;
}
void Progress::finish(uint64_t done) {
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    LOGI("%s: done %.1f %s in %.2f s (%.1f %s/s)", label_,
         (double)done/div_, unit_, dt, (double)done/div_/(dt>0?dt:1), unit_);
}
} // namespace fnx