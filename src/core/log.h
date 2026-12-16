#pragma once
#include <string>
#include <vector>
#include <cstdio>
#include <mutex>
#include <chrono>
#include <atomic>

namespace fnx {
enum class LogLevel { Trace=0, Debug=1, Info=2, Warn=3, Error=4 };

class Log {
public:
    static Log& inst();
    void open(const std::string& app, const std::string& dir = "logs");
    void set_level(LogLevel l) { level_ = l; }
    // Phase label, emitted between the level and the thread id. Must point at a
    // string LITERAL (static lifetime). Atomic because write() formats OUTSIDE
    // m_ -- the existing code already reads level_ unlocked; a relaxed pointer
    // load is sufficient and costs nothing.
    void set_stage(const char* s) { stage_.store(s ? s : "-", std::memory_order_relaxed); }
    void write(LogLevel l, const char* fmt, ...);
    std::vector<std::string> tail(size_t n);
    const std::string& path() const { return path_; }
    void close();
private:
    Log() = default;
    std::mutex m_;
    FILE* f_ = nullptr;
    std::string path_;
    LogLevel level_ = LogLevel::Debug;
    std::atomic<const char*> stage_{ "STARTUP" };
    std::vector<std::string> ring_;
    size_t ring_head_ = 0;
    static constexpr size_t kRing = 400;
};

// progress helper: logs at most every `interval_ms` with rate
class Progress {
public:
    Progress(const char* label, uint64_t total, uint64_t unit_div = 1<<20, const char* unit = "MiB");
    void update(uint64_t done);
    void finish(uint64_t done);
private:
    const char* label_; uint64_t total_, div_; const char* unit_;
    std::chrono::steady_clock::time_point t0_, last_;
    uint64_t last_done_ = 0;
};

double now_ms();
} // namespace fnx

#define LOGT(...) ::fnx::Log::inst().write(::fnx::LogLevel::Trace, __VA_ARGS__)
#define LOGD(...) ::fnx::Log::inst().write(::fnx::LogLevel::Debug, __VA_ARGS__)
#define LOGI(...) ::fnx::Log::inst().write(::fnx::LogLevel::Info,  __VA_ARGS__)
#define LOGW(...) ::fnx::Log::inst().write(::fnx::LogLevel::Warn,  __VA_ARGS__)
#define LOGE(...) ::fnx::Log::inst().write(::fnx::LogLevel::Error, __VA_ARGS__)
#define LOG_STAGE(s) ::fnx::Log::inst().set_stage(s)