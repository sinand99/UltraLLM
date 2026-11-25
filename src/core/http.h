// http.h
#pragma once
#include <string>
#include <thread>
#include <atomic>
namespace fnx {
class Dashboard {
public:
    bool start(int port = 8090);
    void stop();
    ~Dashboard() { stop(); }
private:
    void accept_loop();
    void client(void* sock);
    std::thread th_; std::atomic<bool> run_{false}; uintptr_t listen_ = (uintptr_t)~0ull; int port_ = 0;
};
} // namespace fnx