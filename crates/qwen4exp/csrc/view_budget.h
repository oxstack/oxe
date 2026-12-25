#pragma once
#include <atomic>
#include <cstdint>

namespace {
// Both queues and every prewarmed pool share a single device budget.
struct ViewBudget {
    inline static std::atomic<uint64_t> active{0};
    uint64_t held=0;
    ViewBudget()=default;
    ViewBudget(const ViewBudget &)=delete;
    ViewBudget &operator=(const ViewBudget &)=delete;
    bool claim(uint64_t bytes,uint64_t limit) {
        if(held || bytes>limit) return false;
        auto used=active.load();
        do {
            if(used>limit-bytes) return false;
        } while(!active.compare_exchange_weak(used,used+bytes));
        held=bytes;
        return true;
    }
    void release() {
        if(held) active.fetch_sub(held);
        held=0;
    }
    ~ViewBudget() { release(); }
};
} // namespace
