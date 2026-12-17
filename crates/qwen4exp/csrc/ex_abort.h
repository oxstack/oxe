#pragma once
#include <atomic>

// Worker zero publishes before the scheduled barrier. A late reader of
// barrier k still needs to participate in k+1 if cancellation arrived there.
struct ExAbort {
    std::atomic<int> node{-1};
    void publish(int k) { node.store(k, std::memory_order_relaxed); }
    bool at(int k) const { return node.load(std::memory_order_relaxed) == k; }
    bool cancelled() const { return node.load(std::memory_order_relaxed) >= 0; }
};
