// c++ -std=c++17 -O2 -pthread tests/ex_abort.cpp && ./a.out
#include "../csrc/ex_abort.h"
#include <thread>
#include <cstdlib>

int main() {
    ExAbort decision;
    std::atomic<int> arrived{0}, released{0};
    // Force worker zero to publish the next barrier's decision while
    // its peer is still returning from the previous barrier.
    std::thread peer([&] {
        for (int k = 1; k <= 10000; ++k) {
            arrived.store(k);
            while (released.load() < k) std::this_thread::yield();
            if (decision.at(k - 1) || !decision.at(k)) std::abort();
        }
    });
    for (int k = 1; k <= 10000; ++k) {
        while (arrived.load() < k) std::this_thread::yield();
        decision.publish(k);
        released.store(k);
    }
    peer.join();
    return !decision.cancelled();
}
