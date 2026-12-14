#pragma once
#include <atomic>
#include <cstddef>
#include <thread>
#include <exception>

struct OxePlane;

// start and finish run on the model owner. Decode workers only poll get().
// The packed source must remain immutable until finish() joins the builder.
class AsyncPlane {
    std::thread builder;
    std::atomic<OxePlane *> ready{nullptr};
    void (*release)(OxePlane *) = nullptr;

  public:
    void start(const void *packed, size_t bytes, int rows,
               OxePlane *(*open)(const void *, size_t, int), void (*close)(OxePlane *)) {
        if (release || !open || !close) return;
        release = close;
        try {
            builder = std::thread([this, packed, bytes, rows, open] {
                ready.store(open(packed, bytes, rows), std::memory_order_release);
            });
        } catch (const std::exception &) {
            // Thread resources or allocation unavailable. Keep using the packed projection.
        }
    }

    OxePlane *get() const { return ready.load(std::memory_order_acquire); }

    void finish() {
        if (builder.joinable()) builder.join();
        if (auto *head = ready.exchange(nullptr)) release(head);
    }
    ~AsyncPlane() { finish(); }
};
