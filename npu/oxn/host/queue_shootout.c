// SPDX-License-Identifier: MIT
// Attended v73 ECHO shootout. Single producer, one synchronous turn in flight.
#include "oxn_host.h"
#include "oxn_proto.h"
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Block before FastRPC starts any threads. Interrupting an ioctl can replay
// an already-consumed turn. Observe shutdown only between complete turns.
static int stopping(void) {
    sigset_t pending;
    sigpending(&pending);
    return sigismember(&pending, SIGTERM);
}

static struct oxn_host *host;
static char error[512];
static struct oxn_queue *q;
static struct oxn_cmd *list;
static uint32_t ring_slot, list_slot;
static struct oxn_rsp response;

#define CHECK(test)                                                                                          \
    do {                                                                                                     \
        if (!(test)) {                                                                                       \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #test, error);                                    \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static int rpc(unsigned op, const uint32_t *args, int n) {
    error[0] = 0;
    return oxn_host_cmd(host, 0, op, args, n, &response, NULL, error, sizeof(error));
}

static void clean(void *p) { __asm__ volatile("dc civac, %0" ::"r"(p) : "memory"); }
static void fence(void) { __asm__ volatile("dsb sy" ::: "memory"); }
static void sync_line(void *p) {
    clean(p);
    fence();
}

static void turn(unsigned mode, unsigned n, unsigned cancel) {
    if (mode == 0) {
        for (unsigned i = 0; i < n; i++) {
            CHECK(!rpc(OXN_OP_ECHO, &i, 1));
            CHECK(response.v[0] == i);
        }
    } else if (mode == 1) {
        uint32_t a[] = {list_slot, 20480, n, 0};
        CHECK(!rpc(OXN_OP_BATCH, a, 4));
        CHECK(response.v[OXN_GV_STEPS] == n && response.v[OXN_GV_COLBLK_TILES] == n - 1);
    } else {
        uint32_t first = q->consumer;
        uint32_t args[] = {ring_slot, 1, first, n, cancel};
        for (unsigned i = 0; i < n; i++) {
            struct oxn_entry *e = &q->entries[(first + i) % OXN_QUEUE_DEPTH];
            *e = (struct oxn_entry){.epoch = 1, .seq = first + i, .op = OXN_OP_ECHO, .value = i};
            clean(e);
        }
        fence();
        q->producer = first + n;
        sync_line(&q->producer);
        CHECK(!rpc(OXN_OP_RING_DRAIN, args, 5));
        for (unsigned i = 0; i < n; i++)
            clean(&q->entries[(first + i) % OXN_QUEUE_DEPTH]);
        sync_line(&q->consumer);
        CHECK(q->consumer == first + n && response.v[0] == n);
        for (unsigned i = 0; i < n; i++) {
            struct oxn_entry *e = &q->entries[(first + i) % OXN_QUEUE_DEPTH];

            CHECK(e->epoch == 1 && e->seq == first + i && e->done == 1 + cancel &&
                  e->result == (cancel ? 0 : i));
        }
    }
}

static int compare(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void measure(unsigned n, unsigned idle) {
    enum { SAMPLES = 1000 };
    static uint64_t times[3][SAMPLES];
    unsigned samples = idle ? 200 : SAMPLES;
    for (unsigned i = 0; i < samples + 20; i++) {
        for (unsigned j = 0; j < 3; j++) {
            unsigned m = (i + j) % 3;
            if (stopping())
                return;
            if (idle)
                usleep(idle);
            uint64_t calls = oxn_host_invoke_count(host);
            uint64_t start = now();
            turn(m, n, 0);
            uint64_t ns = now() - start;
            CHECK(oxn_host_invoke_count(host) - calls == (m ? 1 : n));
            if (i >= 20)
                times[m][i - 20] = ns;
        }
    }
    for (unsigned m = 0; m < 3; m++) {
        qsort(times[m], samples, sizeof(uint64_t), compare);
        printf("idle=%u N=%u mode=%u calls=%u p50=%.2f p99=%.2f us\n", idle, n, m, m ? 1 : n,
               times[m][samples / 2 - 1] / 1000., times[m][samples * 99 / 100 - 1] / 1000.);
    }
}

// Retain one witness fd for each allocation to check the kernel file
// reference count after FastRPC closes. Linux exposes it in dma-buf fdinfo.
static int refs(int fd) {
    char path[64], line[128];
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", fd);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int count = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "count: %d", &count) == 1)
            break;
    fclose(f);
    return count;
}

int main(int argc, char **argv) {
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGTERM);
    CHECK(!sigprocmask(SIG_BLOCK, &blocked, NULL));
    setbuf(stdout, NULL);
    CHECK(!oxn_host_open(&host, 1, error, sizeof(error)));
    struct oxn_cap_info info;
    CHECK(!oxn_host_cap_info(host, 0, &info, error, sizeof(error)));
    printf("abi=%u caps=%x/%x vtcm=%u hvx=%u hmx=%u stride=%u\n", info.abi_version, info.cap_words[0],
           info.cap_words[1], info.vtcm_bytes, info.hvx_units, info.hmx_present, info.dma_stride_limit);
    if (argc == 2 && !strcmp(argv[1], "legacy")) {
        CHECK(!info.abi_version && !info.cap_words[1]);
        turn(0, 1, 0);
        return oxn_host_close(host);
    }
    CHECK(!rpc(OXN_OP_INFO, NULL, 0));
    CHECK(info.abi_version == 1 && (info.cap_words[1] & 7) == 7 && info.cap_words[0] == response.v[4]);
    uint32_t slot;
    void *ptr;
    for (unsigned i = 0; i < OXN_DATA_SLOTS; i++) {
        CHECK(!oxn_host_alloc_map(host, 0, 4096, &slot, &ptr, error, sizeof(error)));
        CHECK(slot == i);
        // Give each data mapping a unique, DSP-readable DMA canary.
        *(struct oxn_cmd *)ptr = (struct oxn_cmd){.ver = OXN_PROTO_VER, .op = OXN_OP_ECHO, .a = {i}};
    }
    CHECK(oxn_host_alloc_map(host, 0, 4096, &slot, &ptr, error, sizeof(error)) != 0);
    CHECK(strstr(error, "reserved"));
    // Both command stores fit in a single final mapping.
    CHECK(!oxn_host_alloc_commands(host, 0, 24576, &ring_slot, &ptr, error, sizeof(error)));
    CHECK(ring_slot == OXN_DATA_SLOTS);
    q = ptr;
    list_slot = ring_slot;
    list = (void *)((uint8_t *)ptr + 20480);
    for (unsigned i = 0; i < 64; i++)
        list[i] = (struct oxn_cmd){.ver = OXN_PROTO_VER, .op = OXN_OP_ECHO, .a = {i}};
    for (unsigned i = 0; i < 3; i++) {
        unsigned profile = i == 1 ? OXN_POWER_DECODE_QUIET : OXN_POWER_PREFILL_BURST;
        uint64_t start = now();
        CHECK(!rpc(OXN_OP_POWER_PROFILE, &profile, 1));
        printf("profile=%u %.2f us votes=%x/%x\n", profile, (now() - start) / 1000., response.v[0],
               response.v[1]);
        CHECK(!rpc(OXN_OP_INFO, NULL, 0) && response.v[2] == OXN_MAX_SLOTS);
        for (unsigned j = 0; j < OXN_DATA_SLOTS; ++j) {
            uint32_t probe[] = {j, 0, 1, 0};
            CHECK(!rpc(OXN_OP_BATCH, probe, 4));
            CHECK(response.v[OXN_GV_COLBLK_TILES] == j);
        }
        turn(1, 8, 0);
    }
    turn(2, 255, 1);
    turn(2, 256, 0);
    uint32_t bad[] = {ring_slot, 1, 511, 1, 0};
    q->producer = 512;
    sync_line(&q->producer);
    CHECK(rpc(OXN_OP_RING_DRAIN, bad, 5) && response.status == OXN_E_MODE_ARGS);
    q->entries[255] = (struct oxn_entry){.seq = 511, .op = OXN_OP_ECHO, .epoch = 2};
    sync_line(&q->entries[255]);
    CHECK(rpc(OXN_OP_RING_DRAIN, bad, 5) && response.status == OXN_E_MODE_ARGS);
    q->entries[255].epoch = 1;
    q->entries[255].op = OXN_OP_STOP;
    sync_line(&q->entries[255]);
    CHECK(rpc(OXN_OP_RING_DRAIN, bad, 5) && response.status == OXN_E_MODE_ARGS);
    bad[3] = 257;
    CHECK(rpc(OXN_OP_RING_DRAIN, bad, 5) && response.status == OXN_E_MODE_ARGS);
    turn(2, 2, 0);
    bad[3] = 1;
    CHECK(rpc(OXN_OP_RING_DRAIN, bad, 5) && response.status == OXN_E_MODE_ARGS);
    int witnesses[128], used = 0;
    if (argc == 2 && !strcmp(argv[1], "term")) {
        for (int fd = 3; fd < 128; fd++)
            if (refs(fd) >= 0) {
                int copy = fcntl(fd, F_DUPFD_CLOEXEC, 128);
                CHECK(copy >= 0);
                witnesses[used++] = copy;
            }
        CHECK(used >= OXN_MAX_SLOTS);
        puts("ready");
        while (!stopping()) {
            turn(2, 64, 0);
            turn(1, 64, 0);
        }
    } else {
        measure(1, 0);
        measure(8, 0);
        measure(64, 0);
        measure(1, 5000);
    }
    printf("completed=%u wraps=%u signal=%d\n", q->consumer, q->consumer / OXN_QUEUE_DEPTH,
           stopping() ? SIGTERM : 0);
    CHECK(!oxn_host_close(host));
    if (used) {
        usleep(100000);
        for (int i = 0; i < used; i++) {
            CHECK(refs(witnesses[i]) == 1);
            close(witnesses[i]);
        }
        printf("no outstanding FastRPC references on %d dma-bufs\n", used);
    }
    puts("closed");
}
