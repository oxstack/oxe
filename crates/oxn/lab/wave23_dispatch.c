/* SPDX-License-Identifier: MIT
 * Attended AArch64 CDSP regression. Run with OXN_DOORBELL=on. */
#include "oxn_host.c"
#include <signal.h>
#include <unistd.h>

static volatile sig_atomic_t stopping;
static void request_stop(int sig) { stopping = sig; }

int main(void) {
    struct oxn_host *h = NULL;
    char err[512] = {0};
    struct oxn_rsp rsp;
    uint32_t args[OXN_NARGS] = {0, 0, 1, 0, 2, 0, 32, 32, 32};
    uint16_t *y = NULL;
    int ok = 0;
    if (oxn_host_open(&h, 1, err, sizeof err)) goto out;
    if (!h->s[0].ring) goto out;
    for (unsigned i = 0; i < 3; ++i) {
        uint32_t slot;
        void *p;
        if (oxn_host_alloc_map(h, 0, 4096, &slot, &p, err, sizeof err) || slot != i) goto out;
        if (i == 2) y = p;
        else for (int j = 0; j < 1024; ++j) ((uint16_t *)p)[j] = 0x3c00;
        for (int j = 0; j < 2048; j += 64) sync_line((char *)p + j);
    }
    signal(SIGTERM, request_stop);
    uint64_t before = oxn_host_invoke_count(h);
    for (int i = 0; i < 256 && !stopping; ++i) {
        args[OXN_GEMM_Y_OFF] = (i & 1) * 2048;
        uint16_t *dst = y + (i & 1) * 1024;
        memset(dst, 0, 2048);
        for (int j = 0; j < 1024; j += 32) sync_line(dst + j);
        if (oxn_host_cmd(h, 0, OXN_OP_GEMM, args, OXN_NARGS, &rsp, NULL, err, sizeof err)) goto out;
        for (int j = 0; j < 1024; j += 32) sync_line(dst + j);
        for (int j = 0; j < 1024; ++j) {
            if (dst[j] != 0x5000) {
                snprintf(err, sizeof err, "GEMM %d lane %d expected 32, got 0x%x", i, j, dst[j]);
                goto out;
            }
        }
        if (i == 127) usleep(100000);
        if (i == 255) raise(SIGTERM);
    }
    uint64_t calls = oxn_host_invoke_count(h) - before;
    int rc = stream_stop(&h->s[0]);
    printf("RPCs=%llu last=%u seq=%u stop=%d\n", (unsigned long long)calls,
           h->s[0].last, h->s[0].seq, rc);
    ok = stopping && calls == 2 && !rc && h->s[0].last == 257;
out:
    oxn_host_close(h);
    if (!ok) fprintf(stderr, "stream regression failed: %s\n", err);
    return !ok;
}
