/* SPDX-License-Identifier: MIT
 * From npu/oxn/host, build with
 *   cc -O2 -I../common -I/usr/include/fastrpc roof.c oxn_host.c -ldl -o /tmp/oxn-roof
 * Run with the same attended FastRPC environment as the device tests.
 * A nonzero clock return code means the requested corner was rejected.
 * Each row measures elapsed DSP time including the final drain or worker join.
 * Count two integer operations per MAC. The combined rate uses the common
 * interval, never the sum of independent measurements.
 * One fresh session per vote pair so a previous explicit clock vote cannot persist.
 */
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include "oxn_host.h"
#include "oxn_proto.h"

static int stopping(void) {
    sigset_t pending;
    return !sigpending(&pending) && sigismember(&pending, SIGTERM) == 1;
}

static int measure(uint32_t power, uint32_t clock, int vae) {
    struct oxn_host *h = NULL;
    struct oxn_rsp r;
    char err[512] = {0};
    if (oxn_host_open(&h, 1, err, sizeof err)) goto failed;
    if (oxn_host_cmd(h, 0, OXN_OP_POWER, &power, 1, &r, NULL, err, sizeof err)) goto failed;
    if (oxn_host_cmd(h, 0, OXN_OP_HMXCLK, &clock, 1, &r, NULL, err, sizeof err)) goto failed;
    printf("power=%s hmx_v2=%u firmware_rc=%d\n",
           power == OXN_PWR_BURST ? "MAX" : "TURBO_PLUS", clock, (int32_t)r.v[0]);
    if (vae) {
        uint32_t args[2] = {vae == 2 ? 5u : 4u, 0};
        void *raw = NULL;
        if (vae == 2) {
            if (oxn_host_alloc_map(h, 0, 384u << 20, &args[1], &raw, err, sizeof err)) goto failed;
            memset(raw, 1, 128u << 20);
        }
        for (int i = 0; i < 6; ++i) {
            if (oxn_host_cmd(h, 0, OXN_OP_ROOF, args, vae, &r, NULL, err, sizeof err)) goto failed;
            printf("vae us=%u workers=%u shift_us=%u mismatches=%u\n", r.v[0], r.v[1], r.v[2], r.v[3]);
            fflush(stdout);
            if (stopping()) goto stopped;
            if (!r.v[0] || !r.v[1] || r.v[3]) {
                snprintf(err, sizeof err, "invalid VAE roof result");
                goto failed;
            }
        }
        if (raw) {
            const uint8_t *out = (const uint8_t *)raw + (128u << 20);
            for (unsigned y=0; y<1024; ++y) for (unsigned x=0; x<1024; ++x) {
                unsigned expected = (y && y<1023 ? 3 : 2)*(x && x<1023 ? 3 : 2)*128;
                for (unsigned c=0; c<128; ++c) {
                    unsigned tile = (y*16 + x/64)*4 + c/32;
                    unsigned i = tile*4096 + (x%64/4)*128 + (c%32)*4 + x%4;
                    if (out[i]+256u*out[i+2048] != expected) {
                        snprintf(err,sizeof err,"DDR mismatch y=%u x=%u c=%u",y,x,c);
                        goto failed;
                    }
                }
            }
        }
        oxn_host_close(h);
        return 0;
    }
    const char *const names[] = {"", "HMX", "HVX", "HMX+HVX"};
    for (uint32_t mode = 1; mode <= 3; ++mode) {
        for (int i = 0; i < 6; ++i) {
            if (oxn_host_cmd(h, 0, OXN_OP_ROOF, &mode, 1, &r, NULL, err, sizeof err)) goto failed;
            if (stopping()) goto stopped;
            if (!r.v[0] || ((mode & 2) && !r.v[1])) {
                snprintf(err, sizeof err, "missing timing or HVX workers");
                goto failed;
            }
            double ops = 2.0 * (64 * 32 * 32 * (double)r.v[2] + 128.0 * r.v[1] * r.v[3]);
            if (i) printf("mode=%s workers=%u us=%u TOPS=%.3f\n",
                          names[mode], r.v[1], r.v[0], ops / (1e6 * r.v[0]));
        }
    }
    oxn_host_close(h);
    return 0;
stopped:
    oxn_host_close(h);
    fprintf(stderr, "SIGTERM drained and session closed\n");
    return 128 + SIGTERM;
failed:
    fprintf(stderr, "%s\n", err);
    if (h) oxn_host_close(h);
    return 1;
}

int main(int argc, char **argv) {
    // Block before creating FastRPC threads. Close only between completed commands.
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGTERM);
    if (sigprocmask(SIG_BLOCK, &blocked, NULL)) return 1;
    if (argc == 2 && !strcmp(argv[1], "vae")) return measure(OXN_PWR_BURST, 1, 1);
    if (argc == 2 && !strcmp(argv[1], "vae-ddr")) return measure(OXN_PWR_BURST, 1, 2);
    if (argc != 1) return 2;
    return measure(OXN_PWR_HIGH, 0, 0) || measure(OXN_PWR_BURST, 0, 0) ||
           measure(OXN_PWR_HIGH, 1, 0) || measure(OXN_PWR_BURST, 1, 0);
}
