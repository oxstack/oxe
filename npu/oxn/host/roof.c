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
#include <stdio.h>
#include "oxn_host.h"
#include "oxn_proto.h"

static int measure(uint32_t power, uint32_t clock) {
    struct oxn_host *h = NULL;
    struct oxn_rsp r;
    char err[512] = {0};
    if (oxn_host_open(&h, 1, err, sizeof err)) goto failed;
    if (oxn_host_cmd(h, 0, OXN_OP_POWER, &power, 1, &r, NULL, err, sizeof err)) goto failed;
    if (oxn_host_cmd(h, 0, OXN_OP_HMXCLK, &clock, 1, &r, NULL, err, sizeof err)) goto failed;
    printf("power=%s hmx_v2=%u firmware_rc=%d\n",
           power == OXN_PWR_BURST ? "MAX" : "TURBO_PLUS", clock, (int32_t)r.v[0]);
    const char *const names[] = {"", "HMX", "HVX", "HMX+HVX"};
    for (uint32_t mode = 1; mode <= 3; ++mode) {
        for (int i = 0; i < 6; ++i) {
            if (oxn_host_cmd(h, 0, OXN_OP_ROOF, &mode, 1, &r, NULL, err, sizeof err)) goto failed;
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
failed:
    fprintf(stderr, "%s\n", err);
    if (h) oxn_host_close(h);
    return 1;
}

int main(void) {
    return measure(OXN_PWR_HIGH, 0) || measure(OXN_PWR_BURST, 0) ||
           measure(OXN_PWR_HIGH, 1) || measure(OXN_PWR_BURST, 1);
}
