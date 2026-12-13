/* SPDX-License-Identifier: MIT
 * Exercise the production C host validator and invocation boundary in process.
 * Build via wave16_audit.py with the public FastRPC ABI in FASTRPC_INC.
 * The local callback only counts calls. No DSP arithmetic or timing here.
 */
#include "oxn_host.c"
#include <assert.h>

static unsigned calls;
static int count_submission(remote_handle64 handle, uint32_t scalar, remote_arg *args) {
    (void)handle;
    const struct oxn_cmd *cmd = args[0].buf.pv;
    struct oxn_rsp *rsp = args[1].buf.pv;
    assert(scalar == OXN_SC_CMD && cmd->op == OXN_OP_BATCH);
    assert(cmd->a[OXN_BATCH_COUNT] == OXN_FULL_PASS_MAX);
    assert(cmd->a[OXN_BATCH_FLAGS] == OXN_BATCH_F_FULL_PASS);
    ++calls;
    rsp->op = cmd->op;
    rsp->magic = OXN_MAGIC;
    return 0;
}

int main(void) {
    static struct oxn_cmd commands[OXN_FULL_PASS_MAX] __attribute__((aligned(128)));
    static struct oxn_host host;
    host.n = 1;
    host.invoke = count_submission;
    struct oxn_sess *s = &host.s[0];
    s->vtcm = 8u << 20;
    s->bufs[0].p = commands;
    s->sv[0].bytes = sizeof commands;
    for (int i = 1; i <= 3; ++i) {
        s->bufs[i].fd = i;
        s->sv[i].bytes = 4096;
    }
    for (unsigned i = 0; i < OXN_FULL_PASS_MAX; ++i) {
        commands[i] = (struct oxn_cmd){
            .op = OXN_OP_GEMM, .ver = OXN_PROTO_VER,
            .a = {1, 0, 2, 0, 3, 0, 32, 32, 32}
        };
    }
    uint32_t batch[] = {0, 0, OXN_FULL_PASS_MAX, OXN_BATCH_F_FULL_PASS};
    struct oxn_rsp rsp;
    char err[512];
    assert(!oxn_host_cmd(&host, 0, OXN_OP_BATCH, batch, OXN_BATCH_NARGS, &rsp, NULL, err, sizeof err));
    assert(calls == 1 && oxn_host_invoke_count(&host) == 1);
    /* A late output sharing the command fd under another slot must fail locally. */
    s->bufs[3].fd = s->bufs[0].fd;
    for (unsigned i = 0; i + 1 < OXN_FULL_PASS_MAX; ++i) {
        commands[i].a[OXN_GEMM_Y_SLOT] = 1;
        commands[i].a[OXN_GEMM_Y_OFF] = 2048;
    }
    assert(oxn_host_cmd(&host, 0, OXN_OP_BATCH, batch, OXN_BATCH_NARGS, &rsp, NULL, err, sizeof err));
    assert(strstr(err, "BATCH[255]: output aliases command store"));
    assert(calls == 1 && oxn_host_invoke_count(&host) == 1);
    puts("C host dispatch passed (one callback, late alias rejected before invoke)");
}
