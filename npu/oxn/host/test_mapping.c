/* SPDX-License-Identifier: MIT
 * cc -I/usr/include/fastrpc -I../common test_mapping.c -ldl -pthread && ./a.out
 * Fake transport only. Never opens a device. */
#define OXN_CLOSE_SECONDS 1
#define dlopen fake_dlopen
#define dlclose fake_dlclose
#define dlsym fake_dlsym
#include "oxn_host.c"
#include <assert.h>

static int loader_refs, close_error;
void *fake_dlopen(const char *path, int flags) {
    (void)path;
    assert(flags & RTLD_NODELETE);
    loader_refs++;
    return &loader_refs;
}
int fake_dlclose(void *lib) {
    assert(lib == &loader_refs && loader_refs == 1);
    loader_refs--;
    return 0;
}
void *fake_dlsym(void *lib, const char *name) {
    (void)lib; (void)name;
    return NULL; /* fail symbol resolution after a successful open */
}

static int closed, freed, lost_reply, bad_fd, map_fail, saw_nonzero_on_free;
static void *allocate(int heap, uint32_t flags, int n) {
    (void)heap; (void)flags;
    void *p = malloc(n);
    if (p) memset(p, 0x5a, (size_t)n);
    return p;
}
static int descriptor(void *p) { (void)p; return bad_fd ? -1 : 3; }
static int map_ok(int d, int fd, void *p, int off, size_t n, enum fastrpc_map_flags flags) {
    (void)d; (void)fd; (void)p; (void)off; (void)n; (void)flags;
    return map_fail ? -1 : 0;
}
static int unmap_error(int d, int fd, void *p, size_t n) {
    (void)d; (void)fd; (void)p; (void)n;
    return -1;
}
static int invoke(remote_handle64 handle, uint32_t op, remote_arg *args) {
    (void)handle; (void)op;
    struct oxn_cmd *cmd = args[0].buf.pv;
    struct oxn_rsp *rsp = args[1].buf.pv;
    rsp->magic = OXN_MAGIC;
    rsp->op = cmd->op;
    return lost_reply ? -1 : 0;
}
static int stall(remote_handle64 handle) {
    (void)handle;
    nanosleep(&(struct timespec){ .tv_sec = 5 }, NULL);
    return -1;
}
static int finish(remote_handle64 handle) { (void)handle; if (close_error) return -1; closed++; return 0; }
static void release(void *p) { assert(closed == 1); freed++; free(p); }
static void release_early(void *p) {
    saw_nonzero_on_free = (((unsigned char *)p)[0] == 0x5a && ((unsigned char *)p)[4095] == 0x5a);
    freed++;
    free(p);
}

static void test_nemo_validation(void) {
    struct oxn_host *h = calloc(1, sizeof *h);
    assert(h);
    const uint32_t op = OXN_OP_NEMO_MXFP4_MOE;
    uint32_t a[OXN_NARGS] = {
        [OXN_NEMO_MOE_Y_SLOT] = 1, [OXN_NEMO_MOE_D_SLOT] = 2, [OXN_NEMO_MOE_R_SLOT] = 3,
        [OXN_NEMO_MOE_N_XY] = 0x10001, [OXN_NEMO_MOE_K] = 32, [OXN_NEMO_MOE_FF] = 32,
        [OXN_NEMO_MOE_E] = 1, [OXN_NEMO_MOE_TOTAL_R] = 1,
    };
    for (int i = 0; i < 4; ++i) h->s[0].sv[i].bytes = 4096;
    h->s[0].vtcm = 4u << 20;
    assert(validate_cmd(h, 0, op, a, OXN_NARGS, NULL, 0));
    h->s[0].caps = OXN_CAP_NEMO_MXFP4_MOE;
    assert(!validate_cmd(h, 0, op, a, OXN_NARGS, NULL, 0));
    assert(validate_cmd(h, 0, op, a, OXN_NARGS - 1, NULL, 0));
    h->s[0].bufs[1].borrowed_readonly = 1;
    assert(validate_cmd(h, 0, op, a, OXN_NARGS, NULL, 0));
#ifdef __aarch64__
    struct oxn_mail ring[64] = {0};
    h->n = h->s[0].stream_enabled = 1;
    h->s[0].ring = ring;
    assert(oxn_host_stream_submit(h, 0, op, a, OXN_NARGS, NULL, 0) == -2);
    assert(oxn_host_stream_submit(h, 0, OXN_OP_BATCH, NULL, 0, NULL, 0) == -2);
    assert(!h->s[0].inflight);
#endif
    a[OXN_NEMO_MOE_Y_SLOT] = OXN_MAX_SLOTS;
    assert(validate_cmd(h, 0, op, a, OXN_NARGS, NULL, 0));
    assert(!h->failed && !h->invoke_count);
    free(h);

    struct oxn_rsp rsp = {.magic = OXN_MAGIC, .op = OXN_OP_BATCH, .status = OXN_E_NEMO_MOE_ARGS};
    assert(check_rsp(0, rsp.op, 0, &rsp, NULL, 0) == -2);
    rsp.status = OXN_E_NEMO_GDP_ARGS;
    assert(check_rsp(0, rsp.op, 0, &rsp, NULL, 0) == -2);
    rsp.status = OXN_E_GEMM_KERNEL;
    assert(check_rsp(0, rsp.op, 0, &rsp, NULL, 0) == -1);
}

#ifdef __aarch64__
static void test_stream_mailbox(void) {
    struct oxn_sess sess = {0};
    assert(!posix_memalign((void **)&sess.ring, 4096, OXN_RING_BYTES));
    memset(sess.ring, 0, OXN_RING_BYTES);
    sess.running = 1;
    const struct oxn_cmd cmd = {
        .op = OXN_OP_MOE_FFN, .ver = OXN_PROTO_VER, .a = {[OXN_NARGS - 1] = 1234},
    };
    struct oxn_rsp rsp;
    assert(!stream_submit_raw(&sess, &cmd, 2));
    struct oxn_mail *mail = &sess.ring[1];
    assert(mail->req == 1 && !memcmp(&mail->cmd, &cmd, sizeof cmd));
    assert(stream_poll_raw(&sess, &rsp, NULL) == 0);
    /* Simulate ordered completion with a value at the end of the payload. */
    mail->rsp = (struct oxn_rsp) {.op = cmd.op, .magic = OXN_MAGIC,
                                 .v = {[OXN_NVALS - 1] = 5678}};
    cache_range(&mail->rsp, sizeof mail->rsp, 0);
    mail->ack = 1;
    cache_range(&mail->ack, sizeof mail->ack, 0);
    assert(stream_poll_raw(&sess, &rsp, NULL) == 1);
    assert(!sess.inflight && rsp.op == cmd.op && rsp.v[OXN_NVALS - 1] == 5678);
    free(sess.ring);
}
#endif

int main(void) {
    test_nemo_validation();
#ifdef __aarch64__
    test_stream_mailbox();
#endif
    struct oxn_host *partial = NULL;
    assert(!setenv("FASTRPC_LIB", "/dev/null", 1));
    assert(!setenv("OXN_ATTENDED", "1", 1));
    assert(oxn_host_open(&partial, 1, NULL, 0) == -3);
    assert(!partial && !loader_refs);

    {
        struct oxn_host *h = calloc(1, sizeof *h);
        h->n = 1;
        h->alloc = allocate;
        h->to_fd = descriptor;
        h->mmap_ = map_ok;
        h->invoke = invoke;
        h->s[0].nbuf = OXN_DATA_SLOTS;
        for (unsigned i = 0; i < OXN_DATA_SLOTS; ++i) h->s[0].bufs[i].p = h;
        uint32_t slot;
        void *p;
        assert(oxn_host_alloc_map(h, 0, 4096, &slot, &p, NULL, 0) != 0);
        assert(oxn_host_import_weight(h, 0, 3, (void *)(uintptr_t)4096, 4096, &slot, NULL, 0) != 0);
        assert(!h->failed && !h->invoke_count && h->s[0].nbuf == OXN_DATA_SLOTS);
        assert(!oxn_host_alloc_commands(h, 0, 4096, &slot, &p, NULL, 0));
        assert(slot == OXN_DATA_SLOTS && h->invoke_count == 1);
        assert(((unsigned char *)p)[0] == 0 && ((unsigned char *)p)[4095] == 0);
        free(p);
        free(h);
    }

    {
        /* Failed rpcmem_to_fd and fastrpc_mmap must not leak slots, fail the
         * handle, or wastefully zero/flush the unmapped allocation. */
        struct oxn_host *h = calloc(1, sizeof *h);
        h->n = 1;
        h->alloc = allocate;
        h->free_ = release_early;
        h->to_fd = descriptor;
        h->mmap_ = map_ok;
        h->invoke = invoke;
        uint32_t slot = 99;
        void *p = NULL;
        freed = 0; saw_nonzero_on_free = 0; bad_fd = 1;
        assert(oxn_host_alloc_map(h, 0, 4096, &slot, &p, NULL, 0) != 0);
        assert(!h->failed && !h->invoke_count && h->s[0].nbuf == 0 && freed == 1 && saw_nonzero_on_free);
        bad_fd = 0; map_fail = 1; saw_nonzero_on_free = 0;
        assert(oxn_host_alloc_map(h, 0, 4096, &slot, &p, NULL, 0) != 0);
        assert(!h->failed && !h->invoke_count && h->s[0].nbuf == 0 && freed == 2 && saw_nonzero_on_free);
        map_fail = 0;
#ifdef __aarch64__
        size_t line = dcache_line_bytes();
        assert(line >= 4 && (line & (line - 1)) == 0);
#endif
        free(h);
    }

    for (lost_reply = 0; lost_reply <= 1; lost_reply++) {
        struct oxn_host *h = calloc(1, sizeof *h);
        h->lib = fake_dlopen(NULL, RTLD_NODELETE);
        h->n = h->s[0].handle_open = 1;
        h->alloc = allocate;
        h->free_ = release;
        h->to_fd = descriptor;
        h->mmap_ = map_ok;
        h->munmap_ = unmap_error;
        h->invoke = invoke;
        h->close_ = finish;
        closed = freed = 0;
        uint32_t slot;
        void *p;
        int rc = oxn_host_alloc_map(h, 0, 4096, &slot, &p, NULL, 0);
        assert((rc != 0) == lost_reply);
        if (!rc) assert(oxn_host_free_last(h, 0, slot, NULL, 0) != 0);
        assert(h->failed && !freed && h->s[0].nbuf == 1);
        assert(h->s[0].bufs[0].pending == lost_reply);
        assert(oxn_host_window_bytes(h, 0) == 4096);
        g_host = h;
        close_error = 1;
        assert(oxn_host_close(h) == -1);
        assert(g_host == h && h->failed);
        assert(oxn_host_open(&partial, 1, NULL, 0) == -2 && !partial);
        assert(!freed && loader_refs == 1);
        close_error = 0;
        assert(!oxn_host_close(h) && !g_host);
        assert(freed == 1 && !loader_refs);
    }

    /* A stuck driver must not stall process shutdown or release the reservation.
     * Run last: only process exit can recover this owner. */
    struct oxn_host *h = calloc(1, sizeof *h);
    h->n = h->s[0].handle_open = 1;
    h->invoke = invoke;
    h->close_ = stall;
    g_host = h;
    const double start = now_s();
    assert(oxn_host_close(h) == -2);
    assert(now_s() - start < 3 && g_host == h);
    assert(oxn_host_open(&partial, 1, NULL, 0) == -2 && !partial);
    assert(oxn_host_close(h) == -1);
}
