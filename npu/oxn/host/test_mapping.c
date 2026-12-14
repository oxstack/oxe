/* SPDX-License-Identifier: MIT
 * cc -I/usr/include/fastrpc -I../common test_mapping.c -ldl -pthread && ./a.out
 * Fake transport only. Never opens a device. */
#include "oxn_host.c"
#include <assert.h>

static int closed, freed, lost_reply;
static void *allocate(int heap, uint32_t flags, int n) {
    (void)heap; (void)flags;
    return malloc(n);
}
static int descriptor(void *p) { (void)p; return 3; }
static int map_ok(int d, int fd, void *p, int off, size_t n, enum fastrpc_map_flags flags) {
    (void)d; (void)fd; (void)p; (void)off; (void)n; (void)flags;
    return 0;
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
static int finish(remote_handle64 handle) { (void)handle; closed++; return 0; }
static void release(void *p) { assert(closed == 1); freed++; free(p); }

int main(void) {
    for (lost_reply = 0; lost_reply <= 1; lost_reply++) {
        struct oxn_host *h = calloc(1, sizeof *h);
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
        oxn_host_close(h);
        assert(freed == 1);
    }
}
