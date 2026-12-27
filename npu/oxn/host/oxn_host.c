/* SPDX-License-Identifier: MIT
 * oxn_host: reusable host session for the oxn skel (NPU-1). Session code extracted from oxn_bench.c.
 * See oxn_host.h. No stdout/stderr output: errors go into the caller's buffer.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "remote.h"
#include "AEEStdErr.h"
#include "oxn_proto.h"
#include "oxn_check.h"
#include "oxn_k1_check.h"
#include "oxn_native_check.h"
#include "oxn_moe_check.h"
#include "oxn_hc_check.h"
#include "oxn_w8a8.h"
#include "oxn_attn_check.h"
#include "oxn_dsa_check.h"
#include "oxn_vtcm_draft_v2_check.h"
#include "oxn_nemo_gdp_check.h"
#include "oxn_nemo_mxfp4_check.h"
#include "oxn_host.h"

#define RPCMEM_HEAP_ID_SYSTEM_ 25
#define RPCMEM_DEFAULT_FLAGS_  1
#define OXN_HOST_MAX_BYTES     (512u * 1024u * 1024u)
#define OXN_HOST_PAGE          4096u

typedef int   (*h64_open_fn)(const char *, remote_handle64 *);
typedef int   (*h64_invoke_fn)(remote_handle64, uint32_t, remote_arg *);
typedef int   (*h64_close_fn)(remote_handle64);
typedef int   (*h64_control_fn)(remote_handle64, uint32_t, void *, uint32_t);
typedef int   (*sess_control_fn)(uint32_t, void *, uint32_t);
typedef void *(*rpcmem_alloc_fn)(int, uint32_t, int);
typedef void  (*rpcmem_free_fn)(void *);
typedef int   (*rpcmem_to_fd_fn)(void *);
typedef int   (*frpc_mmap_fn)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int   (*frpc_munmap_fn)(int, int, void *, size_t);

struct oxn_buf {
    void * p;
    int fd;
    size_t bytes;
    int host_mapped;   /* fastrpc_mmap done */
    int pending;       /* DSP may own this slot until detach or close */
    int dsp_mapped;    /* OXN_OP_MMAP done */
    int command_store;
    int borrowed_readonly; /* CPU allocation owned independently, never freed here */
};

struct stream_ticket {
    double start, deadline;
    uint32_t op;
    int x, w, y; /* mapped file descriptors, including slot aliases */
    int queueable;
};

/* One FastRPC session (user PD). */
struct oxn_sess {
    struct oxn_mail *ring;
    struct oxn_host *owner;
    pthread_t thread;
    uint32_t seq, first, last;
    int ring_fd, running, done, error;
    int inflight;
    uint32_t inflight_seq;
    struct stream_ticket tickets[64];
    int auto_stream, stream_enabled;
    int dom;                                 /* effective domain id */
    remote_handle64 handle;
    int handle_open;
    int poll_mode;                           /* 1 if RPC_POLL_QOS enabled on this session */
    uint32_t vtcm;
    uint32_t caps, caps2;
    uint32_t nbuf;                           /* buffers in slot order: slot i == bufs[i] */
    struct oxn_buf bufs[OXN_MAX_SLOTS];
    struct oxn_slot_view sv[OXN_MAX_SLOTS];  /* mapped slots, for oxn_gemm_check */
};

struct oxn_host {
    int closing, close_held, close_imports, detach_error;
    uint64_t invoke_count;
    size_t window_limit; /* opt-in per-PD mapped VA cap; zero preserves legacy probes */
    void * lib;
    char path[PATH_MAX];
    h64_open_fn open_;
    h64_invoke_fn invoke;
    h64_close_fn close_;
    h64_control_fn hctl;                     /* optional: remote_handle64_control for RPC_POLL_QOS */
    sess_control_fn sctl;
    rpcmem_alloc_fn alloc;
    rpcmem_free_fn free_;
    rpcmem_to_fd_fn to_fd;
    frpc_mmap_fn mmap_;
    frpc_munmap_fn munmap_;
    int n;                                   /* sessions set up so far (the last one may be partial while opening) */
    _Atomic int failed;                              /* sticky kill switch, all sessions */
    struct oxn_sess s[OXN_HOST_MAX_SESSIONS];
};

static _Atomic(struct oxn_host *) g_host;   /* the live object: one per process; the atexit handler closes it */
static int g_atexit_set;

/* Never cancel a thread inside FastRPC. A timed-out owner remains registered. */
#ifndef OXN_CLOSE_SECONDS
#define OXN_CLOSE_SECONDS 10
#endif
static int bounded_join(pthread_t thread, int seconds) {
    struct timespec until;
    if (clock_gettime(CLOCK_MONOTONIC, &until)) return -1;
    until.tv_sec += seconds;
    return pthread_clockjoin_np(thread, NULL, CLOCK_MONOTONIC, &until);
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void set_err(char * err, size_t errlen, const char * fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* Pass NULL for local refusals. Only a session failure trips the latch. */
static int fail(struct oxn_host * h, char * err, size_t errlen, const char * fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    set_err(err, errlen, "%s", msg);
    if (h) h->failed = 1;
    return -1;
}

#define SYM(dst, name) do { *(void **) &(dst) = dlsym(h->lib, name); if (!(dst)) { set_err(err, errlen, "%s missing", name); return -3; } } while (0)

static int load_lib(struct oxn_host * h, char * err, size_t errlen) {
    const char * p = getenv("FASTRPC_LIB");
    if (!p || !realpath(p, h->path)) { set_err(err, errlen, "FASTRPC_LIB unset or missing"); return -3; }
    h->lib = dlopen(h->path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!h->lib) { set_err(err, errlen, "dlopen %s: %s", h->path, dlerror()); return -3; }
    SYM(h->open_, "remote_handle64_open");
    SYM(h->invoke, "remote_handle64_invoke");
    SYM(h->close_, "remote_handle64_close");
    *(void **) &h->hctl = dlsym(h->lib, "remote_handle64_control"); /* optional */
    SYM(h->sctl, "remote_session_control");
    SYM(h->alloc, "rpcmem_alloc");
    SYM(h->free_, "rpcmem_free");
    SYM(h->to_fd, "rpcmem_to_fd");
    SYM(h->mmap_, "fastrpc_mmap");
    SYM(h->munmap_, "fastrpc_munmap");
    return 0;
}
#undef SYM

#ifdef __aarch64__
static size_t dcache_line_bytes(void) {
    static size_t cached = 0;
    size_t line = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (!line) {
        uint64_t ctr = 0;
        __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
        line = (size_t)4u << ((ctr >> 16) & 0xfu);
        if (line < 4u) line = 64u;
        __atomic_store_n(&cached, line, __ATOMIC_RELAXED);
    }
    return line;
}

static inline void cache_range(const volatile void *p, size_t bytes, int invalidate) {
    if (!p || !bytes) return;
    const size_t line = dcache_line_bytes();
    const uintptr_t addr = (uintptr_t)p;
    const uintptr_t start = addr & ~(uintptr_t)(line - 1u);
    const uintptr_t end = (bytes > UINTPTR_MAX - addr) ? UINTPTR_MAX : addr + bytes;
    for (uintptr_t cur = start; cur < end; ) {
        if (invalidate)
            __asm__ volatile("dc civac, %0" :: "r"(cur) : "memory");
        else
            __asm__ volatile("dc cvac, %0" :: "r"(cur) : "memory");
        if (cur > UINTPTR_MAX - line) break;
        cur += line;
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

static int stream_open(struct oxn_host *h, struct oxn_sess *s) {
    s->ring = h->alloc(RPCMEM_HEAP_ID_SYSTEM_, RPCMEM_DEFAULT_FLAGS_, OXN_RING_BYTES);
    if (!s->ring) return -1;
    s->ring_fd = h->to_fd(s->ring);
    if (s->ring_fd < 0 || h->mmap_(s->dom, s->ring_fd, s->ring, 0, OXN_RING_BYTES, FASTRPC_MAP_FD_DELAYED)) {
        h->free_(s->ring);
        s->ring = NULL;
        return -1;
    }
    memset(s->ring, 0, OXN_RING_BYTES);
    cache_range(s->ring, OXN_RING_BYTES, 0);
    s->owner = h;
    return 0;
}

/* The caller serializes commands. Only this helper enters FastRPC during
 * a burst. done publishes the final sequence even on an idle-timeout race. */
static void *stream_rpc(void *arg) {
    struct oxn_sess *s = arg;
    struct oxn_cmd cmd = { .op = OXN_OP_STREAM, .ver = OXN_PROTO_VER,
                           .a = { (uint32_t)s->ring_fd, s->first } };
    struct oxn_rsp rsp = {0};
    remote_arg ra[2];
    ra[0].buf.pv = &cmd; ra[0].buf.nLen = sizeof cmd;
    ra[1].buf.pv = &rsp; ra[1].buf.nLen = sizeof rsp;
    __atomic_fetch_add(&s->owner->invoke_count, 1, __ATOMIC_RELAXED);
    int rc = s->owner->invoke(s->handle, OXN_SC_CMD, ra);
    s->error = rc || rsp.status || rsp.magic != OXN_MAGIC || rsp.op != OXN_OP_STREAM;
    s->last = rsp.v[0];
    __atomic_store_n(&s->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static int stream_join(struct oxn_sess *s) {
    if (bounded_join(s->thread, 2)) return -1;
    s->running = 0;
    return s->error ? -1 : 0;
}

static int stream_eligible(uint32_t op) {
    return op == OXN_OP_GEMM || op == OXN_OP_GEMM_W8A8 || op == OXN_OP_BATCH ||
           op == OXN_OP_MOE_FFN || op == OXN_OP_HC_CHAIN || op == OXN_OP_ATTN ||
           op == OXN_OP_DSA || op == OXN_OP_VTCM_DRAFT ||
           op == OXN_OP_BF16_GEMM || op == OXN_OP_FITQ2_GEMM || op == OXN_OP_FITQ2_MOE ||
           op == OXN_OP_NEMO_MXFP4_MOE || op == OXN_OP_NEMO_GDP;
}

static int stream_spawn_rpc(struct oxn_sess *s, uint32_t seq) {
    s->first = seq;
    __atomic_store_n(&s->done, 0, __ATOMIC_RELAXED);
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return -1;
    int rc = pthread_attr_setstacksize(&attr, 256 * 1024);
    if (!rc) rc = pthread_create(&s->thread, &attr, stream_rpc, s);
    pthread_attr_destroy(&attr);
    if (rc) return -1;
    s->running = 1;
    return 0;
}

static int stream_submit_raw(struct oxn_sess *s, const struct oxn_cmd *cmd, double timeout_s) {
    if (s->inflight == 64) return -2;
    struct stream_ticket t = { .op = cmd->op };
    /* Only plain GEMMs have exactly two immutable inputs and one output.
     * Fused ops and indirect command lists retain exclusive ownership. */
    if (cmd->op == OXN_OP_GEMM && !(cmd->a[OXN_GEMM_FLAGS] & ~OXN_GF_YCOL)) {
        unsigned x = cmd->a[OXN_GEMM_X_SLOT], w = cmd->a[OXN_GEMM_W_SLOT], y = cmd->a[OXN_GEMM_Y_SLOT];
        if (x >= s->nbuf || w >= s->nbuf || y >= s->nbuf) return -2;
        t.x = s->bufs[x].fd;
        t.w = s->bufs[w].fd;
        t.y = s->bufs[y].fd;
        t.queueable = t.y != t.x && t.y != t.w;
    }
    for (int i = 0; i < s->inflight; ++i) {
        const struct stream_ticket *p = &s->tickets[(s->inflight_seq + i) & 63];
        if (!p->queueable || !t.queueable || p->y == t.x || p->y == t.w ||
            p->y == t.y || p->x == t.y || p->w == t.y) return -2;
    }
    if (!s->inflight && s->running && __atomic_load_n(&s->done, __ATOMIC_ACQUIRE)) {
        if (stream_join(s) || s->last != s->seq) return -1;
    }
    if (cmd->op == OXN_OP_STOP && !s->running) return 1; /* stopped already */
    if (s->seq == UINT32_MAX) return -1;
    uint32_t seq = ++s->seq;
    struct oxn_mail *m = &s->ring[seq & 63];
    const double t0 = now_s();
    m->cmd = *cmd;
    // Complete the payload clean before the DSP can observe the doorbell.
    // Clean-only keeps producer lines resident and covers sub-64B DminLine.
    cache_range(&m->cmd, sizeof m->cmd, 0);
    __atomic_store_n(&m->req, seq, __ATOMIC_RELEASE);
    cache_range(&m->req, sizeof m->req, 0);
    if (!s->running && stream_spawn_rpc(s, seq)) return -1;
    t.start = t0;
    t.deadline = t0 + timeout_s;
    s->tickets[seq & 63] = t;
    if (!s->inflight++) s->inflight_seq = seq;
    return 0;
}

static struct stream_ticket *stream_head(struct oxn_sess *s) {
    return &s->tickets[s->inflight_seq & 63];
}

/* A clean idle exit may strand a whole suffix. Only restart at the first
 * unconsumed sequence, never after a failed invoke or command. */
static int stream_poll_raw(struct oxn_sess *s, struct oxn_rsp *rsp, double *wall_s) {
    if (!s->inflight) return -1;
    const uint32_t seq = s->inflight_seq;
    struct stream_ticket *t = stream_head(s);
    const int stop = t->op == OXN_OP_STOP;
    struct oxn_mail *m = &s->ring[seq & 63];
    cache_range(&m->ack, sizeof m->ack, 1);
    if (__atomic_load_n(&m->ack, __ATOMIC_ACQUIRE) != seq) {
        if (now_s() >= t->deadline) goto fatal;
        if (!__atomic_load_n(&s->done, __ATOMIC_ACQUIRE)) return 0;
        if (s->error) goto fatal;
        /* ACK publication raced the invalidate. Recheck before joining. */
        if (s->last >= seq) return 0;
        if (stream_join(s) || s->last != seq - 1 || s->first == seq) goto fatal;
        if (!stop) {
            if (stream_spawn_rpc(s, seq)) goto fatal;
            return 0;
        }
    } else {
        cache_range(&m->rsp, sizeof m->rsp, 1);
        *rsp = m->rsp;
        if (stop && (stream_join(s) || s->last != seq)) goto fatal;
        if (s->inflight > 1 && (rsp->status || rsp->magic != OXN_MAGIC || rsp->op != t->op))
            goto fatal;
    }
    if (wall_s) *wall_s = now_s() - t->start;
    --s->inflight;
    ++s->inflight_seq;
    return 1;
fatal:
    s->inflight = 0;
    return -1;
}

static unsigned stream_wait_spins(void) {
    static unsigned cached = 0;
    unsigned v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v) return v;
    const char *env = getenv("OXN_WAIT_SPINS");
    unsigned parsed = 64;
    if (env && *env) {
        char *end = NULL;
        unsigned long raw = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && raw >= 1 && raw <= 65536) parsed = (unsigned)raw;
    }
    __atomic_store_n(&cached, parsed, __ATOMIC_RELAXED);
    return parsed;
}

static int stream_wait_raw(struct oxn_sess *s, struct oxn_rsp *rsp, double *wall_s, double deadline_override) {
    if (deadline_override > 0.0 && deadline_override < stream_head(s)->deadline)
        stream_head(s)->deadline = deadline_override;
    const unsigned cap = stream_wait_spins();
    unsigned spins = 0;
    for (;;) {
        int pr = stream_poll_raw(s, rsp, wall_s);
        if (pr != 0) return pr > 0 ? 0 : -1;
        if (++spins >= cap) {
            nanosleep(&(struct timespec){ .tv_nsec = 10000 }, NULL);
            spins = 0;
        }
    }
}

static int stream_cmd(struct oxn_sess *s, const struct oxn_cmd *cmd, struct oxn_rsp *rsp) {
    if (s->inflight) return -1;
    const int stop = cmd->op == OXN_OP_STOP;
    int sr = stream_submit_raw(s, cmd, stop ? 2.0 : 30.0);
    if (sr == 1) return 0; /* already stopped */
    if (sr != 0) return -1;
    return stream_wait_raw(s, rsp, NULL, 0.0);
}

static int stream_stop(struct oxn_sess *s) {
    while (s->inflight) {
        struct oxn_rsp pending;
        const uint32_t pop = stream_head(s)->op;
        if (stream_wait_raw(s, &pending, NULL, now_s() + 2.0)) return -1;
        if (pending.magic != OXN_MAGIC || pending.op != pop || pending.status) {
            if (s->running) (void)stream_join(s);
            return -1;
        }
    }
    struct oxn_cmd stop = { .op = OXN_OP_STOP, .ver = OXN_PROTO_VER };
    struct oxn_rsp rsp = { .magic = OXN_MAGIC, .op = OXN_OP_STOP };
    int rc = stream_cmd(s, &stop, &rsp);
    if (s->running && stream_join(s)) return -1;
    if (rsp.magic != OXN_MAGIC || rsp.op != OXN_OP_STOP || rsp.status) return -1;
    return rc;
}
#endif

/* Serialized by the backend mutex. Keep the mapping across passes but
 * always join the outstanding STREAM invoke, even after a command error. */
void oxn_host_prefill(struct oxn_host *h, int active) {
#ifdef __aarch64__
    for (int i = 0; i < h->n; ++i) {
        struct oxn_sess *s = &h->s[i];
        if (!s->auto_stream) continue;
        if (active && !s->ring && stream_open(h, s)) {
            s->auto_stream = 0; /* Mapping failed before dispatch. Keep using FastRPC. */
            continue;
        }
        s->stream_enabled = active;
        if (!active && (s->running || s->inflight) && stream_stop(s)) h->failed = 1;
    }
#else
    (void)h;
    (void)active;
#endif
}

static int tile_op(uint32_t op) {
    return op == OXN_OP_BF16_GEMM || op == OXN_OP_FITQ2_GEMM || op == OXN_OP_FITQ2_MOE;
}

static int check_rsp(int si, uint32_t op, int rc, const struct oxn_rsp *rsp, char *err, size_t errlen) {
    if (rc || rsp->status || rsp->magic != OXN_MAGIC || rsp->op != op) {
        const int code = rsp->status ? rsp->status : rc;
        const char * what = (code == 0) ? "reply magic or op mismatch" : oxn_strerror(code);
        set_err(err, errlen, "session %d op %u rc %d status 0x%08x detail 0x%08x: %s", si, (unsigned) op, rc,
                (unsigned) rsp->status, (unsigned) rsp->v[OXN_V_DETAIL], what);
        /* Only a matching, completed rejection is safe. Batch execution
         * errors (including partial writes) always use GEMM_KERNEL. */
        const int e = rsp->status;
        if (rsp->magic == OXN_MAGIC && rsp->op == op && (!rc || rc == e) &&
            ((e == OXN_E_BAD_OP && op != OXN_OP_MMAP && op != OXN_OP_MUNMAP && op != OXN_OP_RESMODE) ||
             (op == OXN_OP_VTCM_DRAFT && e == OXN_E_VDRAFT_ARGS) ||
             (op == OXN_OP_NEMO_GDP && e == OXN_E_NEMO_GDP_ARGS) ||
             ((tile_op(op) || op == OXN_OP_POWER || op == OXN_OP_RING_DRAIN ||
               op == OXN_OP_CAP_INFO || op == OXN_OP_POWER_PROFILE) && e == OXN_E_MODE_ARGS) ||
             (op == OXN_OP_K1 && e == OXN_E_K1_ARGS) ||
             (op == OXN_OP_DMATEST && e == OXN_E_DMATEST_ARGS) ||
             (op == OXN_OP_BATCH && (e == OXN_E_BATCH_ARGS || e == OXN_E_NEMO_MOE_ARGS ||
                                    e == OXN_E_NEMO_GDP_ARGS)) ||
             ((op == OXN_OP_ATTN || op == OXN_OP_BATCH) && e == OXN_E_ATTN_ARGS) ||
             ((op == OXN_OP_DSA || op == OXN_OP_BATCH) && e == OXN_E_DSA_ARGS) ||
             (op == OXN_OP_NEMO_MXFP4_MOE && (e == OXN_E_NEMO_MOE_ARGS || e == OXN_E_GEMM_VTCM_CAP)) ||
             ((op == OXN_OP_BATCH || op == OXN_OP_GEMM || op == OXN_OP_GEMM_W8A8 ||
               op == OXN_OP_NATIVE_BATCH || op == OXN_OP_MOE_FFN || op == OXN_OP_HC_CHAIN) &&
              e >= OXN_E_GEMM_DIMS && e <= OXN_E_GEMM_FLAGS)))
            return -2;
        return -1;
    }
    return 0;
}

/* one raw CMD invoke on session si, no sticky check (used by teardown and by the session start) */
static int raw_cmd(struct oxn_host * h, int si, uint32_t op, const uint32_t * a, int na, struct oxn_rsp * rsp,
                   double * wall_s, char * err, size_t errlen, int check) {
    struct oxn_cmd c;
    memset(&c, 0, sizeof c);
    c.op = op;
    c.ver = OXN_PROTO_VER;
    for (int i = 0; i < na && i < OXN_NARGS; i++) c.a[i] = a[i];
    memset(rsp, 0, sizeof *rsp);
    remote_arg ra[2];
    ra[0].buf.pv = &c;   ra[0].buf.nLen = sizeof c;
    ra[1].buf.pv = rsp;  ra[1].buf.nLen = sizeof *rsp;
    const double t0 = now_s();
    int rc;
    struct oxn_sess *s = &h->s[si];
#ifdef __aarch64__
    if (s->stream_enabled && stream_eligible(op)) {
        rc = stream_cmd(s, &c, rsp);
    } else
#endif
    {
#ifdef __aarch64__
        if ((s->running || s->inflight) && stream_stop(s)) return fail(h, err, errlen, "stream stop failed");
#endif
        __atomic_fetch_add(&h->invoke_count, 1, __ATOMIC_RELAXED);
        rc = h->invoke(s->handle, OXN_SC_CMD, ra);
    }
    if (wall_s) *wall_s = now_s() - t0;
    if (!check) return rc;
    return check_rsp(si, op, rc, rsp, err, errlen);
}

/* Mirror op_fitq2's wire bounds. MoE descriptor contents are checked
 * on the DSP before execution. */
static int valid_tile(const struct oxn_sess *s, uint32_t op, const uint32_t *a, int na) {
    if (na != 8) return 0;
    unsigned m = a[3], k = a[4], n = a[5], code = a[6], mode = a[7];
    int moe = op == OXN_OP_FITQ2_MOE;
    if (!(s->caps & (moe ? OXN_CAP_FITQ2_MOE : OXN_CAP_FITQ2_GEMM))) return 0;
    unsigned need[3];
    int bf = op == OXN_OP_BF16_GEMM;
    if (bf) {
        if (!m || m > 2048 || !k || k > 8192 || !n || n > 8192 || ((m | k | n) & 31) ||
            k * n > (32u << 20) || (code & 127) || code > (64u << 20) - n * k * 2 || mode > 3)
            return 0;
        need[0] = m * k * 4;
        need[1] = code + n * k * 2;
        need[2] = m * n * 4;
    } else if (moe) {
        if (!m || m > 32 || !k || k > 2048 || (k & 127) || !n || n > 512 || (n & 127) ||
            (code & 3) || code >= (64u << 20) || mode > 15)
            return 0;
        need[0] = 256;
        need[1] = code + 1;
        need[2] = 1;
    } else {
        /* Bounds also keep twice the centred raw result within signed 32 bits. */
        if (!m || (m & 63) || m > 2048 || !k || (k & 127) || k > 8192 || !n || (n & 31) || n > 8192 ||
            !((code >= 3 && code <= 8) || code == 12 || code == 16) || mode > 3 || ((mode & 1) && (n & 127)))
            return 0;
        need[0] = m * k + m * k / 32 + ((mode & 1) ? m * k / 32 + 4 + 4 * n + n / 8 : 0);
        need[1] = k * n * code / 16;
        need[2] = m * n * 4;
    }
    for (unsigned i = 0; i < 3; ++i) {
        if (a[i] >= s->nbuf || s->sv[a[i]].bytes < need[i]) return 0;
        for (unsigned j = 0; j < i; ++j)
            if (s->bufs[a[i]].fd == s->bufs[a[j]].fd) return 0;
    }
    return !s->bufs[a[2]].borrowed_readonly;
}

/* Local argument validation shared by checked_cmd and oxn_host_stream_submit. */
static int validate_cmd(struct oxn_host * h, int si, uint32_t op, const uint32_t * a, int na,
                        char * err, size_t errlen) {
    if (h->failed) { set_err(err, errlen, "session failed earlier: no device call"); return -1; }
    if (na < 0 || na > OXN_NARGS || (na > 0 && !a)) return fail(NULL, err, errlen, "cmd: bad argument count %d", na);
    if (op == OXN_OP_ROOF && na && a[0] == 6) {
        uint32_t bytes[3];
        const struct oxn_sess *s = &h->s[si];
        if (na!=6 || !oxn_vae_layout(a[4],a[5],bytes)) return fail(NULL,err,errlen,"invalid VAE shape");
        for (unsigned i=0;i<3;++i) {
            unsigned slot=a[i+1];
            if (slot>=s->nbuf || !s->bufs[slot].dsp_mapped || s->bufs[slot].borrowed_readonly ||
                s->bufs[slot].command_store || s->sv[slot].bytes<bytes[i]) return fail(NULL,err,errlen,"invalid VAE mapping");
            for (unsigned j=0;j<i;++j) if (s->bufs[slot].fd==s->bufs[a[j+1]].fd) return fail(NULL,err,errlen,"duplicate VAE mapping");
        }
    }
    if (op == OXN_OP_ROOF && na && a[0] == 5) {
        const struct oxn_sess *s = &h->s[si];
        if (na != 2 || a[1] >= s->nbuf || !s->bufs[a[1]].dsp_mapped ||
            s->bufs[a[1]].command_store || s->bufs[a[1]].borrowed_readonly ||
            s->sv[a[1]].bytes != (384u << 20))
            return fail(NULL, err, errlen, "VAE roof requires an owned 384 MiB mapping");
    }
    if (op == OXN_OP_POWER_PROFILE && (na != 1 || a[0] > OXN_POWER_PREFILL_BURST))
        return fail(NULL, err, errlen, "invalid power profile");
    if (op == OXN_OP_RING_DRAIN &&
        (na != 5 || a[0] >= h->s[si].nbuf || !h->s[si].bufs[a[0]].command_store ||
         !h->s[si].bufs[a[0]].dsp_mapped || h->s[si].sv[a[0]].bytes < sizeof(struct oxn_queue)))
        return fail(NULL, err, errlen, "ring requires mapped command storage");
    if (op == OXN_OP_STREAM) return fail(NULL, err, errlen, "stream setup is internal");
    if (tile_op(op) && !valid_tile(&h->s[si], op, a, na))
        return fail(NULL, err, errlen, "invalid tile command or read-only output");
    if (op == OXN_OP_CERT_INT) {
        if (na != 3 || !(h->s[si].caps & OXN_CAP_CERT_INT) || !a[2] || a[2] > 64 ||
            a[0] >= h->s[si].nbuf || a[1] >= h->s[si].nbuf || a[0] == a[1] ||
            h->s[si].bufs[a[1]].borrowed_readonly || h->s[si].sv[a[0]].bytes < 3200*a[2] ||
            h->s[si].sv[a[1]].bytes < 8192*a[2])
            return fail(NULL, err, errlen, "invalid integer tile command");
    }
    if (op == OXN_OP_Q4K_PROBE || op == OXN_OP_DOORBELL) {
        int out = op == OXN_OP_DOORBELL ? 0 : 2;
        if (na <= out || a[out] >= h->s[si].nbuf || h->s[si].bufs[a[out]].borrowed_readonly)
            return fail(NULL, err, errlen, "probe requires writable output");
    }
    if (op == OXN_OP_GEMM) {
        if (na < OXN_GEMM_NARGS) return fail(NULL, err, errlen, "GEMM: %d args, need %d", na, OXN_GEMM_NARGS);
        uint32_t detail = 0;
        const int lc = oxn_gemm_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_gemm_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (h->s[si].bufs[a[OXN_GEMM_Y_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "GEMM output is a read-only imported weight slot");
    }
    if (op == OXN_OP_K1) {
        if (na != OXN_NARGS) return fail(NULL, err, errlen, "K1: need fourteen arguments");
        struct oxn_k1_plan plan;
        uint32_t detail = 0;
        int rc = oxn_k1_check(a, h->s[si].sv, h->s[si].vtcm, &plan, &detail);
        if (rc) return fail(NULL, err, errlen, "K1 local bounds rc %d detail %u", rc, detail);
        if (h->s[si].bufs[a[K1_Y]].borrowed_readonly)
            return fail(NULL, err, errlen, "K1 output is a read-only imported weight slot");
    }
    if(op==OXN_OP_NATIVE_BATCH){
        if(na!=OXN_NATIVE_NARGS)return fail(NULL,err,errlen,"native batch needs fourteen arguments");
        uint32_t detail=0;int lc=oxn_native_batch_check(a,h->s[si].sv,h->s[si].vtcm,&detail);
        if(lc)return fail(NULL,err,errlen,"native batch local bounds rc %d detail %u",lc,detail);
        if(h->s[si].bufs[a[4]].borrowed_readonly)return fail(NULL,err,errlen,"native output is read-only weight slot");
    }
    if (op == OXN_OP_MOE_FFN) {
        if (na != OXN_MOE_NARGS) return fail(NULL, err, errlen, "moe ffn needs fourteen arguments");
        uint32_t detail = 0;
        if (a[11] == OXN_MOE_W_W4A8_GROUPED && !(h->s[si].caps2 & OXN_CAP2_MOE_W4A8_GROUPED))
            return fail(NULL, err, errlen, "missing grouped W4A8 capability");
        int lc = oxn_moe_ffn_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) return fail(NULL, err, errlen, "moe ffn local bounds rc 0x%x detail %u", (unsigned) lc, detail);
        if (h->s[si].bufs[a[4]].borrowed_readonly) return fail(NULL, err, errlen, "moe output is read-only weight slot");
    }
    if (op == OXN_OP_HC_CHAIN) {
        if (na != OXN_HC_NARGS) return fail(NULL, err, errlen, "hc_chain needs fourteen arguments");
        uint32_t detail = 0;
        int lc = oxn_hc_chain_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) return fail(NULL, err, errlen, "hc_chain local bounds rc 0x%x detail %u", (unsigned) lc, detail);
        if (h->s[si].bufs[a[OXN_HC_Y_SLOT]].borrowed_readonly) return fail(NULL, err, errlen, "hc_chain output is read-only weight slot");
    }
    if (op == OXN_OP_GEMM_W8A8) {
        /* Legacy callers supply 13 words. Only RELU2T16 reads the last word. */
        if (na < OXN_W8A8_AUX_OFF) return fail(NULL, err, errlen, "GEMM_W8A8: short arguments");
        if ((a[OXN_W8A8_FLAGS] & OXN_W8A8_F_X_NONNEG) &&
            !(h->s[si].caps & OXN_CAP_W8A8_XU8))
            return fail(NULL, err, errlen, "GEMM_W8A8: missing X_NONNEG capability");
        if ((a[OXN_W8A8_FLAGS] & OXN_W8A8_F_RELU2T16) &&
            (na < OXN_W8A8_NARGS || !(h->s[si].caps & OXN_CAP_W8A8_RELU2)))
            return fail(NULL, err, errlen, "GEMM_W8A8: missing RELU2T16 argument or capability");
        uint32_t detail = 0;
        int lc = oxn_w8a8_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_w8a8_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (h->s[si].bufs[a[OXN_W8A8_Y_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "GEMM_W8A8 output is a read-only imported weight slot");
    }
    if (op == OXN_OP_ATTN) {
        if (na < OXN_ATTN_NARGS) return fail(NULL, err, errlen, "ATTN: %d args, need %d", na, OXN_ATTN_NARGS);
        uint32_t detail = 0;
        int lc = oxn_attn_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_attn_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (h->s[si].bufs[a[OXN_ATTN_O_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "ATTN output is a read-only imported weight slot");
    }
    if (op == OXN_OP_DSA) {
        if (na < OXN_DSA_NARGS) return fail(NULL, err, errlen, "DSA: %d args, need %d", na, OXN_DSA_NARGS);
        const uint32_t dsa_nkv = a[OXN_DSA_NQ_NKV] >> 16;
        if (dsa_nkv > OXN_DSA_MAX_N && !(h->s[si].caps & OXN_CAP_DSA_STREAM)) {
            return fail(NULL, err, errlen, "DSA: nkv %u > %u requires OXN_CAP_DSA_STREAM",
                        (unsigned) dsa_nkv, (unsigned) OXN_DSA_MAX_N);
        }
        uint32_t detail = 0;
        int lc = oxn_dsa_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_dsa_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (h->s[si].bufs[a[OXN_DSA_O_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "DSA output is a read-only imported weight slot");
    }
    if (op == OXN_OP_VTCM_DRAFT) {
        if (na < OXN_VDRAFT_NARGS) return fail(NULL, err, errlen, "VTCM_DRAFT: %d args, need %d", na, OXN_VDRAFT_NARGS);
        if (!(h->s[si].caps & OXN_CAP_VTCM_DRAFT))
            return fail(NULL, err, errlen, "VTCM_DRAFT: missing OXN_CAP_VTCM_DRAFT capability");
        uint32_t detail = 0;
        /* Control commands address the resident ABI. A smaller v2-only bank
         * cannot have a v1 model loaded. The DSP checks the actual version. */
        int control = a[OXN_VDRAFT_SUB] != OXN_VDRAFT_LOAD && a[OXN_VDRAFT_SUB] != OXN_VDRAFT_STEP;
        int v2 = (a[OXN_VDRAFT_FLAGS] & OXN_VDRAFT_F_INT4) != 0 ||
                 (control && h->s[si].vtcm < OXN_VDRAFT_VTCM_MIN_BYTES);
        if (v2 && !(h->s[si].caps & OXN_CAP_VTCM_DRAFT_INT4))
            return fail(NULL, err, errlen, "OXVD02 unsupported");
        int lc = (v2 ? oxn_vdraft_v2_check : oxn_vdraft_check)(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_vdraft_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
    }
    if (op == OXN_OP_NEMO_MXFP4_MOE) {
        if (na < OXN_NEMO_MOE_NARGS)
            return fail(NULL, err, errlen, "NEMO_MXFP4_MOE: %d args, need %d", na, OXN_NEMO_MOE_NARGS);
        if (!(h->s[si].caps & OXN_CAP_NEMO_MXFP4_MOE))
            return fail(NULL, err, errlen, "NEMO_MXFP4_MOE: missing MXFP4 capability");
        uint32_t detail = 0;
        int lc = oxn_nemo_mxfp4_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc)
            return fail(NULL, err, errlen, "local refusal: session %d oxn_nemo_mxfp4_check 0x%08x detail %u: %s",
                        si, (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        if (h->s[si].bufs[a[OXN_NEMO_MOE_Y_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "NEMO_MXFP4_MOE output is a read-only imported weight slot");
    }
    if (op == OXN_OP_NEMO_GDP) {
        if (na < OXN_GDP_NARGS) return fail(NULL, err, errlen, "NEMO_GDP: %d args, need %d", na, OXN_GDP_NARGS);
        if (!(h->s[si].caps & OXN_CAP_NEMO_GDP))
            return fail(NULL, err, errlen, "NEMO_GDP: missing OXN_CAP_NEMO_GDP capability");
        uint32_t detail = 0;
        int lc = oxn_nemo_gdp_check(a, h->s[si].sv, h->s[si].vtcm, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_nemo_gdp_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (h->s[si].bufs[a[OXN_GDP_STATE_OUT_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "NEMO_GDP state_out is a read-only imported weight slot");
        if (h->s[si].bufs[a[OXN_GDP_OUT_SLOT]].borrowed_readonly)
            return fail(NULL, err, errlen, "NEMO_GDP out is a read-only imported weight slot");
    }
    if (op == OXN_OP_BATCH) {
        if (na < OXN_BATCH_NARGS) return fail(NULL, err, errlen, "BATCH: %d args, need %d", na, OXN_BATCH_NARGS);
        uint32_t detail = 0;
        int lc = oxn_batch_check(a, h->s[si].sv, &detail);
        if (lc) {
            return fail(NULL, err, errlen, "local refusal: session %d oxn_batch_check 0x%08x detail %u: %s", si,
                        (unsigned) lc, (unsigned) detail, oxn_strerror(lc));
        }
        if (!(h->s[si].caps & OXN_CAP_BATCH) ||
            (a[OXN_BATCH_FLAGS] == OXN_BATCH_F_FULL_PASS && !(h->s[si].caps & OXN_CAP_FULL_PASS)))
            return fail(NULL, err, errlen, "BATCH: unsupported mode");
        const struct oxn_buf * cbuf = &h->s[si].bufs[a[OXN_BATCH_CMD_SLOT]];
        if (!cbuf->p) return fail(h, err, errlen, "BATCH: cmd slot has null host pointer");
        const struct oxn_cmd * cmds = (const struct oxn_cmd *)((const uint8_t *)cbuf->p + a[OXN_BATCH_CMD_OFF]);
        const uint32_t count = a[OXN_BATCH_COUNT];
        for (uint32_t i = 0; i < count; i++) {
            const struct oxn_cmd * sub = &cmds[i];
            if (sub->ver != OXN_PROTO_VER) {
                return fail(NULL, err, errlen, "BATCH[%u]: bad proto ver %u", (unsigned) i, (unsigned) sub->ver);
            }
            uint32_t sd = 0;
            int sc = 0;
            uint32_t y_slot = OXN_MAX_SLOTS;
            const int nano = sub->op == OXN_OP_NEMO_GDP || sub->op == OXN_OP_NEMO_MXFP4_MOE;
            if (nano != (cmds[0].op == OXN_OP_NEMO_GDP || cmds[0].op == OXN_OP_NEMO_MXFP4_MOE) ||
                (nano && (a[OXN_BATCH_FLAGS] & ~OXN_BATCH_F_FULL_PASS)))
                return fail(NULL, err, errlen, "BATCH: incompatible Nano list");
            switch (sub->op) {
                case OXN_OP_BF16_GEMM:
                case OXN_OP_FITQ2_GEMM:
                case OXN_OP_FITQ2_MOE:
                    y_slot = sub->a[2];
                    if (a[OXN_BATCH_FLAGS] || !valid_tile(&h->s[si], sub->op, sub->a, 8) ||
                        h->s[si].bufs[y_slot].fd == cbuf->fd)
                        sc = OXN_E_BATCH_ARGS;
                    for (unsigned j = 8; j < OXN_NARGS; ++j)
                        if (sub->a[j]) sc = OXN_E_BATCH_ARGS;
                    break;
                case OXN_OP_NEMO_GDP: {
                    if (!(h->s[si].caps & OXN_CAP_NEMO_GDP))
                        return fail(NULL, err, errlen, "BATCH: missing GDP capability");
                    sc = oxn_nemo_gdp_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_GDP_OUT_SLOT];
                    const uint32_t state = sub->a[OXN_GDP_STATE_OUT_SLOT];
                    if (!sc && (h->s[si].bufs[state].borrowed_readonly || h->s[si].bufs[state].fd == cbuf->fd))
                        return fail(NULL, err, errlen, "BATCH: invalid GDP state output");
                    break;
                }
                case OXN_OP_NEMO_MXFP4_MOE:
                    if (!(h->s[si].caps & OXN_CAP_NEMO_MXFP4_MOE))
                        return fail(NULL, err, errlen, "BATCH: missing MXFP4 capability");
                    sc = oxn_nemo_mxfp4_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_NEMO_MOE_Y_SLOT];
                    break;
                case OXN_OP_ECHO:
                    if (a[OXN_BATCH_FLAGS]) sc = OXN_E_BATCH_ARGS;
                    break;
                case OXN_OP_GEMM:
                    sc = oxn_gemm_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_GEMM_Y_SLOT];
                    break;
                case OXN_OP_NATIVE_BATCH:
                    sc = oxn_native_batch_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[4];
                    break;
                case OXN_OP_MOE_FFN:
                    if (sub->a[11] == OXN_MOE_W_W4A8_GROUPED && !(h->s[si].caps2 & OXN_CAP2_MOE_W4A8_GROUPED))
                        return fail(NULL, err, errlen, "BATCH: missing grouped W4A8 capability");
                    sc = oxn_moe_ffn_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[4];
                    break;
                case OXN_OP_HC_CHAIN:
                    sc = oxn_hc_chain_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_HC_Y_SLOT];
                    break;
                case OXN_OP_RMS_QUANT:
                    if (!(h->s[si].caps2 & OXN_CAP2_RMS_QUANT))
                        return fail(NULL, err, errlen, "BATCH: missing RMS_QUANT capability");
                    sc = oxn_rms_check(sub->a, h->s[si].sv, a[OXN_BATCH_FLAGS]);
                    if (!sc && h->s[si].bufs[sub->a[2]].fd == cbuf->fd) sc = OXN_E_BATCH_ARGS;
                    y_slot = sub->a[4];
                    break;
                case OXN_OP_GEMM_W8A8:
                    if ((sub->a[OXN_W8A8_FLAGS] & OXN_W8A8_F_X_NONNEG) &&
                        !(h->s[si].caps & OXN_CAP_W8A8_XU8))
                        return fail(NULL, err, errlen, "BATCH: missing X_NONNEG capability");
                    if ((sub->a[OXN_W8A8_FLAGS] & OXN_W8A8_F_RELU2T16) &&
                        !(h->s[si].caps & OXN_CAP_W8A8_RELU2))
                        return fail(NULL, err, errlen, "BATCH: missing RELU2T16 capability");
                    sc = oxn_w8a8_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_W8A8_Y_SLOT];
                    break;
                case OXN_OP_ATTN:
                    sc = oxn_attn_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_ATTN_O_SLOT];
                    break;
                case OXN_OP_DSA:
                    if ((sub->a[OXN_DSA_NQ_NKV] >> 16) > OXN_DSA_MAX_N &&
                        !(h->s[si].caps & OXN_CAP_DSA_STREAM)) {
                        return fail(NULL, err, errlen, "BATCH[%u]: DSA nkv %u > %u requires OXN_CAP_DSA_STREAM",
                                    (unsigned) i, (unsigned)(sub->a[OXN_DSA_NQ_NKV] >> 16), (unsigned) OXN_DSA_MAX_N);
                    }
                    sc = oxn_dsa_check(sub->a, h->s[si].sv, h->s[si].vtcm, &sd);
                    y_slot = sub->a[OXN_DSA_O_SLOT];
                    break;
                default:
                    return fail(NULL, err, errlen, "BATCH[%u]: unsupported sub-op %u", (unsigned) i, (unsigned) sub->op);
            }
            if (sc) {
                return fail(NULL, err, errlen, "BATCH[%u] op %u local check 0x%08x detail %u: %s",
                            (unsigned) i, (unsigned) sub->op, (unsigned) sc, (unsigned) sd, oxn_strerror(sc));
            }
            if ((nano || a[OXN_BATCH_FLAGS]) &&
                (y_slot >= OXN_MAX_SLOTS || h->s[si].bufs[y_slot].fd == cbuf->fd))
                return fail(NULL, err, errlen, "BATCH[%u]: output aliases command store", (unsigned)i);
            if (y_slot < OXN_MAX_SLOTS && h->s[si].bufs[y_slot].borrowed_readonly) {
                return fail(NULL, err, errlen, "BATCH[%u]: output slot %u is read-only imported weight slot",
                            (unsigned) i, (unsigned) y_slot);
            }
        }
        const uint32_t flags = a[OXN_BATCH_FLAGS];
        if (flags == OXN_BATCH_F_MULTI_FFN || flags == OXN_BATCH_F_VTCM_FFN) {
            const uint32_t cap = flags == OXN_BATCH_F_MULTI_FFN ? OXN_CAP_MULTI_FFN : OXN_CAP_VTCM_FFN;
            if (!(h->s[si].caps & cap))
                return fail(NULL, err, errlen, "BATCH: unsupported FFN mode");
            for (uint32_t i = 0; i < count; i += 2)
                if (!oxn_ffn_edge_bytes(cmds + i, h->s[si].vtcm))
                    return fail(NULL, err, errlen, "BATCH: invalid VTCM FFN pair %u", i / 2);
        }
    }
    return 0;
}

/* checked command on session si: sticky kill switch, GEMM pre-check against that session's slots, error text */
static int checked_cmd(struct oxn_host * h, int si, uint32_t op, const uint32_t * a, int na, struct oxn_rsp * rsp,
                       double * wall_s, char * err, size_t errlen) {
    if (h->s[si].inflight) return fail(NULL, err, errlen, "stream command still in flight");
    if (validate_cmd(h, si, op, a, na, err, errlen)) return -1;
    const int cmd_rc = raw_cmd(h, si, op, a, na, rsp, wall_s, err, errlen, 1);
    if (cmd_rc) {
        if (cmd_rc != -2) h->failed = 1;
        return -1;
    }
    return 0;
}

int oxn_host_stream_ready(const struct oxn_host *h, int session) {
#ifdef __aarch64__
    if (!h || h->failed || session < 0 || session >= h->n) return 0;
    const struct oxn_sess *s = &h->s[session];
    return s->stream_enabled && s->ring != NULL && !s->inflight;
#else
    (void)h; (void)session;
    return 0;
#endif
}

int oxn_host_stream_submit(struct oxn_host *h, int session, uint32_t op, const uint32_t *a, int na,
                           char *err, size_t errlen) {
#ifdef __aarch64__
    if (!h) return -1;
    if (session < 0 || session >= h->n) { set_err(err, errlen, "stream_submit: session %d out of range", session); return -1; }
    if (h->failed) { set_err(err, errlen, "session failed earlier: no device call"); return -1; }
    struct oxn_sess *s = &h->s[session];
    if (!s->stream_enabled || !s->ring) { set_err(err, errlen, "stream_submit: stream not active"); return -2; }
    if (!stream_eligible(op)) { set_err(err, errlen, "stream_submit: op %u not stream-eligible", (unsigned)op); return -2; }
    if (s->inflight && op != OXN_OP_GEMM) { set_err(err, errlen, "stream busy"); return -2; }
    if (validate_cmd(h, session, op, a, na, err, errlen))
        return !h->failed && (tile_op(op) || op == OXN_OP_BATCH || op == OXN_OP_NEMO_MXFP4_MOE ||
                              op == OXN_OP_NEMO_GDP) ? -2 : -1;
    struct oxn_cmd c;
    memset(&c, 0, sizeof c);
    c.op = op;
    c.ver = OXN_PROTO_VER;
    for (int i = 0; i < na && i < OXN_NARGS; i++) c.a[i] = a[i];
    int sr = stream_submit_raw(s, &c, 30.0);
    if (sr == -2) { set_err(err, errlen, "stream_submit: queue full or buffer conflict"); return -2; }
    if (sr != 0) return fail(h, err, errlen, "session %d stream_submit op %u failed", session, (unsigned)op);
    return 0;
#else
    (void)h; (void)session; (void)op; (void)a; (void)na;
    set_err(err, errlen, "async stream unsupported on this architecture");
    return -2;
#endif
}

int oxn_host_stream_poll(struct oxn_host *h, int session, struct oxn_rsp *rsp, double *wall_s,
                         char *err, size_t errlen) {
#ifdef __aarch64__
    if (!h) return -1;
    if (session < 0 || session >= h->n) { set_err(err, errlen, "stream_poll: session %d out of range", session); return -1; }
    if (!rsp) { set_err(err, errlen, "stream_poll: null response"); return -1; }
    struct oxn_sess *s = &h->s[session];
    if (!s->inflight) { set_err(err, errlen, "stream_poll: no command in flight"); return -1; }
    const uint32_t op = stream_head(s)->op;
    int pr = stream_poll_raw(s, rsp, wall_s);
    if (pr == 0) return 0;
    if (pr < 0) return fail(h, err, errlen, "session %d stream_poll op %u failed or timed out", session, (unsigned)op);
    int cr = check_rsp(session, op, 0, rsp, err, errlen);
    if (cr == -1) h->failed = 1;
    return cr == 0 ? 1 : cr;
#else
    (void)h; (void)session; (void)rsp; (void)wall_s;
    set_err(err, errlen, "async stream unsupported on this architecture");
    return -1;
#endif
}

int oxn_host_stream_wait(struct oxn_host *h, int session, struct oxn_rsp *rsp, double *wall_s,
                         char *err, size_t errlen) {
#ifdef __aarch64__
    if (!h) return -1;
    if (session < 0 || session >= h->n) { set_err(err, errlen, "stream_wait: session %d out of range", session); return -1; }
    if (!rsp) { set_err(err, errlen, "stream_wait: null response"); return -1; }
    struct oxn_sess *s = &h->s[session];
    if (!s->inflight) { set_err(err, errlen, "stream_wait: no command in flight"); return -1; }
    const uint32_t op = stream_head(s)->op;
    int wr = stream_wait_raw(s, rsp, wall_s, 0.0);
    if (wr < 0) return fail(h, err, errlen, "session %d stream_wait op %u failed or timed out", session, (unsigned)op);
    int cr = check_rsp(session, op, 0, rsp, err, errlen);
    if (cr == -1) h->failed = 1;
    return cr;
#else
    (void)h; (void)session; (void)rsp; (void)wall_s;
    set_err(err, errlen, "async stream unsupported on this architecture");
    return -1;
#endif
}

/* Session si: its handle is opened and its effective domain id known. Session 0 is the default session;
 * sessions 1.. are reserved by name first (as open_session2 in oxn_bench.c). */
static int session_open(struct oxn_host * h, int si, char * err, size_t errlen) {
    struct oxn_sess * s = &h->s[si];
    uint32_t session_id = 0;
    s->dom = CDSP_DOMAIN_ID;
    if (si == 0) {
        remote_rpc_effective_domain_id_t eff;
        memset(&eff, 0, sizeof eff);
        eff.domain_name = (char *) CDSP_DOMAIN_NAME;
        eff.domain_name_len = (uint32_t) strlen(CDSP_DOMAIN_NAME);
        eff.session_id = 0;
        if (h->sctl(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof eff) == AEE_SUCCESS) s->dom = (int) eff.effective_domain_id;
    } else {
        static char names[OXN_HOST_MAX_SESSIONS][16];   /* static: the library may keep the pointer */
        char * name = names[si];
        snprintf(name, sizeof names[si], "oxn%d", si);
        remote_rpc_reserve_new_session_t rs;
        memset(&rs, 0, sizeof rs);
        rs.domain_name = (char *) CDSP_DOMAIN_NAME;
        rs.domain_name_len = (uint32_t) strlen(CDSP_DOMAIN_NAME);
        rs.session_name = name;
        rs.session_name_len = (uint32_t) strlen(name);
        const int rrc = h->sctl(FASTRPC_RESERVE_NEW_SESSION, &rs, sizeof rs);
        if (rrc) { set_err(err, errlen, "session %d: FASTRPC_RESERVE_NEW_SESSION 0x%x", si, (unsigned) rrc); return -9; }
        s->dom = (int) rs.effective_domain_id;
        session_id = rs.session_id;
    }

    struct remote_rpc_control_unsigned_module u;
    u.domain = s->dom;
    u.enable = 1;
    const int err_rc = h->sctl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u);
    if (err_rc) { set_err(err, errlen, "session %d: DSPRPC_CONTROL_UNSIGNED_MODULE 0x%x", si, (unsigned) err_rc); return -4; }

    char uri[512];
    remote_rpc_get_uri_t gu;
    memset(&gu, 0, sizeof gu);
    gu.domain_name = (char *) CDSP_DOMAIN_NAME;
    gu.domain_name_len = (uint32_t) strlen(CDSP_DOMAIN_NAME);
    gu.session_id = session_id;
    gu.module_uri = (char *) OXN_MODULE_URI;
    gu.module_uri_len = (uint32_t) strlen(OXN_MODULE_URI);
    gu.uri = uri;
    gu.uri_len = sizeof uri;
    if (h->sctl(FASTRPC_GET_URI, &gu, sizeof gu) != AEE_SUCCESS) {
        /* the default session may fall back to the plain URI; a reserved session must not (it would open session 0) */
        if (si != 0) { set_err(err, errlen, "session %d: FASTRPC_GET_URI failed", si); return -9; }
        snprintf(uri, sizeof uri, "%s%s", OXN_MODULE_URI, CDSP_DOMAIN);
    }

    remote_handle64 hv = 0;
    const int orc = h->open_(uri, &hv);
    if (orc) { set_err(err, errlen, "session %d: remote_handle64_open(%s) 0x%x: skel load failed", si, uri, (unsigned) orc); return -5; }
    s->handle = hv;
    s->handle_open = 1;
    return 0;
}

/* Parse OXN_POLL_MODE: default ON (10000 us, the FastRPC RPC_POLL_QOS max);
 * "0"/"off"/"false" disables; a positive integer > 1 sets latency in us (clamped to 10000). */
static uint32_t poll_mode_latency_us(void) {
    const char * env = getenv("OXN_POLL_MODE");
    if (!env || !*env) return 10000u;
    if (strcmp(env, "0") == 0 || strcasecmp(env, "off") == 0 || strcasecmp(env, "false") == 0)
        return 0u;
    if (strcmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "true") == 0)
        return 10000u;
    char * end = NULL;
    unsigned long v = strtoul(env, &end, 10);
    if (end == env || *end != '\0') return 10000u;
    if (v == 0) return 0u;
    return v > 10000ul ? 10000u : (uint32_t) v;
}

static void set_session_poll(struct oxn_host *h, int si, uint32_t us) {
    struct oxn_sess *s = &h->s[si];
    if (!h->hctl || s->poll_mode == (us != 0)) return;
    struct remote_rpc_control_latency lat;
    memset(&lat, 0, sizeof lat);
    lat.enable = us ? RPC_POLL_QOS : RPC_DISABLE_QOS;
    lat.latency = us;
    if (h->hctl(s->handle, DSPRPC_CONTROL_LATENCY, &lat, (uint32_t)sizeof lat) == AEE_SUCCESS)
        s->poll_mode = us != 0;
}

/* ECHO and START of session si. START: VTCM and HMX as before; the resource mode is HOLD for one session and
 * PEROP for several. After START, enable FastRPC poll mode (RPC_POLL_QOS / FASTRPC_POLL_MODE) unless
 * disabled via OXN_POLL_MODE=0; unsupported kernels/libraries are silently ignored. */
static int session_start(struct oxn_host * h, int si, int n_sessions, char * err, size_t errlen) {
    struct oxn_rsp r;
    const uint32_t a0[1] = { 7 };
    if (raw_cmd(h, si, OXN_OP_ECHO, a0, 1, &r, NULL, err, errlen, 1)) return -6;
    if (r.v[0] != 7) { set_err(err, errlen, "session %d: ECHO round trip: wrong seq %u", si, (unsigned) r.v[0]); return -6; }
    const uint32_t mode = n_sessions > 1 ? (uint32_t) OXN_RES_PEROP : (uint32_t) OXN_RES_HOLD;
    const uint32_t sa[3] = { OXN_PWR_HIGH, 0, mode };
    if (raw_cmd(h, si, OXN_OP_START, sa, 3, &r, NULL, err, errlen, 1)) return -7;
    h->s[si].vtcm = r.v[0];
    h->s[si].caps = r.v[6];
    h->s[si].caps2 = r.v[7];
    if (r.v[1] != 1) {
        set_err(err, errlen, "session %d: START reports HMX %u (need 1)", si, (unsigned) r.v[1]);
        return -8;
    }
#ifdef __aarch64__
    const char *door = getenv("OXN_DOORBELL");
    if (r.v[6] & OXN_CAP_STREAM) {
        struct oxn_sess *s = &h->s[si];
        s->auto_stream = !door || !strcmp(door, "auto");
        if (door && !strcmp(door, "on")) {
            if (stream_open(h, s)) return fail(h, err, errlen, "doorbell mapping failed");
            s->stream_enabled = 1;
        }
    }
#endif
    set_session_poll(h, si, poll_mode_latency_us());
    return 0;
}

static void oxn_host_atexit(void) {
    struct oxn_host *h = g_host;
    if (h && !h->closing) oxn_host_close(h);
}

int oxn_host_open(struct oxn_host ** out, int n_sessions, char * err, size_t errlen) {
    if (!out) return -1;
    *out = NULL;
    if (n_sessions < 1 || n_sessions > OXN_HOST_MAX_SESSIONS) {
        set_err(err, errlen, "n_sessions %d: must be 1..%d", n_sessions, OXN_HOST_MAX_SESSIONS);
        return -1;
    }
    const char * att = getenv("OXN_ATTENDED");
    if (!att || strcmp(att, "1") != 0) {
        set_err(err, errlen, "device run refused: OXN_ATTENDED=1 not set (attended tickets only)");
        return -2;
    }
    struct oxn_host * h = calloc(1, sizeof *h);
    if (!h) { set_err(err, errlen, "out of memory"); return -1; }

    atomic_init(&h->failed, 0);
    struct oxn_host *expected = NULL;
    if (!atomic_compare_exchange_strong(&g_host, &expected, h)) {
        free(h);
        set_err(err, errlen, "FastRPC session already open or poisoned after incomplete shutdown");
        return -2;
    }
    int rc = load_lib(h, err, errlen);
    for (int si = 0; !rc && si < n_sessions; si++) {
        h->n = si + 1;   /* counted before the attempt, so a partial session is torn down by oxn_host_close */
        rc = session_open(h, si, err, errlen);
        if (!rc) rc = session_start(h, si, n_sessions, err, errlen);
    }
    if (!rc && !g_atexit_set) {
        if (atexit(oxn_host_atexit)) { set_err(err, errlen, "atexit registration failed"); rc = -10; }
        else g_atexit_set = 1;
    }
    if (rc) {
        oxn_host_close(h);
        return rc;
    }
    *out = h;
    return 0;
}

uint64_t oxn_host_invoke_count(const struct oxn_host * h) { return h ? __atomic_load_n(&h->invoke_count, __ATOMIC_RELAXED) : 0; }

int oxn_host_sessions(const struct oxn_host * h) { return h ? h->n : 0; }

uint32_t oxn_host_vtcm_bytes(const struct oxn_host * h) { return h ? h->s[0].vtcm : 0; }

int oxn_host_failed(const struct oxn_host * h) { return h ? h->failed : 1; }

/* Mapping charge differs from CPU ownership: one CPU buffer can be imported
 * into more than one PD. Include partially detached mappings conservatively. */
size_t oxn_host_window_bytes(const struct oxn_host*h,int session){
    if(!h||session<0||session>=h->n)return SIZE_MAX;
    const struct oxn_sess*s=&h->s[session];size_t used=s->ring ? OXN_RING_BYTES : 0;
    for(uint32_t i=0;i<s->nbuf;i++){const struct oxn_buf*b=&s->bufs[i];
        if(b->p&&(b->host_mapped||b->pending||b->dsp_mapped)){if(b->bytes>SIZE_MAX-used)return SIZE_MAX;used+=b->bytes;}}
    return used;
}
int oxn_host_set_window_limit(struct oxn_host*h,size_t bytes,char*err,size_t errlen){
    if(!h||h->failed||!bytes||bytes%OXN_HOST_PAGE||bytes>OXN_HOST_WINDOW_MAX){set_err(err,errlen,"window limit invalid (4KiB..3.5GiB)");return -1;}
    for(int si=0;si<h->n;si++)if(oxn_host_window_bytes(h,si)>bytes){set_err(err,errlen,"window limit below existing mappings");return -1;}
    h->window_limit=bytes;return 0;
}
int oxn_host_window_admit(const struct oxn_host*h,int session,size_t bytes,char*err,size_t errlen){
    const size_t used=oxn_host_window_bytes(h,session);
    if(used==SIZE_MAX||h->failed){set_err(err,errlen,"window admission: invalid/failed session");return -1;}
    if(h->window_limit&&(used>h->window_limit||bytes>h->window_limit-used)){
        set_err(err,errlen,"window admission: %zu mapped + %zu requested > %zu limit",used,bytes,h->window_limit);return -1;}
    return 0;
}

/* A mapped command buffer allocated early already satisfies the reservation. */
static int reserved_for_commands(const struct oxn_sess *s, uint32_t slot) {
    if (slot != OXN_DATA_SLOTS) return 0;
    for (uint32_t i = 0; i < slot; ++i)
        if (s->bufs[i].command_store && s->bufs[i].dsp_mapped) return 0;
    return 1;
}

static int alloc_map(int commands, struct oxn_host * h, int session, size_t bytes, uint32_t * slot, void ** ptr, char * err, size_t errlen) {
    if (!h) return -1;
    if (session < 0 || session >= h->n) { set_err(err, errlen, "alloc_map: session %d out of range", session); return -1; }
    if (h->failed) { set_err(err, errlen, "session failed earlier: no device call"); return -1; }
    if (!slot || !ptr) return fail(NULL, err, errlen, "alloc_map: null output");
    if (bytes == 0 || bytes % OXN_HOST_PAGE || bytes > OXN_HOST_MAX_BYTES)
        return fail(NULL, err, errlen, "alloc_map: bytes %zu must be a non-zero multiple of 4096 and <= 512 MiB", bytes);
    if (oxn_host_window_admit(h,session,bytes,err,errlen)) return -1;
    struct oxn_sess * s = &h->s[session];
    if (s->inflight) return fail(NULL, err, errlen, "alloc_map: stream command still in flight");
    if (!commands && reserved_for_commands(s, s->nbuf))
        return fail(NULL, err, errlen, "alloc_map: reserved command slot");
    if (s->nbuf >= OXN_MAX_SLOTS) return fail(NULL, err, errlen, "alloc_map: session %d: all %d slots in use", session, OXN_MAX_SLOTS);

    const uint32_t sl = s->nbuf;
    struct oxn_buf * b = &s->bufs[sl];
    memset(b, 0, sizeof *b);
    b->bytes = bytes;
    b->command_store = commands;
    b->p = h->alloc(RPCMEM_HEAP_ID_SYSTEM_, RPCMEM_DEFAULT_FLAGS_, (int) bytes);
    if (!b->p) {
        memset(b, 0, sizeof *b);
        set_err(err, errlen, "rpcmem_alloc %zu bytes failed", bytes);
        return -1;
    }
    b->fd = h->to_fd(b->p);
    if (b->fd < 0) {
        int fd = b->fd;
        h->free_(b->p);
        memset(b, 0, sizeof *b);
        set_err(err, errlen, "rpcmem_to_fd %zu bytes: %d", bytes, fd);
        return -1;
    }

    const int merr = h->mmap_(s->dom, b->fd, b->p, 0, bytes, FASTRPC_MAP_FD_DELAYED);
    if (merr) {
        int fd = b->fd;
        h->free_(b->p);
        memset(b, 0, sizeof *b);
        set_err(err, errlen, "fastrpc_mmap fd %d %zu bytes: 0x%x", fd, bytes, (unsigned) merr);
        return -1;
    }
    b->host_mapped = 1;

    struct oxn_rsp r;
    const uint32_t a[3] = { (uint32_t) b->fd, (uint32_t) bytes, sl };
    /* Publish ownership before dispatch. A missing reply cannot prove
     * the remote mapping did not complete. Quarantine until teardown. */
    s->nbuf++;
    b->pending = 1;
    if (checked_cmd(h, session, OXN_OP_MMAP, a, 3, &r, NULL, err, errlen)) return -1;
    b->pending = 0;
    b->dsp_mapped = 1;
    /* Zero after mappings succeed and clean+invalidate CPU cache lines so a
     * later post-DMA dc civac on a cached output buffer can never write stale
     * dirty zeros back over device output. */
    memset(b->p, 0, bytes);
#ifdef __aarch64__
    cache_range(b->p, bytes, 1);
#endif
    s->sv[sl].bytes = (uint32_t) bytes;
    *slot = sl;
    *ptr = b->p;
    return 0;
}

int oxn_host_alloc_map(struct oxn_host * h, int session, size_t bytes, uint32_t * slot, void ** ptr, char * err, size_t errlen) {
    return alloc_map(0, h, session, bytes, slot, ptr, err, errlen);
}

int oxn_host_alloc_commands(struct oxn_host * h, int session, size_t bytes, uint32_t * slot, void ** ptr, char * err, size_t errlen) {
    return alloc_map(1, h, session, bytes, slot, ptr, err, errlen);
}

/* Window-latency probe: preserve host allocation/CPU pointers across map cycles.
 * Mapping and transport failures remain sticky; normal teardown still owns every allocation. */
int oxn_host_unmap_keep(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen) {
    if (!h || session < 0 || session >= h->n) { set_err(err, errlen, "unmap: invalid session"); return -1; }
    if (h->failed) { set_err(err, errlen, "session failed earlier"); return -1; }
    struct oxn_sess * s = &h->s[session];
    if (s->inflight) return fail(NULL, err, errlen, "unmap: stream command still in flight");
    if (slot >= s->nbuf) return fail(NULL, err, errlen, "unmap: invalid slot %u", slot);
    struct oxn_buf * b = &s->bufs[slot];
    if (b->borrowed_readonly) return fail(NULL, err, errlen, "unmap: use release_weight for borrowed slots");
    if (!b->p || !b->host_mapped || !b->dsp_mapped) return fail(NULL, err, errlen, "unmap: slot %u is not mapped", slot);
    struct oxn_rsp rsp;
    if (checked_cmd(h, session, OXN_OP_MUNMAP, &slot, 1, &rsp, NULL, err, errlen)) return -1;
    b->dsp_mapped = 0;
    s->sv[slot].bytes = 0;
    const int rc = h->munmap_(s->dom, b->fd, b->p, b->bytes);
    if (rc) return fail(h, err, errlen, "fastrpc_munmap slot %u: 0x%x", slot, (unsigned) rc);
    b->host_mapped = 0;
    return 0;
}

int oxn_host_remap(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen) {
    if (!h || session < 0 || session >= h->n) { set_err(err, errlen, "remap: invalid session"); return -1; }
    if (h->failed) { set_err(err, errlen, "session failed earlier"); return -1; }
    struct oxn_sess * s = &h->s[session];
    if (s->inflight) return fail(NULL, err, errlen, "remap: stream command still in flight");
    if (slot >= s->nbuf) return fail(NULL, err, errlen, "remap: invalid slot %u", slot);
    struct oxn_buf * b = &s->bufs[slot];
    if (b->borrowed_readonly) return fail(NULL, err, errlen, "remap: borrowed slot is not an owned allocation");
    if (!b->p || b->host_mapped || b->dsp_mapped) return fail(NULL, err, errlen, "remap: slot %u is not unmapped", slot);
    if (oxn_host_window_admit(h,session,b->bytes,err,errlen)) return -1;
    const int rc = h->mmap_(s->dom, b->fd, b->p, 0, b->bytes, FASTRPC_MAP_FD_DELAYED);
    if (rc) return fail(h, err, errlen, "fastrpc_mmap existing slot %u: 0x%x", slot, (unsigned) rc);
    b->host_mapped = 1;
#ifdef __aarch64__
    cache_range(b->p, b->bytes, 1);
#endif
    struct oxn_rsp rsp;
    const uint32_t a[3] = { (uint32_t) b->fd, (uint32_t) b->bytes, slot };
    b->pending = 1;
    if (checked_cmd(h, session, OXN_OP_MMAP, a, 3, &rsp, NULL, err, errlen)) return -1;
    b->pending = 0;
    b->dsp_mapped = 1;
    s->sv[slot].bytes = (uint32_t) b->bytes;
    return 0;
}

int oxn_host_empty(struct oxn_host *h) {
    if (!h || h->failed || h->n < 1) return -1;
#ifdef __aarch64__
    if ((h->s[0].running || h->s[0].inflight) && stream_stop(&h->s[0])) { h->failed = 1; return -1; }
#endif
    __atomic_fetch_add(&h->invoke_count, 1, __ATOMIC_RELAXED);
    int rc = h->invoke(h->s[0].handle, OXN_SC_EMPTY, NULL);
    if (rc) h->failed = 1;
    return rc;
}

int oxn_host_cmd(struct oxn_host * h, int session, uint32_t op, const uint32_t * a, int na, struct oxn_rsp * rsp,
                 double * wall_s, char * err, size_t errlen) {
    if (!h) return -1;
    if (session < 0 || session >= h->n) { set_err(err, errlen, "cmd: session %d out of range", session); return -1; }
    if (!rsp) return fail(NULL, err, errlen, "cmd: null response");
    int rc = checked_cmd(h, session, op, a, na, rsp, wall_s, err, errlen);
    if (!rc && (op == OXN_OP_POWER || (op == OXN_OP_POWER_PROFILE && rsp->v[0] == 0)) && a && na == 1)
        set_session_poll(h, session, a[0] == OXN_PWR_NONE ? 0 : poll_mode_latency_us());
    return rc;
}

int oxn_host_set_resmode(struct oxn_host * h, int session, uint32_t mode, char * err, size_t errlen) {
    if (!h) return -1;
    if (session < 0 || session >= h->n) {
        set_err(err, errlen, "set_resmode: session %d out of range", session);
        return -1;
    }
    if (mode != (uint32_t) OXN_RES_HOLD && mode != (uint32_t) OXN_RES_PEROP) {
        set_err(err, errlen, "set_resmode: invalid mode %u", (unsigned) mode);
        return -1;
    }
    struct oxn_rsp rsp;
    return checked_cmd(h, session, OXN_OP_RESMODE, &mode, 1, &rsp, NULL, err, errlen);
}

int oxn_host_free_last(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen) {
    if (!h || session < 0 || session >= h->n) { set_err(err, errlen, "free_last: invalid session"); return -1; }
    if (h->failed) { set_err(err, errlen, "session failed earlier"); return -1; }
    struct oxn_sess * s = &h->s[session];
    if (s->inflight) { set_err(err, errlen, "free_last: stream command still in flight"); return -1; }
    if (s->nbuf == 0 || slot != s->nbuf - 1) {
        set_err(err, errlen, "free_last: slot %u is not top slot", (unsigned) slot);
        return -1;
    }
    struct oxn_buf * b = &s->bufs[slot];
    if (!b->p || b->borrowed_readonly) {
        set_err(err, errlen, "free_last: slot %u is not an owned allocation", (unsigned) slot);
        return -1;
    }
    if (b->dsp_mapped) {
        struct oxn_rsp rsp;
        if (checked_cmd(h, session, OXN_OP_MUNMAP, &slot, 1, &rsp, NULL, err, errlen)) return -1;
        b->dsp_mapped = 0;
        s->sv[slot].bytes = 0;
    }
    if (b->host_mapped) {
        const int rc = h->munmap_(s->dom, b->fd, b->p, b->bytes);
        if (rc) return fail(h, err, errlen, "free_last fastrpc_munmap slot %u: 0x%x", (unsigned) slot, (unsigned) rc);
        b->host_mapped = 0;
    }
    h->free_(b->p);
    memset(b, 0, sizeof *b);
    s->nbuf--;
    return 0;
}

static void *close_worker(void *arg) {
    struct oxn_host *h = arg;
    if (h->close_held >= 0 && !h->failed)
        oxn_host_set_resmode(h, h->close_held, OXN_RES_PEROP, NULL, 0);
    if (h->close_imports && oxn_host_drain_weights(h, NULL, 0))
        h->detach_error = 1;
    for (int si = h->n - 1; si >= 0; si--) {
        struct oxn_sess * s = &h->s[si];
#ifdef __aarch64__
        /* A live invoke or in-flight op can still access the ring and every mapping. */
        if ((s->running || s->inflight) && stream_stop(s) && (s->running || s->inflight)) return NULL;
#endif
        for (int i = (int) s->nbuf - 1; i >= 0; i--) {
            struct oxn_buf * b = &s->bufs[i];
            if ((b->pending || b->dsp_mapped) && s->handle_open) {
                struct oxn_rsp r;
                const uint32_t a = (uint32_t) i;
                if (!raw_cmd(h, si, OXN_OP_MUNMAP, &a, 1, &r, NULL, NULL, 0, 1))
                    b->pending = b->dsp_mapped = 0;
            }
            if (b->host_mapped && !h->munmap_(s->dom, b->fd, b->p, b->bytes))
                b->host_mapped = 0;
        }
#ifdef __aarch64__
        if (s->ring) h->munmap_(s->dom, s->ring_fd, s->ring, OXN_RING_BYTES);
#endif
        if (s->handle_open) {
            struct oxn_rsp r;
            raw_cmd(h, si, OXN_OP_STOP, NULL, 0, &r, NULL, NULL, 0, 0);
            if (!h->close_(s->handle)) s->handle_open = 0;
        }
        /* Do not lose the owner on double failure. Keep the poisoned
         * session and its outstanding allocations until process exit. */
        for (uint32_t i = 0; i < s->nbuf; i++) {
            struct oxn_buf * b = &s->bufs[i];
            if (s->handle_open && (b->host_mapped || b->pending || b->dsp_mapped)) continue;
            if (b->p && !b->borrowed_readonly) h->free_(b->p);
            b->p = NULL;
        }
#ifdef __aarch64__
        if (!s->handle_open && s->ring) { h->free_(s->ring); s->ring = NULL; }
#endif
    }
    return NULL;
}

/* The whole driver sequence, including synchronous STOP, unmap and remote
 * close, runs under one deadline. No pointers into the caller's stack escape. */
int oxn_host_close_device(struct oxn_host *h, int held, int imports) {
    if (!h) return 0;
    if (h != g_host || h->closing) return -1;
    h->closing = 1;
    h->close_held = held;
    h->close_imports = imports;
    pthread_t thread;
    if (pthread_create(&thread, NULL, close_worker, h)) {
        h->failed = 1;
        h->closing = 0;
        return -1;
    }
    if (bounded_join(thread, OXN_CLOSE_SECONDS)) {
        pthread_detach(thread);
        return -2; /* No further access to worker-owned fields. */
    }
    for (int i = 0; i < h->n; i++) {
        if (h->s[i].handle_open || h->s[i].running || h->s[i].inflight) {
            h->failed = 1;
            h->closing = 0; /* explicit retry or atexit can recover */
            return -1;
        }
    }
    const int status = h->detach_error ? -3 : 0;
    if (h->lib) dlclose(h->lib);
    g_host = NULL;
    free(h);
    return status;
}

int oxn_host_close(struct oxn_host *h) {
    return oxn_host_close_device(h, -1, 0);
}

/* Independent CPU allocation pool. No remote session, DSP map, or power call.
 * Runtime code stays mapped after dlclose (NODELETE): library worker teardown is
 * not coupled to the lifetime of CPU weights. C refs also protect early close. */
struct oxn_memory_pool {
    void *lib; rpcmem_alloc_fn alloc; rpcmem_free_fn free_; rpcmem_to_fd_fn to_fd;
    size_t refs;
};
struct oxn_memory { struct oxn_memory_pool *pool; void *p; int fd; size_t bytes; };
static void memory_pool_release(struct oxn_memory_pool *p){
    if(p && --p->refs==0){if(p->lib)dlclose(p->lib);free(p);}
}
int oxn_memory_pool_open(struct oxn_memory_pool **out,char *err,size_t errlen){
    if(!out)return -1;
    *out=NULL;char path[PATH_MAX];const char *name=getenv("FASTRPC_LIB");
    if(!name||!realpath(name,path)){set_err(err,errlen,"FASTRPC_LIB unset or missing");return -1;}
    struct oxn_memory_pool*p=calloc(1,sizeof(*p));if(!p){set_err(err,errlen,"memory pool allocation failed");return -1;}
    p->refs=1;p->lib=dlopen(path,RTLD_NOW|RTLD_LOCAL|RTLD_NODELETE);
    if(p->lib){*(void**)&p->alloc=dlsym(p->lib,"rpcmem_alloc");*(void**)&p->free_=dlsym(p->lib,"rpcmem_free");*(void**)&p->to_fd=dlsym(p->lib,"rpcmem_to_fd");}
    if(!p->lib||!p->alloc||!p->free_||!p->to_fd){set_err(err,errlen,"memory runtime load/symbol failure");memory_pool_release(p);return -1;}
    *out=p;return 0;
}
void oxn_memory_pool_close(struct oxn_memory_pool*p){memory_pool_release(p);}
int oxn_memory_alloc(struct oxn_memory_pool*p,size_t bytes,struct oxn_memory**out,void**ptr,int*fd,char*err,size_t errlen){
    if(!out||!ptr||!fd)return -1;
    *out=NULL;*ptr=NULL;*fd=-1;
    if(!p||!bytes||bytes%OXN_HOST_PAGE||bytes>OXN_HOST_MAX_BYTES||p->refs==SIZE_MAX){set_err(err,errlen,"invalid CPU shared allocation size");return -1;}
    struct oxn_memory*m=calloc(1,sizeof(*m));if(!m){set_err(err,errlen,"memory metadata allocation failed");return -1;}
    m->p=p->alloc(RPCMEM_HEAP_ID_SYSTEM_,RPCMEM_DEFAULT_FLAGS_,(int)bytes);
    if(!m->p){free(m);set_err(err,errlen,"CPU shared allocation failed");return -1;}
    m->fd=p->to_fd(m->p);
    if(m->fd<0){p->free_(m->p);free(m);set_err(err,errlen,"CPU allocation has no shared fd");return -1;}
    memset(m->p,0,bytes);
#ifdef __aarch64__
    cache_range(m->p, bytes, 1);
#endif
    m->pool=p;m->bytes=bytes;p->refs++;
    *out=m;*ptr=m->p;*fd=m->fd;return 0;
}
void oxn_memory_free(struct oxn_memory*m){if(m){struct oxn_memory_pool*p=m->pool;p->free_(m->p);free(m);memory_pool_release(p);}}

/* A borrowed CPU allocation is imported read-only and never freed by the DSP
 * owner. Caller must retain that CPU allocation until confirmed detach. */
int oxn_host_import_weight(struct oxn_host*h,int session,int fd,void*ptr,size_t bytes,uint32_t*slot,char*err,size_t errlen){
    if(slot)*slot=UINT32_MAX;
    if(!h||session<0||session>=h->n||!slot){set_err(err,errlen,"import: invalid session/output");return -1;}
    if(h->failed){set_err(err,errlen,"session failed earlier");return -1;}
    if(fd<0||!ptr||(uintptr_t)ptr%OXN_HOST_PAGE||!bytes||bytes%OXN_HOST_PAGE||bytes>OXN_HOST_MAX_BYTES){set_err(err,errlen,"import: invalid CPU buffer");return -1;}
    if(oxn_host_window_admit(h,session,bytes,err,errlen))return -1;
    struct oxn_sess*s=&h->s[session];uint32_t sl=0;
    if (s->inflight) { set_err(err, errlen, "import: stream command still in flight"); return -1; }
    for(uint32_t i=0;i<s->nbuf;i++)if(s->bufs[i].p==ptr&&s->bufs[i].fd==fd){set_err(err,errlen,"import: CPU buffer already belongs to this session");return -1;}
    while(sl<s->nbuf&&s->bufs[sl].p)sl++;
    if (reserved_for_commands(s, sl))
        return fail(NULL, err, errlen, "import: reserved command slot");
    if(sl>=OXN_MAX_SLOTS){set_err(err,errlen,"import: no free slot");return -1;}
    if(sl==s->nbuf)s->nbuf++;
    struct oxn_buf*b=&s->bufs[sl];memset(b,0,sizeof(*b));
    b->p=ptr;b->fd=fd;b->bytes=bytes;b->borrowed_readonly=1;*slot=sl;
    int rc=h->mmap_(s->dom,fd,ptr,0,bytes,FASTRPC_MAP_FD_DELAYED);
    if(rc)return fail(h,err,errlen,"import fastrpc_mmap: 0x%x",(unsigned)rc);
    b->host_mapped=1;
#ifdef __aarch64__
    cache_range(ptr, bytes, 0);
#endif
    struct oxn_rsp rsp;const uint32_t a[3]={(uint32_t)fd,(uint32_t)bytes,sl};
    b->pending=1;
    if(checked_cmd(h,session,OXN_OP_MMAP,a,3,&rsp,NULL,err,errlen))return -1;
    b->pending=0;
    b->dsp_mapped=1;s->sv[sl].bytes=(uint32_t)bytes;return 0;
}
int oxn_host_release_weight(struct oxn_host*h,int session,uint32_t slot,char*err,size_t errlen){
    if(!h||session<0||session>=h->n){set_err(err,errlen,"release: invalid session");return -1;}
    if(h->failed){set_err(err,errlen,"session failed earlier");return -1;}
    struct oxn_sess*s=&h->s[session];
    if (s->inflight) { set_err(err, errlen, "release: stream command still in flight"); return -1; }
    if(slot>=s->nbuf){set_err(err,errlen,"release: invalid slot");return -1;}
    struct oxn_buf*b=&s->bufs[slot];
    if(!b->p||!b->borrowed_readonly||!b->host_mapped||!b->dsp_mapped){set_err(err,errlen,"release: not a fully mapped borrowed slot");return -1;}
    struct oxn_rsp rsp;if(checked_cmd(h,session,OXN_OP_MUNMAP,&slot,1,&rsp,NULL,err,errlen))return -1;
    b->dsp_mapped=0;s->sv[slot].bytes=0;
    int rc=h->munmap_(s->dom,b->fd,b->p,b->bytes);
    if(rc)return fail(h,err,errlen,"release fastrpc_munmap: 0x%x",(unsigned)rc);
    memset(b,0,sizeof(*b));return 0;
}
int oxn_host_drain_weights(struct oxn_host*h,char*err,size_t errlen){
    if(!h)return -1;
    if(h->failed){set_err(err,errlen,"failed session: imported ownership remains uncertain");return -1;}
    for(int si=0;si<h->n;si++)for(uint32_t slot=0;slot<h->s[si].nbuf;slot++)
        if(h->s[si].bufs[slot].p&&h->s[si].bufs[slot].borrowed_readonly)
            if(oxn_host_release_weight(h,si,slot,err,errlen))return -1;
    return 0;
}

/* Pure host oracle for bounded pricing samples; opens no device. Native packed
 * weights -> f32, activation tiles -> fp16, accumulation in f64. */
int oxn_native_reference_sample(const uint8_t*w,size_t nw,const uint16_t*x,size_t nx,
 uint32_t kind,uint32_t T,uint32_t K,uint32_t O,uint32_t E,uint32_t e,uint32_t m,uint32_t n,double*out){
 if(!w||!x||!out||(kind!=3&&kind!=4)||(T!=32&&T!=128)||!K||K>8192||K%512||!O||O>8192||O%32||!E||E>256||e>=E||m>=T||n>=O)return -1;
 const size_t nb=oxn_native_bytes(kind,K,O,E);
 if(!nb||nw<nb||nx<(size_t)E*T*K)return -1;
 const size_t bs=oxn_native_block_bytes(kind);double sum=0;
 for(uint32_t k=0;k<K;k++){
  const uint8_t*b=w+(((size_t)e*(O/8)+n/8)*(K/256)+k/256)*bs;
  sum+=(double)oxn_native_value(b,kind,n%8,k%256)*(double)oxn_h2f(oxn_act_get(x+(size_t)e*T*K,K,m,k));
 }
 *out=sum;return 0;
}

int oxn_host_cap_info(struct oxn_host *h, int session, struct oxn_cap_info *info,
                      char *err, size_t errlen) {
    if (!info) return -1;
    struct oxn_cap_info out = {0};
    for (uint32_t page = 0; page < 2; ++page) {
        struct oxn_rsp r = {0};
        uint32_t args[] = {1, page};
        if (oxn_host_cmd(h, session, OXN_OP_CAP_INFO, args, 2, &r, NULL, err, errlen)) {
            if (page || h->failed || r.status != OXN_E_BAD_OP ||
                oxn_host_cmd(h, session, OXN_OP_INFO, NULL, 0, &r, NULL, err, errlen))
                return -1;
            out.struct_bytes = sizeof(out);
            out.cap_words[0] = r.v[4];
            out.vtcm_bytes = r.v[0];
            out.max_slots = OXN_MAX_SLOTS;
            out.reserved_cmd_slots = 1;
            *info = out;
            return 0;
        }
        memcpy((uint8_t *)&out + page*32, r.v, 32);
    }
    if (out.abi_version != 1 || out.struct_bytes != sizeof(out) || !(out.cap_words[1] & OXN_CAP2_CAP_INFO))
        return fail(NULL, err, errlen, "invalid CAP_INFO response");
    *info = out;
    return 0;
}
