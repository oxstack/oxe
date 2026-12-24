/* SPDX-License-Identifier: MIT
 * oxn_host: reusable host session for the oxn skel (NPU-1), extracted from oxn_bench.c.
 *
 * No printing to stdout or stderr: every error text goes into the caller's buffer.
 * One oxn_host object per process (a static pointer refuses a second open while one is live). It holds
 * 1..8 FastRPC sessions (user PDs on the same DSP). Session 0 is the default session; sessions 1.. are
 * reserved by name ("oxn1", "oxn2", ...). Each session has its own handle, effective domain id, buffer
 * list (slots count from 0 per session) and VTCM size. A fatal failure on any session is sticky for the whole object.
 * Not thread-safe: one thread at a time.
 *
 * The device path is attended only: oxn_host_open() refuses (-2) unless OXN_ATTENDED=1.
 * libcdsprpc is dlopen()ed from $FASTRPC_LIB. remote.h / AEEStdErr.h come from the
 * open-source qualcomm/fastrpc inc/ dir (compile with -I <that dir>).
 */
#ifndef OXN_HOST_H
#define OXN_HOST_H

#include <stddef.h>
#include <stdint.h>

struct oxn_host;   /* opaque */
struct oxn_rsp;    /* defined in common/oxn_proto.h */

#define OXN_HOST_MAX_SESSIONS 8
/* W2b opt-in bound, below the measured per-PD ceiling. Legacy ladder default
 * remains unlimited. Counts all live driver/DSP windows, not CPU-owned bytes. */
#define OXN_HOST_WINDOW_MAX ((size_t)3584u*1024u*1024u)
size_t oxn_host_window_bytes(const struct oxn_host*h,int session);
int oxn_host_set_window_limit(struct oxn_host*h,size_t bytes,char*err,size_t errlen);
int oxn_host_window_admit(const struct oxn_host*h,int session,size_t bytes,char*err,size_t errlen);


/* Opens libcdsprpc from $FASTRPC_LIB (dlopen), then for each session: (session 1.. only: reserve the named
 * session), enable unsigned PD, open the skel, ECHO check, START. n_sessions 1..OXN_HOST_MAX_SESSIONS.
 * Refuses unless getenv("OXN_ATTENDED") is "1".
 * n_sessions == 1: START with resource mode OXN_RES_HOLD (as before).
 * n_sessions > 1: every session is started with OXN_RES_PEROP, so the sessions take turns on the HMX unit.
 * Order: session 0 fully (open, ECHO, START), then each further session in turn.
 * Returns 0 on success (*out set), else:
 *   -1 out of memory / bad arguments (n_sessions out of range), -2 refused (OXN_ATTENDED != 1 or an object is
 *   already live), -3 FASTRPC_LIB unset/missing or libcdsprpc symbols missing, -4 unsigned PD enable failed,
 *   -5 skel open failed, -6 ECHO failed, -7 START failed, -8 START reports no HMX,
 *   -9 session reserve or session URI failed (session 1..), -10 atexit() registration failed.
 * On failure *out is NULL and everything set up so far (every session) has been torn down. */
int      oxn_host_open(struct oxn_host ** out, int n_sessions, char * err, size_t errlen);
/* All raw CMD attempts on this handle, including diagnostics and setup. */
int oxn_host_empty(struct oxn_host *h);
uint64_t oxn_host_invoke_count(const struct oxn_host * h);
/* Number of sessions of the object (0 for NULL). */
int      oxn_host_sessions(const struct oxn_host * h);
/* VTCM bytes of session 0. */
uint32_t oxn_host_vtcm_bytes(const struct oxn_host * h);
/* rpcmem alloc + memset 0 + fastrpc_mmap + OXN_OP_MMAP into the next free slot of `session`. bytes must be > 0, a
 * multiple of 4096 and <= 512 MiB. Local argument errors leave the session usable. */
int      oxn_host_alloc_map(struct oxn_host * h, int session, size_t bytes, uint32_t * slot, void ** ptr, char * err,
                            size_t errlen);
/* Explicit command storage may consume the final slot. */
int      oxn_host_alloc_commands(struct oxn_host * h, int session, size_t bytes, uint32_t * slot, void ** ptr, char * err,
                            size_t errlen);
struct oxn_cap_info;
int oxn_host_cap_info(struct oxn_host *h, int session, struct oxn_cap_info *info,
                      char *err, size_t errlen);

/* One command on `session`. Sticky kill switch: after a transport, session or execution failure (any session) every later call
 * returns -1 without touching the device (except oxn_host_close). On error err gets: op, rc, status hex, detail hex,
 * oxn_strerror text. Before every OXN_OP_GEMM the library runs oxn_gemm_check() locally against that session's slot
 * table (na must be >= OXN_GEMM_NARGS). Local validation and confirmed pre-execution argument rejections
 * leave the session usable. wall_s may be NULL.
 * Returns 0 on success, -1 on failure. */
int      oxn_host_cmd(struct oxn_host * h, int session, uint32_t op, const uint32_t * a, int na, struct oxn_rsp * rsp,
                      double * wall_s, char * err, size_t errlen);
/* Switch VTCM+HMX resource holding mode on `session` via OXN_OP_RESMODE (op 10):
 * mode = OXN_RES_HOLD (0) acquires cached VTCM+HMX and holds across ops;
 * mode = OXN_RES_PEROP (1) releases cached VTCM+HMX immediately and falls back to per-op acquire.
 * Returns 0 on success, -1 on failure. */
void     oxn_host_prefill(struct oxn_host *h, int active);
/* Non-blocking FIFO doorbell over OXN_OP_STREAM. Plain GEMMs with independent outputs
 * may queue until the ring or mapped slots are exhausted. Keep all buffers mapped and untouched until their last
 * completion. Poll and wait consume the oldest ticket. Other operations remain exclusive.
 * stream_ready returns 1 iff `session` has an active stream ring and no command is in flight.
 * stream_submit returns 0 on enqueue, -2 on recoverable local refusal (busy / stream inactive), -1 on fatal error.
 * stream_poll returns 1 when complete (*rsp populated), 0 while in flight, -2 on recoverable DSP *_ARGS rejection, -1 on fatal error.
 * stream_wait blocks until completion: returns 0 on success, -2 on recoverable DSP *_ARGS rejection, -1 on fatal error. */
int      oxn_host_stream_ready(const struct oxn_host *h, int session);
int      oxn_host_stream_submit(struct oxn_host *h, int session, uint32_t op, const uint32_t *a, int na,
                                char *err, size_t errlen);
int      oxn_host_stream_poll(struct oxn_host *h, int session, struct oxn_rsp *rsp, double *wall_s,
                              char *err, size_t errlen);
int      oxn_host_stream_wait(struct oxn_host *h, int session, struct oxn_rsp *rsp, double *wall_s,
                              char *err, size_t errlen);
int      oxn_host_set_resmode(struct oxn_host * h, int session, uint32_t mode, char * err, size_t errlen);
/* Unmap and free the most recently allocated owned buffer slot (`slot == nbuf - 1`) of `session`,
 * releasing its DSP/host IOVA window and rpcmem backing so partial staging sequences never leak. */
int      oxn_host_free_last(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen);
int      oxn_host_failed(const struct oxn_host * h);
/* Teardown, always allowed: sessions in reverse order (last opened first). Per session: MUNMAP + fastrpc_munmap +
 * rpcmem_free of every buffer in reverse order, STOP, close, each on that session's own handle and domain id.
 * 0 frees h (NULL is a no-op), -1 retains a poisoned owner for retry,
 * -2 retains a timed-out owner until exit. Do not use the device after close. */
int oxn_host_close(struct oxn_host *h);
/* Also release held resource mode and drain imports within the same deadline.
 * -3 means the host closed but imported detach was uncertain. */
int oxn_host_close_device(struct oxn_host *h, int held, int imports);

/* Remove DSP/host mappings while retaining the allocation and CPU pointer.
 * Remap imports that same fd/slot; neither operation allocates or copies. */
int oxn_host_unmap_keep(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen);
int oxn_host_remap(struct oxn_host * h, int session, uint32_t slot, char * err, size_t errlen);

/* CPU storage independent of any DSP session. Allocations retain the pool;
 * close drops only the caller's reference. These APIs alone never open a PD.
 * New allocations are zeroed, 4KiB multiples <=512MiB. Not thread-safe. */
struct oxn_memory_pool;
struct oxn_memory;
int oxn_memory_pool_open(struct oxn_memory_pool **out,char *err,size_t errlen);
void oxn_memory_pool_close(struct oxn_memory_pool *pool);
int oxn_memory_alloc(struct oxn_memory_pool *pool,size_t bytes,struct oxn_memory **out,void **ptr,int *fd,char *err,size_t errlen);
void oxn_memory_free(struct oxn_memory *mem);
/* Borrow, never free/close the source CPU allocation/fd. Release confirms both
 * mappings gone before its slot can be reused. Failed detach requires retaining
 * CPU ownership until process exit; drain is for normal backend teardown. */
int oxn_host_import_weight(struct oxn_host *h,int session,int fd,void *ptr,size_t bytes,uint32_t *slot,char *err,size_t errlen);
int oxn_host_release_weight(struct oxn_host *h,int session,uint32_t slot,char *err,size_t errlen);
int oxn_host_drain_weights(struct oxn_host *h,char *err,size_t errlen);

#endif
