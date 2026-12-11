/* SPDX-License-Identifier: MIT
 * Synthetic gather+matvec physics probe. Four disjoint row partitions, one
 * UDMA queue per HVX worker, two input/output stages. Not a model executor. */
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#ifdef OXN_K1_DEBUG
#include <stdio.h>
#define K1_DEBUG(...) do { printf(__VA_ARGS__); fflush(stdout); } while(0)
#else
#define K1_DEBUG(...) ((void)0)
#endif
#include <qurt.h>
#include <qurt_hvx.h>
#include <HAP_perf.h>
#include "oxn_k1.h"
#include "oxn_k1_fixture.h"
#include "oxn_k1_hvx.h"

struct worker {
    const uint32_t *a;
    const struct oxn_k1_view *slots;
    const struct oxn_k1_plan *plan;
    const uint8_t *act;
    uint8_t *stage[2];
    float *out[2];
    void *queue_mem, *stack;
    qurt_anysignal_t go;
    atomic_int *cancel;
    atomic_int finished;
    uint32_t tile_start, tiles, blocks;
    uint64_t pushed, popped;
    uint64_t bytes, wait_cycles, compute_cycles;
    int error;
};
struct transfer { const uint8_t *src; float *dst; uint32_t rows, bytes; };

static struct transfer job_at(const struct worker *w, uint32_t job) {
    const uint32_t *a = w->a;
    const struct oxn_k1_plan *p = w->plan;
    uint32_t matrix = job / w->blocks, block = job % w->blocks;
    uint32_t rank = matrix % a[K1_TOPK];
    uint32_t layer = (matrix / a[K1_TOPK]) % a[K1_LAYERS];
    uint32_t rep = matrix / (a[K1_TOPK] * a[K1_LAYERS]);
    uint32_t h = oxn_k1_hash(a[K1_ROUTE_SEED] ^ (rep * 0x9e3779b9u) ^ (layer * 0x85ebca6bu));
    // The odd step is coprime to32/128, so selected experts cannot repeat.
    uint32_t expert = ((h & (a[K1_EXPERTS] - 1)) + rank * ((h >> 8) | 1u)) & (a[K1_EXPERTS] - 1);
    uint32_t slot = a[K1_POOL] + layer * p->slots_per_layer + expert / p->experts_per_slot;
    uint32_t first_tile = w->tile_start + block * OXN_K1_BLOCK_TILES;
    uint32_t count = w->tiles - block * OXN_K1_BLOCK_TILES;
    if (count > OXN_K1_BLOCK_TILES) count = OXN_K1_BLOCK_TILES;
    uint32_t off = (expert % p->experts_per_slot) * p->stride + first_tile * p->strip_bytes;
    struct transfer t = {
        w->slots[slot].ptr + off,
        (float *)w->slots[a[K1_Y]].ptr + (layer * a[K1_TOPK] + rank) * a[K1_O] + first_tile * 32,
        count, count * p->strip_bytes
    };
    return t;
}
static int push(struct worker *w, dma_queue *q, void *dst, const void *src, uint32_t bytes) {
    if (!dma_queue_push(q, dma_make_data(dst, src), bytes, bytes, bytes, 1)) return -10;
    w->pushed++;
    return 0;
}
static void until(struct worker *w, dma_queue *q, uint64_t sequence) {
    uint64_t t = HAP_perf_get_pcycles();
    while (w->popped <= sequence) { dma_queue_pop(q); w->popped++; }
    w->wait_cycles += HAP_perf_get_pcycles() - t;
}
static void execute(void *arg) {
    struct worker *w = arg;
    qurt_anysignal_wait(&w->go, 1);
    K1_DEBUG("K1-PIPE worker begin tiles=%lu id=%lu\n",(unsigned long)w->tiles,(unsigned long)qurt_thread_get_id());
    if (atomic_load_explicit(w->cancel, memory_order_acquire)) goto done;
    int locked = qurt_hvx_lock(QURT_HVX_MODE_128B) == 0;
    K1_DEBUG("K1-PIPE worker lock=%d\n",locked);
    if (!locked) { w->error = -11; goto done; }
    dma_queue *q = dma_queue_init(w->queue_mem, 32, NULL);
    uint32_t jobs = w->a[K1_REPS] * w->a[K1_LAYERS] * w->a[K1_TOPK] * w->blocks;
    uint64_t weight_seq[2] = {0,0};
    // Two weights in flight before the first compute. Subsequent output DMA
    // and input refill share the FIFO; explicit sequence retirement handles it.
    for (uint32_t j = 0; j < jobs && j < 2; j++) {
        struct transfer t = job_at(w,j);
        weight_seq[j] = w->pushed;
        if ((w->error = push(w,q,w->stage[j],t.src,t.bytes))) goto drain;
        w->bytes += t.bytes;
    }
    for (uint32_t j = 0; j < jobs; j++) {
        if (atomic_load_explicit(w->cancel,memory_order_acquire)) break;
        uint32_t index = j & 1;
        struct transfer t = job_at(w,j);
        until(w,q,weight_seq[index]);
        uint64_t started = HAP_perf_get_pcycles();
        for (uint32_t row = 0; row < t.rows; row++) {
            const uint8_t *src = w->stage[index] + row * w->plan->strip_bytes;
            if (w->a[K1_FORMAT]) tiled_vec_dot_mxfp4_32x1(w->a[K1_K],w->out[index]+row*32,src,w->act,32,NULL);
            else tiled_vec_dot_q4_0_32x1(w->a[K1_K],w->out[index]+row*32,src,w->act,32,NULL);
        }
        w->compute_cycles += HAP_perf_get_pcycles() - started;
        asm volatile("syncht" ::: "memory");
        if ((w->error = push(w,q,t.dst,w->out[index],t.rows*128))) goto drain;
        if (j + 2 < jobs) {
            struct transfer next = job_at(w,j+2);
            weight_seq[index] = w->pushed;
            if ((w->error = push(w,q,w->stage[index],next.src,next.bytes))) goto drain;
            w->bytes += next.bytes;
        }
    }
drain:
    if (w->error) atomic_store_explicit(w->cancel,1,memory_order_release);
    if (w->popped < w->pushed) until(w,q,w->pushed-1);
    qurt_hvx_unlock();
done:
    K1_DEBUG("K1-PIPE worker end rc=%d\n",w->error);
    if (w->error) atomic_store_explicit(w->cancel,1,memory_order_release);
    atomic_store_explicit(&w->finished,1,memory_order_release);
    qurt_thread_exit(w->error);
}

int oxn_k1_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *parent_q,
              const struct oxn_k1_view *slots, const uint32_t *a, struct oxn_k1_stats *stats) {
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (unsigned i=0;i<OXN_MAX_SLOTS;i++) sv[i].bytes=slots[i].bytes;
    struct oxn_k1_plan p; uint32_t detail;
    if (oxn_k1_check(a,sv,vtcm_bytes,&p,&detail)) return -1;
    memset(stats,0,sizeof(*stats));
    if (!dma_queue_push(parent_q,dma_make_data(vtcm,slots[a[K1_X]].ptr),p.act_bytes,p.act_bytes,p.act_bytes,1)) return -2;
    dma_queue_pop(parent_q);
    struct worker *w = calloc(p.threads,sizeof(*w));
    if (!w) return -3;
    qurt_thread_t threads[4]; unsigned created=0, initialized=0;
    atomic_int cancel; atomic_init(&cancel,0);
    int first_error=0;
    for (unsigned i=0;i<p.threads;i++) {
        struct worker *v=&w[i];
        atomic_init(&v->finished,0);
        v->a=a;v->slots=slots;v->plan=&p;v->act=vtcm;v->cancel=&cancel;
        v->tile_start=(a[K1_O]/32)*i/p.threads;
        v->tiles=(a[K1_O]/32)*(i+1)/p.threads-v->tile_start;
        v->blocks=(v->tiles+OXN_K1_BLOCK_TILES-1)/OXN_K1_BLOCK_TILES;
        uint8_t *mem=vtcm+oxn_k1_align(p.act_bytes)+i*p.worker_bytes;
        v->stage[0]=mem;v->stage[1]=mem+p.block_bytes;
        v->out[0]=(float*)(mem+2*p.block_bytes);
        v->out[1]=v->out[0]+OXN_K1_BLOCK_TILES*32;
        v->queue_mem=memalign(dma_queue_alignof(),dma_queue_sizeof(32));
        v->stack=memalign(128,32768);
        qurt_anysignal_init(&v->go); initialized++;
        if (!v->queue_mem || !v->stack) {first_error=-4;break;}
        qurt_thread_attr_t attr; qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr,v->stack);
        qurt_thread_attr_set_stack_size(&attr,32768);
        qurt_thread_attr_set_priority(&attr,qurt_thread_get_priority(qurt_thread_get_id()));
        if (qurt_thread_create(&threads[i],&attr,execute,v)) {first_error=-5;break;}
        created++;
    }
    if (first_error) atomic_store_explicit(&cancel,1,memory_order_release);
    for (unsigned i=0;i<created;i++) qurt_anysignal_set(&w[i].go,1);
    for (unsigned i=0;i<created;i++) {
        int status=0;
        // Legacy device threads may already have exited when joined. Accept that
        // result only with our release/acquire completion proof; all other join
        // failures abort rather than freeing a potentially live worker stack.
        int joined=qurt_thread_join(threads[i],&status);
        K1_DEBUG("K1-PIPE joined worker=%u rc=%d status=%d\n",i,joined,status);
        if (joined) {
            if(joined!=QURT_ENOTHREAD || !atomic_load_explicit(&w[i].finished,memory_order_acquire)) abort();
            status=w[i].error;
        }
        if (status && !first_error) first_error=status;
        stats->weight_bytes+=w[i].bytes;
        stats->wait_cycles+=w[i].wait_cycles;
        stats->compute_cycles+=w[i].compute_cycles;
    }
    for (unsigned i=0;i<initialized;i++) {
        qurt_anysignal_destroy(&w[i].go);free(w[i].queue_mem);free(w[i].stack);
    }
    free(w);
    stats->logical_bytes=p.logical_bytes;stats->threads=p.threads;
    stats->jobs=a[K1_REPS]*a[K1_LAYERS]*a[K1_TOPK];
    if (!first_error && stats->weight_bytes!=p.weight_bytes) first_error=-6;
    return first_error;
}
