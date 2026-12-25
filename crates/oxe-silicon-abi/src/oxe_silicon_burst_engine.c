#ifdef __linux__
#define _GNU_SOURCE
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include "oxe_engine.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
#define STORE(x, y) __atomic_store_n(&(x), (y), __ATOMIC_RELEASE)
#define MAX_TEAM 16

typedef struct __attribute__((aligned(128))) {
  OxeTeam *team;
  pthread_t thread;
  unsigned id, arrived, phase;
} Lane;
struct OxeTeam {
  Lane lanes[MAX_TEAM];
  __attribute__((aligned(128))) unsigned epoch;
  __attribute__((aligned(128))) unsigned release;
  __attribute__((aligned(128))) unsigned count;
  __attribute__((aligned(128))) unsigned quit;
  __attribute__((aligned(128))) unsigned steps, len, token;
  int status;
  OxeBurstRing *ring;
  const OxeCommand *plan;
  float *data;
  const OxeLayer *layer;
  OxeGemv gemv;
};
static void spin(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield");
#elif defined(__x86_64__)
  __asm__ volatile("pause");
#endif
}
#define PARKED (1u << 31)
static void publish(unsigned *word, unsigned value) {
  unsigned old = __atomic_exchange_n(word, value & ~PARKED, __ATOMIC_RELEASE);
#ifdef __linux__
  if (old & PARKED)
    syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
  (void)old;
#endif
}
static void wait_phase(unsigned *word, unsigned goal) {
  unsigned spins = 0;
  for (;;) {
    unsigned v = LOAD(*word);
    if ((v & ~PARKED) == (goal & ~PARKED))
      return;
#ifdef __linux__
    if (++spins > 2048) {
      unsigned parked = v | PARKED;
      if (__atomic_compare_exchange_n(word, &v, parked, 0, __ATOMIC_RELAXED,
                                      __ATOMIC_RELAXED))
        syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, parked, NULL, NULL, 0);
      continue;
    }
#else
    (void)spins;
#endif
    spin();
  }
}
// Cluster leaders gather local arrivals before publishing to lane zero.
static void barrier(Lane *l) {
  OxeTeam *t = l->team;
  unsigned p = ++l->phase, group = t->layer ? t->layer->cluster : 4;
  if (l->id % group == 0) {
    for (unsigned i = l->id + 1; i < l->id + group && i < t->count; i++)
      wait_phase(&t->lanes[i].arrived, p);
  }
  if (!l->id) {
    for (unsigned i = group; i < t->count; i += group)
      wait_phase(&t->lanes[i].arrived, p);
    publish(&t->release, p);
  } else {
    publish(&l->arrived, p);
    wait_phase(&t->release, p);
  }
}
static void layer(Lane *l) {
  OxeTeam *t = l->team;
  const OxeLayer *c = t->layer;
  size_t m = c->rows, k = c->k, n = c->n;
  float *x = t->data, *scale = x + m * k, *w = scale + k, *rot = w + k * n,
        *res = rot + m * n, *norm = res + m * n, *dst = norm + m * k;
  for (size_t r = l->id; r < m; r += t->count) {
    float sum = 0;
    for (size_t i = r * k; i < (r + 1) * k; i++)
      sum += x[i] * x[i];
    float inv = 1.f / sqrtf(sum / k + 1e-5f);
    for (size_t j = 0; j < k; j++)
      norm[r * k + j] = x[r * k + j] * inv * scale[j];
  }
  if (t->count > 1)
    barrier(l);
  // Each lane owns complete rotary pairs through the residual store.
  const size_t pairs = m * n / 2;
  const size_t lo = 2 * (pairs * l->id / t->count);
  const size_t hi = 2 * (pairs * (l->id + 1) / t->count);
  for (size_t i = lo; i < hi; i += 2) {
    float a = 0, b = 0;
    const float *row = norm + (i / n) * k, *weight = w + (i % n) * k;
    for (size_t j = 0; j < k; j++) {
      a += row[j] * weight[j];
      b += row[j] * weight[k + j];
    }
    dst[i] = (a * rot[i] - b * rot[i + 1]) + res[i];
    dst[i + 1] = (a * rot[i + 1] + b * rot[i]) + res[i + 1];
  }
}
static void emit(OxeTeam *t) {
  OxeBurstRing *r = t->ring;
  unsigned w = LOAD(r->write_idx);
  while (w - LOAD(r->read_idx) >= OXE_RING_CAPACITY) {
    if (LOAD(r->stop_flag))
      return;
    spin();
  }
  r->entries[w % OXE_RING_CAPACITY] = (OxeToken){t->token, 0, 0, 0};
  STORE(r->write_idx, w + 1);
}
static void run(Lane *l) {
  OxeTeam *t = l->team;
  unsigned id = l->id, m = t->count;
  for (unsigned s = 0; s < t->steps; s++)
    for (unsigned j = 0; j < t->len; j++) {
      const OxeCommand *c = t->plan + j;
      unsigned n = c->n, k = c->k;
      float *d = t->data + c->dst, *x = t->data + c->x, *y = t->data + c->y;
      if (id == 0 && LOAD(t->ring->stop_flag))
        t->status = OXE_CANCELLED;
      barrier(l);
      if (t->status)
        return;
      switch (c->op) {
      case OP_GEMV_FORGED: {
        unsigned lo = ((size_t)n / 4 * id / m) * 4,
                 hi = ((size_t)n / 4 * (id + 1) / m) * 4;
        if (hi > lo)
          t->gemv(d + lo, (char *)y + (size_t)lo * (k / 32) * 34, x, hi - lo);
      } break;
      case OP_GEMV_F32:
        for (size_t i = (size_t)n * id / m; i < (size_t)n * (id+1) / m; ++i) {
          float v = 0;
          for (unsigned h = 0; h < k; h++)
            v += x[h] * y[(size_t)i * k + h];
          d[i] = v;
        }
        break;
      case OP_RMSNORM: {
        float v = 0;
        for (unsigned i = 0; i < n; i++)
          v += x[i] * x[i];
        float inv = 1.f / sqrtf(v / n + 1e-5f);
        for (unsigned i = id; i < n; i += m)
          d[i] = x[i] * inv * y[i];
        break;
      }
      case OP_ROPE:
        for (unsigned i = 2 * id; i < n; i += 2 * m) {
          d[i] = x[i] * y[i] - x[i + 1] * y[i + 1];
          d[i + 1] = x[i] * y[i + 1] + x[i + 1] * y[i];
        }
        break;
      case OP_RESIDUAL_ADD:
        for (unsigned i = id; i < n; i += m)
          d[i] = x[i] + y[i];
        break;
      case OP_SWIGLU:
        for (unsigned i = id; i < n; i += m)
          d[i] = x[i] / (1.f + expf(-x[i])) * y[i];
        break;
      case OP_ARGMAX:
        if (!id) {
          unsigned best = 0;
          for (unsigned i = 1; i < n; i++)
            if (x[i] > x[best])
              best = i;
          t->token = best;
        }
        break;
      case OP_EMIT_TOKEN:
        if (!id)
          emit(t);
        break;
      case OP_BARRIER:
        break;
      }
      barrier(l);
    }
}
static void *worker(void *arg) {
  Lane *l = arg;
  OxeTeam *t = l->team;
  unsigned seen = 0;
  for (;;) {
    wait_phase(&t->epoch, seen + 1);
    seen++;
    if (t->quit)
      return NULL;
    if (t->layer)
      layer(l);
    else
      run(l);
    publish(&l->arrived, ++l->phase);
  }
}
void oxe_team_destroy(OxeTeam *t) {
  if (!t)
    return;
  t->quit = 1;
  publish(&t->epoch, LOAD(t->epoch) + 1);
  for (unsigned i = 1; i < t->count; i++)
    pthread_join(t->lanes[i].thread, NULL);
  free(t);
}
OxeTeam *oxe_team_create(unsigned m) {
  if (!m || m > MAX_TEAM)
    return NULL;
  void *mem = NULL;
  if (posix_memalign(&mem, 128, sizeof(OxeTeam)))
    return NULL;
  OxeTeam *t = mem;
  *t = (OxeTeam){.count = m};
  for (unsigned i = 0; i < m; i++) {
    Lane *l = t->lanes + i;
    l->team = t;
    l->id = i;
    if (i && pthread_create(&l->thread, NULL, worker, l)) {
      t->count = i;
      oxe_team_destroy(t);
      return NULL;
    }
  }
  return t;
}
int oxe_team_run(OxeTeam *t, OxeBurstRing *r, const OxeCommand *p, unsigned len,
                 unsigned steps, float *d, OxeGemv gemv) {
  if (!t || !r || !p || !d || !steps || steps > 64 || !len || len > 4096) {
    if (r)
      r->error_code = OXE_INVALID;
    return OXE_INVALID;
  }
  for (unsigned i = 0; i < len; i++) {
    const OxeCommand *c = &p[i];
    if (c->op > OP_GEMV_F32 ||
        (c->op == OP_GEMV_FORGED && (!gemv || (c->n & 3u) || (c->k & 31u))) ||
        (c->op == OP_RMSNORM && c->n == 0) ||
        (c->op == OP_ROPE && (c->n & 1u))) {
      r->error_code = OXE_INVALID;
      return OXE_INVALID;
    }
  }
  t->ring = r;
  t->data = d;
  t->plan = p;
  t->len = len;
  t->steps = steps;
  t->token = 0;
  t->status = 0;
  t->gemv = gemv;
  publish(&t->epoch, LOAD(t->epoch) + 1);
  run(t->lanes);
  unsigned done = ++t->lanes[0].phase;
  for (unsigned i = 1; i < t->count; i++)
    wait_phase(&t->lanes[i].arrived, done);
  return LOAD(r->stop_flag) ? OXE_CANCELLED : 0;
}

int oxe_team_layer(OxeTeam *t, const OxeLayer *c, float *data, size_t words) {
  if (!t || !c || !data || !c->rows || c->rows > 16 || !c->k || !c->n ||
      (c->n & 1) || !c->cluster || c->cluster > MAX_TEAM)
    return OXE_INVALID;
  size_t m = c->rows, k = c->k, n = c->n;
  if (words > PTRDIFF_MAX / sizeof(float) || k > words / (2 * m + 1))
    return OXE_INVALID;
  size_t left = words - k * (2 * m + 1);
  if (n > left / (k + 3 * m))
    return OXE_INVALID;
  OxeLayer plan = *c;
  t->layer = &plan;
  t->data = data;
  publish(&t->epoch, LOAD(t->epoch) + 1);
  layer(t->lanes);
  unsigned done = ++t->lanes[0].phase;
  for (unsigned i = 1; i < t->count; i++)
    wait_phase(&t->lanes[i].arrived, done);
  t->layer = NULL;
  return 0;
}
