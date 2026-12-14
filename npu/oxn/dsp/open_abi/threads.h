// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

typedef uint32_t qurt_thread_t;
typedef struct { uint32_t max_hthreads; } qurt_sysenv_max_hthreads_t;
int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t *);
enum { QURT_ENOTHREAD = 30, QURT_HVX_MODE_128B = 1 };
int qurt_hvx_lock(int);
int qurt_hvx_unlock(void);
int qurt_hvx_get_units(void);

typedef struct {
    char name[16];
    uint16_t reserved, priority;
    uint8_t flags, affinity;
    uint16_t timetest;
    uint32_t stack_size;
    void *stack;
    uint32_t extra;
} qurt_thread_attr_t;
_Static_assert(sizeof(qurt_thread_attr_t) == 36, "v73 thread attributes");
static inline void qurt_thread_attr_init(qurt_thread_attr_t *a) {
    *a = (qurt_thread_attr_t){ .affinity = 255, .timetest = 0xfffe };
}
static inline void qurt_thread_attr_set_stack_addr(qurt_thread_attr_t *a, void *p) { a->stack = p; }
static inline void qurt_thread_attr_set_stack_size(qurt_thread_attr_t *a, unsigned n) { a->stack_size = n; }
static inline void qurt_thread_attr_set_priority(qurt_thread_attr_t *a, int p) { a->priority = p; }
int qurt_thread_create(qurt_thread_t *, const qurt_thread_attr_t *, void (*)(void *), void *);
int qurt_thread_join(qurt_thread_t, int *);
_Noreturn void qurt_thread_exit(int);
qurt_thread_t qurt_thread_get_id(void);
int qurt_thread_get_priority(qurt_thread_t);

// Opaque, naturally aligned storage. Never inspect firmware-owned fields.
typedef struct { uint64_t storage[2]; } qurt_anysignal_t;
typedef struct { uint64_t storage[4]; } qurt_mutex_t;
void qurt_mutex_init(qurt_mutex_t *);
void qurt_mutex_destroy(qurt_mutex_t *);
void qurt_mutex_lock(qurt_mutex_t *);
void qurt_mutex_unlock(qurt_mutex_t *);
void qurt_anysignal_init(qurt_anysignal_t *) __asm__("qurt_signal_init");
void qurt_anysignal_destroy(qurt_anysignal_t *) __asm__("qurt_signal_destroy");
unsigned qurt_anysignal_clear(qurt_anysignal_t *, unsigned);
unsigned qurt_anysignal_set(qurt_anysignal_t *, unsigned);
unsigned qurt_signal_wait(qurt_anysignal_t *, unsigned, unsigned);
static inline unsigned qurt_anysignal_wait(qurt_anysignal_t *s, unsigned mask) {
    return qurt_signal_wait(s, mask, 0);
}

// Only referenced by the unused ggml PMU helper.
enum { QURT_PMUCNT0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3,
       QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
unsigned qurt_pmu_get(unsigned);
