// SPDX-License-Identifier: MIT
// Freestanding declarations for the v73 unsigned process. No host libc headers.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

void *calloc(size_t, size_t);
void *memalign(size_t, size_t);
void free(void *);
_Noreturn void abort(void);
void *memcpy(void *restrict, const void *restrict, size_t);
void *memset(void *, int, size_t);
int snprintf(char *, size_t, const char *, ...);
int printf(const char *, ...);
#define assert(expr) ((void)0)
#define FARF(...) ((void)0)
#define sqrt __builtin_sqrt
#define sqrtf __builtin_sqrtf
#define fabs __builtin_fabs
#define fabsf __builtin_fabsf
#define INFINITY (__builtin_inff())

// DSP error namespace, qualcomm/fastrpc inc/AEEStdErr.h
enum { AEE_SUCCESS = 0, AEE_EBADPARM = 0x8000040e,
       AEE_EUNSUPPORTED = 0x80000414, AEE_EITEMBUSY = 0x80000420 };
enum { FALSE = 0, TRUE = 1, HAP_PROT_READ = 1, HAP_PROT_WRITE = 2 };
void *HAP_mmap(void *, int, int, int, int, int);
int HAP_munmap(void *, int);
uint64_t HAP_perf_qtimer_count_to_us(uint64_t);
static inline uint64_t HAP_perf_get_qtimer_count(void) {
    uint64_t ticks;
    asm volatile("%0 = c31:30" : "=r"(ticks));
    return ticks;
}
static inline uint64_t HAP_perf_get_pcycles(void) {
    uint64_t cycles;
    asm volatile("%0 = c15:14" : "=r"(cycles));
    return cycles;
}
double ldexp(double, int);

// Keep constant-size bit casts inline even under -ffreestanding. In particular,
// a four-byte copy in activation preparation must not spill HVX across a PLT call.
#define memcpy __builtin_memcpy
#define memset __builtin_memset
