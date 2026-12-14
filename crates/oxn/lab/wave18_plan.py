#!/usr/bin/env python3
"""Run the actual strip planner on CPU with tile visitors instead of accelerator arithmetic."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[3] / "npu/oxn"
dsp = root / "dsp"
source = (dsp / "oxn_hmx_w8a8.c").read_text()


def structure(text, name):
    start = text.index(f"struct {name} {{")
    return text[start:text.index("};", start) + 2] + "\n"


probe = r"""
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include "oxn_w8a8.h"
#include "oxn_tiles.h"
"""
for header in ["oxn_gemm.h", "oxn_hmx_w8a8.h"]:
    text = (dsp / header).read_text()
    probe += "\n".join(line for line in text.splitlines()
                       if line.startswith(("#define OXN_GEMM_E", "#define OXN_W8A8_"))) + "\n"
    probe += structure(text, "oxn_gemm_stats" if header == "oxn_gemm.h" else "oxn_w8a8_input")
for name in ["w8a8_prep_job", "w8a8_combine_job"]:
    probe += structure(source, name)

probe += r"""
typedef int dma_queue;
struct oxn_hvx_pool { unsigned n_workers, active_workers; };
#define oxn_hvx_pool_enter(pool) 4
#define oxn_hvx_pool_leave(pool) ((void)0)
#define oxn_hvx_t0_lock(pool) 0
#define oxn_hvx_t0_unlock(pool) ((void)0)
#define oxn_hvx_pool_submit(pool,fn,arg) fn(arg,0,1)
#define oxn_hvx_pool_wait(pool) ((void)0)
#define oxn_hmx_w8a8_dot_block_2pass_rec(...) ((void)0)
#define oxn_hmx_w8a8_dot_block_3pass_rec(...) ((void)0)
#define w8a8_cycles() 0
#define w8a8_au2048 oxn_w8a8_au2048
#define w8a8_wait(dq,popped,seq) (*(popped) = (seq)+1, 0)
#define dma_queue_push(dq,data,...) (data)
#define dma_make_data(d,s) (check_dma(d), check_dma(s), 1)

static _Alignas(2048) unsigned char arena[10<<20], weights[64<<20], io[8<<20];
static unsigned writes[1024], reads[1024], tiles, stride, down;
static uint16_t *edge;
static void check_dma(const void *p) {
    uintptr_t a = (uintptr_t)p;
    assert(a < (uintptr_t)edge || a >= (uintptr_t)edge + tiles * OXN_TILE_BYTES);
}
static void visit(const uint16_t *base, unsigned rows, unsigned cols, unsigned pitch) {
    assert(pitch == stride);
    for (unsigned r=0; r<rows; r++) for (unsigned c=0; c<cols; c++) {
        size_t offset = base - edge + (r*pitch+c)*OXN_TILE_ELMS;
        assert(offset % OXN_TILE_ELMS == 0);
        size_t i = offset / OXN_TILE_ELMS;
        assert(i < tiles);
        if (down) reads[i]++;
        else writes[i]++;
    }
}
static void w8a8_prep_worker(struct w8a8_prep_job *j, int tid, int n) {
    if (down) visit(j->x_raw, j->R32, j->nkt_blk, j->x_stride_tiles);
}
static void w8a8_combine_worker(struct w8a8_combine_job *j, int tid, int n) {
    if (!down && j->y_fp16) visit(j->y_fp16, j->R32, j->Cb/2, j->h_stride_tiles);
}
"""
# Preserve both loop orders and all DMA branches. Replace only the DSP fence.
driver = source[source.index("static int w8a8_push_y_block("):]
probe += driver.replace('asm volatile("syncht" ::: "memory");', 'atomic_thread_fence(memory_order_seq_cst);')
probe += r"""
int main(void) {
    struct oxn_hvx_pool pool = {4,4};
    struct oxn_gemm_stats st;
    unsigned cases = 0;
    for (unsigned mb=2; mb<=8; mb*=2)
    for (unsigned t=32; t<=512; t+=32)
    for (unsigned f=64; f<=8192; f*=2)
    for (unsigned block=64; block<=f && block<=2048; block*=4) {
        if (2*t*f > 2u<<20) continue;
        unsigned cap = mb<<20;
        edge = (uint16_t *)(arena+cap);
        tiles = t*f/OXN_TILE_ELMS;
        stride = f/32;
        memset(writes,0,sizeof writes);
        memset(reads,0,sizeof reads);
        for (down=0; down<=1; down++) {
            unsigned flags = OXN_W8A8_F_X_TILES | (down ? OXN_W8A8_F_YCOL : OXN_W8A8_F_SWIGLU);
            if (t & 32) flags |= OXN_W8A8_F_2PASS;
            int rc = oxn_gemm_w8a8_hmx(arena,cap,NULL,&pool,
                down ? edge : (uint16_t *)io, weights, down ? (uint16_t *)io : edge,
                t,down ? f : 2048,down ? 2048 : 2*f,block,flags,0,1,NULL,&st);
            assert(!rc && st.vtcm_used <= cap);
        }
        // Weight-stationary strips can revisit X for each output strip.
        for (unsigned i=0; i<tiles; i++)
            assert(writes[i] == 1 && reads[i] && reads[i] == reads[0]);
        cases++;
    }
    printf("%u resident strip plans passed\n",cases);
}
"""
with tempfile.TemporaryDirectory() as work:
    exe = Path(work) / "plan"
    subprocess.run(["cc", "-std=gnu11", "-O2", "-I", root / "common",
                    "-x", "c", "-", "-o", exe], input=probe, text=True, check=True)
    subprocess.run([exe], check=True)
