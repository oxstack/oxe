// SPDX-License-Identifier: MIT
// Host-only ABI checks. Compile with -I npu/oxn/common and assertions enabled.
#include <assert.h>
#include <stdio.h>
#include "oxn_w8a8.h"

static void check_vtcm(unsigned k, unsigned w, unsigned op, const unsigned size[3], unsigned count) {
    int interleave = op == 6;
    unsigned pitch = w * k, plane = (interleave ? 6 : 10) * pitch;
    unsigned weights = (interleave ? 16 : 9) * k * k, bias = size[1] - weights;
    unsigned meta = interleave ? 32 * k : 16 * k + 128;
    unsigned readout = 3 * pitch;
    unsigned transfer = size[2] / count / 8;
    struct oxn_vae_vtcm v;
    assert(oxn_vae_vtcm_layout(&v, plane, weights, bias, readout, transfer, meta,
                              interleave, !interleave));
    assert((plane | weights | v.result | v.output | v.slot | v.params | v.extra) % 2048 == 0);
    assert(v.result >= 3 * plane + size[1]);
    assert(v.result + readout == v.output);
    assert(v.slot >= transfer && v.slot - transfer < 2048);
    assert(v.output + (1 + v.pingpong) * v.slot == v.params);
    assert(v.params + meta <= v.extra);
    assert(v.extra <= OXN_VAE_VTCM_BYTES);
    assert(!v.overlap || v.extra + plane <= OXN_VAE_VTCM_BYTES);
    if (!interleave) return;

    assert(transfer == 4 * pitch);
    assert(2 * k % 128 == 0); /* HVX alignment at the odd pixel. */
    unsigned with_two_slots = v.output + 2 * v.slot + ((meta + 2047u) & ~2047u);
    assert(v.pingpong == (with_two_slots + plane <= OXN_VAE_VTCM_BYTES));
    assert(v.overlap);
    if ((k == 128 && w == 1024) || (k == 256 && w == 512)) assert(v.pingpong);
    if (k == 512 && w == 256) assert(!v.pingpong);
    unsigned in_flight = v.params;
    for (unsigned phase = 0; phase < 16; ++phase) {
        unsigned row = phase / 2;
        unsigned slot = v.output + (v.pingpong && (row & 1) ? v.slot : 0);
        unsigned write = slot + (phase & 1) * 2 * k;
        assert(slot != in_flight);
        assert(write + (w - 1) * 4 * k + 2 * k <= slot + transfer);
        assert(slot + transfer <= v.params);
        if ((phase & 1) && v.pingpong) in_flight = slot;
    }
}

int main(void) {
    unsigned cases = 0;
    for (unsigned k = 128; k <= 512; k *= 2)
        for (unsigned w = 0; w <= 1088; w += 64)
            for (unsigned op = 6; op < 10; op++)
                for (unsigned count = 1; count <= 33; count++)
                    for (unsigned half = 0; half < 2; half++) {
                        unsigned size[3], pitch = w * k;
                        unsigned shape = (count - 1) << 24 | half << 23 | op << 16 | k;
                        int ok = oxn_vae_layout(w, shape, size);
                        assert(ok == (half && w && pitch <= 131072 && count <= 32 && op < 9));
                        if (!ok)
                            continue;
                        cases++;
                        assert(size[0] == count * (op == 6 ? 6 * pitch + 32 * k
                                                           : (op == 7 ? 20 : 36) * pitch + 16 * k + 128));
                        assert(size[1] == (op == 6 ? 4 * (4 * k + 24) : 9 * k + 24) * k);
                        assert(size[2] == count * (op == 6 ? 32 * pitch : 16 * pitch + 64 * k));
                        check_vtcm(k, w, op, size, count);
                    }
    printf("legal graph layouts checked %u\n", cases);
    struct oxn_slot_view slots[OXN_MAX_SLOTS] = {{65536}, {67584}};
    struct oxn_cmd pair[2] = {
        {.op = OXN_OP_RMS_QUANT, .a = {0, 0, 1, 0, 0, 0, 64, 512, 1}},
        {.op = OXN_OP_GEMM_W8A8, .a = {0, 0, 2, 0, 3, 0, 64, 512, 256, 256, OXN_W8A8_F_X_TILES}}};
    uint32_t *a = pair[0].a;
    assert(!oxn_rms_check(a, slots, OXN_BATCH_F_VTCM_FFN));
    assert(oxn_ffn_edge_bytes(pair, 8 << 20) == 65536);
    assert(!oxn_ffn_edge_bytes(pair, 2 << 20));
    assert(oxn_rms_check(a, slots, 0));
    slots[1].bytes--;
    assert(oxn_rms_check(a, slots, OXN_BATCH_F_VTCM_FFN));
    a[8] = 0;
    assert(!oxn_rms_check(a, slots, OXN_BATCH_F_MULTI_FFN));
    a[3] = 0xffffff80;
    assert(oxn_rms_check(a, slots, OXN_BATCH_F_MULTI_FFN));
    a[3] = 0;
    a[2] = OXN_MAX_SLOTS;
    assert(oxn_rms_check(a, slots, OXN_BATCH_F_MULTI_FFN));
    pair[1].a[10] |= OXN_W8A8_F_SWIGLU;
    assert(!oxn_ffn_edge_bytes(pair, 8 << 20));
}
