// SPDX-License-Identifier: MIT
// Host-only ABI checks. Compile with -I npu/oxn/common and assertions enabled.
#include <assert.h>
#include <stdio.h>
#include "oxn_w8a8.h"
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
