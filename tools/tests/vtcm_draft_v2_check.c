/* Cross-check a Python OXVD02 export with the SDK-free DSP validator. */
#include "oxn_vtcm_draft_v2_check.h"
#include <assert.h>
#include <stdio.h>

static uint8_t blob[128 + VD2_V * 4 + VD2_PAYLOAD];

int main(void) {
    assert(fread(blob, 1, sizeof(blob), stdin) == sizeof(blob));
    uint8_t *p = blob + 128 + VD2_V * 4;
    assert(vd2_valid(p));
    uint32_t crc = 0;
    for (unsigned i = 0; i < 4; i++)
        crc |= (uint32_t)blob[64 + i] << (i * 8);
    assert(oxn_vdraft_fnv1a32(p, VD2_PAYLOAD) == crc);
    p[VD2_W(VD2_D, VD2_H + VD2_D) + 1] = 0x7c;
    assert(!vd2_valid(p));

    uint32_t a[9] = {OXN_VDRAFT_LOAD, 0, 0, VD2_PAYLOAD, 0, 0, 0,
                     OXN_VDRAFT_F_INT4 | OXN_VDRAFT_F_CHECK_CRC, crc};
    uint32_t detail;
    struct oxn_slot_view slots[OXN_MAX_SLOTS] = {{VD2_PAYLOAD}};
    assert(!oxn_vdraft_v2_check(a, slots, VD2_MIN, &detail));
    assert(oxn_vdraft_v2_check(a, slots, VD2_MIN - 1, &detail) == OXN_E_VDRAFT_ARGS);
    a[OXN_VDRAFT_OFF] = 0xffffff80;
    assert(oxn_vdraft_v2_check(a, slots, VD2_MIN, &detail) == OXN_E_VDRAFT_ARGS);
    a[OXN_VDRAFT_OFF] = 0;
    a[OXN_VDRAFT_SUB] = OXN_VDRAFT_STEP;
    a[OXN_VDRAFT_BYTES] = 4096;
    a[OXN_VDRAFT_STEPS] = 4;
    a[OXN_VDRAFT_SEED_TOK] = VD2_V - 1;
    a[OXN_VDRAFT_FLAGS] = OXN_VDRAFT_F_INT4;
    assert(!oxn_vdraft_v2_check(a, slots, VD2_MIN, &detail));
    a[OXN_VDRAFT_SEED_TOK]++;
    assert(oxn_vdraft_v2_check(a, slots, VD2_MIN, &detail) == OXN_E_VDRAFT_ARGS);
}
