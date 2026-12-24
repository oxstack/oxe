/* SPDX-License-Identifier: MIT */
#ifndef OXN_REDUCE_H
#define OXN_REDUCE_H
#include "oxn_check.h"

/* One 128-byte descriptor per token. Eight route-order byte offsets
 * into standard HMX Y (bit zero selects the odd row), then eight FP32
 * weights. Each 32-column tile contains 16 interleaved row pairs. */
struct oxn_routes {
    uint32_t pair[8];
    float weight[8];
    uint32_t pad[16];
};
_Static_assert(sizeof(struct oxn_routes) == 128, "route stride");

static inline int oxn_reduce_valid(const uint32_t *a, const struct oxn_slot_view *s) {
    return a[0] < OXN_MAX_SLOTS && a[1] < OXN_MAX_SLOTS && a[2] < OXN_MAX_SLOTS &&
           a[0] != a[2] && a[1] != a[2] && a[3] && a[3] <= 2048 &&
           s[a[0]].bytes >= 63*2048 + 128 && s[a[1]].bytes >= a[3]*128 &&
           s[a[2]].bytes >= a[3]*8192;
}
#endif
