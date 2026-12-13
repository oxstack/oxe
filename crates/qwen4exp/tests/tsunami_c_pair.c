#include "pf_expert_down.c"

void pair_tile(const int8_t *x, const int8_t *w, size_t pairs, const float *dx, const float *dw, float *out) {
    pf_tile8x4_pair(x, w, pairs, dx, dw, out);
}
