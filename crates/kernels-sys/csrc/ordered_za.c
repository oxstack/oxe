// Let ACLE preserve any dormant ZA state. Assembly changes SM only.
#include <arm_sme.h>
#include <stddef.h>

extern int oxe_za_exact(const float *, const float *, float *, size_t, size_t, size_t, float *) __arm_out("za");
extern int oxe_za_bfloat(const uint32_t *, const uint32_t *, float *, size_t, size_t, size_t) __arm_out("za");

__arm_new("za") int oxe_sme_exact(const float *a, const float *b, float *y, size_t k, size_t n,
                                  size_t m, float *tmp) {
    return oxe_za_exact(a, b, y, k, n, m, tmp);
}

__arm_new("za") int oxe_sme_bfloat(const uint32_t *a, const uint32_t *b, float *y,
                                   size_t k, size_t n, size_t m) {
    return oxe_za_bfloat(a, b, y, k, n, m);
}
