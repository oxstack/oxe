// Keep ZA ownership separate from the baseline feature probe.
#include <arm_sme.h>
#include <stddef.h>

extern void lab_panel_za(const void *, const void *, float *, size_t, size_t,
                         size_t, size_t) __arm_out("za");

__arm_new("za") void lab_panel(const void *a, const void *w, float *out,
                               size_t blocks, size_t panels, size_t lanes, size_t stride) {
    lab_panel_za(a, w, out, blocks, panels, lanes, stride);
}
