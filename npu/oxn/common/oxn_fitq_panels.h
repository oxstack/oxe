/* SPDX-License-Identifier: MIT */
#pragma once
enum { FITQ_ROW_BYTES = 2 * 128 + (2 * 3 + 4) * 256 };
static inline unsigned fitq_scratch(unsigned panels) {
    return FITQ_MIN_VTCM + (panels - 1) * 64 * FITQ_ROW_BYTES;
}

/* DSP-private extension of the job. Each M64 panel retains its own
 * activation metadata and gate/up layout across the shared K loop. */
struct fitq_panels {
    struct fitq_job *job;
    unsigned count, input_bytes, output_words, history_bytes;
};
void oxn_hvx_w8a8_fitq_panels(void *, uint32_t, uint32_t);
