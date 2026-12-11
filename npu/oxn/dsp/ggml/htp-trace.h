/* SPDX-License-Identifier: MIT
 * oxn stub for ggml-hexagon's htp-trace.h: tracing compiled out.
 * Only what the vendored dma-queue.{h,c} needs. Written for oxn (not a copy).
 */
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <stdint.h>
#define HTP_TRACE_EVT_DMA 0
struct htp_thread_trace { uint32_t count; uint32_t max_events; void * events; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, uint16_t id, uint16_t info) { (void) tr; (void) id; (void) info; }
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, uint16_t id, uint16_t info) { (void) tr; (void) id; (void) info; }
#endif
