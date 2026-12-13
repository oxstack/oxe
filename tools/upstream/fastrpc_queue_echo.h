// SPDX-License-Identifier: MIT
#ifndef FASTRPC_QUEUE_ECHO_H
#define FASTRPC_QUEUE_ECHO_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Little endian, one writer per line, one producer and one consumer.
 * The lead is at most 64 tickets. Retire before ticket wrap.
 */
enum { DEPTH = 64, BYTES = 112, ECHO = 1, STOP = 2, MAX_TICKET = 65536 };
#define QUEUE_READY UINT32_MAX
struct line {
	_Alignas(128) uint32_t ticket;
	uint32_t version, op, size;
	uint8_t data[BYTES];
};
struct slot {
	struct line request, reply;
};
struct ring {
	struct slot slots[DEPTH];
};
_Static_assert(sizeof(struct line) == 128 && sizeof(struct ring) == 16384, "wire layout");

/* Platform hooks must acquire the entire line after observing publication
 * and release all data before making ticket visible. Each poll must be
 * fresh even on a non-snooping DSP. expired() bounds the whole invocation.
 */
struct service_ops {
	uint32_t (*acquire)(struct line *);
	void (*publish)(struct line *, uint32_t);
	int (*expired)(void *);
	void *clock;
};

/* Dynamic method 1, one input and one output. */
static inline int echo_bytes(const void *in, size_t len, void *out, size_t capacity)
{
	if (!len || len > BYTES || capacity != len)
		return -1;
	memcpy(out, in, len);
	return 0;
}

/* Dynamic method 2, one writable, directly mapped argument. Never retain it. */
static inline int echo_epoch(void *buf, size_t len, const struct service_ops *ops)
{
	struct ring *r = buf;

	if (len != sizeof(*r) || !buf || (uintptr_t)buf % _Alignof(struct ring))
		return -1;
	/* The producer must see this before writing into the output mapping. */
	if (ops->expired(ops->clock))
		return -1;
	ops->publish(&r->slots[0].reply, QUEUE_READY);
	for (uint32_t t = 1; t <= MAX_TICKET; t++) {
		struct slot *s = &r->slots[(t - 1) % DEPTH];
		struct line *in = &s->request, *out = &s->reply;
		uint32_t seen;

		do {
			if (ops->expired(ops->clock))
				return -1;
			seen = ops->acquire(in);
			if (seen != t && seen != (t > DEPTH ? t - DEPTH : 0))
				return -1;
		} while (seen != t);

		const uint32_t op = in->op, n = in->size;
		if (in->version != 1 || (op != ECHO && op != STOP) ||
		    (op == STOP ? n != 0 : echo_bytes(in->data, n, out->data, n)))
			return -1;
		out->version = 1;
		out->op = op;
		out->size = n;
		ops->publish(out, t);
		if (op == STOP)
			return 0;
	}
	return -1;
}
#endif
