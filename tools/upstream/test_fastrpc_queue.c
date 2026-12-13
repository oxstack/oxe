// SPDX-License-Identifier: MIT
/* Exercise the command-line client without allowing any real device ioctl. */
#define main client_main
#include "validate_fastrpc_queue.c"
#undef main
#include <assert.h>
#include <stdarg.h>

enum scenario {
	QUEUE_OK,
	STOCK_ONLY,
	NO_POLL,
	BAD_STOCK,
	NO_READY,
	BAD_QUEUE,
	BAD_TICKET,
	RUN_FAILED,
};
static enum scenario scenario;
static int created, invokes, runs, options;

static int mock_run(struct ring *ring)
{
	uint64_t deadline = now() + 2 * second;
	struct service_ops ops = {acquire, publish, expired, &deadline};
	struct slot *s = &ring->slots[0];

	assert(!acquire(&s->request));
	if (scenario == RUN_FAILED) {
		errno = EPIPE;
		return -1;
	}
	if (scenario == NO_READY)
		return 0;
	if (scenario != BAD_QUEUE && scenario != BAD_TICKET)
		return echo_epoch(ring, sizeof(*ring), &ops);

	publish(&s->reply, QUEUE_READY);
	while (acquire(&s->request) != 1)
		assert(!expired(&deadline));
	assert(s->request.op == ECHO && s->request.size == BYTES);
	s->reply.version = 1;
	s->reply.op = ECHO;
	s->reply.size = BYTES;
	memcpy(s->reply.data, s->request.data, BYTES);
	if (scenario == BAD_QUEUE)
		s->reply.data[BYTES - 1] ^= 1;
	publish(&s->reply, scenario == BAD_TICKET ? 2 : 1);
	return 0;
}

static int mock_queue(int fd, struct fastrpc_queue *q)
{
	if (scenario == STOCK_ONLY || scenario == NO_POLL) {
		errno = ENOTTY;
		return -1;
	}
	assert(q->version == 1);
	if (q->reserved[0] || q->reserved[1]) {
		errno = EINVAL;
		return -1;
	}
	if (q->op == FASTRPC_QUEUE_QUERY)
		return 0;
	long page = sysconf(_SC_PAGESIZE);
	assert(page > 0);
	if (q->op == FASTRPC_QUEUE_CREATE) {
		if (created++) {
			errno = EBUSY;
			return -1;
		}
		return ftruncate(fd, (sizeof(struct ring) + page - 1) / page * page);
	}
	assert(created && q->op == FASTRPC_QUEUE_RUN && q->method == 2 && q->handle == 21);
	if (q->addr % page) {
		errno = EFAULT;
		return -1;
	}
	runs++;
	return mock_run((struct ring *)(uintptr_t)q->addr);
}

int __wrap_ioctl(int fd, unsigned long cmd, ...)
{
	va_list args;
	va_start(args, cmd);
	if (cmd == FASTRPC_IOCTL_QUEUE) {
		struct fastrpc_queue *q = va_arg(args, struct fastrpc_queue *);
		va_end(args);
		return mock_queue(fd, q);
	}
	if (cmd == FASTRPC_IOCTL_SET_OPTION) {
		struct fastrpc_ioctl_set_option *opt =
		    va_arg(args, struct fastrpc_ioctl_set_option *);
		va_end(args);
		if (scenario == NO_POLL) {
			errno = ENOTTY;
			return -1;
		}
		assert(opt->request_id == 1 && opt->value == (unsigned)options);
		options++;
		return 0;
	}
	assert(cmd == FASTRPC_IOCTL_INVOKE);
	struct fastrpc_invoke *inv = va_arg(args, struct fastrpc_invoke *);
	va_end(args);
	assert(inv->handle == 21 && inv->sc == 0x01010100);
	struct fastrpc_invoke_args *a = (void *)(uintptr_t)inv->args;
	assert(a[0].fd == -1 && a[1].fd == -1 && a[0].length == BYTES && a[1].length == BYTES);
	invokes++;
	uint8_t *out = (void *)(uintptr_t)a[1].ptr;
	memcpy(out, (const void *)(uintptr_t)a[0].ptr, BYTES);
	if (scenario == BAD_STOCK)
		out[BYTES - 1] ^= 1;
	return 0;
}

static void check(enum scenario test, int expected, int stock_calls, int queue_calls)
{
	int start = fd_count();
	int fd = memfd_create("queue-test", MFD_CLOEXEC);
	char id[32];
	char *args[] = {"test", "--live", id, "21", NULL};

	assert(start >= 0 && fd >= 3);
	snprintf(id, sizeof(id), "%d", fd);
	scenario = test;
	created = invokes = runs = options = 0;
	assert(client_main(4, args) == expected);
	assert(invokes == stock_calls && runs == queue_calls);
	assert(created == 2 * queue_calls);
	assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
	assert(fd_count() == start);
}

int main(void)
{
	const int samples = WARM + TRIALS;
	check(QUEUE_OK, 0, 2 * samples, 1);
	check(STOCK_ONLY, SKIP, 2 * samples, 0);
	check(NO_POLL, SKIP, samples, 0);
	check(BAD_STOCK, 1, 1, 0);
	check(NO_READY, 1, 2 * samples, 1);
	check(BAD_QUEUE, 1, 2 * samples, 1);
	check(BAD_TICKET, 1, 2 * samples, 1);
	check(RUN_FAILED, 1, 2 * samples, 1);
	return 0;
}
