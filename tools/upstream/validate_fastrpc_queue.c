// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <misc/fastrpc.h>
#include "fastrpc_queue_echo.h"

/* Allow building against pre-RFC Linux headers. */
#ifndef FASTRPC_IOCTL_QUEUE
struct fastrpc_queue {
	uint32_t version, op, handle, method;
	uint64_t addr;
	uint32_t reserved[2];
};
#define FASTRPC_IOCTL_QUEUE _IOW('R', 14, struct fastrpc_queue)
enum { FASTRPC_QUEUE_QUERY, FASTRPC_QUEUE_CREATE, FASTRPC_QUEUE_RUN };
#endif
#ifndef FASTRPC_IOCTL_SET_OPTION
struct fastrpc_ioctl_set_option {
	uint32_t request_id, value, reserved[6];
};
#define FASTRPC_IOCTL_SET_OPTION _IOWR('R', 12, struct fastrpc_ioctl_set_option)
#endif
_Static_assert(sizeof(struct fastrpc_queue) == 32, "ioctl layout");
_Static_assert(__atomic_always_lock_free(4, 0), "native word operations required");

enum { WARM = 64, TRIALS = 4096, SKIP = 77 };
static const uint64_t second = 1000000000;
static volatile sig_atomic_t stopped;

static void interrupt(int sig)
{
	(void)sig;
	stopped = 1;
}

static uint64_t now(void)
{
	struct timespec t;
	if (clock_gettime(CLOCK_MONOTONIC, &t))
		abort();
	return t.tv_sec * second + t.tv_nsec;
}

static int expired(void *p)
{
	return stopped || now() >= *(uint64_t *)p;
}

/* Host hooks require DMA coherent or Normal-NC shared memory. Use the
 * outer-shareable domain on arm64, including reads before slot reuse.
 */
static uint32_t acquire(struct line *l)
{
	uint32_t t = __atomic_load_n(&l->ticket, __ATOMIC_ACQUIRE);
#ifdef __aarch64__
	__asm__ volatile("dmb oshld" ::: "memory");
#endif
	return t;
}

static void publish(struct line *l, uint32_t t)
{
#ifdef __aarch64__
	__asm__ volatile("dmb osh" ::: "memory");
#endif
	__atomic_store_n(&l->ticket, t, __ATOMIC_RELEASE);
}

static int fd_count(void)
{
	DIR *d = opendir("/proc/self/fd");
	int n = 0;
	if (!d)
		return -1;
	errno = 0;
	while (readdir(d))
		n++;
	int err = errno;
	return closedir(d) || err ? -1 : n;
}

static int compare(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return (x > y) - (x < y);
}

static void report(const char *name, uint64_t *ns)
{
	qsort(ns, TRIALS, sizeof(*ns), compare);
	printf("%s n=%d bytes=%d RTT us p50=%.3f p95=%.3f p99=%.3f\n", name, TRIALS, BYTES,
	       ns[TRIALS / 2] / 1e3, ns[TRIALS * 95 / 100] / 1e3, ns[TRIALS * 99 / 100] / 1e3);
}

static void pattern(uint8_t *data, uint32_t t)
{
	for (unsigned i = 0; i < BYTES; i++) {
		t = t * 1664525u + 1013904223u;
		data[i] = t >> 24;
	}
}

static int stock(int fd, uint32_t handle, const char *name)
{
	uint8_t input[BYTES], output[BYTES];
	struct fastrpc_invoke_args args[] = {{.ptr = (uintptr_t)input, .length = BYTES, .fd = -1},
					     {.ptr = (uintptr_t)output, .length = BYTES, .fd = -1}};
	struct fastrpc_invoke inv = {.handle = handle, .sc = 0x01010100, .args = (uintptr_t)args};
	uint64_t ns[TRIALS];
	for (unsigned i = 0; i < WARM + TRIALS; i++) {
		pattern(input, i + 1);
		memset(output, 0, BYTES);
		uint64_t start = now();
		if (stopped || ioctl(fd, FASTRPC_IOCTL_INVOKE, &inv)) {
			perror("stock invoke interrupted or failed");
			return 1;
		}
		uint64_t end = now();
		if (memcmp(input, output, BYTES)) {
			fprintf(stderr, "stock mismatch at %u\n", i);
			return 1;
		}
		if (i >= WARM)
			ns[i - WARM] = end - start;
	}
	report(name, ns);
	return 0;
}

struct worker {
	struct ring *ring;
	int fd;
	uint32_t handle;
	uint64_t deadline;
	atomic_bool done;
	int result;
};

static void *serve(void *arg)
{
	struct worker *w = arg;
	if (w->fd < 0) {
		struct service_ops ops = {acquire, publish, expired, &w->deadline};
		w->result = echo_epoch(w->ring, sizeof(*w->ring), &ops);
	} else {
		struct fastrpc_queue run = {.version = 1,
					    .op = FASTRPC_QUEUE_RUN,
					    .handle = w->handle,
					    .method = 2,
					    .addr = (uintptr_t)w->ring};
		w->result = ioctl(w->fd, FASTRPC_IOCTL_QUEUE, &run);
		if (w->result)
			perror("queue run");
	}
	atomic_store(&w->done, 1);
	return NULL;
}

static int wait_ticket(struct worker *w, struct line *reply, uint32_t previous, uint32_t target)
{
	for (;;) {
		uint32_t seen = acquire(reply);
		if (seen == target)
			return 0;
		if (seen != previous || expired(&w->deadline))
			return 1;
		/* STOP can be published between the first load and thread exit. */
		if (atomic_load(&w->done))
			return acquire(reply) != target;
	}
}

static int exchange(struct worker *w, uint32_t t, uint32_t n, uint64_t *ns)
{
	struct slot *s = &w->ring->slots[(t - 1) % DEPTH];
	struct line *req = &s->request, *reply = &s->reply;
	uint32_t op = n ? ECHO : STOP;
	uint32_t previous = t > DEPTH ? t - DEPTH : (t == 1 ? QUEUE_READY : 0);
	uint8_t input[BYTES];
	if (expired(&w->deadline) || atomic_load(&w->done))
		return 1;
	pattern(input, t);
	uint64_t start = now();
	req->version = 1;
	req->op = op;
	req->size = n;
	memcpy(req->data, input, n);
	publish(req, t);
	if (wait_ticket(w, reply, previous, t))
		return 1;
	uint8_t output[BYTES];
	memcpy(output, reply->data, n);
	*ns = now() - start;
	return reply->version != 1 || reply->op != op || reply->size != n ||
	       memcmp(input, output, n);
}

static int check_rejections(int fd, uint32_t handle, struct ring *r)
{
	struct fastrpc_queue q = {.version = 1, .op = FASTRPC_QUEUE_CREATE};
	if (ioctl(fd, FASTRPC_IOCTL_QUEUE, &q) != -1 || errno != EBUSY)
		return 1;
	q.op = FASTRPC_QUEUE_RUN;
	q.handle = handle;
	q.method = 2;
	q.addr = (uintptr_t)r + 1;
	if (ioctl(fd, FASTRPC_IOCTL_QUEUE, &q) != -1 || errno != EFAULT)
		return 1;
	q.reserved[0] = 1;
	return ioctl(fd, FASTRPC_IOCTL_QUEUE, &q) != -1 || errno != EINVAL;
}

static int queue_test(int fd, uint32_t handle)
{
	const long page = sysconf(_SC_PAGESIZE);
	if (page <= 0)
		return 1;
	size_t len = (sizeof(struct ring) + page - 1) / page * page;
	struct fastrpc_queue create = {.version = 1, .op = FASTRPC_QUEUE_CREATE};
	if (fd >= 0 && ioctl(fd, FASTRPC_IOCTL_QUEUE, &create)) {
		perror("queue create");
		return 1;
	}
	struct ring *r = mmap(NULL, len, PROT_READ | PROT_WRITE,
			      MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0), fd, 0);
	if (r == MAP_FAILED) {
		perror("queue mmap");
		return 1;
	}
	struct worker w = {.ring = r, .fd = fd, .handle = handle, .deadline = now() + 2 * second};
	pthread_t thread;
	int fail = 1;
	uint64_t ns[TRIALS], elapsed;
	uint32_t t = 1;
	if (fd >= 0 && check_rejections(fd, handle, r)) {
		fprintf(stderr, "queue ABI rejection checks failed\n");
		goto unmap;
	}
	if (pthread_create(&thread, NULL, serve, &w))
		goto unmap;
	if (wait_ticket(&w, &r->slots[0].reply, 0, QUEUE_READY)) {
		fprintf(stderr, "service readiness failed\n");
		goto join;
	}
	for (; t <= WARM + TRIALS; t++) {
		uint32_t n = fd < 0 ? 1 + t % BYTES : BYTES;
		if (exchange(&w, t, n, &elapsed))
			goto join;
		if (t > WARM)
			ns[t - WARM - 1] = elapsed;
	}
	fail = exchange(&w, t, 0, &elapsed);
join:
	if (pthread_timedjoin_np(thread, NULL, &(struct timespec){.tv_sec = time(NULL) + 4})) {
		/* Interrupt the synchronous ioctl. Never unmap under a running caller. */
		pthread_kill(thread, SIGUSR1);
		if (pthread_join(thread, NULL))
			abort();
		fail = 1;
	}
	if (fail || w.result) {
		fprintf(stderr, "queue failed at ticket %u, worker=%d\n", t, w.result);
		fail = 1;
	} else if (fd >= 0) {
		report("persistent hot", ns);
	}
unmap:
	return munmap(r, len) || fail;
}

static int offline(void)
{
	static struct ring r;
	uint64_t end = now() + second;
	struct service_ops ops = {acquire, publish, expired, &end};
	struct line *req = &r.slots[0].request;
	req->version = 1;
	req->op = ECHO;
	req->size = BYTES + 1;
	publish(req, 1);
	if (!echo_epoch(&r, sizeof(r), &ops) || !echo_epoch(&r, sizeof(r) - 1, &ops))
		return 1;
	publish(req, 2);
	if (!echo_epoch(&r, sizeof(r), &ops))
		return 1;
	end = 0;
	publish(req, 0);
	if (!echo_epoch(&r, sizeof(r), &ops))
		return 1;

	/* All 64 slots outstanding. The producer may reuse none until ack. */
	end = now() + second;
	for (unsigned i = 0; i < DEPTH; i++) {
		req = &r.slots[i].request;
		req->version = 1;
		req->op = i == DEPTH - 1 ? STOP : ECHO;
		req->size = req->op == STOP ? 0 : BYTES;
		pattern(req->data, i + 1);
		publish(req, i + 1);
	}
	if (echo_epoch(&r, sizeof(r), &ops))
		return 1;
	for (unsigned i = 0; i < DEPTH; i++) {
		struct line *reply = &r.slots[i].reply;
		req = &r.slots[i].request;
		if (acquire(reply) != i + 1 || reply->size != req->size || reply->op != req->op ||
		    memcmp(req->data, reply->data, req->size))
			return 1;
	}
	for (int i = 0; i < 8; i++)
		if (queue_test(-1, 0))
			return 1;
	puts("host-only PASS: 8 epochs, lengths 1..112, wrap, full, STOP, malformed and timeout");
	return 0;
}

static int probe(int fd)
{
	struct fastrpc_queue q = {.version = 1, .op = FASTRPC_QUEUE_QUERY};
	if (!ioctl(fd, FASTRPC_IOCTL_QUEUE, &q)) {
		puts("queue v1 available (service and coherency untested)");
		return 0;
	}
	if (errno == ENOTTY || errno == EOPNOTSUPP) {
		puts(errno == ENOTTY ? "queue ioctl absent (stock ABI)"
				     : "queue platform unsupported");
		return SKIP;
	}
	perror("queue query");
	return 1;
}

static int live(int fd, uint32_t handle)
{
	int status = probe(fd);
	if (status == 1)
		return 1;
	struct fastrpc_ioctl_set_option opt = {.request_id = 1};
	if (ioctl(fd, FASTRPC_IOCTL_SET_OPTION, &opt)) {
		if (errno != ENOTTY && errno != EOPNOTSUPP) {
			perror("poll disable");
			return 1;
		}
		return stock(fd, handle, "stock default") ? 1 : SKIP;
	}
	if (stock(fd, handle, "stock interrupt"))
		return 1;
	opt.value = 1;
	if (ioctl(fd, FASTRPC_IOCTL_SET_OPTION, &opt)) {
		perror("poll enable");
		return 1;
	}
	if (stock(fd, handle, "stock poll"))
		return 1;
	return status == SKIP ? SKIP : queue_test(fd, handle);
}

static int number(const char *s, unsigned long limit, unsigned long *out)
{
	char *end;
	errno = 0;
	*out = strtoul(s, &end, 0);
	return errno || *end || end == s || s[0] == '-' || *out > limit;
}

int main(int argc, char **argv)
{
	struct sigaction sa = {.sa_handler = interrupt};
	sigemptyset(&sa.sa_mask);
	if (sigaction(SIGUSR1, &sa, NULL) || sigaction(SIGINT, &sa, NULL) ||
	    sigaction(SIGTERM, &sa, NULL))
		return 1;
	int before = fd_count(), status, fd = -1;
	unsigned long f, h;
	if (before < 0)
		return 1;
	if (argc == 2 && !strcmp(argv[1], "--offline")) {
		status = offline();
	} else if (argc == 3 && !strcmp(argv[1], "--probe")) {
		fd = open(argv[2], O_RDWR | O_CLOEXEC);
		if (fd < 0) {
			int err = errno;
			perror(argv[2]);
			return err == ENOENT ? SKIP : 1;
		}
		status = probe(fd);
	} else if (argc == 4 && !strcmp(argv[1], "--live") && !number(argv[2], INT_MAX, &f) &&
		   f >= 3 && !number(argv[3], UINT32_MAX, &h) && h > 20 && fcntl(f, F_GETFD) >= 0) {
		fd = f;
		before--; /* caller transfers the dedicated FastRPC file */
		status = live(fd, h);
	} else {
		fprintf(stderr, "usage: %s --offline | --probe DEVICE | --live FD HANDLE\n",
			argv[0]);
		return 2;
	}
	if ((fd >= 0 && close(fd)) || fd_count() != before) {
		fprintf(stderr, "fd teardown failed\n");
		return 1;
	}
	puts("process fd count restored");
	return status;
}
