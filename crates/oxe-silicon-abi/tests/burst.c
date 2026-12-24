// C-only SPSC and cancellation test. The last submission is forced to
// stall after its first publication so cancellation is always mid-burst.
#include "oxe_engine.h"
#include <pthread.h>
#include <stdio.h>
#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
#define STORE(x, y) __atomic_store_n(&(x), (y), __ATOMIC_RELEASE)
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "burst assertion line %d\n", __LINE__);                  \
      __builtin_trap();                                                        \
    }                                                                          \
  } while (0)
enum { N = 1024 * 64 };
static OxeBurstRing ring;
static const OxeCommand plan[] = {{OP_RESIDUAL_ADD, 4, 0, 2, 2, 0},
                                  {OP_BARRIER, 0, 0, 0, 0, 0},
                                  {OP_ARGMAX, 0, 4, 0, 2, 0},
                                  {OP_EMIT_TOKEN, 0, 0, 0, 0, 0}};
static void *produce(void *ctx) {
  float arena[6] = {-3, 1, 1, 2};
  for (unsigned i = 0; i < N / 64; i++)
    CHECK(oxe_team_run(ctx, &ring, plan, 4, 64, arena, NULL) == 0);
  CHECK(arena[4] == -2 && arena[5] == 3);
  // Leave one slot available before the final 64-step request.
  for (int i = 0; i < 4; i++)
    CHECK(oxe_team_run(ctx, &ring, plan, 4, i == 3 ? 63 : 64, arena, NULL) ==
          0);
  CHECK(oxe_team_run(ctx, &ring, plan, 4, 64, arena, NULL) == OXE_CANCELLED);
  return NULL;
}
int main(void) {
  OxeTeam *team = oxe_team_create(5);
  CHECK(team);
  OxeLayer stage = {1, 1, 2, 2};
  float data[11] = {1, 1, 1, 2, 1, 0, 3, 4};
  CHECK(oxe_team_layer(NULL, &stage, data, 11) == OXE_INVALID);
  CHECK(oxe_team_layer(team, NULL, data, 11) == OXE_INVALID);
  CHECK(oxe_team_layer(team, &stage, NULL, 11) == OXE_INVALID);
  CHECK(oxe_team_layer(team, &stage, data, 10) == OXE_INVALID);
  CHECK(oxe_team_layer(team, &stage, data, 11) == 0);
  CHECK(data[9] > 3.99f && data[10] > 5.99f);
  unsigned r = UINT32_MAX - 37;
  ring.write_idx = ring.read_idx = r;
  pthread_t producer;
  CHECK(!pthread_create(&producer, NULL, produce, team));
  for (unsigned i = 0; i < N; i++) {
    while (LOAD(ring.write_idx) == r) {
    }
    CHECK(ring.entries[r % OXE_RING_CAPACITY].token_id == 1);
    STORE(ring.read_idx, ++r);
  }
  while (LOAD(ring.write_idx) - r < OXE_RING_CAPACITY) {
  }
  STORE(ring.stop_flag, 1);
  CHECK(!pthread_join(producer, NULL));
  oxe_team_destroy(team);
  puts("C burst wraparound and cancellation passed");
}
