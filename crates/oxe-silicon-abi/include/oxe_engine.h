#pragma once
#include "oxe_silicon_abi.h"
typedef struct OxeTeam OxeTeam;
enum {
  OP_GEMV_FORGED,
  OP_RMSNORM,
  OP_ROPE,
  OP_RESIDUAL_ADD,
  OP_SWIGLU,
  OP_BARRIER,
  OP_ARGMAX,
  OP_EMIT_TOKEN,
  OP_GEMV_F32
};
typedef struct {
  uint32_t op, dst, x, y, n, k;
} OxeCommand;
typedef void (*OxeGemv)(float *, const void *, const void *, int);
OxeTeam *oxe_team_create(unsigned workers);
void oxe_team_destroy(OxeTeam *);
/* Exclusive team, validated disjoint spans. All buffers borrowed through
   return. A forged command requires the matching Q8_0x4 leaf. */
int oxe_team_run(OxeTeam *, OxeBurstRing *, const OxeCommand *, unsigned,
                 unsigned, float *, OxeGemv);

/* One contiguous f32 arena in this order: input[M,K], norm[K], matrix[N,K],
   rotary[M,N] (cos,sin pairs), residual[M,N], scratch[M,K], output[M,N].
   Cluster size groups consecutive team lanes for barrier fan-in. */
typedef struct { uint32_t rows, k, n, cluster; } OxeLayer;
int oxe_team_layer(OxeTeam *, const OxeLayer *, float *, size_t words);
