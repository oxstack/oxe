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
