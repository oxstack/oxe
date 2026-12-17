#pragma once
#include <cstddef>
#include <cstdint>

// Immutable per-model mapping. Source is Q6_K or Q5_K 8x8 repack.
// Q5_K borrows the source until close. Both have exactly 2048 columns.
// A null handle or failed selection always means use exhaustive GEMV.
struct OxePlane;
struct OxeHit { float score; int id; };
extern "C" OxePlane *oxe_plane_open(const void *packed, size_t bytes, int rows);
extern "C" void oxe_plane_close(OxePlane *head);
// acts[nl] point to eight Q8_K blocks each. hits[nl*k] is lane-major.
// watch[nw] contains global token IDs, parents[nw] are dense lane indices.
extern "C" bool oxe_plane_topk(const OxePlane *head, int begin, int end, const void *const *acts,
                               int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw);
// Only for partitions merged over the entire vocabulary with identical
// queries. A worker can skip rows below another worker's exact kth score.
// Only the merged top k is exact. Watched scores are always exact.
extern "C" bool oxe_plane_topk_global(const OxePlane *head, int begin, int end, const void *const *acts,
                               int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw);
