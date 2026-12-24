#pragma once
#include <cstdint>
struct ggml_tensor;

// Populated synchronously by the owner of each fully resident expert pool.
// No mapping is retained after the graph call returns.
struct ExpertView {
    void *base;
    uint32_t slot, gate, gate_format, down_format;
    uint32_t offsets[256];
    uint32_t window_preview, slru_mb;
    void *buffer,*residency;
};
struct RecurrentLayer {
    ggml_tensor *norm[2], *down[2], *up[2], *inject[2];
    ggml_tensor *qkv, *z, *conv, *dt, *a, *beta, *alpha, *g_norm, *proj;
    ggml_tensor *router, *shared_scale, *shared_gate, *shared_up, *shared_down;
    ggml_tensor *history;
    float *state;
    ExpertView experts;
    int tap;
    ggml_tensor *query,*key,*value,*q_norm,*k_norm,*iq,*ik,*iq_norm,*ik_norm;
    ggml_tensor *kc,*vc,*pk,*tail;
};
struct PleView {
    ggml_tensor *key,*value,*kn,*qn,*cn,*conv,*hist;
    // Synchronous callback drains PLE I/O at layer zero or before step submission.
    void *context;
    bool (*gather)(void *,float *);
};
extern "C" bool fg_metal_chain(RecurrentLayer *, unsigned, unsigned, unsigned, const PleView *,
                                const float *, float *, bool, float *, unsigned, unsigned, unsigned);

struct MetalStep;
bool fg_metal_step_supported();
struct MetalPle;
MetalPle *fg_prepare_metal_ple(ggml_tensor *,uint64_t);
void fg_free_metal_ple(MetalPle *);
bool fg_ple_ready(MetalPle *,const int32_t *,unsigned);
// Borrowed only for one synchronous packed step. Each span owns
// independent recurrent, PLE, index and attention history.
struct ChatHead {
    int32_t *winners;
    unsigned count, rows[16], base[16];
    MetalStep **steps[16];
    RecurrentLayer *layers[16];
    ggml_tensor *history[16];
    float *outputs[16], *hidden[16];
};
struct StepIn {
    unsigned pos, rows;
    const int32_t *tokens;
    const float *embedding;
    ggml_tensor *norm,*down,*up,*head;
    double gather_ms;
    const int32_t *parents;
    MetalPle *table;
    const int32_t *pleRows;
    bool forceOwnedKv, auditHead, certHead, earlyHead;
    unsigned sampleK;
    bool isolate;
    ChatHead *chats;
    bool relaxed;
    float tau, solo;
    unsigned minK, edgeFirst, edgeLast;
    float *taps;
    unsigned tapCount, tapMode;
};
struct StepOut {
    const float *logits, *hidden, *watched;
    const int32_t *winners;
    uint32_t evaluated;
    const uint32_t *hits;
    const float *second;
};
bool fg_metal_step(MetalStep *&,RecurrentLayer *,const PleView &,const StepIn &,StepOut &,bool &submitted);
bool fg_step_copy_head(MetalStep *, unsigned, float *);
void fg_step_free(MetalStep *);
void fg_step_compact(MetalStep *,const int32_t *,unsigned);
void fg_step_accept(MetalStep *,unsigned);
void fg_step_finish(MetalStep *,ggml_tensor *const *bank0);
