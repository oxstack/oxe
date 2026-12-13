// Exercise the actual internal score tile without linking the graph runtime.
#include "pf_attn.cpp"

extern "C" void score(int n, const __fp16 **x, const __fp16 **y, float *out) {
    dot_f16_4x4(n, x, y, out);
}
