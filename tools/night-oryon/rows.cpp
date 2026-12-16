#include <algorithm>
#include <arm_neon.h>
#include <cstring>
constexpr int GGML_TYPE_Q2_K = 10;
extern "C" {
#include "rows.inc"
}
