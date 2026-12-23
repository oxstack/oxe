// Keep fitq_bf16.S usable as raw global_asm! by the Linux device tests.
#ifdef __APPLE__
.set FITQ_DARWIN, 1
#endif
#include "../src/fitq_engine/fitq_bf16.S"
#include "../../kernels-sys/csrc/oxe_asm_macros.h"
OXE_STACK_NOTE
