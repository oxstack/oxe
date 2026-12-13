// Keep the generated source untouched. Wave 2 supplies the public ABI in oxe_wave2.S.
#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
#define quantize_row_q8_0 oxe_ref_quantize_row_q8_0
#define ggml_vec_dot_q8_0_q8_0_generic oxe_ref_dot_q80
#define ggml_vec_dot_q4_K_q8_K_generic oxe_ref_dot_q4
#define ggml_vec_dot_q6_K_q8_K_generic oxe_ref_dot_q6
#endif
#include "quants_subset.c"
