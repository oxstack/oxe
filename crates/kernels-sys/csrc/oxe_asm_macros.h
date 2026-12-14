#pragma once
// The assembler expands \name after preprocessing, so prefix it literally.
#ifdef __APPLE__
#define OXE_SYM(name) _##name
#define OXE_FUNC_BEGIN(name) .globl _##name
#define OXE_FUNC_END(name)
#define OXE_STACK_NOTE
#else
#define OXE_SYM(name) name
#define OXE_FUNC_BEGIN(name) .global name ; .type name,%function
#define OXE_FUNC_END(name) .size name,.-name
#define OXE_STACK_NOTE .section .note.GNU-stack,"",%progbits
#endif
