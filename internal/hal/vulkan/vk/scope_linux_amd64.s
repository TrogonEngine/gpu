//go:build trogonnative && !android

// SPDX-License-Identifier: MIT

#include "textflag.h"

// SysV: (fn, cb, buffer, offset, remaining, stride). Keep the loop state in
// callee-saved registers. Preserve the native caller's frame and alignment.
TEXT indirectScope<>(SB), NOSPLIT|NOFRAME, $0
    PUSHQ BP
    MOVQ SP, BP
    PUSHQ BX
    PUSHQ R12
    PUSHQ R13
    PUSHQ R14
    PUSHQ R15
    SUBQ $8, SP
    MOVQ DI, R12
    MOVQ SI, R13
    MOVQ DX, R14
    MOVQ CX, R15
    MOVQ R8, BX
    MOVQ R9, (SP)
next:
    MOVQ R13, DI
    MOVQ R14, SI
    MOVQ R15, DX
    MOVL $1, CX
    MOVQ (SP), R8
    CALL R12
    ADDQ (SP), R15
    DECQ BX
    JNZ next
    ADDQ $8, SP
    POPQ R15
    POPQ R14
    POPQ R13
    POPQ R12
    POPQ BX
    POPQ BP
    XORL AX, AX
    RET

GLOBL ·indirectScopePC(SB), NOPTR|RODATA, $8
DATA ·indirectScopePC(SB)/8, $indirectScope<>(SB)
