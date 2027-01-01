//go:build trogonnative && !android

// SPDX-License-Identifier: MIT

#include "textflag.h"

// AAPCS64: (fn, cb, buffer, offset, remaining, stride).
TEXT indirectScope<>(SB), NOSPLIT|NOFRAME, $0
    SUB $64, RSP
    STP (R29,R30), (RSP)
    MOVD RSP, R29
    STP (R19,R20), 16(RSP)
    STP (R21,R22), 32(RSP)
    STP (R23,R24), 48(RSP)
    MOVD R0, R19
    MOVD R1, R20
    MOVD R2, R21
    MOVD R3, R22
    MOVD R4, R23
    MOVD R5, R24
next:
    MOVD R20, R0
    MOVD R21, R1
    MOVD R22, R2
    MOVD $1, R3
    MOVD R24, R4
    CALL (R19)
    ADD R24, R22
    SUB $1, R23
    CBNZ R23, next
    LDP 48(RSP), (R23,R24)
    LDP 32(RSP), (R21,R22)
    LDP 16(RSP), (R19,R20)
    LDP (RSP), (R29,R30)
    ADD $64, RSP
    MOVD $0,R0
    RET

GLOBL ·indirectScopePC(SB), NOPTR|RODATA, $8
DATA ·indirectScopePC(SB)/8, $indirectScope<>(SB)
