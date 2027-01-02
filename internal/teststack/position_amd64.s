// SPDX-License-Identifier: MIT

#include "textflag.h"

TEXT ·Position(SB), NOSPLIT|NOFRAME, $0-8
	MOVQ SP, AX
	MOVQ AX, ret+0(FP)
	RET
