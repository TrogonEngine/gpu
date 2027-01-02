// SPDX-License-Identifier: MIT

#include "textflag.h"

TEXT ·Position(SB), NOSPLIT|NOFRAME, $0-8
	MOVD RSP, R0
	MOVD R0, ret+0(FP)
	RET
