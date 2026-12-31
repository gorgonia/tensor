//go:build arm64 && !noasm

#include "textflag.h"

// The assembler of older versions of Go doesn't know these instructions.
// FMLA: Vd.4S += Vn.4S * Vm.S[i]
#define FMLA(i, m, n, d) WORD $(0x4F801000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))
// FADD: Vd.4S = Vn.4S + Vm.4S
#define FADD(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))

// func kernel(k int, a, b, c *float32, ldc int)
//
// The loop ends when k gets to 0, so it has to be at least 1.
//
// V8-V31 hold the 8 rows of the result, V0-V2 a row of b, and V3-V4 a column of a.
TEXT ·kernel(SB), NOSPLIT, $0-40
	MOVD k+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	LSL  $2, R4
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

loop:
	VLD1.P 48(R2), [V0.S4, V1.S4, V2.S4]
	VLD1.P 32(R1), [V3.S4, V4.S4]
	FMLA(0, 3, 0, 8); FMLA(0, 3, 1, 9); FMLA(0, 3, 2, 10)
	FMLA(1, 3, 0, 11); FMLA(1, 3, 1, 12); FMLA(1, 3, 2, 13)
	FMLA(2, 3, 0, 14); FMLA(2, 3, 1, 15); FMLA(2, 3, 2, 16)
	FMLA(3, 3, 0, 17); FMLA(3, 3, 1, 18); FMLA(3, 3, 2, 19)
	FMLA(0, 4, 0, 20); FMLA(0, 4, 1, 21); FMLA(0, 4, 2, 22)
	FMLA(1, 4, 0, 23); FMLA(1, 4, 1, 24); FMLA(1, 4, 2, 25)
	FMLA(2, 4, 0, 26); FMLA(2, 4, 1, 27); FMLA(2, 4, 2, 28)
	FMLA(3, 4, 0, 29); FMLA(3, 4, 1, 30); FMLA(3, 4, 2, 31)
	SUBS   $1, R0
	BNE    loop

	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 8, 0); FADD(1, 9, 1); FADD(2, 10, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 11, 0); FADD(1, 12, 1); FADD(2, 13, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 14, 0); FADD(1, 15, 1); FADD(2, 16, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 17, 0); FADD(1, 18, 1); FADD(2, 19, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 20, 0); FADD(1, 21, 1); FADD(2, 22, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 23, 0); FADD(1, 24, 1); FADD(2, 25, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 26, 0); FADD(1, 27, 1); FADD(2, 28, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	FADD(0, 29, 0); FADD(1, 30, 1); FADD(2, 31, 2)
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	RET
