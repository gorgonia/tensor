//go:build arm64 && !noasm

#include "textflag.h"

#define FADD(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define FSUB(m, n, d) WORD $(0x4EA0D400 | (m)<<16 | (n)<<5 | (d))
#define FMUL(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d))
#define FMLA(m, n, d) WORD $(0x4E20CC00 | (m)<<16 | (n)<<5 | (d))
#define FMLS(m, n, d) WORD $(0x4EA0CC00 | (m)<<16 | (n)<<5 | (d))
#define FMAX(m, n, d) WORD $(0x4E20F400 | (m)<<16 | (n)<<5 | (d))
#define FRINTN(n, d) WORD $(0x4E218800 | (n)<<5 | (d))
#define FCVTNS(n, d) WORD $(0x4E21A800 | (n)<<5 | (d))
#define FADDP(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d))
#define FMAXP(m, n, d) WORD $(0x6E20F400 | (m)<<16 | (n)<<5 | (d))
// FCMGT: Vd.4S = (Vn.4S > Vm.4S) ? 0xffffffff : 0 (false for NaN)
#define FCMGT(m, n, d) WORD $(0x6EA0E400 | (m)<<16 | (n)<<5 | (d))
// VBIC: Vd.16B = Vn.16B & ~Vm.16B
#define VBIC(m, n, d) WORD $(0x4E601C00 | (m)<<16 | (n)<<5 | (d))

DATA softmaxConst<>+0(SB)/4, $-87.0                // clamp floor before underflow
DATA softmaxConst<>+4(SB)/4, $1.44269504088896341  // 1/log(2)
DATA softmaxConst<>+8(SB)/4, $0.693359375          // log(2) hi
DATA softmaxConst<>+12(SB)/4, $-2.12194440e-4      // log(2) lo
DATA softmaxConst<>+16(SB)/4, $1.0
DATA softmaxConst<>+20(SB)/4, $0.5
DATA softmaxConst<>+24(SB)/4, $0.166666667         // 1/6
DATA softmaxConst<>+28(SB)/4, $0.0416666667        // 1/24
DATA softmaxConst<>+32(SB)/4, $0.00833333333       // 1/120
DATA softmaxConst<>+36(SB)/4, $0.00138888889       // 1/720
GLOBL softmaxConst<>(SB), RODATA|NOPTR, $40

// func softmaxRowF32(n int, out, x *float32)
// Computes out[i] = exp(x[i] - max(x)) / sum(exp(x - max(x))) for n >= 4.
// Caller guarantees n >= 4.
TEXT ·softmaxRowF32(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2

	// Pass 1: find max(x[0:n]) in V16.S4
	MOVD R0, R3
	MOVD R2, R4
	VLD1 (R4), [V16.S4]
	VORR V16.B16, V16.B16, V17.B16
	VORR V16.B16, V16.B16, V18.B16
	VORR V16.B16, V16.B16, V19.B16
	SUBS $16, R3
	BLT  max_tail4

max_loop16:
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMAX(0, 16, 16)
	FMAX(1, 17, 17)
	FMAX(2, 18, 18)
	FMAX(3, 19, 19)
	SUBS $16, R3
	BGE  max_loop16

max_tail4:
	ADDS $12, R3
	BLT  max_reduce

max_loop4:
	VLD1.P 16(R4), [V0.S4]
	FMAX(0, 16, 16)
	SUBS $4, R3
	BGE  max_loop4

max_reduce:
	FMAX(17, 16, 16)
	FMAX(19, 18, 18)
	FMAX(18, 16, 16)
	FMAXP(16, 16, 16)
	FMAXP(16, 16, 16)
	ADDS $4, R3
	BEQ  pass2_init

max_loop1:
	VLD1R.P 4(R4), [V0.S4]
	FMAX(0, 16, 16)
	SUBS $1, R3
	BNE  max_loop1

pass2_init:
	// Load exp constants
	MOVD    $softmaxConst<>(SB), R5
	VLD1R.P 4(R5), [V24.S4] // -87.0
	VLD1R.P 4(R5), [V25.S4] // 1/ln2
	VLD1R.P 4(R5), [V26.S4] // ln2_hi
	VLD1R.P 4(R5), [V27.S4] // ln2_lo
	VLD1R.P 4(R5), [V28.S4] // 1.0
	VLD1R.P 4(R5), [V29.S4] // 0.5
	VLD1R.P 4(R5), [V30.S4] // 1/6
	VLD1R.P 4(R5), [V31.S4] // 1/24
	VLD1R.P 4(R5), [V14.S4] // 1/120
	VLD1R.P 4(R5), [V15.S4] // 1/720

	VEOR V20.B16, V20.B16, V20.B16 // sumExp0
	VEOR V21.B16, V21.B16, V21.B16 // sumExp1
	VEOR V22.B16, V22.B16, V22.B16 // scalar tail sum in F22

	MOVD R0, R3
	MOVD R1, R6
	MOVD R2, R4
	SUBS $8, R3
	BLT  exp_tail4

exp_loop8:
	VLD1.P 32(R4), [V0.S4, V1.S4]
	FSUB(16, 0, 0)
	FSUB(16, 1, 1)
	// V8/V9 = (-87.0 > z), i.e. lanes that underflow (incl. -Inf); false for NaN.
	FCMGT(0, 24, 8)
	FCMGT(1, 24, 9)
	FMAX(24, 0, 0)
	FMAX(24, 1, 1)
	FMUL(25, 0, 2)
	FMUL(25, 1, 3)
	FRINTN(2, 2)
	FRINTN(3, 3)
	FMLS(26, 2, 0)
	FMLS(26, 3, 1)
	FMLS(27, 2, 0)
	FMLS(27, 3, 1)

	VORR V14.B16, V14.B16, V6.B16
	VORR V14.B16, V14.B16, V7.B16
	FMLA(0, 15, 6)
	FMLA(1, 15, 7)
	VORR V31.B16, V31.B16, V4.B16
	VORR V31.B16, V31.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)
	VORR V30.B16, V30.B16, V6.B16
	VORR V30.B16, V30.B16, V7.B16
	FMLA(0, 4, 6)
	FMLA(1, 5, 7)
	VORR V29.B16, V29.B16, V4.B16
	VORR V29.B16, V29.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)
	VORR V28.B16, V28.B16, V6.B16
	VORR V28.B16, V28.B16, V7.B16
	FMLA(0, 4, 6)
	FMLA(1, 5, 7)
	VORR V28.B16, V28.B16, V4.B16
	VORR V28.B16, V28.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)

	FCVTNS(2, 2)
	FCVTNS(3, 3)
	VSHL $23, V2.S4, V2.S4
	VSHL $23, V3.S4, V3.S4
	VADD V2.S4, V4.S4, V4.S4
	VADD V3.S4, V5.S4, V5.S4
	VBIC(8, 4, 4)
	VBIC(9, 5, 5)

	VST1.P [V4.S4, V5.S4], 32(R6)
	FADD(4, 20, 20)
	FADD(5, 21, 21)
	SUBS $8, R3
	BGE  exp_loop8

exp_tail4:
	ADDS $4, R3
	BLT  exp_tail1

	VLD1.P 16(R4), [V0.S4]
	FSUB(16, 0, 0)
	FCMGT(0, 24, 8)
	FMAX(24, 0, 0)
	FMUL(25, 0, 1)
	FRINTN(1, 1)
	FMLS(26, 1, 0)
	FMLS(27, 1, 0)
	VORR V14.B16, V14.B16, V2.B16
	FMLA(0, 15, 2)
	VORR V31.B16, V31.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V30.B16, V30.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V29.B16, V29.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V28.B16, V28.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V28.B16, V28.B16, V3.B16
	FMLA(0, 2, 3)
	FCVTNS(1, 1)
	VSHL $23, V1.S4, V1.S4
	VADD V1.S4, V3.S4, V3.S4
	VBIC(8, 3, 3)
	VST1.P [V3.S4], 16(R6)
	FADD(3, 20, 20)
	SUB  $4, R3

exp_tail1:
	ADDS $4, R3
	BEQ  pass3_init

exp_loop1:
	VLD1R.P 4(R4), [V0.S4]
	FSUB(16, 0, 0)
	FCMGT(0, 24, 8)
	FMAX(24, 0, 0)
	FMUL(25, 0, 1)
	FRINTN(1, 1)
	FMLS(26, 1, 0)
	FMLS(27, 1, 0)
	VORR V14.B16, V14.B16, V2.B16
	FMLA(0, 15, 2)
	VORR V31.B16, V31.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V30.B16, V30.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V29.B16, V29.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V28.B16, V28.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V28.B16, V28.B16, V3.B16
	FMLA(0, 2, 3)
	FCVTNS(1, 1)
	VSHL $23, V1.S4, V1.S4
	VADD V1.S4, V3.S4, V3.S4
	VBIC(8, 3, 3)
	FMOVS.P F3, 4(R6)
	FADDS F3, F22, F22
	SUBS $1, R3
	BNE  exp_loop1

pass3_init:
	// sumExp = sum(V20) + sum(V21) + F22; invSum = 1.0 / sumExp
	FADD(21, 20, 20)
	FADDP(20, 20, 20)
	FADDP(20, 20, 20)
	FADDS F22, F20, F20
	FDIVS F20, F28, F20
	VDUP  V20.S[0], V20.S4

	MOVD R0, R3
	MOVD R1, R6
	SUBS $16, R3
	BLT  scale_tail4

scale_loop16:
	VLD1 (R6), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMUL(20, 0, 0)
	FMUL(20, 1, 1)
	FMUL(20, 2, 2)
	FMUL(20, 3, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R6)
	SUBS $16, R3
	BGE  scale_loop16

scale_tail4:
	ADDS $12, R3
	BLT  scale_tail1

scale_loop4:
	VLD1 (R6), [V0.S4]
	FMUL(20, 0, 0)
	VST1.P [V0.S4], 16(R6)
	SUBS $4, R3
	BGE  scale_loop4

scale_tail1:
	ADDS $4, R3
	BEQ  done

scale_loop1:
	FMOVS (R6), F0
	FMULS F20, F0, F0
	FMOVS.P F0, 4(R6)
	SUBS $1, R3
	BNE  scale_loop1

done:
	RET
