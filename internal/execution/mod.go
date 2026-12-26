package execution

import (
	"math"

	"github.com/chewxy/math32"
)

// ModF32 returns the same as math32.Mod, but it is faster unless the quotient is large.
func ModF32(a, b float32) float32 {
	x, y := float64(a), float64(b)
	// The quotient of two float32s below 2^28 is not rounded to another integer, and its product with y has less than 53 bits.
	q := math.Trunc(x / y)
	if !(math.Abs(q) < 1<<28) { // also if it is NaN
		return math32.Mod(a, b)
	}
	if q == 0 {
		return a // b can be infinite
	}
	return float32(math.Copysign(x-q*y, x))
}

// ModF64 returns the same as math.Mod, but it is faster unless the quotient is large.
func ModF64(a, b float64) float64 {
	q := math.Trunc(a / b)
	if !(math.Abs(q) < 1<<52) { // also if it is NaN
		return math.Mod(a, b)
	}
	if q == 0 {
		return a // b can be infinite
	}
	// This is exact, because FMA only rounds the result, which has as many bits as a or b.
	r := math.FMA(-q, b, a)
	if math.Signbit(r) != math.Signbit(a) && r != 0 {
		r += math.Copysign(b, a) // the quotient was rounded to the next integer
	}
	return math.Copysign(r, a)
}
