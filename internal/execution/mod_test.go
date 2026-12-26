package execution

import (
	"math"
	"math/rand"
	"testing"

	"github.com/chewxy/math32"
)

func TestMod(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	check64 := func(a, b float64) {
		if got, want := ModF64(a, b), math.Mod(a, b); math.Float64bits(got) != math.Float64bits(want) && !(got != got && want != want) {
			t.Fatalf("%v mod %v: got %v, want %v", a, b, got, want)
		}
	}
	check32 := func(a, b float32) {
		if got, want := ModF32(a, b), float32(math.Mod(float64(a), float64(b))); math32.Float32bits(got) != math32.Float32bits(want) && !(got != got && want != want) {
			t.Fatalf("%v mod %v: got %v, want %v", a, b, got, want)
		}
	}
	special := []float64{0, math.Copysign(0, -1), 1, -1, 3, 0.1, 1e-3, 1e300, math.Inf(1), math.Inf(-1), math.NaN(), math.MaxFloat64, math.SmallestNonzeroFloat64,
		math.MaxFloat32, math.SmallestNonzeroFloat32, 1 << 28, 1<<28 - 1, 1 << 52, 1<<52 - 1, 1 << 53}
	for _, a := range special {
		for _, b := range special {
			for _, sign := range []float64{1, -1} {
				check64(a, sign*b)
				check32(float32(a), float32(sign*b))
			}
		}
	}
	for i := 0; i < 300000; i++ {
		check64(math.Float64frombits(r.Uint64()), math.Float64frombits(r.Uint64()))
		check32(math32.Float32frombits(r.Uint32()), math32.Float32frombits(r.Uint32()))

		// numbers with quotients that are close to integers
		b := math.Ldexp(r.Float64()+0.5, r.Intn(40)-20)
		a := b * math.Trunc(math.Ldexp(r.Float64(), r.Intn(56)))
		b32, a32 := float32(b), float32(b)*math32.Trunc(float32(math.Ldexp(r.Float64(), r.Intn(32))))
		for ulp := -2; ulp <= 2; ulp++ {
			near := math.Float64frombits(math.Float64bits(a) + uint64(int64(ulp)))
			check64(near, b)
			check64(-near, b)
			near32 := math32.Float32frombits(math32.Float32bits(a32) + uint32(int32(ulp)))
			check32(near32, b32)
			check32(near32, -b32)
		}
	}
}
