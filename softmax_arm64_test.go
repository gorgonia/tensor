//go:build arm64 && !noasm

package tensor

import (
	"math"
	"math/rand"
	"testing"
)

func TestSoftMaxRowF32NEON(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for _, n := range []int{4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 975} {
		in := make([]float32, n)
		for i := range in {
			in[i] = (rng.Float32()*2 - 1) * 10
		}
		out := make([]float32, n)
		if !softMaxLastDimRowF32(out, in) {
			t.Fatalf("expected ARM64 NEON fast path for n=%d", n)
		}
		// Verify in-place aliasing matches out-of-place.
		inPlace := append([]float32(nil), in...)
		if !softMaxLastDimRowF32(inPlace, inPlace) {
			t.Fatalf("expected ARM64 NEON in-place fast path for n=%d", n)
		}
		for i := range out {
			if math.Abs(float64(out[i]-inPlace[i])) > 1e-7 {
				t.Fatalf("n=%d idx=%d out=%g inPlace=%g", n, i, out[i], inPlace[i])
			}
		}
	}
}
