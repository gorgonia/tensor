package tensor

import (
	"math"
	"math/rand"
	"testing"
)

func TestSoftMaxRowF32Accuracy(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	lengths := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 255, 256, 975, 1024}
	scales := []float32{1.0, 10.0, 100.0}

	for _, scale := range scales {
		for _, n := range lengths {
			in := make([]float32, n)
			for i := range in {
				in[i] = (rng.Float32()*2 - 1) * scale
			}
			// Reference in float64
			maxV := float64(in[0])
			for _, v := range in[1:] {
				if float64(v) > maxV {
					maxV = float64(v)
				}
			}
			ref := make([]float64, n)
			var sum float64
			for i, v := range in {
				e := math.Exp(float64(v) - maxV)
				ref[i] = e
				sum += e
			}
			for i := range ref {
				ref[i] /= sum
			}

			ten := New(WithShape(1, n), WithBacking(append([]float32(nil), in...)))
			outT, err := SoftMax(ten, -1)
			if err != nil {
				t.Fatalf("SoftMax(n=%d, scale=%v) error: %v", n, scale, err)
			}
			got := outT.(*Dense).Float32s()
			var maxAbs float64
			var gotSum float64
			for i := range got {
				if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("SoftMax(n=%d, scale=%v) produced non-finite value %v at %d", n, scale, got[i], i)
				}
				d := math.Abs(float64(got[i]) - ref[i])
				if d > maxAbs {
					maxAbs = d
				}
				gotSum += float64(got[i])
			}
			if maxAbs > 1e-6 {
				t.Fatalf("SoftMax(n=%d, scale=%v) max abs error %g > 1e-6", n, scale, maxAbs)
			}
			if math.Abs(gotSum-1.0) > 1e-5 {
				t.Fatalf("SoftMax(n=%d, scale=%v) sum=%g != 1", n, scale, gotSum)
			}
		}
	}

	// Verify -Inf (attention masking), deep underflow, +Inf, all -Inf, and NaN.
	negInf := float32(math.Inf(-1))
	posInf := float32(math.Inf(1))
	nan := float32(math.NaN())

	masked := New(WithShape(1, 9), WithBacking([]float32{negInf, 1, 2, negInf, 3, -100, -200, 1, negInf}))
	outMasked, err := SoftMax(masked, -1)
	if err != nil {
		t.Fatalf("SoftMax(masked) error: %v", err)
	}
	gotMasked := outMasked.(*Dense).Float32s()
	for _, idx := range []int{0, 3, 6, 8} {
		if gotMasked[idx] != 0 {
			t.Fatalf("SoftMax masked idx %d: want exact 0, got %g", idx, gotMasked[idx])
		}
	}
	if gotMasked[5] > 1e-40 {
		t.Fatalf("SoftMax -100 underflow idx 5: got %g", gotMasked[5])
	}

	// NaN at every position for lengths 1..17
	for n := 1; n <= 17; n++ {
		for pos := 0; pos < n; pos++ {
			in := make([]float32, n)
			for i := range in {
				in[i] = float32(i) * 0.25
			}
			in[pos] = nan
			outT, err := SoftMax(New(WithShape(1, n), WithBacking(in)), -1)
			if err != nil {
				t.Fatalf("SoftMax(NaN n=%d pos=%d) error: %v", n, pos, err)
			}
			for i, v := range outT.(*Dense).Float32s() {
				if !math.IsNaN(float64(v)) {
					t.Fatalf("SoftMax(NaN n=%d pos=%d) idx %d: want NaN, got %v", n, pos, i, v)
				}
			}
		}
	}

	// +Inf and all -Inf produce NaN (matching scalar math32.Exp).
	for _, special := range [][]float32{
		{posInf, 0, 1, 2, 3},
		{negInf, negInf, negInf, negInf, negInf},
	} {
		outT, err := SoftMax(New(WithShape(1, len(special)), WithBacking(special)), -1)
		if err != nil {
			t.Fatalf("SoftMax(special) error: %v", err)
		}
		if !math.IsNaN(float64(outT.(*Dense).Float32s()[0])) {
			t.Fatalf("SoftMax(%v): want NaN at idx 0, got %v", special, outT.(*Dense).Float32s())
		}
	}
}
