package execution

import (
	"math"
	"math/rand"
	"testing"
)

func testSum[T float32 | float64 | complex64 | complex128](t *testing.T, sum func([]T) T, nan T) {
	for n := 0; n <= 40; n++ {
		a := make([]T, n)
		var want T
		x := 1
		for i := range a {
			x = x * 31 % 101 // the sums are exact, and each element matters
			a[i] = T(1)
			for j := 1; j < x; j++ {
				a[i]++
			}
			want += a[i]
		}
		if got := sum(a); got != want {
			t.Errorf("%T: the sum of %d elements is %v, want %v", want, n, got, want)
		}
		for i := range a {
			old := a[i]
			a[i] = nan
			if got := sum(a); got == got {
				t.Errorf("%T: the sum of %d elements with NaN at %d is %v", want, n, i, got)
			}
			a[i] = old
		}
	}
}

func TestSum(t *testing.T) {
	nan := math.NaN()
	testSum(t, SumF32, float32(nan))
	testSum(t, SumF64, nan)
	testSum(t, SumC64, complex(float32(nan), 0))
	testSum(t, SumC128, complex(0, nan))
}

func TestSum_infinity(t *testing.T) {
	inf := math.Inf(1)
	for _, n := range []int{9, 16, 21, 32} {
		for i := 0; i < n; i++ {
			a := make([]float64, n)
			a[i] = inf
			if got := SumF64(a); got != inf {
				t.Errorf("The sum of %d elements with infinity at %d is %v", n, i, got)
			}
			for j := 0; j < n; j++ {
				if j == i {
					continue
				}
				a[j] = -inf
				if got := SumF64(a); !math.IsNaN(got) {
					t.Errorf("The sum of %d elements with infinity at %d and -infinity at %d is %v", n, i, j, got)
				}
				a[j] = 0
			}
		}
	}
}

// The order of the additions changes how a sum is rounded, but not how large the error can be.
func TestSum_rounding(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{15, 16, 100, 10000} {
		for i := 0; i < 20; i++ {
			a := make([]float32, n)
			var want, size float64 // float64 has enough digits for the exact sum
			for j := range a {
				a[j] = float32(r.NormFloat64() * math.Pow(10, float64(r.Intn(7)-3)))
				want += float64(a[j])
				size += math.Abs(float64(a[j]))
			}
			limit := float64(n) * size * 0x1p-24
			if got := float64(SumF32(a)); math.Abs(got-want) > limit {
				t.Errorf("The sum of %d elements is %v, want %v with an error of up to %v", n, got, want, limit)
			}
		}
	}
}
