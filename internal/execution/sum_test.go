package execution

import (
	"math"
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

	if got := SumF64([]float64{math.Inf(1), 1, 2, 3, 4, 5, 6, 7, 8}); !math.IsInf(got, 1) {
		t.Errorf("The sum with infinity is %v", got)
	}
}
