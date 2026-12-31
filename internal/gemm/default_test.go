package gemm_test

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/blas/gonum"
	"gorgonia.org/tensor"
	"gorgonia.org/tensor/internal/gemm"
)

func TestDefault(t *testing.T) {
	var want tensor.BLAS = gemm.Default{}
	if got := tensor.WhichBLAS(); got != want {
		t.Errorf("The default BLAS is %T, want %T", got, want)
	}
	if gonum := tensor.BLAS(gonum.Implementation{}); gemm.HasKernel && want == gonum {
		t.Error("The default BLAS is that of Gonum, which doesn't use the kernel")
	}
}

// A zero times NaN or infinity is NaN, wherever the zero is.
func TestMatMul_nan(t *testing.T) {
	testNaN[float32](t, tensor.Float32)
	testNaN[float64](t, tensor.Float64)
}

func testNaN[T float32 | float64](t *testing.T, dt tensor.Dtype) {
	defer tensor.Use(tensor.WhichBLAS())
	tensor.Use(gemm.Implementation{})
	const n = 16
	for _, special := range []float64{math.NaN(), math.Inf(1)} {
		for _, zeroFirst := range []bool{false, true} {
			zeros := tensor.New(tensor.Of(dt), tensor.WithShape(n, n))
			x := tensor.New(tensor.Of(dt), tensor.WithShape(n, n))
			if err := x.SetAt(T(special), 3, 5); err != nil {
				t.Fatal(err)
			}
			a, b := x, zeros
			if zeroFirst {
				a, b = zeros, x
			}
			c, err := tensor.MatMul(a, b)
			if err != nil {
				t.Fatal(err)
			}
			for i, got := range c.Data().([]T) {
				affected := i/n == 3 // the row of a
				if zeroFirst {
					affected = i%n == 5 // the column of b
				}
				if isNaN := got != got; isNaN != affected || !affected && got != 0 {
					t.Errorf("%v, %v, zeros first: %v: element %d is %v", dt, special, zeroFirst, i, got)
				}
			}
		}
	}
}
