package gemm_test

import (
	"math"
	"runtime"
	"testing"

	"gonum.org/v1/gonum/blas/gonum"
	"gorgonia.org/tensor"
	"gorgonia.org/tensor/internal/gemm"
)

func TestDefault(t *testing.T) {
	var want tensor.BLAS = gonum.Implementation{}
	if runtime.GOARCH == "arm64" {
		want = gemm.Implementation{}
	}
	if got := tensor.WhichBLAS(); got != want {
		t.Errorf("The default BLAS is %T, want %T", got, want)
	}
}

// A zero times NaN or infinity is NaN, wherever the zero is.
func TestMatMul_nan(t *testing.T) {
	defer tensor.Use(tensor.WhichBLAS())
	tensor.Use(gemm.Implementation{})
	const n = 16
	for _, special := range []float64{math.NaN(), math.Inf(1)} {
		for _, zeroFirst := range []bool{false, true} {
			zeros := tensor.New(tensor.Of(tensor.Float64), tensor.WithShape(n, n))
			x := tensor.New(tensor.Of(tensor.Float64), tensor.WithShape(n, n))
			if err := x.SetAt(special, 3, 5); err != nil {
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
			for i, got := range c.Data().([]float64) {
				affected := i/n == 3 // the row of a
				if zeroFirst {
					affected = i%n == 5 // the column of b
				}
				if math.IsNaN(got) != affected || !affected && got != 0 {
					t.Errorf("%v, zeros first: %v: element %d is %v", special, zeroFirst, i, got)
				}
			}
		}
	}
}
