package tensor

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
)

// The direct path has the same result as SafeT and Transpose, with one and with several goroutines.
func TestTransposeDirect(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	shapes := []Shape{{1, 1}, {2, 3}, {5, 1, 4}, {300, 200}, {4, 24, 56, 56}, {4, 56, 57, 23}, {1, 3, 224, 224}, {2, 3, 1, 5, 7}, {70000, 2}, {2, 70000}}
	for _, shape := range shapes {
		for _, dt := range []Dtype{Float32, Float64, Int32, Uint8, Complex64} {
			x := New(WithShape(shape...), Of(dt))
			raw := x.hdr().Raw
			r.Read(raw)
			before := append([]byte(nil), raw...)
			for i := 0; i < 4; i++ {
				axes := r.Perm(len(shape))
				want, err := x.SafeT(axes...)
				require.NoError(t, err)
				require.NoError(t, want.Transpose())
				got, err := Transpose(x, axes...)
				require.NoError(t, err)

				name := fmt.Sprintf("%v of shape %v, axes %v", dt, shape, axes)
				d := got.(*Dense)
				require.True(t, d.Shape().Eq(want.Shape()), name)
				require.Equal(t, want.Strides(), d.Strides(), name)
				require.Equal(t, want.hdr().Raw, d.hdr().Raw, name) // bytes, as NaNs are not equal
				require.True(t, d.DataOrder().IsRowMajor() && d.DataOrder().IsContiguous() && !d.RequiresIterator(), name)
				require.Equal(t, before, raw, "%s: the operand changed", name)
			}
		}
	}

	x := New(WithShape(2, 3), WithBacking(Range(Float32, 0, 6)))
	got, err := Transpose(x, 1, 0)
	require.NoError(t, err)
	require.Equal(t, []float32{0, 3, 1, 4, 2, 5}, got.Data())
	_, err = Transpose(x, 1, 2)
	require.Error(t, err)
}

func BenchmarkTranspose_images(b *testing.B) {
	for _, bench := range []struct {
		shape Shape
		axes  []int
	}{{Shape{2, 3}, []int{1, 0}}, {Shape{32, 32}, []int{1, 0}}, {Shape{4, 96, 56, 56}, []int{0, 2, 3, 1}}, {Shape{4, 56, 56, 96}, []int{0, 3, 1, 2}}} {
		x := New(WithShape(bench.shape...), Of(Float32))
		b.Run(fmt.Sprintf("%v/direct", bench.shape), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Transpose(x, bench.axes...)
			}
		})
		b.Run(fmt.Sprintf("%v/copies", bench.shape), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				ret, _ := x.SafeT(bench.axes...)
				ret.Transpose()
			}
		})
	}
}
