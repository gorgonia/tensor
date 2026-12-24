package native

import (
	"testing"

	"github.com/stretchr/testify/assert"
	. "gorgonia.org/tensor"
)

func TestNative_empty(t *testing.T) {
	for _, shape := range []Shape{{0, 3}, {3, 0}, {0, 0}} {
		got, err := MatrixF64(New(Of(Float64), WithShape(shape...)))
		assert.NoError(t, err)
		assert.Len(t, got, shape[0])
		for _, row := range got {
			assert.Len(t, row, shape[1])
		}
	}
	for _, shape := range []Shape{{0, 3, 2}, {3, 0, 2}, {3, 2, 0}} {
		x := New(Of(Float64), WithShape(shape...))
		got, err := Tensor3F64(x)
		assert.NoError(t, err)
		assert.Len(t, got, shape[0])
		for axis := 0; axis < 3; axis++ {
			selected, err := SelectF64(x, axis)
			assert.NoError(t, err)
			assert.Len(t, selected, ProdInts(shape[:axis+1]))
		}
	}
}

func TestNative_select(t *testing.T) {
	x := New(WithShape(2, 3, 2), WithBacking(Range(Float64, 0, 12)))
	for axis := 0; axis < 3; axis++ {
		want, err := SelectF64(x, axis)
		assert.NoError(t, err)
		got, err := SelectF64(x, axis-3)
		assert.NoError(t, err)
		assert.Equal(t, want, got)
	}
	for _, axis := range []int{-4, 3} {
		_, err := SelectF64(x, axis)
		assert.Error(t, err)
	}
}

// The slices share the memory of the tensor, but appending to one does not change the elements after it.
func TestNative_memory(t *testing.T) {
	x := New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6)))
	rows, err := MatrixF64(x)
	assert.NoError(t, err)
	rows[0][1] = 10
	_ = append(rows[0], 20)
	assert.Equal(t, []float64{0, 10, 2, 3, 4, 5}, x.Data())
}
