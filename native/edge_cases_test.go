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
		for _, layer := range got {
			assert.Len(t, layer, shape[1])
			for _, row := range layer {
				assert.Len(t, row, shape[2])
			}
		}
		for axis := 0; axis < 3; axis++ {
			selected, err := SelectF64(x, axis)
			assert.NoError(t, err)
			assert.Len(t, selected, ProdInts(shape[:axis+1]))
			for _, elements := range selected {
				assert.Len(t, elements, ProdInts(shape[axis+1:]))
			}
		}
	}
}

func TestNative_select(t *testing.T) {
	x := New(WithShape(2, 3, 2), WithBacking(Range(Float64, 0, 12)))
	for axis, want := range [][][]float64{
		{{0, 1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11}},
		{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}},
		{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11}},
	} {
		for _, a := range []int{axis, axis - 3} {
			got, err := SelectF64(x, a)
			assert.NoError(t, err)
			assert.Equal(t, want, got, "axis %d", a)
		}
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

// The elements of a vector are in the same order in memory for both data orders.
func TestNative_colMajorVectors(t *testing.T) {
	col := New(WithShape(3, 1), AsFortran([]int{1, 2, 3}))
	got, err := MatrixI(col)
	assert.NoError(t, err)
	assert.Equal(t, [][]int{{1}, {2}, {3}}, got)

	matrix := New(WithShape(2, 2), AsFortran([]int{1, 2, 3, 4}))
	_, err = MatrixI(matrix)
	assert.Error(t, err)
	assert.NoError(t, matrix.T())
	_, err = MatrixI(matrix)
	assert.Error(t, err)
}
