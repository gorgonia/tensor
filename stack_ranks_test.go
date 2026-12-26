package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The shape of a vector is equal to the shape of a matrix with one row or one column.
func TestStack_vectorsAndMatrices(t *testing.T) {
	view, err := New(WithShape(3, 2), WithBacking([]float64{1, 9, 2, 9, 3, 9})).Slice(nil, S(0))
	require.NoError(t, err)

	for _, tc := range []struct {
		shape Shape
		want  [][]float64 // for each axis
	}{
		{Shape{1, 3}, [][]float64{{4, 5, 6, 1, 2, 3}, {4, 5, 6, 1, 2, 3}, {4, 1, 5, 2, 6, 3}}},
		{Shape{3, 1}, [][]float64{{4, 5, 6, 1, 2, 3}, {4, 1, 5, 2, 6, 3}, {4, 1, 5, 2, 6, 3}}},
	} {
		matrix := New(WithShape(tc.shape...), WithBacking([]float64{4, 5, 6}))
		for axis, want := range tc.want {
			ret, err := Stack(axis, matrix, view)
			require.NoError(t, err)
			assert.Equal(t, want, ret.Data(), "%v, axis %d", tc.shape, axis)
		}
		for axis, want := range [][]float64{{1, 2, 3, 4, 5, 6}, {1, 4, 2, 5, 3, 6}} {
			ret, err := Stack(axis, view, matrix)
			require.NoError(t, err)
			assert.Equal(t, want, ret.Data(), "%v last, axis %d", tc.shape, axis)
		}
	}
}
