package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The shape of a vector is equal to the shape of a matrix with one row or one column.
func TestCopy_vectorsAndMatrices(t *testing.T) {
	for _, shape := range []Shape{{1, 3}, {3, 1}} {
		column := func() *Dense {
			view, err := New(WithShape(3, 2), WithBacking([]float64{1, 9, 2, 9, 3, 9})).Slice(nil, S(0))
			require.NoError(t, err)
			return view.(*Dense)
		}

		matrix := New(WithShape(shape...), Of(Float64))
		require.NoError(t, Copy(matrix, column()))
		assert.Equal(t, []float64{1, 2, 3}, matrix.Data(), "copy to %v", shape)

		matrix = New(WithShape(shape...), WithBacking([]float64{4, 5, 6}))
		view := column()
		require.NoError(t, Copy(view, matrix))
		assert.Equal(t, []float64{4, 9, 5, 9, 6}, view.Data(), "copy from %v", shape)
	}
}
