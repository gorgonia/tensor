package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The shape of a vector is equal to the shape of a matrix with one row or one column.
func TestMask_fromDenseOfOtherRank(t *testing.T) {
	want := []bool{true, false, false}
	column, err := New(WithShape(3, 2), Of(Float64)).Slice(nil, S(0))
	require.NoError(t, err)

	for _, shape := range []Shape{{1, 3}, {3, 1}} {
		matrix := New(WithShape(shape...), WithBacking([]float64{1, 2, 3}, want))
		view := column.Clone().(*Dense)
		view.MaskFromDense(matrix)
		for i := range want {
			masked, err := view.MaskAt(i)
			require.NoError(t, err)
			assert.Equal(t, want[i], masked, "element %d, mask of shape %v", i, shape)
		}

		matrix = New(WithShape(shape...), Of(Float64))
		matrix.MaskFromDense(view)
		assert.Equal(t, want, matrix.Mask(), "shape %v", shape)
	}
}
