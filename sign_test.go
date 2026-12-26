package tensor

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSign_specialValues(t *testing.T) {
	negativeZero := math.Copysign(0, -1)
	values := []float64{3, -3, math.Inf(1), math.Inf(-1), math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 0, negativeZero, math.NaN()}
	want := []float64{1, -1, 1, -1, 1, -1, 0, negativeZero, math.NaN()}

	ret, err := Sign(New(WithBacking(values)))
	require.NoError(t, err)
	for i, got := range ret.Data().([]float64) {
		assert.Equal(t, math.Float64bits(want[i]), math.Float64bits(got), "sign of %v: %v", values[i], got)
	}

	// masked tensors use iterators
	mask := make([]bool, len(values))
	mask[1] = true
	ret, err = Sign(New(WithBacking(values, mask)))
	require.NoError(t, err)
	for i, got := range ret.Data().([]float64) {
		if !mask[i] {
			assert.Equal(t, math.Float64bits(want[i]), math.Float64bits(got), "sign of %v in a masked tensor: %v", values[i], got)
		}
	}

	float32s := []float32{3, -3, float32(math.Inf(-1)), -math.SmallestNonzeroFloat32, 0}
	ret, err = Sign(New(WithBacking(float32s)))
	require.NoError(t, err)
	assert.Equal(t, []float32{1, -1, -1, -1, 0}, ret.Data())
}
