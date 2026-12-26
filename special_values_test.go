package tensor

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// eachSpecialVector calls fn with all vectors of a size whose elements are NaN, infinities, and a few numbers.
func eachSpecialVector(size int, fn func(values []float64)) {
	special := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, 1, -1}
	values := make([]float64, size)
	var fill func(i int)
	fill = func(i int) {
		if i == size {
			fn(values)
			return
		}
		for _, v := range special {
			values[i] = v
			fill(i + 1)
		}
	}
	fill(0)
}

// The result is the first position of NaN, or the first one of the largest or smallest number.
func TestArgmethods_specialValues(t *testing.T) {
	model := func(values []float64, mask []bool, better func(a, b float64) bool) int {
		best := -1
		for i, v := range values {
			if mask != nil && mask[i] {
				continue
			}
			if math.IsNaN(v) {
				return i
			}
			if best == -1 || better(v, values[best]) {
				best = i
			}
		}
		return best
	}
	methods := []struct {
		name   string
		fn     func(t Tensor, axis int) (Tensor, error)
		better func(a, b float64) bool
	}{
		{"Argmax", Argmax, func(a, b float64) bool { return a > b }},
		{"Argmin", Argmin, func(a, b float64) bool { return a < b }},
	}

	const size = 4
	eachSpecialVector(size, func(values []float64) {
		float32s := make([]float32, size)
		for i, v := range values {
			float32s[i] = float32(v)
		}
		for _, backing := range []interface{}{append([]float64{}, values...), float32s} {
			for _, mask := range [][]bool{nil, {true, false, false, false}, {false, true, false, true}} {
				vector := New(WithShape(size), WithBacking(backing, mask))
				if mask == nil {
					vector = New(WithShape(size), WithBacking(backing))
				}
				row := vector.Clone().(*Dense)
				require.NoError(t, row.Reshape(1, size))
				for _, m := range methods {
					want := model(values, mask, m.better)
					for _, axis := range []int{AllAxes, 0} {
						got, err := m.fn(vector, axis)
						require.NoError(t, err)
						assert.Equal(t, want, got.Data(), "%s of %v, axis %d, mask %v", m.name, values, axis, mask)
					}
					got, err := m.fn(row, 1)
					require.NoError(t, err)
					index, err := got.At(0)
					require.NoError(t, err)
					assert.Equal(t, want, index, "%s of the row %v, mask %v", m.name, values, mask)
				}
			}
		}
	})
}

// If the limits are in the wrong order the result is the upper one.
func TestClamp_specialValues(t *testing.T) {
	same := func(a, b float64) bool { return a == b || a != a && b != b }
	eachSpecialVector(3, func(values []float64) {
		x, lower, upper := values[0], values[1], values[2]
		want := math.Min(math.Max(x, lower), upper)
		if math.IsNaN(x) || math.IsNaN(lower) || math.IsNaN(upper) {
			want = math.NaN()
		}

		got, err := Clamp(New(WithBacking([]float64{x, x})), lower, upper)
		require.NoError(t, err)
		assert.True(t, same(want, got.Data().([]float64)[1]), "%v between %v and %v: %v", x, lower, upper, got)

		got, err = Clamp(New(WithBacking([]float32{float32(x), float32(x)})), float32(lower), float32(upper))
		require.NoError(t, err)
		assert.True(t, same(want, float64(got.Data().([]float32)[1])), "float32 %v between %v and %v: %v", x, lower, upper, got)

		column, err := New(WithShape(2, 2), WithBacking([]float64{x, 9, x, 9})).Slice(nil, S(0))
		require.NoError(t, err)
		got, err = Clamp(column, lower, upper, UseUnsafe())
		require.NoError(t, err)
		value, err := got.At(1)
		require.NoError(t, err)
		assert.True(t, same(want, value.(float64)), "%v of a view between %v and %v: %v", x, lower, upper, got)

		column, err = New(WithShape(2, 2), WithBacking([]float32{float32(x), 9, float32(x), 9})).Slice(nil, S(0))
		require.NoError(t, err)
		got, err = Clamp(column, float32(lower), float32(upper), UseUnsafe())
		require.NoError(t, err)
		value, err = got.At(1)
		require.NoError(t, err)
		assert.True(t, same(want, float64(value.(float32))), "float32 %v of a view between %v and %v: %v", x, lower, upper, got)
	})

	got, err := Clamp(New(WithBacking([]int{-5, 2, 5})), 3, 1)
	require.NoError(t, err)
	assert.Equal(t, []int{1, 1, 1}, got.Data())
}
