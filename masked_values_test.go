package tensor

import (
	"math"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Elements are masked by value in every layout, and the elements around a view do not change.
func TestMaskByValue_layouts(t *testing.T) {
	value := func(i, j int) float64 { return float64((i*3 + j*5) % 7) }
	ops := map[string]struct {
		mask func(x *Dense) error
		want func(a float64) bool
	}{
		"MaskedEqual":        {func(x *Dense) error { return x.MaskedEqual(3.0) }, func(a float64) bool { return a == 3 }},
		"MaskedNotEqual":     {func(x *Dense) error { return x.MaskedNotEqual(3.0) }, func(a float64) bool { return a != 3 }},
		"MaskedValues":       {func(x *Dense) error { return x.MaskedValues(3.0, 0.3, 0.2) }, func(a float64) bool { return math.Abs(a-3) <= 1.1 }},
		"MaskedValues, rtol": {func(x *Dense) error { return x.MaskedValues(3.0, 0.4) }, func(a float64) bool { return math.Abs(a-3) <= 1.2 }},
		"MaskedGreater":      {func(x *Dense) error { return x.MaskedGreater(3.0) }, func(a float64) bool { return a > 3 }},
		"MaskedGreaterEqual": {func(x *Dense) error { return x.MaskedGreaterEqual(3.0) }, func(a float64) bool { return a >= 3 }},
		"MaskedLess":         {func(x *Dense) error { return x.MaskedLess(3.0) }, func(a float64) bool { return a < 3 }},
		"MaskedLessEqual":    {func(x *Dense) error { return x.MaskedLessEqual(3.0) }, func(a float64) bool { return a <= 3 }},
		"MaskedInside":       {func(x *Dense) error { return x.MaskedInside(2.0, 4.0) }, func(a float64) bool { return a >= 2 && a <= 4 }},
		"MaskedOutside":      {func(x *Dense) error { return x.MaskedOutside(2.0, 4.0) }, func(a float64) bool { return a < 2 || a > 4 }},
	}
	const rows, cols = 5, 6
	for name, op := range ops {
		for _, colMajor := range []bool{false, true} {
			for _, view := range []bool{false, true} {
				for _, transposed := range []bool{false, true} {
					for _, soft := range []bool{false, true} {
						opts := []ConsOpt{Of(Float64), WithShape(rows, cols)}
						if colMajor {
							opts = append(opts, AsFortran(nil))
						}
						base := New(opts...)
						for i := 0; i < rows; i++ {
							for j := 0; j < cols; j++ {
								require.NoError(t, base.SetAt(value(i, j), i, j))
							}
						}
						before := func(i, j int) bool { return i == j }
						base.ResetMask(false)
						for i := 0; i < rows; i++ {
							require.NoError(t, base.SetMaskAt(true, i, i))
						}

						x, inView := base, func(i, j int) bool { return true }
						if view {
							v, err := base.Slice(makeRS(1, 4), makeRS(1, 5))
							require.NoError(t, err)
							x, inView = v.(*Dense), func(i, j int) bool { return i >= 1 && i < 4 && j >= 1 && j < 5 }
						}
						if transposed {
							require.NoError(t, x.T())
						}
						if soft {
							x.SoftenMask()
						}
						require.NoError(t, op.mask(x))
						if transposed {
							x.UT()
						}
						for i := 0; i < rows; i++ {
							for j := 0; j < cols; j++ {
								want := before(i, j)
								if inView(i, j) {
									want = op.want(value(i, j)) || !soft && want
								}
								got, err := base.MaskAt(i, j)
								require.NoError(t, err)
								require.Equal(t, want, got, "%s, col major: %v, view: %v, transposed: %v, soft: %v: element (%d, %d)",
									name, colMajor, view, transposed, soft, i, j)
							}
						}
					}
				}
			}
		}
	}
}

func TestMaskByValue_types(t *testing.T) {
	type registered float64
	defer func(eq, all []Dtype) { eqTypes.set, allTypes.set = eq, all }(eqTypes.set, allTypes.set)
	RegisterEq(Dtype{reflect.TypeOf(registered(0))})
	bools := New(WithBacking([]bool{true, false}))
	require.NoError(t, bools.MaskedEqual(true))
	assert.Equal(t, []bool{true, false}, bools.Mask())
	complexes := New(WithBacking([]complex64{1, 2i}))
	require.NoError(t, complexes.MaskedNotEqual(complex64(1)))
	assert.Equal(t, []bool{false, true}, complexes.Mask())

	x := New(WithBacking([]float64{1, 2}))
	for name, err := range map[string]error{
		"int value":       x.MaskedEqual(1),
		"int limit":       x.MaskedInside(1.0, 2),
		"int tolerance":   x.MaskedValues(1.0, 0.0, 1),
		"nil":             x.MaskedLess(nil),
		"order of bools":  New(WithBacking([]bool{true})).MaskedGreater(true),
		"values of ints":  New(WithBacking([]int{1})).MaskedValues(1, 0),
		"order, complex":  New(WithBacking([]complex64{1})).MaskedLess(complex64(1)),
		"registered":      New(WithBacking([]registered{1})).MaskedEqual(registered(1)),
		"no name":         New(WithBacking([][2]int{{1, 2}})).MaskedEqual([2]int{1, 2}),
		"string and rune": New(WithBacking([]string{"a"})).MaskedEqual('a'),
	} {
		assert.Error(t, err, name)
	}
	assert.False(t, x.IsMasked(), "a mask was added although there was an error")
}
