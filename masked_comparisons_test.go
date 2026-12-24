package tensor

import (
	"math/rand"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The code of the masked comparisons is generated for each type, so all types are tested.
func TestDense_MaskedComparisons_types(t *testing.T) {
	ops := map[string]struct {
		run  func(x *Dense, a, b interface{}) error
		want func(x, a, b int) bool
	}{
		"MaskedEqual":        {func(x *Dense, a, b interface{}) error { return x.MaskedEqual(a) }, func(x, a, b int) bool { return x == a }},
		"MaskedNotEqual":     {func(x *Dense, a, b interface{}) error { return x.MaskedNotEqual(a) }, func(x, a, b int) bool { return x != a }},
		"MaskedGreater":      {func(x *Dense, a, b interface{}) error { return x.MaskedGreater(a) }, func(x, a, b int) bool { return x > a }},
		"MaskedGreaterEqual": {func(x *Dense, a, b interface{}) error { return x.MaskedGreaterEqual(a) }, func(x, a, b int) bool { return x >= a }},
		"MaskedLess":         {func(x *Dense, a, b interface{}) error { return x.MaskedLess(a) }, func(x, a, b int) bool { return x < a }},
		"MaskedLessEqual":    {func(x *Dense, a, b interface{}) error { return x.MaskedLessEqual(a) }, func(x, a, b int) bool { return x <= a }},
		"MaskedInside":       {func(x *Dense, a, b interface{}) error { return x.MaskedInside(a, b) }, func(x, a, b int) bool { return x >= a && x <= b }},
		"MaskedOutside":      {func(x *Dense, a, b interface{}) error { return x.MaskedOutside(a, b) }, func(x, a, b int) bool { return x < a || x > b }},
	}
	r := rand.New(rand.NewSource(1))
	for _, dt := range numberTypes.set {
		numbers := reflect.ValueOf(Range(dt, 0, 12))
		for name, op := range ops {
			for _, soft := range []bool{false, true} {
				for i := 0; i < 8; i++ {
					layout := randomLayout(t, r, Shape{3, 4})
					x := New(Of(dt), WithBacking(reflect.MakeSlice(reflect.SliceOf(dt.Type), layout.len(), layout.len()).Interface()))
					x.AP, x.mask, x.maskIsSoft = layout.AP, layout.mask, soft
					before := append([]bool(nil), x.mask...)
					coords := visitedCoords(Shape{3, 4})
					for i, coord := range coords {
						x.Set(indexIn(x, coord), numbers.Index(i).Interface())
					}
					err := op.run(x, numbers.Index(3).Interface(), numbers.Index(7).Interface())
					if isOrdered := typeclassCheck(dt, ordTypes) == nil; !isOrdered && name != "MaskedEqual" && name != "MaskedNotEqual" {
						assert.Error(t, err, "%s of %v", name, dt)
						continue
					}
					require.NoError(t, err, "%s of %v", name, dt)
					for i, coord := range coords {
						index := indexIn(x, coord)
						want := op.want(i, 3, 7) || (!soft && len(before) > 0 && before[index]) // soft masks are replaced
						assert.Equal(t, want, x.mask[index], "%s of %v, element %d, soft: %v", name, dt, i, soft)
					}
				}
			}
		}
	}
}
