package tensor

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Elements are filled with a loop for each size, or one by one if there is no loop for the type.
func TestDense_Filled_types(t *testing.T) {
	type pair [2]uint32
	type triple [3]uint8
	type named string
	p := new(int)
	for _, tc := range []struct{ data, fill interface{} }{
		{[]float64{1, 2, 3, 4, 5, 6}, -0.5},
		{[]float32{1, 2, 3, 4, 5, 6}, float32(-0.5)},
		{[]int16{1, 2, 3, 4, 5, 6}, int16(-7)},
		{[]uint8{1, 2, 3, 4, 5, 6}, uint8(255)},
		{[]bool{false, false, true, false, false, true}, true},
		{[]complex64{1, 2, 3, 4, 5, 6}, complex64(7i)},
		{[]complex128{1, 2, 3, 4, 5, 6}, 7i},
		{[]string{"a", "b", "c", "d", "e", "f"}, "filled"},
		{[]named{"a", "b", "c", "d", "e", "f"}, named("filled")},
		{[]pair{{1}, {2}, {3}, {4}, {5}, {6}}, pair{7, 8}},
		{[]triple{{1}, {2}, {3}, {4}, {5}, {6}}, triple{7, 8, 9}},
		{[]*int{nil, new(int), nil, nil, new(int), nil}, p},
	} {
		typ := reflect.TypeOf(tc.data).Elem()
		for _, mask := range [][]bool{
			{true, false, false, true, true, false},
			{false, false, false, false, false, true},
			{false, false, false, false, false, false},
			{true, true, true, true, true, true},
		} {
			for _, transposed := range []bool{false, true} {
				msg := fmt.Sprintf("%v, mask %v, transposed %v", typ, mask, transposed)
				T := New(WithShape(2, 3), WithBacking(tc.data, append([]bool(nil), mask...)))
				if transposed {
					require.NoError(t, T.T())
				}
				before := reflect.ValueOf(T.Clone().(*Dense).Data())

				ret, err := T.Filled(tc.fill)
				require.NoError(t, err, msg)
				got := reflect.ValueOf(ret.(*Dense).Data())
				for i, masked := range mask {
					want := before.Index(i).Interface()
					if masked {
						want = tc.fill
					}
					assert.Equal(t, want, got.Index(i).Interface(), "%s, element %d", msg, i)
				}
				assert.Equal(t, before.Interface(), T.Data(), "%s: the input changed", msg)
			}
		}
	}

	T := New(WithBacking([]float64{1, 2}, []bool{false, true}))
	ret, err := T.FilledInplace("wrong type")
	assert.Error(t, err)
	assert.Nil(t, ret)
	assert.Equal(t, []float64{1, 2}, T.Data())
}
