package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// coordinateLayouts returns matrices of 3 rows and 4 columns with the elements 0 to 11, of which 2, 3 and 7 are masked.
func coordinateLayouts(t *testing.T) map[string]*Dense {
	transposed := New(WithShape(4, 3), Of(Float64))
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	view, err := New(WithShape(5, 6), Of(Float64)).Slice(makeRS(1, 4), makeRS(1, 5))
	if err != nil {
		t.Fatal(err)
	}
	retVal := map[string]*Dense{
		"row major":  New(WithShape(3, 4), Of(Float64)),
		"col major":  New(WithShape(3, 4), Of(Float64), AsFortran(nil)),
		"transposed": transposed,
		"view":       view.(*Dense),
	}
	for _, T := range retVal {
		T.mask = make([]bool, T.len())
		for i := 0; i < 12; i++ {
			if err := T.SetAt(float64(i), i/4, i%4); err != nil {
				t.Fatal(err)
			}
			if err := T.SetMaskAt(i == 2 || i == 3 || i == 7, i/4, i%4); err != nil {
				t.Fatal(err)
			}
		}
	}
	return retVal
}

func TestDense_negativeCoordinates(t *testing.T) {
	for name, T := range coordinateLayouts(t) {
		for i := 0; i < 12; i++ {
			for _, coord := range [][]int{{i/4 - 3, i%4 - 4}, {i / 4, i%4 - 4}, {i/4 - 3, i % 4}} {
				before := fmt.Sprint(coord)
				if x, err := T.At(coord...); err != nil || x != float64(i) {
					t.Errorf("%v: want %d at %v, got %v, %v", name, i, coord, x, err)
				}
				want, _ := T.MaskAt(i/4, i%4)
				if m, err := T.MaskAt(coord...); err != nil || m != want {
					t.Errorf("%v: want mask %v at %v, got %v, %v", name, want, coord, m, err)
				}
				if fmt.Sprint(coord) != before {
					t.Errorf("%v: the coordinates of the caller changed from %v to %v", name, before, coord)
				}
			}
		}
		if err := T.SetMaskAt(true, -1, -4); err != nil {
			t.Errorf("%v: %v", name, err)
		}
		if m, _ := T.MaskAt(2, 0); !m {
			t.Errorf("%v: SetMaskAt with negative coordinates did not mask the element", name)
		}
		if err := T.SetAt(100.0, -1, -1); err != nil {
			t.Errorf("%v: %v", name, err)
		}
		if x, _ := T.At(2, 3); x != 100.0 {
			t.Errorf("%v: SetAt with negative coordinates did not set the last element: %v", name, x)
		}
		for _, coord := range [][]int{{0, -5}, {-4, 0}, {0, 4}, {3, 0}} {
			if x, err := T.At(coord...); err == nil {
				t.Errorf("%v: expected an error at %v, got %v", name, coord, x)
			}
			if err := T.SetAt(1.0, coord...); err == nil {
				t.Errorf("%v: expected an error when setting %v", name, coord)
			}
			if err := T.SetMaskAt(true, coord...); err == nil {
				t.Errorf("%v: expected an error when masking %v", name, coord)
			}
		}
	}
	_, err := New(WithShape(3, 4), Of(Float64)).At(0, 7)
	assert.Contains(t, err.Error(), "Index 7 is out of bounds for axis 1 which has size 4")
}

func TestMaskedReduce_matrices(t *testing.T) {
	for name, T := range coordinateLayouts(t) {
		for _, axis := range []int{0, -2} {
			assert.Equal(t, []int{0, 0, 1, 2}, T.MaskedCount(axis).(*Dense).Data(), "%v, axis %d", name, axis)
			assert.Equal(t, []int{3, 3, 2, 1}, T.NonMaskedCount(axis).(*Dense).Data(), "%v, axis %d", name, axis)
			assert.Equal(t, []bool{false, false, true, true}, T.MaskedAny(axis).(*Dense).Data(), "%v, axis %d", name, axis)
			assert.Equal(t, []bool{false, false, false, false}, T.MaskedAll(axis).(*Dense).Data(), "%v, axis %d", name, axis)
		}
		for _, axis := range []int{1, -1} {
			assert.Equal(t, []int{2, 1, 0}, T.MaskedCount(axis).(*Dense).Data(), "%v, axis %d", name, axis)
			assert.Equal(t, []bool{true, true, false}, T.MaskedAny(axis).(*Dense).Data(), "%v, axis %d", name, axis)
		}
		assert.Equal(t, -1, T.MaskedCount(2), name)
		assert.Equal(t, -1, T.MaskedCount(-3), name)
	}
}

func TestFlatMasked_layouts(t *testing.T) {
	edges := func(start, end int) []int { return []int{start, end} }
	for name, T := range coordinateLayouts(t) {
		assert.Equal(t, []Slice{makeRS(2, 4), makeRS(7, 8)}, T.FlatMaskedContiguous(), name)
		assert.Equal(t, []Slice{makeRS(0, 2), makeRS(4, 7), makeRS(8, 12)}, T.FlatNotMaskedContiguous(), name)
		assert.Equal(t, []int{2, 7}, edges(T.FlatMaskedEdges()), name)
		assert.Equal(t, []int{0, 11}, edges(T.FlatNotMaskedEdges()), name)
	}
	unmasked := New(WithShape(3, 4), Of(Float64))
	assert.Equal(t, []int{-1, -1}, edges(unmasked.FlatMaskedEdges()))
	assert.Equal(t, []int{0, 11}, edges(unmasked.FlatNotMaskedEdges()))
}
