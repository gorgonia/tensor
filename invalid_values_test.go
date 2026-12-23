package tensor

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDense_Filled(t *testing.T) {
	for _, shape := range []Shape{{4}, {1, 4}, {4, 1}, {2, 2}, {1, 4, 1}} {
		for _, colMajor := range []bool{false, true} {
			create := func() *Dense {
				opts := []ConsOpt{WithShape(shape...), Of(Float64)}
				if colMajor {
					opts = append(opts, AsFortran(nil))
				}
				T := New(opts...)
				copy(T.Float64s(), []float64{1, 2, 3, 4})
				T.mask = []bool{false, true, true, false}
				return T
			}
			id := fmt.Sprintf("%v, column-major=%v", shape, colMajor)

			T := create()
			got, err := T.Filled(9.0)
			if err != nil {
				t.Errorf("%v: %v", id, err)
				continue
			}
			assert.Equal(t, []float64{1, 9, 9, 4}, got.(*Dense).Data(), id)
			assert.Equal(t, []float64{1, 2, 3, 4}, T.Data(), "%v: the input changed", id)

			if got, err = T.Filled(); err != nil {
				t.Errorf("%v: %v", id, err)
				continue
			}
			assert.Equal(t, []float64{1, 1e20, 1e20, 4}, got.(*Dense).Data(), id)

			if _, err = T.Filled(9); err == nil {
				t.Errorf("%v: expected an error for an int", id)
			}
			if _, err = T.FilledInplace(9); err == nil {
				t.Errorf("%v: expected an error for an int", id)
			}
			assert.Equal(t, []float64{1, 2, 3, 4}, T.Data(), "%v: an error changed the input", id)

			if got, err = T.FilledInplace(9.0); err != nil {
				t.Errorf("%v: %v", id, err)
				continue
			}
			assert.True(t, got == T, id)
			assert.Equal(t, []float64{1, 9, 9, 4}, T.Data(), id)
		}
	}

	for _, masked := range []bool{false, true} {
		scalar := New(FromScalar(1.0))
		scalar.mask = []bool{masked}
		want := 1.0
		if masked {
			want = 9.0
		}
		got, err := scalar.Filled(9.0)
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, want, got.(*Dense).ScalarValue())
		assert.Equal(t, 1.0, scalar.ScalarValue(), "the input changed")
		if _, err = scalar.Filled(9); masked && err == nil {
			t.Error("expected an error for an int")
		}
	}

	// elements outside of a slice are left alone
	T := New(WithShape(3, 3), WithBacking(Range(Float64, 0, 9), []bool{true, true, true, true, true, true, true, true, true}))
	view, err := T.Slice(nil, makeRS(1, 3))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = view.(*Dense).FilledInplace(9.0); err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []float64{0, 9, 9, 3, 9, 9, 6, 9, 9}, T.Data())
}

type definedFloat float64

func TestDense_setInvalidValues(t *testing.T) {
	type point struct{ x, y int }
	for _, tc := range []struct {
		dt      Dtype
		valid   interface{}
		invalid []interface{}
	}{
		{Float64, 1.0, []interface{}{1, float32(1), "1", nil, definedFloat(1)}},
		{Int, 1, []interface{}{1.0, int64(1), nil}},
		{String, "a", []interface{}{1, nil}},
		{Bool, true, []interface{}{1, nil}},
		{Dtype{reflect.TypeOf(definedFloat(0))}, definedFloat(1), []interface{}{1, float32(1), nil}},
		{Dtype{reflect.TypeOf(point{})}, point{1, 2}, []interface{}{1, struct{ x int }{1}, nil}},
	} {
		T := New(WithShape(2, 3), Of(tc.dt))
		view, err := New(WithShape(3, 4), Of(tc.dt)).Slice(makeRS(0, 2), makeRS(0, 3))
		if err != nil {
			t.Fatal(err)
		}
		for name, T := range map[string]*Dense{"tensor": T, "slice": view.(*Dense)} {
			assert.NoError(t, T.Memset(tc.valid), "%v of %v", name, tc.dt)
			assert.NoError(t, T.SetAt(tc.valid, 1, 2), "%v of %v", name, tc.dt)
			before := fmt.Sprint(T.Data())
			for _, x := range tc.invalid {
				assert.Error(t, T.Memset(x), "%v of %v: Memset(%T)", name, tc.dt, x)
				assert.Error(t, T.SetAt(x, 0, 0), "%v of %v: SetAt(%T)", name, tc.dt, x)
			}
			assert.Equal(t, before, fmt.Sprint(T.Data()), "%v of %v: an error changed the tensor", name, tc.dt)

			T.Zero()
			if x, err := T.At(1, 2); err != nil || !reflect.ValueOf(x).IsZero() {
				t.Errorf("%v of %v: Zero left %v, %v", name, tc.dt, x, err)
			}
		}
	}

	// At returns the underlying type of a defined type, so setting it has to work too
	T := New(WithShape(2), Of(Dtype{reflect.TypeOf(definedFloat(0))}))
	assert.NoError(t, T.SetAt(2.0, 0))
	assert.NoError(t, T.SetAt(definedFloat(3), 1))
	assert.Equal(t, []definedFloat{2, 3}, T.Data())
	assert.NoError(t, T.Memset(4.0))
	assert.Equal(t, []definedFloat{4, 4}, T.Data())
}

func TestCS_At_bounds(t *testing.T) {
	dense := []float64{0, 5, 0, 0, 0, 6}
	rows, cols, data := []int{0, 1}, []int{1, 2}, []float64{5, 6}
	transposed := CSRFromCoord(Shape{3, 2}, []int{1, 2}, []int{0, 1}, []float64{5, 6})
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	for name, T := range map[string]*CS{
		"CSR":        CSRFromCoord(Shape{2, 3}, rows, cols, data),
		"CSC":        CSCFromCoord(Shape{2, 3}, rows, cols, data),
		"transposed": transposed,
	} {
		for r := -3; r < 4; r++ {
			for c := -4; c < 5; c++ {
				coord := []int{r, c}
				got, err := T.At(coord...)
				if !reflect.DeepEqual(coord, []int{r, c}) {
					t.Errorf("%v: the coordinates of the caller changed to %v", name, coord)
				}
				if r < -2 || r >= 2 || c < -3 || c >= 3 {
					if err == nil {
						t.Errorf("%v: expected an error at (%d, %d), got %v", name, r, c, got)
					}
					if err = T.SetAt(1.0, coord...); err == nil {
						t.Errorf("%v: expected an error when setting (%d, %d)", name, r, c)
					}
					continue
				}
				if want := dense[(r+2)%2*3+(c+3)%3]; err != nil || got != want {
					t.Errorf("%v: want %v at (%d, %d), got %v, %v", name, want, r, c, got, err)
				}
				// only the elements that are stored can be set
				if err = T.SetAt(got, coord...); (err == nil) != (got != 0.0) {
					t.Errorf("%v: setting %v at (%d, %d): %v", name, got, r, c, err)
				}
				if err = T.SetAt(1, coord...); err == nil {
					t.Errorf("%v: expected an error for an int at (%d, %d)", name, r, c)
				}
			}
		}
	}
}

func TestZero_slices(t *testing.T) {
	for _, slices := range [][]Slice{{makeRS(0, 2), makeRS(0, 2)}, {nil, ss(1)}, {ss(1)}, {makeRS(0, 3, 2)}, {ss(1), ss(1)}} {
		for _, transposed := range []bool{false, true} {
			id := fmt.Sprintf("%v, transposed=%v", slices, transposed)
			create := func() (parent, view *Dense) {
				mask := make([]bool, 9)
				for i := range mask {
					mask[i] = true
				}
				parent = New(WithShape(3, 3), WithBacking(Range(Float64, 1, 10), mask))
				if transposed {
					if err := parent.T(); err != nil {
						t.Fatal(err)
					}
				}
				v, err := parent.Slice(slices...)
				if err != nil {
					t.Fatal(err)
				}
				return parent, v.(*Dense)
			}

			// Memset finds the elements of the slice
			marked, view := create()
			if err := view.Memset(100.0); err != nil {
				t.Fatal(err)
			}
			want, wantMask := Range(Float64, 1, 10).([]float64), make([]bool, 9)
			for i, x := range marked.Float64s() {
				wantMask[i] = x != 100
				if x == 100 {
					want[i] = 0
				}
			}

			parent, view := create()
			view.Zero()
			assert.Equal(t, want, parent.Float64s(), id)
			assert.Equal(t, wantMask, parent.mask, id)

			parent, view = create()
			assert.NoError(t, view.ResetMask())
			assert.Equal(t, wantMask, parent.mask, id)
		}
	}
}

func TestCS_SetAt(t *testing.T) {
	T := CSRFromCoord(Shape{2, 3}, []int{0, 1}, []int{1, 2}, []float64{5, 6})
	assert.NoError(t, T.SetAt(7.0, 0, 1))
	assert.NoError(t, T.SetAt(8.0, -1, -1))
	assert.Error(t, T.SetAt(9.0, 0))
	assert.Equal(t, []float64{0, 7, 0, 0, 0, 8}, T.Dense().Data())
}

func TestCS_T(t *testing.T) {
	for _, axes := range [][]int{nil, {1, 0}, {0, 1}, {0, 0}, {0}, {1, 2}} {
		T := CSRFromCoord(Shape{2, 3}, []int{0, 1}, []int{1, 2}, []float64{5, 6})
		err := T.T(axes...)
		wantShape, want := Shape{2, 3}, []float64{0, 5, 0, 0, 0, 6}
		switch fmt.Sprint(axes) {
		case "[]", "[1 0]":
			assert.NoError(t, err, "%v", axes)
			wantShape, want = Shape{3, 2}, []float64{0, 0, 5, 0, 0, 6}
		case "[0 1]":
			assert.NoError(t, err, "%v", axes)
		default:
			assert.Error(t, err, "%v", axes)
		}
		assert.True(t, wantShape.Eq(T.Shape()), "%v: got shape %v", axes, T.Shape())
		assert.Equal(t, want, T.Dense().Data(), "%v", axes)
	}
}
