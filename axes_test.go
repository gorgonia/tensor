package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Negative axes count from the end, and axes that do not exist are errors.
func TestAxes(t *testing.T) {
	asTensor := func(retVal *Dense, err error) (Tensor, error) { return retVal, err }
	indices := New(WithBacking([]int{1, 0, 1}))
	ops := map[string]struct {
		do    func(a *Dense, axis int) (Tensor, error)
		extra int // number of axes that the result has more than the input
		skip  int // an axis with another meaning
	}{
		"Argmax":     {do: func(a *Dense, axis int) (Tensor, error) { return Argmax(a, axis) }, skip: AllAxes},
		"Argmin":     {do: func(a *Dense, axis int) (Tensor, error) { return Argmin(a, axis) }, skip: AllAxes},
		"Repeat":     {do: func(a *Dense, axis int) (Tensor, error) { return Repeat(a, axis, 2) }, skip: AllAxes},
		"Concat":     {do: func(a *Dense, axis int) (Tensor, error) { return Concat(axis, a, a) }},
		"Stack":      {do: func(a *Dense, axis int) (Tensor, error) { return Stack(axis, a, a) }, extra: 1},
		"SoftMax":    {do: func(a *Dense, axis int) (Tensor, error) { return SoftMax(a, axis) }},
		"LogSoftMax": {do: func(a *Dense, axis int) (Tensor, error) { return LogSoftMax(a, axis) }},
		"SoftMaxB":   {do: func(a *Dense, axis int) (Tensor, error) { return SoftMaxB(a, a, axis) }},
		"Narrow": {do: func(a *Dense, axis int) (Tensor, error) {
			v, err := Narrow(a, axis, 1, 1)
			if err != nil {
				return nil, err
			}
			return v.Materialize(), nil
		}},
		"RollAxis":  {do: func(a *Dense, axis int) (Tensor, error) { return asTensor(a.RollAxis(axis, 0, true)) }},
		"ByIndices": {do: func(a *Dense, axis int) (Tensor, error) { return ByIndices(a, indices, axis) }},
		"ByIndicesB": {do: func(a *Dense, axis int) (Tensor, error) {
			selected, err := ByIndices(a, indices, axis)
			if err != nil {
				return nil, err
			}
			return ByIndicesB(a, selected, indices, axis)
		}},
	}
	for name, op := range ops {
		for _, shape := range []Shape{{4}, {2, 3}, {2, 3, 4}} {
			dims := len(shape) + op.extra
			a := New(WithShape(shape...), WithBacking(Range(Float64, 1, shape.TotalSize()+1)))
			for axis := -dims - 2; axis < dims+2; axis++ {
				if op.skip != 0 && axis == op.skip {
					continue
				}
				id := fmt.Sprintf("%v of %v along %d", name, shape, axis)
				got, err := op.do(a, axis)
				if name == "Repeat" && len(shape) == 1 && axis == 1 {
					continue // repeats the vector as the columns of a matrix
				}
				if axis < -dims || axis >= dims {
					assert.Error(t, err, id)
					continue
				}
				if err != nil {
					t.Errorf("%v: %v", id, err)
					continue
				}
				want, err := op.do(a, (axis+dims)%dims)
				if err != nil {
					t.Errorf("%v: %v", id, err)
					continue
				}
				if !want.Shape().Eq(got.Shape()) || fmt.Sprint(want) != fmt.Sprint(got) {
					t.Errorf("%v: want %v of shape %v, got %v of shape %v", id, want, want.Shape(), got, got.Shape())
				}
			}
		}
	}

	last, err := Concat(-1, New(WithShape(2, 1), WithBacking([]int{1, 2})), New(WithShape(2, 1), WithBacking([]int{3, 4})))
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []int{1, 3, 2, 4}, last.Data())
}

func TestTranspose_axes(t *testing.T) {
	for _, tc := range []struct{ axes, same []int }{
		{[]int{-1, 0, 1}, []int{2, 0, 1}},
		{[]int{-1, -2, -3}, []int{2, 1, 0}},
		{[]int{0, -1, 1}, []int{0, 2, 1}},
		{[]int{0, 1, -1}, []int{0, 1, 2}},
		{[]int{0, 0, 1}, nil},
		{[]int{0, 1, -2}, nil},
		{[]int{0, 1, 3}, nil},
		{[]int{-4, 1, 2}, nil},
		{[]int{0, 1}, nil},
	} {
		a := New(WithShape(2, 3, 4), WithBacking(Range(Float64, 0, 24)))
		axes := append([]int(nil), tc.axes...)
		got, err := Transpose(a, axes...)
		assert.Equal(t, tc.axes, axes, "the axes of the caller changed")
		if tc.same == nil {
			assert.Error(t, err, "%v", tc.axes)
			assert.Error(t, a.T(tc.axes...), "%v", tc.axes)
			assert.True(t, a.Shape().Eq(Shape{2, 3, 4}), "%v: an error changed the tensor", tc.axes)
			continue
		}
		if err != nil {
			t.Errorf("%v: %v", tc.axes, err)
			continue
		}
		want, err := Transpose(a, tc.same...)
		if err != nil {
			t.Fatal(err)
		}
		assert.True(t, want.Shape().Eq(got.Shape()), "%v: want shape %v, got %v", tc.axes, want.Shape(), got.Shape())
		assert.Equal(t, want.Data(), got.Data(), "%v", tc.axes)
	}
	// vectors and matrices have their own code
	for _, shape := range []Shape{{1, 3}, {3, 1}, {1, 1}, {2, 3}} {
		a := New(WithShape(shape...), Of(Float64))
		for _, axes := range [][]int{{0, 0}, {1, 1}, {0, 2}, {-3, 0}} {
			assert.Error(t, a.T(axes...), "%v of %v", axes, shape)
			assert.True(t, a.Shape().Eq(shape), "%v of %v: an error changed the shape to %v", axes, shape, a.Shape())
		}
		assert.NoError(t, a.T(-1, 0))
		assert.True(t, a.Shape().Eq(Shape{shape[1], shape[0]}), "%v: got %v", shape, a.Shape())
	}
}

func TestDifferentTypes(t *testing.T) {
	a, b := New(WithShape(2, 2), Of(Float64)), New(WithShape(2, 2), Of(Float32))
	transposed := New(WithShape(2, 2), Of(Float64))
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	for _, a := range []*Dense{a, transposed} {
		_, err := Concat(0, a, b)
		assert.Error(t, err)
		_, err = Stack(0, a, b)
		assert.Error(t, err)
		assert.Error(t, Copy(a, b))
		assert.Error(t, Copy(b, a))
	}
}

func TestRepeat_invalid(t *testing.T) {
	_, err := Repeat(New(WithShape(2, 2), Of(Float64)), 0, -1)
	assert.Error(t, err)
	for _, axis := range []int{-2, 2} {
		_, err = Repeat(New(FromScalar(1.0)), axis, 2)
		assert.Error(t, err, "scalar along %d", axis)
	}
}

func TestI_diagonals(t *testing.T) {
	for _, dt := range []Dtype{Float64, Int, Complex64} {
		for r := 1; r < 5; r++ {
			for c := 1; c < 5; c++ {
				for k := -6; k <= 6; k++ {
					got := I(dt, r, c, k)
					for i := 0; i < r; i++ {
						for j := 0; j < c; j++ {
							x, err := got.At(i, j)
							if err != nil {
								t.Fatal(err)
							}
							want := "0"
							if j == i+k {
								want = "1"
							}
							if dt == Complex64 {
								want = "(" + want + "+0i)"
							}
							if fmt.Sprint(x) != want {
								t.Errorf("I(%v, %d, %d, %d): want %v at (%d, %d), got %v", dt, r, c, k, want, i, j, x)
							}
						}
					}
				}
			}
		}
	}
}

// These results are written out, instead of compared with those of positive axes.
func TestAxes_values(t *testing.T) {
	a := New(WithShape(2, 2), WithBacking([]float64{1, 2, 4, 3}))
	for _, tc := range []struct {
		name  string
		do    func() (Tensor, error)
		shape Shape
		want  []interface{}
	}{
		{"Argmax -2", func() (Tensor, error) { return Argmax(a, -2) }, Shape{2}, []interface{}{1, 1}},
		{"Argmin -2", func() (Tensor, error) { return Argmin(a, -2) }, Shape{2}, []interface{}{0, 0}},
		{"Argmax of all", func() (Tensor, error) { return Argmax(a, AllAxes) }, Shape{}, []interface{}{2}},
		{"Repeat -2", func() (Tensor, error) { return Repeat(a, -2, 1, 2) }, Shape{3, 2}, []interface{}{1.0, 2.0, 4.0, 3.0, 4.0, 3.0}},
		{"Repeat of all", func() (Tensor, error) { return Repeat(a, AllAxes, 2) }, Shape{8}, []interface{}{1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 3.0, 3.0}},
		{"Concat -1", func() (Tensor, error) { return Concat(-1, a, a) }, Shape{2, 4}, []interface{}{1.0, 2.0, 1.0, 2.0, 4.0, 3.0, 4.0, 3.0}},
		{"ByIndices -1", func() (Tensor, error) { return ByIndices(a, New(WithBacking([]int{1})), -1) }, Shape{2, 1}, []interface{}{2.0, 3.0}},
		{"Transpose -1 0", func() (Tensor, error) { return Transpose(a, -1, 0) }, Shape{2, 2}, []interface{}{1.0, 4.0, 2.0, 3.0}},
	} {
		got, err := tc.do()
		if err := wantElements(got, err, tc.shape, tc.want...); err != nil {
			t.Errorf("%v: %v", tc.name, err)
		}
	}
}
