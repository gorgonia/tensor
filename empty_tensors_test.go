package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSlice_empty(t *testing.T) {
	for _, tc := range []struct {
		slices []Slice
		want   Shape
	}{
		{[]Slice{makeRS(1, 1)}, Shape{0, 4}},
		{[]Slice{makeRS(0, 0)}, Shape{0, 4}},
		{[]Slice{makeRS(3, 3)}, Shape{0, 4}}, // like in PyTorch, it can start after the last element
		{[]Slice{nil, makeRS(2, 2)}, Shape{3, 0}},
		{[]Slice{makeRS(2, 2), makeRS(1, 1)}, Shape{0, 0}},
		{[]Slice{ss(1), makeRS(1, 1)}, Shape{0}},
		{[]Slice{makeRS(1, 1, 2)}, Shape{0, 4}},
	} {
		for name, T := range coordinateLayouts(t) {
			view, err := T.Slice(tc.slices...)
			if err != nil {
				t.Errorf("%v%v: %v", name, tc.slices, err)
				continue
			}
			assert.True(t, tc.want.Eq(view.Shape()), "%v%v: want shape %v, got %v", name, tc.slices, tc.want, view.Shape())
			assert.Equal(t, 0, view.(*Dense).len(), "%v%v", name, tc.slices)
			_, err = view.At(make([]int, view.Dims())...)
			assert.Error(t, err)

			// operations on the slice do not change the tensor that it was sliced from
			before := fmt.Sprint(T.Float64s())
			if err = view.(*Dense).Memset(100.0); err != nil {
				t.Errorf("%v%v: %v", name, tc.slices, err)
			}
			if _, err = Add(view, 1.0, UseUnsafe()); err != nil {
				t.Errorf("%v%v: %v", name, tc.slices, err)
			}
			assert.Equal(t, before, fmt.Sprint(T.Float64s()), "%v%v", name, tc.slices)
		}
		shape, err := Shape{3, 4}.S(tc.slices...)
		if err != nil {
			t.Fatal(err)
		}
		assert.True(t, tc.want.Eq(shape), "%v: want shape %v, got %v", tc.slices, tc.want, shape)
	}

	T := New(WithShape(3, 4), Of(Float64))
	for _, slice := range []Slice{makeRS(4, 4), makeRS(3, 4), makeRS(2, 1), makeRS(-1, -1)} {
		if _, err := T.Slice(slice); err == nil {
			t.Errorf("expected an error for the slice %v", slice)
		}
	}
}

func TestEmptyTensors(t *testing.T) {
	double := func(x float64) float64 { return 2 * x }
	ops := map[string]func(a *Dense) (Tensor, error){
		"Add":         func(a *Dense) (Tensor, error) { return Add(a, New(WithShape(a.Shape()...), Of(Float64))) },
		"Add itself":  func(a *Dense) (Tensor, error) { return Add(a, a) },
		"Add unsafe":  func(a *Dense) (Tensor, error) { return Add(a, a, UseUnsafe()) },
		"Add scalar":  func(a *Dense) (Tensor, error) { return Add(a, 1.0) },
		"scalar Sub":  func(a *Dense) (Tensor, error) { return Sub(1.0, a) },
		"Gt":          func(a *Dense) (Tensor, error) { return Gt(a, a) },
		"Gt scalar":   func(a *Dense) (Tensor, error) { return Gt(a, 1.0, AsSameType()) },
		"MaxBetween":  func(a *Dense) (Tensor, error) { return MaxBetween(a, a) },
		"Neg":         func(a *Dense) (Tensor, error) { return Neg(a) },
		"Clamp":       func(a *Dense) (Tensor, error) { return Clamp(a, 0.0, 1.0) },
		"Apply":       func(a *Dense) (Tensor, error) { return a.Apply(double) },
		"Clone":       func(a *Dense) (Tensor, error) { return a.Clone().(*Dense), nil },
		"Materialize": func(a *Dense) (Tensor, error) { return a.Materialize(), nil },
	}
	for _, shape := range []Shape{{0}, {0, 4}, {4, 0}, {2, 0, 3}} {
		tensors := map[string]*Dense{
			"row major": New(WithShape(shape...), Of(Float64)),
			"col major": New(WithShape(shape...), Of(Float64), AsFortran(nil)),
			"masked":    New(WithShape(shape...), Of(Float64), WithBacking([]float64{}, []bool{})),
		}
		for layout, a := range tensors {
			for name, op := range ops {
				got, err := op(a)
				if err != nil {
					t.Errorf("%v of %v %v: %v", name, layout, shape, err)
					continue
				}
				if !got.Shape().Eq(shape) {
					t.Errorf("%v of %v %v: unexpected shape %v", name, layout, shape, got.Shape())
				}
			}
			assert.Equal(t, "[]", fmt.Sprint(a), "%v %v", layout, shape)
			assert.Equal(t, layout == "masked", a.IsMasked(), "%v %v", layout, shape)

			for _, reverse := range []bool{false, true} {
				it := a.Iterator()
				if reverse {
					it.SetReverse()
				}
				for i := 0; i < 2; i++ {
					if at, err := it.Next(); err == nil {
						t.Errorf("iterator of %v %v, reverse=%v: unexpected element %d", layout, shape, reverse, at)
					}
					it.Reset()
				}
			}

			reversed := make(Shape, len(shape))
			for i, dim := range shape {
				reversed[len(shape)-1-i] = dim
			}
			if err := a.T(); err != nil {
				if _, ok := err.(NoOpError); !ok {
					t.Errorf("T of %v %v: %v", layout, shape, err)
				}
			}
			if err := a.Transpose(); err != nil {
				t.Errorf("Transpose of %v %v: %v", layout, shape, err)
			}
			assert.True(t, reversed.Eq(a.Shape()), "Transpose of %v %v: unexpected shape %v", layout, shape, a.Shape())
		}
	}
}

func TestEmptyTensors_linalg(t *testing.T) {
	filled := func(shape ...int) *Dense {
		return New(WithShape(shape...), WithBacking(Range(Float64, 1, Shape(shape).TotalSize()+1)))
	}
	empty := func(shape ...int) *Dense { return New(WithShape(shape...), Of(Float64)) }
	for _, tc := range []struct {
		name string
		do   func(a, b Tensor, opts ...FuncOpt) (Tensor, error)
		a, b *Dense
		want Shape
	}{
		{"MatMul", MatMul, empty(2, 0), empty(0, 3), Shape{2, 3}}, // each element is a sum of nothing
		{"MatMul", MatMul, empty(0, 2), filled(2, 3), Shape{0, 3}},
		{"MatMul", MatMul, filled(2, 3), empty(3, 0), Shape{2, 0}},
		{"MatVecMul", MatVecMul, empty(2, 0), empty(0), Shape{2}},
		{"MatVecMul", MatVecMul, empty(0, 2), filled(2), Shape{0}},
		{"Outer", Outer, empty(0), filled(3), Shape{0, 3}},
		{"Outer", Outer, filled(3), empty(0), Shape{3, 0}},
		{"Outer", Outer, empty(0), empty(0), Shape{0, 0}},
	} {
		id := fmt.Sprintf("%v of %v and %v", tc.name, tc.a.Shape(), tc.b.Shape())
		size := tc.want.TotalSize()
		reuse, incr := filled(tc.want...), filled(tc.want...)
		for option, opts := range map[string][]FuncOpt{"": nil, "WithReuse": {WithReuse(reuse)}, "WithIncr": {WithIncr(incr)}} {
			got, err := tc.do(tc.a, tc.b, opts...)
			if err != nil {
				t.Errorf("%v %v: %v", id, option, err)
				continue
			}
			want := make([]float64, size)
			if option == "WithIncr" {
				copy(want, Range(Float64, 1, size+1).([]float64))
			}
			assert.True(t, tc.want.Eq(got.Shape()), "%v %v: want shape %v, got %v", id, option, tc.want, got.Shape())
			assert.Equal(t, want, got.Data(), "%v %v", id, option)
		}
	}
	x, err := Inner(empty(0), empty(0))
	assert.NoError(t, err)
	assert.Equal(t, 0.0, x)
}

func TestEmptyTensors_axes(t *testing.T) {
	for _, shape := range []Shape{{0, 4}, {4, 0}, {2, 0, 3}} {
		for axis := 0; axis < len(shape); axis++ {
			a := New(WithShape(shape...), Of(Float64))
			id := fmt.Sprintf("%v along %d", shape, axis)

			stackShape := append(append(append(Shape{}, shape[:axis]...), 2), shape[axis:]...)
			stacked, err := Stack(axis, a, a)
			if err != nil {
				t.Errorf("Stack of %v: %v", id, err)
			} else {
				assert.True(t, stackShape.Eq(stacked.Shape()), "Stack of %v: got %v", id, stacked.Shape())
			}

			for _, dt := range []Dtype{Float64, Float32} {
				x := New(WithShape(shape...), Of(dt))
				for name, op := range map[string]func() (Tensor, error){
					"SoftMax":     func() (Tensor, error) { return SoftMax(x, axis) },
					"LogSoftMax":  func() (Tensor, error) { return LogSoftMax(x, axis) },
					"SoftMaxB":    func() (Tensor, error) { return SoftMaxB(x, x, axis) },
					"LogSoftMaxB": func() (Tensor, error) { return LogSoftMaxB(x, x, axis) },
				} {
					got, err := op()
					if err != nil {
						t.Errorf("%v of %v: %v", name, id, err)
						continue
					}
					assert.True(t, shape.Eq(got.Shape()), "%v of %v: got %v", name, id, got.Shape())
				}
			}

			for name, op := range map[string]func(Tensor, int) (Tensor, error){"Argmax": Argmax, "Argmin": Argmin} {
				got, err := op(a, axis)
				if shape[axis] == 0 {
					assert.Error(t, err, "%v of %v", name, id)
					continue
				}
				if err != nil {
					t.Errorf("%v of %v: %v", name, id, err)
					continue
				}
				assert.Equal(t, 0, got.Shape().TotalSize(), "%v of %v", name, id)
			}
		}
		for _, axis := range []int{AllAxes, -len(shape) - 1, len(shape)} {
			_, err := Argmax(New(WithShape(shape...), Of(Float64)), axis)
			assert.Error(t, err, "Argmax of %v along %d", shape, axis)
			_, err = Argmin(New(WithShape(shape...), Of(Float64)), axis)
			assert.Error(t, err, "Argmin of %v along %d", shape, axis)
		}
	}

	selected, err := ByIndices(New(WithShape(3, 2), Of(Float64)), New(WithShape(0), Of(Int)), 0)
	if err != nil {
		t.Fatal(err)
	}
	assert.True(t, Shape{0, 2}.Eq(selected.Shape()), "got %v", selected.Shape())
	assert.False(t, New(WithShape(0, 4), Of(Float64)).IsMasked())
}

func TestEmptyTensors_contract(t *testing.T) {
	for _, tc := range []struct {
		a, b         Shape
		axesA, axesB []int
		want         Shape
	}{
		{Shape{2, 0}, Shape{0, 3}, []int{1}, []int{0}, Shape{2, 3}}, // each element is a sum of nothing
		{Shape{2, 0}, Shape{3, 0}, []int{1}, []int{1}, Shape{2, 3}},
		{Shape{2, 0, 4}, Shape{0, 4, 3}, []int{1, 2}, []int{0, 1}, Shape{2, 3}},
		{Shape{0}, Shape{0}, []int{0}, []int{0}, Shape{1}},
		{Shape{0, 0}, Shape{0, 0}, []int{0, 1}, []int{0, 1}, Shape{1}},
		{Shape{2, 0, 3}, Shape{3, 2}, []int{2}, []int{0}, Shape{2, 0, 2}},
		{Shape{2, 3}, Shape{3, 0, 2}, []int{1}, []int{0}, Shape{2, 0, 2}},
		{Shape{0, 2}, Shape{3}, nil, nil, Shape{0, 2, 3}},
	} {
		a := New(WithShape(tc.a...), WithBacking(Range(Float64, 1, tc.a.TotalSize()+1)))
		b := New(WithShape(tc.b...), WithBacking(Range(Float64, 1, tc.b.TotalSize()+1)))
		got, err := Contract(a, b, tc.axesA, tc.axesB)
		if err != nil {
			t.Errorf("%v and %v: %v", tc.a, tc.b, err)
			continue
		}
		assert.True(t, tc.want.Eq(got.Shape()), "%v and %v: want shape %v, got %v", tc.a, tc.b, tc.want, got.Shape())
		assert.Equal(t, make([]float64, tc.want.TotalSize()), got.Data(), "%v and %v", tc.a, tc.b)
	}
}
