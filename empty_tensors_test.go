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
