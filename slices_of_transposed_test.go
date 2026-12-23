package tensor

import (
	"fmt"
	"testing"
)

// Slicing a tensor that was transposed without moving its elements returns a view whose elements are not next to each other.
func TestSlicesOfTransposed(t *testing.T) {
	plain := func(T Tensor) *Dense {
		shape := T.Shape().Clone()
		retVal := New(WithShape(shape...), Of(Float64))
		for i := 0; i < shape.TotalSize(); i++ {
			coord, err := Itol(i, shape, shape.CalcStrides())
			if err != nil {
				t.Fatal(err)
			}
			x, err := T.At(coord...)
			if err != nil {
				t.Fatal(err)
			}
			if err = retVal.SetAt(x, coord...); err != nil {
				t.Fatal(err)
			}
		}
		return retVal
	}
	square := func(x float64) float64 { return x * x }
	ops := map[string]func(a, b *Dense) (Tensor, error){
		"Add":         func(a, b *Dense) (Tensor, error) { return Add(a, b) },
		"Add, second": func(a, b *Dense) (Tensor, error) { return Add(b, a) },
		"Add, unsafe": func(a, b *Dense) (Tensor, error) { return Add(a, b, UseUnsafe()) },
		"Add scalar":  func(a, b *Dense) (Tensor, error) { return Add(a, 1.0) },
		"Gt":          func(a, b *Dense) (Tensor, error) { return Gt(a, b, AsSameType()) },
		"Neg":         func(a, b *Dense) (Tensor, error) { return Neg(a) },
		"Apply":       func(a, b *Dense) (Tensor, error) { return a.Apply(square) },
		"Sum":         func(a, b *Dense) (Tensor, error) { return a.Sum(0) },
		"Concat":      func(a, b *Dense) (Tensor, error) { return a.Concat(0, b) },
		"Materialize": func(a, b *Dense) (Tensor, error) { return a.Materialize(), nil },
		"Clone":       func(a, b *Dense) (Tensor, error) { return a.Clone().(*Dense), nil },
		"Copy from":   func(a, b *Dense) (Tensor, error) { return b, Copy(b, a) },
		"Copy to":     func(a, b *Dense) (Tensor, error) { return a, Copy(a, b) },
	}
	transposed := []struct {
		name   string
		shape  Shape
		axes   []int
		opts   []ConsOpt
		slices [][]Slice
	}{
		{"row major matrix", Shape{4, 3}, nil, nil, [][]Slice{{nil}, {makeRS(0, 2)}, {makeRS(1, 3)}, {nil, makeRS(1, 3)}, {makeRS(0, 2), makeRS(0, 2)}, {ss(1)}, {nil, ss(1)}, {makeRS(0, 3, 2)}}},
		{"col major matrix", Shape{4, 3}, nil, []ConsOpt{AsFortran(nil)}, [][]Slice{{nil}, {makeRS(0, 2)}, {makeRS(1, 3)}, {nil, makeRS(1, 3)}, {makeRS(0, 2), makeRS(0, 2)}, {ss(1)}, {nil, ss(1)}, {nil, makeRS(0, 4, 2)}}},
		{"row major 3-tensor", Shape{2, 3, 4}, nil, nil, [][]Slice{{nil}, {makeRS(1, 3)}, {nil, makeRS(0, 2)}, {nil, nil, ss(1)}, {ss(2)}}},
		{"row major 3-tensor, last axes", Shape{2, 3, 4}, []int{0, 2, 1}, nil, [][]Slice{{nil}, {makeRS(0, 2)}, {ss(1)}, {ss(1), makeRS(0, 2)}, {nil, makeRS(1, 3)}}},
		{"col major 3-tensor", Shape{2, 3, 4}, []int{1, 0, 2}, []ConsOpt{AsFortran(nil)}, [][]Slice{{nil}, {makeRS(1, 3)}, {nil, nil, ss(1)}, {nil, nil, makeRS(1, 3)}}},
	}
	for _, tc := range transposed {
		for _, slices := range tc.slices {
			view := func() (parent, view *Dense) {
				parent = New(append([]ConsOpt{WithShape(tc.shape...), Of(Float64)}, tc.opts...)...)
				for i := range parent.Float64s() {
					parent.Set(i, float64(i+1))
				}
				if err := parent.T(tc.axes...); err != nil {
					t.Fatal(err)
				}
				v, err := parent.Slice(slices...)
				if err != nil {
					t.Fatal(err)
				}
				return parent, v.(*Dense)
			}
			for name, op := range ops {
				id := fmt.Sprintf("%v of slice %v of transposed %v", name, slices, tc.name)
				parent, a := view()
				size := a.Shape().TotalSize()
				b := func() *Dense {
					return New(WithShape(a.Shape().Clone()...), WithBacking(Range(Float64, 5, 5+size)))
				}
				inView := make(map[float64]bool)
				for _, x := range plain(a).Float64s() {
					inView[x] = true
				}
				before := append([]float64(nil), parent.Float64s()...)

				want, err := op(plain(a), b())
				if err != nil {
					t.Fatalf("%v: %v", id, err)
				}
				got, err := op(a, b())
				if err != nil {
					t.Errorf("%v: %v", id, err)
					continue
				}
				if !got.Shape().Eq(want.Shape()) {
					t.Errorf("%v: want shape %v, got %v", id, want.Shape(), got.Shape())
					continue
				}
				if w, g := fmt.Sprint(plain(want).Data()), fmt.Sprint(plain(got).Data()); w != g {
					t.Errorf("%v: want %v, got %v", id, w, g)
				}
				for i, x := range parent.Float64s() {
					if x != before[i] && !inView[before[i]] {
						t.Errorf("%v: changed an element outside of the slice", id)
						break
					}
				}
			}
		}
	}
}
