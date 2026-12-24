package tensor

import (
	"bytes"
	"encoding/gob"
	"math"
	"testing"
)

// Masked elements are not added to an increment tensor, even if there is only one element.
func TestIncr_maskedElement(t *testing.T) {
	masked := func() *Dense { return New(WithBacking([]float64{5}, []bool{true})) }
	for name, op := range map[string]func(incr Tensor) (Tensor, error){
		"Neg":        func(r Tensor) (Tensor, error) { return Neg(masked(), WithIncr(r)) },
		"Add":        func(r Tensor) (Tensor, error) { return Add(masked(), masked(), WithIncr(r)) },
		"Mul scalar": func(r Tensor) (Tensor, error) { return Mul(masked(), 2.0, WithIncr(r)) },
		"MaxBetween": func(r Tensor) (Tensor, error) { return MaxBetween(masked(), masked(), WithIncr(r)) },
		"Gt":         func(r Tensor) (Tensor, error) { return Gt(masked(), 1.0, WithIncr(r)) },
		"Clamp":      func(r Tensor) (Tensor, error) { return Clamp(masked(), 0.0, 9.0, WithIncr(r)) },
	} {
		incr := New(WithBacking([]float64{1}))
		r, err := op(incr)
		if err := wantElements(r, err, Shape{}, 1.0); err != nil {
			t.Errorf("%v: %v", name, err)
		}
	}
}

// A masked element of an increment tensor keeps its value and its mask.
func TestIncr_maskedIncrement(t *testing.T) {
	five := func() *Dense { return New(WithBacking([]float64{5})) }
	for name, op := range map[string]func(incr Tensor) (Tensor, error){
		"Neg":        func(r Tensor) (Tensor, error) { return Neg(five(), WithIncr(r)) },
		"Add":        func(r Tensor) (Tensor, error) { return Add(five(), five(), WithIncr(r)) },
		"Add scalar": func(r Tensor) (Tensor, error) { return Add(five(), 2.0, WithIncr(r)) },
		"Mul scalar": func(r Tensor) (Tensor, error) { return Mul(five(), 2.0, WithIncr(r)) },
		"MaxBetween": func(r Tensor) (Tensor, error) { return MaxBetween(five(), five(), WithIncr(r)) },
		"Gt":         func(r Tensor) (Tensor, error) { return Gt(five(), 1.0, WithIncr(r)) },
		"Clamp":      func(r Tensor) (Tensor, error) { return Clamp(five(), 0.0, 9.0, WithIncr(r)) },
	} {
		incr := New(WithBacking([]float64{1}, []bool{true}))
		if _, err := op(incr); err != nil || incr.Get(0) != 1.0 || !incr.IsMasked() {
			t.Errorf("%v: the increment changed to %v, masked: %v (error: %v)", name, incr.Get(0), incr.IsMasked(), err)
		}
	}
}

// Like in PyTorch, the result is NaN if any of the numbers is.
func TestMinMax_NaN(t *testing.T) {
	nan := math.NaN()
	a, b := New(WithShape(2, 2), WithBacking([]float64{1, nan, 3, 4})), New(WithShape(2, 2), WithBacking([]float64{nan, 1, 2, 5}))
	inf32 := New(WithBacking([]float32{float32(nan), float32(math.Inf(1)), float32(math.Inf(-1))}))
	for name, tc := range map[string]struct {
		do    func() (Tensor, error)
		shape Shape
		want  []interface{}
	}{
		"MinBetween":         {func() (Tensor, error) { return MinBetween(a, b) }, Shape{2, 2}, []interface{}{nan, nan, 2.0, 4.0}},
		"MaxBetween":         {func() (Tensor, error) { return MaxBetween(a, b) }, Shape{2, 2}, []interface{}{nan, nan, 3.0, 5.0}},
		"MinBetween, scalar": {func() (Tensor, error) { return MinBetween(a, 2.0) }, Shape{2, 2}, []interface{}{1.0, nan, 2.0, 2.0}},
		"MaxBetween, NaN":    {func() (Tensor, error) { return MaxBetween(nan, a) }, Shape{2, 2}, []interface{}{nan, nan, nan, nan}},
		"Max":                {func() (Tensor, error) { return a.Max() }, Shape{}, []interface{}{nan}},
		"Min":                {func() (Tensor, error) { return inf32.Min() }, Shape{}, []interface{}{float32(nan)}},
		"Max of rows":        {func() (Tensor, error) { return a.Max(1) }, Shape{2}, []interface{}{nan, 4.0}},
		"Min of columns":     {func() (Tensor, error) { return b.Min(0) }, Shape{2}, []interface{}{nan, 1.0}},
	} {
		got, err := tc.do()
		if err := wantElements(got, err, tc.shape, tc.want...); err != nil {
			t.Errorf("%v: %v", name, err)
		}
	}
}

func TestGob_scalars(t *testing.T) {
	for _, x := range []interface{}{3.5, "a string", true, int8(-3), complex(1, 2)} {
		var buf bytes.Buffer
		got := new(Dense)
		err := gob.NewEncoder(&buf).Encode(New(FromScalar(x)))
		if err == nil {
			err = gob.NewDecoder(&buf).Decode(got)
		}
		if err := wantElements(got, err, Shape{}, x); err != nil {
			t.Errorf("%v: %v", x, err)
		}
	}
}

// Slices with one element are scalars, wherever they end.
func TestSlice_oneElement(t *testing.T) {
	for _, order := range []ConsOpt{WithShape(2, 3), AsFortran(nil)} {
		T := New(Of(Float64), WithShape(2, 3), order)
		if err := T.SetAt(7.0, 1, 1); err != nil {
			t.Fatal(err)
		}
		for _, s := range [][]Slice{{makeRS(1, 2), makeRS(1, 2)}, {makeRS(1, 2), makeRS(1, 3, 2)}, {makeRS(1, 2, 5), makeRS(1, 3, 5)}} {
			v, err := T.Slice(s...)
			if err := wantElements(v, err, Shape{}, 7.0); err != nil {
				t.Errorf("%v: %v", s, err)
			}
			if shape, err := T.Shape().S(s...); err != nil || !shape.IsScalar() {
				t.Errorf("%v: want the shape of a scalar, got %v (error: %v)", s, shape, err)
			}
		}
	}
}
