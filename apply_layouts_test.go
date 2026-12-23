package tensor

import (
	"errors"
	"fmt"
	"testing"
)

// applyTensor makes a tensor with the elements first, first+1... in row major order.
func applyTensor(layout string, shape Shape, first float64) *Dense {
	var T *Dense
	switch layout {
	case "rowMajor":
		T = New(WithShape(shape...), Of(Float64))
	case "colMajor":
		T = New(WithShape(shape...), Of(Float64), AsFortran(nil))
	case "transposed":
		reversed := make(Shape, len(shape))
		for i := range shape {
			reversed[i] = shape[len(shape)-1-i]
		}
		T = New(WithShape(reversed...), Of(Float64))
		if len(shape) > 1 {
			if err := T.T(); err != nil {
				panic(err)
			}
		}
	case "view":
		larger, slices := make(Shape, len(shape)), make([]Slice, len(shape))
		for i, dim := range shape {
			larger[i], slices[i] = dim+2, makeRS(1, 1+dim)
		}
		view, err := New(WithShape(larger...), Of(Float64)).Slice(slices...)
		if err != nil {
			panic(err)
		}
		T = view.(*Dense)
	}
	for i := 0; i < shape.TotalSize(); i++ {
		if err := T.SetAt(first+float64(i), applyCoord(shape, i)...); err != nil {
			panic(err)
		}
	}
	return T
}

func applyCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

func checkApplied(T Tensor, shape Shape, want func(x float64) float64) string {
	if !T.Shape().Eq(shape) {
		return fmt.Sprintf("want shape %v, got %v", shape, T.Shape())
	}
	for i := 0; i < shape.TotalSize(); i++ {
		coord := applyCoord(shape, i)
		if got, err := T.At(coord...); err != nil || got != want(float64(i)) {
			return fmt.Sprintf("want %v at %v, got %v, %v", want(float64(i)), coord, got, err)
		}
	}
	return ""
}

func TestDense_Apply_layouts(t *testing.T) {
	f := func(x float64) float64 { return x*x + 1 }
	fns := map[string]interface{}{
		"func":            f,
		"func with error": func(x float64) (float64, error) { return f(x), nil },
	}
	layouts := []string{"rowMajor", "colMajor", "transposed", "view"}
	for fnName, fn := range fns {
		for _, shape := range []Shape{{4}, {3, 4}, {2, 3, 2}} {
			for _, la := range layouts {
				fromA := func(x float64) float64 { return f(x + 1) }
				unchanged := func(x float64) float64 { return x + 1 }

				for how, opts := range map[string][]FuncOpt{"safe": nil, "unsafe": {UseUnsafe()}} {
					name := fmt.Sprintf("%v/%v/%v/%v", fnName, shape, la, how)
					a := applyTensor(la, shape, 1)
					got, err := a.Apply(fn, opts...)
					if err != nil {
						t.Errorf("%v: %v", name, err)
						continue
					}
					if s := checkApplied(got, shape, fromA); s != "" {
						t.Errorf("%v: %v", name, s)
					}
					if s := checkApplied(a, shape, unchanged); s != "" && how == "safe" {
						t.Errorf("%v, a: %v", name, s)
					}
				}

				for _, lr := range layouts[:3] {
					for _, how := range []string{"reuse", "reuse and unsafe", "incr", "incr and unsafe"} {
						name := fmt.Sprintf("%v/%v/%v/%v %v", fnName, shape, la, how, lr)
						a, dest := applyTensor(la, shape, 1), applyTensor(lr, shape, 50)
						opts, want := []FuncOpt{WithReuse(dest)}, fromA
						switch how {
						case "reuse and unsafe":
							opts = append(opts, UseUnsafe())
						case "incr", "incr and unsafe":
							opts, want = []FuncOpt{WithIncr(dest)}, func(x float64) float64 { return x + 50 + f(x+1) }
							if how == "incr and unsafe" {
								opts = append(opts, UseUnsafe())
							}
						}
						got, err := a.Apply(fn, opts...)
						if err != nil {
							t.Errorf("%v: %v", name, err)
							continue
						}
						if got != Tensor(dest) {
							t.Errorf("%v: expected the tensor that was passed in", name)
						}
						if s := checkApplied(got, shape, want); s != "" {
							t.Errorf("%v: %v", name, s)
						}
						if s := checkApplied(a, shape, unchanged); s != "" {
							t.Errorf("%v, a: %v", name, s)
						}
					}
				}
			}
		}
	}
}

// The reuse tensor can share its memory with the input.
func TestDense_Apply_sharedMemory(t *testing.T) {
	double := func(x float64) float64 { return 2 * x }
	shape := Shape{3, 3}

	a := applyTensor("rowMajor", shape, 1)
	if got, err := a.Apply(double, WithReuse(a)); err != nil {
		t.Error(err)
	} else if s := checkApplied(got, shape, func(x float64) float64 { return 2 * (x + 1) }); s != "" {
		t.Errorf("reuse: %v", s)
	}

	a = applyTensor("rowMajor", shape, 1)
	if got, err := a.Apply(double, WithIncr(a)); err != nil {
		t.Error(err)
	} else if s := checkApplied(got, shape, func(x float64) float64 { return 3 * (x + 1) }); s != "" {
		t.Errorf("incr: %v", s)
	}

	a = applyTensor("rowMajor", shape, 1)
	transposed := a.ShallowClone()
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	if got, err := a.Apply(double, WithReuse(transposed)); err != nil {
		t.Error(err)
	} else if s := checkApplied(got, shape, func(x float64) float64 { return 2 * (x + 1) }); s != "" {
		t.Errorf("transposed: %v", s)
	}
}

func TestDense_Apply_error(t *testing.T) {
	fail := func(x float64) (float64, error) { return 0, errors.New("failed") }
	a, dest := applyTensor("rowMajor", Shape{2, 3}, 1), applyTensor("rowMajor", Shape{2, 3}, 50)
	if _, err := a.Apply(fail, WithIncr(dest)); err == nil {
		t.Error("expected an error")
	}
	if s := checkApplied(dest, Shape{2, 3}, func(x float64) float64 { return x + 50 }); s != "" {
		t.Errorf("the increment tensor changed: %v", s)
	}
	if _, err := a.Apply(fail, WithReuse(dest)); err == nil {
		t.Error("expected an error")
	}
	if s := checkApplied(a, Shape{2, 3}, func(x float64) float64 { return x + 1 }); s != "" {
		t.Errorf("the input changed: %v", s)
	}
}
