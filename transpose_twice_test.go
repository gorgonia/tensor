package tensor

import (
	"errors"
	"fmt"
	"reflect"
	"testing"
)

// transposeLayouts makes tensors with a shape, whose elements are laid out in memory in different ways. outer is the
// tensor that the memory belongs to.
var transposeLayouts = []struct {
	name string
	make func(shape Shape) (T, outer *Dense)
}{
	{"rowMajor", func(shape Shape) (T, outer *Dense) {
		T = New(WithShape(shape...), Of(Float64))
		return T, T
	}},
	{"colMajor", func(shape Shape) (T, outer *Dense) {
		T = New(WithShape(shape...), Of(Float64), AsFortran(nil))
		return T, T
	}},
	{"view", func(shape Shape) (T, outer *Dense) { return transposeView(shape) }},
	{"viewColMajor", func(shape Shape) (T, outer *Dense) { return transposeView(shape, AsFortran(nil)) }},
}

func transposeView(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
	larger := make(Shape, len(shape))
	slices := make([]Slice, len(shape))
	for i, dim := range shape {
		larger[i] = dim + 2
		slices[i] = makeRS(1, 1+dim)
	}
	outer = New(append(opts, WithShape(larger...), Of(Float64))...)
	for i := 0; i < outer.len(); i++ {
		outer.Set(i, float64(-1-i))
	}
	view, err := outer.Slice(slices...)
	if err != nil {
		panic(err)
	}
	return view.(*Dense), outer
}

func transposeCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

// permutations returns all the orders of n axes.
func permutations(n int) (retVal [][]int) {
	if n == 0 {
		return [][]int{{}}
	}
	for _, p := range permutations(n - 1) {
		for i := 0; i < n; i++ {
			q := append(append(append([]int{}, p[:i]...), n-1), p[i:]...)
			retVal = append(retVal, q)
		}
	}
	return retVal
}

// checkTransposed checks a tensor whose elements were 0, 1, 2... in row major order before the axes were permuted.
func checkTransposed(T *Dense, shape Shape, axes []int) string {
	want := make(Shape, len(shape))
	for i, axis := range axes {
		want[i] = shape[axis]
	}
	if !reflect.DeepEqual(T.Shape(), want) {
		return fmt.Sprintf("want shape %v, got %v", want, T.Shape())
	}
	for i := 0; i < want.TotalSize(); i++ {
		coord := transposeCoord(want, i)
		orig := make([]int, len(shape))
		for j, axis := range axes {
			orig[axis] = coord[j]
		}
		var x int
		for j, c := range orig {
			x = x*shape[j] + c
		}
		if got, err := T.At(coord...); err != nil || got != float64(x) {
			return fmt.Sprintf("want %v at %v, got %v, %v", x, coord, got, err)
		}
	}
	return ""
}

func TestDense_T_twice(t *testing.T) {
	compose := func(p, q []int) []int {
		retVal := make([]int, len(p))
		for i := range q {
			retVal[i] = p[q[i]]
		}
		return retVal
	}
	for _, layout := range transposeLayouts {
		for _, shape := range []Shape{{2, 3}, {3, 3}, {2, 3, 4}, {2, 2, 2}, {3, 2, 3}, {2, 3, 2, 2}} {
			for _, p := range permutations(len(shape)) {
				for _, q := range permutations(len(shape)) {
					for _, how := range []string{"T", "Clone", "ShallowClone"} {
						name := fmt.Sprintf("%v/%v/T(%v)/T(%v)/%v", layout.name, shape, p, q, how)
						T, outer := layout.make(shape)
						for i := 0; i < shape.TotalSize(); i++ {
							if err := T.SetAt(float64(i), transposeCoord(shape, i)...); err != nil {
								t.Fatal(err)
							}
						}
						before := append([]float64(nil), outer.Float64s()...)
						axes := append([]int(nil), p...)
						if err := T.T(axes...); err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						if s := checkTransposed(T, shape, p); s != "" {
							t.Fatalf("%v, once: %v", name, s)
						}
						first := T
						switch how {
						case "Clone":
							T = T.Clone().(*Dense)
						case "ShallowClone":
							if layout.name != "view" && layout.name != "viewColMajor" {
								continue // the clone may move the elements that they share
							}
							T = T.ShallowClone()
						}
						if err := T.T(q...); err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						if s := checkTransposed(T, shape, compose(p, q)); s != "" {
							t.Fatalf("%v, twice: %v", name, s)
						}
						if err := T.Transpose(); err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						if s := checkTransposed(T, shape, compose(p, q)); s != "" {
							t.Fatalf("%v, moved: %v", name, s)
						}
						if first != T {
							if s := checkTransposed(first, shape, p); s != "" {
								t.Fatalf("%v, original: %v", name, s)
							}
						}
						if !reflect.DeepEqual(axes, p) {
							t.Fatalf("%v: the axes of the caller changed to %v", name, axes)
						}
						if outer != first && !reflect.DeepEqual(outer.Float64s(), before) {
							t.Fatalf("%v: the elements of the sliced tensor moved", name)
						}
					}
				}
			}
		}
	}
}

func TestDense_T_undo(t *testing.T) {
	axes := []int{2, 0, 1}
	T := New(WithShape(2, 2, 2), WithBacking(Range(Float64, 0, 8)))
	if err := T.T(axes...); err != nil {
		t.Fatal(err)
	}
	T.UT()
	if s := checkTransposed(T, Shape{2, 2, 2}, []int{0, 1, 2}); s != "" {
		t.Error(s)
	}
	if want := []int{2, 0, 1}; !reflect.DeepEqual(axes, want) {
		t.Errorf("the axes of the caller changed to %v", axes)
	}
}

func TestDense_Transpose_slicedVector(t *testing.T) {
	for _, opts := range [][]ConsOpt{nil, {AsFortran(nil)}} {
		for _, shape := range []Shape{{4, 1}, {1, 4}} {
			outer := New(append(opts, WithShape(4, 4), Of(Float64))...)
			for i := 0; i < 16; i++ {
				if err := outer.SetAt(float64(i), i/4, i%4); err != nil {
					t.Fatal(err)
				}
			}
			before := append([]float64(nil), outer.Float64s()...)
			// slicing removes the axis with one element, so it is put back
			slices, want := []Slice{nil, ss(2)}, []float64{2, 6, 10, 14}
			if shape[0] == 1 {
				slices, want = []Slice{ss(2), nil}, []float64{8, 9, 10, 11}
			}
			view, err := outer.Slice(slices...)
			if err != nil {
				t.Fatal(err)
			}
			T := view.(*Dense)
			stride := T.Strides()[0]
			T.AP = MakeAP(shape.Clone(), []int{stride, stride}, T.o, T.Δ)

			check := func(what string) {
				if wantShape := (Shape{shape[1], shape[0]}); !reflect.DeepEqual(T.Shape(), wantShape) {
					t.Errorf("%v, %v: want shape %v, got %v", shape, what, wantShape, T.Shape())
				}
				for i, x := range want {
					if got, err := T.At(transposeCoord(T.Shape(), i)...); err != nil || got != x {
						t.Errorf("%v, %v: want %v at %d, got %v, %v", shape, what, x, i, got, err)
					}
				}
				if !reflect.DeepEqual(outer.Float64s(), before) {
					t.Errorf("%v, %v: the elements of the sliced tensor moved", shape, what)
				}
			}
			if err = T.T(); err != nil {
				t.Fatal(err)
			}
			check("T")
			if err = T.Transpose(); err != nil {
				t.Fatal(err)
			}
			check("Transpose")
		}
	}
}

// The axes of a reuse tensor are returned to a pool, so the tensor cannot keep them.
func TestReuse_transposed(t *testing.T) {
	reuse := New(WithShape(3, 2), Of(Float64))
	if err := reuse.T(); err != nil {
		t.Fatal(err)
	}
	if err := reuseCheckShape(reuse, Shape{2, 3}); err != nil {
		t.Fatal(err)
	}
	if axes := reuse.transposeAxes(); axes != nil {
		t.Errorf("the reuse tensor still has the axes %v", axes)
	}
}

// failingTransposer is an engine that cannot move the elements of a tensor.
type failingTransposer struct{ StdEng }

func (e failingTransposer) Transpose(t Tensor, expStrides []int) error {
	return errors.New("cannot transpose")
}

func TestDense_Transpose_error(t *testing.T) {
	shape, axes := Shape{2, 3, 4}, []int{2, 0, 1}
	T := New(WithShape(shape...), WithBacking(Range(Float64, 0, 24)), WithEngine(failingTransposer{}))
	if err := T.T(axes...); err != nil {
		t.Fatal(err)
	}
	if err := T.Transpose(); err == nil {
		t.Error("expected an error from Transpose")
	}
	if s := checkTransposed(T, shape, axes); s != "" {
		t.Errorf("after Transpose: %v", s)
	}
	if err := T.T(1, 0, 2); err == nil {
		t.Error("expected an error from T, which has to move the elements first")
	}
	if s := checkTransposed(T, shape, axes); s != "" {
		t.Errorf("after T: %v", s)
	}
	T.UT()
	if s := checkTransposed(T, shape, []int{0, 1, 2}); s != "" {
		t.Errorf("after UT: %v", s)
	}
}
