package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

// reduceCoord returns the coordinate of the i-th element of a tensor in row major order.
func reduceCoord(shape Shape, i int) []int {
	coord := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		coord[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return coord
}

// reduceTensor returns a tensor with a layout. Element i in row major order is f(i).
func reduceTensor(t *testing.T, layout string, shape Shape, f func(i int) float64) *Dense {
	t.Helper()
	var T *Dense
	switch layout {
	case "row major":
		T = New(WithShape(shape...), Of(Float64))
	case "col major":
		T = New(WithShape(shape...), Of(Float64), AsFortran(nil))
	case "transposed":
		reversed := make(Shape, len(shape))
		for i, dim := range shape {
			reversed[len(shape)-1-i] = dim
		}
		T = New(WithShape(reversed...), Of(Float64))
		if len(shape) > 1 {
			if err := T.T(); err != nil {
				t.Fatal(err)
			}
		}
	case "view":
		larger, slices := make(Shape, len(shape)), make([]Slice, len(shape))
		for i, dim := range shape {
			larger[i], slices[i] = dim+2, makeRS(1, 1+dim)
			if dim == 1 {
				larger[i], slices[i] = 1, nil // slicing would remove the axis
			}
		}
		view, err := New(WithShape(larger...), Of(Float64)).Slice(slices...)
		if err != nil {
			t.Fatal(err)
		}
		T = view.(*Dense)
	}
	if !T.Shape().Eq(shape) {
		t.Fatalf("%v: want shape %v, got %v", layout, shape, T.Shape())
	}
	for i := 0; i < shape.TotalSize(); i++ {
		if err := T.SetAt(f(i), reduceCoord(shape, i)...); err != nil {
			t.Fatal(err)
		}
	}
	return T
}

func reduceValues(t *testing.T, T Tensor) []float64 {
	t.Helper()
	if T.Shape().IsScalar() {
		return []float64{T.ScalarValue().(float64)}
	}
	retVal := make([]float64, T.Shape().TotalSize())
	for i := range retVal {
		x, err := T.At(reduceCoord(T.Shape(), i)...)
		if err != nil {
			t.Fatal(err)
		}
		retVal[i] = x.(float64)
	}
	return retVal
}

// reduceWant reduces the elements of f with a plain loop. The axes must not be negative.
func reduceWant(shape Shape, axes []int, f func(i int) float64, fn func(a, b float64) float64) (Shape, []float64) {
	reduced := make(map[int]bool)
	for _, axis := range axes {
		reduced[axis] = true
	}
	want := Shape{}
	for axis, dim := range shape {
		if !reduced[axis] {
			want = append(want, dim)
		}
	}
	values, seen := make([]float64, want.TotalSize()), make([]bool, want.TotalSize())
	for i := 0; i < shape.TotalSize(); i++ {
		at := 0
		for axis, c := range reduceCoord(shape, i) {
			if !reduced[axis] {
				at = at*shape[axis] + c
			}
		}
		if seen[at] {
			values[at] = fn(values[at], f(i))
		} else {
			values[at], seen[at] = f(i), true
		}
	}
	return want, values
}

var reduceLayouts = []string{"row major", "col major", "transposed", "view"}

func reduceInput(i int) float64 { return float64((i*7)%11 - 20) }

func reduceAdd(a, b float64) float64 { return a + b }

func TestReductions_layouts(t *testing.T) {
	ops := []struct {
		name string
		do   func(a *Dense, along ...int) (*Dense, error)
		fn   func(a, b float64) float64
	}{
		{"Sum", (*Dense).Sum, reduceAdd},
		{"Max", (*Dense).Max, func(a, b float64) float64 {
			if a > b {
				return a
			}
			return b
		}},
		{"Min", (*Dense).Min, func(a, b float64) float64 {
			if a < b {
				return a
			}
			return b
		}},
	}
	for _, shape := range []Shape{{4}, {3, 4}, {1, 3}, {3, 1}, {2, 3, 4}, {2, 1, 3}, {2, 3, 2, 3}} {
		dims := len(shape)
		alongs := [][]int{{}, {-1}, {-dims}}
		for i := 0; i < dims; i++ {
			alongs = append(alongs, []int{i})
			for j := i + 1; j < dims; j++ {
				alongs = append(alongs, []int{i, j}, []int{j, i}, []int{i - dims, j})
			}
		}
		for _, along := range alongs {
			axes := make([]int, 0, dims)
			for _, axis := range along {
				axes = append(axes, (axis+dims)%dims)
			}
			for i := 0; len(along) == 0 && i < dims; i++ {
				axes = append(axes, i)
			}
			for _, layout := range reduceLayouts {
				for _, op := range ops {
					id := fmt.Sprintf("%v of %v %v along %v", op.name, layout, shape, along)
					a := reduceTensor(t, layout, shape, reduceInput)
					before, passed := reduceValues(t, a), append([]int{}, along...)
					got, err := op.do(a, passed...)
					if err != nil {
						t.Errorf("%v: %v", id, err)
						continue
					}
					wantShape, want := reduceWant(shape, axes, reduceInput, op.fn)
					if !got.Shape().Eq(wantShape) {
						t.Errorf("%v: want shape %v, got %v", id, wantShape, got.Shape())
						continue
					}
					if x := reduceValues(t, got); !reflect.DeepEqual(x, want) {
						t.Errorf("%v: want %v, got %v", id, want, x)
					}
					if !reflect.DeepEqual(reduceValues(t, a), before) {
						t.Errorf("%v: the input changed", id)
					}
					if !reflect.DeepEqual(passed, along) {
						t.Errorf("%v: the axes of the caller changed to %v", id, passed)
					}
				}
			}
		}
	}
}

func TestStdEng_Reduce_destinations(t *testing.T) {
	old := func(int) float64 { return 100 }
	for _, shape := range []Shape{{4}, {3, 4}, {2, 3, 4}, {2, 3, 2, 3}} {
		for axis := 0; axis < len(shape); axis++ {
			wantShape, sums := reduceWant(shape, []int{axis}, reduceInput, reduceAdd)
			for _, layout := range reduceLayouts {
				for _, destLayout := range reduceLayouts[:3] {
					for _, incr := range []bool{false, true} {
						id := fmt.Sprintf("%v %v along %v, %v destination, incr=%v", layout, shape, axis, destLayout, incr)
						dest := New(FromScalar(100.0))
						if len(wantShape) > 0 {
							dest = reduceTensor(t, destLayout, wantShape, old)
						}
						opt, want := WithReuse(dest), sums
						if incr {
							opt, want = WithIncr(dest), make([]float64, len(sums))
							for i := range sums {
								want[i] = 100 + sums[i]
							}
						}
						got, err := StdEng{}.Reduce(reduceAdd, reduceTensor(t, layout, shape, reduceInput), axis, 0.0, opt)
						if err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						if got != Tensor(dest) {
							t.Errorf("%v: expected the tensor that was passed in", id)
						}
						if x := reduceValues(t, got); !reflect.DeepEqual(x, want) {
							t.Errorf("%v: want %v, got %v", id, want, x)
						}
					}
				}
			}
		}
	}

	// a reuse tensor that shares memory with the input
	a := reduceTensor(t, "row major", Shape{3, 4}, reduceInput)
	_, want := reduceWant(Shape{3, 4}, []int{0}, reduceInput, reduceAdd)
	reuse, err := a.Slice(makeRS(1, 2))
	if err != nil {
		t.Fatal(err)
	}
	got, err := StdEng{}.Reduce(reduceAdd, a, 0, 0.0, WithReuse(reuse.(*Dense)))
	if err != nil {
		t.Fatal(err)
	}
	if x := reduceValues(t, got); !reflect.DeepEqual(x, want) {
		t.Errorf("shared memory: want %v, got %v", want, x)
	}
}

func TestReductions_empty(t *testing.T) {
	for _, c := range []struct {
		shape Shape
		axis  int
		want  Shape
		isErr bool // whether there is no maximum
	}{
		{Shape{0, 3}, 0, Shape{3}, true},
		{Shape{0, 3}, 1, Shape{0}, false},
		{Shape{3, 0}, 1, Shape{3}, true},
		{Shape{2, 0, 3}, 1, Shape{2, 3}, true},
		{Shape{2, 0, 3}, 2, Shape{2, 0}, false},
	} {
		a := New(WithShape(c.shape...), Of(Float64))
		sum, err := a.Sum(c.axis)
		if err != nil {
			t.Errorf("Sum of %v along %v: %v", c.shape, c.axis, err)
			continue
		}
		if !sum.Shape().Eq(c.want) {
			t.Errorf("Sum of %v along %v: want shape %v, got %v", c.shape, c.axis, c.want, sum.Shape())
		}
		for _, x := range reduceValues(t, sum) {
			if x != 0 {
				t.Errorf("Sum of %v along %v: want 0, got %v", c.shape, c.axis, x)
			}
		}
		if _, err := a.Max(c.axis); (err != nil) != c.isErr {
			t.Errorf("Max of %v along %v: want an error: %v, got %v", c.shape, c.axis, c.isErr, err)
		}
	}
}

func TestReductions_invalidAxes(t *testing.T) {
	a := New(WithShape(3, 4), Of(Float64))
	for _, along := range [][]int{{2}, {-3}, {0, 0}, {1, -1}, {0, 2}, {0, 1, 2}} {
		if _, err := a.Sum(along...); err == nil {
			t.Errorf("expected an error for the axes %v", along)
		}
	}
}
