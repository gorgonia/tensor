package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

// selByIdxLayouts makes tensors of a shape, whose elements are laid out in memory in different ways.
var selByIdxLayouts = []struct {
	name       string
	contiguous bool // whether the tensor can be used as a reuse tensor
	make       func(shape Shape, opts ...ConsOpt) *Dense
}{
	{"rowMajor", true, func(shape Shape, opts ...ConsOpt) *Dense { return New(append(opts, WithShape(shape...))...) }},
	{"colMajor", true, func(shape Shape, opts ...ConsOpt) *Dense {
		return New(append(opts, WithShape(shape...), AsFortran(nil))...)
	}},
	{"transposed", true, func(shape Shape, opts ...ConsOpt) *Dense {
		reversed := make(Shape, len(shape))
		for i := range shape {
			reversed[i] = shape[len(shape)-1-i]
		}
		T := New(append(opts, WithShape(reversed...))...)
		if len(shape) > 1 {
			if err := T.T(); err != nil {
				panic(err)
			}
		}
		return T
	}},
	{"view", false, func(shape Shape, opts ...ConsOpt) *Dense { return selByIdxView(shape, opts...) }},
	{"viewColMajor", false, func(shape Shape, opts ...ConsOpt) *Dense {
		return selByIdxView(shape, append(opts, AsFortran(nil))...)
	}},
}

// selByIdxView returns a view with gaps between its elements along all the axes.
func selByIdxView(shape Shape, opts ...ConsOpt) *Dense {
	larger := make(Shape, len(shape))
	slices := make([]Slice, len(shape))
	for i, dim := range shape {
		larger[i] = dim*2 + 1
		slices[i] = makeRS(1, 1+dim*2, 2)
	}
	view, err := New(append(opts, WithShape(larger...))...).Slice(slices...)
	if err != nil {
		panic(err)
	}
	return view.(*Dense)
}

// selByIdxFill sets the elements of T, in row major order, to first, first+1, ...
func selByIdxFill(T *Dense, first float64) *Dense {
	for i := 0; i < T.Shape().TotalSize(); i++ {
		v := reflect.ValueOf(first + float64(i)).Convert(T.Dtype().Type).Interface()
		if err := T.SetAt(v, selByIdxCoord(T.Shape(), i)...); err != nil {
			panic(err)
		}
	}
	return T
}

func selByIdxCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

// selByIdxValues returns the elements of T in row major order.
func selByIdxValues(T Tensor) (retVal []float64) {
	for i := 0; i < T.Shape().TotalSize(); i++ {
		x, err := T.At(selByIdxCoord(T.Shape(), i)...)
		if err != nil {
			panic(err)
		}
		retVal = append(retVal, reflect.ValueOf(x).Convert(Float64.Type).Float())
	}
	return retVal
}

func selByIdxOffset(shape Shape, coord []int) (retVal int) {
	for i, c := range coord {
		retVal = retVal*shape[i] + c
	}
	return retVal
}

func TestSelectByIndices_layouts(t *testing.T) {
	tests := []struct {
		shape   Shape
		axis    int
		indices []int
	}{
		{Shape{5}, 0, []int{4, 0, 0, 2}},
		{Shape{3, 4}, 0, []int{2, 0, 2, 1}},
		{Shape{3, 4}, 1, []int{3, 1}},
		{Shape{2, 3, 4}, 0, []int{1, 1, 0}},
		{Shape{2, 3, 4}, 1, []int{2, 0, 1, 2}},
		{Shape{2, 3, 4}, 2, []int{3, 0, 3}},
		{Shape{2, 3, 4, 2}, 1, []int{2, 1}},
		{Shape{2, 3, 4, 2}, 2, []int{3, 0, 1}},
		{Shape{2, 3}, 1, []int{2, 0, 1}}, // the result has the shape of the input
	}
	for _, dt := range []Dtype{Float64, Float32, Int, Uint8} {
		for _, tc := range tests {
			selected := tc.shape.Clone()
			selected[tc.axis] = len(tc.indices)
			// source returns the position in the input of an element of the result
			source := func(i int) int {
				coord := selByIdxCoord(selected, i)
				coord[tc.axis] = tc.indices[coord[tc.axis]]
				return selByIdxOffset(tc.shape, coord)
			}
			for la, layoutA := range selByIdxLayouts {
				for li, layoutI := range selByIdxLayouts {
					for lr := -1; lr < len(selByIdxLayouts); lr++ {
						reuseName := "none"
						if lr >= 0 {
							if !selByIdxLayouts[lr].contiguous {
								continue
							}
							reuseName = selByIdxLayouts[lr].name
						}
						name := fmt.Sprintf("%v/%v/axis %d/a=%v/indices=%v/reuse=%v", dt, tc.shape, tc.axis, layoutA.name, layoutI.name, reuseName)
						indices := selByIdxLayouts[li].make(Shape{len(tc.indices)}, Of(Int))
						for i, idx := range tc.indices {
							if err := indices.SetAt(idx, i); err != nil {
								t.Fatal(err)
							}
						}
						reuse := func(shape Shape) (*Dense, []FuncOpt) {
							if lr < 0 {
								return nil, nil
							}
							T := selByIdxFill(selByIdxLayouts[lr].make(shape, Of(dt)), 3)
							return T, []FuncOpt{WithReuse(T)}
						}

						a := selByIdxFill(selByIdxLayouts[la].make(tc.shape, Of(dt)), 1)
						valuesA := selByIdxValues(a)
						dest, opts := reuse(selected)
						got, err := ByIndices(a, indices, tc.axis, opts...)
						if err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						want := make([]float64, selected.TotalSize())
						for i := range want {
							want[i] = valuesA[source(i)]
						}
						if !got.Shape().Eq(selected) || !reflect.DeepEqual(selByIdxValues(got), want) {
							t.Errorf("%v: want %v, got %v", name, want, selByIdxValues(got))
						}
						if dest != nil && !reflect.DeepEqual(selByIdxValues(dest), want) {
							t.Errorf("%v: the result was not written to the reuse tensor", name)
						}

						// the gradient has different elements, so that adding one to the wrong place is noticed
						outGrad := selByIdxFill(selByIdxLayouts[la].make(selected, Of(dt)), 2)
						want = make([]float64, tc.shape.TotalSize())
						if dest, opts = reuse(tc.shape); dest != nil {
							want = selByIdxValues(dest) // the gradient is added to the reuse tensor
						}
						for i, x := range selByIdxValues(outGrad) {
							want[source(i)] += x
						}
						got, err = ByIndicesB(a, outGrad, indices, tc.axis, opts...)
						if err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						if !got.Shape().Eq(tc.shape) || !reflect.DeepEqual(selByIdxValues(got), want) {
							t.Errorf("%v: want the gradient %v, got %v", name, want, selByIdxValues(got))
						}
						if !reflect.DeepEqual(selByIdxValues(a), valuesA) {
							t.Errorf("%v: the input changed", name)
						}
					}
				}
			}
		}
	}
}

func TestSelectByIndices_inPlace(t *testing.T) {
	want := []float64{3, 1, 2, 6, 4, 5}
	for _, layout := range selByIdxLayouts {
		indices := func() *Dense { return New(WithBacking([]int{2, 0, 1})) }
		a := selByIdxFill(layout.make(Shape{2, 3}, Of(Float64)), 1)
		ret, err := ByIndices(a, indices(), 1, UseUnsafe())
		if err != nil {
			t.Fatal(err)
		}
		if ret != Tensor(a) || !reflect.DeepEqual(selByIdxValues(a), want) {
			t.Errorf("%v, unsafe: want %v, got %v", layout.name, want, selByIdxValues(a))
		}
		if !layout.contiguous {
			continue
		}
		a = selByIdxFill(layout.make(Shape{2, 3}, Of(Float64)), 1)
		if _, err = ByIndices(a, indices(), 1, WithReuse(a)); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(selByIdxValues(a), want) {
			t.Errorf("%v, reuse: want %v, got %v", layout.name, want, selByIdxValues(a))
		}
	}
}

// The gradient can also be added to one of the operands.
func TestSelectByIndicesB_inPlace(t *testing.T) {
	for _, layout := range selByIdxLayouts {
		if !layout.contiguous {
			continue
		}
		newT := func(first float64) *Dense { return selByIdxFill(layout.make(Shape{2, 3}, Of(Float64)), first) }
		indices := New(WithBacking([]int{2, 0, 0}))

		input := newT(1) // 1 2 3, 4 5 6
		if _, err := ByIndicesB(input, newT(10), indices, 1, WithReuse(input)); err != nil {
			t.Fatal(err)
		}
		if got, want := selByIdxValues(input), []float64{1 + 11 + 12, 2, 3 + 10, 4 + 14 + 15, 5, 6 + 13}; !reflect.DeepEqual(got, want) {
			t.Errorf("%v, input: want %v, got %v", layout.name, want, got)
		}

		outGrad := newT(10) // 10 11 12, 13 14 15
		if _, err := ByIndicesB(newT(1), outGrad, indices, 1, WithReuse(outGrad)); err != nil {
			t.Fatal(err)
		}
		if got, want := selByIdxValues(outGrad), []float64{10 + 11 + 12, 11, 12 + 10, 13 + 14 + 15, 14, 15 + 13}; !reflect.DeepEqual(got, want) {
			t.Errorf("%v, outGrad: want %v, got %v", layout.name, want, got)
		}
	}
}

func TestSelectByIndices_invalid(t *testing.T) {
	newT := func() *Dense { return New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6))) }
	masked := newT()
	masked.MaskedEqual(1.0)
	valid := New(WithBacking([]int{0, 1, 1}))
	maskedIndices := New(WithBacking([]int{0, 1, 1}))
	maskedIndices.MaskedEqual(1)
	for _, tc := range []struct {
		name    string
		a       *Dense
		indices *Dense
		axis    int
	}{
		{"index too large", newT(), New(WithBacking([]int{0, 3, 1})), 1},
		{"negative index", newT(), New(WithBacking([]int{0, -1, 1})), 1},
		{"axis before the first", newT(), valid, -5},
		{"axis too large", newT(), valid, 2},
		{"masked input", masked, valid, 1},
		{"masked indices", newT(), maskedIndices, 1},
		{"indices that are not a vector", newT(), New(WithShape(2, 2), Of(Int)), 1},
		{"indices that are not ints", newT(), New(WithBacking([]float64{0, 1, 1})), 1},
	} {
		// the engine is called directly too, because the functions check some of this
		for _, f := range []func(a, indices Tensor, axis int, opts ...FuncOpt) (Tensor, error){ByIndices, StdEng{}.SelectByIndices} {
			if _, err := f(tc.a, tc.indices, tc.axis); err == nil {
				t.Errorf("ByIndices, %v: expected an error", tc.name)
			}
		}
		for _, f := range []func(a, b, indices Tensor, axis int, opts ...FuncOpt) (Tensor, error){ByIndicesB, StdEng{}.SelectByIndicesB} {
			if _, err := f(tc.a, newT(), tc.indices, tc.axis); err == nil {
				t.Errorf("ByIndicesB, %v: expected an error", tc.name)
			}
		}
	}
	for name, grad := range map[string]*Dense{
		"masked":        masked,
		"too small":     New(WithShape(2, 1), Of(Float64)),
		"another shape": New(WithShape(3, 2), Of(Float64)),
		"another type":  New(WithShape(2, 3), Of(Float32)),
	} {
		if _, err := ByIndicesB(newT(), grad, valid, 1); err == nil {
			t.Errorf("ByIndicesB, %v gradient: expected an error", name)
		}
	}
	if _, err := ByIndices(newT(), New(WithBacking([]int{0, 1})), 1, UseUnsafe()); err == nil {
		t.Error("expected an error when the result does not fit in the input")
	}
}

func TestSelectByIndices_oneElement(t *testing.T) {
	for _, shape := range []Shape{{1}, {1, 1}} {
		for n := 1; n <= 3; n++ {
			a := New(WithShape(shape...), WithBacking([]float64{7}))
			indices := New(WithBacking(make([]int, n)))
			selected := shape.Clone()
			selected[0] = n
			want := []float64{7, 7, 7}[:n]
			reuse := New(WithShape(selected...), Of(Float64))
			for _, opts := range [][]FuncOpt{nil, {WithReuse(reuse)}} {
				got, err := ByIndices(a, indices, 0, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got.Dims() != len(selected) || !reflect.DeepEqual(got.Data(), want) {
					t.Errorf("%v: want %v, got %v of shape %v", shape, want, got.Data(), got.Shape())
				}
				if overlaps(got.(*Dense), a) {
					t.Errorf("%v: the result shares memory with the input", shape)
				}
			}
			if !reflect.DeepEqual(reuse.Data(), want) {
				t.Errorf("%v: want %v in the reuse tensor, got %v", shape, want, reuse.Data())
			}

			grad, err := ByIndicesB(a, New(WithShape(selected...), WithBacking([]float64{1, 2, 3}[:n])), indices, 0)
			if err != nil {
				t.Fatal(err)
			}
			if want := []float64{1, 3, 6}[n-1]; !reflect.DeepEqual(selByIdxValues(grad), []float64{want}) {
				t.Errorf("%v: want the gradient %v, got %v", shape, want, grad)
			}
		}
	}
}

// Single elements are selected by separate loops for each size of the elements, and added by one for each type.
func TestSelectByIndices_lastAxisTypes(t *testing.T) {
	indices := New(WithBacking([]int{2, 0, 2, 1}))
	for _, dt := range []Dtype{Int, Int8, Int16, Int32, Int64, Uint, Uint8, Uint16, Uint32, Uint64, Float32, Float64, Complex64, Complex128} {
		a := New(WithShape(2, 3), WithBacking(Range(dt, 0, 6)))
		got, err := ByIndices(a, indices, 1)
		if err != nil {
			t.Fatalf("%v: %v", dt, err)
		}
		want := New(WithShape(2, 4), Of(dt))
		values := New(WithBacking(Range(dt, 0, 14)))
		for i, x := range []int{2, 0, 2, 1, 5, 3, 5, 4} {
			want.Set(i, values.Get(x))
		}
		if !reflect.DeepEqual(got.Data(), want.Data()) {
			t.Errorf("%v: want %v, got %v", dt, want.Data(), got.Data())
		}

		outGrad := New(WithShape(2, 4), WithBacking(Range(dt, 0, 8)))
		if got, err = ByIndicesB(a, outGrad, indices, 1); err != nil {
			t.Fatalf("%v: %v", dt, err)
		}
		want = New(WithShape(2, 3), Of(dt))
		for i, x := range []int{1, 3, 2, 5, 7, 10} {
			want.Set(i, values.Get(x))
		}
		if !reflect.DeepEqual(got.Data(), want.Data()) {
			t.Errorf("%v: want the gradient %v, got %v", dt, want.Data(), got.Data())
		}
	}

	x, y := new(int), new(int)
	type pair struct{ a, b int64 } // as large as a complex128
	type large struct{ a, b, c int64 }
	for _, tc := range []struct{ in, want interface{} }{
		{[]string{"a", "b", "c"}, []string{"c", "a", "c", "b"}},
		{[]bool{true, false, false}, []bool{false, true, false, false}},
		{[]*int{x, y, nil}, []*int{nil, x, nil, y}},
		{[]pair{{1, 2}, {3, 4}, {5, 6}}, []pair{{5, 6}, {1, 2}, {5, 6}, {3, 4}}},
		{[]large{{a: 1}, {b: 2}, {c: 3}}, []large{{c: 3}, {a: 1}, {c: 3}, {b: 2}}},
	} {
		got, err := ByIndices(New(WithBacking(tc.in)), indices, 0)
		if err != nil {
			t.Fatalf("%T: %v", tc.in, err)
		}
		if !reflect.DeepEqual(got.Data(), tc.want) {
			t.Errorf("%T: want %v, got %v", tc.in, tc.want, got.Data())
		}
	}
}
