package tensor

import "testing"

// The copy of a transposed tensor is transposed again. Its elements are not in memory in the order that its shape says, and
// there are no gaps between them.
func transposedTwice(t *testing.T) *Dense {
	T := matrixOf(2, 3)
	if err := T.T(); err != nil {
		t.Fatal(err)
	}
	T, err := T.SafeT()
	if err != nil {
		t.Fatal(err)
	}
	if err := T.T(); err != nil {
		t.Fatal(err)
	}
	return T
}

func TestTransposedCopies(t *testing.T) {
	plain := New(WithShape(3, 2), WithBacking([]float64{1, 4, 2, 5, 3, 6}))
	check := func(name string, shape Shape, vals []interface{}, f func(T *Dense) (Tensor, error)) {
		r, err := f(transposedTwice(t))
		if err := wantElements(r, err, shape, vals...); err != nil {
			t.Errorf("%v: %v", name, err)
		}
	}
	elements := []interface{}{1.0, 4.0, 2.0, 5.0, 3.0, 6.0}
	check("the tensor", Shape{3, 2}, elements, func(T *Dense) (Tensor, error) { return T, nil })
	check("Reshape", Shape{6}, elements, func(T *Dense) (Tensor, error) { return T, T.Reshape(6) })
	check("Sub", Shape{3, 2}, []interface{}{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, func(T *Dense) (Tensor, error) { return Sub(T, plain) })
	check("Sum", Shape{2}, []interface{}{6.0, 15.0}, func(T *Dense) (Tensor, error) { return T.Sum(0) })
	check("Concat", Shape{6, 2}, append(elements[:6:6], elements...), func(T *Dense) (Tensor, error) { return Concat(0, T, plain) })
	check("Copy", Shape{3, 2}, elements, func(T *Dense) (Tensor, error) {
		r := New(WithShape(3, 2), Of(Float64))
		return r, Copy(r, T)
	})
}

func TestReshape_copyOfTransposedSlice(t *testing.T) {
	T := New(WithShape(2, 2, 2), WithBacking([]float64{1, 2, 3, 4, 5, 6, 7, 8}))
	if err := T.T(2, 0, 1); err != nil {
		t.Fatal(err)
	}
	slice, err := T.Slice(nil, makeRS(1, 2))
	if err != nil {
		t.Fatal(err)
	}
	clone := slice.Clone().(*Dense)
	if err := wantElements(clone, clone.Reshape(4), Shape{4}, 5.0, 7.0, 6.0, 8.0); err != nil {
		t.Error(err)
	}
}

// There is no transpose to undo after a SafeT that does nothing.
func TestSafeT_nothing(t *testing.T) {
	T, err := matrixOf(2, 1).SafeT(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := wantElements(T, T.T(1, 0), Shape{1, 2}, 1.0, 2.0); err != nil {
		t.Error(err)
	}
}

func TestTranspose_maskedStrings(t *testing.T) {
	T := New(WithShape(2, 2), WithBacking([]string{"a", "b", "c", "d"}, []bool{false, true, false, false}))
	r, err := Transpose(T, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := model{String, Shape{2, 2}, []interface{}{"a", "c", "b", "d"}, []bool{false, false, true, false}}
	if err := compare(r, want, 0); err != nil {
		t.Error(err)
	}
}

func TestTensorMul_dataOrders(t *testing.T) {
	for _, aColMajor := range []bool{false, true} {
		for _, bColMajor := range []bool{false, true} {
			vals := []float64{1, 2, 3, 4} // AsFortran changes it
			a, b := New(WithShape(1, 2, 1), WithBacking([]float64{1, 2})), New(WithShape(1, 2, 2), WithBacking(vals))
			if aColMajor {
				a = New(WithShape(1, 2, 1), AsFortran([]float64{1, 2}))
			}
			if bColMajor {
				b = New(WithShape(1, 2, 2), AsFortran(vals))
			}
			r, err := a.TensorMul(b, []int{2}, []int{0})
			if err := wantElements(r, err, Shape{1, 2, 2, 2}, 1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0); err != nil {
				t.Errorf("column-major a: %v, b: %v: %v", aColMajor, bColMajor, err)
			}
		}
	}
}
