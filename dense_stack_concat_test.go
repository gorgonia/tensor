package tensor

import "testing"

func TestStack_oneTensor(t *testing.T) {
	for axis, shape := range []Shape{{1, 2, 3}, {2, 1, 3}, {2, 3, 1}} {
		T := matrixOf(2, 3)
		r, err := Stack(axis, T)
		if err := wantElements(r, err, shape, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0); err != nil {
			t.Errorf("axis %d: %v", axis, err)
			continue
		}
		r.(*Dense).Set(0, 100.0)
		if err := wantElements(T, nil, Shape{2, 3}, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0); err != nil {
			t.Errorf("axis %d: the result shares its memory with the tensor: %v", axis, err)
		}
	}
	if _, err := Stack(3, matrixOf(2, 3)); err == nil {
		t.Error("want an error for an axis that does not exist")
	}
}

func TestStack_sparse(t *testing.T) {
	T := CSRFromCoord(Shape{2, 2}, []int{0, 1}, []int{0, 1}, []float64{1, 2})
	if _, err := Stack(0, T); err == nil {
		t.Error("want an error for one sparse matrix")
	}
	if _, err := Stack(0, T, T); err == nil {
		t.Error("want an error for sparse matrices")
	}
}

func TestConcat_empty(t *testing.T) {
	empty := func(shape ...int) *Dense { return New(WithShape(shape...), Of(Float64)) }
	for _, tc := range []struct {
		axis int
		a, b *Dense
		want Shape
	}{
		{0, empty(1, 0), empty(3, 0), Shape{4, 0}},
		{1, empty(0, 1), empty(0, 3), Shape{0, 4}},
		{0, empty(0), empty(0), Shape{0}},
		{2, empty(2, 0, 1), empty(2, 0, 2), Shape{2, 0, 3}},
	} {
		r, err := Concat(tc.axis, tc.a, tc.b)
		if err := wantElements(r, err, tc.want); err != nil {
			t.Errorf("%v and %v on axis %d: %v", tc.a.Shape(), tc.b.Shape(), tc.axis, err)
		}
	}
	if _, err := Concat(0, empty(1, 0), empty(3, 2)); err == nil {
		t.Error("want an error for shapes that do not match")
	}
}
