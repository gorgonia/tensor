package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

func ExampleDiag() {
	matrix := New(WithShape(3, 3), WithBacking([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}))
	diagonal, err := Diag(matrix)
	if err != nil {
		fmt.Println(err)
	}
	fmt.Printf("%v\n", diagonal)

	matrix2, err := Diag(diagonal)
	if err != nil {
		fmt.Println(err)
	}
	fmt.Printf("%v\n", matrix2)

	// Output:
	// [1  5  9]
	// ⎡1  0  0⎤
	// ⎢0  5  0⎥
	// ⎣0  0  9⎦
}

func TestDiag(t *testing.T) {
	layouts := map[string]func(dt Dtype, shape Shape) *Dense{
		"rowMajor": func(dt Dtype, shape Shape) *Dense { return New(WithShape(shape...), Of(dt)) },
		"colMajor": func(dt Dtype, shape Shape) *Dense { return New(WithShape(shape...), Of(dt), AsFortran(nil)) },
		"transposed": func(dt Dtype, shape Shape) *Dense {
			if len(shape) == 1 {
				return New(WithShape(shape...), Of(dt))
			}
			T := New(WithShape(shape[1], shape[0]), Of(dt))
			if err := T.T(); err != nil {
				t.Fatal(err)
			}
			return T
		},
		"view": func(dt Dtype, shape Shape) *Dense {
			larger, slices := make(Shape, len(shape)), make([]Slice, len(shape))
			for i, dim := range shape {
				larger[i], slices[i] = 2*dim+1, makeRS(1, 1+2*dim, 2)
			}
			view, err := New(WithShape(larger...), Of(dt)).Slice(slices...)
			if err != nil {
				t.Fatal(err)
			}
			return view.(*Dense)
		},
	}
	coord := func(shape Shape, i int) []int {
		if len(shape) == 1 {
			return []int{i}
		}
		return []int{i / shape[1], i % shape[1]}
	}
	for _, dt := range numberTypes.set {
		for name, layout := range layouts {
			for _, shape := range []Shape{{1}, {4}, {1, 1}, {3, 3}, {2, 4}, {4, 2}, {1, 3}, {3, 1}} {
				for _, masked := range []bool{false, true} {
					id := fmt.Sprintf("%v/%v/%v/masked=%v", dt, name, shape, masked)
					T := layout(dt, shape)
					if T.Dims() != shape.Dims() {
						continue // slicing removed an axis with one element
					}
					if masked {
						T.mask = make([]bool, T.len())
					}
					values := New(WithBacking(Range(dt, 1, 1+shape.TotalSize())))
					for i := 0; i < shape.TotalSize(); i++ {
						if err := T.SetAt(values.Get(i), coord(shape, i)...); err != nil {
							t.Fatal(err)
						}
						if err := T.SetMaskAt(i%2 == 0, coord(shape, i)...); err != nil {
							t.Fatal(err)
						}
					}

					got, err := Diag(T)
					if err != nil {
						t.Errorf("%v: %v", id, err)
						continue
					}
					wantShape := Shape{MinInt(shape[0], shape[len(shape)-1])}
					if len(shape) == 1 {
						wantShape = Shape{shape[0], shape[0]}
					}
					if !reflect.DeepEqual(got.Shape(), wantShape) {
						t.Errorf("%v: want shape %v, got %v", id, wantShape, got.Shape())
						continue
					}
					for i := 0; i < wantShape.TotalSize(); i++ {
						c := coord(wantShape, i)
						want, wantMask := reflect.Zero(dt.Type).Interface(), false
						if len(shape) == 2 {
							want, _ = T.At(i, i)
							wantMask, _ = T.MaskAt(i, i)
						} else if c[0] == c[1] {
							want, _ = T.At(c[0])
							wantMask, _ = T.MaskAt(c[0])
						}
						if x, err := got.At(c...); err != nil || x != want {
							t.Errorf("%v: want %v at %v, got %v, %v", id, want, c, x, err)
						}
						if m, err := got.(*Dense).MaskAt(c...); err != nil || m != wantMask {
							t.Errorf("%v: want mask %v at %v, got %v, %v", id, wantMask, c, m, err)
						}
					}
				}
			}
		}
	}

	for _, T := range []*Dense{
		New(WithShape(2, 2, 2), Of(Float64)),
		New(FromScalar(1.0)),
		New(WithShape(2, 2), Of(String)),
	} {
		if _, err := Diag(T); err == nil {
			t.Errorf("expected an error for a tensor of %v with shape %v", T.Dtype(), T.Shape())
		}
	}
}
