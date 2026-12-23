package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

// isMaskedValue decides which elements are masked in the tests below, so that a mask can be checked with only the values.
func isMaskedValue(x float64) bool { return int(x)%3 == 0 }

func maskByValue(T *Dense) *Dense {
	mask := make([]bool, T.len())
	it := FlatIteratorFromDense(T)
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		mask[i] = isMaskedValue(reflect.ValueOf(T.Get(i)).Convert(Float64.Type).Float())
	}
	T.mask = mask
	return T
}

// checkRearranged returns what is wrong with a tensor that has to have the given elements.
func checkRearranged(T Tensor, shape Shape, want []float64, masked bool) string {
	if T.Dims() != shape.Dims() || !T.Shape().Eq(shape) {
		return fmt.Sprintf("want shape %v, got %v", shape, T.Shape())
	}
	if got := selByIdxValues(T); !reflect.DeepEqual(got, want) {
		return fmt.Sprintf("want %v, got %v", want, got)
	}
	d := T.(*Dense)
	if d.IsMasked() != masked {
		return fmt.Sprintf("want masked: %v, got %v", masked, d.IsMasked())
	}
	if !masked {
		return ""
	}
	for i, x := range want {
		m, err := d.MaskAt(selByIdxCoord(shape, i)...)
		if err != nil {
			return err.Error()
		}
		if m != isMaskedValue(x) {
			return fmt.Sprintf("the mask of element %d is %v", i, m)
		}
	}
	return ""
}

func TestRepeat_layouts(t *testing.T) {
	tests := []struct {
		shape   Shape
		axis    int
		repeats []int
	}{
		{Shape{4}, 0, []int{2}},
		{Shape{4}, 0, []int{1, 0, 3, 2}},
		{Shape{4}, 1, []int{3}},
		{Shape{4}, AllAxes, []int{2}},
		{Shape{1, 3}, 0, []int{1}},
		{Shape{1, 3}, 0, []int{2}},
		{Shape{3, 1}, 1, []int{2}},
		{Shape{3, 4}, 0, []int{2}},
		{Shape{3, 4}, 1, []int{1, 2, 0, 3}},
		{Shape{3, 4}, AllAxes, []int{2}},
		{Shape{2, 3, 4}, 0, []int{2, 1}},
		{Shape{2, 3, 4}, 1, []int{1, 3, 2}},
		{Shape{2, 3, 4}, 2, []int{2}},
	}
	for _, tc := range tests {
		for _, layout := range selByIdxLayouts {
			for _, masked := range []bool{false, true} {
				for reuse := -1; reuse < len(selByIdxLayouts); reuse++ {
					name := fmt.Sprintf("%v/axis %d/%v/%v/masked=%v/reuse=%d", tc.shape, tc.axis, tc.repeats, layout.name, masked, reuse)
					T := selByIdxFill(layout.make(tc.shape, Of(Float64)), 1)
					if T.Dims() != tc.shape.Dims() {
						continue // slicing removed an axis with one element
					}
					if masked {
						if reuse > 0 {
							continue // the mask is only copied to the right elements if the reuse tensor is in row major order
						}
						maskByValue(T)
					}
					values := selByIdxValues(T)

					// the shape is seen as (outer, size, inner)
					want := []float64{}
					size, inner := len(values), 1
					wantShape := Shape{0}
					if tc.axis != AllAxes {
						wantShape = tc.shape.Clone()
						if tc.axis == len(tc.shape) {
							wantShape = append(wantShape, 1)
						}
						size, inner = wantShape[tc.axis], ProdInts(wantShape[tc.axis+1:])
					}
					var total int
					for start := 0; start < len(values); start += size * inner {
						total = 0
						for j := 0; j < size; j++ {
							n := tc.repeats[0]
							if len(tc.repeats) > 1 {
								n = tc.repeats[j]
							}
							total += n
							for k := 0; k < n; k++ {
								want = append(want, values[start+j*inner:start+(j+1)*inner]...)
							}
						}
					}
					wantShape[MaxInt(tc.axis, 0)] = total

					var got Tensor
					var err error
					if reuse < 0 {
						got, err = T.Repeat(tc.axis, tc.repeats...)
					} else {
						dest := selByIdxFill(selByIdxLayouts[reuse].make(wantShape, Of(Float64)), 50)
						if dest.Dims() != wantShape.Dims() {
							continue
						}
						if got, err = RepeatReuse(T, dest, tc.axis, tc.repeats...); err == nil && got != Tensor(dest) {
							t.Errorf("%v: the result was not written to the reuse tensor", name)
						}
					}
					if err != nil {
						t.Errorf("%v: %v", name, err)
						continue
					}
					if s := checkRearranged(got, wantShape, want, masked); s != "" {
						t.Errorf("%v: %v", name, s)
					}
				}
			}
		}
	}
}

func TestStack_layouts(t *testing.T) {
	for _, shape := range []Shape{{4}, {3, 4}, {2, 3, 4}} {
		for axis := 0; axis <= len(shape); axis++ {
			for _, layoutA := range selByIdxLayouts {
				for _, layoutB := range selByIdxLayouts {
					for masked := 0; masked < 4; masked++ { // the bits are the tensors that are masked
						name := fmt.Sprintf("%v/axis %d/%v/%v/masked=%b", shape, axis, layoutA.name, layoutB.name, masked)
						size := shape.TotalSize()
						a := selByIdxFill(layoutA.make(shape, Of(Float64)), 1)
						b := selByIdxFill(layoutB.make(shape, Of(Float64)), float64(1+size))
						c := selByIdxFill(layoutA.make(shape, Of(Float64)), float64(1+2*size))
						valuesA := selByIdxValues(a)

						inner := ProdInts(shape[axis:])
						var want []float64
						for start := 0; start < size; start += inner {
							for i := 0; i < 3; i++ {
								for j := 0; j < inner; j++ {
									want = append(want, float64(1+i*size+start+j))
								}
							}
						}
						wantShape := append(append(shape[:axis:axis], 3), shape[axis:]...)
						if masked&1 != 0 {
							maskByValue(a)
							maskByValue(c)
						}
						if masked&2 != 0 {
							maskByValue(b)
						}
						got, err := Stack(axis, a, b, c)
						if err != nil {
							t.Errorf("%v: %v", name, err)
							continue
						}
						if masked == 1 || masked == 2 { // only the elements of some of the tensors can be masked
							d := got.(*Dense)
							for i, x := range want {
								fromB := x > float64(size) && x <= float64(2*size)
								m, err := d.MaskAt(selByIdxCoord(wantShape, i)...)
								if err != nil || m != (isMaskedValue(x) && fromB == (masked == 2)) {
									t.Errorf("%v: the mask of element %d is %v, %v", name, i, m, err)
									break
								}
							}
							d.mask = nil
							masked := false
							if s := checkRearranged(got, wantShape, want, masked); s != "" {
								t.Errorf("%v: %v", name, s)
							}
							continue
						}
						if s := checkRearranged(got, wantShape, want, masked == 3); s != "" {
							t.Errorf("%v: %v", name, s)
						}
						if !reflect.DeepEqual(selByIdxValues(a), valuesA) {
							t.Errorf("%v: the first tensor changed", name)
						}
					}
				}
			}
		}
	}

	a, b := New(WithShape(2, 3), Of(Float64)), New(WithShape(3, 2), Of(Float64))
	if _, err := Stack(0, a, b); err == nil {
		t.Error("expected an error when the shapes are different")
	}
}

// The result is only in col major order if all the tensors are.
func TestStack_dataOrder(t *testing.T) {
	newT := func(colMajor bool) *Dense {
		if colMajor {
			return New(WithShape(2, 3), Of(Float64), AsFortran(nil))
		}
		return New(WithShape(2, 3), Of(Float64))
	}
	for _, aColMajor := range []bool{false, true} {
		for _, bColMajor := range []bool{false, true} {
			for axis := 0; axis <= 2; axis++ {
				got, err := Stack(axis, newT(aColMajor), newT(bColMajor))
				if err != nil {
					t.Fatal(err)
				}
				if want := aColMajor && bColMajor; got.DataOrder().IsColMajor() != want || got.RequiresIterator() {
					t.Errorf("axis %d, col major: %v and %v: got a result with data order %v", axis, aColMajor, bColMajor, got.DataOrder())
				}
			}
		}
	}
}

func TestArgmethods_allAxes_layouts(t *testing.T) {
	values := []float64{4, 6, 1, 8, 12, 2, 7, 9, 11, 5, 3, 10} // the largest and the smallest without a mask: 4 and 2
	for _, layout := range selByIdxLayouts {
		for _, shape := range []Shape{{12}, {3, 4}, {2, 3, 2}} {
			for _, masked := range []bool{false, true} {
				T := layout.make(shape, Of(Float64))
				for i, x := range values {
					if err := T.SetAt(x, selByIdxCoord(shape, i)...); err != nil {
						t.Fatal(err)
					}
				}
				wantMax, wantMin := 4, 2
				if masked {
					maskByValue(T) // 12 is masked, so 11 is the largest
					wantMax = 8
				}
				max, err := Argmax(T, AllAxes)
				if err != nil {
					t.Fatal(err)
				}
				min, err := Argmin(T, AllAxes)
				if err != nil {
					t.Fatal(err)
				}
				if max.Data() != wantMax || min.Data() != wantMin {
					t.Errorf("%v/%v/masked=%v: want %d and %d, got %v and %v", layout.name, shape, masked, wantMax, wantMin, max, min)
				}
			}
		}
	}
}
