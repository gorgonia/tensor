package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

// maskLayouts makes tensors with a shape, whose elements are laid out in memory in different ways.
var maskLayouts = []struct {
	name string
	make func(shape Shape) *Dense
}{
	{"rowMajor", func(shape Shape) *Dense { return New(WithShape(shape...), Of(Float64)) }},
	{"colMajor", func(shape Shape) *Dense { return New(WithShape(shape...), Of(Float64), AsFortran(nil)) }},
	{"transposed", func(shape Shape) *Dense {
		reversed := make(Shape, len(shape))
		for i := range shape {
			reversed[i] = shape[len(shape)-1-i]
		}
		T := New(WithShape(reversed...), Of(Float64))
		if len(shape) > 1 {
			if err := T.T(); err != nil {
				panic(err)
			}
		}
		return T
	}},
	{"view", func(shape Shape) *Dense { return maskLayoutView(shape) }},
	{"viewColMajor", func(shape Shape) *Dense { return maskLayoutView(shape, AsFortran(nil)) }},
}

func maskLayoutView(shape Shape, opts ...ConsOpt) *Dense {
	larger := make(Shape, len(shape))
	slices := make([]Slice, len(shape))
	for i, dim := range shape {
		larger[i] = dim*2 + 1
		slices[i] = makeRS(1, 1+dim*2, 2)
	}
	view, err := New(append(opts, WithShape(larger...), Of(Float64))...).Slice(slices...)
	if err != nil {
		panic(err)
	}
	return view.(*Dense)
}

func maskLayoutCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

// maskedElement is what is expected of an element. If a tensor is masked, then the multiples of 3 are.
type maskedElement struct {
	value  float64
	masked bool
}

// maskLayoutTensor makes a tensor with the elements first, first+1... in row major order.
func maskLayoutTensor(layout int, shape Shape, first int, masked bool) (T *Dense, elements []maskedElement) {
	T = maskLayouts[layout].make(shape)
	if T.Dims() != shape.Dims() {
		return nil, nil // slicing removed an axis with one element
	}
	if masked {
		if err := T.ResetMask(); err != nil {
			panic(err)
		}
	}
	for i := 0; i < shape.TotalSize(); i++ {
		coord := maskLayoutCoord(shape, i)
		x := maskedElement{float64(first + i), masked && (first+i)%3 == 0}
		if err := T.SetAt(x.value, coord...); err != nil {
			panic(err)
		}
		if err := T.SetMaskAt(x.masked, coord...); err != nil {
			panic(err)
		}
		elements = append(elements, x)
	}
	return T, elements
}

func checkMaskedElements(T Tensor, shape Shape, want []maskedElement) string {
	if !reflect.DeepEqual(T.Shape(), shape) {
		return fmt.Sprintf("want shape %v, got %v", shape, T.Shape())
	}
	var anyMasked bool
	for i, x := range want {
		coord := maskLayoutCoord(shape, i)
		v, err := T.At(coord...)
		if err != nil {
			return err.Error()
		}
		m, err := T.(*Dense).MaskAt(coord...)
		if err != nil {
			return err.Error()
		}
		if got := (maskedElement{v.(float64), m}); got != x {
			return fmt.Sprintf("want %v at %v, got %v", x, coord, got)
		}
		anyMasked = anyMasked || x.masked
	}
	if anyMasked && !T.(*Dense).IsMasked() {
		return "the tensor is not masked"
	}
	return ""
}

func TestMask_copies(t *testing.T) {
	copies := []struct {
		name string
		f    func(dst, src *Dense) (Tensor, error)
	}{
		{"Materialize", func(dst, src *Dense) (Tensor, error) { return src.Materialize(), nil }},
		{"Clone", func(dst, src *Dense) (Tensor, error) { return src.Clone().(Tensor), nil }},
		{"Copy", func(dst, src *Dense) (Tensor, error) { return dst, Copy(dst, src) }},
		{"CopyTo", func(dst, src *Dense) (Tensor, error) { return dst, src.CopyTo(dst) }},
	}
	for _, shape := range []Shape{{5}, {3, 4}, {1, 4}, {4, 1}, {2, 3, 4}} {
		for ls, layoutS := range maskLayouts {
			for ld, layoutD := range maskLayouts {
				for _, masked := range []bool{false, true} {
					for _, dstMasked := range []bool{false, true} {
						if dstMasked && !masked {
							continue
						}
						for _, c := range copies {
							name := fmt.Sprintf("%v/%v/%v to %v/masked=%v,%v", c.name, shape, layoutS.name, layoutD.name, masked, dstMasked)
							src, want := maskLayoutTensor(ls, shape, 1, masked)
							dst, _ := maskLayoutTensor(ld, shape, 50, dstMasked)
							if src == nil || dst == nil {
								continue
							}
							got, err := c.f(dst, src)
							if err != nil {
								t.Errorf("%v: %v", name, err)
								continue
							}
							if s := checkMaskedElements(got, shape, want); s != "" {
								t.Errorf("%v: %v", name, s)
							}
							if s := checkMaskedElements(src, shape, want); s != "" {
								t.Errorf("%v, source: %v", name, s)
							}
						}
					}
				}
			}
		}
	}
}

func TestMask_concat(t *testing.T) {
	for _, tc := range []struct {
		a, b Shape
		axis int
	}{
		{Shape{4}, Shape{3}, 0},
		{Shape{3, 4}, Shape{2, 4}, 0},
		{Shape{3, 4}, Shape{1, 4}, 0},
		{Shape{1, 4}, Shape{1, 4}, 0},
		{Shape{3, 4}, Shape{3, 2}, 1},
		{Shape{3, 4}, Shape{3, 1}, 1},
		{Shape{3, 1}, Shape{3, 1}, 1},
		{Shape{1, 2}, Shape{1, 1}, 1},
		{Shape{2, 3, 4}, Shape{1, 3, 4}, 0},
		{Shape{2, 3, 4}, Shape{2, 2, 4}, 1},
		{Shape{2, 3, 4}, Shape{2, 1, 4}, 1},
		{Shape{2, 3, 4}, Shape{2, 3, 3}, 2},
	} {
		for la, layoutA := range maskLayouts {
			for lb, layoutB := range maskLayouts {
				for masked := 0; masked < 4; masked++ { // the bits are the tensors that are masked
					name := fmt.Sprintf("%v+%v/axis %d/%v+%v/masked=%02b", tc.a, tc.b, tc.axis, layoutA.name, layoutB.name, masked)
					a, wantA := maskLayoutTensor(la, tc.a, 1, masked&1 != 0)
					b, wantB := maskLayoutTensor(lb, tc.b, 50, masked&2 != 0)
					if a == nil || b == nil {
						continue
					}
					shape := tc.a.Clone()
					shape[tc.axis] += tc.b[tc.axis]
					runA, runB := ProdInts(tc.a[tc.axis:]), ProdInts(tc.b[tc.axis:])
					var want []maskedElement
					for i := 0; i < ProdInts(tc.a[:tc.axis]); i++ {
						want = append(append(want, wantA[i*runA:(i+1)*runA]...), wantB[i*runB:(i+1)*runB]...)
					}

					got, err := a.Concat(tc.axis, b)
					if err != nil {
						t.Errorf("%v: %v", name, err)
						continue
					}
					if s := checkMaskedElements(got, shape, want); s != "" {
						t.Errorf("%v: %v", name, s)
					}
					// the operands have to stay the same, including their masks
					if s := checkMaskedElements(a, tc.a, wantA); s != "" {
						t.Errorf("%v, a: %v", name, s)
					}
					if s := checkMaskedElements(b, tc.b, wantB); s != "" {
						t.Errorf("%v, b: %v", name, s)
					}
				}
			}
		}
	}
}

func TestMask_fromSlice(t *testing.T) {
	for _, shape := range []Shape{{5}, {3, 4}, {2, 3, 4}} {
		for l, layout := range maskLayouts {
			T, want := maskLayoutTensor(l, shape, 1, false)
			if T.len() == shape.TotalSize() && layout.name != "rowMajor" {
				continue // the slice is in the order of Data()
			}
			bools, ints := make([]bool, len(want)), make([]int, len(want))
			for i := range want {
				if i%3 == 0 {
					want[i].masked, bools[i], ints[i] = true, true, 1
				}
			}
			for _, x := range []interface{}{bools, ints} {
				T.MaskFromSlice(x)
				if s := checkMaskedElements(T, shape, want); s != "" {
					t.Errorf("%v/%v/%T: %v", shape, layout.name, x, s)
				}
			}
		}
	}

	// one value for each element in memory
	view := maskLayoutView(Shape{2})
	mask := make([]bool, view.len())
	mask[len(mask)-1] = true
	view.MaskFromSlice(mask)
	if !reflect.DeepEqual(view.Mask(), mask) {
		t.Errorf("want mask %v, got %v", mask, view.Mask())
	}

	// too many values
	T := New(WithShape(2), Of(Float64))
	for _, x := range []interface{}{[]bool{false, true, true}, []int{0, 1, 1}, []string{"", "a", "b"}} {
		T.MaskFromSlice(x)
		if want := []bool{false, true}; !reflect.DeepEqual(T.Mask(), want) {
			t.Errorf("%T: want mask %v, got %v", x, want, T.Mask())
		}
	}
}

func TestMask_fromDense(t *testing.T) {
	for _, shape := range []Shape{{5}, {3, 4}, {2, 3, 4}} {
		for la, layoutA := range maskLayouts {
			for lb, layoutB := range maskLayouts {
				for _, masked := range []bool{false, true} {
					a, want := maskLayoutTensor(la, shape, 1, masked)
					b, other := maskLayoutTensor(lb, shape, 2, true)
					for i := range want {
						want[i].masked = want[i].masked || other[i].masked
					}
					a.MaskFromDense(a, b, nil)
					if s := checkMaskedElements(a, shape, want); s != "" {
						t.Errorf("%v/%v+%v/masked=%v: %v", shape, layoutA.name, layoutB.name, masked, s)
					}
				}
			}
		}
	}
}

// Copying a larger tensor only copies the elements that fit, and the same goes for the mask.
func TestMask_copyLarger(t *testing.T) {
	src, dst := New(WithShape(4), Of(Float64)), New(WithShape(2), Of(Float64))
	src.MaskFromSlice([]bool{false, true, true, true})
	if err := Copy(dst, src); err != nil {
		t.Fatal(err)
	}
	if want := []bool{false, true}; !reflect.DeepEqual(dst.Mask(), want) || !dst.IsMasked() {
		t.Errorf("want mask %v, got %v", want, dst.Mask())
	}
}
