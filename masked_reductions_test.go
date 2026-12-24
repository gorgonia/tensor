package tensor

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestReductions_masked(t *testing.T) {
	ops := []struct {
		name string
		do   func(a *Dense, along ...int) (*Dense, error)
		fn   func(a, b float64) float64
	}{{"Sum", (*Dense).Sum, reduceAdd}, {"Max", (*Dense).Max, math.Max}, {"Min", (*Dense).Min, math.Min}}
	masks := map[string]func(shape Shape, i int) bool{
		"none":      func(Shape, int) bool { return false },
		"some":      func(_ Shape, i int) bool { return i%3 == 0 },
		"first row": func(shape Shape, i int) bool { return reduceCoord(shape, i)[0] == 0 },
		"all":       func(Shape, int) bool { return true },
	}
	// large values, which change every result that they are included in
	input := func(mask func(Shape, int) bool, shape Shape) func(i int) float64 {
		return func(i int) float64 {
			if mask(shape, i) {
				return 1e6 * float64(1-i%2*2)
			}
			return reduceInput(i)
		}
	}
	for _, shape := range []Shape{{4}, {3, 4}, {3, 1}, {2, 3, 4}, {2, 3, 2, 3}} {
		dims := len(shape)
		alongs := [][]int{{}, {-1}}
		for i := 0; i < dims; i++ {
			alongs = append(alongs, []int{i})
			for j := i + 1; j < dims; j++ {
				alongs = append(alongs, []int{j, i})
			}
		}
		for maskName, mask := range masks {
			for _, along := range alongs {
				reduced := make(map[int]bool)
				for _, axis := range along {
					reduced[(axis+dims)%dims] = true
				}
				wantShape := Shape{}
				for axis, dim := range shape {
					if len(along) > 0 && !reduced[axis] {
						wantShape = append(wantShape, dim)
					}
				}
				for _, layout := range reduceLayouts {
					a := reduceTensor(t, layout, shape, input(mask, shape))
					a.mask = make([]bool, a.len())
					for i := 0; i < shape.TotalSize(); i++ {
						if err := a.SetMaskAt(mask(shape, i), reduceCoord(shape, i)...); err != nil {
							t.Fatal(err)
						}
					}
					before := reduceValues(t, a)
					for _, op := range ops {
						id := fmt.Sprintf("%v of %v %v along %v, mask: %v", op.name, layout, shape, along, maskName)
						want, valid := make([]float64, wantShape.TotalSize()), make([]bool, wantShape.TotalSize())
						for i := 0; i < shape.TotalSize(); i++ {
							at := 0
							for axis, c := range reduceCoord(shape, i) {
								if len(along) > 0 && !reduced[axis] {
									at = at*shape[axis] + c
								}
							}
							switch x := input(mask, shape)(i); {
							case mask(shape, i):
							case valid[at]:
								want[at] = op.fn(want[at], x)
							default:
								want[at], valid[at] = x, true
							}
						}

						got, err := op.do(a, along...)
						if err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						if !got.Shape().Eq(wantShape) {
							t.Errorf("%v: want shape %v, got %v", id, wantShape, got.Shape())
							continue
						}
						values := reduceValues(t, got)
						for i := range want {
							if masked := got.IsMasked() && got.mask[i]; masked == valid[i] {
								t.Errorf("%v: want mask %v at %d, got %v", id, !valid[i], i, masked)
								break
							}
							if valid[i] && values[i] != want[i] {
								t.Errorf("%v: want %v at %d, got %v", id, want[i], i, values[i])
								break
							}
						}
					}
					for i, x := range reduceValues(t, a) {
						if m, err := a.MaskAt(reduceCoord(shape, i)...); err != nil || x != before[i] || m != mask(shape, i) {
							t.Fatalf("%v %v: the input changed", layout, shape)
						}
					}
				}
			}
		}
	}
}

func TestReductions_maskedTypes(t *testing.T) {
	mask := func() []bool { return []bool{true, false, false, false, true, false} }
	for _, tc := range []struct{ data, sum, max, min interface{} }{
		{[]int32{100, 2, 3, 4, -100, 6}, []int32{4, 2, 9}, []int32{4, 2, 6}, []int32{4, 2, 3}},
		{[]float32{100, 2, 3, 4, -100, 6}, []float32{4, 2, 9}, []float32{4, 2, 6}, []float32{4, 2, 3}},
		{[]uint8{100, 2, 3, 4, 100, 6}, []uint8{4, 2, 9}, []uint8{4, 2, 6}, []uint8{4, 2, 3}},
	} {
		a := New(WithShape(2, 3), WithBacking(tc.data, mask()))
		for name, op := range map[string]struct {
			do   func(along ...int) (*Dense, error)
			want interface{}
		}{"Sum": {a.Sum, tc.sum}, "Max": {a.Max, tc.max}, "Min": {a.Min, tc.min}} {
			got, err := op.do(0)
			if err != nil {
				t.Errorf("%v of %T: %v", name, tc.data, err)
				continue
			}
			if !reflect.DeepEqual(got.Data(), op.want) || got.IsMasked() {
				t.Errorf("%v of %T: want %v, got %v with mask %v", name, tc.data, op.want, got.Data(), got.Mask())
			}
		}
	}
}

// Norms are the same as those of a tensor without the masked elements.
func TestNorm_masked(t *testing.T) {
	vector := New(WithBacking([]float64{3, 1e6, -4, 1e6}, []bool{false, true, false, true}))
	shorter := New(WithBacking([]float64{3, -4}))
	for _, ord := range []NormOrder{UnorderedNorm(), Norm(0), Norm(1), Norm(2), Norm(3), InfNorm(), NegInfNorm()} {
		for _, axes := range [][]int{nil, {0}} {
			want, err := shorter.Norm(ord, axes...)
			if err != nil {
				t.Fatal(err)
			}
			got, err := vector.Norm(ord, axes...)
			if err != nil {
				t.Errorf("norm %v along %v: %v", ord, axes, err)
				continue
			}
			if diff := got.ScalarValue().(float64) - want.ScalarValue().(float64); math.Abs(diff) > 1e-12 {
				t.Errorf("norm %v along %v: want %v, got %v", ord, axes, want, got)
			}
		}
	}

	// the last row and column are masked
	masked := New(WithShape(3, 3), WithBacking([]float64{1, 2, 1e6, 3, -4, 1e6, 1e6, 1e6, 1e6}, []bool{false, false, true, false, false, true, true, true, true}))
	smaller := New(WithShape(2, 2), WithBacking([]float64{1, 2, 3, -4}))
	for _, ord := range []NormOrder{UnorderedNorm(), FrobeniusNorm(), NuclearNorm(), Norm(1), Norm(2), InfNorm()} {
		want, err := smaller.Norm(ord, 0, 1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := masked.Norm(ord, 0, 1)
		if err != nil {
			t.Errorf("norm %v: %v", ord, err)
			continue
		}
		if diff := got.ScalarValue().(float64) - want.ScalarValue().(float64); math.Abs(diff) > 1e-9 {
			t.Errorf("norm %v: want %v, got %v", ord, want, got)
		}
	}
	if masked.Get(8) != 1e6 || !masked.mask[8] {
		t.Error("the input changed")
	}

	got, err := New(WithBacking([]float64{1, 2}, []bool{true, true})).Norm(UnorderedNorm())
	if err != nil {
		t.Fatal(err)
	}
	if !got.IsMasked() || !got.mask[0] {
		t.Error("expected the norm of masked elements to be masked")
	}
}
