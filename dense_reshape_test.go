package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// The result of an operation on a non-contiguous view can be reshaped, and its elements stay in the same order.
func TestDense_Reshape_copyOfView(t *testing.T) {
	ops := []struct {
		name string
		f    func(T *Dense) (Tensor, error)
	}{
		{"Clone", func(T *Dense) (Tensor, error) { return T.Clone().(*Dense), nil }},
		{"Add scalar", func(T *Dense) (Tensor, error) { return Add(T, 0.0) }},
		{"Mul", func(T *Dense) (Tensor, error) {
			ones := New(WithShape(T.Shape().Clone()...), Of(Float64))
			ones.Memset(1.0)
			return Mul(T, ones)
		}},
		{"Abs", func(T *Dense) (Tensor, error) { return Abs(T) }},
	}
	slices := [][]Slice{
		{nil, makeRS(1, 3)},
		{makeRS(0, 3, 2), makeRS(0, 4, 2)},
		{makeRS(1, 3), nil},
		{nil, ss(1)},
		{ss(1), nil},
	}
	for _, colMajor := range []bool{false, true} {
		for _, slice := range slices {
			for _, transposed := range []bool{false, true} {
				for _, op := range ops {
					t.Run(fmt.Sprintf("colMajor=%v/%v/transposed=%v/%v", colMajor, slice, transposed, op.name), func(t *testing.T) {
						opts := []ConsOpt{WithShape(3, 4), Of(Float64)}
						if colMajor {
							opts = append(opts, AsFortran(nil))
						}
						orig := New(opts...)
						for i := 0; i < 12; i++ {
							if err := orig.SetAt(float64(i), i/4, i%4); err != nil {
								t.Fatal(err)
							}
						}
						view, err := orig.Slice(slice...)
						if err != nil {
							t.Fatal(err)
						}
						if transposed {
							if err = view.T(); err != nil {
								t.Fatal(err)
							}
						}
						ret, err := op.f(view.(*Dense))
						if err != nil {
							t.Fatal(err)
						}
						got := ret.(*Dense)

						// the elements, in the order that reshaping keeps
						shape := got.Shape().Clone()
						size := shape.TotalSize()
						strides := shape.CalcStrides()
						if got.DataOrder().IsColMajor() {
							strides = shape.CalcStridesColMajor()
						}
						want := make([]float64, size)
						for i := 0; i < size; i++ {
							coord, err := Itol(i, shape, shape.CalcStrides())
							if err != nil {
								t.Fatal(err)
							}
							x, err := got.At(coord...)
							if err != nil {
								t.Fatal(err)
							}
							at, err := Ltoi(shape, strides, coord...)
							if err != nil {
								t.Fatal(err)
							}
							want[at] = x.(float64)
						}

						if err = got.Reshape(size); err != nil {
							t.Fatal(err)
						}
						assert.Equal(t, want, got.Data())
						if err = got.Reshape(shape...); err != nil {
							t.Fatal(err)
						}
						assert.Equal(t, want, got.Data())
						assert.True(t, shape.Eq(got.Shape()))
					})
				}
			}
		}
	}
}

func TestDense_Reshape_maskedCopyOfView(t *testing.T) {
	data := func() []float64 { return []float64{0, 1, 2, 3, 4, 5} }
	mask := func() []bool { return []bool{false, true, true, false, false, false} }
	for _, tc := range []struct {
		name string
		orig *Dense
		data []float64
		mask []bool
	}{
		{"row major", New(WithShape(2, 3), WithBacking(data(), mask())), []float64{1, 2, 4, 5}, []bool{true, true, false, false}},
		{"col major", New(WithShape(2, 3), AsFortran(data(), mask())), []float64{1, 4, 2, 5}, []bool{true, false, true, false}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			view, err := tc.orig.Slice(nil, makeRS(1, 3))
			if err != nil {
				t.Fatal(err)
			}
			T := view.Clone().(*Dense)
			if !T.IsMasked() {
				t.Fatal("the mask was not cloned")
			}
			if err = T.Reshape(4); err != nil {
				t.Fatal(err)
			}
			assert.Equal(t, tc.data, T.Data())
			assert.Equal(t, tc.mask, T.Mask())
		})
	}
}

// engineWithoutTranspose has the methods of its Engine, but not the ones of StdEng
type engineWithoutTranspose struct{ Engine }

func TestDense_Reshape_transposeError(t *testing.T) {
	T := New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6)))
	if err := T.T(); err != nil {
		t.Fatal(err)
	}
	T.e = engineWithoutTranspose{StdEng{}}
	assert.Error(t, T.Reshape(6))
}

// Reshaping a slice gives the same elements as reshaping a tensor that is not a slice. The elements stay in the memory of
// the original tensor if that is possible.
func TestDense_Reshape_view(t *testing.T) {
	coordAt := func(shape Shape, i int) []int {
		coord, err := Itol(i, shape, shape.CalcStrides())
		if err != nil {
			t.Fatal(err)
		}
		return coord
	}
	transpose := func(T *Dense) {
		if err := T.T(); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		slices []Slice // of a tensor with shape (4, 6, 5)
		shape  Shape
		to     []int
		shares bool
	}{
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{4, 2, 5}, true},
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{4, 10}, true},
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{2, 2, 1, 5, 2}, true},
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{2, 2, 10, 1}, true},
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{40}, false},
		{[]Slice{nil, S(1, 3)}, Shape{4, 2, 5}, []int{5, 8}, false},
		{[]Slice{nil, nil, S(1, 3)}, Shape{4, 6, 2}, []int{24, 2}, true},
		{[]Slice{nil, nil, S(1, 3)}, Shape{4, 6, 2}, []int{2, 4, 3, 2}, true},
		{[]Slice{nil, nil, S(1, 3)}, Shape{4, 6, 2}, []int{4, 12}, false},
		{[]Slice{nil, nil, S(2)}, Shape{4, 6}, []int{24}, true},
		{[]Slice{nil, nil, S(2)}, Shape{4, 6}, []int{1, 3, 1, 8}, true},
		{[]Slice{nil, nil, S(0, 5, 2)}, Shape{4, 6, 3}, []int{24, 3}, true},
		{[]Slice{nil, nil, S(0, 5, 2)}, Shape{4, 6, 3}, []int{72}, false},
		{[]Slice{S(1, 3), S(1, 3), S(1, 3)}, Shape{2, 2, 2}, []int{2, 1, 2, 2}, true},
		{[]Slice{S(1, 3), S(1, 3), S(1, 3)}, Shape{2, 2, 2}, []int{8}, false},
		{[]Slice{S(1), S(1, 3), S(1, 3)}, Shape{2, 2}, []int{4, 1}, false},
		{[]Slice{S(1), nil, S(2)}, Shape{6}, []int{6, 1}, true},
		{[]Slice{S(1), nil, S(2)}, Shape{6}, []int{2, 3}, true},
	} {
		for _, colMajor := range []bool{false, true} {
			for _, transposed := range []string{"no", "before", "after"} {
				for _, masked := range []bool{false, true} {
					id := fmt.Sprintf("%v of (4, 6, 5) to %v, col major=%v, transposed=%v, masked=%v", tc.slices, tc.to, colMajor, transposed, masked)
					origShape, slices := Shape{4, 6, 5}, append([]Slice{}, tc.slices...)
					if transposed == "before" { // the slice is the same, but the original tensor is transposed
						origShape = Shape{5, 6, 4}
						for len(slices) < 3 {
							slices = append(slices, nil)
						}
					}
					opts := []ConsOpt{WithShape(origShape...), Of(Float64)}
					if colMajor {
						opts = append(opts, AsFortran(nil))
					}
					orig := New(opts...)
					for i := range orig.Float64s() {
						orig.Float64s()[i] = float64(i)
					}
					if masked {
						orig.mask = make([]bool, orig.len())
						for i := range orig.mask {
							orig.mask[i] = i%3 == 0
						}
					}
					if transposed == "before" {
						transpose(orig)
					}
					sliced, err := orig.Slice(slices...)
					if err != nil {
						t.Fatalf("%v: %v", id, err)
					}
					view := sliced.(*Dense)
					if !view.Shape().Eq(tc.shape) {
						t.Fatalf("%v: unexpected shape %v", id, view.Shape())
					}

					// the same elements, but not in a slice
					packedOpts := []ConsOpt{WithShape(tc.shape...), Of(Float64)}
					if view.DataOrder().IsColMajor() {
						packedOpts = append(packedOpts, AsFortran(nil))
					}
					want := New(packedOpts...)
					if masked {
						want.mask = make([]bool, want.len())
					}
					for i := 0; i < tc.shape.TotalSize(); i++ {
						coord := coordAt(tc.shape, i)
						x, err := view.At(coord...)
						if err != nil {
							t.Fatal(err)
						}
						if err = want.SetAt(x, coord...); err != nil {
							t.Fatal(err)
						}
						if masked {
							isMasked, err := view.MaskAt(coord...)
							if err != nil {
								t.Fatal(err)
							}
							if err = want.SetMaskAt(isMasked, coord...); err != nil {
								t.Fatal(err)
							}
						}
					}
					if transposed == "after" {
						transpose(view)
						transpose(want)
					}

					if err = want.Reshape(tc.to...); err != nil {
						t.Fatalf("%v: %v", id, err)
					}
					if err = view.Reshape(tc.to...); err != nil {
						t.Errorf("%v: %v", id, err)
						continue
					}
					to := Shape(tc.to)
					if !view.Shape().Eq(to) {
						t.Errorf("%v: got shape %v", id, view.Shape())
						continue
					}
					for i := 0; i < to.TotalSize(); i++ {
						coord := coordAt(to, i)
						x, err := view.At(coord...)
						wantX, _ := want.At(coord...)
						isMasked, _ := view.MaskAt(coord...)
						wantMasked, _ := want.MaskAt(coord...)
						if err != nil || x != wantX || isMasked != wantMasked {
							t.Errorf("%v: want %v (masked=%v) at %v, got %v (masked=%v), %v", id, wantX, wantMasked, coord, x, isMasked, err)
							break
						}
					}

					// writing to the slice only changes the original tensor if they share their memory
					before := append([]float64(nil), orig.Float64s()...)
					if err = view.Memset(-1.0); err != nil {
						t.Fatalf("%v: %v", id, err)
					}
					changed := 0
					for i, x := range orig.Float64s() {
						if x != before[i] {
							changed++
						}
					}
					if view.IsView() != (changed != 0) {
						t.Errorf("%v: IsView=%v, but %d elements of the original tensor changed", id, view.IsView(), changed)
					}
					if changed != 0 && changed != to.TotalSize() {
						t.Errorf("%v: %d elements of the original tensor changed, want 0 or %d", id, changed, to.TotalSize())
					}
					if transposed == "no" && !colMajor && (changed != 0) != tc.shares {
						t.Errorf("%v: shares memory=%v, want %v", id, changed != 0, tc.shares)
					}
				}
			}
		}
	}

	view, err := New(WithShape(3, 4), Of(Float64)).Slice(nil, makeRS(1, 3))
	if err != nil {
		t.Fatal(err)
	}
	assert.Error(t, view.Reshape(5))
	assert.True(t, view.Shape().Eq(Shape{3, 2}))
}

// The result has to be written to the tensor that a reuse slice belongs to, so the slice cannot be reshaped.
func TestReuse_reshapedView(t *testing.T) {
	orig := New(WithShape(3, 4), Of(Float64))
	view, err := orig.Slice(nil, makeRS(1, 3))
	if err != nil {
		t.Fatal(err)
	}
	for _, size := range []int{6, view.(*Dense).len()} {
		a := New(WithShape(size), WithBacking(Range(Float64, 1, size+1)))
		for _, opt := range []FuncOpt{WithReuse(view), WithIncr(view)} {
			_, err = Add(a, 1.0, opt)
			assert.Error(t, err)
			assert.True(t, view.Shape().Eq(Shape{3, 2}))
			assert.Equal(t, make([]float64, 12), orig.Data())
		}
	}
}
