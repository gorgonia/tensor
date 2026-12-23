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

// The elements of a view are in the memory of another tensor, so they cannot be moved.
func TestDense_Reshape_view(t *testing.T) {
	orig := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	view, err := orig.Slice(nil, makeRS(1, 3))
	if err != nil {
		t.Fatal(err)
	}
	assert.Error(t, view.Reshape(6))
	assert.True(t, view.Shape().Eq(Shape{3, 2}))
}
