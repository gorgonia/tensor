package tensor

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The coordinates of an index are the ones that it was calculated from, in every layout.
func TestIndices_layouts(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 400; n++ {
		shape := make(Shape, 1+r.Intn(4))
		for i := range shape {
			shape[i] = 1 + r.Intn(4)
		}
		// a view can have gaps between its elements
		larger := shape.Clone()
		if r.Intn(2) == 0 {
			for i := range larger {
				larger[i] += r.Intn(3)
			}
		}
		strides := larger.CalcStrides()
		if r.Intn(2) == 0 {
			strides = larger.CalcStridesColMajor()
		}

		pattern := r.Perm(len(shape))
		newShape, newStrides := shape.Clone(), append([]int{}, strides...)
		require.NoError(t, handleNoOp(UnsafePermute(pattern, newShape, newStrides)))
		contiguous := newShape.CalcStrides()

		for _, coord := range visitedCoords(shape) {
			at, err := Ltoi(shape, strides, coord...)
			require.NoError(t, err)
			got, err := Itol(at, shape, strides)
			require.NoError(t, err)
			require.Equal(t, coord, got, "shape %v, strides %v", shape, strides)

			newCoord := make([]int, len(coord))
			for i, axis := range pattern {
				newCoord[i] = coord[axis]
			}
			got, err = Itol(at, newShape, newStrides)
			require.NoError(t, err)
			require.Equal(t, newCoord, got, "shape %v, strides %v", newShape, newStrides)

			want, err := Ltoi(newShape, contiguous, newCoord...)
			require.NoError(t, err)
			require.Equal(t, want, TransposeIndex(at, shape, pattern, strides, contiguous))
			require.Equal(t, at, UntransposeIndex(want, newShape, pattern, contiguous, strides))
		}
	}
}

func TestIndices_invalid(t *testing.T) {
	shape, strides := Shape{3, 4}, []int{4, 1}
	for _, coord := range [][]int{{-1, 0}, {0, -1}, {3, 0}, {0, 4}, {0, 0, 0}} {
		_, err := Ltoi(shape, strides, coord...)
		assert.Error(t, err, "%v", coord)
	}
	for _, i := range []int{-1, 12} {
		_, err := Itol(i, shape, strides)
		assert.Error(t, err, "%d", i)
	}
	for _, x := range []struct {
		i       int
		shape   Shape
		strides []int
	}{
		{0, Shape{3, 0}, []int{0, 1}},
		{1, Shape{1, 1, 1}, []int{1, 1, 1}},
		{3, Shape{2, 3}, []int{4, 1}}, // between two rows of a view
		{1, Shape{2, 2}, []int{4, 2}},
		{4, Shape{3}, []int{0}},
	} {
		_, err := Itol(x.i, x.shape, x.strides)
		assert.Error(t, err, "%v", x)
	}

	x := []int{1, 2, 3}
	for _, pattern := range [][]int{{-1, 0, 1}, {0, 1, 3}, {0, 1, 1}, {0, 1}} {
		_, isNoOp := UnsafePermute(pattern, x).(NoOpError)
		assert.False(t, isNoOp, "%v", pattern)
		assert.Error(t, UnsafePermute(pattern, x), "%v", pattern)
		assert.Equal(t, []int{1, 2, 3}, x)
	}
}

// PyTorch does not support slices that go backwards either.
func TestSlice_negativeStep(t *testing.T) {
	x := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	for _, slices := range [][]Slice{{makeRS(0, 3, -1)}, {nil, makeRS(0, 2, -2)}, {makeRS(1, 2, -1)}, {makeRS(1, 1, -1)}} {
		_, err := x.Slice(slices...)
		assert.Error(t, err)
		_, err = x.Shape().S(slices...)
		assert.Error(t, err)
	}
}

func TestDense_SliceInto_reused(t *testing.T) {
	masked := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	masked.ResetMask(true)
	masked.SoftenMask()
	x := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))

	view := new(Dense)
	_, err := masked.SliceInto(view, makeRS(0, 2))
	require.NoError(t, err)
	assert.True(t, view.IsMasked())
	assert.True(t, view.maskIsSoft)
	require.NoError(t, view.T())

	// nothing is left of the first view
	_, err = x.SliceInto(view, makeRS(0, 2), makeRS(1, 3))
	require.NoError(t, err)
	assert.False(t, view.IsMasked())
	assert.False(t, view.maskIsSoft)
	view.UT()
	assert.Equal(t, Shape{2, 2}, view.Shape())
	assert.Equal(t, []float64{1, 2, 5, 6}, view.Materialize().Data())
}

// Like in NumPy, a view of a tensor with a soft mask and its copies have a soft mask too.
func TestSoftMask_kept(t *testing.T) {
	x := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	x.ResetMask(false)
	x.SoftenMask()
	view, err := x.Slice(makeRS(0, 2))
	require.NoError(t, err)
	for name, y := range map[string]*Dense{"view": view.(*Dense), "copy": x.Clone().(*Dense), "shallow copy": x.ShallowClone()} {
		assert.True(t, y.maskIsSoft, name)
		require.NoError(t, y.MaskedGreater(3.0))
		require.NoError(t, y.MaskedLess(1.0))
		assert.True(t, y.Mask()[0], name)
		assert.False(t, y.Mask()[5], "%s: the mask is hard", name)
	}
}

func TestDense_SetMaskAtIndex(t *testing.T) {
	x := New(WithShape(3), WithBacking([]float64{1, 2, 3}))
	x.ResetMask(false)
	assert.NoError(t, x.SetMaskAtIndex(true, 2))
	assert.Equal(t, []bool{false, false, true}, x.Mask())
	assert.Error(t, x.SetMaskAtIndex(true, 3))
	assert.Error(t, x.SetMaskAtIndex(true, -1))
}
