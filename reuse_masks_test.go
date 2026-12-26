package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A reuse tensor gets the mask of the result, so its old mask must not hide new values or change them.
func TestReuse_oldMask(t *testing.T) {
	x := New(WithShape(2, 2), WithBacking([]float64{1, 2, 3, 4}))
	v := New(WithBacking([]float64{1, 2}))
	indices := New(WithBacking([]int{1, 0}))
	ops := []struct {
		name  string
		shape Shape
		fn    func(opts ...FuncOpt) (Tensor, error)
	}{
		{"Add", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return Add(x, x, opts...) }},
		{"Sqrt", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return Sqrt(x, opts...) }},
		{"MatMul", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return MatMul(x, x, opts...) }},
		{"MatVecMul", Shape{2}, func(opts ...FuncOpt) (Tensor, error) { return MatVecMul(x, v, opts...) }},
		{"Outer", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return Outer(v, v, opts...) }},
		{"Dot of matrices", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return Dot(x, x, opts...) }},
		{"Dot of a matrix and a vector", Shape{2}, func(opts ...FuncOpt) (Tensor, error) { return Dot(x, v, opts...) }},
		{"ByIndices", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return ByIndices(x, indices, 0, opts...) }},
		{"SoftMax", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return SoftMax(x, 1, opts...) }},
		{"SoftMaxB", Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return SoftMaxB(x, x, 1, opts...) }},
	}
	check := func(name string, want, got Tensor) {
		eachCoord(want.Shape(), func(coord []int) {
			w, err := want.At(coord...)
			require.NoError(t, err)
			g, err := got.At(coord...)
			require.NoError(t, err)
			assert.InDelta(t, w, g, 1e-12, "%s: element %v", name, coord)
			masked, err := got.(*Dense).MaskAt(coord...)
			require.NoError(t, err)
			assert.False(t, masked, "%s: element %v is masked", name, coord)
		})
	}
	for _, op := range ops {
		want, err := op.fn()
		require.NoError(t, err, op.name)
		for layout := range linalgLayouts {
			reuse, _ := linalgLayouts[layout].make(op.shape, Of(Float64))
			require.NoError(t, reuse.Memset(7.0))
			require.NoError(t, reuse.ResetMask(true))
			got, err := op.fn(WithReuse(reuse))
			require.NoError(t, err, op.name)
			assert.True(t, got == Tensor(reuse), op.name)
			check(op.name, want, got)
		}
	}

	// the result is added from the reuse tensor
	for _, op := range ops[2:4] {
		want, err := op.fn()
		require.NoError(t, err)
		reuse, incr := New(WithShape(op.shape...), Of(Float64)), New(WithShape(op.shape...), Of(Float64))
		require.NoError(t, reuse.ResetMask(true))
		got, err := op.fn(WithReuse(reuse), WithIncr(incr))
		require.NoError(t, err)
		check(op.name+" with increment", want, got)
	}
}

func TestRepeatReuse_checks(t *testing.T) {
	x := New(WithShape(1, 2), WithBacking([]float64{1, 2}))
	for _, dt := range []Dtype{Float32, Int, Uint64, Complex128, String, Bool} {
		reuse := New(WithShape(2, 2), Of(dt))
		_, err := RepeatReuse(x, reuse, 0, 2)
		assert.Error(t, err, "%v", dt)
		assert.Equal(t, New(WithShape(2, 2), Of(dt)).Data(), reuse.Data(), "%v", dt)
	}

	reuse := New(WithShape(2, 2), Of(Float64))
	require.NoError(t, reuse.ResetMask(true))
	_, err := RepeatReuse(x, reuse, 0, 2)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2, 1, 2}, reuse.Data())
	assert.Equal(t, make([]bool, 4), reuse.Mask())

	masked := New(WithShape(1, 2), WithBacking([]float64{1, 2}, []bool{false, true}))
	_, err = RepeatReuse(masked, reuse, 0, 2)
	require.NoError(t, err)
	assert.Equal(t, []bool{false, true, false, true}, reuse.Mask())
}
