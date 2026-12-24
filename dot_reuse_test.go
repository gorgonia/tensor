package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The result of Dot is written to the reuse tensor, and added to the incr tensor, for operands with any number of axes.
func TestDot_reuseAndIncr(t *testing.T) {
	shapes := []struct{ a, b, c Shape }{
		{Shape{}, Shape{}, Shape{}},
		{Shape{}, Shape{2, 3}, Shape{2, 3}},
		{Shape{2, 3}, Shape{}, Shape{2, 3}},
		{Shape{3}, Shape{3}, Shape{}},
		{Shape{3, 1}, Shape{1, 3}, Shape{}},
		{Shape{3}, Shape{3, 2}, Shape{2}},
		{Shape{2, 3}, Shape{3}, Shape{2}},
		{Shape{2, 3}, Shape{3, 4}, Shape{2, 4}},
		{Shape{2, 3, 4}, Shape{4}, Shape{2, 3}},
		{Shape{3}, Shape{2, 3, 4}, Shape{2, 4}},
		{Shape{2, 3, 2}, Shape{2, 2}, Shape{2, 3, 2}},
	}
	for _, dt := range []Dtype{Float64, Float32} {
		for _, s := range shapes {
			a := New(WithShape(s.a...), WithBacking(Range(dt, 1, 1+s.a.TotalSize())))
			b := New(WithShape(s.b...), WithBacking(Range(dt, 1, 1+s.b.TotalSize())))
			want, err := Dot(a, b)
			require.NoError(t, err)
			require.True(t, want.Shape().Eq(s.c), "%v and %v: %v", s.a, s.b, want.Shape())

			for layout, l := range linalgLayouts {
				name := fmt.Sprintf("%v of %v and %v, layout %d", dt, s.a, s.b, layout)
				dst := func() (*Dense, *Dense) {
					T, outer := l.make(s.c, Of(dt))
					for i := 0; i < outer.len(); i++ {
						outer.Set(i, linalgValue(dt, 100))
					}
					return T, outer
				}
				reuse, outer := dst()
				if !reuse.Shape().Eq(s.c) {
					continue // slicing removed an axis
				}
				got, err := Dot(a, b, WithReuse(reuse))
				if assert.NoError(t, err, name) {
					assert.True(t, got == Tensor(reuse), name)
					assert.Equal(t, linalgValues(want.(*Dense)), linalgValues(reuse), name)
					assertOutsideUnchanged(t, outer, reuse, name)
				}

				incr, outer := dst()
				got, err = Dot(a, b, WithIncr(incr))
				if assert.NoError(t, err, name) {
					assert.True(t, got == Tensor(incr), name)
					for i, x := range linalgValues(want.(*Dense)) {
						assert.Equal(t, x+100, linalgValues(incr)[i], name)
					}
					assertOutsideUnchanged(t, outer, incr, name)
				}
			}

			wrong := New(WithShape(5), Of(dt))
			_, err = Dot(a, b, WithReuse(wrong))
			assert.Error(t, err, "%v and %v", s.a, s.b)
			_, err = Dot(a, b, WithIncr(wrong))
			assert.Error(t, err, "%v and %v", s.a, s.b)
			assert.Equal(t, New(WithShape(5), Of(dt)).Data(), wrong.Data())
			assert.Equal(t, Shape{5}, wrong.Shape())
		}
	}
}

// assertOutsideUnchanged checks that the elements of the larger tensor that are not in a view are still 100. It changes the view.
func assertOutsideUnchanged(t *testing.T, outer, view *Dense, name string) {
	t.Helper()
	assert.NoError(t, view.Memset(linalgValue(view.Dtype(), 100)))
	for _, x := range linalgValues(outer) {
		assert.Equal(t, complex(100, 0), x, name)
	}
}
