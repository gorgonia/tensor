package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Concat and Stack copy operands of all layouts, also if they are different, to the right positions.
func TestConcatAndStack_layouts(t *testing.T) {
	value := 0.0
	operand := func(layout int, masked bool, shape Shape) (*Dense, []complex128) {
		x, _ := linalgLayouts[layout].make(shape, Of(Float64))
		if x.Dims() != shape.Dims() {
			return nil, nil // slicing removed an axis
		}
		if masked {
			x.ResetMask(false)
		}
		eachCoord(shape, func(coord []int) {
			value++
			require.NoError(t, x.SetAt(value, coord...))
			if masked && int(value)%3 == 0 {
				require.NoError(t, x.SetMaskAt(true, coord...))
			}
		})
		return x, linalgValues(x)
	}
	check := func(name string, got Tensor, operands []*Dense, values [][]complex128, position func(i int, coord []int) []int) {
		total := 0
		for i, x := range operands {
			assert.Equal(t, values[i], linalgValues(x), "%s: operand %d changed", name, i)
			total += x.Shape().TotalSize()
			eachCoord(x.Shape(), func(coord []int) {
				want, err := x.At(coord...)
				require.NoError(t, err)
				at := position(i, coord)
				value, err := got.At(at...)
				require.NoError(t, err, name)
				assert.Equal(t, want, value, "%s: element %v of operand %d", name, coord, i)
				if x.IsMasked() {
					wantMask, err := x.MaskAt(coord...)
					require.NoError(t, err)
					mask, err := got.(*Dense).MaskAt(at...)
					require.NoError(t, err)
					assert.Equal(t, wantMask, mask, "%s: mask of element %v of operand %d", name, coord, i)
				}
			})
		}
		assert.Equal(t, total, got.Shape().TotalSize(), name)
	}

	for _, shape := range []Shape{{3}, {2, 3}, {1, 3}, {3, 1}, {2, 3, 2}, {2, 1, 3}} {
		for la := range linalgLayouts {
			for lb := range linalgLayouts {
				for _, masked := range []bool{false, true} {
					for axis := 0; axis <= shape.Dims(); axis++ {
						name := fmt.Sprintf("shape %v, layouts %d and %d, masked: %v, axis %d", shape, la, lb, masked, axis)
						a, va := operand(la, masked, shape)
						b, vb := operand(lb, false, shape)
						if a == nil || b == nil {
							continue
						}
						ret, err := Stack(axis, a, b)
						require.NoError(t, err, name)
						check("Stack of "+name, ret, []*Dense{a, b}, [][]complex128{va, vb}, func(i int, coord []int) []int {
							return append(append(append([]int{}, coord[:axis]...), i), coord[axis:]...)
						})

						if axis == shape.Dims() {
							continue
						}
						longer := shape.Clone()
						longer[axis]++
						if b, vb = operand(lb, false, longer); b == nil {
							continue
						}
						ret, err = Concat(axis, a, b)
						require.NoError(t, err, name)
						check("Concat of "+name, ret, []*Dense{a, b}, [][]complex128{va, vb}, func(i int, coord []int) []int {
							at := append([]int{}, coord...)
							at[axis] += i * shape[axis]
							return at
						})
					}
				}
			}
		}
	}
}

func TestConcat_emptyOperands(t *testing.T) {
	empty, full := New(WithShape(0, 3), Of(Float64)), New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6)))
	for _, operands := range [][]Tensor{{empty, full}, {full, empty}, {empty, full, empty}} {
		ret, err := Concat(0, operands[0], operands[1:]...)
		require.NoError(t, err)
		assert.Equal(t, Shape{2, 3}, ret.Shape())
		assert.Equal(t, full.Data(), ret.Data())
	}
	ret, err := Concat(0, empty, empty)
	require.NoError(t, err)
	assert.Equal(t, Shape{0, 3}, ret.Shape())
}
