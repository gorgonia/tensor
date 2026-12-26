package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// What is printed depends on the elements of a tensor, but not on their positions in memory.
func TestDense_Format_layouts(t *testing.T) {
	formats := []string{"%v", "%s", "%#v", "%-v", "%-s", "%#-v", "%d", "%1.2f", "%-1.2f", "%#-1.2f"}
	for _, shape := range []Shape{{3}, {10}, {12}, {2, 3}, {1, 12}, {12, 1}, {12, 3}, {12, 11}, {2, 3, 2}, {2, 12, 11}, {2, 2, 9, 2}} {
		for layout := range linalgLayouts {
			for _, masked := range []bool{false, true} {
				x, _ := linalgLayouts[layout].make(shape, Of(Float64))
				if x.Dims() != shape.Dims() {
					continue // slicing removed an axis
				}
				plain := New(WithShape(shape...), Of(Float64))
				if masked {
					x.ResetMask(false)
					plain.ResetMask(false)
				}
				value := 0.0
				eachCoord(shape, func(coord []int) {
					value++
					for _, T := range []*Dense{x, plain} {
						require.NoError(t, T.SetAt(value, coord...))
						if masked && int(value)%3 == 0 {
							require.NoError(t, T.SetMaskAt(true, coord...))
						}
					}
				})
				for _, format := range formats {
					want := fmt.Sprintf(format, plain)
					assert.NotContains(t, want, "PANIC", "%s of shape %v", format, shape)
					assert.Equal(t, want, fmt.Sprintf(format, x), "%s of shape %v, layout %d, masked: %v", format, shape, layout, masked)
				}
			}
		}
	}
}

func TestDense_Format_flat(t *testing.T) {
	for size, want := range map[int]string{
		1:  "[0 ]",
		3:  "[0 1 2 ]",
		10: "[0 1 2 3 4 5 6 7 8 9 ]",
		11: "[0 1 2 3 4 5 6 7 8 9 ... ]",
	} {
		assert.Equal(t, want, fmt.Sprintf("%-v", New(WithShape(size), WithBacking(Range(Float64, 0, size)))))
	}

	T := New(WithShape(4, 3), WithBacking(Range(Float64, 0, 12)))
	column, err := T.Slice(nil, S(1))
	require.NoError(t, err)
	assert.Equal(t, "[1 4 7 10]", fmt.Sprintf("%#-v", column))
}

// The middle rows are left out in all layouts.
func TestDense_Format_transposedElision(t *testing.T) {
	T := New(WithShape(3, 10), WithBacking(Range(Float64, 0, 30)))
	require.NoError(t, T.T())
	assert.Equal(t, `⎡ 0  10  20⎤
⎢ 1  11  21⎥
  ⋮  
⎢ 8  18  28⎥
⎣ 9  19  29⎦
`, fmt.Sprintf("%s", T))
}

func TestDense_Format_maskedScalar(t *testing.T) {
	T := New(FromScalar(3.0))
	T.ResetMask(false)
	assert.Equal(t, "3", fmt.Sprintf("%v", T))
	T.ResetMask(true)
	assert.Equal(t, "--", fmt.Sprintf("%v", T))
}

func TestDense_Format_inaccessible(t *testing.T) {
	for _, T := range []*Dense{New(FromScalar(3.0)), New(WithBacking([]float64{1, 2, 3}))} {
		T.flag = MakeMemoryFlag(T.flag, NativelyInaccessible)
		assert.Equal(t, "Inaccessible data", fmt.Sprintf("%v", T))
	}
}
