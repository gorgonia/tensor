package tensor

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

type testInt []int

func (m testInt) Less(i, j int) bool { return m[i] < m[j] }
func (m testInt) Len() int           { return len(m) }
func (m testInt) Swap(i, j int)      { m[i], m[j] = m[j], m[i] }

func TestSortIndexInts(t *testing.T) {
	in := []int{9, 8, 7, 6, 5, 4, 10, -1, -2, -4, 11, 13, 15, 100, 99}
	inCopy := make([]int, len(in))
	copy(inCopy, in)
	out := SortIndex(in)
	for i := 1; i < len(out); i++ {
		if inCopy[out[i]] < inCopy[out[i-1]] {
			t.Fatalf("Unexpected output")
		}
	}
	for i := range in {
		if in[i] != inCopy[i] {
			t.Fatalf("The input slice should not be changed")
		}
	}
}

func TestSortIndexFloats(t *testing.T) {
	in := []float64{.9, .8, .7, .6, .5, .4, .10, -.1, -.2, -.4, .11, .13, .15, .100, .99}
	inCopy := make([]float64, len(in))
	copy(inCopy, in)
	out := SortIndex(in)
	for i := 1; i < len(out); i++ {
		if inCopy[out[i]] < inCopy[out[i-1]] {
			t.Fatalf("Unexpected output")
		}
	}
	for i := range in {
		if in[i] != inCopy[i] {
			t.Fatalf("The input slice should not be changed")
		}
	}
}

func TestSortIndexSortInterface(t *testing.T) {
	in := testInt{9, 8, 7, 6, 5, 4, 10, -1, -2, -4, 11, 13, 15, 100, 99}
	inCopy := make(testInt, len(in))
	copy(inCopy, in)
	out := SortIndex(in)
	for i := 1; i < len(out); i++ {
		if inCopy[out[i]] < inCopy[out[i-1]] {
			t.Fatalf("Unexpected output")
		}
	}
	for i := range in {
		if in[i] != inCopy[i] {
			t.Fatalf("The input slice should not be changed")
		}
	}
}

func TestSampleIndex(t *testing.T) {
	const samples = 4000
	weights := []float64{2, 0, 1, 1, 0}
	scaled := make([]float64, len(weights)) // they add up to 1
	large, small := make([]float64, len(weights)), make([]float64, len(weights))
	inView := New(Of(Float32), WithShape(len(weights), 2))
	colMajor := New(Of(Float64), WithShape(2, 5), AsFortran(nil))
	for i, w := range weights {
		scaled[i] = w / 4
		large[i] = w / 2 * math.MaxFloat64
		small[i] = w * math.SmallestNonzeroFloat64
		assert.NoError(t, inView.SetAt(float32(w), i, 1))
		assert.NoError(t, inView.SetAt(float32(9), i, 0))
		assert.NoError(t, colMajor.SetAt(w, 0, i))
	}
	view, err := inView.Slice(nil, ss(1))
	assert.NoError(t, err)
	masked := New(WithBacking([]float64{2, 5, 1, 1, 5}, []bool{false, true, false, false, true}))

	for name, in := range map[string]interface{}{
		"ints":           []int{2, 0, 1, 1, 0},
		"float64s":       weights,
		"adding up to 1": scaled,
		"large":          large,
		"small":          small,
		"view":           view,
		"col major":      colMajor,
		"masked":         masked,
	} {
		var counts [5]int
		for i := 0; i < samples; i++ {
			counts[SampleIndex(in)]++
		}
		for i, w := range weights {
			// the limits are at more than 5 standard deviations
			assert.InDelta(t, w/4, float64(counts[i])/samples, 0.045, "%s: index %d", name, i)
		}
	}
	assert.Equal(t, 0, SampleIndex([]float64{1, 0}))
	assert.Equal(t, 1, SampleIndex([]float64{1, math.NaN()}))
	for name, in := range map[string]interface{}{"no weights": []int{}, "zeros": []float64{0, 0}, "negative": []float64{1, -1}} {
		assert.Panics(t, func() { SampleIndex(in) }, name)
	}
}

func TestMaxInts(t *testing.T) {
	assert.Equal(t, 3, MaxInts(1, 3, 2))
	assert.Equal(t, -1, MaxInts(-3, -1))
	assert.Equal(t, 0, MaxInts())
}

func TestWithMask(t *testing.T) {
	x := WithMask([]int{1, 0, 2})
	want := []bool{true, false, true}
	for name, opts := range map[string][]ConsOpt{
		"of, shape, mask":      {Of(Float64), WithShape(3), x},
		"mask, shape, of":      {x, WithShape(3), Of(Float64)},
		"backing, mask":        {WithBacking([]float64{1, 2, 3}), x},
		"mask, backing":        {x, WithBacking([]float64{1, 2, 3})},
		"backing, shape, mask": {WithBacking([]float64{1, 2, 3}), WithShape(3, 1), x},
	} {
		assert.Equal(t, want, New(opts...).Mask(), name)
	}
	// the mask gets the length of the data
	assert.Equal(t, []bool{true, false, true, false}, New(Of(Float64), WithShape(4), x).Mask())
	assert.Equal(t, []bool{true, false}, New(Of(Float64), WithShape(2), x).Mask())
	assert.False(t, New(Of(Float64), WithShape(3)).IsMasked())
}

func TestSortIndex_types(t *testing.T) {
	want := []int{1, 3, 2, 0}
	for _, in := range []interface{}{
		[]int{3, 1, 2, 1}, []int8{3, 1, 2, 1}, []int16{3, 1, 2, 1}, []int32{3, 1, 2, 1}, []int64{3, 1, 2, 1},
		[]uint{3, 1, 2, 1}, []uint8{3, 1, 2, 1}, []uint16{3, 1, 2, 1}, []uint32{3, 1, 2, 1}, []uint64{3, 1, 2, 1},
		[]float32{3, 1, 2, 1}, []float64{3, 1, 2, 1}, []string{"c", "a", "b", "a"}, testInt{3, 1, 2, 1},
	} {
		assert.Equal(t, want, SortIndexStable(in), "%T", in)
		got := SortIndex(in)
		assert.Equal(t, want[2:], got[2:], "%T", in)
		assert.ElementsMatch(t, want[:2], got[:2], "%T", in)
	}
	assert.Panics(t, func() { SortIndex([]bool{true}) })
	assert.Empty(t, SortIndex([]float64{}))

	nan := math.NaN()
	assert.Equal(t, []int{6, 5, 2, 3, 0, 1, 4}, SortIndexStable([]float64{3, nan, 1, 2, nan, 0, math.Inf(-1)}))
	assert.Equal(t, []int{1, 2, 0}, SortIndexStable([]float32{float32(nan), 1, 2}))
}
