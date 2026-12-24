package tensor

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// step is an element that an iterator has to visit.
type step struct {
	index int
	valid bool
	coord []int
}

// checkIterator compares all methods of an iterator with the elements that it has to visit when it goes forward.
func checkIterator(t *testing.T, it Iterator, forward []step) {
	t.Helper()
	for _, reverse := range []bool{false, true, false} {
		steps, sign := slices.Clone(forward), 1
		if reverse {
			slices.Reverse(steps)
			sign = -1
			it.SetReverse()
		} else {
			it.SetForward()
		}
		restart := func(n int) { // after some steps
			it.Reset()
			for i := 0; i < n; i++ {
				_, err := it.Next()
				require.NoError(t, err)
			}
			it.Reset()
		}

		for i, want := range steps {
			require.False(t, it.Done())
			require.Equal(t, want.coord, append([]int{}, it.Coord()...), "reverse: %v, coordinate %d", reverse, i)
			got, err := it.Next()
			require.NoError(t, err)
			require.Equal(t, want.index, got, "reverse: %v, Next %d", reverse, i)
		}
		require.True(t, it.Done())
		got, err := it.Next()
		require.Error(t, err)
		require.Equal(t, -1, got)

		restart(len(steps) / 2)
		for i, want := range steps {
			got, valid, err := it.NextValidity()
			require.NoError(t, err)
			require.Equal(t, want.index, got, "reverse: %v, NextValidity %d", reverse, i)
			require.Equal(t, want.valid, valid, "reverse: %v, validity %d", reverse, i)
		}
		_, _, err = it.NextValidity()
		require.Error(t, err)

		for _, valid := range []bool{true, false} {
			next := it.NextInvalid
			if valid {
				next = it.NextValid
			}
			restart(len(steps))
			count := 0
			for i, want := range steps {
				if count += sign; want.valid != valid {
					continue
				}
				got, gotCount, err := next()
				require.NoError(t, err)
				require.Equal(t, want.index, got, "reverse: %v, element %d, valid: %v", reverse, i, valid)
				require.Equal(t, count, gotCount, "reverse: %v, steps to element %d, valid: %v", reverse, i, valid)
				count = 0
			}
			got, gotCount, err := next()
			require.Error(t, err)
			require.Equal(t, -1, got)
			require.Equal(t, count, gotCount, "reverse: %v, steps at the end, valid: %v", reverse, valid)
		}

		if len(steps) > 0 {
			got, err := it.Start()
			require.NoError(t, err)
			require.Equal(t, steps[0].index, got)
		}
	}
}

// visitedCoords returns the coordinates of a shape in the order in which iterators visit them.
func visitedCoords(shape Shape) [][]int {
	retVal := [][]int{{}}
	for _, size := range shape {
		var longer [][]int
		for _, coord := range retVal {
			for i := 0; i < size; i++ {
				longer = append(longer, append(slices.Clone(coord), i))
			}
		}
		retVal = longer
	}
	return retVal
}

// randomLayout returns a tensor of a shape in any layout, in which some elements can be masked.
func randomLayout(t *testing.T, r *rand.Rand, shape Shape) *Dense {
	t.Helper()
	perm := r.Perm(len(shape))
	transposed := r.Intn(3) == 0 && len(shape) > 1
	larger, slicing := make(Shape, len(shape)), make([]Slice, len(shape))
	view := r.Intn(2) == 0 && !slices.Contains(shape, 1) // slices of one element lose their axis
	for i, size := range shape {
		axis := i
		if transposed {
			axis = perm[i]
		}
		larger[axis], slicing[axis] = size, makeRS(0, size)
		if view {
			start := r.Intn(3)
			larger[axis], slicing[axis] = start+size+r.Intn(2), makeRS(start, start+size)
		}
	}
	opts := []ConsOpt{Of(Float64), WithShape(larger...)}
	if r.Intn(2) == 0 {
		opts = append(opts, AsFortran(nil))
	}
	x := New(opts...)
	if r.Intn(2) == 0 {
		mask := make([]bool, x.Size())
		for i := range mask {
			mask[i] = r.Intn(3) == 0
		}
		x.mask = mask
	}
	if view && len(shape) > 0 {
		v, err := x.Slice(slicing...)
		require.NoError(t, err)
		x = v.(*Dense)
	}
	if transposed {
		require.NoError(t, x.T(perm...))
	}
	require.True(t, x.Shape().Eq(shape), "%v, want %v", x.Shape(), shape)
	return x
}

// indexIn returns the index of a coordinate in a tensor, whose axes with one element are repeated.
func indexIn(x *Dense, coord []int) int {
	retVal := 0
	offset := len(coord) - x.Dims()
	for i, size := range x.Shape() {
		if size == 1 {
			continue
		}
		stride := x.Strides()[0]
		if len(x.Strides()) > 1 {
			stride = x.Strides()[i]
		}
		retVal += coord[offset+i] * stride
	}
	return retVal
}

func TestIterators_layouts(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, shape := range []Shape{{}, {1}, {5}, {1, 1}, {1, 5}, {5, 1}, {3, 4}, {2, 3, 4}, {2, 1, 3}, {1, 4, 1}, {2, 3, 2, 2}, {0}, {3, 0}} {
		for i := 0; i < 40; i++ {
			x := randomLayout(t, r, shape)
			var steps []step
			for _, coord := range visitedCoords(shape) {
				index := indexIn(x, coord)
				steps = append(steps, step{index, !x.IsMasked() || !x.mask[index], coord})
			}
			t.Run(fmt.Sprintf("%v/%d", shape, i), func(t *testing.T) { checkIterator(t, IteratorFromDense(x), steps) })
		}
	}
}

func TestMultIterator_layouts(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 600; i++ {
		// the shapes together, and the ones of the tensors, in which some axes are missing or have one element
		shape := make(Shape, 1+r.Intn(3))
		for j := range shape {
			shape[j] = 1 + r.Intn(4)
		}
		var tts []DenseTensor
		var xs []*Dense
		together := Shape{}
		for j := 2 + r.Intn(3); j > 0; j-- {
			s := shape[r.Intn(len(shape)+1):].Clone()
			for k := range s {
				if r.Intn(4) == 0 {
					s[k] = 1
				}
			}
			x := randomLayout(t, r, s)
			xs, tts = append(xs, x), append(tts, x)
			var ok bool
			together, ok = broadcastShapes(together, s)
			require.True(t, ok)
		}
		largest := 0
		for j, x := range xs {
			if x.Size() > xs[largest].Size() {
				largest = j
			}
		}
		var steps []step
		for _, coord := range visitedCoords(together) {
			valid := true
			for _, x := range xs {
				valid = valid && !(x.IsMasked() && x.mask[indexIn(x, coord)])
			}
			steps = append(steps, step{indexIn(xs[largest], coord), valid, coord})
		}
		it := IteratorFromDense(tts...).(*MultIterator)
		assert.Equal(t, together, it.Shape())
		checkIterator(t, it, steps)

		it.SetForward()
		for _, s := range steps {
			_, err := it.Next()
			require.NoError(t, err)
			for j, x := range xs {
				require.Equal(t, indexIn(x, s.coord), it.LastIndex(j), "tensor %d of shape %v at %v", j, x.Shape(), s.coord)
			}
		}
	}
	a, b := New(Of(Float64), WithShape(2, 3)), New(Of(Float64), WithShape(2, 4))
	assert.Panics(t, func() { MultIteratorFromDense(a, b) })
}

func TestBroadcastShapes(t *testing.T) {
	for _, x := range []struct{ a, b, want Shape }{
		{Shape{}, Shape{}, Shape{}},
		{Shape{2, 3}, Shape{}, Shape{2, 3}},
		{Shape{2, 3}, Shape{3}, Shape{2, 3}},
		{Shape{2, 1}, Shape{1, 3}, Shape{2, 3}},
		{Shape{4, 1, 3}, Shape{2, 1}, Shape{4, 2, 3}},
		{Shape{1, 3}, Shape{0, 3}, Shape{0, 3}},
		{Shape{2, 3}, Shape{2}, nil},
		{Shape{2, 3}, Shape{0, 3}, nil},
	} {
		for _, swapped := range []bool{false, true} {
			a, b := x.a, x.b
			if swapped {
				a, b = b, a
			}
			got, ok := broadcastShapes(a, b)
			assert.Equal(t, x.want != nil, ok, "%v and %v", a, b)
			assert.Equal(t, x.want, got, "%v and %v", a, b)
		}
	}
}

func TestFlatSparseIterator_layouts(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 50; i++ {
		x, _ := randomSparse(r, Shape{1 + r.Intn(5), 1 + r.Intn(5)}, i%2 == 0)
		var steps []step
		for _, coord := range visitedCoords(x.Shape()) {
			index, ok := x.at(coord...)
			if !ok {
				index = -1
			}
			steps = append(steps, step{index, ok, coord})
		}
		checkIterator(t, x.Iterator(), steps)
	}
}

func TestFlatIterator_sliceLayouts(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, shape := range []Shape{{6}, {6, 1}, {2, 3}, {3, 2, 2}} {
		for i := 0; i < 20; i++ {
			x := randomLayout(t, r, shape)
			var all []int
			for _, coord := range visitedCoords(shape) {
				all = append(all, indexIn(x, coord))
			}
			size := len(all)
			for _, c := range []struct {
				slice Slice
				want  []int
			}{
				{nil, all},
				{ss(0), all[:1]},
				{ss(size - 1), all[size-1:]},
				{S(2), all[2:3]},
				{makeRS(1, 4), all[1:4]},
				{makeRS(0, 6, 4), []int{all[0], all[4]}},
				{makeRS(3, size+5), all[3:]},
				{makeRS(2, 2), nil},
				{makeRS(1, 3, -1), []int{all[size-2], all[size-3]}},
			} {
				it := FlatIteratorFromDense(x)
				got, err := it.Slice(c.slice)
				require.NoError(t, err, "%v", c.slice)
				require.Equal(t, c.want, got, "%v", c.slice)
				require.True(t, it.Done(), "%v", c.slice)
			}
			for _, s := range []Slice{ss(size), makeRS(3, 1), makeRS(1, 4, 0), makeRS(-1, 2)} {
				_, err := FlatIteratorFromDense(x).Slice(s)
				require.Error(t, err, "%v", s)
			}
		}
	}
}

// Iterators can be started again, and turned around, before they are done.
func TestFlatIterator_restart(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, shape := range []Shape{{}, {5}, {1, 5}, {5, 1}, {3, 4}, {2, 1, 3}, {2, 3, 2, 2}} {
		for i := 0; i < 20; i++ {
			x := randomLayout(t, r, shape)
			var forward []int
			for _, coord := range visitedCoords(shape) {
				forward = append(forward, indexIn(x, coord))
			}
			backward := slices.Clone(forward)
			slices.Reverse(backward)

			it := FlatIteratorFromDense(x)
			check := func(want []int, how string) {
				t.Helper()
				var got []int
				for i, err := it.Next(); err == nil; i, err = it.Next() {
					got = append(got, i)
				}
				require.Equal(t, want, got, how)
				require.True(t, it.Done(), how)
			}
			check(forward, "new")
			it.Reset()
			it.Next()
			it.Reset()
			check(forward, "reset after one")
			it.Reset()
			it.Next()
			it.SetReverse()
			check(backward, "turned around")
			it.Reset()
			check(backward, "reset")
			it.SetForward()
			check(forward, "turned around again")
			it.Reset()
			var got []int
			for i := range it.Chan() {
				got = append(got, i)
			}
			require.Equal(t, forward, got, "channel")
		}
	}
}
