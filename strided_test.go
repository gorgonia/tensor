package tensor

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

var stridedTestTypes = []Dtype{Uint8, Int16, Float32, Float64, Complex128, String}

func stridedTestDense(dt Dtype, shape Shape, o ConsOpt) *Dense {
	opts := []ConsOpt{WithShape(shape...)}
	if dt == String {
		backing := make([]string, shape.TotalSize())
		for i := range backing {
			backing[i] = string(rune('a' + i))
		}
		opts = append(opts, WithBacking(backing))
	} else {
		opts = append(opts, WithBacking(Range(dt, 0, shape.TotalSize())))
	}
	if o != nil {
		opts = append(opts, o)
	}
	return New(opts...)
}

// iterated returns the elements of t in iteration order, using nothing but the iterator
func iterated(t *Dense) []interface{} {
	var retVal []interface{}
	it := newFlatIterator(t.Info())
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		retVal = append(retVal, t.Get(i))
	}
	return retVal
}

func randomShape(r *rand.Rand) Shape {
	shape := make(Shape, 2+r.Intn(3))
	max := []int{40, 20, 6}[len(shape)-2]
	for i := range shape {
		shape[i] = 1 + r.Intn(max)
	}
	return shape
}

func TestTranspose_mask(t *testing.T) {
	T := New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6), []bool{false, true, false, false, false, true}))
	if err := T.T(); err != nil {
		t.Fatal(err)
	}
	if err := T.Transpose(); err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []float64{0, 3, 1, 4, 2, 5}, T.Data())
	assert.Equal(t, []bool{false, false, true, false, false, true}, T.Mask())
}

func TestTranspose_matchesIterator(t *testing.T) {
	r := rand.New(rand.NewSource(1337))
	for i := 0; i < 1000; i++ {
		shape := randomShape(r)
		axes := r.Perm(len(shape))
		dt := stridedTestTypes[i%len(stridedTestTypes)]

		T := stridedTestDense(dt, shape, nil)
		if err := T.T(axes...); err != nil {
			if _, ok := err.(NoOpError); ok {
				continue
			}
			t.Fatal(err)
		}
		expected := iterated(T)
		if err := T.Transpose(); err != nil {
			t.Fatal(err)
		}
		if !assert.Equal(t, expected, iterated(T), "%v %v axes %v", dt, shape, axes) {
			return
		}
	}
}

func TestMaterialize_matchesIterator(t *testing.T) {
	r := rand.New(rand.NewSource(1337))
	for i := 0; i < 1000; i++ {
		shape := randomShape(r)
		dt := stridedTestTypes[i%len(stridedTestTypes)]
		var o ConsOpt
		if r.Intn(4) == 0 && !shape.IsVector() { // col-major vectors have only one stride, and cannot be sliced
			o = AsFortran(nil)
		}
		T := stridedTestDense(dt, shape, o)

		slices := make([]Slice, len(shape))
		for j, size := range shape {
			if r.Intn(2) == 0 {
				start := r.Intn(size)
				slices[j] = makeRS(start, start+1+r.Intn(size-start), 1+r.Intn(2))
			}
		}
		view, err := T.Slice(slices...)
		if err != nil {
			t.Fatal(err)
		}
		V := view.(*Dense)
		if V.IsScalar() {
			continue
		}
		if !assert.Equal(t, iterated(V), iterated(V.Materialize().(*Dense)), "%v %v slices %v", dt, shape, slices) {
			return
		}
	}
}

// The other tests also pass if everything is copied with the iterators, only slower. The strided loops do not advance
// the iterators, which shows that they were used.
func TestCopy_usesStridedLoops(t *testing.T) {
	for _, dt := range []Dtype{Uint8, Int16, Float32, Float64, Complex128} {
		for _, o := range []ConsOpt{nil, AsFortran(nil)} { // the last axis is only contiguous without AsFortran
			T := stridedTestDense(dt, Shape{7, 9}, o)
			view, err := T.Slice(makeRS(1, 6), makeRS(2, 8))
			if err != nil {
				t.Fatal(err)
			}
			src := view.(*Dense)
			dst := New(Of(dt), WithShape(5, 6))
			diter, siter := newFlatIterator(dst.Info()), newFlatIterator(src.Info())

			copied, err := copyDenseIter(dst, src, diter, siter)
			if err != nil {
				t.Fatal(err)
			}
			assert.Equal(t, 30, copied, "%v", dt)
			assert.Equal(t, iterated(src), iterated(dst), "%v", dt)
			assert.False(t, diter.Done() || siter.Done(), "%v was copied with the iterators", dt)
		}
	}
}

// Copying between overlapping views has to keep copying element by element.
func TestCopy_overlapping(t *testing.T) {
	T := New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	dst, err := T.Slice(nil, makeRS(1, 4))
	if err != nil {
		t.Fatal(err)
	}
	src, err := T.Slice(nil, makeRS(0, 3))
	if err != nil {
		t.Fatal(err)
	}
	if err = Copy(dst, src); err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []float64{0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8}, T.Data())
}
