package tensor

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestShape_CalcStridesColMajor(t *testing.T) {
	assert := assert.New(t)
	assert.Nil(Shape{}.CalcStridesColMajor())
	assert.Equal([]int{1}, Shape{5}.CalcStridesColMajor())
	assert.Equal([]int{1, 5}, Shape{5, 1}.CalcStridesColMajor())
	assert.Equal([]int{1, 1}, Shape{1, 5}.CalcStridesColMajor())
	assert.Equal([]int{1, 1}, Shape{1, 1}.CalcStridesColMajor())
	assert.Equal([]int{1, 2}, Shape{2, 3}.CalcStridesColMajor())
	assert.Equal([]int{1, 2, 6}, Shape{2, 3, 4}.CalcStridesColMajor())
}

// Slicing, transposing and iterating have to give the same results for both data orders.
func TestVectorLayouts(t *testing.T) {
	makeWith := func(shape Shape, opts ...ConsOpt) *Dense {
		retVal := New(append([]ConsOpt{WithShape(shape...), Of(Float64)}, opts...)...)
		for i := 0; i < shape.TotalSize(); i++ {
			coord, err := Itol(i, shape, shape.CalcStrides())
			if err != nil {
				t.Fatal(err)
			}
			if err = retVal.SetAt(float64(i+1), coord...); err != nil {
				t.Fatal(err)
			}
		}
		return retVal
	}
	describe := func(T Tensor) string {
		if T.Shape().IsScalar() {
			return fmt.Sprintf("scalar %v", T.ScalarValue())
		}
		read := func(T Tensor) (retVal []interface{}) {
			it := T.Iterator()
			for i, err := it.Next(); err == nil; i, err = it.Next() {
				retVal = append(retVal, T.(*Dense).Get(i))
			}
			return retVal
		}
		return fmt.Sprintf("%v %v, materialized %v", T.Shape(), read(T), read(T.(View).Materialize()))
	}

	for _, shape := range []Shape{{5}, {5, 1}, {1, 5}, {1, 1}, {1}, {5, 1, 1}, {1, 5, 1}, {3, 2}} {
		rowMajor, colMajor := makeWith(shape), makeWith(shape, AsFortran(nil))
		if !assert.Len(t, colMajor.Strides(), len(shape), "%v", shape) {
			continue
		}
		assert.Equal(t, describe(rowMajor), describe(colMajor), "%v", shape)

		for axis := range shape {
			n := shape[axis]
			for _, sl := range []Slice{makeRS(0, 1), makeRS(0, n), makeRS(n/2, n), makeRS(0, n, 2), ss(n - 1)} {
				slices := make([]Slice, axis+1)
				slices[axis] = sl
				want, err := rowMajor.Slice(slices...)
				if err != nil {
					t.Fatal(err)
				}
				got, err := colMajor.Slice(slices...)
				if err != nil {
					t.Fatal(err)
				}
				assert.Equal(t, describe(want), describe(got), "shape %v, axis %d, slice %d:%d:%d", shape, axis, sl.Start(), sl.End(), sl.Step())
			}
		}

		want, err := Transpose(rowMajor)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Transpose(colMajor)
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, describe(want), describe(got), "transpose of %v", shape)
	}
}

// C and F describe the memory, like the flags of numpy. The data order of a tensor stays the same until its elements are moved.
func TestAP_contiguous(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, shape := range []Shape{{}, {1}, {5}, {1, 5}, {5, 1}, {3, 4}, {4, 1, 3}, {2, 3, 4}, {0, 3}} {
		for i := 0; i < 60; i++ {
			x := randomLayout(t, r, shape)
			c, f := true, true
			coords := visitedCoords(shape)
			for i, coord := range coords {
				index := indexIn(x, coord)
				c = c && index == i
				colMajor, size := 0, 1
				for axis, at := range coord {
					colMajor += at * size
					size *= shape[axis]
				}
				f = f && index == colMajor
			}
			assert.Equal(t, c, x.C(), "%v, strides %v", x.Shape(), x.Strides())
			assert.Equal(t, f, x.F(), "%v, strides %v", x.Shape(), x.Strides())
		}
	}
}
