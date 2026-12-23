package tensor

import (
	"fmt"
	"reflect"
	"testing"
)

// orderedAxes returns all the ordered lists of n different axes.
func orderedAxes(dims, n int) (retVal [][]int) {
	if n == 0 {
		return [][]int{{}}
	}
	for _, axes := range orderedAxes(dims, n-1) {
	next:
		for a := 0; a < dims; a++ {
			for _, x := range axes {
				if x == a {
					continue next
				}
			}
			retVal = append(retVal, append(append([]int(nil), axes...), a))
		}
	}
	return retVal
}

func tensorMulOperand(shape Shape, first int, opts ...ConsOpt) *Dense {
	T := New(append(opts, WithShape(shape...), Of(Float64))...)
	for i := 0; i < shape.TotalSize(); i++ {
		if err := T.SetAt(float64(first+i), tensorMulCoord(shape, i)...); err != nil {
			panic(err)
		}
	}
	return T
}

func tensorMulCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

// naiveTensorMul adds up the products of all the pairs of elements that have the same coordinates in the contracted axes.
func naiveTensorMul(a, b *Dense, axesA, axesB []int) (shape Shape, data []float64) {
	split := func(T *Dense, axes []int, i int) (contracted, free []int) {
		coord := tensorMulCoord(T.Shape(), i)
		for _, axis := range axes {
			contracted = append(contracted, coord[axis])
			coord[axis] = -1
		}
		for _, c := range coord {
			if c >= 0 {
				free = append(free, c)
			}
		}
		return contracted, free
	}
	freeShape := func(T *Dense, axes []int) (retVal Shape) {
	next:
		for i, dim := range T.Shape() {
			for _, axis := range axes {
				if i == axis {
					continue next
				}
			}
			retVal = append(retVal, dim)
		}
		return retVal
	}
	shape = append(freeShape(a, axesA), freeShape(b, axesB)...)
	data = make([]float64, ProdInts(shape))
	if len(shape) == 0 {
		shape, data = Shape{1}, make([]float64, 1)
	}
	for i := 0; i < a.Shape().TotalSize(); i++ {
		contractedA, freeA := split(a, axesA, i)
		x, _ := a.At(tensorMulCoord(a.Shape(), i)...)
		for j := 0; j < b.Shape().TotalSize(); j++ {
			contractedB, freeB := split(b, axesB, j)
			if !reflect.DeepEqual(contractedA, contractedB) {
				continue
			}
			y, _ := b.At(tensorMulCoord(b.Shape(), j)...)
			var at int
			for k, c := range append(freeA, freeB...) {
				at = at*shape[k] + c
			}
			data[at] += x.(float64) * y.(float64)
		}
	}
	return shape, data
}

func TestDense_TensorMul_axes(t *testing.T) {
	shapes := []Shape{{3}, {1}, {2, 3}, {3, 1}, {1, 3}, {3, 2, 2}, {1, 2, 3}, {2, 2, 2, 3}, {3, 1, 2, 2}}
	var tested int
	for _, shapeA := range shapes {
		for _, shapeB := range shapes {
			for _, opts := range [][]ConsOpt{nil, {AsFortran(nil)}} {
				a, b := tensorMulOperand(shapeA, 1, opts...), tensorMulOperand(shapeB, 5, opts...)
				for n := 0; n <= 3 && n <= len(shapeA) && n <= len(shapeB); n++ {
					for _, axesB := range orderedAxes(len(shapeB), n) {
					next:
						for _, axesA := range orderedAxes(len(shapeA), n) {
							for i := range axesA {
								if shapeA[axesA[i]] != shapeB[axesB[i]] || i > 0 && axesA[i] < axesA[i-1] {
									continue next
								}
							}
							tested++
							name := fmt.Sprintf("%v x %v, axes %v and %v, col major %v", shapeA, shapeB, axesA, axesB, opts != nil)
							shape, want := naiveTensorMul(a, b, axesA, axesB)

							// negative axes count from the end. There is space after them, which must not be used
							callerA, callerB := make([]int, n, 8), make([]int, n, 8)
							for i := range axesA {
								callerA[i], callerB[i] = axesA[i]-len(shapeA), axesB[i]
							}
							var got *Dense
							err := func() (err error) {
								defer func() {
									if r := recover(); r != nil {
										err = fmt.Errorf("panic: %v", r)
									}
								}()
								got, err = a.TensorMul(b, callerA, callerB)
								return err
							}()
							if err != nil {
								t.Errorf("%v: %v", name, err)
								continue
							}
							if !reflect.DeepEqual(got.Shape(), shape) {
								t.Errorf("%v: want shape %v, got %v", name, shape, got.Shape())
								continue
							}
							for i, x := range want {
								if y, err := got.At(tensorMulCoord(shape, i)...); err != nil || y != x {
									t.Errorf("%v: want %v at %v, got %v, %v", name, x, tensorMulCoord(shape, i), y, err)
									break
								}
							}
							for i := range axesA {
								if callerA[i] != axesA[i]-len(shapeA) || callerB[i] != axesB[i] {
									t.Errorf("%v: the axes of the caller changed", name)
								}
							}
							if s := callerB[:8]; ProdInts(s[n:]) != 0 || s[n] != 0 {
								t.Errorf("%v: the memory after the axes of the caller changed: %v", name, s)
							}
						}
					}
				}
			}
		}
	}
	t.Logf("tested %d contractions", tested)
}

func TestDense_TensorMul_invalid(t *testing.T) {
	a, b := New(WithShape(2, 3), Of(Float64)), New(WithShape(3, 2), Of(Float64))
	for _, axes := range [][2][]int{
		{{2}, {0}},
		{{1}, {2}},
		{{-3}, {0}},
		{{1}, {-3}},
		{{1}, {1}},
		{{1}, {0, 1}},
		{{1, 1}, {0, 0}},
		{{1, -1}, {0, 0}},
	} {
		if _, err := a.TensorMul(b, axes[0], axes[1]); err == nil {
			t.Errorf("expected an error for the axes %v and %v", axes[0], axes[1])
		}
	}
}
