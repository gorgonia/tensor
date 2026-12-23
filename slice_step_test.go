package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// A slice with a step has to contain the last element that the step reaches, on every axis.
func TestSlice_step(t *testing.T) {
	for _, shape := range []Shape{{7}, {7, 1}, {1, 7}, {7, 2}, {2, 7}, {7, 2, 3}, {2, 7, 3}, {2, 3, 7}} {
		T := New(WithShape(shape...), WithBacking(Range(Float64, 0, shape.TotalSize())))
		for axis, size := range shape {
			if size != 7 {
				continue
			}
			for start := 0; start < size; start++ {
				for end := start + 1; end <= size; end++ {
					for step := 1; step <= size; step++ {
						name := fmt.Sprintf("%v, axis %d, [%d:%d:%d]", shape, axis, start, end, step)
						var picked []int
						for i := start; i < end; i += step {
							picked = append(picked, i)
						}

						slices := make([]Slice, axis+1)
						slices[axis] = makeRS(start, end, step)
						got, err := T.Slice(slices...)
						if err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						shapeS, err := shape.S(slices...)
						if err != nil {
							t.Fatalf("%v: %v", name, err)
						}
						if !got.Shape().IsScalar() { // Shape.S returns (1) for some of the slices that are scalars
							assert.True(t, shapeS.Eq(got.Shape()), "%v: Shape.S returned %v, and Slice %v", name, shapeS, got.Shape())
						}

						// the expected elements, in row major order
						var want []float64
						for i := 0; i < shape.TotalSize(); i++ {
							coord, err := Itol(i, shape, shape.CalcStrides())
							if err != nil {
								t.Fatal(err)
							}
							for _, p := range picked {
								if coord[axis] == p {
									want = append(want, float64(i))
								}
							}
						}
						if !assert.Equal(t, len(want), got.Shape().TotalSize(), name) {
							continue
						}
						if got.Shape().IsScalar() {
							assert.Equal(t, want[0], got.ScalarValue(), name)
							continue
						}
						assert.Equal(t, want, got.Materialize().Data(), name)
					}
				}
			}
		}
	}
}
