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

// Slicing two axes with a step has to select the same elements for all the layouts.
func TestSlice_stepLayouts(t *testing.T) {
	fill := func(t *testing.T, T *Dense) *Dense {
		shape := T.Shape()
		for i := 0; i < shape.TotalSize(); i++ {
			coord, err := Itol(i, shape, shape.CalcStrides())
			if err != nil {
				t.Fatal(err)
			}
			if err = T.SetAt(float64(i), coord...); err != nil {
				t.Fatal(err)
			}
		}
		return T
	}
	layouts := map[string]func(t *testing.T, shape Shape) *Dense{
		"rowMajor": func(t *testing.T, shape Shape) *Dense { return New(WithShape(shape...), Of(Float64)) },
		"colMajor": func(t *testing.T, shape Shape) *Dense {
			return New(WithShape(shape...), Of(Float64), AsFortran(nil))
		},
		"transposed": func(t *testing.T, shape Shape) *Dense {
			reversed := make(Shape, len(shape))
			for i := range shape {
				reversed[i] = shape[len(shape)-1-i]
			}
			T := New(WithShape(reversed...), Of(Float64))
			if err := T.T(); err != nil {
				t.Fatal(err)
			}
			return T
		},
		"view": func(t *testing.T, shape Shape) *Dense {
			larger := make(Shape, len(shape))
			slices := make([]Slice, len(shape))
			for i := range shape {
				larger[i] = shape[i] + 2
				slices[i] = makeRS(1, shape[i]+1)
			}
			T, err := New(WithShape(larger...), Of(Float64)).Slice(slices...)
			if err != nil {
				t.Fatal(err)
			}
			return T.(*Dense)
		},
	}
	for _, shape := range []Shape{{5, 4}, {4, 5, 3}} {
		for name, makeT := range layouts {
			t.Run(fmt.Sprintf("%v/%v", shape, name), func(t *testing.T) {
				T := fill(t, makeT(t, shape))
				var slices []Slice // all the slices with at least two elements
				for start := 0; start < 4; start++ {
					for end := start + 2; end <= 4; end++ {
						for step := 1; step < end-start; step++ {
							slices = append(slices, makeRS(start, end, step))
						}
					}
				}
				selected := func(s Slice, i int) bool {
					return i >= s.Start() && i < s.End() && (i-s.Start())%s.Step() == 0
				}
				for _, s0 := range slices {
					for _, s1 := range slices {
						var want []float64
						for i := 0; i < shape.TotalSize(); i++ {
							coord, err := Itol(i, shape, shape.CalcStrides())
							if err != nil {
								t.Fatal(err)
							}
							if selected(s0, coord[0]) && selected(s1, coord[1]) {
								want = append(want, float64(i))
							}
						}
						view, err := T.Slice(s0, s1)
						if err != nil {
							t.Fatal(err)
						}
						var got []float64
						it := view.Iterator()
						for i, err := it.Next(); err == nil; i, err = it.Next() {
							got = append(got, view.(*Dense).Get(i).(float64))
						}
						assert.Equal(t, want, got, "slices %v and %v", s0, s1)
					}
				}
			})
		}
	}
}
