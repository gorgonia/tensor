package tensor

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
)

// wideElem has a size that has no specialized loops
type wideElem struct{ a, b, c int64 }

var reflectTypeOfWideElem = reflect.TypeOf(wideElem{})

func TestTranspose_dataOrders(t *testing.T) {
	Register(Dtype{reflectTypeOfWideElem})
	types := []struct {
		dt  Dtype
		val func(i int) interface{}
	}{
		{Bool, func(i int) interface{} { return i%3 == 0 }},
		{Uint8, func(i int) interface{} { return uint8(i) }},
		{Int16, func(i int) interface{} { return int16(i) }},
		{Float32, func(i int) interface{} { return float32(i) }},
		{Float64, func(i int) interface{} { return float64(i) }},
		{Complex128, func(i int) interface{} { return complex(float64(i), -1) }},
		{String, func(i int) interface{} { return fmt.Sprint(i) }},
		{Dtype{reflectTypeOfWideElem}, func(i int) interface{} { return wideElem{int64(i), 1, 2} }},
	}
	shapes := []struct {
		shape Shape
		axes  [][]int
	}{
		{Shape{3, 2}, [][]int{nil}},
		{Shape{4, 4}, [][]int{nil}},
		{Shape{5, 1}, [][]int{nil}},
		{Shape{40, 37}, [][]int{nil}}, // more than one tile
		{Shape{2, 3, 4}, [][]int{nil, {0, 2, 1}, {1, 0, 2}, {2, 0, 1}, {1, 2, 0}}},
		{Shape{2, 3, 1, 4}, [][]int{nil, {3, 1, 0, 2}, {0, 2, 3, 1}}},
	}
	for _, typ := range types {
		for _, s := range shapes {
			for _, axes := range s.axes {
				for name, order := range map[string]ConsOpt{"rowMajor": nil, "colMajor": AsFortran(nil)} {
					t.Run(fmt.Sprintf("%v/%v/%v/%v", typ.dt, s.shape, axes, name), func(t *testing.T) {
						opts := []ConsOpt{WithShape(s.shape...), Of(typ.dt)}
						if order != nil {
							opts = append(opts, order)
						}
						orig := New(opts...)
						coords := make([][]int, s.shape.TotalSize())
						// also keeps the strings alive, because the garbage collector does not see those in a tensor
						vals := make([]interface{}, len(coords))
						for i := range coords {
							var err error
							if coords[i], err = Itol(i, s.shape, s.shape.CalcStrides()); err != nil {
								t.Fatal(err)
							}
							vals[i] = typ.val(i)
							if err = orig.SetAt(vals[i], coords[i]...); err != nil {
								t.Fatal(err)
							}
						}

						got, err := Transpose(orig, axes...)
						if err != nil {
							t.Fatal(err)
						}
						assert.Equal(t, orig.DataOrder().IsColMajor(), got.DataOrder().IsColMajor())
						for i, coord := range coords {
							moved := make([]int, len(coord))
							for j := range moved {
								axis := len(coord) - 1 - j
								if axes != nil {
									axis = axes[j]
								}
								moved[j] = coord[axis]
							}
							v, err := got.At(moved...)
							if err != nil {
								t.Fatal(err)
							}
							if v != vals[i] {
								t.Fatalf("want %v at %v, got %v", vals[i], moved, v)
							}
						}
					})
				}
			}
		}
	}
}

func TestContract_dataOrders(t *testing.T) {
	build := func(shape Shape, opts ...ConsOpt) *Dense {
		retVal := New(append([]ConsOpt{WithShape(shape...), Of(Float64)}, opts...)...)
		for i := 0; i < shape.TotalSize(); i++ {
			coord, _ := Itol(i, shape, shape.CalcStrides())
			if err := retVal.SetAt(float64(i+1), coord...); err != nil {
				t.Fatal(err)
			}
		}
		return retVal
	}
	contract := func(opts ...ConsOpt) *Dense {
		retVal, err := build(Shape{2, 3, 4}, opts...).TensorMul(build(Shape{4, 3, 5}, opts...), []int{1, 2}, []int{1, 0})
		if err != nil {
			t.Fatal(err)
		}
		return retVal
	}
	rowMajor, colMajor := contract(), contract(AsFortran(nil))
	for i := 0; i < 2; i++ {
		for j := 0; j < 5; j++ {
			var want float64
			for k := 0; k < 3; k++ {
				for l := 0; l < 4; l++ {
					want += float64(i*12+k*4+l+1) * float64(l*15+k*5+j+1)
				}
			}
			for name, T := range map[string]*Dense{"rowMajor": rowMajor, "colMajor": colMajor} {
				got, err := T.At(i, j)
				if err != nil {
					t.Fatal(err)
				}
				assert.Equal(t, want, got, "%v at %d, %d", name, i, j)
			}
		}
	}
}
