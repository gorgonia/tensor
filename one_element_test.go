package tensor

import (
	"fmt"
	"math"
	"testing"
)

// Operations on operands with one element must not change them, unless the result is written to them.
func TestOneElementOperands(t *testing.T) {
	type api func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
	ops := []struct {
		name string
		f    api
		want func(a, b float64) float64
	}{
		{"Add", Add, func(a, b float64) float64 { return a + b }},
		{"Sub", Sub, func(a, b float64) float64 { return a - b }},
		{"Mul", Mul, func(a, b float64) float64 { return a * b }},
		{"Div", Div, func(a, b float64) float64 { return a / b }},
		{"Pow", Pow, math.Pow},
		{"Mod", Mod, math.Mod},
	}
	shapes := []Shape{ScalarShape(), {1}, {1, 1}}
	engines := map[string]Engine{"StdEng": StdEng{}, "Float64Engine": Float64Engine{}}

	for engName, eng := range engines {
		makeT := func(shape Shape, v float64) *Dense {
			if shape.IsScalar() {
				return New(FromScalar(v), WithEngine(eng))
			}
			return New(WithShape(shape...), WithBacking([]float64{v}), WithEngine(eng))
		}
		read := func(T Tensor) float64 { return T.(*Dense).Float64s()[0] }

		// operand returns the operand for the API, and its tensor if it has one
		operand := func(shape Shape, v float64) (interface{}, *Dense) {
			if shape == nil {
				return v, nil
			}
			T := makeT(shape, v)
			return T, T
		}
		for _, op := range ops {
			for _, shapeA := range append([]Shape{nil}, shapes...) {
				for _, shapeB := range append([]Shape{nil}, shapes...) {
					if shapeA == nil && shapeB == nil {
						continue
					}
					if len(shapeA) > 0 && len(shapeB) > 0 && len(shapeA) != len(shapeB) {
						continue // these shapes are different, so they are not supported
					}
					for _, mode := range []string{"safe", "unsafe", "reuse", "reuseA", "reuseB", "incr"} {
						t.Run(fmt.Sprintf("%v/%v/%v,%v/%v", engName, op.name, shapeA, shapeB, mode), func(t *testing.T) {
							defer func() {
								if r := recover(); r != nil {
									t.Fatalf("panic: %v", r)
								}
							}()
							a, aT := operand(shapeA, 7)
							b, bT := operand(shapeB, 2)

							var opts []FuncOpt
							var dest *Dense
							want := op.want(7, 2)
							destShape := shapeA
							if shapeA == nil || shapeA.IsScalar() && shapeB != nil {
								destShape = shapeB
							}
							switch mode {
							case "unsafe":
								opts = append(opts, UseUnsafe())
							case "reuse":
								dest = makeT(destShape, 100)
								opts = append(opts, WithReuse(dest))
							case "reuseA", "reuseB":
								if dest = aT; mode == "reuseB" {
									dest = bT
								}
								if dest == nil {
									t.Skip("not a tensor")
								}
								opts = append(opts, WithReuse(dest))
							case "incr":
								dest = makeT(destShape, 100)
								want += 100
								opts = append(opts, WithIncr(dest))
							}

							ret, err := op.f(a, b, opts...)
							if err != nil {
								t.Fatal(err)
							}
							if got := read(ret); got != want {
								t.Errorf("want %v, got %v", want, got)
							}
							if dest != nil && read(dest) != want {
								t.Errorf("want %v in the tensor for the result, got %v", want, read(dest))
							}
							for _, operand := range []struct {
								name string
								T    *Dense
								v    float64
							}{{"a", aT, 7}, {"b", bT, 2}} {
								if operand.T == nil || operand.T == dest || mode == "unsafe" && ret == Tensor(operand.T) {
									continue
								}
								if got := read(operand.T); got != operand.v {
									t.Errorf("%v changed from %v to %v", operand.name, operand.v, got)
								}
							}
						})
					}
				}
			}
		}
	}
}

// The scalar can be an element of the tensor for the result, which is overwritten.
func TestScalarInResult(t *testing.T) {
	for _, mode := range []string{"unsafe", "reuse", "incr"} {
		for _, scalarOnLeft := range []bool{false, true} {
			t.Run(fmt.Sprintf("%v/scalarOnLeft=%v", mode, scalarOnLeft), func(t *testing.T) {
				a := New(WithShape(3), WithBacking([]float64{10, 20, 30}))
				dest := New(WithShape(3), WithBacking([]float64{1, 2, 3}))
				opt := WithReuse(dest)
				switch mode {
				case "unsafe":
					dest = a
					opt = UseUnsafe()
				case "incr":
					opt = WithIncr(dest)
				}
				scalar, err := dest.Slice(ss(1))
				if err != nil {
					t.Fatal(err)
				}
				v := scalar.ScalarValue().(float64)

				want := make([]float64, 3)
				for i, x := range []float64{10, 20, 30} {
					want[i] = x - v
					if scalarOnLeft {
						want[i] = v - x
					}
					if mode == "incr" {
						want[i] += float64(i + 1)
					}
				}
				var ret Tensor
				if scalarOnLeft {
					ret, err = Sub(scalar, a, opt)
				} else {
					ret, err = Sub(a, scalar, opt)
				}
				if err != nil {
					t.Fatal(err)
				}
				if fmt.Sprint(ret.Data()) != fmt.Sprint(want) || fmt.Sprint(dest.Data()) != fmt.Sprint(want) {
					t.Errorf("want %v, got %v, and %v in the tensor for the result", want, ret.Data(), dest.Data())
				}
			})
		}
	}
}
