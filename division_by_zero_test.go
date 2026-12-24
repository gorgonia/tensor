package tensor

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

// Dividing integers by zero is an error, no matter where the result is written to and what the layouts are.
func TestIntegerDivisionByZero(t *testing.T) {
	shape := Shape{3, 4}
	number := func(dt Dtype, x int) interface{} { return reflect.ValueOf(x).Convert(dt.Type).Interface() }
	layouts := map[string]func(dt Dtype, f func(i int) int) *Dense{}
	for name, newTensor := range map[string]func(dt Dtype) (*Dense, error){
		"row major": func(dt Dtype) (*Dense, error) { return New(WithShape(shape...), Of(dt)), nil },
		"col major": func(dt Dtype) (*Dense, error) { return New(WithShape(shape...), Of(dt), AsFortran(nil)), nil },
		"transposed": func(dt Dtype) (*Dense, error) {
			T := New(WithShape(shape[1], shape[0]), Of(dt))
			return T, T.T()
		},
		"slice": func(dt Dtype) (*Dense, error) {
			view, err := New(WithShape(shape[0]+2, shape[1]+2), Of(dt)).Slice(makeRS(1, 1+shape[0]), makeRS(1, 1+shape[1]))
			if err != nil {
				return nil, err
			}
			return view.(*Dense), nil
		},
	} {
		newTensor := newTensor
		layouts[name] = func(dt Dtype, f func(i int) int) *Dense {
			T, err := newTensor(dt)
			if err != nil {
				t.Fatal(err)
			}
			for i := 0; i < shape.TotalSize(); i++ {
				if err = T.SetAt(number(dt, f(i)), i/shape[1], i%shape[1]); err != nil {
					t.Fatal(err)
				}
			}
			return T
		}
	}
	at := func(T Tensor, i int) interface{} {
		x, err := T.At(i/shape[1], i%shape[1])
		if err != nil {
			t.Fatal(err)
		}
		return x
	}

	ops := map[string]struct {
		op  func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
		int func(a, b int) int
	}{
		"Div": {Div, func(a, b int) int { return a / b }},
		"Mod": {Mod, func(a, b int) int { return a % b }},
	}
	dividend := func(i int) int { return i*7%11 + 20 }
	for _, dt := range []Dtype{Int, Int8, Int16, Int32, Int64, Uint, Uint8, Uint16, Uint32, Uint64} {
		for name, op := range ops {
			for layoutA, newA := range layouts {
				for layoutB, newB := range layouts {
					for _, how := range []string{"new", "reuse", "incr", "unsafe", "reuse a", "reuse b"} {
						for _, operands := range []string{"tensors", "scalar divisor", "scalar dividend"} {
							for _, zeros := range []bool{false, true} {
								id := fmt.Sprintf("%v %v %v, %v and %v, %v, zeros=%v", name, dt, operands, layoutA, layoutB, how, zeros)
								divisor := func(i int) int {
									if zeros && (i%5 == 1 || operands == "scalar divisor") {
										return 0
									}
									if operands == "scalar divisor" {
										return 3
									}
									return i%4 + 1
								}
								a, b := newA(dt, dividend), newB(dt, divisor)
								dest := newA(dt, func(i int) int { return i + 1 })
								var opts []FuncOpt
								switch how {
								case "reuse":
									opts = append(opts, WithReuse(dest))
								case "incr":
									opts = append(opts, WithIncr(dest))
								case "unsafe":
									opts = append(opts, UseUnsafe())
								case "reuse a":
									opts = append(opts, WithReuse(a))
								case "reuse b":
									opts = append(opts, WithReuse(b))
								}
								var x, y interface{} = a, b
								switch operands {
								case "scalar divisor":
									y = number(dt, divisor(0))
								case "scalar dividend":
									x = number(dt, 20)
								}
								if layoutA == "slice" && (how == "reuse" || how == "reuse a") || layoutB == "slice" && how == "reuse b" || layoutA == "slice" && how == "incr" {
									continue // slices with gaps cannot be reused yet
								}

								got, err := op.op(x, y, opts...)
								if zeros {
									if err == nil {
										t.Errorf("%v: expected an error", id)
									}
								} else if err != nil {
									t.Errorf("%v: %v", id, err)
									continue
								}
								if how == "incr" {
									got = dest
								}
								if zeros && how != "incr" {
									continue
								}
								for i := 0; i < shape.TotalSize(); i++ {
									want := 0
									if divisor(i) != 0 {
										want = op.int(dividend(i), divisor(i))
										if operands == "scalar dividend" {
											want = op.int(20, divisor(i))
										}
									}
									if how == "incr" { // nothing is added if the divisor is zero
										want += i + 1
									}
									if x := at(got, i); x != number(dt, want) {
										t.Errorf("%v: want %v at %d, got %v", id, want, i, x)
										break
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

func TestDivisionByZero_oneElement(t *testing.T) {
	for name, op := range map[string]func(a, b interface{}, opts ...FuncOpt) (Tensor, error){"Div": Div, "Mod": Mod} {
		for _, shape := range []Shape{ScalarShape(), {1}, {1, 1}} {
			newT := func(x int) *Dense {
				if shape.IsScalar() {
					return New(FromScalar(x))
				}
				return New(WithShape(shape...), WithBacking([]int{x}))
			}
			for how, opt := range map[string]FuncOpt{"reuse": WithReuse(newT(5)), "incr": WithIncr(newT(5)), "unsafe": UseUnsafe(), "new": nil} {
				var opts []FuncOpt
				if opt != nil {
					opts = append(opts, opt)
				}
				if _, err := op(newT(7), newT(0), opts...); err == nil {
					t.Errorf("%v of tensors with shape %v, %v: expected an error", name, shape, how)
				}
				if _, err := op(newT(7), 0, opts...); err == nil {
					t.Errorf("%v of a tensor with shape %v and a scalar, %v: expected an error", name, shape, how)
				}
			}
		}
	}
}

// Floating point numbers can represent the result, so it is not an error.
func TestDivisionByZero_floats(t *testing.T) {
	a := New(WithBacking([]float64{1, 6}))
	b := New(WithBacking([]float64{0, 2}))
	for how, opts := range map[string][]FuncOpt{"new": nil, "reuse": {WithReuse(New(WithShape(2), Of(Float64)))}, "incr": {WithIncr(New(WithShape(2), Of(Float64)))}} {
		got, err := Div(a, b, opts...)
		if err != nil {
			t.Errorf("%v: %v", how, err)
			continue
		}
		x := got.Data().([]float64)
		if !math.IsInf(x[0], 1) || x[1] != 3 {
			t.Errorf("%v: got %v", how, x)
		}
	}
}

// Masked elements are not divided, so a zero among them is not an error.
// Dividing by a zero is not an error if the element is masked in any of the operands, whatever their layouts are.
func TestDivisionByZero_masked(t *testing.T) {
	ints := func(colMajor bool, vals ...int) *Dense {
		if colMajor {
			return New(WithShape(2, 2), AsFortran(vals))
		}
		return New(WithShape(2, 2), WithBacking(vals))
	}
	ops := map[string]func(a, b interface{}, opts ...FuncOpt) (Tensor, error){"Div": Div, "Mod": Mod}
	wants := map[string][]int{"Div": {3, 0, 1, 0}, "Mod": {1, 0, 4, 0}} // the elements that are not masked
	for i := 0; i < 1<<4; i++ {
		aCol, bCol, rCol, maskA := i&1 != 0, i&2 != 0, i&4 != 0, i&8 != 0
		for name, op := range ops {
			for _, how := range []string{"new", "reuse", "incr", "unsafe", "reuse a", "reuse b"} {
				for _, unmaskedZero := range []bool{false, true} {
					a, b, r := ints(aCol, 7, 8, 9, 10), ints(bCol, 2, 0, 5, 0), ints(rCol, 0, 0, 0, 0)
					masked := b
					if maskA {
						masked = a
					}
					masked.ResetMask(false)
					for _, coord := range [][]int{{0, 1}, {1, 1}} {
						if unmaskedZero && coord[0] == 1 {
							continue
						}
						if err := masked.SetMaskAt(true, coord...); err != nil {
							t.Fatal(err)
						}
					}
					opts := map[string][]FuncOpt{"new": nil, "reuse": {WithReuse(r)}, "incr": {WithIncr(r)}, "unsafe": {UseUnsafe()},
						"reuse a": {WithReuse(a)}, "reuse b": {WithReuse(b)}}[how]
					desc := fmt.Sprintf("%v, %v, col-major a=%v b=%v result=%v, mask of a=%v, unmasked zero=%v", name, how, aCol, bCol, rCol, maskA, unmaskedZero)
					got, err := op(a, b, opts...)
					if unmaskedZero {
						if err == nil {
							t.Errorf("%v: expected an error", desc)
						}
						continue
					}
					if err != nil {
						t.Errorf("%v: %v", desc, err)
						continue
					}
					for k, want := range wants[name] {
						if k%2 == 1 {
							continue
						}
						if x, err := got.(*Dense).At(k/2, 0); err != nil || x != want {
							t.Errorf("%v: want %v, got %v (%v)", desc, want, x, err)
						}
					}
				}
			}
		}
	}

	// divisors that are not in memory in the order of their elements
	divisors := map[string]func() (Tensor, error){
		"transposed": func() (Tensor, error) {
			T := New(WithShape(3, 2), WithBacking([]int{2, 4, 0, 0, 5, 3}))
			return T, T.T()
		},
		"slice": func() (Tensor, error) {
			return New(WithShape(2, 5), WithBacking([]int{2, 0, 0, 0, 5, 4, 0, 0, 0, 3})).Slice(nil, makeRS(0, 5, 2))
		},
		"slice of a transposed tensor": func() (Tensor, error) {
			T := New(WithShape(3, 3), WithBacking([]int{2, 0, 4, 0, 0, 0, 5, 0, 3}))
			if err := T.T(); err != nil {
				return nil, err
			}
			return T.Slice(makeRS(0, 3, 2))
		},
	}
	for layout, divisor := range divisors { // all of them are [2 0 5; 4 0 3]
		for name, op := range ops {
			for _, col := range []int{0, 1} { // the zeros are in column 1
				a := New(WithShape(2, 3), WithBacking([]int{7, 8, 9, 10, 11, 12}))
				a.ResetMask(false)
				for row := 0; row < 2; row++ {
					if err := a.SetMaskAt(true, row, col); err != nil {
						t.Fatal(err)
					}
				}
				b, err := divisor()
				if err != nil {
					t.Fatal(err)
				}
				if _, err = op(a, b, WithReuse(New(WithShape(2, 3), Of(Int)))); (err == nil) != (col == 1) {
					t.Errorf("%v by a divisor that is a %v, with column %d masked: %v", name, layout, col, err)
				}
			}
		}
	}

	// scalars
	for name, op := range ops {
		if _, err := op(New(WithBacking([]int{1, 2}, []bool{true, true})), 0); err != nil {
			t.Errorf("%v of masked elements by a scalar: %v", name, err)
		}
		if _, err := op(New(WithBacking([]int{1, 2}, []bool{true, false})), 0); err == nil {
			t.Errorf("%v by a scalar: expected an error", name)
		}
		if _, err := op(7, New(WithBacking([]int{0, 2}, []bool{true, false})), WithReuse(New(WithShape(2), Of(Int)))); err != nil {
			t.Errorf("%v of a scalar by masked zeros: %v", name, err)
		}
	}
}
