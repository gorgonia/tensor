package tensor

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

type incrOp struct {
	name string
	f    func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
	want func(x, y float64) float64
}

func incrBool(f func(x, y float64) bool) func(x, y float64) float64 {
	return func(x, y float64) float64 {
		if f(x, y) {
			return 1
		}
		return 0
	}
}

var incrCmpOps = []incrOp{
	{"Gt", Gt, incrBool(func(x, y float64) bool { return x > y })},
	{"Gte", Gte, incrBool(func(x, y float64) bool { return x >= y })},
	{"Lt", Lt, incrBool(func(x, y float64) bool { return x < y })},
	{"Lte", Lte, incrBool(func(x, y float64) bool { return x <= y })},
	{"ElEq", ElEq, incrBool(func(x, y float64) bool { return x == y })},
	{"ElNe", ElNe, incrBool(func(x, y float64) bool { return x != y })},
}

var incrMinMaxOps = []incrOp{
	{"MinBetween", MinBetween, func(x, y float64) float64 {
		if x < y {
			return x
		}
		return y
	}},
	{"MaxBetween", MaxBetween, func(x, y float64) float64 {
		if x > y {
			return x
		}
		return y
	}},
}

// incrTensor makes a tensor with elements between 0 and 3, whose elements are laid out in memory in one of several ways.
func incrTensor(layout string, shape Shape, seed int) (*Dense, []float64) {
	var T *Dense
	switch layout {
	case "rowMajor":
		T = New(WithShape(shape...), Of(Float64))
	case "colMajor":
		T = New(WithShape(shape...), Of(Float64), AsFortran(nil))
	case "view":
		larger, slices := make(Shape, len(shape)), make([]Slice, len(shape))
		for i, dim := range shape {
			larger[i], slices[i] = dim+2, makeRS(1, 1+dim)
		}
		view, err := New(WithShape(larger...), Of(Float64)).Slice(slices...)
		if err != nil {
			panic(err)
		}
		T = view.(*Dense)
	}
	data := make([]float64, shape.TotalSize())
	for i := range data {
		data[i] = float64((i*7 + seed) * (i + seed) % 4)
		if err := T.SetAt(data[i], incrCoord(shape, i)...); err != nil {
			panic(err)
		}
	}
	return T, data
}

func incrCoord(shape Shape, i int) []int {
	retVal := make([]int, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		retVal[axis] = i % shape[axis]
		i /= shape[axis]
	}
	return retVal
}

func checkIncr(T Tensor, shape Shape, want func(i int) interface{}) string {
	if !T.Shape().Eq(shape) {
		return fmt.Sprintf("want shape %v, got %v", shape, T.Shape())
	}
	for i := 0; i < shape.TotalSize(); i++ {
		if got, err := T.At(incrCoord(shape, i)...); err != nil || got != want(i) {
			return fmt.Sprintf("want %v at %v, got %v, %v", want(i), incrCoord(shape, i), got, err)
		}
	}
	return ""
}

// noPanic reports a panic as an error, so that the other cases are still tested.
func noPanic(f func() (Tensor, error)) (retVal Tensor, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
		}
	}()
	return f()
}

func TestWithIncr_cmpAndMinMax(t *testing.T) {
	layouts := []string{"rowMajor", "colMajor", "view"}
	check := func(op incrOp, opts ...FuncOpt) {
		for _, shape := range []Shape{{1}, {4}, {3, 4}, {2, 3, 2}} {
			for _, la := range layouts {
				for _, lb := range layouts {
					for _, li := range layouts[:2] { // no operation accepts a view with gaps here
						for _, operands := range []string{"VV", "VS", "SV"} {
							if shape.TotalSize() == 1 && (la == "view" || lb == "view") {
								continue // slicing one element makes a scalar
							}
							name := fmt.Sprintf("%v/%v/%v/%v,%v/incr %v", op.name, operands, shape, la, lb, li)
							A, dataA := incrTensor(la, shape, 1)
							B, dataB := incrTensor(lb, shape, 2)
							incr, dataIncr := incrTensor(li, shape, 3)
							var a, b interface{} = A, B
							x, y := func(i int) float64 { return dataA[i] }, func(i int) float64 { return dataB[i] }
							switch operands {
							case "VS":
								b, y = 2.0, func(int) float64 { return 2 }
							case "SV":
								a, x = 2.0, func(int) float64 { return 2 }
							}
							got, err := noPanic(func() (Tensor, error) { return op.f(a, b, append(opts, WithIncr(incr))...) })
							if err != nil {
								t.Errorf("%v: %v", name, err)
								continue
							}
							if got != Tensor(incr) {
								t.Errorf("%v: expected the tensor that was passed in", name)
							}
							if s := checkIncr(got, shape, func(i int) interface{} { return dataIncr[i] + op.want(x(i), y(i)) }); s != "" {
								t.Errorf("%v: %v", name, s)
							}
							if s := checkIncr(A, shape, func(i int) interface{} { return dataA[i] }); s != "" {
								t.Errorf("%v, a: %v", name, s)
							}
							if s := checkIncr(B, shape, func(i int) interface{} { return dataB[i] }); s != "" {
								t.Errorf("%v, b: %v", name, s)
							}
						}
					}
				}
			}
		}
	}
	for _, op := range incrMinMaxOps {
		check(op)
	}
	for _, op := range incrCmpOps {
		check(op, AsSameType())
		check(op) // the type of the tensor is enough
	}
}

// The operands can be the tensor that is incremented.
func TestWithIncr_operand(t *testing.T) {
	for _, first := range []bool{true, false} {
		incr, dataIncr := incrTensor("rowMajor", Shape{3, 4}, 1)
		other, dataOther := incrTensor("colMajor", Shape{3, 4}, 2)
		a, b := incr, other
		if !first {
			a, b = other, incr
		}
		got, err := MaxBetween(a, b, WithIncr(incr))
		if err != nil {
			t.Fatal(err)
		}
		want := func(i int) interface{} {
			if dataOther[i] > dataIncr[i] {
				return dataIncr[i] + dataOther[i]
			}
			return 2 * dataIncr[i]
		}
		if s := checkIncr(got, Shape{3, 4}, want); s != "" {
			t.Errorf("incr is the first operand: %v: %v", first, s)
		}
	}
}

// The result of a comparison can be written to a tensor of booleans, or of the type of the operands. Other types are errors.
func TestCmp_resultType(t *testing.T) {
	shape := Shape{2, 3}
	for _, op := range incrCmpOps {
		for _, operands := range []string{"VV", "VS", "SV"} {
			A, dataA := incrTensor("rowMajor", shape, 1)
			B, dataB := incrTensor("rowMajor", shape, 2)
			var a, b interface{} = A, B
			x, y := func(i int) float64 { return dataA[i] }, func(i int) float64 { return dataB[i] }
			switch operands {
			case "VS":
				b, y = 2.0, func(int) float64 { return 2 }
			case "SV":
				a, x = 2.0, func(int) float64 { return 2 }
			}

			for _, dt := range []Dtype{Bool, Int8, Float32, Int64, Float64} {
				for how, opt := range map[string]func(Tensor) FuncOpt{"incr": WithIncr, "reuse": WithReuse} {
					for extraName, extra := range map[string][]FuncOpt{"": nil, " unsafe": {UseUnsafe()}} {
						name := fmt.Sprintf("%v/%v/%v %v%v", op.name, operands, how, dt, extraName)
						dest := New(WithShape(shape...), Of(dt))
						valid := dt == Float64 || dt == Bool && how == "reuse"
						if !valid && dt == Bool {
							dest.Memset(true)
						} else if !valid {
							dest = New(WithShape(shape...), WithBacking(Range(dt, 1, 1+shape.TotalSize())))
						}
						before := dest.Clone().(*Dense)
						got, err := noPanic(func() (Tensor, error) { return op.f(a, b, append(extra, opt(dest))...) })
						if !valid {
							if err == nil || strings.HasPrefix(err.Error(), "panic") {
								t.Errorf("%v: expected an error, got %v", name, err)
							}
							if !reflect.DeepEqual(dest.Data(), before.Data()) {
								t.Errorf("%v: the tensor changed: %v", name, dest.Data())
							}
							continue
						}
						if err != nil {
							t.Errorf("%v: %v", name, err)
							continue
						}
						if got != Tensor(dest) {
							t.Errorf("%v: expected the tensor that was passed in", name)
						}
						if s := checkIncr(got, shape, func(i int) interface{} {
							if dt == Bool {
								return op.want(x(i), y(i)) == 1
							}
							return op.want(x(i), y(i))
						}); s != "" {
							t.Errorf("%v: %v", name, s)
						}
					}
				}
			}
		}
	}
}
