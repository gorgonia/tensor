package tensor

import (
	"fmt"
	"testing"
)

// reuseLayouts create tensors of shape (2, 3) with the same elements, but with different layouts.
var reuseLayouts = []struct {
	name string
	make func(vals []float64) *Dense
}{
	{"rowMajor", func(vals []float64) *Dense {
		return New(WithShape(2, 3), WithBacking(append([]float64(nil), vals...)))
	}},
	{"colMajor", func(vals []float64) *Dense {
		return fillByCoord(New(WithShape(2, 3), Of(Float64), AsFortran(nil)), vals)
	}},
	{"view", func(vals []float64) *Dense {
		view, err := New(WithShape(4, 5), Of(Float64)).Slice(makeRS(1, 3), makeRS(1, 4))
		if err != nil {
			panic(err)
		}
		return fillByCoord(view.(*Dense), vals)
	}},
	{"transposed", func(vals []float64) *Dense {
		t := New(WithShape(3, 2), Of(Float64))
		if err := t.T(); err != nil {
			panic(err)
		}
		return fillByCoord(t, vals)
	}},
}

func fillByCoord(t *Dense, vals []float64) *Dense {
	for i, v := range vals {
		if err := t.SetAt(v, i/3, i%3); err != nil {
			panic(err)
		}
	}
	return t
}

func readByCoord(t *Dense) []float64 {
	retVal := make([]float64, 6)
	for i := range retVal {
		v, err := t.At(i/3, i%3)
		if err != nil {
			panic(err)
		}
		retVal[i] = v.(float64)
	}
	return retVal
}

func boolToFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// TestReuse_operandLayouts checks binary operations for every combination of the layouts of the operands and reuse,
// including when reuse is one of the operands. The elements are compared by coordinate, not by their position in memory.
func TestReuse_operandLayouts(t *testing.T) {
	same := func(f func(a, b interface{}, opts ...FuncOpt) (Tensor, error)) func(a, b *Dense, opts ...FuncOpt) (Tensor, error) {
		return func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(a, b, append(opts, AsSameType())...) }
	}
	arith := func(f func(a, b interface{}, opts ...FuncOpt) (Tensor, error)) func(a, b *Dense, opts ...FuncOpt) (Tensor, error) {
		return func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(a, b, opts...) }
	}
	ops := []struct {
		name string
		do   func(a, b *Dense, opts ...FuncOpt) (Tensor, error)
		want func(a, b float64) float64
	}{
		{"Add", arith(Add), func(a, b float64) float64 { return a + b }},
		{"Sub", arith(Sub), func(a, b float64) float64 { return a - b }},
		{"Mul", arith(Mul), func(a, b float64) float64 { return a * b }},
		{"Div", arith(Div), func(a, b float64) float64 { return a / b }},
		{"Gt", same(Gt), func(a, b float64) float64 { return boolToFloat(a > b) }},
		{"Lte", same(Lte), func(a, b float64) float64 { return boolToFloat(a <= b) }},
		{"MinBetween", arith(MinBetween), func(a, b float64) float64 {
			if a < b {
				return a
			}
			return b
		}},
		{"MaxBetween", arith(MaxBetween), func(a, b float64) float64 {
			if a > b {
				return a
			}
			return b
		}},
	}
	as := []float64{10, 2, 30, 4, 50, 6}
	bs := []float64{1, 20, 3, 40, 5, 60}
	engines := []struct {
		name string
		e    Engine
	}{{"StdEng", StdEng{}}, {"Float64Engine", Float64Engine{}}}

	for _, eng := range engines {
		for _, op := range ops {
			want := make([]float64, 6)
			for i := range want {
				want[i] = op.want(as[i], bs[i])
			}
			for _, la := range reuseLayouts {
				for _, lb := range reuseLayouts {
					check := func(kind string, reuse func(a, b *Dense) *Dense) {
						name := fmt.Sprintf("%v/%v/%v-%v/%v", eng.name, op.name, la.name, lb.name, kind)
						t.Run(name, func(t *testing.T) {
							a, b := la.make(as), lb.make(bs)
							WithEngine(eng.e)(a)
							WithEngine(eng.e)(b)
							r := reuse(a, b)
							ret, err := op.do(a, b, WithReuse(r))
							if err != nil {
								t.Fatal(err)
							}
							if ret != Tensor(r) {
								t.Fatal("expected reuse to be returned")
							}
							if got := readByCoord(ret.(*Dense)); fmt.Sprint(got) != fmt.Sprint(want) {
								t.Errorf("want %v, got %v", want, got)
							}
							if r != a && fmt.Sprint(readByCoord(a)) != fmt.Sprint(as) {
								t.Error("a was changed")
							}
							if r != b && fmt.Sprint(readByCoord(b)) != fmt.Sprint(bs) {
								t.Error("b was changed")
							}
						})
					}
					// views cannot be reused, because they span more memory than their elements
					if la.name != "view" {
						check("reuseA", func(a, b *Dense) *Dense { return a })
					}
					if lb.name != "view" {
						check("reuseB", func(a, b *Dense) *Dense { return b })
					}
					for _, lr := range reuseLayouts {
						if lr.name == "view" {
							continue
						}
						check("reuse_"+lr.name, func(a, b *Dense) *Dense { return lr.make(make([]float64, 6)) })
					}
				}
			}
		}
	}
}
