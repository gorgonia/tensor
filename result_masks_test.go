package tensor

import (
	"fmt"
	"math"
	"testing"
)

func TestResultMasks(t *testing.T) {
	const rows, cols = 3, 4
	add10 := func(x float64) float64 { return x + 10 }
	b2f := func(b bool) float64 {
		if b {
			return 1
		}
		return 0
	}
	ops := []struct {
		name   string
		binary bool
		do     func(a, b Tensor, opts ...FuncOpt) (Tensor, error)
		want   func(a, b float64) float64
	}{
		{"Add", true, func(a, b Tensor, o ...FuncOpt) (Tensor, error) { return Add(a, b, o...) }, func(a, b float64) float64 { return a + b }},
		{"Sub", true, func(a, b Tensor, o ...FuncOpt) (Tensor, error) { return Sub(a, b, o...) }, func(a, b float64) float64 { return a - b }},
		{"Gt", true, func(a, b Tensor, o ...FuncOpt) (Tensor, error) { return Gt(a, b, o...) }, func(a, b float64) float64 { return b2f(a > b) }},
		{"ElEq", true, func(a, b Tensor, o ...FuncOpt) (Tensor, error) { return ElEq(a, b, o...) }, func(a, b float64) float64 { return b2f(a == b) }},
		{"MaxBetween", true, func(a, b Tensor, o ...FuncOpt) (Tensor, error) { return MaxBetween(a, b, o...) }, math.Max},
		{"Add scalar", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return Add(a, 10.0, o...) }, func(a, _ float64) float64 { return a + 10 }},
		{"scalar Sub", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return Sub(10.0, a, o...) }, func(a, _ float64) float64 { return 10 - a }},
		{"Gt scalar", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return Gt(a, 5.0, o...) }, func(a, _ float64) float64 { return b2f(a > 5) }},
		{"MinBetween scalar", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return MinBetween(a, 5.0, o...) }, func(a, _ float64) float64 { return math.Min(a, 5) }},
		{"Neg", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return Neg(a, o...) }, func(a, _ float64) float64 { return -a }},
		{"Clamp", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return Clamp(a, 3.0, 6.0, o...) }, func(a, _ float64) float64 { return math.Min(math.Max(a, 3), 6) }},
		{"Apply", false, func(a, _ Tensor, o ...FuncOpt) (Tensor, error) { return a.Apply(add10, o...) }, func(a, _ float64) float64 { return a + 10 }},
	}
	layouts := map[string]func() *Dense{
		"row major": func() *Dense { return New(WithShape(rows, cols), Of(Float64)) },
		"col major": func() *Dense { return New(WithShape(rows, cols), Of(Float64), AsFortran(nil)) },
		"transposed": func() *Dense {
			T := New(WithShape(cols, rows), Of(Float64))
			if err := T.T(); err != nil {
				t.Fatal(err)
			}
			return T
		},
		"view": func() *Dense {
			view, err := New(WithShape(rows+2, cols+2), Of(Float64)).Slice(makeRS(1, 1+rows), makeRS(1, 1+cols))
			if err != nil {
				t.Fatal(err)
			}
			return view.(*Dense)
		},
	}
	// tensor returns a tensor with the elements f(i), of which those with masked(i) are masked. masked can be nil.
	tensor := func(layout string, f func(i int) float64, masked func(i int) bool) *Dense {
		T := layouts[layout]()
		if masked != nil {
			T.mask = make([]bool, T.len())
		}
		for i := 0; i < rows*cols; i++ {
			if err := T.SetAt(f(i), i/cols, i%cols); err != nil {
				t.Fatal(err)
			}
			if masked != nil {
				if err := T.SetMaskAt(masked(i), i/cols, i%cols); err != nil {
					t.Fatal(err)
				}
			}
		}
		return T
	}
	fa, fb := func(i int) float64 { return float64(i*7%11 + 1) }, func(i int) float64 { return float64(i*5%7 + 1) }
	maskA, maskB := func(i int) bool { return i%5 == 0 }, func(i int) bool { return i%4 == 1 }
	maskOld := func(i int) bool { return i%3 == 2 }
	none := func(int) bool { return false }

	masks := []struct {
		name string
		a, b func(int) bool
	}{{"a", maskA, nil}, {"b", nil, maskB}, {"both", maskA, maskB}, {"none", nil, nil}}

	for _, op := range ops {
		for layoutA := range layouts {
			for layoutB := range layouts {
				for _, m := range masks {
					if !op.binary && (layoutB != "row major" || m.b != nil) {
						continue
					}
					for _, how := range []string{"safe", "unsafe", "reuse", "masked reuse", "incr", "masked incr"} {
						if layoutB == "view" && how != "safe" && how != "unsafe" {
							continue // slices with gaps cannot be reused yet
						}
						id := fmt.Sprintf("%v of %v and %v, mask=%v, %v", op.name, layoutA, layoutB, m.name, how)
						a, b := tensor(layoutA, fa, m.a), tensor(layoutB, fb, m.b)
						old := func(int) float64 { return 100 }
						var opts []FuncOpt
						var dest *Dense
						oldMask := none
						switch how {
						case "unsafe":
							dest, opts = a, []FuncOpt{UseUnsafe()}
						case "reuse":
							dest = tensor(layoutB, old, nil)
							opts = []FuncOpt{WithReuse(dest)}
						case "masked reuse":
							dest = tensor(layoutB, old, maskOld)
							opts = []FuncOpt{WithReuse(dest)}
						case "incr":
							dest = tensor(layoutB, old, nil)
							opts = []FuncOpt{WithIncr(dest)}
						case "masked incr":
							dest, oldMask = tensor(layoutB, old, maskOld), maskOld
							opts = []FuncOpt{WithIncr(dest)}
						}
						got, err := op.do(a, b, opts...)
						if err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						if dest != nil && got != Tensor(dest) {
							t.Errorf("%v: unexpected tensor", id)
							continue
						}
						incr := how == "incr" || how == "masked incr"
						for i := 0; i < rows*cols; i++ {
							skipped := m.a != nil && m.a(i) || m.b != nil && m.b(i)
							wantMask, want := skipped, op.want(fa(i), fb(i))
							if incr {
								wantMask = oldMask(i)
								if want += 100; skipped || oldMask(i) {
									want = 100
								}
							}
							mask, err := got.(*Dense).MaskAt(i/cols, i%cols)
							if err != nil || mask != wantMask {
								t.Errorf("%v: want mask %v at %d, got %v, %v", id, wantMask, i, mask, err)
								break
							}
							if wantMask && !incr {
								continue // the elements under the mask are not defined
							}
							x, err := got.At(i/cols, i%cols)
							if isTrue, ok := x.(bool); ok {
								x = b2f(isTrue)
							}
							if err != nil || x != want {
								t.Errorf("%v: want %v at %d, got %v, %v", id, want, i, x, err)
								break
							}
						}
						if how == "unsafe" {
							continue
						}
						for i := 0; i < rows*cols; i++ {
							for name, o := range map[string]struct {
								t    *Dense
								mask func(int) bool
							}{"a": {a, m.a}, "b": {b, m.b}} {
								if mask, _ := o.t.MaskAt(i/cols, i%cols); mask != (o.mask != nil && o.mask(i)) {
									t.Fatalf("%v: the mask of %v changed", id, name)
								}
							}
						}
					}
				}
			}
		}
	}
}

// A masked scalar masks all the elements of the result.
func TestResultMasks_scalar(t *testing.T) {
	ops := map[string]func(a, b interface{}, opts ...FuncOpt) (Tensor, error){"Add": Add, "Sub": Sub, "Gt": Gt, "MaxBetween": MaxBetween}
	for name, op := range ops {
		for _, masked := range []bool{true, false} {
			for _, scalarFirst := range []bool{false, true} {
				for _, how := range []string{"safe", "unsafe", "reuse", "incr"} {
					id := fmt.Sprintf("%v, masked=%v, scalar first=%v, %v", name, masked, scalarFirst, how)
					a := New(WithShape(2, 2), WithBacking([]float64{1, 20, 3, 40}))
					s := New(FromScalar(10.0, []bool{masked}))
					dest := New(WithShape(2, 2), WithBacking([]float64{100, 100, 100, 100}))
					opts := map[string][]FuncOpt{"unsafe": {UseUnsafe()}, "reuse": {WithReuse(dest)}, "incr": {WithIncr(dest)}}[how]

					var x, y interface{} = a, s
					if scalarFirst {
						x, y = s, a
					}
					got, err := op(x, y, opts...)
					if err != nil {
						t.Errorf("%v: %v", id, err)
						continue
					}
					if how == "unsafe" && got != Tensor(a) || (how == "reuse" || how == "incr") && got != Tensor(dest) {
						t.Errorf("%v: unexpected tensor", id)
					}
					if how != "unsafe" && a.IsMasked() {
						t.Errorf("%v: the mask of the operand changed", id)
					}
					for i := 0; i < 4; i++ {
						mask, err := got.(*Dense).MaskAt(i/2, i%2)
						if err != nil || mask != (masked && how != "incr") {
							t.Errorf("%v: unexpected mask at %d: %v, %v", id, i, mask, err)
							break
						}
						if x, _ := got.At(i/2, i%2); how == "incr" && masked && x != 100.0 {
							t.Errorf("%v: a masked element was added at %d: %v", id, i, x)
							break
						}
					}
				}
			}
		}
	}
}
