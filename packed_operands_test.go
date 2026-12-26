package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// layoutsOf returns tensors with the same shape and values, in different layouts. They are large enough for operations to
// copy them to contiguous memory.
func layoutsOf(t *testing.T, e Engine, rows, cols int, value func(i, j int) float64) map[string]*Dense {
	fill := func(d *Dense) *Dense {
		for i := 0; i < rows; i++ {
			for j := 0; j < cols; j++ {
				if err := d.SetAt(value(i, j), i, j); err != nil {
					t.Fatal(err)
				}
			}
		}
		return d
	}
	slice := func(d *Dense) *Dense {
		// what is around the view is not a number, so that using it changes the result
		if err := d.Memset(1e300); err != nil {
			t.Fatal(err)
		}
		view, err := d.Slice(makeRS(1, rows+1), makeRS(2, cols+2))
		if err != nil {
			t.Fatal(err)
		}
		return view.(*Dense)
	}
	transposed := New(Of(Float64), WithShape(cols, rows), WithEngine(e))
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	return map[string]*Dense{
		"row major":      fill(New(Of(Float64), WithShape(rows, cols), WithEngine(e))),
		"col major":      fill(New(Of(Float64), WithShape(rows, cols), AsFortran(nil), WithEngine(e))),
		"transposed":     fill(transposed),
		"view":           fill(slice(New(Of(Float64), WithShape(rows+2, cols+3), WithEngine(e)))),
		"col major view": fill(slice(New(Of(Float64), WithShape(rows+2, cols+3), AsFortran(nil), WithEngine(e)))),
	}
}

func TestPackedOperands(t *testing.T) {
	const rows, cols = 13, 17
	if rows*cols < minPacked {
		t.Fatal("the operands are too small to be copied")
	}
	valueA := func(i, j int) float64 { return float64(i*cols + j + 1) }
	valueB := func(i, j int) float64 { return float64((i*7+j*5)%11 + 1) }

	ops := map[string]struct {
		do   func(a, b *Dense, opts ...FuncOpt) (Tensor, error)
		want func(a, b float64) float64
	}{
		"Add": {func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return Add(a, b, opts...) }, func(a, b float64) float64 { return a + b }},
		"Gt": {func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return Gt(a, b, append(opts, AsSameType())...) }, func(a, b float64) float64 {
			if a > b {
				return 1
			}
			return 0
		}},
		"Sub": {func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return Sub(a, b, opts...) }, func(a, b float64) float64 { return a - b }},
		"Neg": {func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) { return Neg(a, opts...) }, func(a, _ float64) float64 { return -a }},
		"MaxBetween": {func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return MaxBetween(a, b, opts...) }, func(a, b float64) float64 {
			if a > b {
				return a
			}
			return b
		}},
		"Mul scalar": {func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) { return Mul(a, 3.0, opts...) }, func(a, _ float64) float64 { return a * 3 }},
	}
	check := func(t *testing.T, got Tensor, want func(i, j int) float64) {
		t.Helper()
		for i := 0; i < rows; i++ {
			for j := 0; j < cols; j++ {
				v, err := got.(*Dense).At(i, j)
				if err != nil {
					t.Fatal(err)
				}
				if v != want(i, j) {
					t.Fatalf("At (%d, %d): got %v, want %v", i, j, v, want(i, j))
				}
			}
		}
	}

	for opName, op := range ops {
		for engineName, e := range map[string]Engine{"StdEng": StdEng{}, "Float64Engine": Float64Engine{}} {
			for aName := range layoutsOf(t, e, rows, cols, valueA) {
				for bName := range layoutsOf(t, e, rows, cols, valueB) {
					for _, dest := range []string{"new", "unsafe", "reuse row major", "reuse col major", "reuse view", "reuse b", "incr row major", "incr view"} {
						t.Run(fmt.Sprintf("%s/%s/%s/%s/%s", opName, engineName, aName, bName, dest), func(t *testing.T) {
							a, b := layoutsOf(t, e, rows, cols, valueA)[aName], layoutsOf(t, e, rows, cols, valueB)[bName]
							dests := layoutsOf(t, e, rows, cols, func(i, j int) float64 { return 1000 })
							want := func(i, j int) float64 { return op.want(valueA(i, j), valueB(i, j)) }

							var opts []FuncOpt
							var into *Dense
							switch dest {
							case "unsafe":
								into, opts = a, []FuncOpt{UseUnsafe()}
							case "reuse b":
								into, opts = b, []FuncOpt{WithReuse(b)}
							case "reuse row major", "reuse col major", "reuse view":
								into = dests[dest[len("reuse "):]]
								opts = []FuncOpt{WithReuse(into)}
							case "incr row major", "incr view":
								if opName == "MaxBetween" {
									t.Skip("it is tested with the other comparisons")
								}
								into = dests[dest[len("incr "):]]
								opts = []FuncOpt{WithIncr(into)}
								result := want
								want = func(i, j int) float64 { return 1000 + result(i, j) }
							}

							got, err := op.do(a, b, opts...)
							if err != nil {
								t.Fatal(err)
							}
							check(t, got, want)
							if into != nil && got != Tensor(into) {
								t.Error("the result is not the tensor that it has to be written to")
							}
							if into != a {
								check(t, a, valueA)
							}
							if into != b {
								check(t, b, valueB)
							}
						})
					}
				}
			}
		}
	}
}

// Both ways of doing an operation have the same result, so only this notices if the operands are not copied anymore.
func TestPackOperands_size(t *testing.T) {
	for cols, packed := range map[int]bool{minPacked/2 - 1: false, minPacked / 2: true} {
		for name, x := range layoutsOf(t, StdEng{}, 2, cols, func(i, j int) float64 { return float64(i*cols + j) }) {
			a, b := Tensor(New(Of(Float64), WithShape(2, cols))), Tensor(x)
			packOperands(nil, false, &a, &b)
			if want := packed && name != "row major"; (b != Tensor(x)) != want {
				t.Errorf("%s with %d elements: copied: %v, want %v", name, 2*cols, !want, want)
			}
			if packed && (b.RequiresIterator() || !b.DataOrder().HasSameOrder(a.DataOrder())) {
				t.Errorf("%s with %d elements still needs an iterator", name, 2*cols)
			}
		}
	}
}

func TestArgmax_layouts(t *testing.T) {
	const rows, cols = 13, 17
	value := func(i, j int) float64 { return float64((i*31 + j*17) % 101) }
	for name, x := range layoutsOf(t, StdEng{}, rows, cols, value) {
		for axis, size := range []int{cols, rows} {
			largest, smallest := make([]int, size), make([]int, size)
			for k := range largest {
				at := func(l int) float64 { return value(l, k) }
				n := rows
				if axis == 1 {
					at, n = func(l int) float64 { return value(k, l) }, cols
				}
				for l := 1; l < n; l++ {
					if at(l) > at(largest[k]) {
						largest[k] = l
					}
					if at(l) < at(smallest[k]) {
						smallest[k] = l
					}
				}
			}
			for op, want := range map[string][]int{"Argmax": largest, "Argmin": smallest} {
				f := Argmax
				if op == "Argmin" {
					f = Argmin
				}
				got, err := f(x, axis)
				if err != nil {
					t.Errorf("%s of %s along axis %d: %v", op, name, axis, err)
					continue
				}
				assert.Equal(t, want, got.Data(), "%s of %s along axis %d", op, name, axis)
			}
		}
	}
}

func TestStack_allocations(t *testing.T) {
	x := New(WithShape(64, 64), WithBacking(Range(Float64, 0, 64*64)))
	for axis := 0; axis <= 2; axis++ {
		allocs := testing.AllocsPerRun(5, func() {
			if _, err := Stack(axis, x, x); err != nil {
				t.Fatal(err)
			}
		})
		if allocs > 100 {
			t.Errorf("Stack along axis %d allocates %v times, which depends on the number of elements", axis, allocs)
		}
	}
}
