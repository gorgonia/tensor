package tensor

import (
	"fmt"
	"testing"
)

// These tests check the results of operations by coordinate, for operands and results that have different layouts, and
// for operands that share their memory with the result but have another layout. All the tensors are 3x3.

var squareLayouts = []struct {
	name string
	make func(vals []float64) *Dense
}{
	{"rowMajor", func(vals []float64) *Dense {
		return New(WithShape(3, 3), WithBacking(append([]float64(nil), vals...)))
	}},
	{"colMajor", func(vals []float64) *Dense {
		return fillSquare(New(WithShape(3, 3), Of(Float64), AsFortran(nil)), vals)
	}},
	{"transposed", func(vals []float64) *Dense {
		t := New(WithShape(3, 3), Of(Float64))
		if err := t.T(); err != nil {
			panic(err)
		}
		return fillSquare(t, vals)
	}},
	{"view", func(vals []float64) *Dense {
		view, err := New(WithShape(5, 6), Of(Float64)).Slice(makeRS(1, 4), makeRS(2, 5))
		if err != nil {
			panic(err)
		}
		return fillSquare(view.(*Dense), vals)
	}},
}

func fillSquare(t *Dense, vals []float64) *Dense {
	for i, v := range vals {
		if err := t.SetAt(v, i/3, i%3); err != nil {
			panic(err)
		}
	}
	return t
}

func readSquare(t *Dense) []float64 {
	retVal := make([]float64, 9)
	for i := range retVal {
		v, err := t.At(i/3, i%3)
		if err != nil {
			panic(err)
		}
		switch v := v.(type) {
		case float64:
			retVal[i] = v
		case float32:
			retVal[i] = float64(v)
		case bool:
			retVal[i] = boolToFloat(v)
		}
	}
	return retVal
}

// sharedTranspose returns the transpose of t, in the same memory
func sharedTranspose(t *Dense) *Dense {
	retVal := t.ShallowClone()
	if err := retVal.T(); err != nil {
		panic(err)
	}
	return retVal
}

// sharedReorder returns a tensor in the memory of t with the other data order. t has to be contiguous.
func sharedReorder(t *Dense) *Dense {
	retVal := New(WithShape(3, 3), Of(Float64), AsFortran(nil))
	if t.DataOrder().IsColMajor() {
		retVal = New(WithShape(3, 3), Of(Float64))
	}
	retVal.array = t.array
	return retVal
}

type layoutOp struct {
	name string
	kind string // arith, cmp, minmax or unary
	vv   bool   // uses b
	do   func(a, b *Dense, opts ...FuncOpt) (Tensor, error)
	want func(a, b float64) float64
}

func layoutOps() (retVal []layoutOp) {
	type api func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
	add := func(name, kind string, f api, want func(a, b float64) float64, extra ...FuncOpt) {
		with := func(opts []FuncOpt) []FuncOpt { return append(append([]FuncOpt(nil), opts...), extra...) }
		retVal = append(retVal,
			layoutOp{name, kind, true, func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(a, b, with(opts)...) }, want},
			layoutOp{name + "TensorScalar", kind, false, func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(a, 5.0, with(opts)...) },
				func(a, _ float64) float64 { return want(a, 5) }},
			layoutOp{name + "ScalarTensor", kind, false, func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(5.0, a, with(opts)...) },
				func(a, _ float64) float64 { return want(5, a) }})
	}
	add("Add", "arith", Add, func(a, b float64) float64 { return a + b })
	add("Sub", "arith", Sub, func(a, b float64) float64 { return a - b })
	add("Gt", "cmp", Gt, func(a, b float64) float64 { return boolToFloat(a > b) })
	add("GtSame", "same", Gt, func(a, b float64) float64 { return boolToFloat(a > b) }, AsSameType())
	add("MinBetween", "minmax", MinBetween, func(a, b float64) float64 {
		if a < b {
			return a
		}
		return b
	})
	add("MaxBetween", "minmax", MaxBetween, func(a, b float64) float64 {
		if a > b {
			return a
		}
		return b
	})
	unary := func(name string, f func(a Tensor, opts ...FuncOpt) (Tensor, error), want func(a float64) float64) {
		retVal = append(retVal, layoutOp{name, "unary", false,
			func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return f(a, opts...) },
			func(a, _ float64) float64 { return want(a) }})
	}
	unary("Neg", Neg, func(a float64) float64 { return -a })
	unary("Square", Square, func(a float64) float64 { return a * a })
	unary("Clamp", func(a Tensor, opts ...FuncOpt) (Tensor, error) { return Clamp(a, 3.0, 6.0, opts...) }, func(a float64) float64 {
		switch {
		case a < 3:
			return 3
		case a > 6:
			return 6
		}
		return a
	})
	return retVal
}

func TestOperandLayouts(t *testing.T) {
	as := []float64{1, 20, 3, 4, 50, 6, 7, 8, 90}
	bs := []float64{10, 2, 30, 40, 5, 60, 70, 80, 9}
	fresh := []float64{100, 200, 300, 400, 500, 600, 700, 800, 900}
	engines := []struct {
		name string
		e    Engine
	}{{"StdEng", StdEng{}}, {"Float64Engine", Float64Engine{}}}

	for _, eng := range engines {
		for _, op := range layoutOps() {
			for _, la := range squareLayouts {
				for _, lb := range squareLayouts {
					if !op.vv && lb.name != "rowMajor" {
						continue
					}
					// run calls the operation with the result of dest, which is nil if there is no tensor for the result
					run := func(kind string, incr bool, setup func(a, b *Dense) (newB, dest *Dense), opts ...FuncOpt) {
						t.Run(fmt.Sprintf("%v/%v/%v-%v/%v", eng.name, op.name, la.name, lb.name, kind), func(t *testing.T) {
							defer func() {
								if r := recover(); r != nil {
									t.Fatalf("panic: %v", r)
								}
							}()
							a, b := la.make(as), lb.make(bs)
							b, dest := setup(a, b)
							for _, T := range []*Dense{a, b, dest} {
								if T != nil {
									WithEngine(eng.e)(T)
								}
							}
							want := make([]float64, 9)
							bv := readSquare(b)
							for i := range want {
								want[i] = op.want(as[i], bv[i])
							}
							if dest != nil && incr {
								for i, v := range readSquare(dest) {
									want[i] += v
								}
								opts = append(opts, WithIncr(dest))
							} else if dest != nil {
								opts = append(opts, WithReuse(dest))
							}

							ret, err := op.do(a, b, opts...)
							if err != nil {
								t.Fatal(err)
							}
							if dest != nil && ret != Tensor(dest) {
								t.Error("expected the reused tensor to be returned")
							}
							if got := readSquare(ret.(*Dense)); fmt.Sprint(got) != fmt.Sprint(want) {
								t.Errorf("want %v, got %v", want, got)
							}
						})
					}
					keep := func(dest func(a, b *Dense) *Dense) func(a, b *Dense) (*Dense, *Dense) {
						return func(a, b *Dense) (*Dense, *Dense) { return b, dest(a, b) }
					}
					contiguous := func(name string) bool { return name == "rowMajor" || name == "colMajor" }

					run("safe", false, keep(func(a, b *Dense) *Dense { return nil }))
					for _, incr := range []bool{false, true} {
						kind := "reuse"
						if incr {
							kind = "incr"
							if op.kind != "arith" && op.kind != "unary" {
								continue
							}
						}
						for _, lr := range squareLayouts {
							if lr.name == "view" { // views cannot be reused, because they span more memory than their elements
								continue
							}
							if op.kind == "cmp" {
								run(kind+"_"+lr.name, incr, keep(func(a, b *Dense) *Dense {
									r := New(WithShape(3, 3), Of(Bool))
									switch lr.name {
									case "colMajor":
										r = New(WithShape(3, 3), Of(Bool), AsFortran(nil))
									case "transposed":
										r = sharedTranspose(r)
									}
									return r
								}))
								continue
							}
							run(kind+"_"+lr.name, incr, keep(func(a, b *Dense) *Dense { return lr.make(fresh) }))
						}
						if op.kind == "cmp" {
							continue
						}
						if la.name != "view" {
							run(kind+"_a", incr, keep(func(a, b *Dense) *Dense { return a }))
							run(kind+"_transposeOfA", incr, keep(func(a, b *Dense) *Dense { return sharedTranspose(a) }))
						}
						if contiguous(la.name) {
							run(kind+"_reorderOfA", incr, keep(func(a, b *Dense) *Dense { return sharedReorder(a) }))
						}
						if op.vv && lb.name != "view" {
							run(kind+"_b", incr, keep(func(a, b *Dense) *Dense { return b }))
							run(kind+"_transposeOfB", incr, keep(func(a, b *Dense) *Dense { return sharedTranspose(b) }))
						}
						if op.vv && contiguous(lb.name) {
							run(kind+"_reorderOfB", incr, keep(func(a, b *Dense) *Dense { return sharedReorder(b) }))
						}
					}
					if op.kind != "cmp" { // the results of comparisons are bool, so they cannot be written to a
						run("unsafe", false, keep(func(a, b *Dense) *Dense { return nil }), UseUnsafe())
						if op.vv && lb.name == "rowMajor" {
							run("unsafe_bIsTransposeOfA", false, func(a, b *Dense) (*Dense, *Dense) { return sharedTranspose(a), nil }, UseUnsafe())
							if contiguous(la.name) {
								run("unsafe_bIsReorderOfA", false, func(a, b *Dense) (*Dense, *Dense) { return sharedReorder(a), nil }, UseUnsafe())
							}
						}
					}
				}
			}
		}
	}
}

func TestFMAScalar_layouts(t *testing.T) {
	want := []float64{12, 24, 36, 48, 60, 72}
	for _, o := range []ConsOpt{WithBacking(nil), AsFortran(nil)} {
		f64 := New(WithShape(2, 3), Of(Float64), o)
		f32 := New(WithShape(2, 3), Of(Float32), o)
		for i, v := range []float64{10, 20, 30, 40, 50, 60} {
			if err := f64.SetAt(v, i/3, i%3); err != nil {
				t.Fatal(err)
			}
			if err := f32.SetAt(float32(v), i/3, i%3); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := (Float64Engine{}).FMAScalar(New(WithShape(2, 3), WithBacking([]float64{1, 2, 3, 4, 5, 6})), 2.0, f64); err != nil {
			t.Fatal(err)
		}
		if _, err := (Float32Engine{}).FMAScalar(New(WithShape(2, 3), WithBacking([]float32{1, 2, 3, 4, 5, 6})), float32(2), f32); err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			got64, _ := f64.At(i/3, i%3)
			got32, _ := f32.At(i/3, i%3)
			if got64 != v || got32 != float32(v) {
				t.Errorf("%v: want %v at %d, got %v and %v", f64.DataOrder(), v, i, got64, got32)
			}
		}
	}
}
