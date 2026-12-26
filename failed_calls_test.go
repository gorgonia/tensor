package tensor

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

// An operation that returns an error does not change the tensors for its result.
func TestFailedCalls_destinations(t *testing.T) {
	x := New(WithShape(2, 3), WithBacking(Range(Float64, 1, 7)))
	sq := New(WithShape(3, 3), WithBacking(Range(Float64, 1, 10)))
	v := New(WithShape(3), WithBacking(Range(Float64, 1, 4)))
	nd := New(WithShape(2, 2, 3), WithBacking(Range(Float64, 1, 13)))
	other := New(WithShape(4, 5), WithBacking(Range(Float64, 1, 21)))
	ints := New(WithShape(2, 3), WithBacking(Range(Int, 1, 7)))
	strs := New(WithShape(2, 3), WithBacking([]string{"a", "b", "c", "d", "e", "f"}))
	inds := New(WithBacking([]int{0, 1}))
	badInds := New(WithBacking([]int{0, 9}))

	type binary = func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
	ops := map[string]func(opts ...FuncOpt) (Tensor, error){}
	for name, f := range map[string]binary{"Add": Add, "Sub": Sub, "Mul": Mul, "Div": Div, "Pow": Pow, "Mod": Mod, "Gt": Gt, "ElEq": ElEq, "MaxBetween": MaxBetween} {
		f := f
		ops[name] = func(opts ...FuncOpt) (Tensor, error) { return f(x, x, opts...) }
		ops[name+" of other shapes"] = func(opts ...FuncOpt) (Tensor, error) { return f(x, other, opts...) }
		ops[name+" of other types"] = func(opts ...FuncOpt) (Tensor, error) { return f(x, ints, opts...) }
		ops[name+" of a scalar"] = func(opts ...FuncOpt) (Tensor, error) { return f(x, 2.0, opts...) }
		ops[name+" of a scalar of another type"] = func(opts ...FuncOpt) (Tensor, error) { return f(x, 2, opts...) }
	}
	for name, f := range map[string]func(a Tensor, opts ...FuncOpt) (Tensor, error){"Neg": Neg, "Exp": Exp, "Sqrt": Sqrt, "Sign": Sign,
		"Clamp":                   func(a Tensor, opts ...FuncOpt) (Tensor, error) { return Clamp(a, 1.0, 2.0, opts...) },
		"SoftMax":                 func(a Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMax(a, 1, opts...) },
		"SoftMax of a wrong axis": func(a Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMax(a, 7, opts...) },
		"Apply": func(a Tensor, opts ...FuncOpt) (Tensor, error) {
			return a.Apply(func(x float64) float64 { return x }, opts...)
		},
	} {
		f := f
		ops[name] = func(opts ...FuncOpt) (Tensor, error) { return f(x, opts...) }
		ops[name+" of strings"] = func(opts ...FuncOpt) (Tensor, error) { return f(strs, opts...) }
	}
	for name, f := range map[string]func(opts ...FuncOpt) (Tensor, error){
		"MatMul":                  func(opts ...FuncOpt) (Tensor, error) { return MatMul(x, sq, opts...) },
		"MatMul of other shapes":  func(opts ...FuncOpt) (Tensor, error) { return MatMul(x, other, opts...) },
		"MatVecMul":               func(opts ...FuncOpt) (Tensor, error) { return MatVecMul(x, v, opts...) },
		"Outer":                   func(opts ...FuncOpt) (Tensor, error) { return Outer(v, v, opts...) },
		"Dot of vectors":          func(opts ...FuncOpt) (Tensor, error) { return Dot(v, v, opts...) },
		"Dot of three axes":       func(opts ...FuncOpt) (Tensor, error) { return Dot(nd, v, opts...) },
		"Dot of other shapes":     func(opts ...FuncOpt) (Tensor, error) { return Dot(nd, other, opts...) },
		"SelectByIndices":         func(opts ...FuncOpt) (Tensor, error) { return ByIndices(x, inds, 0, opts...) },
		"wrong SelectByIndices":   func(opts ...FuncOpt) (Tensor, error) { return ByIndices(x, badInds, 0, opts...) },
		"wrong SelectByIndices 1": func(opts ...FuncOpt) (Tensor, error) { return ByIndices(x, badInds, 1, opts...) },
		"wrong axis of indices":   func(opts ...FuncOpt) (Tensor, error) { return ByIndices(x, inds, 5, opts...) },
	} {
		ops[name] = f
	}

	for name, op := range ops {
		for kind, opt := range map[string]func(Tensor) FuncOpt{"reuse": WithReuse, "incr": WithIncr} {
			for _, shape := range []Shape{{2, 3}, {3, 2}, {6}, {1}, {5}, {2, 2}, {3, 3}, {9}, {4, 5}} {
				for _, dt := range []Dtype{Float64, Int, Bool, String} {
					for _, layout := range []string{"plain", "transposed", "slice", "masked"} {
						parent := New(WithShape(shape...), Of(dt))
						dst := parent
						switch layout {
						case "transposed":
							if err := dst.T(); err != nil {
								continue
							}
						case "slice":
							parent = New(WithShape(append(shape.Clone(), 3)...), Of(dt))
							s, err := parent.Slice(append(make([]Slice, shape.Dims()), ss(1))...)
							if err != nil {
								t.Fatal(err)
							}
							dst = s.(*Dense)
						case "masked":
							dst.ResetMask(false)
							dst.mask[0] = true
						}
						state := func() string {
							return fmt.Sprintf("%v %v %v %v %v %v %v %v", dst.Shape(), dst.Strides(), dst.DataOrder(), dst.old.shape, dst.transposeWith, dst.mask, dst.viewOf != 0, parent.Data())
						}
						before := state()
						ret, err := op(opt(dst))
						if mustFail := dt == String || strings.Contains(name, "other") || strings.Contains(name, "wrong") || strings.Contains(name, "strings"); mustFail {
							assert.Error(t, err, "%s with %s of shape %v, %v, %s", name, kind, shape, dt, layout)
						}
						if err == nil {
							assert.True(t, ret == Tensor(dst), "%s with %s of shape %v, %v, %s: another tensor was returned", name, kind, shape, dt, layout)
						} else {
							assert.Equal(t, before, state(), "%s with %s of shape %v, %v, %s: %v", name, kind, shape, dt, layout, err)
						}
					}
				}
			}
		}
	}
}

// A function can return a NoOpError for elements that it does not change. That is not an error, whatever element it is for.
func TestDense_Apply_noOp(t *testing.T) {
	for _, n := range []int{1, 2, 5} {
		for noOp := 0; noOp < n; noOp++ {
			for _, gaps := range []bool{false, true} {
				x := New(WithShape(n), WithBacking(Range(Float64, 0, n)))
				if gaps && n > 1 { // a slice with one element is a scalar
					s, err := New(WithShape(n, 2), WithBacking(Range(Float64, 0, 2*n))).Slice(nil, ss(0))
					assert.NoError(t, err)
					x = s.(*Dense)
				}
				want := make([]float64, n)
				for i := range want {
					v, _ := x.At(i)
					want[i] = v.(float64)
					if i != noOp {
						want[i] += 10
					}
				}
				at, _ := x.At(noOp)
				ret, err := x.Apply(func(v float64) (float64, error) {
					if v == at {
						return v, noopError{}
					}
					return v + 10, nil
				})
				incr := New(WithShape(n), Of(Float64))
				_, incrErr := x.Apply(func(v float64) (float64, error) {
					if v == at {
						return v, noopError{}
					}
					return v + 10, nil
				}, WithIncr(incr))
				assert.NoError(t, incrErr)
				assert.Equal(t, want, incr.Float64s())
				if assert.NoError(t, err, "element %d of %d, gaps: %v", noOp, n, gaps) {
					for i := range want {
						got, _ := ret.At(i)
						assert.Equal(t, want[i], got)
					}
				}
			}
		}
	}
}

// A wrong tensor for WithIncr is noticed before the result is written to the one for WithReuse.
func TestFailedCalls_reuseAndIncr(t *testing.T) {
	m := New(WithShape(3, 3), WithBacking(Range(Float64, 1, 10)))
	v := New(WithShape(3), WithBacking(Range(Float64, 1, 4)))
	nd := New(WithShape(2, 2, 3), WithBacking(Range(Float64, 1, 13)))
	for name, op := range map[string]struct {
		shape Shape
		f     func(opts ...FuncOpt) (Tensor, error)
	}{
		"MatMul":            {Shape{3, 3}, func(opts ...FuncOpt) (Tensor, error) { return MatMul(m, m, opts...) }},
		"MatVecMul":         {Shape{3}, func(opts ...FuncOpt) (Tensor, error) { return MatVecMul(m, v, opts...) }},
		"Outer":             {Shape{3, 3}, func(opts ...FuncOpt) (Tensor, error) { return Outer(v, v, opts...) }},
		"Dot of vectors":    {ScalarShape(), func(opts ...FuncOpt) (Tensor, error) { return Dot(v, v, opts...) }},
		"Dot of three axes": {Shape{2, 2}, func(opts ...FuncOpt) (Tensor, error) { return Dot(nd, v, opts...) }},
	} {
		for _, wrong := range []*Dense{New(WithShape(4, 5), Of(Float64)), New(WithShape(op.shape...), Of(Float32))} {
			reuse := New(WithShape(op.shape...), Of(Float64))
			before := reuse.Clone().(*Dense)
			_, err := op.f(WithReuse(reuse), WithIncr(wrong))
			assert.Error(t, err, name)
			assert.Equal(t, before.Data(), reuse.Data(), name)
		}
		want, err := op.f()
		assert.NoError(t, err, name)
		reuse, incr := New(WithShape(op.shape...), Of(Float64)), New(WithShape(op.shape...), Of(Float64))
		got, err := op.f(WithReuse(reuse), WithIncr(incr))
		assert.NoError(t, err, name)
		assert.True(t, got == Tensor(incr), name)
		assert.Equal(t, want.Data(), incr.Data(), name)
	}
}
