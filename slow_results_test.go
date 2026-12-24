package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Results that are written to views, or added to them, are calculated in contiguous memory if there are enough elements.
// They are the same as in a new tensor, and the elements around the views do not change.
func TestResultsInViews(t *testing.T) {
	const rows, cols = 13, 11 // more than minPacked elements
	require.Greater(t, rows*cols, minPacked)

	// each function returns a tensor with the elements start, start+1... in its own memory, and all of that memory
	fill := func(x *Dense, start int) {
		for i := 0; i < rows; i++ {
			for j := 0; j < cols; j++ {
				require.NoError(t, x.SetAt(convertTo(x.t, float64(start+i*cols+j)), i, j))
			}
		}
	}
	slice := func(x *Dense, slices ...Slice) *Dense {
		v, err := x.Slice(slices...)
		require.NoError(t, err)
		return v.(*Dense)
	}
	layouts := map[string]func(dt Dtype) (x, all *Dense){
		"slice": func(dt Dtype) (x, all *Dense) {
			all = New(Of(dt), WithShape(rows+2, cols+3))
			return slice(all, makeRS(1, rows+1), makeRS(2, cols+2)), all
		},
		"steps": func(dt Dtype) (x, all *Dense) {
			all = New(Of(dt), WithShape(2*rows, 2*cols))
			return slice(all, makeRS(0, 2*rows, 2), makeRS(1, 2*cols, 2)), all
		},
		"col major slice": func(dt Dtype) (x, all *Dense) {
			all = New(Of(dt), WithShape(rows+2, cols+3), AsFortran(nil))
			return slice(all, makeRS(1, rows+1), makeRS(2, cols+2)), all
		},
		"transposed": func(dt Dtype) (x, all *Dense) {
			x = New(Of(dt), WithShape(cols, rows))
			require.NoError(t, x.T())
			return x, x
		},
		"transposed slice": func(dt Dtype) (x, all *Dense) {
			all = New(Of(dt), WithShape(cols+2, rows+3))
			x = slice(all, makeRS(1, cols+1), makeRS(2, rows+2))
			require.NoError(t, x.T())
			return x, all
		},
	}

	type operation struct {
		name string
		fn   func(a, b *Dense, opts ...FuncOpt) (Tensor, error)
	}
	var ops []operation
	for name, fn := range map[string]func(a, b interface{}, opts ...FuncOpt) (Tensor, error){
		"Add": Add, "Sub": Sub, "Mul": Mul, "Div": Div, "Pow": Pow, "MinBetween": MinBetween, "MaxBetween": MaxBetween,
	} {
		fn := fn
		ops = append(ops,
			operation{name, func(a, b *Dense, opts ...FuncOpt) (Tensor, error) { return fn(a, b, opts...) }},
			operation{name + " scalar", func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) { return fn(a, convertTo(a.t, 2), opts...) }},
			operation{"scalar " + name, func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) { return fn(convertTo(a.t, 2), a, opts...) }},
		)
	}
	for name, fn := range map[string]func(a Tensor, opts ...FuncOpt) (Tensor, error){"Neg": Neg, "Square": Square, "Sqrt": Sqrt, "Exp": Exp} {
		fn := fn
		ops = append(ops, operation{name, func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) { return fn(a, opts...) }})
	}
	ops = append(ops, operation{"Clamp", func(a, _ *Dense, opts ...FuncOpt) (Tensor, error) {
		return Clamp(a, convertTo(a.t, 20), convertTo(a.t, 90), opts...)
	}})

	for _, dt := range []Dtype{Float32, Float64} {
		for _, op := range ops {
			plain := func(start int) *Dense {
				x := New(Of(dt), WithShape(rows, cols))
				fill(x, start)
				return x
			}
			for layout, mk := range layouts {
				for _, kind := range []string{"reuse", "incr", "unsafe", "reuse a", "reuse b", "incr a"} {
					name := fmt.Sprintf("%s of %v, %s, %s", op.name, dt, kind, layout)
					a, b := plain(1), plain(3)
					dest, all := mk(dt)
					opts := []FuncOpt{WithReuse(dest)}
					start := 5
					switch kind {
					case "incr":
						opts[0] = WithIncr(dest)
					case "unsafe":
						opts[0] = UseUnsafe()
						fallthrough
					case "reuse a", "incr a":
						a, start = dest, 1
						if kind == "incr a" {
							opts[0] = WithIncr(dest)
						}
					case "reuse b":
						b, start = dest, 3
					}

					want, err := op.fn(plain(1), plain(3))
					require.NoError(t, err, name)
					if kind == "incr" || kind == "incr a" {
						sum := plain(start)
						_, err = op.fn(plain(1), plain(3), WithIncr(sum))
						require.NoError(t, err, name)
						want = sum
					}

					// the elements around dest have another value
					require.NoError(t, all.Memset(convertTo(dt, -7)))
					fill(dest, start)
					got, err := op.fn(a, b, opts...)
					require.NoError(t, err, name)
					require.True(t, got == Tensor(dest), "%s: the result is in another tensor", name)
					require.Equal(t, fmt.Sprint(want.Data()), fmt.Sprint(rowMajorData(t, dest)), name)

					require.NoError(t, dest.Memset(convertTo(dt, -7)))
					for _, x := range toF64s(all.Data()) {
						require.Equal(t, -7.0, x, "%s: an element around the view changed", name)
					}
				}
			}
		}
	}
}

func rowMajorData(t *testing.T, x *Dense) interface{} {
	y := New(Of(x.t), WithShape(x.Shape().Clone()...))
	_, err := copyDenseIter(y, x, nil, nil)
	require.NoError(t, err)
	return y.Data()
}

func convertTo(dt Dtype, x float64) interface{} {
	if dt == Float32 {
		return float32(x)
	}
	return x
}

func toF64s(x interface{}) []float64 {
	if is, ok := x.([]float64); ok {
		return is
	}
	var retVal []float64
	for _, v := range x.([]float32) {
		retVal = append(retVal, float64(v))
	}
	return retVal
}

// An error does not change the shape or the kind of the result.
func TestResultsInViews_errors(t *testing.T) {
	all := New(Of(Float64), WithShape(20, 20))
	view, err := all.Slice(makeRS(0, 12), makeRS(0, 12))
	require.NoError(t, err)
	x := New(Of(Float64), WithShape(12, 12))

	_, err = Add(x, x, WithReuse(New(Of(Float32), WithShape(12, 12))))
	assert.Error(t, err)
	_, err = Add(x, New(Of(Float64), WithShape(12, 13)), WithReuse(view))
	assert.Error(t, err)
	other := New(Of(Float64), WithShape(13, 12))
	_, err = Add(other, other, WithReuse(view))
	assert.Error(t, err)

	// the elements that are not divided by zero are written, like for other tensors
	ints := New(WithShape(20, 20), WithBacking(Range(Int, 1, 401)))
	intView, err := ints.Slice(makeRS(0, 12), makeRS(0, 12))
	require.NoError(t, err)
	twos, divisors := New(Of(Int), WithShape(12, 12)), New(Of(Int), WithShape(12, 12))
	require.NoError(t, twos.Memset(2))
	require.NoError(t, divisors.Memset(1))
	require.NoError(t, divisors.SetAt(0, 3, 3))
	_, err = Div(twos, divisors, WithReuse(intView))
	assert.Error(t, err)
}

func TestFillViews(t *testing.T) {
	for _, dt := range []Dtype{Float64, Uint8, String, Complex64} {
		var value interface{} = 3.0
		switch dt {
		case Uint8:
			value = uint8(3)
		case String:
			value = "3"
		case Complex64:
			value = complex64(3)
		}
		for name, slices := range map[string][]Slice{
			"rows":    {makeRS(1, 4), makeRS(2, 14), nil},
			"short":   {makeRS(1, 4), makeRS(2, 14), makeRS(1, 3)},
			"steps":   {makeRS(0, 5, 2), makeRS(1, 15, 3), makeRS(0, 12, 2)},
			"columns": {nil, ss(3), makeRS(0, 9)},
			"one":     {ss(2), makeRS(1, 14), makeRS(4, 5)},
		} {
			for _, colMajor := range []bool{false, true} {
				for _, zero := range []bool{false, true} {
					mk := func() *Dense {
						if colMajor {
							return New(Of(dt), WithShape(5, 15, 12), AsFortran(nil))
						}
						return New(Of(dt), WithShape(5, 15, 12))
					}
					got, want := mk(), mk()
					if zero {
						require.NoError(t, got.Memset(value))
						require.NoError(t, want.Memset(value))
					}
					v, err := got.Slice(slices...)
					require.NoError(t, err)
					w, err := want.Slice(slices...)
					require.NoError(t, err)
					filled := value
					if zero {
						filled = New(Of(dt), WithShape(1)).Get(0)
						v.Zero()
					} else {
						require.NoError(t, v.(*Dense).Memset(value))
					}
					it := w.Iterator()
					for i, err := it.Next(); err == nil; i, err = it.Next() {
						w.(*Dense).Set(i, filled)
					}
					assert.Equal(t, want.Data(), got.Data(), "%v, %s, col major: %v, zero: %v", dt, name, colMajor, zero)
				}
			}
		}
	}

	v, err := New(Of(Float64), WithShape(20, 20)).Slice(nil, makeRS(0, 12))
	require.NoError(t, err)
	assert.Error(t, v.(*Dense).Memset("x"))
}
