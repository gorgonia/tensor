package tensor

import (
	"fmt"
	"math"
	"testing"
)

func TestSoftMax_layouts(t *testing.T) {
	softMax := func(x []float64) []float64 {
		var sum float64
		retVal := make([]float64, len(x))
		for _, v := range x {
			sum += math.Exp(v)
		}
		for i, v := range x {
			retVal[i] = math.Exp(v) / sum
		}
		return retVal
	}
	logSoftMax := func(x []float64) []float64 {
		retVal := softMax(x)
		for i, v := range retVal {
			retVal[i] = math.Log(v)
		}
		return retVal
	}
	softMaxB := func(y, grad []float64) []float64 {
		var sum float64
		for i := range y {
			sum += y[i] * grad[i]
		}
		retVal := make([]float64, len(y))
		for i := range y {
			retVal[i] = (grad[i] - sum) * y[i]
		}
		return retVal
	}
	logSoftMaxB := func(y, grad []float64) []float64 {
		var sum float64
		for i := range y {
			sum += grad[i]
		}
		retVal := make([]float64, len(y))
		for i := range y {
			retVal[i] = grad[i] - math.Exp(y[i])*sum
		}
		return retVal
	}
	// along applies fn to the elements along an axis of tensors in row major order
	along := func(shape Shape, axis int, fn func(xs [][]float64) []float64, xs ...[]float64) []float64 {
		retVal := make([]float64, shape.TotalSize())
		inner := ProdInts(shape[axis+1:])
		for i := range retVal {
			if i/inner%shape[axis] != 0 {
				continue
			}
			lines := make([][]float64, len(xs))
			for j, x := range xs {
				for k := 0; k < shape[axis]; k++ {
					lines[j] = append(lines[j], x[i+k*inner])
				}
			}
			for k, v := range fn(lines) {
				retVal[i+k*inner] = v
			}
		}
		return retVal
	}
	// the elements are small, so that the softmax of none of them is almost 0
	fill := func(T *Dense, seed int) *Dense {
		for i := 0; i < T.Shape().TotalSize(); i++ {
			var v interface{} = float64((i+seed)*7%11) / 4
			if T.Dtype() == Float32 {
				v = float32(v.(float64))
			}
			if err := T.SetAt(v, selByIdxCoord(T.Shape(), i)...); err != nil {
				t.Fatal(err)
			}
		}
		return T
	}
	isClose := func(a, b []float64) bool {
		for i := range a {
			if !(math.Abs(a[i]-b[i]) < 1e-5) {
				return false
			}
		}
		return len(a) == len(b)
	}

	const none, unsafe = -1, -2
	ops := []struct {
		name  string
		f     func(a, b Tensor, axis int, opts ...FuncOpt) (Tensor, error)
		want  func(xs [][]float64) []float64
		unary bool
	}{
		{"SoftMax", func(a, _ Tensor, axis int, opts ...FuncOpt) (Tensor, error) { return SoftMax(a, axis, opts...) },
			func(xs [][]float64) []float64 { return softMax(xs[0]) }, true},
		{"LogSoftMax", func(a, _ Tensor, axis int, opts ...FuncOpt) (Tensor, error) { return LogSoftMax(a, axis, opts...) },
			func(xs [][]float64) []float64 { return logSoftMax(xs[0]) }, true},
		{"SoftMaxB", SoftMaxB, func(xs [][]float64) []float64 { return softMaxB(xs[0], xs[1]) }, false},
		{"LogSoftMaxB", LogSoftMaxB, func(xs [][]float64) []float64 { return logSoftMaxB(xs[0], xs[1]) }, false},
	}
	for _, op := range ops {
		for _, dt := range []Dtype{Float64, Float32} {
			for _, shape := range []Shape{{5}, {3, 4}, {4, 1}, {2, 3, 4}, {2, 3, 2, 3}} {
				for axis := -1; axis < len(shape); axis++ {
					for la, layoutA := range selByIdxLayouts {
						for lb, layoutB := range selByIdxLayouts {
							if op.unary && lb > 0 {
								break
							}
							for reuse := unsafe; reuse < len(selByIdxLayouts); reuse++ {
								if reuse >= 0 && !selByIdxLayouts[reuse].contiguous {
									continue
								}
								name := fmt.Sprintf("%v/%v/%v/axis %d/a=%v/b=%v/reuse=%d", op.name, dt, shape, axis, layoutA.name, layoutB.name, reuse)
								a := fill(selByIdxLayouts[la].make(shape, Of(dt)), 0)
								b := fill(selByIdxLayouts[lb].make(shape, Of(dt)), 5)
								if a.Dims() != len(shape) || b.Dims() != len(shape) {
									continue // slicing removed an axis with one element
								}
								valuesA, valuesB := selByIdxValues(a), selByIdxValues(b)
								var opts []FuncOpt
								var dest *Dense
								switch {
								case reuse == unsafe:
									dest = a
									opts = append(opts, UseUnsafe())
								case reuse != none:
									dest = fill(selByIdxLayouts[reuse].make(shape, Of(dt)), 9)
									opts = append(opts, WithReuse(dest))
								}
								got, err := op.f(a, b, axis, opts...)
								if err != nil {
									t.Fatalf("%v: %v", name, err)
								}
								want := along(shape, resolveAxis(axis, len(shape)), op.want, valuesA, valuesB)
								if !got.Shape().Eq(shape) || !isClose(selByIdxValues(got), want) {
									t.Errorf("%v: want %v, got %v", name, want, selByIdxValues(got))
								}
								if dest != nil && got != Tensor(dest) {
									t.Errorf("%v: the result was not written to the existing tensor", name)
								}
								// an unsafe operation writes the result to a
								aChanged := reuse != unsafe && !isClose(selByIdxValues(a), valuesA)
								if aChanged || !isClose(selByIdxValues(b), valuesB) {
									t.Errorf("%v: an operand changed", name)
								}
							}
						}
					}
				}
			}
		}
	}
}

// The tensor for the result can also be one of the operands, with any layout.
func TestSoftMax_reuseOperand(t *testing.T) {
	for _, layout := range selByIdxLayouts {
		if !layout.contiguous {
			continue
		}
		newT := func(first float64) *Dense { return selByIdxFill(layout.make(Shape{3, 2}, Of(Float64)), first) }
		want, err := SoftMax(newT(1), 0)
		if err != nil {
			t.Fatal(err)
		}
		x := newT(1)
		if _, err = SoftMax(x, 0, WithReuse(x)); err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(selByIdxValues(x)) != fmt.Sprint(selByIdxValues(want)) {
			t.Errorf("SoftMax, %v: want %v, got %v", layout.name, want, x)
		}
		if want, err = SoftMaxB(newT(1), newT(4), 0); err != nil {
			t.Fatal(err)
		}
		grad := newT(4)
		if _, err = SoftMaxB(newT(1), grad, 0, WithReuse(grad)); err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(selByIdxValues(grad)) != fmt.Sprint(selByIdxValues(want)) {
			t.Errorf("SoftMaxB, %v: want %v, got %v", layout.name, want, grad)
		}
	}
}

func TestSoftMax_incr(t *testing.T) {
	shape := Shape{2, 3, 4}
	for name, f := range map[string]func(a, b Tensor, opts ...FuncOpt) (Tensor, error){
		"SoftMax":     func(a, _ Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMax(a, 1, opts...) },
		"LogSoftMax":  func(a, _ Tensor, opts ...FuncOpt) (Tensor, error) { return LogSoftMax(a, -1, opts...) },
		"SoftMaxB":    func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMaxB(a, b, 1, opts...) },
		"LogSoftMaxB": func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return LogSoftMaxB(a, b, 2, opts...) },
	} {
		for _, dt := range []Dtype{Float32, Float64} {
			for _, layoutA := range selByIdxLayouts {
				for _, layoutI := range selByIdxLayouts {
					if !layoutI.contiguous {
						continue // no operation accepts these as increment tensors
					}
					for _, same := range []bool{false, true} {
						id := fmt.Sprintf("%v/%v/%v/incr=%v/incr is an operand=%v", name, dt, layoutA.name, layoutI.name, same)
						a := selByIdxFill(layoutA.make(shape, Of(dt)), 1)
						b := selByIdxFill(New(WithShape(shape...), Of(dt)), 2)
						incr := selByIdxFill(layoutI.make(shape, Of(dt)), 3)
						if same {
							if !layoutA.contiguous {
								continue
							}
							incr = a
						}
						result, err := f(a, b)
						if err != nil {
							t.Fatalf("%v: %v", id, err)
						}
						want := selByIdxValues(incr)
						for i, x := range selByIdxValues(result) {
							want[i] += x
						}
						got, err := f(a, b, WithIncr(incr))
						if err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						values := selByIdxValues(got)
						for i := range want {
							if math.Abs(values[i]-want[i]) > 1e-5*math.Max(1, math.Abs(want[i])) {
								t.Errorf("%v: want %v, got %v", id, want, values)
								break
							}
						}
						if got != Tensor(incr) {
							t.Errorf("%v: expected the tensor that was passed in", id)
						}
					}
				}
			}
		}
	}
}

func TestSoftMax_scalar(t *testing.T) {
	x := New(FromScalar(1.0))
	for name, f := range map[string]func() (Tensor, error){
		"SoftMax":     func() (Tensor, error) { return SoftMax(x, 0) },
		"LogSoftMax":  func() (Tensor, error) { return LogSoftMax(x, 0) },
		"SoftMaxB":    func() (Tensor, error) { return SoftMaxB(x, x, 0) },
		"LogSoftMaxB": func() (Tensor, error) { return LogSoftMaxB(x, x, 0) },
	} {
		if _, err := f(); err == nil {
			t.Errorf("%v: expected an error for a scalar", name)
		}
	}
}
