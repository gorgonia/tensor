package tensor

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

// linalgLayouts makes tensors of a shape, whose elements are laid out in memory in different ways. outer is the tensor
// that the memory belongs to.
var linalgLayouts = []struct {
	name string
	make func(shape Shape, opts ...ConsOpt) (T, outer *Dense)
}{
	{"rowMajor", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T = New(append(opts, WithShape(shape...))...)
		return T, T
	}},
	{"colMajor", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T = New(append(opts, WithShape(shape...), AsFortran(nil))...)
		return T, T
	}},
	{"transposed", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T = New(append(opts, WithShape(reversedShape(shape)...))...)
		return mustT(T), T
	}},
	{"transposedColMajor", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T = New(append(opts, WithShape(reversedShape(shape)...), AsFortran(nil))...)
		return mustT(T), T
	}},
	{"view", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) { return viewOfLarger(shape, 1, opts...) }},
	{"viewWithStep", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) { return viewOfLarger(shape, 2, opts...) }},
	{"viewColMajor", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		return viewOfLarger(shape, 1, append(opts, AsFortran(nil))...)
	}},
	{"transposedView", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T, outer = viewOfLarger(reversedShape(shape), 1, opts...)
		return mustT(T), outer
	}},
	{"transposedViewWithStep", func(shape Shape, opts ...ConsOpt) (T, outer *Dense) {
		T, outer = viewOfLarger(reversedShape(shape), 2, opts...)
		return mustT(T), outer
	}},
}

func reversedShape(shape Shape) Shape {
	retVal := make(Shape, len(shape))
	for i := range shape {
		retVal[i] = shape[len(shape)-1-i]
	}
	return retVal
}

func mustT(T *Dense) *Dense {
	if T.Dims() > 1 {
		if err := T.T(); err != nil {
			panic(err)
		}
	}
	return T
}

// viewOfLarger returns a view of a tensor that is larger along all the axes, and has one more axis. A vector is a column.
func viewOfLarger(shape Shape, step int, opts ...ConsOpt) (T, outer *Dense) {
	larger := make(Shape, len(shape), len(shape)+1)
	slices := make([]Slice, len(shape), len(shape)+1)
	for i, dim := range shape {
		larger[i] = dim*step + 2
		slices[i] = makeRS(1, 1+dim*step, step)
	}
	if len(shape) == 1 {
		larger = append(larger, 3)
		slices = append(slices, ss(1))
	}
	outer = New(append(opts, WithShape(larger...))...)
	view, err := outer.Slice(slices...)
	if err != nil {
		panic(err)
	}
	return view.(*Dense), outer
}

func eachCoord(shape Shape, fn func(coord []int)) {
	for i := 0; i < shape.TotalSize(); i++ {
		coord, err := Itol(i, shape, shape.CalcStrides())
		if err != nil {
			panic(err)
		}
		fn(coord)
	}
}

// linalgValues are the elements of a tensor in row major order. For the complex types, they have an imaginary part.
func linalgValues(T Tensor) (retVal []complex128) {
	eachCoord(T.Shape(), func(coord []int) {
		x, err := T.At(coord...)
		if err != nil {
			panic(err)
		}
		v := reflect.ValueOf(x)
		if v.CanComplex() {
			retVal = append(retVal, v.Complex())
		} else {
			retVal = append(retVal, complex(v.Float(), 0))
		}
	})
	return retVal
}

// linalgValue converts x to a type. If it is not a complex type, the imaginary part is ignored.
func linalgValue(dt Dtype, x complex128) interface{} {
	switch dt {
	case Float64:
		return real(x)
	case Float32:
		return float32(real(x))
	case Complex64:
		return complex64(x)
	}
	return x
}

func setLinalgValue(T *Dense, x complex128, coord ...int) {
	if err := T.SetAt(linalgValue(T.Dtype(), x), coord...); err != nil {
		panic(err)
	}
}

type linalgOperand struct {
	T, outer *Dense
	values   []complex128
	raw      []byte
}

// changed describes how the operand is different from when it was made.
func (o *linalgOperand) changed(shape Shape) string {
	switch {
	case !o.T.Shape().Eq(shape):
		return fmt.Sprintf("the shape changed from %v to %v", shape, o.T.Shape())
	case string(o.raw) != string(o.outer.byteSlice()):
		return "its memory changed"
	case !reflect.DeepEqual(o.values, linalgValues(o.T)):
		return "its elements changed"
	}
	return ""
}

func TestLinalg_layouts(t *testing.T) {
	const m, k, n = 4, 3, 5
	// the result has to be the sum over i of the products of the elements of a and b
	matMul := func(m, k, n int) func(a, b []complex128) []complex128 {
		return func(a, b []complex128) []complex128 {
			retVal := make([]complex128, m*n)
			for r := 0; r < m; r++ {
				for c := 0; c < n; c++ {
					for i := 0; i < k; i++ {
						retVal[r*n+c] += a[r*k+i] * b[i*n+c]
					}
				}
			}
			return retVal
		}
	}
	dot := func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return Dot(a, b, opts...) }
	ops := []struct {
		name    string
		a, b, c Shape
		f       func(a, b Tensor, opts ...FuncOpt) (Tensor, error)
		want    func(a, b []complex128) []complex128
		noReuse bool
		complex bool // whether the operation supports complex numbers
	}{
		{"MatMul", Shape{m, k}, Shape{k, n}, Shape{m, n}, MatMul, matMul(m, k, n), false, true},
		{"MatMul with a column", Shape{m, k}, Shape{k, 1}, Shape{m, 1}, MatMul, matMul(m, k, 1), false, true},
		{"MatMul with a row", Shape{1, k}, Shape{k, n}, Shape{1, n}, MatMul, matMul(1, k, n), false, true},
		{"MatVecMul", Shape{m, k}, Shape{k}, Shape{m}, MatVecMul, matMul(m, k, 1), false, true},
		{"Dot vector and matrix", Shape{k}, Shape{k, n}, Shape{n}, dot, matMul(1, k, n), false, false},
		{"Outer", Shape{m}, Shape{n}, Shape{m, n}, Outer, matMul(m, 1, n), false, true},
		{"Inner", Shape{k}, Shape{k}, ScalarShape(), func(a, b Tensor, opts ...FuncOpt) (Tensor, error) {
			x, err := Inner(a, b)
			if err != nil {
				return nil, err
			}
			return New(FromScalar(x)), nil
		}, matMul(1, k, 1), true, true},
		{"Dot vectors", Shape{k}, Shape{k}, ScalarShape(), dot, matMul(1, k, 1), true, false},
		{"TensorMul", Shape{2, 2, k}, Shape{k, n}, Shape{2, 2, n}, func(a, b Tensor, opts ...FuncOpt) (Tensor, error) {
			return Contract(a, b, []int{2}, []int{0})
		}, matMul(4, k, n), true, false},
	}
	engines := []struct {
		dt Dtype
		e  Engine
	}{{Float64, StdEng{}}, {Float64, Float64Engine{}}, {Float32, StdEng{}}, {Float32, Float32Engine{}}, {Complex64, StdEng{}}, {Complex128, StdEng{}}}

	for _, engine := range engines {
		isComplex := engine.dt == Complex64 || engine.dt == Complex128
		// operand makes a tensor, and fills the memory around it with values that are noticed if they are used
		operand := func(layout int, shape Shape, seed int) *linalgOperand {
			T, outer := linalgLayouts[layout].make(shape, Of(engine.dt), WithEngine(engine.e))
			if T.Dims() != shape.Dims() {
				return nil // slicing removed an axis with one element
			}
			for i := 0; i < outer.len(); i++ {
				outer.Set(i, linalgValue(engine.dt, 100))
			}
			eachCoord(shape, func(coord []int) {
				seed++
				setLinalgValue(T, complex(float64(seed*7%13)-6, float64(seed%5)-2), coord...)
			})
			return &linalgOperand{T, outer, linalgValues(T), append([]byte(nil), outer.byteSlice()...)}
		}
		for _, op := range ops {
			if isComplex && !op.complex {
				continue
			}
			// check runs the operation, and returns what is wrong. ok is false if the layouts do not exist for the shapes
			check := func(la, lb, lc int) (problems []string, ok bool) {
				defer func() {
					if r := recover(); r != nil {
						problems, ok = append(problems, fmt.Sprintf("panic: %v", r)), true
					}
				}()
				a, b := operand(la, op.a, 0), operand(lb, op.b, 50)
				if a == nil || b == nil {
					return nil, false
				}
				var opts []FuncOpt
				var c *linalgOperand
				if lc >= 0 {
					if c = operand(lc, op.c, 90); c == nil {
						return nil, false
					}
					opts = append(opts, WithReuse(c.T))
				}
				ret, err := op.f(a.T, b.T, opts...)
				if err != nil {
					return []string{err.Error()}, true
				}
				want := op.want(a.values, b.values)
				if got := linalgValues(ret); !linalgClose(got, want) {
					problems = append(problems, fmt.Sprintf("want %v, got %v", want, got))
				}
				if s := a.changed(op.a); s != "" {
					problems = append(problems, "a: "+s)
				}
				if s := b.changed(op.b); s != "" {
					problems = append(problems, "b: "+s)
				}
				if c == nil {
					return problems, true
				}
				if got := linalgValues(c.T); !linalgClose(got, want) {
					problems = append(problems, fmt.Sprintf("want %v in the tensor for the result, got %v", want, got))
				}
				if c.outer.len() == op.c.TotalSize() {
					return problems, true
				}
				// put the original elements back, to see if something else changed
				var i int
				eachCoord(op.c, func(coord []int) {
					setLinalgValue(c.T, c.values[i], coord...)
					i++
				})
				if s := c.changed(op.c); s != "" {
					problems = append(problems, "outside of the result: "+s)
				}
				return problems, true
			}
			t.Run(fmt.Sprintf("%T/%v/%v", engine.e, engine.dt, op.name), func(t *testing.T) {
				var failed, total int
				for la := range linalgLayouts {
					for lb := range linalgLayouts {
						for lc := -1; lc < len(linalgLayouts) && (lc < 0 || !op.noReuse); lc++ {
							problems, ok := check(la, lb, lc)
							if !ok {
								continue
							}
							total++
							if len(problems) == 0 {
								continue
							}
							if failed++; failed <= 5 {
								reuse := "none"
								if lc >= 0 {
									reuse = linalgLayouts[lc].name
								}
								t.Errorf("a %v, b %v, reuse %v: %v", linalgLayouts[la].name, linalgLayouts[lb].name, reuse, problems)
							}
						}
					}
				}
				if total == 0 {
					t.Error("no combinations were tested")
				}
				if failed > 0 {
					t.Errorf("%d of %d combinations failed", failed, total)
				}
			})
		}
	}
}

func linalgClose(a, b []complex128) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if d := a[i] - b[i]; math.Abs(real(d)) > 1e-3 || math.Abs(imag(d)) > 1e-3 {
			return false
		}
	}
	return true
}

// The tensor for the result can also be one of the operands.
func TestLinalg_reuseOperand(t *testing.T) {
	newT := func() *Dense { return New(WithShape(2, 2), WithBacking([]float64{1, 2, 3, 4})) }
	for i, want := range [][]float64{{7, 10, 15, 22}, {7, 10, 15, 22}} {
		a, b := newT(), newT()
		reuse := []*Dense{a, b}[i]
		if _, err := MatMul(a, b, WithReuse(reuse)); err != nil {
			t.Fatal(err)
		}
		if got := reuse.Data(); !reflect.DeepEqual(got, want) {
			t.Errorf("MatMul: want %v, got %v", want, got)
		}
	}
	x := New(WithBacking([]float64{1, 2}))
	if _, err := MatVecMul(newT(), x, WithReuse(x)); err != nil {
		t.Fatal(err)
	}
	if want := []float64{5, 11}; !reflect.DeepEqual(x.Data(), want) {
		t.Errorf("MatVecMul: want %v, got %v", want, x.Data())
	}
}

func TestDense_Norm_layouts(t *testing.T) {
	for _, layout := range linalgLayouts {
		for _, shape := range []Shape{{4}, {4, 3}} {
			t.Run(fmt.Sprintf("%v/%v", layout.name, shape), func(t *testing.T) {
				T, outer := layout.make(shape, Of(Float64))
				outer.Memset(100.0)
				var i, sum float64
				eachCoord(shape, func(coord []int) {
					i++
					sum += i * i
					setLinalgValue(T, complex(i, 0), coord...)
				})
				got, err := T.Norm(UnorderedNorm())
				if err != nil {
					t.Fatal(err)
				}
				if want := math.Sqrt(sum); math.Abs(got.ScalarValue().(float64)-want) > 1e-9 {
					t.Errorf("want %v, got %v", want, got)
				}
				if !T.Shape().Eq(shape) {
					t.Errorf("the shape changed to %v", T.Shape())
				}
			})
		}
	}
}

// A view that cannot be reshaped is not a valid tensor for a result with another shape.
func TestLinalg_reuseShape(t *testing.T) {
	outer := New(WithShape(4, 4), Of(Float64))
	view, err := outer.Slice(nil, makeRS(1, 3)) // (4, 2)
	if err != nil {
		t.Fatal(err)
	}
	a, b := New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6))), New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12)))
	if _, err = MatMul(a, b, WithReuse(view)); err == nil {
		t.Error("expected an error")
	}
	for i, x := range outer.Float64s() {
		if x != 0 {
			t.Errorf("element %d changed to %v", i, x)
		}
	}
}
