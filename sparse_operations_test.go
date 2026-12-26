package tensor

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// randomSparse returns a sparse matrix, and a dense tensor with the same elements.
func randomSparse(r *rand.Rand, shape Shape, colMajor bool) (*CS, *Dense) {
	var xs, ys []int
	vals := []float64{}
	dense := New(Of(Float64), WithShape(shape...))
	for _, i := range r.Perm(shape.TotalSize())[:r.Intn(shape.TotalSize()+1)] {
		x, y, v := i/shape[1], i%shape[1], float64(r.Intn(9)-4)
		xs, ys, vals = append(xs, x), append(ys, y), append(vals, v)
		if err := dense.SetAt(v, x, y); err != nil {
			panic(err)
		}
	}
	if colMajor {
		return CSCFromCoord(shape, xs, ys, vals), dense
	}
	return CSRFromCoord(shape, xs, ys, vals), dense
}

// assertSameElements checks every element. NaN is equal to NaN, and the sign of zero does not matter.
func assertSameElements(t *testing.T, name string, want, got Tensor) {
	t.Helper()
	require.True(t, want.Shape().Eq(got.Shape()), "%s: shape %v, want %v", name, got.Shape(), want.Shape())
	for i := 0; i < want.Shape()[0]; i++ {
		for j := 0; j < want.Shape()[1]; j++ {
			w, err := want.At(i, j)
			require.NoError(t, err, name)
			g, err := got.At(i, j)
			require.NoError(t, err, name)
			if wf, ok := w.(float64); ok && math.IsNaN(wf) && math.IsNaN(g.(float64)) {
				continue
			}
			require.Equal(t, w, g, "%s: element (%d, %d)", name, i, j)
		}
	}
}

// Every operation on a sparse matrix has the same result as on a dense tensor with the same elements.
func TestSparse_operations(t *testing.T) {
	binary := map[string]func(a, b interface{}, opts ...FuncOpt) (Tensor, error){
		"Add": Add, "Sub": Sub, "Mul": Mul, "Div": Div, "Pow": Pow, "Mod": Mod,
		"Lt": Lt, "Gt": Gt, "Lte": Lte, "Gte": Gte, "ElEq": ElEq, "ElNe": ElNe,
		"MinBetween": MinBetween, "MaxBetween": MaxBetween,
	}
	unary := map[string]func(a Tensor, opts ...FuncOpt) (Tensor, error){
		"Neg": Neg, "Inv": Inv, "Square": Square, "Cube": Cube, "Exp": Exp, "Tanh": Tanh, "Log": Log, "Log2": Log2,
		"Log10": Log10, "Sqrt": Sqrt, "Cbrt": Cbrt, "InvSqrt": InvSqrt, "Abs": Abs, "Sign": Sign,
		"Clamp": func(a Tensor, opts ...FuncOpt) (Tensor, error) { return Clamp(a, 1.0, 2.0, opts...) },
	}
	destinations := map[string]func() []FuncOpt{
		"new":   func() []FuncOpt { return nil },
		"reuse": func() []FuncOpt { return []FuncOpt{WithReuse(New(Of(Float64), WithShape(3, 4)))} },
		"incr": func() []FuncOpt {
			ones := New(Of(Float64), WithShape(3, 4))
			ones.Memset(1.0)
			return []FuncOpt{WithIncr(ones)}
		},
	}
	r := rand.New(rand.NewSource(1))
	shape := Shape{3, 4}
	for n := 0; n < 20; n++ {
		a, denseA := randomSparse(r, shape, n%2 == 0)
		b, denseB := randomSparse(r, shape, n%4 < 2)
		beforeA, beforeB := a.Clone().(*CS), b.Clone().(*CS)
		for dest, opts := range destinations {
			compare := func(name string, op func(a, b Tensor, opts ...FuncOpt) (Tensor, error)) {
				want, err := op(denseA, denseB, opts()...)
				require.NoError(t, err, name)
				for operands, ab := range map[string][2]Tensor{
					"sparse, sparse": {a, b}, "sparse, dense": {a, denseB}, "dense, sparse": {denseA, b},
				} {
					name := fmt.Sprintf("%s(%s) %s", name, operands, dest)
					got, err := op(ab[0], ab[1], opts()...)
					require.NoError(t, err, name)
					assertSameElements(t, name, want, got)
				}
			}
			for name, op := range binary {
				op := op
				compare(name, func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return op(a, b, opts...) })
				compare(name+" scalar", func(a, _ Tensor, opts ...FuncOpt) (Tensor, error) { return op(a, 2.0, opts...) })
				compare("scalar "+name, func(a, _ Tensor, opts ...FuncOpt) (Tensor, error) { return op(2.0, a, opts...) })
			}
			for name, op := range unary {
				op := op
				compare(name, func(a, _ Tensor, opts ...FuncOpt) (Tensor, error) { return op(a, opts...) })
			}
		}
		assert.True(t, beforeA.Eq(a), "the first operand changed")
		assert.True(t, beforeB.Eq(b), "the second operand changed")
	}
}

// The matrices have values at different coordinates, and another data order.
func TestSparse_disjoint(t *testing.T) {
	a := CSRFromCoord(Shape{2, 2}, []int{0, 1}, []int{0, 1}, []float64{1, 2})
	b := CSCFromCoord(Shape{2, 2}, []int{0, 1}, []int{1, 1}, []float64{3, 4})
	for name, x := range map[string]struct {
		op   func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
		want interface{}
	}{
		"Sub":        {Sub, []float64{1, -3, 0, -2}},
		"Mul":        {Mul, []float64{0, 0, 0, 8}},
		"Pow":        {Pow, []float64{1, 0, 1, 16}},
		"Lt":         {Lt, []bool{false, true, false, true}},
		"MaxBetween": {MaxBetween, []float64{1, 3, 0, 4}},
	} {
		got, err := x.op(a, b)
		require.NoError(t, err, name)
		if s, ok := got.(*CS); ok {
			got = s.Dense()
		}
		assert.Equal(t, x.want, got.Data(), name)
	}
}

func TestSparse_damagedGob(t *testing.T) {
	good := CSRFromCoord(Shape{2, 3}, []int{0, 1}, []int{1, 2}, []float64{5, 6})
	for name, damage := range map[string]func(*CS){
		"shape":             func(a *CS) { a.s = Shape{2} },
		"negative shape":    func(a *CS) { a.s = Shape{-1, 3} },
		"rows":              func(a *CS) { a.s = Shape{3, 3} },
		"index":             func(a *CS) { a.indices[0] = 3 },
		"negative index":    func(a *CS) { a.indices[0] = -1 },
		"number of indices": func(a *CS) { a.indices = a.indices[:1] },
		"pointer order":     func(a *CS) { a.indptr[1] = 9 },
		"last pointer":      func(a *CS) { a.indptr[2] = 1 },
	} {
		damaged := good.Clone().(*CS)
		damage(damaged)
		var buf bytes.Buffer
		require.NoError(t, gob.NewEncoder(&buf).Encode(damaged))
		loaded := good.Clone().(*CS)
		assert.Error(t, gob.NewDecoder(&buf).Decode(loaded), name)
		assert.True(t, good.Eq(loaded), "%s: the matrix changed", name)
	}
}

func TestSparse_unsafe(t *testing.T) {
	mk := func() *CS { return CSRFromCoord(Shape{2, 2}, []int{0, 1}, []int{1, 0}, []float64{4, 9}) }

	a := mk()
	res, err := Sqrt(a, UseUnsafe())
	require.NoError(t, err)
	assert.True(t, res == Tensor(a))
	assert.Equal(t, []float64{2, 3}, a.Data())

	// the result has nonzero elements where the matrix has none
	other := CSRFromCoord(Shape{2, 2}, []int{0}, []int{0}, []float64{1})
	for name, op := range map[string]func(a *CS) (Tensor, error){
		"Exp":          func(a *CS) (Tensor, error) { return Exp(a, UseUnsafe()) },
		"Add a scalar": func(a *CS) (Tensor, error) { return Add(a, 1.0, UseUnsafe()) },
		"Add dense":    func(a *CS) (Tensor, error) { return Add(a, mk().Dense(), UseUnsafe()) },
		"Add sparse":   func(a *CS) (Tensor, error) { return Add(a, other, UseUnsafe()) },
	} {
		a := mk()
		_, err := op(a)
		assert.Error(t, err, name)
		assert.True(t, mk().Eq(a), "%s changed the matrix", name)
	}
}

func TestSparse_products(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 10; n++ {
		a, denseA := randomSparse(r, Shape{3, 4}, n%2 == 0)
		b, denseB := randomSparse(r, Shape{4, 2}, n%4 < 2)
		want, err := MatMul(denseA, denseB)
		require.NoError(t, err)
		for name, ab := range map[string][2]Tensor{
			"sparse, sparse": {a, b}, "sparse, dense": {a, denseB}, "dense, sparse": {denseA, b},
		} {
			got, err := MatMul(ab[0], ab[1])
			require.NoError(t, err, name)
			assertSameElements(t, name, want, got)
		}

		want, err = Contract(denseA, denseB, []int{1}, []int{0})
		require.NoError(t, err)
		contracted, err := Contract(a, b, []int{1}, []int{0})
		require.NoError(t, err)
		assertSameElements(t, "Contract", want, contracted)

		wantTrace, err := StdEng{}.Trace(denseA)
		require.NoError(t, err)
		trace, err := StdEng{}.Trace(a)
		require.NoError(t, err)
		assert.Equal(t, wantTrace, trace)

		vector := New(WithShape(4), WithBacking([]float64{1, 2, 3, 4}))
		want, err = MatVecMul(denseA, vector)
		require.NoError(t, err)
		got, err := MatVecMul(a, vector)
		require.NoError(t, err)
		assert.Equal(t, want.Data(), got.Data())
	}
}

func TestSparse_conversions(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 20; n++ {
		for _, colMajor := range []bool{false, true} {
			a, dense := randomSparse(r, Shape{3, 4}, colMajor)
			assertSameElements(t, "Dense", dense, a.Dense())
			assertSameElements(t, "At", dense, a)

			b := a.Clone().(*CS)
			b.AsCSR()
			assert.True(t, b.DataOrder().IsRowMajor())
			assertSameElements(t, "AsCSR", dense, b)
			b.AsCSC()
			assert.True(t, b.DataOrder().IsColMajor())
			assertSameElements(t, "AsCSC", dense, b.Dense())

			var buf bytes.Buffer
			require.NoError(t, gob.NewEncoder(&buf).Encode(a))
			loaded := new(CS)
			require.NoError(t, gob.NewDecoder(&buf).Decode(loaded))
			assert.True(t, a.Eq(loaded))
			assertSameElements(t, "gob", dense, loaded.Dense())
			_, err := Neg(loaded)
			assert.NoError(t, err)
		}
	}
}

func TestSparse_transpose(t *testing.T) {
	a, dense := randomSparse(rand.New(rand.NewSource(1)), Shape{3, 4}, false)
	before := a.Clone()
	want, err := Transpose(dense)
	require.NoError(t, err)
	for name, f := range map[string]func(Tensor, ...int) (Tensor, error){"T": T, "Transpose": Transpose} {
		got, err := f(a)
		require.NoError(t, err)
		assertSameElements(t, name, want, got)
		assert.True(t, a.Eq(before), "%s changed the matrix", name)
	}

	copied := New(Of(Float64), WithShape(3, 4))
	require.NoError(t, Copy(copied, a))
	assertSameElements(t, "Copy", dense, copied)

	_, err = Concat(0, a, a)
	assert.Error(t, err)
}

func TestSparse_create(t *testing.T) {
	shape, xs, ys, vals := Shape{2, 3}, []int{1, 0, 1}, []int{2, 1, 0}, []float64{5, 6, 7}
	for name, create := range map[string]func(Shape, []int, []int, interface{}) *CS{"CSR": CSRFromCoord, "CSC": CSCFromCoord} {
		a := create(shape, xs, ys, vals)
		require.NoError(t, a.T())
		_, err := Neg(a, UseUnsafe())
		require.NoError(t, err)
		assert.Equal(t, Shape{2, 3}, shape, name)
		assert.Equal(t, []int{1, 0, 1}, xs, name)
		assert.Equal(t, []int{2, 1, 0}, ys, name)
		assert.Equal(t, []float64{5, 6, 7}, vals, name)

		repeated := create(shape, []int{1, 0, 1}, []int{2, 0, 2}, []float32{5, 1, 6})
		assert.Equal(t, []float32{1, 0, 0, 0, 0, 11}, repeated.Dense().Data(), name)
		assert.Equal(t, 2, repeated.NonZeroes(), name)

		empty := create(shape, nil, nil, []float64{})
		assert.Equal(t, make([]float64, 6), empty.Dense().Data(), name)

		for problem, f := range map[string]func(){
			"negative":        func() { create(shape, []int{-1}, []int{0}, []float64{1}) },
			"outside":         func() { create(shape, []int{0}, []int{3}, []float64{1}) },
			"lengths":         func() { create(shape, []int{0}, []int{0, 1}, []float64{1, 2}) },
			"dimensions":      func() { create(Shape{2}, []int{0}, []int{0}, []float64{1}) },
			"repeated string": func() { create(shape, []int{0, 0}, []int{0, 0}, []string{"a", "b"}) },
		} {
			assert.Panics(t, f, "%s %s", name, problem)
		}
	}
	assert.Equal(t, "CSR (2, 3) [(0, 1): 6, (1, 0): 7, (1, 2): 5]", fmt.Sprint(CSRFromCoord(shape, xs, ys, vals)))
}

func TestFlatSparseIterator_reverse(t *testing.T) {
	it := CSRFromCoord(Shape{2, 3}, []int{1, 0, 1}, []int{2, 1, 0}, []float64{5, 6, 7}).Iterator()
	it.SetReverse()
	var got []int
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		got = append(got, i)
	}
	assert.Equal(t, []int{2, -1, 1, -1, 0, -1}, got)
}
