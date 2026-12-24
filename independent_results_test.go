package tensor

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Results are new tensors: changing them does not change the operand, even if there was nothing to do.
func TestIndependentResults(t *testing.T) {
	ones := func(n int) *Dense {
		x := New(WithShape(n, 1), Of(Float64))
		if err := x.Memset(1.0); err != nil {
			t.Fatal(err)
		}
		return x
	}
	ops := map[string]func(d *Dense) (Tensor, error){
		"Sum":                    func(d *Dense) (Tensor, error) { return Sum(d) },
		"Sum along an axis":      func(d *Dense) (Tensor, error) { return Sum(d, 0) },
		"Max":                    func(d *Dense) (Tensor, error) { return d.Max(1) },
		"Argmax":                 func(d *Dense) (Tensor, error) { return Argmax(d, 0) },
		"Reduce":                 func(d *Dense) (Tensor, error) { return d.Reduce(func(a, b float64) float64 { return a + b }, 0, 0.0) },
		"Norm":                   func(d *Dense) (Tensor, error) { return d.Norm(Norm(2)) },
		"Norm along an axis":     func(d *Dense) (Tensor, error) { return d.Norm(Norm(2), 0) },
		"Concat of one":          func(d *Dense) (Tensor, error) { return Concat(0, d) },
		"Dense.Concat of one":    func(d *Dense) (Tensor, error) { return d.Concat(0) },
		"Stack of one":           func(d *Dense) (Tensor, error) { return Stack(0, d) },
		"Hstack of one":          func(d *Dense) (Tensor, error) { return d.Hstack() },
		"Vstack of one":          func(d *Dense) (Tensor, error) { return d.Vstack() },
		"Repeat once":            func(d *Dense) (Tensor, error) { return Repeat(d, 0, 1) },
		"Transpose":              func(d *Dense) (Tensor, error) { return Transpose(d) },
		"Transpose to same axes": func(d *Dense) (Tensor, error) { return Transpose(d, 0, 1) },
		"SafeT":                  func(d *Dense) (Tensor, error) { return d.SafeT() },
		"SafeT to same axes":     func(d *Dense) (Tensor, error) { return d.SafeT(0, 1) },
		"RollAxis":               func(d *Dense) (Tensor, error) { return d.RollAxis(1, 0, true) },
		"RollAxis to same axes":  func(d *Dense) (Tensor, error) { return d.RollAxis(0, 0, true) },
		"Diag":                   func(d *Dense) (Tensor, error) { return Diag(d) },
		"Clone":                  func(d *Dense) (Tensor, error) { return d.Clone().(Tensor), nil },
		"Clamp":                  func(d *Dense) (Tensor, error) { return Clamp(d, -100.0, 100.0) },
		"Add":                    func(d *Dense) (Tensor, error) { return Add(d, 0.0) },
		"Pow":                    func(d *Dense) (Tensor, error) { return Pow(d, 1.0) },
		"Abs":                    func(d *Dense) (Tensor, error) { return Abs(d) },
		"MaxBetween":             func(d *Dense) (Tensor, error) { return MaxBetween(d, d) },
		"Gt":                     func(d *Dense) (Tensor, error) { return Gt(d, 0.0, AsSameType()) },
		"SoftMax":                func(d *Dense) (Tensor, error) { return SoftMax(d, 0) },
		"Apply":                  func(d *Dense) (Tensor, error) { return d.Apply(func(x float64) float64 { return x }) },
		"MatMul":                 func(d *Dense) (Tensor, error) { return MatMul(d, ones(d.Shape()[1])) },
		"Contract":               func(d *Dense) (Tensor, error) { return Contract(d, ones(d.Shape()[0]), []int{0}, []int{0}) },
		"Dot with a scalar":      func(d *Dense) (Tensor, error) { return Dot(d, New(FromScalar(1.0))) },
		"Filled": func(d *Dense) (Tensor, error) {
			x, err := d.Filled()
			if err != nil {
				return nil, err
			}
			return x.(Tensor), nil
		},
	}
	r := rand.New(rand.NewSource(1))
	for name, op := range ops {
		for _, shape := range []Shape{{3, 4}, {1, 4}, {3, 1}, {1, 1}} {
			for i := 0; i < 30; i++ {
				d := randomLayout(t, r, shape)
				state := func() string { return fmt.Sprint(d.Shape(), d.Strides(), d.mask, d.Data()) }
				before := state()
				ret, err := op(d)
				require.NoError(t, err, "%s of shape %v", name, shape)
				if ret == Tensor(d) {
					t.Fatalf("%s of shape %v returned its operand", name, shape)
				}
				result := ret.(*Dense)
				if !result.IsMasked() { // most results of masked tensors have a mask
					result.ResetMask(false)
				}
				for i := range result.mask {
					result.mask[i] = !result.mask[i]
				}
				require.NoError(t, result.Memset(linalgOrInt(result.t, 90)))
				for i := range result.shape {
					result.shape[i], result.strides[i] = 55, 77
				}
				assert.Equal(t, before, state(), "%s of shape %v", name, shape)
			}
		}
	}
}

// The only operand is copied with its values, whatever its layout is.
func TestConcat_one(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for i := 0; i < 50; i++ {
		x := randomLayout(t, r, Shape{3, 4})
		for axis := -2; axis < 2; axis++ {
			got, err := Concat(axis, x)
			require.NoError(t, err)
			assert.Equal(t, Shape{3, 4}, got.Shape())
			for _, coord := range visitedCoords(Shape{3, 4}) {
				at, y := indexIn(x, coord), got.(*Dense)
				assert.Equal(t, x.Get(at), y.Get(indexIn(y, coord)))
				assert.Equal(t, x.IsMasked() && x.mask[at], y.IsMasked() && y.mask[indexIn(y, coord)])
			}
		}
		_, err := Concat(2, x)
		assert.Error(t, err)
	}
}

func TestConcat_oneSparse(t *testing.T) {
	x := NewCSR([]int{0, 2}, []int{0, 1, 2}, []float64{1, 2}, WithShape(2, 3))
	got, err := Concat(0, x)
	require.NoError(t, err)
	assert.True(t, got != Tensor(x))
	assert.Equal(t, x.Dense().Data(), got.(*CS).Dense().Data())
	assert.Equal(t, Shape{2, 3}, got.Shape())
	_, err = Concat(2, x)
	assert.Error(t, err)
}

func linalgOrInt(dt Dtype, x int) interface{} {
	if dt == Int {
		return x
	}
	return linalgValue(dt, complex(float64(x), 0))
}
