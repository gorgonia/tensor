package tensor

import (
	"bytes"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

// Operations that only read their operands can run at the same time. Run with the race detector.
func TestConcurrentReads(t *testing.T) {
	const n = 12
	layouts := map[string]func() *Dense{
		"row major": func() *Dense { return New(WithShape(n, n), WithBacking(Range(Float64, 1, n*n+1))) },
		"col major": func() *Dense { return New(WithShape(n, n), AsFortran(Range(Float64, 1, n*n+1))) },
		"slice": func() *Dense {
			T, err := New(WithShape(n+2, n+3), WithBacking(Range(Float64, 1, (n+2)*(n+3)+1))).Slice(makeRS(1, n+1), makeRS(2, n+2))
			require.NoError(t, err)
			return T.(*Dense)
		},
		"transposed": func() *Dense {
			T := New(WithShape(n, n), WithBacking(Range(Float64, 1, n*n+1)))
			require.NoError(t, T.T())
			return T
		},
		"masked": func() *Dense {
			T := New(WithShape(n, n), WithBacking(Range(Float64, 1, n*n+1)))
			require.NoError(t, T.MaskedEqual(3.0))
			return T
		},
	}
	ops := map[string]func(T *Dense) (interface{}, error){
		"Add":       func(T *Dense) (interface{}, error) { return Add(T, T) },
		"Mul 2":     func(T *Dense) (interface{}, error) { return Mul(T, 2.0) },
		"Gt":        func(T *Dense) (interface{}, error) { return Gt(T, T) },
		"Max":       func(T *Dense) (interface{}, error) { return MaxBetween(T, 5.0) },
		"Sqrt":      func(T *Dense) (interface{}, error) { return Sqrt(T) },
		"Clamp":     func(T *Dense) (interface{}, error) { return Clamp(T, 2.0, 9.0) },
		"Sum":       func(T *Dense) (interface{}, error) { return T.Sum() },
		"Sum 0":     func(T *Dense) (interface{}, error) { return T.Sum(0) },
		"Max 1":     func(T *Dense) (interface{}, error) { return T.Max(1) },
		"Argmax":    func(T *Dense) (interface{}, error) { return T.Argmax(1) },
		"SoftMax":   func(T *Dense) (interface{}, error) { return SoftMax(T, 0) },
		"MatMul":    func(T *Dense) (interface{}, error) { return MatMul(T, T) },
		"TensorMul": func(T *Dense) (interface{}, error) { return T.TensorMul(T, []int{1}, []int{0}) },
		"Dot":       func(T *Dense) (interface{}, error) { return Dot(T, T) },
		"Contract":  func(T *Dense) (interface{}, error) { return Contract(T, T, []int{0}, []int{0}) },
		"Trace":     func(T *Dense) (interface{}, error) { return T.Trace() },
		"SVD":       func(T *Dense) (interface{}, error) { s, _, _, err := T.SVD(true, true); return s, err },
		"Norm":      func(T *Dense) (interface{}, error) { return T.Norm(UnorderedNorm()) },
		"Norm 2":    func(T *Dense) (interface{}, error) { return T.Norm(Norm(2)) },
		"Norm 1":    func(T *Dense) (interface{}, error) { return T.Norm(Norm(1), 0) },
		"Slice":     func(T *Dense) (interface{}, error) { return T.Slice(makeRS(1, 3), nil) },
		"SafeT":     func(T *Dense) (interface{}, error) { return T.SafeT() },
		"Transpose": func(T *Dense) (interface{}, error) { return Transpose(T) },
		"RollAxis":  func(T *Dense) (interface{}, error) { return T.RollAxis(1, 0, true) },
		"Clone":     func(T *Dense) (interface{}, error) { return T.Clone(), nil },
		"Material":  func(T *Dense) (interface{}, error) { return T.Materialize(), nil },
		"Repeat":    func(T *Dense) (interface{}, error) { return Repeat(T, 0, 2) },
		"Concat":    func(T *Dense) (interface{}, error) { return Concat(1, T, T) },
		"Stack":     func(T *Dense) (interface{}, error) { return Stack(1, T, T) },
		"Narrow":    func(T *Dense) (interface{}, error) { return Narrow(T, 0, 1, 3) },
		"Diag":      func(T *Dense) (interface{}, error) { return Diag(T) },
		"Apply":     func(T *Dense) (interface{}, error) { return T.Apply(func(x float64) float64 { return x + 1 }) },
		"Reduce": func(T *Dense) (interface{}, error) {
			return T.Reduce(func(a, b float64) float64 { return a + b }, 1, 0.0)
		},
		"Eq":        func(T *Dense) (interface{}, error) { return T.Eq(T.Clone()), nil },
		"Filled":    func(T *Dense) (interface{}, error) { return T.Filled() },
		"Count":     func(T *Dense) (interface{}, error) { return T.MaskedCount(0), nil },
		"At":        func(T *Dense) (interface{}, error) { return T.At(1, 2) },
		"Print":     func(T *Dense) (interface{}, error) { return fmt.Sprintf("%v %#v %+s", T, T, T), nil },
		"ToMat64":   func(T *Dense) (interface{}, error) { return ToMat64(T) },
		"ByIndices": func(T *Dense) (interface{}, error) { return ByIndices(T, New(WithBacking([]int{1, 0, 3})), 1) },
		"FMA":       func(T *Dense) (interface{}, error) { return FMA(T, 2.0, New(Of(Float64), WithShape(n, n))) }, // the result is written to y
		"Gob":       func(T *Dense) (interface{}, error) { return T.GobEncode() },
		"FB":        func(T *Dense) (interface{}, error) { return T.FBEncode() },
		"PB":        func(T *Dense) (interface{}, error) { return T.PBEncode() },
		"Npy":       func(T *Dense) (interface{}, error) { var b bytes.Buffer; return nil, T.WriteNpy(&b) },
		"CSV":       func(T *Dense) (interface{}, error) { var b bytes.Buffer; return nil, T.WriteCSV(&b) },
		"Iterate": func(T *Dense) (interface{}, error) {
			it, n := T.Iterator(), 0
			for _, err := it.Next(); err == nil; _, err = it.Next() {
				n++
			}
			return n, nil
		},
	}
	for layout, mk := range layouts {
		for name, op := range ops {
			t.Run(name+" of "+layout, func(t *testing.T) {
				T := mk()
				want, wantErr := op(mk())
				var wg sync.WaitGroup
				for i := 0; i < 4; i++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						for j := 0; j < 5; j++ {
							got, err := op(T)
							if (err == nil) != (wantErr == nil) || wantErr == nil && fmt.Sprint(got) != fmt.Sprint(want) {
								t.Errorf("got %v, %v instead of %v, %v", got, err, want, wantErr)
								return
							}
						}
					}()
				}
				wg.Wait()
			})
		}

		// different operations at the same time, which share the pools of tensors, shapes and memory
		t.Run("everything of "+layout, func(t *testing.T) {
			T := mk()
			want := make(map[string]string)
			for name, op := range ops {
				got, err := op(mk())
				want[name] = fmt.Sprint(got, err != nil)
			}
			var wg sync.WaitGroup
			for i := 0; i < 8; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for j := 0; j < 5; j++ {
						for name, op := range ops { // in another order each time
							got, err := op(T)
							if s := fmt.Sprint(got, err != nil); s != want[name] {
								t.Errorf("%s: got %s (%v) instead of %s", name, s, err, want[name])
								return
							}
						}
					}
				}()
			}
			wg.Wait()
		})
	}
}
