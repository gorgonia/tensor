package tensor

import (
	"fmt"
	"reflect"
	"runtime"
	"sync/atomic"
	"testing"
)

func TestForEachRow(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	for _, tc := range []struct{ rows, rowSize int }{
		{0, 10}, {10, 0}, {1, 1}, {7, 3}, {1, 5 * minRowsChunk}, {3, minRowsChunk}, {5, minRowsChunk}, {minRowsChunk + 1, 7},
	} {
		calls := make([]int32, tc.rows)
		StdEng{}.forEachRow(tc.rows, tc.rowSize, func(row int) { atomic.AddInt32(&calls[row], 1) })
		for row, n := range calls {
			if n != 1 {
				t.Errorf("%d rows of %d: row %d was processed %d times", tc.rows, tc.rowSize, row, n)
			}
		}
	}
}

// Every row has to have the same result as when it is the only one, no matter how the rows are split.
func TestSoftMax_chunks(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	ops := []struct {
		name string
		fn   func(x, grad Tensor, axis int) (Tensor, error)
	}{
		{"SoftMax", func(x, _ Tensor, axis int) (Tensor, error) { return SoftMax(x, axis) }},
		{"LogSoftMax", func(x, _ Tensor, axis int) (Tensor, error) { return LogSoftMax(x, axis) }},
		{"SoftMaxB", func(x, grad Tensor, axis int) (Tensor, error) { return SoftMaxB(x, grad, axis) }},
		{"LogSoftMaxB", func(x, grad Tensor, axis int) (Tensor, error) { return LogSoftMaxB(x, grad, axis) }},
	}
	shape := Shape{1003, 17}
	for _, dt := range []Dtype{Float32, Float64} {
		for _, op := range ops {
			for axis := range shape {
				t.Run(fmt.Sprintf("%v/%v/axis%d", op.name, dt, axis), func(t *testing.T) {
					x, grad := benchDense(dt, shape...), benchDense(dt, shape...)
					if err := grad.Memset(grad.Get(5)); err != nil {
						t.Fatal(err)
					}
					for i := 0; i < grad.Size(); i += 3 {
						grad.Set(i, x.Get(i))
					}
					got, err := op.fn(x, grad, axis)
					if err != nil {
						t.Fatal(err)
					}
					other := 1 - axis
					for row := 0; row < shape[other]; row++ {
						slices := make([]Slice, 2)
						slices[other] = makeRS(row, row+1)
						part := func(T Tensor) Tensor {
							sliced, err := T.Slice(slices...)
							if err != nil {
								t.Fatal(err)
							}
							ret := sliced.Materialize().(*Dense)
							rowShape := Shape{1, 1}
							rowShape[axis] = shape[axis]
							if err = ret.Reshape(rowShape...); err != nil {
								t.Fatal(err)
							}
							return ret
						}
						want, err := op.fn(part(x), part(grad), axis)
						if err != nil {
							t.Fatal(err)
						}
						if gotRow := part(got); !reflect.DeepEqual(gotRow.Data(), want.Data()) {
							t.Fatalf("row %d: want %v, got %v", row, want.Data(), gotRow.Data())
						}
					}
				})
			}
		}
	}
}
