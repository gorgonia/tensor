package tensor

import (
	"fmt"
	"testing"
)

// benchDense creates a tensor filled with small, deterministic, non-zero values, so that runs can be compared.
func benchDense(dt Dtype, shape ...int) *Dense {
	const period = 97
	size := Shape(shape).TotalSize()
	switch dt {
	case Float32:
		backing := make([]float32, size)
		for i := range backing {
			backing[i] = float32(i*31%period+1) / period
		}
		return New(WithShape(shape...), WithBacking(backing))
	case Float64:
		backing := make([]float64, size)
		for i := range backing {
			backing[i] = float64(i*31%period+1) / period
		}
		return New(WithShape(shape...), WithBacking(backing))
	}
	panic(fmt.Sprintf("benchDense does not support %v", dt))
}

// benchOp runs op until the benchmark is done. bytes is the size of the input that an iteration goes through.
func benchOp(b *testing.B, bytes uintptr, op func() error) {
	b.Helper()
	b.ReportAllocs()
	b.SetBytes(int64(bytes))
	for b.Loop() {
		if err := op(); err != nil {
			b.Fatal(err)
		}
	}
}

var benchFloatTypes = []Dtype{Float32, Float64}

func BenchmarkDense_MatMul(b *testing.B) {
	for _, dt := range benchFloatTypes {
		for _, n := range []int{8, 64, 256} {
			b.Run(fmt.Sprintf("%v/%dx%d", dt, n, n), func(b *testing.B) {
				x, y, reuse := benchDense(dt, n, n), benchDense(dt, n, n), benchDense(dt, n, n)
				benchOp(b, x.MemSize()+y.MemSize(), func() error {
					_, err := MatMul(x, y, WithReuse(reuse))
					return err
				})
			})
		}
	}
}

func BenchmarkDense_MatVecMul(b *testing.B) {
	for _, dt := range benchFloatTypes {
		for _, n := range []int{8, 256} {
			b.Run(fmt.Sprintf("%v/%dx%d", dt, n, n), func(b *testing.B) {
				x, y, reuse := benchDense(dt, n, n), benchDense(dt, n), benchDense(dt, n)
				benchOp(b, x.MemSize()+y.MemSize(), func() error {
					_, err := MatVecMul(x, y, WithReuse(reuse))
					return err
				})
			})
		}
	}
}

func BenchmarkDense_Reduce(b *testing.B) {
	ops := []struct {
		name string
		fn   func(t *Dense, along ...int) (*Dense, error)
	}{
		{"Sum", (*Dense).Sum},
		{"Max", (*Dense).Max},
	}
	axes := []struct {
		name  string
		along []int
	}{
		{"all", nil},
		{"axis0", []int{0}},
		{"axis1", []int{1}},
		{"axis2", []int{2}},
	}
	for _, op := range ops {
		for _, axis := range axes {
			b.Run(op.name+"/"+axis.name, func(b *testing.B) {
				t := benchDense(Float32, 32, 64, 64)
				benchOp(b, t.MemSize(), func() error {
					_, err := op.fn(t, axis.along...)
					return err
				})
			})
		}
	}
}

func BenchmarkDense_Argmax(b *testing.B) {
	for axis := range 3 {
		b.Run(fmt.Sprintf("axis%d", axis), func(b *testing.B) {
			t := benchDense(Float32, 32, 64, 64)
			benchOp(b, t.MemSize(), func() error {
				_, err := t.Argmax(axis)
				return err
			})
		})
	}
}

// The large shapes have the same number of elements, but go from many short rows to a few long ones.
var benchSoftMaxShapes = []Shape{{32, 10}, {8192, 8}, {256, 256}, {8, 8192}}

func BenchmarkDense_SoftMax(b *testing.B) {
	for _, dt := range benchFloatTypes {
		for _, shape := range benchSoftMaxShapes {
			for axis := range shape {
				b.Run(fmt.Sprintf("%v/%dx%d/axis%d", dt, shape[0], shape[1], axis), func(b *testing.B) {
					x, reuse := benchDense(dt, shape...), benchDense(dt, shape...)
					benchOp(b, x.MemSize(), func() error {
						_, err := SoftMax(x, axis, WithReuse(reuse))
						return err
					})
				})
			}
		}
	}
}

func BenchmarkDense_SoftMaxB(b *testing.B) {
	for _, dt := range benchFloatTypes {
		for _, shape := range benchSoftMaxShapes {
			for axis := range shape {
				b.Run(fmt.Sprintf("%v/%dx%d/axis%d", dt, shape[0], shape[1], axis), func(b *testing.B) {
					grad, reuse := benchDense(dt, shape...), benchDense(dt, shape...)
					output, err := SoftMax(benchDense(dt, shape...), axis)
					if err != nil {
						b.Fatal(err)
					}
					benchOp(b, output.MemSize()+grad.MemSize(), func() error {
						_, err := SoftMaxB(output, grad, axis, WithReuse(reuse))
						return err
					})
				})
			}
		}
	}
}

func benchIndices(n, size int) *Dense {
	indices := make([]int, n)
	for i := range indices {
		indices[i] = i * 7 % size
	}
	return New(WithBacking(indices))
}

func BenchmarkDense_ByIndices(b *testing.B) {
	shape := Shape{64, 64, 64}
	for axis := range shape {
		b.Run(fmt.Sprintf("axis%d", axis), func(b *testing.B) {
			x, reuse := benchDense(Float32, shape...), benchDense(Float32, shape...)
			indices := benchIndices(shape[axis], shape[axis])
			benchOp(b, x.MemSize(), func() error {
				_, err := ByIndices(x, indices, axis, WithReuse(reuse))
				return err
			})
		})
	}
}

func BenchmarkDense_ByIndicesB(b *testing.B) {
	shape := Shape{64, 64, 64}
	for axis := range shape {
		b.Run(fmt.Sprintf("axis%d", axis), func(b *testing.B) {
			x, grad := benchDense(Float32, shape...), benchDense(Float32, shape...)
			indices := benchIndices(shape[axis], shape[axis])
			// there is no reuse tensor, because the gradient would be accumulated in it
			benchOp(b, x.MemSize(), func() error {
				_, err := ByIndicesB(x, grad, indices, axis)
				return err
			})
		})
	}
}

// BenchmarkDense_Layouts compares elementwise operations on contiguous tensors with the same operations on slices of the
// same shape that have to be iterated. The rows of the "rows" slice are contiguous, no elements of the "strided" one are.
func BenchmarkDense_Layouts(b *testing.B) {
	const n = 128
	layouts := []struct {
		name   string
		shape  Shape
		slices []Slice
	}{
		{"contiguous", Shape{n, n}, nil},
		{"rows", Shape{n, 2 * n}, []Slice{nil, makeRS(0, n)}},
		{"strided", Shape{n, 2 * n}, []Slice{nil, makeRS(0, 2*n, 2)}},
	}
	ops := []struct {
		name string
		fn   func(x, y, reuse Tensor) error
	}{
		{"Add", func(x, y, reuse Tensor) error { _, err := Add(x, y, WithReuse(reuse)); return err }},
		{"AddScalar", func(x, _, reuse Tensor) error { _, err := Add(x, float32(2), WithReuse(reuse)); return err }},
		{"Lt", func(x, y, reuse Tensor) error { _, err := Lt(x, y, AsSameType(), WithReuse(reuse)); return err }},
		{"Sqrt", func(x, _, reuse Tensor) error { _, err := Sqrt(x, WithReuse(reuse)); return err }},
		{"Tanh", func(x, _, reuse Tensor) error { _, err := Tanh(x, WithReuse(reuse)); return err }},
	}
	for _, op := range ops {
		for _, layout := range layouts {
			b.Run(op.name+"/"+layout.name, func(b *testing.B) {
				var x Tensor = benchDense(Float32, layout.shape...)
				if layout.slices != nil {
					var err error
					if x, err = x.Slice(layout.slices...); err != nil {
						b.Fatal(err)
					}
				}
				if !x.Shape().Eq(Shape{n, n}) {
					b.Fatalf("Expected a %dx%d operand. Got %v", n, n, x.Shape())
				}
				y, reuse := benchDense(Float32, n, n), benchDense(Float32, n, n)
				benchOp(b, y.MemSize(), func() error { return op.fn(x, y, reuse) })
			})
		}
	}
}
