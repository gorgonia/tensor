package tensor

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// Invalid arguments are errors. They do not panic, hang, or change the operands.
func TestInvalidArguments(t *testing.T) {
	matrix := func() *Dense { return matrixOf(2, 2) }
	scalar32 := New(FromScalar(float32(1)))
	for name, f := range map[string]func() error{
		"Reshape to negative sizes": func() error {
			return matrix().Reshape(-2, -2)
		},
		// the number of elements wraps around to 4, which is the size of the matrix
		"Reshape to sizes that are too large": func() error {
			return matrix().Reshape(math.MaxInt/2+2, 4)
		},
		"Repeat too many times in total": func() error {
			_, err := Repeat(matrix(), 0, math.MaxInt, math.MaxInt)
			return err
		},
		"Repeat every row too many times": func() error {
			_, err := Repeat(matrix(), 0, math.MaxInt)
			return err
		},
		"Repeat to a size in bytes that is too large": func() error {
			_, err := Repeat(matrix(), 0, math.MaxInt/4, 0)
			return err
		},
		"Load a shape that is too large": func() error {
			return new(Dense).ReadNpy(npyWithShape(fmt.Sprintf("(%d, 4)", math.MaxInt/2+2), 1, 2, 3, 4))
		},
		"Load a shape with negative sizes": func() error {
			return new(Dense).ReadNpy(npyWithShape("(-2, -2)", 1, 2, 3, 4))
		},
		"Dot of scalars with different types": func() error {
			_, err := Dot(New(FromScalar(1.0)), scalar32)
			return err
		},
		"Dot of a matrix and a scalar with different types": func() error {
			_, err := Dot(matrix(), scalar32)
			return err
		},
		"Dot of tensors with different types": func() error {
			_, err := Dot(New(WithShape(2, 2, 2), Of(Float64)), New(WithShape(2, 2), Of(Float32)))
			return err
		},
		"Dot with a reuse tensor of another type": func() error {
			_, err := Dot(New(FromScalar(1.0)), New(FromScalar(2.0)), WithReuse(New(FromScalar(float32(1)))))
			return err
		},
		"SVD of an empty matrix": func() error {
			_, _, _, err := New(WithShape(0, 2), Of(Float64)).SVD(true, true)
			return err
		},
		"SVD of NaN": func() error {
			_, _, _, err := New(WithShape(2, 2), WithBacking([]float64{1, 2, math.NaN(), 4})).SVD(true, true)
			return err
		},
		"SVD of an infinity": func() error {
			_, _, _, err := New(WithShape(2, 2), WithBacking([]float32{1, float32(math.Inf(-1)), 3, 4})).SVD(false, false)
			return err
		},
		"SoftMax of integers": func() error {
			_, err := SoftMax(New(WithShape(2, 2), Of(Int)), 0)
			return err
		},
		"SoftMax of empty tensors of integers": func() error {
			_, err := SoftMax(New(WithShape(0, 2), Of(Int)), 0)
			return err
		},
		"SoftMaxB of empty tensors of integers": func() error {
			x := New(WithShape(0, 2), Of(Int))
			_, err := SoftMaxB(x, x, 0)
			return err
		},
	} {
		if _, err, panicked := catchPanic(func() (Tensor, error) { return nil, f() }); panicked != nil || err == nil {
			t.Errorf("%v: want an error, got %v (panic: %v)", name, err, panicked)
		}
	}
}

// A reuse tensor of the wrong type keeps its shape, data order and values.
func TestInvalidReuse(t *testing.T) {
	ops := map[string]func(reuse Tensor) (Tensor, error){
		"Gt":       func(r Tensor) (Tensor, error) { return Gt(matrixOf(2, 2), matrixOf(2, 2), WithReuse(r)) },
		"GtScalar": func(r Tensor) (Tensor, error) { return Gt(matrixOf(2, 2), 1.0, WithReuse(r)) },
		"Gt with incr": func(r Tensor) (Tensor, error) {
			return Gt(matrixOf(2, 2), matrixOf(2, 2), WithIncr(r))
		},
		"Clamp": func(r Tensor) (Tensor, error) { return Clamp(matrixOf(2, 2), 0.0, 1.0, WithReuse(r)) },
	}
	for name, op := range ops {
		reuse := New(WithShape(4), WithBacking([]float32{5, 6, 7, 8}))
		_, err, panicked := catchPanic(func() (Tensor, error) { return op(reuse) })
		if panicked != nil || err == nil {
			t.Errorf("%v: want an error, got %v (panic: %v)", name, err, panicked)
		}
		if err := wantElements(reuse, nil, Shape{4}, float32(5), float32(6), float32(7), float32(8)); err != nil {
			t.Errorf("%v changed the reuse tensor: %v", name, err)
		}
	}
}

// npyWithShape returns a npy file with a shape that may not match its values.
func npyWithShape(shape string, values ...float64) *bytes.Buffer {
	header := fmt.Sprintf("{'descr': '<f8', 'fortran_order': False, 'shape': %s, }\n", shape)
	buf := bytes.NewBufferString("\x93NUMPY\x01\x00")
	binary.Write(buf, binary.LittleEndian, uint16(len(header)))
	buf.WriteString(header)
	binary.Write(buf, binary.LittleEndian, values)
	return buf
}

// It checks that the errors for wrong shapes in npy files are because of the shapes.
func TestNpyWithShape(t *testing.T) {
	loaded := new(Dense)
	if err := loaded.ReadNpy(npyWithShape("(2, 2)", 1, 2, 3, 4)); err != nil {
		t.Fatal(err)
	}
	if !loaded.Shape().Eq(Shape{2, 2}) || loaded.GetF64(3) != 4 {
		t.Errorf("got %v with shape %v", loaded, loaded.Shape())
	}
}
