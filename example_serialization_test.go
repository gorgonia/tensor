package tensor_test

import (
	"fmt"

	"gorgonia.org/tensor"
)

// FlatBuffers are useful for exchanging tensors with other programs. The schema is internal/IDLs/generated.fbs.
func ExampleDense_FBEncode() {
	a := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 2, 3, 4, 5, 6}))

	buf, err := a.FBEncode()
	if err != nil {
		panic(err)
	}

	// The shape and the type are in the encoded data, so they do not have to be known
	b := new(tensor.Dense)
	if err = b.FBDecode(buf); err != nil {
		panic(err)
	}
	fmt.Printf("%v tensor of shape %v:\n%v", b.Dtype(), b.Shape(), b)

	// Output:
	// float64 tensor of shape (2, 3):
	// ⎡1  2  3⎤
	// ⎣4  5  6⎦
}

// Protocol Buffers are useful for exchanging tensors with other programs. The schema is internal/IDLs/generated.proto.
func ExampleDense_PBEncode() {
	a := tensor.New(tensor.WithShape(2, 2), tensor.WithBacking([]string{"a", "b", "c", "d"}))

	buf, err := a.PBEncode()
	if err != nil {
		panic(err)
	}

	// The shape and the type are in the encoded data, so they do not have to be known
	b := new(tensor.Dense)
	if err = b.PBDecode(buf); err != nil {
		panic(err)
	}
	fmt.Printf("%v tensor of shape %v:\n%v", b.Dtype(), b.Shape(), b)

	// Output:
	// string tensor of shape (2, 2):
	// ⎡a  b⎤
	// ⎣c  d⎦
}
