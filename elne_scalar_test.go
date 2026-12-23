package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// ElEq and ElNe have to accept the same operands, and give opposite results.
func TestElEqElNe_scalarTensors(t *testing.T) {
	vec := func() *Dense { return New(WithShape(3), WithBacking([]float64{1, 2, 3})) }
	two := func() *Dense { return New(FromScalar(2.0)) }

	cases := []struct {
		name string
		a, b interface{}
		eq   interface{}
		ne   interface{}
		eqT  interface{} // with AsSameType
		neT  interface{}
	}{
		{"tensor-scalarTensor", vec(), two(), []bool{false, true, false}, []bool{true, false, true}, []float64{0, 1, 0}, []float64{1, 0, 1}},
		{"scalarTensor-tensor", two(), vec(), []bool{false, true, false}, []bool{true, false, true}, []float64{0, 1, 0}, []float64{1, 0, 1}},
		{"tensor-scalar", vec(), 2.0, []bool{false, true, false}, []bool{true, false, true}, []float64{0, 1, 0}, []float64{1, 0, 1}},
		{"scalar-tensor", 2.0, vec(), []bool{false, true, false}, []bool{true, false, true}, []float64{0, 1, 0}, []float64{1, 0, 1}},
		{"tensor-tensor", vec(), New(WithShape(3), WithBacking([]float64{1, 5, 3})), []bool{true, false, true}, []bool{false, true, false}, []float64{1, 0, 1}, []float64{0, 1, 0}},
		{"equal scalarTensors", two(), two(), true, false, 1.0, 0.0},
		{"different scalarTensors", two(), New(FromScalar(3.0)), false, true, 0.0, 1.0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			check := func(name string, f func(a, b interface{}, opts ...FuncOpt) (Tensor, error), want interface{}, opts ...FuncOpt) {
				got, err := f(c.a, c.b, opts...)
				if assert.NoError(t, err, name) {
					assert.Equal(t, want, got.Data(), name)
				}
			}
			check("ElEq", ElEq, c.eq)
			check("ElNe", ElNe, c.ne)
			check("ElEq AsSameType", ElEq, c.eqT, AsSameType())
			check("ElNe AsSameType", ElNe, c.neT, AsSameType())
		})
	}

	_, err := ElNe(vec(), New(WithShape(2), WithBacking([]float64{1, 2})))
	assert.Error(t, err, "tensors with different shapes cannot be compared")
}
