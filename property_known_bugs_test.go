package tensor

import (
	"math"
	"testing"
)

// knownBugs are the bugs that the property tests found and that are not fixed yet. The tests skip the inputs that have them.
//
// Each function returns an error while it can reproduce the bug. TestKnownBugs fails for those that are fixed, so that a fix
// removes its bug from here, and then the property tests check that it works for every input.
var knownBugs map[string]func() error

func isKnown(bug string) bool {
	_, ok := knownBugs[bug]
	return ok
}

func TestKnownBugs(t *testing.T) {
	for name, reproduce := range knownBugs {
		if reproduce == nil {
			continue // it cannot be reproduced safely
		}
		_, err, panicked := catchPanic(func() (Tensor, error) { return nil, reproduce() })
		if err == nil && panicked == nil {
			t.Errorf("%q does not happen any more. Remove it from the known bugs", name)
		}
	}
}

func matrixOf(rows, cols int) *Dense {
	return New(WithShape(rows, cols), WithBacking(Range(Float64, 1, rows*cols+1)))
}

// wantElements compares a result with its elements in row-major order.
func wantElements(got Tensor, err error, shape Shape, vals ...interface{}) error {
	if err != nil {
		return err
	}
	return compare(got, model{dt: got.Dtype(), shape: shape, vals: vals}, 0)
}

func init() {
	knownBugs = map[string]func() error{}

	switch vectorTag {
	case "":
		// The result is +Inf for every number, which comes from vecf32 and vecf64. Their assembly divides correctly.
		knownBugs["division of floats by zero"] = func() error {
			r, err := Div(New(WithBacking([]float64{1, -1, 0})), New(WithBacking([]float64{0, 0, 0})))
			return wantElements(r, err, Shape{3}, math.Inf(1), math.Inf(-1), math.NaN())
		}
	case "sse":
		// The assembly of vecf32 and vecf64 can only read addresses that are multiples of 16, and Go does not align slices
		// of floats like that. It is a fault that cannot be recovered, so there is no code that reproduces it here.
		knownBugs["unaligned floats"] = nil
	}
}
