package tensor

import (
	"errors"
	"fmt"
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

// panics returns an error if a function panics instead of returning an error.
func panics(f func() (Tensor, error)) func() error {
	return func() error {
		_, _, panicked := catchPanic(f)
		return panicked
	}
}

func init() {
	knownBugs = map[string]func() error{
		// The elements are operated on, although they are masked.
		"masked tensors with a single element": func() error {
			sum := New(WithBacking([]float64{1}))
			_, err := Neg(New(WithBacking([]float64{5}, []bool{true})), WithIncr(sum))
			return wantElements(sum, err, Shape{1}, 1.0)
		},
		// The result is the other operand, but only if the NaN is the second one.
		"NaN in MinBetween and MaxBetween": func() error {
			for _, f := range []func(a, b interface{}, opts ...FuncOpt) (Tensor, error){MinBetween, MaxBetween} {
				r, err := f(New(WithBacking([]float64{1, math.NaN()})), New(WithBacking([]float64{math.NaN(), 1})))
				if err := wantElements(r, err, Shape{2}, math.NaN(), math.NaN()); err != nil {
					return err
				}
			}
			return nil
		},
		"NaN in Max and Min": func() error {
			for _, vals := range [][]float64{{1, math.NaN(), 2}, {math.NaN(), 1, 2}} {
				T := New(WithBacking(vals))
				for _, f := range []func(...int) (*Dense, error){T.Max, T.Min} {
					r, err := f()
					if err := wantElements(r, err, Shape{}, math.NaN()); err != nil {
						return err
					}
				}
			}
			return nil
		},
		// The mask stays where it was.
		"masks of transposed strings": func() error {
			T := New(WithShape(2, 2), WithBacking([]string{"a", "b", "c", "d"}, []bool{false, true, false, false}))
			r, err := Transpose(T, 1, 0)
			if err != nil {
				return err
			}
			return compare(r, model{String, Shape{2, 2}, []interface{}{"a", "c", "b", "d"}, []bool{false, false, true, false}}, 0)
		},
		// T undoes the transpose that did nothing, instead of transposing.
		"T after a SafeT that does nothing": func() error {
			T, err := matrixOf(2, 1).SafeT(0, 1)
			if err != nil {
				return err
			}
			return wantElements(T, T.T(1, 0), Shape{1, 2}, 1.0, 2.0)
		},
		// The new axis is missing.
		"Stack of a single tensor": func() error {
			r, err := Stack(0, New(WithBacking([]float64{1, 2})))
			return wantElements(r, err, Shape{1, 2}, 1.0, 2.0)
		},
		"Concat of empty tensors": func() error {
			r, err := Concat(0, New(WithShape(1, 0), Of(Float64)), New(WithShape(3, 0), Of(Float64)))
			return wantElements(r, err, Shape{4, 0})
		},
		// The elements of the result are in the wrong places.
		"TensorMul with different data orders": func() error {
			b := New(WithShape(1, 2, 2), AsFortran([]float64{1, 2, 3, 4}))
			r, err := New(WithShape(1, 1), WithBacking([]float64{1})).TensorMul(b, []int{1}, []int{0})
			return wantElements(r, err, Shape{1, 2, 2}, 1.0, 2.0, 3.0, 4.0)
		},
		// The result is a scalar if the slice ends right after its only element, and a vector if it ends later.
		"slices with a single element and a step": func() error {
			T := matrixOf(1, 3)
			a, err := T.Slice(nil, makeRS(1, 2))
			if err != nil {
				return err
			}
			b, err := T.Slice(nil, makeRS(1, 3, 2))
			if err != nil {
				return err
			}
			if !a.Shape().Eq(b.Shape()) || a.Shape().Dims() != b.Shape().Dims() {
				return fmt.Errorf("the shapes are %v and %v", a.Shape(), b.Shape())
			}
			return nil
		},
		// The masks are lost.
		"masks in FlatBuffers and protobuf": func() error {
			T := New(WithBacking([]float64{1, 2}, []bool{false, true}))
			fb, err := T.FBEncode()
			if err != nil {
				return err
			}
			pb, err := T.PBEncode()
			if err != nil {
				return err
			}
			a, b := new(Dense), new(Dense)
			if err := errors.Join(a.FBDecode(fb), b.PBDecode(pb)); err != nil {
				return err
			}
			if !a.IsMasked() || !b.IsMasked() {
				return errors.New("the masks are lost")
			}
			return nil
		},
		"scalars in gob": func() error {
			buf, err := New(FromScalar(3.5)).GobEncode()
			if err != nil {
				return err
			}
			T := new(Dense)
			return wantElements(T, T.GobDecode(buf), Shape{}, 3.5)
		},
		// The elements stay where they are, in the order from before the transpose.
		"Reshape of transposed copies": func() error {
			T, err := matrixOf(2, 3).SafeT()
			if err != nil {
				return err
			}
			if T, err = T.SafeT(); err != nil {
				return err
			}
			if err := T.T(); err != nil {
				return err
			}
			return wantElements(T, T.Reshape(6), Shape{6}, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0)
		},
		// It never returns.
		"SVD of infinities and NaN": nil,

		// They panic instead of returning an error.
		"invalid arguments of Copy": panics(func() (Tensor, error) {
			return nil, Copy(New(WithShape(2), Of(Int)), New(WithShape(2), Of(Float64)))
		}),
		"invalid arguments of Concat": panics(func() (Tensor, error) {
			return Concat(0, matrixOf(2, 2), New(WithShape(2, 2), Of(String)))
		}),
		"invalid arguments of Stack":   panics(func() (Tensor, error) { return Stack(-3, matrixOf(2, 2), matrixOf(2, 2)) }),
		"invalid arguments of Repeat":  panics(func() (Tensor, error) { return Repeat(matrixOf(2, 2), 0, -1) }),
		"invalid arguments of Reshape": panics(func() (Tensor, error) { return nil, matrixOf(2, 2).Reshape(-2, -2) }),
		"invalid arguments of Narrow":  panics(func() (Tensor, error) { return New(FromScalar(1.0)).Narrow(0, 0, 1) }),
		"invalid arguments of Dot": panics(func() (Tensor, error) {
			return Dot(New(FromScalar(1.0)), New(FromScalar(float32(1))))
		}),
		"invalid arguments of SVD": panics(func() (Tensor, error) {
			_, _, _, err := New(WithShape(0, 2), Of(Float64)).SVD(true, true)
			return nil, err
		}),
		// The reuse tensor gets another shape or data order before the types are checked.
		"invalid arguments of Gt reuse": func() error {
			reuse := New(WithShape(4), Of(String))
			if _, err := Gt(matrixOf(2, 2), matrixOf(2, 2), WithReuse(reuse)); err == nil {
				return errors.New("expected an error")
			}
			if !reuse.Shape().Eq(Shape{4}) {
				return fmt.Errorf("the shape changed to %v", reuse.Shape())
			}
			return nil
		},
	}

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
