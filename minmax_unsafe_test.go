package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMinMaxBetween_unsafe(t *testing.T) {
	for _, shape := range []Shape{{1}, {1, 1}, {4}, {4, 1}, {2, 2}} {
		for _, layout := range []struct {
			name string
			opt  ConsOpt
		}{{"rowMajor", WithBacking(nil)}, {"colMajor", AsFortran(nil)}} {
			for _, op := range []struct {
				name string
				f    func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
				want func(x float64) float64
			}{
				{"MinBetween", MinBetween, func(x float64) float64 { return x / 2 }},
				{"MaxBetween", MaxBetween, func(x float64) float64 { return x * 2 }},
			} {
				// every element is compared with half or twice its value, or with a scalar out of the range of a
				for _, operand := range []string{"tensor", "scalar on the right", "scalar on the left", "scalar tensor", "reuse"} {
					t.Run(fmt.Sprintf("%v/%v/%v/%v", op.name, shape, layout.name, operand), func(t *testing.T) {
						a := New(WithShape(shape...), Of(Float64), layout.opt)
						b := a.Clone().(*Dense)
						reuse := a.Clone().(*Dense)
						want := make([]float64, a.Size())
						scalar := op.want(100) - 75 // -25 or 125
						for i := range want {
							a.Set(i, float64(i+1))
							b.Set(i, op.want(float64(i+1)))
							want[i] = scalar
						}

						var ret Tensor
						var err error
						dest := a
						switch operand {
						case "tensor":
							want = b.Data().([]float64)
							ret, err = op.f(a, b, UseUnsafe())
						case "scalar on the right":
							ret, err = op.f(a, scalar, UseUnsafe())
						case "scalar on the left":
							ret, err = op.f(scalar, a, UseUnsafe())
						case "scalar tensor":
							ret, err = op.f(New(FromScalar(scalar)), a, UseUnsafe())
						case "reuse": // the reuse tensor has priority, as in the other operations
							dest = reuse
							ret, err = op.f(a, scalar, UseUnsafe(), WithReuse(reuse))
						}
						if err != nil {
							t.Fatal(err)
						}
						assert.True(t, ret == Tensor(dest), "the result has to be the tensor that was written")
						assert.Equal(t, want, dest.Data())
						if operand == "reuse" {
							assert.Equal(t, 1.0, a.Get(0), "a should not change")
						}
					})
				}
			}
		}
	}
}
