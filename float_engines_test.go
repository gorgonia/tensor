package tensor

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Float32Engine and Float64Engine have their own versions of a few operations. They have to work, and fail, like StdEng.
func TestFloatEngines_likeStdEng(t *testing.T) {
	engines := map[Dtype]Engine{Float32: Float32Engine{}, Float64: Float64Engine{}}
	shapes := []Shape{{2, 3}, {3, 2}, {2, 2}, {6}, {4}, {1, 1}, {0, 3}}
	ops := map[string]func(a, b, r Tensor) (Tensor, error){
		"Add":         func(a, b, r Tensor) (Tensor, error) { return Add(a, b) },
		"Add, reuse":  func(a, b, r Tensor) (Tensor, error) { return Add(a, b, WithReuse(r)) },
		"Add, incr":   func(a, b, r Tensor) (Tensor, error) { return Add(a, b, WithIncr(r)) },
		"Add, unsafe": func(a, b, r Tensor) (Tensor, error) { return Add(a, b, UseUnsafe()) },
		"FMA":         func(a, b, r Tensor) (Tensor, error) { return FMA(a, b, r) },
		"FMA, scalar": func(a, b, r Tensor) (Tensor, error) { return FMA(a, Ones(b.Dtype()).Data(), r) },
		"Inner": func(a, b, r Tensor) (Tensor, error) {
			x, err := Inner(a, b)
			return New(FromScalar(fmt.Sprint(x))), err
		},
	}
	for dt, engine := range engines {
		for name, op := range ops {
			for _, sa := range shapes {
				for _, sb := range shapes {
					for _, sr := range shapes {
						for _, other := range []string{"", "b", "r"} {
							run := func(e Engine) (result, memory string) {
								tensor := func(s Shape, isOther bool, first int) *Dense {
									if isOther {
										return New(WithShape(s...), WithBacking(Range(Int, first, first+s.TotalSize())))
									}
									return New(WithShape(s...), WithBacking(Range(dt, first, first+s.TotalSize())), WithEngine(e))
								}
								a, b, r := tensor(sa, false, 0), tensor(sb, other == "b", 5), tensor(sr, other == "r", 20)
								got, err, panicked := catchPanic(func() (Tensor, error) { return op(a, b, r) })
								switch {
								case panicked != nil:
									result = fmt.Sprint("panic: ", panicked)
								case err != nil:
									result = "error"
								default:
									result = fmt.Sprint(got.Shape(), got.Data())
								}
								return result, fmt.Sprint(a.Data(), b.Data(), r.Data(), r.Shape())
							}
							want, wantMemory := run(StdEng{})
							got, gotMemory := run(engine)
							msg := fmt.Sprintf("%T: %s of %v and %v to %v, other type: %q", engine, name, sa, sb, sr, other)
							assert.Equal(t, want, got, msg)
							assert.Equal(t, wantMemory, gotMemory, msg)
							assert.NotContains(t, want, "panic", msg)
						}
					}
				}
			}
		}
	}
}
