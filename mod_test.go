package tensor

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The loops for tensors, scalars, and results that are added are different.
func TestMod_float(t *testing.T) {
	const n = 200
	for _, dt := range []Dtype{Float32, Float64} {
		as, bs := make([]float64, n), make([]float64, n)
		a, b := New(WithShape(n), Of(dt)), New(WithShape(n), Of(dt))
		for i := range as {
			as[i], bs[i] = float64(i)-60.5, float64(i%7)-3.25
			a.Set(i, linalgValue(dt, complex(as[i], 0)))
			b.Set(i, linalgValue(dt, complex(bs[i], 0)))
		}
		check := func(name string, plus float64, x, y func(i int) float64, ret Tensor, err error) {
			require.NoError(t, err, name)
			for i, got := range linalgValues(ret) {
				assert.Equal(t, math.Mod(x(i), y(i))+plus, real(got), "%s of %v, element %d", name, dt, i)
			}
		}
		aAt, bAt := func(i int) float64 { return as[i] }, func(i int) float64 { return bs[i] }
		scalar := func(int) float64 { return 2.5 }
		s := linalgValue(dt, 2.5)
		for _, x := range []struct {
			name string
			a, b interface{}
			x, y func(i int) float64
		}{{"tensors", a, b, aAt, bAt}, {"a scalar on the right", a, s, aAt, scalar}, {"a scalar on the left", s, b, scalar, bAt}} {
			ret, err := Mod(x.a, x.b)
			check(x.name, 0, x.x, x.y, ret, err)
			ret, err = Mod(x.a, x.b, WithReuse(New(WithShape(n), Of(dt))))
			check(x.name+" with reuse", 0, x.x, x.y, ret, err)
			incr := New(WithShape(n), Of(dt))
			require.NoError(t, incr.Memset(linalgValue(dt, 8)))
			ret, err = Mod(x.a, x.b, WithIncr(incr))
			check(x.name+" with incr", 8, x.x, x.y, ret, err)
		}
	}
}
