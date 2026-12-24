package tensor

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// These matrices are large enough for every way of multiplying them.
func TestMatMul_layouts(t *testing.T) {
	const m, n, k = 70, 60, 50
	r := rand.New(rand.NewSource(1))
	value := func(i, j int) float64 { return r.Float64() - 0.5 }
	for aName, a := range layoutsOf(t, StdEng{}, m, k, value) {
		for bName, b := range layoutsOf(t, StdEng{}, k, n, value) {
			for cName, c := range layoutsOf(t, StdEng{}, m, n, value) {
				if _, err := MatMul(a, b, WithReuse(c)); err != nil {
					t.Fatal(err)
				}
				for i := 0; i < m; i++ {
					for j := 0; j < n; j++ {
						var want float64
						for l := 0; l < k; l++ {
							x, _ := a.At(i, l)
							y, _ := b.At(l, j)
							want += x.(float64) * y.(float64)
						}
						if got, _ := c.At(i, j); math.Abs(got.(float64)-want) > 1e-12 {
							t.Fatalf("%s * %s to %s: element (%d, %d) is %v, want %v", aName, bName, cName, i, j, got, want)
						}
					}
				}
			}
		}
	}
}

func BenchmarkMatMul_layers(b *testing.B) {
	for _, s := range [][3]int{{16, 16, 16}, {197, 197, 64}, {240, 3136, 40}, {197, 3072, 768}} {
		x := New(WithShape(s[0], s[2]), WithBacking(Random(Float32, s[0]*s[2])))
		y := New(WithShape(s[2], s[1]), WithBacking(Random(Float32, s[2]*s[1])))
		reuse := New(Of(Float32), WithShape(s[0], s[1]))
		b.Run(fmt.Sprintf("%dx%dx%d", s[0], s[2], s[1]), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := MatMul(x, y, WithReuse(reuse)); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
