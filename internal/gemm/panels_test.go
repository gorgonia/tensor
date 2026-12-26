package gemm

import (
	"math"
	"math/rand"
	"testing"
)

func randomFloats(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

// The result is compared with a simple calculation, and nothing outside of the matrix may change.
func TestMultiplyPanels(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	sizes := [][3]int{{1, 1, 1}, {8, 12, 5}, {7, 11, 3}, {9, 13, 300}, {16, 24, 257}, {130, 1, 40}, {1, 130, 40}, {137, 101, 70}, {3, 3100, 4}, {4, 5, 0}, {200, 97, 513}}
	for _, s := range sizes {
		m, n, k := s[0], s[1], s[2]
		for i := 0; i < 8; i++ {
			transA, transB, gap := i&1 != 0, i&2 != 0, i>>2*3
			alpha, beta := []float32{1, -0.5}[i&1], []float32{0, 1, 2, 0}[i&3]
			matrix := func(rows, cols int, trans bool) panelSource {
				if trans {
					rows, cols = cols, rows
				}
				return panelSource{randomFloats(r, rows*(cols+gap)), cols + gap, trans}
			}
			at := func(m panelSource, i, j int) float64 {
				if m.Trans {
					i, j = j, i
				}
				return float64(m.Data[i*m.Stride+j])
			}
			a, b := matrix(m, k, transA), matrix(k, n, transB)
			ldc := n + gap
			c := randomFloats(r, m*ldc)
			before := append([]float32(nil), c...)
			if beta == 0 {
				c[0] = float32(math.NaN())
			}
			multiplyPanels(m, n, k, alpha, a, b, beta, c, ldc)
			for y := 0; y < m; y++ {
				for x := 0; x < ldc; x++ {
					got, want := float64(c[y*ldc+x]), float64(before[y*ldc+x])
					if x < n {
						want *= float64(beta)
						for l := 0; l < k; l++ {
							want += float64(alpha) * at(a, y, l) * at(b, l, x)
						}
					}
					if !(math.Abs(got-want) <= 2e-6*float64(k+10)) {
						t.Fatalf("%v, transposed %t %t, gap %d: element (%d, %d) is %v instead of %v", s, transA, transB, gap, y, x, got, want)
					}
				}
			}
		}
	}
}
